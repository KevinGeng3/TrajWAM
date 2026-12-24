from __future__ import annotations

from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from trajwam.models.wan22.wan_video_dit import (
    DiTBlock,
    GateModule,
    SelfAttention,
    modulate,
    precompute_freqs_cis_3d,
    sinusoidal_embedding_1d,
)


TRAJECTORY_ONLY = "trajectory_only"
TRAJECTORY_VIDEO_CONTEXT = "trajectory_video_context"
SUPPORTED_CONDITIONING_MODES = frozenset({TRAJECTORY_ONLY, TRAJECTORY_VIDEO_CONTEXT})


def zero_module(module: nn.Module) -> nn.Module:
    for param in module.parameters():
        nn.init.zeros_(param)
    return module


def infer_checkpoint_conditioning_mode(
    payload: Any,
    state_dict: dict[str, torch.Tensor],
) -> str:
    """Read new metadata or infer the architecture of a legacy adapter."""

    metadata_mode = None
    config_mode = None
    if isinstance(payload, dict):
        metadata_mode = payload.get("conditioning_mode")
        config = payload.get("trajectory_controlnet_config")
        if isinstance(config, dict):
            config_mode = config.get("conditioning_mode")
    if metadata_mode is not None and config_mode is not None and metadata_mode != config_mode:
        raise ValueError(
            "Trajectory checkpoint has conflicting conditioning modes: "
            f"metadata={metadata_mode!r}, config={config_mode!r}."
        )
    declared_mode = metadata_mode if metadata_mode is not None else config_mode
    if declared_mode is not None:
        declared_mode = str(declared_mode)
        if declared_mode not in SUPPORTED_CONDITIONING_MODES:
            raise ValueError(
                f"Trajectory checkpoint declares unsupported `conditioning_mode={declared_mode}`."
            )
        return declared_mode

    has_cross_attention = any(".cross_attn." in key for key in state_dict)
    patch_weight = next(
        (
            value
            for key, value in state_dict.items()
            if key.endswith("patch_embedding.weight") and torch.is_tensor(value)
        ),
        None,
    )
    patch_input_channels = (
        int(patch_weight.shape[1])
        if patch_weight is not None and patch_weight.ndim == 5
        else None
    )
    if has_cross_attention or patch_input_channels == 96:
        return TRAJECTORY_VIDEO_CONTEXT
    if patch_input_channels == 48:
        return TRAJECTORY_ONLY
    raise ValueError(
        "Cannot determine trajectory adapter architecture from checkpoint metadata or weights. "
        "Legacy baseline checkpoints must contain cross-attention parameters or a 96-channel "
        "patch embedding. Use metadata for non-production adapter dimensions."
    )


def validate_checkpoint_conditioning_mode(
    controlnet: nn.Module,
    payload: Any,
    state_dict: dict[str, torch.Tensor],
) -> str:
    """Reject cross-architecture loads before touching model parameters."""

    current_mode = getattr(controlnet, "conditioning_mode", None)
    if current_mode is None:
        # Lightweight test doubles and pre-adapter modules have no architecture contract.
        return TRAJECTORY_VIDEO_CONTEXT
    checkpoint_mode = infer_checkpoint_conditioning_mode(payload, state_dict)
    if checkpoint_mode != current_mode:
        raise ValueError(
            "Trajectory adapter architecture mismatch: checkpoint uses "
            f"`conditioning_mode={checkpoint_mode}`, but the configured adapter uses "
            f"`conditioning_mode={current_mode}`. Set `trajectory_control_config.conditioning_mode` "
            f"to `{checkpoint_mode}` or select a matching checkpoint."
        )
    return checkpoint_mode


class TrajectoryDiTBlock(nn.Module):
    """Wan-style block without video or context conditioning."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        attn_head_dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1.0e-6,
    ):
        super().__init__()
        self.self_attn = SelfAttention(hidden_dim, attn_head_dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)
        self.gate = GateModule()

    def forward(
        self,
        x: torch.Tensor,
        t_mod: torch.Tensor,
        freqs: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        has_seq = t_mod.ndim == 4
        chunk_dim = 2 if has_seq else 1
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = self.gate(
            x,
            gate_msa,
            self.self_attn(input_x, freqs, self_attn_mask=self_attn_mask),
        )
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        return self.gate(x, gate_mlp, self.ffn(input_x))


class WanTrajectoryControlNet(nn.Module):
    """Narrow Wan-style per-layer adapter for VAE-encoded mask trajectories."""

    ARCHITECTURE_VERSION = 2

    def __init__(
        self,
        *,
        conditioning_mode: str,
        video_latent_dim: int = 48,
        trajectory_latent_dim: int = 48,
        control_dim: int = 512,
        output_dim: int = 3072,
        context_dim: int = 3072,
        ffn_dim: int = 1536,
        freq_dim: int = 256,
        patch_size: Sequence[int] = (1, 2, 2),
        num_heads: int = 4,
        attn_head_dim: int = 128,
        num_layers: int = 30,
        eps: float = 1.0e-6,
        video_attention_mask_mode: str = "bidirectional",
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.conditioning_mode = str(conditioning_mode)
        self.video_latent_dim = int(video_latent_dim)
        self.trajectory_latent_dim = int(trajectory_latent_dim)
        self.control_dim = int(control_dim)
        self.output_dim = int(output_dim)
        self.context_dim = int(context_dim)
        self.ffn_dim = int(ffn_dim)
        self.freq_dim = int(freq_dim)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.num_layers = int(num_layers)
        self.eps = float(eps)
        self.video_attention_mask_mode = str(video_attention_mask_mode)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        if self.conditioning_mode not in SUPPORTED_CONDITIONING_MODES:
            raise ValueError(
                f"Unsupported `conditioning_mode`: {self.conditioning_mode!r}. "
                f"Expected one of {sorted(SUPPORTED_CONDITIONING_MODES)}."
            )
        if self.video_attention_mask_mode not in {
            "bidirectional",
            "first_frame_causal",
            "per_frame_causal",
        }:
            raise ValueError(
                "`video_attention_mask_mode` must be one of bidirectional, "
                "first_frame_causal, or per_frame_causal, "
                f"got {self.video_attention_mask_mode!r}."
            )
        if len(self.patch_size) != 3:
            raise ValueError(f"`patch_size` must have 3 entries, got {self.patch_size}.")
        if self.control_dim <= 0 or self.output_dim <= 0:
            raise ValueError("`control_dim` and `output_dim` must be positive.")
        if self.num_heads <= 0 or self.attn_head_dim <= 0:
            raise ValueError("`num_heads` and `attn_head_dim` must be positive.")
        if self.num_heads * self.attn_head_dim != self.control_dim:
            raise ValueError(
                "`num_heads * attn_head_dim` must equal `control_dim`, "
                f"got {self.num_heads} * {self.attn_head_dim} != {self.control_dim}."
            )
        rope_dim = self.attn_head_dim
        rope_f = rope_dim - 2 * (rope_dim // 3)
        rope_hw = rope_dim // 3
        rope_complex_dim = (rope_f // 2) + 2 * (rope_hw // 2)
        if rope_complex_dim != rope_dim // 2:
            raise ValueError(
                "`attn_head_dim` is incompatible with Wan 3D RoPE splitting, "
                f"got attn_head_dim={self.attn_head_dim}. Use 128 for the default narrow controlnet."
            )

        input_dim = self.trajectory_latent_dim
        if self.conditioning_mode == TRAJECTORY_VIDEO_CONTEXT:
            input_dim += self.video_latent_dim
        self.patch_embedding = nn.Conv3d(
            input_dim,
            self.control_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        if self.conditioning_mode == TRAJECTORY_VIDEO_CONTEXT:
            self.context_projection = nn.Sequential(
                nn.LayerNorm(self.context_dim),
                nn.Linear(self.context_dim, self.control_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.control_dim, self.control_dim),
            )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.control_dim),
            nn.SiLU(),
            nn.Linear(self.control_dim, self.control_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.control_dim, self.control_dim * 6),
        )
        if self.conditioning_mode == TRAJECTORY_ONLY:
            self.blocks = nn.ModuleList(
                [
                    TrajectoryDiTBlock(
                        hidden_dim=self.control_dim,
                        attn_head_dim=self.attn_head_dim,
                        num_heads=self.num_heads,
                        ffn_dim=self.ffn_dim,
                        eps=self.eps,
                    )
                    for _ in range(self.num_layers)
                ]
            )
        else:
            self.blocks = nn.ModuleList(
                [
                    DiTBlock(
                        hidden_dim=self.control_dim,
                        attn_head_dim=self.attn_head_dim,
                        num_heads=self.num_heads,
                        ffn_dim=self.ffn_dim,
                        eps=self.eps,
                    )
                    for _ in range(self.num_layers)
                ]
            )
        self.out_projectors = nn.ModuleList(
            [zero_module(nn.Linear(self.control_dim, self.output_dim)) for _ in range(self.num_layers)]
        )
        self.freqs = precompute_freqs_cis_3d(self.attn_head_dim)

    def to_config(self) -> dict[str, Any]:
        return {
            "conditioning_mode": self.conditioning_mode,
            "video_latent_dim": self.video_latent_dim,
            "trajectory_latent_dim": self.trajectory_latent_dim,
            "control_dim": self.control_dim,
            "output_dim": self.output_dim,
            "context_dim": self.context_dim,
            "ffn_dim": self.ffn_dim,
            "freq_dim": self.freq_dim,
            "patch_size": list(self.patch_size),
            "num_heads": self.num_heads,
            "attn_head_dim": self.attn_head_dim,
            "num_layers": self.num_layers,
            "eps": self.eps,
            "video_attention_mask_mode": self.video_attention_mask_mode,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
        }

    def checkpoint_metadata(self) -> dict[str, Any]:
        return {
            "architecture_version": self.ARCHITECTURE_VERSION,
            "conditioning_mode": self.conditioning_mode,
            "trajectory_controlnet_config": self.to_config(),
        }

    def _build_token_modulation(
        self,
        *,
        batch_size: int,
        num_latent_frames: int,
        tokens_per_frame: int,
        timestep: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if timestep.ndim == 0:
            timestep = timestep.reshape(1).expand(batch_size)
        elif timestep.ndim == 1 and timestep.shape[0] == 1 and batch_size != 1:
            timestep = timestep.expand(batch_size)
        if timestep.ndim != 1 or timestep.shape[0] != batch_size:
            raise ValueError(
                f"`timestep` must have shape [B], got {tuple(timestep.shape)} for batch_size={batch_size}."
            )

        token_timesteps = torch.ones(
            (batch_size, num_latent_frames, tokens_per_frame),
            dtype=timestep.dtype,
            device=device,
        ) * timestep.to(device=device).view(batch_size, 1, 1)
        token_timesteps[:, 0, :] = 0
        token_timesteps = token_timesteps.reshape(batch_size, -1)
        token_t_emb = sinusoidal_embedding_1d(self.freq_dim, token_timesteps.reshape(-1))
        token_t_emb = token_t_emb.to(device=device, dtype=dtype)
        t = self.time_embedding(token_t_emb).reshape(batch_size, -1, self.control_dim)
        return self.time_projection(t).unflatten(2, (6, self.control_dim))

    def _build_freqs(self, f: int, h: int, w: int, device: torch.device) -> torch.Tensor:
        freqs = torch.cat(
            [
                self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(f * h * w, 1, -1)
        return freqs.to(device)

    def _build_self_attn_mask(
        self,
        *,
        num_frames: int,
        tokens_per_frame: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if self.video_attention_mask_mode == "bidirectional":
            return None
        num_tokens = num_frames * tokens_per_frame
        if self.video_attention_mask_mode == "per_frame_causal":
            frame_causal = torch.tril(
                torch.ones((num_frames, num_frames), dtype=torch.bool, device=device)
            )
            return frame_causal.repeat_interleave(tokens_per_frame, dim=0).repeat_interleave(
                tokens_per_frame, dim=1
            )
        video_mask = torch.ones((num_tokens, num_tokens), dtype=torch.bool, device=device)
        video_mask[:tokens_per_frame, tokens_per_frame:] = False
        return video_mask

    def forward(
        self,
        *,
        trajectory_latents: torch.Tensor,
        timestep: torch.Tensor,
        video_latents: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        self_attn_mask: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        if trajectory_latents.ndim != 5:
            raise ValueError(
                "`trajectory_latents` must be 5D [B,C,F,H,W], "
                f"got {tuple(trajectory_latents.shape)}."
            )
        if trajectory_latents.shape[1] != self.trajectory_latent_dim:
            raise ValueError(
                f"`trajectory_latents` channel mismatch: got {trajectory_latents.shape[1]}, "
                f"expected {self.trajectory_latent_dim}."
            )

        if self.conditioning_mode == TRAJECTORY_ONLY:
            forbidden = {
                "video_latents": video_latents,
                "context": context,
                "context_mask": context_mask,
                "self_attn_mask": self_attn_mask,
            }
            supplied = [name for name, value in forbidden.items() if value is not None]
            if supplied:
                raise ValueError(
                    f"`conditioning_mode={TRAJECTORY_ONLY}` does not accept {supplied}; "
                    "pass only `trajectory_latents` and `timestep`."
                )
            x = trajectory_latents
        else:
            if video_latents is None or context is None:
                raise ValueError(
                    f"`conditioning_mode={TRAJECTORY_VIDEO_CONTEXT}` requires "
                    "`video_latents` and `context`."
                )
            if video_latents.ndim != 5:
                raise ValueError(
                    "`video_latents` must be 5D [B,C,F,H,W], "
                    f"got {tuple(video_latents.shape)}."
                )
            if video_latents.shape[0] != trajectory_latents.shape[0]:
                raise ValueError("Batch mismatch between video and trajectory latents.")
            if video_latents.shape[2:] != trajectory_latents.shape[2:]:
                raise ValueError(
                    "Video and trajectory latents must have identical temporal/spatial shape, "
                    f"got {tuple(video_latents.shape[2:])} and {tuple(trajectory_latents.shape[2:])}."
                )
            if video_latents.shape[1] != self.video_latent_dim:
                raise ValueError(
                    f"`video_latents` channel mismatch: got {video_latents.shape[1]}, "
                    f"expected {self.video_latent_dim}."
                )
            if context.ndim != 3 or context.shape[-1] != self.context_dim:
                raise ValueError(
                    f"`context` must be [B,L,{self.context_dim}], got {tuple(context.shape)}."
                )
            x = torch.cat([video_latents, trajectory_latents], dim=1)

        x = self.patch_embedding(x)
        batch_size, _, f, h, w = x.shape
        tokens_per_frame = h * w
        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

        projected_context = None
        if self.conditioning_mode == TRAJECTORY_VIDEO_CONTEXT:
            assert context is not None
            if context.shape[0] != batch_size:
                raise ValueError(
                    f"Batch mismatch between latents and context: {batch_size} vs {context.shape[0]}."
                )
            projected_context = self.context_projection(
                context.to(dtype=x.dtype, device=x.device)
            )
            if context_mask is not None:
                context_mask = context_mask.to(device=x.device)
            if self_attn_mask is not None:
                self_attn_mask = self_attn_mask.to(device=x.device)
        else:
            self_attn_mask = self._build_self_attn_mask(
                num_frames=f,
                tokens_per_frame=tokens_per_frame,
                device=x.device,
            )

        t_mod = self._build_token_modulation(
            batch_size=batch_size,
            num_latent_frames=f,
            tokens_per_frame=tokens_per_frame,
            timestep=timestep,
            dtype=x.dtype,
            device=x.device,
        )
        freqs = self._build_freqs(f=f, h=h, w=w, device=x.device)

        control_residuals: list[torch.Tensor] = []
        for layer_idx, block in enumerate(self.blocks):
            if self.conditioning_mode == TRAJECTORY_ONLY:
                if self.use_gradient_checkpointing and self.training:
                    x = checkpoint(
                        block,
                        x,
                        t_mod,
                        freqs,
                        self_attn_mask,
                        use_reentrant=False,
                    )
                else:
                    x = block(
                        x=x,
                        t_mod=t_mod,
                        freqs=freqs,
                        self_attn_mask=self_attn_mask,
                    )
            else:
                assert projected_context is not None
                if self.use_gradient_checkpointing and self.training:
                    x = checkpoint(
                        block,
                        x,
                        projected_context,
                        t_mod,
                        freqs,
                        context_mask,
                        self_attn_mask,
                        use_reentrant=False,
                    )
                else:
                    x = block(
                        x=x,
                        context=projected_context,
                        t_mod=t_mod,
                        freqs=freqs,
                        context_mask=context_mask,
                        self_attn_mask=self_attn_mask,
                    )
            control_residuals.append(self.out_projectors[layer_idx](x))

        return control_residuals

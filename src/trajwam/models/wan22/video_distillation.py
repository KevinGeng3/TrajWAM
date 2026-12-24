from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from trajwam.models.trajectory import WanTrajectoryControlNet, validate_checkpoint_conditioning_mode
from trajwam.models.trajectory.wan_trajectory_controlnet import (
    TRAJECTORY_ONLY,
    TRAJECTORY_VIDEO_CONTEXT,
)
from trajwam.utils.logging_config import get_logger

from .helpers.gradient import gradient_checkpoint_forward
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .wan_video_dit import RMSNorm, WanVideoDiT, sinusoidal_embedding_1d

logger = get_logger(__name__)


def _as_plain_dict(value: Any) -> dict[str, Any]:
    try:
        from omegaconf import DictConfig, OmegaConf
    except ImportError:
        DictConfig = ()  # type: ignore[assignment]
        OmegaConf = None  # type: ignore[assignment]

    if OmegaConf is not None and isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Expected dict-like config, got {type(value)}")
    return dict(value)


def _detach_cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone() if torch.is_tensor(value) else value
        for key, value in module.state_dict().items()
    }


def _extract_video_dit_state_dict(payload: Any) -> Optional[dict[str, torch.Tensor]]:
    """Extract WanVideoDiT weights from common MotionWAM/FlashMotion payloads."""
    if not isinstance(payload, dict):
        return None

    direct_keys = ("dit", "generator", "model", "video_dit", "video_expert")
    for key in direct_keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return value

    mot = payload.get("mot")
    if isinstance(mot, dict):
        prefix = "mixtures.video."
        extracted = {
            key[len(prefix):]: value
            for key, value in mot.items()
            if isinstance(key, str) and key.startswith(prefix)
        }
        if extracted:
            return extracted

    if any(isinstance(key, str) and key.startswith(("patch_embedding.", "blocks.", "head.")) for key in payload):
        return payload
    return None


def _is_trajectory_adapter_checkpoint(payload: Any) -> bool:
    return isinstance(payload, dict) and (
        _extract_trajectory_state_dict(payload) is not None
        or "action_lora" in payload
        or "video_lora" in payload
    )


def _load_checkpoint_payload(checkpoint_path: str | Path) -> tuple[Path, Any]:
    checkpoint_path = Path(str(checkpoint_path))
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return checkpoint_path, torch.load(checkpoint_path, map_location="cpu")


def _load_video_dit_from_payload(
    dit: WanVideoDiT,
    payload: Any,
    checkpoint_path: Path,
    *,
    strict: bool,
    allow_adapter_only: bool,
) -> bool:
    state_dict = _extract_video_dit_state_dict(payload)
    if state_dict is None:
        if allow_adapter_only and _is_trajectory_adapter_checkpoint(payload):
            logger.warning(
                "Checkpoint %s contains adapter/LoRA weights but no full video DiT weights; "
                "leaving WanVideoDiT initialized from the pretrained base.",
                checkpoint_path,
            )
            return False
        raise ValueError(
            f"Could not find video DiT weights in checkpoint: {checkpoint_path}. "
            "Expected one of: dit/generator/model/video_dit/video_expert/mot."
        )
    missing, unexpected = dit.load_state_dict(state_dict, strict=strict)
    if missing:
        logger.warning("Video DiT load missing %d keys from %s, examples=%s", len(missing), checkpoint_path, missing[:8])
    if unexpected:
        logger.warning(
            "Video DiT load ignored %d unexpected keys from %s, examples=%s",
            len(unexpected),
            checkpoint_path,
            unexpected[:8],
        )
    return True


def load_video_dit_checkpoint(
    dit: WanVideoDiT,
    checkpoint_path: str | Path,
    *,
    strict: bool = False,
    allow_adapter_only: bool = False,
) -> bool:
    checkpoint_path, payload = _load_checkpoint_payload(checkpoint_path)
    return _load_video_dit_from_payload(
        dit,
        payload,
        checkpoint_path,
        strict=strict,
        allow_adapter_only=allow_adapter_only,
    )


def _load_proprio_encoder_from_payload(
    proprio_encoder: Optional[nn.Module],
    payload: Any,
    checkpoint_path: Path,
) -> None:
    if proprio_encoder is None:
        raise ValueError(
            "Cannot load proprio encoder checkpoint because the current model has "
            "`proprio_dim=None` and no proprio encoder."
        )
    if not isinstance(payload, dict) or not isinstance(payload.get("proprio_encoder"), dict):
        raise ValueError(
            f"Checkpoint has no top-level `proprio_encoder` state dict: {checkpoint_path}"
        )
    try:
        proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Proprio encoder weights in {checkpoint_path} are incompatible with the current model: {exc}"
        ) from exc


def load_proprio_encoder_checkpoint(
    proprio_encoder: Optional[nn.Module],
    checkpoint_path: str | Path,
) -> None:
    """Strictly load only the top-level proprio encoder from a FastWAM checkpoint."""
    checkpoint_path, payload = _load_checkpoint_payload(checkpoint_path)
    _load_proprio_encoder_from_payload(proprio_encoder, payload, checkpoint_path)


def load_idm_base_components_checkpoint(
    video_dit: WanVideoDiT,
    proprio_encoder: Optional[nn.Module],
    checkpoint_path: str | Path,
    *,
    video_strict: bool = False,
) -> None:
    """Load frozen VideoDiT and proprio weights from one checkpoint read."""
    checkpoint_path, payload = _load_checkpoint_payload(checkpoint_path)
    _load_video_dit_from_payload(
        video_dit,
        payload,
        checkpoint_path,
        strict=video_strict,
        allow_adapter_only=False,
    )
    _load_proprio_encoder_from_payload(proprio_encoder, payload, checkpoint_path)


def _extract_trajectory_state_dict(payload: Any) -> Optional[dict[str, torch.Tensor]]:
    if not isinstance(payload, dict):
        return None
    value = payload.get("trajectory_controlnet")
    if isinstance(value, dict):
        return value
    value = payload.get("generator_control")
    if isinstance(value, dict):
        return value
    return None


def load_trajectory_checkpoint(
    controlnet: WanTrajectoryControlNet,
    checkpoint_path: str | Path,
    *,
    strict: bool = True,
) -> None:
    if not strict:
        raise ValueError(
            "Trajectory adapter checkpoints must be loaded with `strict=True`; "
            "partial cross-architecture loading is not supported."
        )
    checkpoint_path = Path(str(checkpoint_path))
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Trajectory checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _extract_trajectory_state_dict(payload)
    if state_dict is None:
        raise ValueError(
            f"Could not find `trajectory_controlnet` weights in checkpoint: {checkpoint_path}"
        )
    validate_checkpoint_conditioning_mode(controlnet, payload, state_dict)
    controlnet.load_state_dict(state_dict, strict=True)


class VideoDistillationMixin:
    @staticmethod
    def _flow_x0_prediction(
        pred_velocity: torch.Tensor,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        *,
        num_train_timesteps: int,
    ) -> torch.Tensor:
        sigma = timestep.to(device=noisy_latents.device, dtype=noisy_latents.dtype) / float(num_train_timesteps)
        sigma = sigma.view(-1, *([1] * (noisy_latents.ndim - 1)))
        return noisy_latents - sigma * pred_velocity

    @staticmethod
    def _masked_video_mse(
        pred: torch.Tensor,
        target: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        *,
        temporal_downsample_factor: int,
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        diff = pred.float() - target.float()
        if image_is_pad is None:
            return diff.square().mean()

        if temporal_downsample_factor <= 0:
            raise ValueError("`temporal_downsample_factor` must be positive.")
        if (image_is_pad.shape[1] - 1) % temporal_downsample_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with latent frames: "
                f"frames={image_is_pad.shape[1]} factor={temporal_downsample_factor}"
            )
        latent_tail_is_pad = image_is_pad[:, 1:].view(
            image_is_pad.shape[0], -1, temporal_downsample_factor
        ).all(dim=2)
        if include_initial_video_step:
            latent_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            latent_is_pad = latent_tail_is_pad
        if latent_is_pad.shape[1] != diff.shape[2]:
            raise ValueError(
                "Video mask shape mismatch: "
                f"mask latent steps={latent_is_pad.shape[1]} pred steps={diff.shape[2]}"
            )
        valid = (~latent_is_pad).to(device=diff.device, dtype=diff.dtype)[:, None, :, None, None]
        denom = valid.sum().clamp(min=1.0) * float(diff.shape[1] * diff.shape[3] * diff.shape[4])
        return (diff.square() * valid).sum() / denom


class VideoDMDStage2Model(nn.Module, VideoDistillationMixin):
    """Video-only FastGenerator DMD distillation from a 10-step teacher."""

    def __init__(
        self,
        *,
        generator: WanVideoDiT,
        real_score: WanVideoDiT,
        fake_score: WanVideoDiT,
        vae,
        action_expert: Optional[nn.Module] = None,
        student_mot: Optional[MoT] = None,
        proprio_encoder: Optional[nn.Module] = None,
        student_controlnet: Optional[WanTrajectoryControlNet] = None,
        real_controlnet: Optional[WanTrajectoryControlNet] = None,
        fake_controlnet: Optional[WanTrajectoryControlNet] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        train_shift: float = 5.0,
        infer_shift: float = 5.0,
        num_train_timesteps: int = 1000,
        student_steps: int = 2,
        teacher_eval_steps: int = 10,
        min_score_timestep: float = 20.0,
        max_score_timestep: float = 980.0,
        real_guidance_scale: float = 0.0,
        fake_guidance_scale: float = 0.0,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        action_fm_weight: float = 0.0,
        trajectory_control_scale: float = 1.0,
        action_probe_enabled: bool = False,
        probe_metadata: Optional[dict[str, Any]] = None,
    ):
        super().__init__()
        self.generator = generator
        self.real_score = real_score
        self.fake_score = fake_score
        self.vae = vae
        self.action_expert = action_expert
        self.student_mot = student_mot
        self.proprio_encoder = proprio_encoder
        self.student_controlnet = student_controlnet
        self.real_controlnet = real_controlnet
        self.fake_controlnet = fake_controlnet
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.train_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=num_train_timesteps,
            shift=train_shift,
        )
        self.infer_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=num_train_timesteps,
            shift=infer_shift,
        )
        self.student_steps = int(student_steps)
        self.teacher_eval_steps = int(teacher_eval_steps)
        self.min_score_timestep = float(min_score_timestep)
        self.max_score_timestep = float(max_score_timestep)
        self.real_guidance_scale = float(real_guidance_scale)
        self.fake_guidance_scale = float(fake_guidance_scale)
        self.action_fm_weight = float(action_fm_weight)
        self.trajectory_control_scale = float(trajectory_control_scale)
        self.action_probe_enabled = bool(action_probe_enabled)
        self.probe_metadata = dict(probe_metadata or {})
        if self.student_steps <= 0:
            raise ValueError(f"`student_steps` must be positive, got {self.student_steps}")
        if self.action_fm_weight < 0.0:
            raise ValueError(f"`action_fm_weight` must be non-negative, got {self.action_fm_weight}.")
        if self.action_probe_enabled:
            if self.student_steps != 1:
                raise ValueError(
                    "The first JOINT action-probe implementation requires `student_steps=1`, "
                    f"got {self.student_steps}."
                )
            required_modules = {
                "action_expert": self.action_expert,
                "student_mot": self.student_mot,
                "student_controlnet": self.student_controlnet,
                "real_controlnet": self.real_controlnet,
                "fake_controlnet": self.fake_controlnet,
            }
            missing = [name for name, module in required_modules.items() if module is None]
            if missing:
                raise ValueError(f"JOINT action probe is missing required modules: {missing}.")
            self.action_scheduler = WanContinuousFlowMatchScheduler(
                num_train_timesteps=int(action_num_train_timesteps),
                shift=float(action_train_shift),
            )
            self.action_infer_scheduler = WanContinuousFlowMatchScheduler(
                num_train_timesteps=int(action_num_train_timesteps),
                shift=float(action_infer_shift),
            )
        else:
            self.action_scheduler = None
            self.action_infer_scheduler = None
        self.to(self.device)
        self.set_trainable_modules()

    def set_trainable_modules(self) -> None:
        self.train()
        self.generator.train()
        self.generator.requires_grad_(True)
        self.fake_score.train()
        self.fake_score.requires_grad_(True)
        self.real_score.eval()
        self.real_score.requires_grad_(False)
        self.vae.eval()
        self.vae.requires_grad_(False)
        for module in (
            self.action_expert,
            self.proprio_encoder,
            self.student_controlnet,
            self.real_controlnet,
            self.fake_controlnet,
        ):
            if module is not None:
                module.eval()
                module.requires_grad_(False)

    def get_optimizer_param_groups(
        self,
        *,
        generator_lr: float,
        critic_lr: float,
        weight_decay: float,
    ) -> list[dict[str, Any]]:
        return [
            {
                "params": [p for p in self.generator.parameters() if p.requires_grad],
                "lr": float(generator_lr),
                "weight_decay": float(weight_decay),
                "name": "generator",
            },
            {
                "params": [p for p in self.fake_score.parameters() if p.requires_grad],
                "lr": float(critic_lr),
                "weight_decay": float(weight_decay),
                "name": "fake_score",
            },
        ]

    def build_inputs(self, sample: dict[str, Any], *, tiled: bool = False) -> dict[str, Any]:
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError("Video DMD distillation requires cached `context` and `context_mask`.")
        video = sample["video"]
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError(f"`sample['video']` must be [B,3,T,H,W], got {tuple(video.shape)}")
        context = sample["context"]
        context_mask = sample["context_mask"]
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        with torch.no_grad():
            input_latents = self.vae.encode(input_video, device=self.device, tiled=tiled)
        first_frame_latents = None
        fuse_flag = bool(getattr(self.generator, "fuse_vae_embedding_in_latents", False))
        if fuse_flag:
            first_frame_latents = input_latents[:, :, 0:1].detach()
        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        result = {
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "context": context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            "context_mask": context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True),
            "fuse_vae_embedding_in_latents": torch.tensor(fuse_flag, device=self.device),
            "image_is_pad": image_is_pad,
        }
        if not self.action_probe_enabled:
            return result

        action = sample.get("action")
        if action is None or action.ndim != 3:
            shape = None if action is None else tuple(action.shape)
            raise ValueError(f"JOINT action probe requires `sample['action']` as [B,T,D], got {shape}.")
        if action.shape[0] != input_latents.shape[0]:
            raise ValueError("Action/video batch size mismatch in JOINT action probe.")
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        action_is_pad = sample.get("action_is_pad")
        if action_is_pad is not None:
            if tuple(action_is_pad.shape) != tuple(action.shape[:2]):
                raise ValueError(
                    "`action_is_pad` must match action batch/time dimensions, "
                    f"got {tuple(action_is_pad.shape)} vs {tuple(action.shape[:2])}."
                )
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        proprio = sample.get("proprio")
        if self.proprio_encoder is not None:
            if proprio is None or proprio.ndim != 3:
                shape = None if proprio is None else tuple(proprio.shape)
                raise ValueError(f"JOINT action probe requires `proprio` as [B,T,D], got {shape}.")
            proprio_token = self.proprio_encoder(
                proprio[:, 0].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            ).unsqueeze(1)
            result["context"] = torch.cat([result["context"], proprio_token], dim=1)
            proprio_mask = torch.ones(
                (proprio_token.shape[0], 1), device=self.device, dtype=torch.bool
            )
            result["context_mask"] = torch.cat([result["context_mask"], proprio_mask], dim=1)

        trajectory_mask = sample.get("trajectory_mask")
        if trajectory_mask is None or trajectory_mask.ndim != 5 or trajectory_mask.shape[1] != 1:
            shape = None if trajectory_mask is None else tuple(trajectory_mask.shape)
            raise ValueError(
                "JOINT action probe requires `trajectory_mask` as [B,1,T,H,W], "
                f"got {shape}."
            )
        if trajectory_mask.shape[0] != input_video.shape[0] or trajectory_mask.shape[2:] != input_video.shape[2:]:
            raise ValueError(
                f"Trajectory mask shape {tuple(trajectory_mask.shape)} does not match video {tuple(input_video.shape)}."
            )
        trajectory_video = trajectory_mask.to(
            device=self.device, dtype=torch.float32, non_blocking=True
        ).clamp(0.0, 1.0)
        trajectory_video = trajectory_video.repeat(1, 3, 1, 1, 1).to(self.torch_dtype).mul(2.0).sub(1.0)
        with torch.no_grad():
            trajectory_latents = self.vae.encode(trajectory_video, device=self.device, tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                "Trajectory/video latent shape mismatch: "
                f"{tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}."
            )

        trajectory_control_gate = sample.get("trajectory_control_gate")
        if trajectory_control_gate is not None:
            trajectory_control_gate = self._prepare_trajectory_control_gate(
                trajectory_control_gate,
                num_video_frames=int(input_video.shape[2]),
                num_latent_frames=int(input_latents.shape[2]),
            )
        result.update(
            {
                "action": action,
                "action_is_pad": action_is_pad,
                "trajectory_latents": trajectory_latents,
                "trajectory_control_gate": trajectory_control_gate,
            }
        )
        return result

    def _prepare_trajectory_control_gate(
        self,
        gate: torch.Tensor,
        *,
        num_video_frames: int,
        num_latent_frames: int,
    ) -> torch.Tensor:
        if gate.ndim == 5:
            if gate.shape[1] != 1 or gate.shape[3:] != (1, 1):
                raise ValueError(
                    "5D `trajectory_control_gate` must be [B,1,T,1,1], "
                    f"got {tuple(gate.shape)}."
                )
            gate = gate[:, 0, :, 0, 0]
        elif gate.ndim == 4:
            if gate.shape[2:] != (1, 1):
                raise ValueError(
                    "4D `trajectory_control_gate` must be [B,T,1,1], "
                    f"got {tuple(gate.shape)}."
                )
            gate = gate[:, :, 0, 0]
        elif gate.ndim == 1:
            gate = gate.unsqueeze(0)
        if gate.ndim != 2 or gate.shape[1] != num_video_frames:
            raise ValueError(
                "`trajectory_control_gate` must resolve to [B,T_video], "
                f"got {tuple(gate.shape)} for T_video={num_video_frames}."
            )
        gate = gate.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if not torch.isfinite(gate).all() or bool(((gate < 0.0) | (gate > 1.0)).any().item()):
            raise ValueError("`trajectory_control_gate` values must be finite and in [0, 1].")
        temporal_factor = int(self.vae.temporal_downsample_factor)
        if (num_video_frames - 1) % temporal_factor != 0:
            raise ValueError(
                f"Cannot align T_video={num_video_frames} with temporal factor={temporal_factor}."
            )
        first = gate[:, :1]
        future = gate[:, 1:].reshape(gate.shape[0], -1, temporal_factor).amin(dim=2)
        latent_gate = torch.cat([first, future], dim=1)
        if latent_gate.shape[1] != num_latent_frames:
            raise ValueError(
                f"Latent trajectory gate has {latent_gate.shape[1]} frames, expected {num_latent_frames}."
            )
        return latent_gate

    @staticmethod
    def _gate_control_residuals(
        residuals: list[torch.Tensor],
        gate: Optional[torch.Tensor],
        *,
        tokens_per_frame: int,
    ) -> list[torch.Tensor]:
        if gate is None:
            return residuals
        token_gate = gate.repeat_interleave(tokens_per_frame, dim=1).unsqueeze(-1)
        return [
            residual * token_gate.to(device=residual.device, dtype=residual.dtype)
            for residual in residuals
        ]

    def _run_frozen_controlnet(
        self,
        controlnet: WanTrajectoryControlNet,
        *,
        latents: torch.Tensor,
        trajectory_latents: torch.Tensor,
        timestep: torch.Tensor,
        video_pre: dict[str, Any],
        trajectory_control_gate: Optional[torch.Tensor],
    ) -> list[torch.Tensor]:
        video_mask = video_pre["tokens"].new_ones(
            (video_pre["tokens"].shape[1], video_pre["tokens"].shape[1]),
            dtype=torch.bool,
        )
        if getattr(self.generator, "video_attention_mask_mode", "bidirectional") != "bidirectional":
            video_mask = self.generator.build_video_to_video_mask(
                video_seq_len=video_pre["tokens"].shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
            )
        conditioning_mode = getattr(controlnet, "conditioning_mode", TRAJECTORY_VIDEO_CONTEXT)
        if conditioning_mode == TRAJECTORY_ONLY:
            residuals = controlnet(
                trajectory_latents=trajectory_latents,
                timestep=timestep,
            )
        elif conditioning_mode == TRAJECTORY_VIDEO_CONTEXT:
            residuals = controlnet(
                video_latents=latents,
                trajectory_latents=trajectory_latents,
                timestep=timestep,
                context=video_pre["context"],
                context_mask=video_pre["context_mask"],
                self_attn_mask=video_mask,
            )
        else:
            raise ValueError(f"Unsupported trajectory conditioning mode: {conditioning_mode!r}.")
        return self._gate_control_residuals(
            residuals,
            trajectory_control_gate,
            tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        )

    def _controlled_video_velocity(
        self,
        dit: WanVideoDiT,
        controlnet: WanTrajectoryControlNet,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        trajectory_latents: torch.Tensor,
        trajectory_control_gate: Optional[torch.Tensor],
        *,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        pre = dit.pre_dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        self_attn_mask = dit.build_video_to_video_mask(
            video_seq_len=pre["tokens"].shape[1],
            video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
            device=pre["tokens"].device,
        ) if getattr(dit, "video_attention_mask_mode", "bidirectional") != "bidirectional" else None
        residuals = self._run_frozen_controlnet(
            controlnet,
            latents=latents,
            trajectory_latents=trajectory_latents,
            timestep=timestep,
            video_pre=pre,
            trajectory_control_gate=trajectory_control_gate,
        )
        tokens = pre["tokens"]
        if len(residuals) != len(dit.blocks):
            raise ValueError(
                f"ControlNet returned {len(residuals)} residuals for {len(dit.blocks)} video blocks."
            )
        for layer_idx, block in enumerate(dit.blocks):
            tokens = gradient_checkpoint_forward(
                block,
                bool(getattr(dit, "use_gradient_checkpointing", False))
                and torch.is_grad_enabled()
                and tokens.requires_grad,
                tokens,
                pre["context"],
                pre["t_mod"],
                pre["freqs"],
                context_mask=pre["context_mask"],
                self_attn_mask=self_attn_mask,
            )
            tokens = tokens + self.trajectory_control_scale * residuals[layer_idx].to(
                device=tokens.device, dtype=tokens.dtype
            )
        return dit.post_dit(tokens, pre)

    def _build_joint_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total = video_seq_len + action_seq_len
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[:video_seq_len, :video_seq_len] = self.generator.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        mask[video_seq_len:, :] = True
        return mask

    def _predict_joint_velocity(
        self,
        *,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        trajectory_latents: torch.Tensor,
        trajectory_control_gate: Optional[torch.Tensor],
        fuse_vae_embedding_in_latents: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.action_expert is not None
        assert self.student_mot is not None
        assert self.student_controlnet is not None
        video_pre = self.generator.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        residuals = self._run_frozen_controlnet(
            self.student_controlnet,
            latents=latents_video,
            trajectory_latents=trajectory_latents,
            timestep=timestep_video,
            video_pre=video_pre,
            trajectory_control_gate=trajectory_control_gate,
        )
        video_len = int(video_pre["tokens"].shape[1])
        action_len = int(action_pre["tokens"].shape[1])
        tokens = self.student_mot(
            embeds_all={"video": video_pre["tokens"], "action": action_pre["tokens"]},
            attention_mask=self._build_joint_attention_mask(
                video_len,
                action_len,
                int(video_pre["meta"]["tokens_per_frame"]),
                video_pre["tokens"].device,
            ),
            freqs_all={"video": video_pre["freqs"], "action": action_pre["freqs"]},
            context_all={
                "video": {"context": video_pre["context"], "mask": video_pre["context_mask"]},
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
            video_control_residuals=residuals,
            control_scale=self.trajectory_control_scale,
        )
        return (
            self.generator.post_dit(tokens["video"], video_pre),
            self.action_expert.post_dit(tokens["action"], action_pre),
        )

    @staticmethod
    def _masked_action_mse(
        pred: torch.Tensor,
        target: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        per_token = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=2)
        if action_is_pad is None:
            return per_token.mean()
        valid = (~action_is_pad).to(device=per_token.device, dtype=per_token.dtype)
        return ((per_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)).mean()

    def action_probe_readout(
        self,
        *,
        inputs: dict[str, Any],
        video_latents: torch.Tensor,
        action_noise: torch.Tensor,
    ) -> dict[str, Any]:
        """Read the frozen 1-step action field and expose action-facing diagnostics."""
        if not self.action_probe_enabled or self.action_infer_scheduler is None:
            raise RuntimeError("Action-probe readout requires an enabled JOINT action probe.")
        if not isinstance(self.student_mot, MoT):
            raise TypeError("Action-probe cache diagnostics require the production MoT implementation.")
        assert self.action_expert is not None
        assert self.student_controlnet is not None
        assert self.action_scheduler is not None
        batch_size = int(inputs["action"].shape[0])
        video_timesteps, _ = self.infer_scheduler.build_inference_schedule(
            num_inference_steps=1,
            device=self.device,
            dtype=video_latents.dtype,
        )
        action_timesteps, _ = self.action_infer_scheduler.build_inference_schedule(
            num_inference_steps=1,
            device=self.device,
            dtype=inputs["action"].dtype,
        )
        timestep_video = video_timesteps[0].expand(batch_size)
        timestep_action = action_timesteps[0].expand(batch_size)
        noisy_action = self.action_scheduler.add_noise(
            inputs["action"], action_noise, timestep_action
        )
        video_pre = self.generator.pre_dit(
            x=video_latents,
            timestep=timestep_video,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            action=None,
            fuse_vae_embedding_in_latents=bool(inputs["fuse_vae_embedding_in_latents"].item()),
        )
        residuals = self._run_frozen_controlnet(
            self.student_controlnet,
            latents=video_latents,
            trajectory_latents=inputs["trajectory_latents"],
            timestep=timestep_video,
            video_pre=video_pre,
            trajectory_control_gate=inputs["trajectory_control_gate"],
        )
        video_len = int(video_pre["tokens"].shape[1])
        video_tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        video_mask = self.generator.build_video_to_video_mask(
            video_seq_len=video_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.student_mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=video_mask,
            video_control_residuals=residuals,
            control_scale=self.trajectory_control_scale,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
        )
        action_len = int(action_pre["tokens"].shape[1])
        action_tokens, attention_outputs = self.student_mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=self._build_joint_attention_mask(
                video_len,
                action_len,
                video_tokens_per_frame,
                video_pre["tokens"].device,
            ),
            video_seq_len=video_len,
            return_attention_outputs=True,
        )
        pred_velocity = self.action_expert.post_dit(action_tokens, action_pre)
        sigma = timestep_action.to(dtype=noisy_action.dtype).view(-1, 1, 1)
        sigma = sigma / float(self.action_scheduler.num_train_timesteps)
        return {
            "video_kv_cache": video_kv_cache,
            "action_attention_outputs": attention_outputs,
            "pred_action_velocity": pred_velocity,
            "target_action_velocity": action_noise - inputs["action"],
            "pred_action_x0": noisy_action - sigma * pred_velocity,
        }

    def _predict_velocity(
        self,
        dit: WanVideoDiT,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        fuse_vae_embedding_in_latents: bool,
        controlnet: Optional[WanTrajectoryControlNet] = None,
        trajectory_latents: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if controlnet is not None:
            if trajectory_latents is None:
                raise ValueError("Controlled video prediction requires trajectory latents.")
            return self._controlled_video_velocity(
                dit,
                controlnet,
                latents,
                timestep,
                context,
                context_mask,
                trajectory_latents,
                trajectory_control_gate,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            )
        return dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )

    def rollout_generator(
        self,
        *,
        input_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        num_steps: Optional[int] = None,
        initial_latents: Optional[torch.Tensor] = None,
        trajectory_latents: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if num_steps is None:
            num_steps = self.student_steps
        if initial_latents is None:
            latents = torch.randn_like(input_latents)
        else:
            if initial_latents.shape != input_latents.shape:
                raise ValueError(
                    f"`initial_latents` shape mismatch: {tuple(initial_latents.shape)} vs {tuple(input_latents.shape)}"
                )
            latents = initial_latents.to(device=self.device, dtype=self.torch_dtype)
        if first_frame_latents is not None:
            latents = latents.clone()
            latents[:, :, 0:1] = first_frame_latents

        timesteps, deltas = self.infer_scheduler.build_inference_schedule(
            num_inference_steps=int(num_steps),
            device=self.device,
            dtype=latents.dtype,
        )
        batch_size = int(latents.shape[0])
        for step_t, step_delta in zip(timesteps, deltas):
            timestep = step_t.expand(batch_size).to(device=self.device, dtype=latents.dtype)
            velocity = self._predict_velocity(
                self.generator,
                latents,
                timestep,
                context,
                context_mask,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                controlnet=self.student_controlnet if self.action_probe_enabled else None,
                trajectory_latents=trajectory_latents,
                trajectory_control_gate=trajectory_control_gate,
            )
            latents = self.infer_scheduler.step(velocity, step_delta, latents)
            if first_frame_latents is not None:
                latents = latents.clone()
                latents[:, :, 0:1] = first_frame_latents
        return latents

    def _rollout_joint_generator(
        self,
        *,
        input_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        action: torch.Tensor,
        trajectory_latents: torch.Tensor,
        trajectory_control_gate: Optional[torch.Tensor],
        fuse_vae_embedding_in_latents: bool,
        initial_video_latents: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if not self.action_probe_enabled or self.action_infer_scheduler is None:
            raise RuntimeError("JOINT rollout requires an enabled action probe.")
        latents_video = (
            torch.randn_like(input_latents)
            if initial_video_latents is None
            else initial_video_latents.to(device=self.device, dtype=self.torch_dtype)
        )
        if first_frame_latents is not None:
            latents_video = latents_video.clone()
            latents_video[:, :, 0:1] = first_frame_latents
        epsilon_action = torch.randn_like(action) if action_noise is None else action_noise.to(
            device=self.device, dtype=self.torch_dtype
        )

        video_timesteps, video_deltas = self.infer_scheduler.build_inference_schedule(
            num_inference_steps=self.student_steps,
            device=self.device,
            dtype=latents_video.dtype,
        )
        action_timesteps, _ = self.action_infer_scheduler.build_inference_schedule(
            num_inference_steps=self.student_steps,
            device=self.device,
            dtype=action.dtype,
        )
        batch_size = int(action.shape[0])
        pred_action = None
        noisy_action = None
        target_action = epsilon_action - action
        for step_t_video, step_delta_video, step_t_action in zip(
            video_timesteps, video_deltas, action_timesteps
        ):
            timestep_video = step_t_video.expand(batch_size).to(
                device=self.device, dtype=latents_video.dtype
            )
            timestep_action = step_t_action.expand(batch_size).to(
                device=self.device, dtype=action.dtype
            )
            assert self.action_scheduler is not None
            noisy_action = self.action_scheduler.add_noise(action, epsilon_action, timestep_action)
            pred_video, pred_action = self._predict_joint_velocity(
                latents_video=latents_video,
                latents_action=noisy_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                trajectory_latents=trajectory_latents,
                trajectory_control_gate=trajectory_control_gate,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            )
            latents_video = self.infer_scheduler.step(pred_video, step_delta_video, latents_video)
            if first_frame_latents is not None:
                latents_video = latents_video.clone()
                latents_video[:, :, 0:1] = first_frame_latents
        assert pred_action is not None and noisy_action is not None
        return {
            "latents": latents_video,
            "pred_action_velocity": pred_action,
            "target_action_velocity": target_action,
            "noisy_action": noisy_action,
            "action_timestep": action_timesteps[-1].expand(batch_size).to(
                device=self.device, dtype=action.dtype
            ),
        }

    def generator_loss_components(self, sample: dict[str, Any], *, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        first_frame_latents = inputs["first_frame_latents"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        fuse_flag = bool(inputs["fuse_vae_embedding_in_latents"].item())

        action_fm_loss = input_latents.new_zeros((), dtype=torch.float32)
        action_x0_loss = input_latents.new_zeros((), dtype=torch.float32)
        if self.action_probe_enabled:
            joint = self._rollout_joint_generator(
                input_latents=input_latents,
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
                action=inputs["action"],
                trajectory_latents=inputs["trajectory_latents"],
                trajectory_control_gate=inputs["trajectory_control_gate"],
                fuse_vae_embedding_in_latents=fuse_flag,
            )
            generated = joint["latents"]
            action_fm_loss = self._masked_action_mse(
                joint["pred_action_velocity"],
                joint["target_action_velocity"],
                inputs["action_is_pad"],
            )
            sigma_action = joint["action_timestep"].to(dtype=joint["noisy_action"].dtype)
            sigma_action = sigma_action / float(self.action_scheduler.num_train_timesteps)
            sigma_action = sigma_action.view(-1, 1, 1)
            pred_action_x0 = joint["noisy_action"] - sigma_action * joint["pred_action_velocity"]
            action_x0_loss = self._masked_action_mse(
                pred_action_x0,
                inputs["action"],
                inputs["action_is_pad"],
            )
        else:
            generated = self.rollout_generator(
                input_latents=input_latents,
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                num_steps=self.student_steps,
            )

        batch_size = int(generated.shape[0])
        timestep = torch.empty((batch_size,), device=self.device, dtype=generated.dtype).uniform_(
            self.min_score_timestep,
            self.max_score_timestep,
        )
        noise = torch.randn_like(generated)
        noisy_generated = self.train_scheduler.add_noise(generated, noise, timestep)
        if first_frame_latents is not None:
            noisy_generated = noisy_generated.clone()
            noisy_generated[:, :, 0:1] = first_frame_latents

        with torch.no_grad():
            fake_velocity = self._predict_velocity(
                self.fake_score,
                noisy_generated,
                timestep,
                context,
                context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                controlnet=self.fake_controlnet,
                trajectory_latents=inputs.get("trajectory_latents"),
                trajectory_control_gate=inputs.get("trajectory_control_gate"),
            )
            real_velocity = self._predict_velocity(
                self.real_score,
                noisy_generated,
                timestep,
                context,
                context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                controlnet=self.real_controlnet,
                trajectory_latents=inputs.get("trajectory_latents"),
                trajectory_control_gate=inputs.get("trajectory_control_gate"),
            )
            fake_x0 = self._flow_x0_prediction(
                fake_velocity,
                noisy_generated,
                timestep,
                num_train_timesteps=self.train_scheduler.num_train_timesteps,
            )
            real_x0 = self._flow_x0_prediction(
                real_velocity,
                noisy_generated,
                timestep,
                num_train_timesteps=self.train_scheduler.num_train_timesteps,
            )
            grad = fake_x0 - real_x0
            normalizer = (generated - real_x0).abs().mean(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1.0e-6)
            grad = torch.nan_to_num(grad / normalizer)
            if first_frame_latents is not None:
                grad = grad.clone()
                grad[:, :, 0:1] = 0.0

        dmd_loss = 0.5 * F.mse_loss(
            generated.float(),
            (generated.float() - grad.float()).detach(),
            reduction="mean",
        )
        metrics = {
            "loss_dmd_generator": float(dmd_loss.detach().item()),
            "dmd_gradient_norm": float(grad.detach().abs().mean().item()),
            "dmd_timestep": float(timestep.detach().float().mean().item()),
        }
        if self.action_probe_enabled:
            metrics.update(
                {
                    "loss_action_fm": float(action_fm_loss.detach().item()),
                    "loss_action_fm_weighted": float(
                        (action_fm_loss.detach() * self.action_fm_weight).item()
                    ),
                    "action_velocity_rmse": float(action_fm_loss.detach().sqrt().item()),
                    "action_x0_rmse": float(action_x0_loss.detach().sqrt().item()),
                    "action_fm_weight": self.action_fm_weight,
                }
            )
        return dmd_loss, action_fm_loss, metrics

    def generator_loss(self, sample: dict[str, Any], *, tiled: bool = False):
        dmd_loss, action_fm_loss, metrics = self.generator_loss_components(sample, tiled=tiled)
        total = dmd_loss + self.action_fm_weight * action_fm_loss
        metrics["loss_dmd_action_total"] = float(total.detach().item())
        return total, metrics

    def critic_loss(self, sample: dict[str, Any], *, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        first_frame_latents = inputs["first_frame_latents"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        fuse_flag = bool(inputs["fuse_vae_embedding_in_latents"].item())

        with torch.no_grad():
            if self.action_probe_enabled:
                generated = self._rollout_joint_generator(
                    input_latents=input_latents,
                    first_frame_latents=first_frame_latents,
                    context=context,
                    context_mask=context_mask,
                    action=inputs["action"],
                    trajectory_latents=inputs["trajectory_latents"],
                    trajectory_control_gate=inputs["trajectory_control_gate"],
                    fuse_vae_embedding_in_latents=fuse_flag,
                )["latents"]
            else:
                generated = self.rollout_generator(
                    input_latents=input_latents,
                    first_frame_latents=first_frame_latents,
                    context=context,
                    context_mask=context_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    num_steps=self.student_steps,
                )

        batch_size = int(generated.shape[0])
        timestep = torch.empty((batch_size,), device=self.device, dtype=generated.dtype).uniform_(
            self.min_score_timestep,
            self.max_score_timestep,
        )
        noise = torch.randn_like(generated)
        noisy_generated = self.train_scheduler.add_noise(generated, noise, timestep)
        if first_frame_latents is not None:
            noisy_generated = noisy_generated.clone()
            noisy_generated[:, :, 0:1] = first_frame_latents
        pred_velocity = self._predict_velocity(
            self.fake_score,
            noisy_generated,
            timestep,
            context,
            context_mask,
            fuse_vae_embedding_in_latents=fuse_flag,
            controlnet=self.fake_controlnet,
            trajectory_latents=inputs.get("trajectory_latents"),
            trajectory_control_gate=inputs.get("trajectory_control_gate"),
        )
        pred_x0 = self._flow_x0_prediction(
            pred_velocity,
            noisy_generated,
            timestep,
            num_train_timesteps=self.train_scheduler.num_train_timesteps,
        )
        loss = self._masked_video_mse(
            pred_x0[:, :, 1:] if first_frame_latents is not None else pred_x0,
            generated.detach()[:, :, 1:] if first_frame_latents is not None else generated.detach(),
            inputs["image_is_pad"],
            temporal_downsample_factor=int(self.vae.temporal_downsample_factor),
            include_initial_video_step=first_frame_latents is None,
        )
        return loss, {
            "loss_dmd_critic": float(loss.detach().item()),
            "critic_timestep": float(timestep.detach().float().mean().item()),
        }

    @torch.no_grad()
    def infer_latents(
        self,
        *,
        input_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        num_steps: Optional[int] = None,
        trajectory_latents: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.rollout_generator(
            input_latents=input_latents,
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=bool(getattr(self.generator, "fuse_vae_embedding_in_latents", False)),
            num_steps=self.student_steps if num_steps is None else int(num_steps),
            trajectory_latents=trajectory_latents,
            trajectory_control_gate=trajectory_control_gate,
        )

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: Optional[int] = None,
        include_critic: bool = True,
        generator_state_dict: Optional[dict[str, torch.Tensor]] = None,
        generator_is_ema: bool = False,
    ) -> None:
        if generator_state_dict is None:
            generator_state_dict = _detach_cpu_state_dict(self.generator)
        else:
            generator_state_dict = dict(generator_state_dict)
        payload: dict[str, Any] = {
            "generator": generator_state_dict,
            "generator_is_ema": bool(generator_is_ema),
            "student_steps": self.student_steps,
            "teacher_eval_steps": self.teacher_eval_steps,
            "action_probe_enabled": self.action_probe_enabled,
            "action_fm_weight": self.action_fm_weight,
            "action_probe": self.probe_metadata,
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if include_critic:
            payload["fake_score"] = _detach_cpu_state_dict(self.fake_score)
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path, *, load_critic: bool = True) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu")
        state_dict = _extract_video_dit_state_dict(payload)
        if state_dict is None:
            raise ValueError(f"Checkpoint has no generator/video DiT state: {path}")
        self.generator.load_state_dict(state_dict, strict=False)
        if load_critic and isinstance(payload, dict) and "fake_score" in payload:
            self.fake_score.load_state_dict(payload["fake_score"], strict=False)
        return payload


class _DiscriminatorAttention(nn.Module):
    """Wan-style attention without positional encoding for discriminator queries."""

    def __init__(self, hidden_dim: int, num_heads: int, eps: float):
        super().__init__()
        hidden_dim = int(hidden_dim)
        num_heads = int(num_heads)
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.o = nn.Linear(hidden_dim, hidden_dim)
        self.norm_q = RMSNorm(hidden_dim, eps=eps)
        self.norm_k = RMSNorm(hidden_dim, eps=eps)

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        *,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, query_len, hidden_dim = query.shape
        context_len = int(context.shape[1])
        q = self.norm_q(self.q(query)).view(batch_size, query_len, self.num_heads, self.head_dim)
        k = self.norm_k(self.k(context)).view(batch_size, context_len, self.num_heads, self.head_dim)
        v = self.v(context).view(batch_size, context_len, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = None
        if context_mask is not None:
            if context_mask.shape != (batch_size, context_len):
                raise ValueError(
                    "Discriminator attention mask must be [B,K], "
                    f"got {tuple(context_mask.shape)} for context {tuple(context.shape)}."
                )
            attn_mask = context_mask.to(device=query.device, dtype=torch.bool)[:, None, None, :]
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        output = output.transpose(1, 2).reshape(batch_size, query_len, hidden_dim)
        return self.o(output)


class _DiscriminatorAttentionHead(nn.Module):
    """Semantic, trajectory, and video attention used by one FlashMotion classifier head."""

    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, eps: float):
        super().__init__()
        self.semantic_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.semantic_attention = _DiscriminatorAttention(hidden_dim, num_heads, eps)
        self.trajectory_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=True)
        self.trajectory_attention = _DiscriminatorAttention(hidden_dim, num_heads, eps)
        self.video_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=True)
        self.video_attention = _DiscriminatorAttention(hidden_dim, num_heads, eps)
        self.ffn_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )

    def forward(
        self,
        *,
        query: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        image_tokens: torch.Tensor,
        trajectory_tokens: torch.Tensor,
        video_tokens: torch.Tensor,
    ) -> torch.Tensor:
        semantic_tokens = torch.cat([query, text_tokens, image_tokens], dim=1)
        semantic_mask = torch.cat(
            [
                torch.ones((query.shape[0], 1), device=query.device, dtype=torch.bool),
                text_mask.to(device=query.device, dtype=torch.bool),
                torch.ones(
                    (query.shape[0], image_tokens.shape[1]),
                    device=query.device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )
        semantic_tokens = self.semantic_norm(semantic_tokens)
        query = query + self.semantic_attention(
            semantic_tokens,
            semantic_tokens,
            context_mask=semantic_mask,
        )[:, :1]
        query = query + self.trajectory_attention(
            query,
            self.trajectory_norm(trajectory_tokens),
        )
        query = query + self.video_attention(
            query,
            self.video_norm(video_tokens),
        )
        return query + self.ffn(self.ffn_norm(query))


class VideoDiffusionDiscriminator(nn.Module):
    """Frozen WanVideoDiT backbone with FlashMotion attention classifier heads."""

    def __init__(
        self,
        *,
        backbone: WanVideoDiT,
        hidden_dim: int,
        freq_dim: int,
        trajectory_latent_dim: int,
        patch_size: Sequence[int],
        layer_indices: Sequence[int] = (13, 21, 29),
        mlp_hidden_dim: int = 1024,
        concat_time_embedding: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.backbone.eval()
        self.backbone.requires_grad_(False)
        self.layer_indices = tuple(int(idx) for idx in layer_indices)
        self.concat_time_embedding = bool(concat_time_embedding)
        self.freq_dim = int(freq_dim)
        self.trajectory_latent_dim = int(trajectory_latent_dim)
        self.patch_size = tuple(int(v) for v in patch_size)
        if not self.layer_indices:
            raise ValueError("`layer_indices` must not be empty.")
        if len(self.patch_size) != 3:
            raise ValueError(f"`patch_size` must have 3 entries, got {self.patch_size}.")
        max_idx = max(self.layer_indices)
        if max_idx < 0 or max_idx >= len(self.backbone.blocks):
            raise ValueError(
                f"`layer_indices` out of range for backbone with {len(self.backbone.blocks)} layers: {self.layer_indices}"
            )
        num_heads = int(getattr(self.backbone, "num_heads", 1))
        first_block = self.backbone.blocks[0]
        block_ffn = getattr(first_block, "ffn", None)
        ffn_dim = int(hidden_dim) * 4
        if isinstance(block_ffn, nn.Sequential) and block_ffn and isinstance(block_ffn[0], nn.Linear):
            ffn_dim = int(block_ffn[0].out_features)
        block_norm = getattr(first_block, "norm1", None)
        eps = float(getattr(block_norm, "eps", 1.0e-6))

        self.register_tokens = nn.Parameter(torch.randn(len(self.layer_indices), int(hidden_dim)) * 0.02)
        self.register_norm = RMSNorm(int(hidden_dim), eps=eps)
        self.attention_heads = nn.ModuleList(
            [
                _DiscriminatorAttentionHead(
                    hidden_dim=int(hidden_dim),
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in self.layer_indices
            ]
        )
        self.trajectory_patch_embedding = None
        if not hasattr(self.backbone, "patch_embedding"):
            # Tiny test backbones may not expose Wan's patch embedder.
            self.trajectory_patch_embedding = nn.Conv3d(
                self.trajectory_latent_dim,
                int(hidden_dim),
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )
        input_dim = int(hidden_dim) * len(self.layer_indices)
        if self.concat_time_embedding:
            input_dim += self.freq_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, int(mlp_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(mlp_hidden_dim), 1),
        )

    def trainable_parameters(self):
        parameters = [self.register_tokens, *self.register_norm.parameters()]
        parameters.extend(self.attention_heads.parameters())
        parameters.extend(self.classifier.parameters())
        if self.trajectory_patch_embedding is not None:
            parameters.extend(self.trajectory_patch_embedding.parameters())
        return parameters

    def set_classifier_trainable(self, trainable: bool) -> None:
        trainable = bool(trainable)
        self.register_norm.train(trainable)
        self.attention_heads.train(trainable)
        self.classifier.train(trainable)
        if self.trajectory_patch_embedding is not None:
            self.trajectory_patch_embedding.train(trainable)
        for param in self.trainable_parameters():
            param.requires_grad_(trainable)

    def head_state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "architecture": "flashmotion_attention_v1",
            "register_tokens": self.register_tokens.detach().cpu().clone(),
            "register_norm": _detach_cpu_state_dict(self.register_norm),
            "attention_heads": _detach_cpu_state_dict(self.attention_heads),
            "classifier": _detach_cpu_state_dict(self.classifier),
        }
        if self.trajectory_patch_embedding is not None:
            state["trajectory_patch_embedding"] = _detach_cpu_state_dict(self.trajectory_patch_embedding)
        return state

    def load_head_state_dict(self, payload: dict[str, Any], *, strict: bool = False) -> None:
        architecture = payload.get("architecture")
        if architecture not in (None, "flashmotion_attention_v1"):
            raise ValueError(f"Unsupported discriminator head architecture: {architecture!r}")
        if architecture is None and "attention_heads" not in payload:
            if strict:
                raise ValueError("Checkpoint contains the obsolete pooled discriminator head.")
            logger.warning("Ignoring obsolete pooled discriminator head checkpoint.")
            return
        if self.trajectory_patch_embedding is not None and "trajectory_patch_embedding" in payload:
            self.trajectory_patch_embedding.load_state_dict(payload["trajectory_patch_embedding"], strict=strict)
        if "register_tokens" in payload:
            with torch.no_grad():
                self.register_tokens.copy_(
                    payload["register_tokens"].to(
                        device=self.register_tokens.device,
                        dtype=self.register_tokens.dtype,
                    )
                )
        if "register_norm" in payload:
            self.register_norm.load_state_dict(payload["register_norm"], strict=strict)
        if "attention_heads" in payload:
            self.attention_heads.load_state_dict(payload["attention_heads"], strict=strict)
        if "classifier" in payload:
            self.classifier.load_state_dict(payload["classifier"], strict=strict)
        elif "discriminator_classifier" in payload:
            self.classifier.load_state_dict(payload["discriminator_classifier"], strict=strict)

    def forward(
        self,
        *,
        latents: torch.Tensor,
        trajectory_latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        if trajectory_latents.ndim != 5:
            raise ValueError(f"`trajectory_latents` must be [B,C,F,H,W], got {tuple(trajectory_latents.shape)}")
        if trajectory_latents.shape[0] != latents.shape[0] or trajectory_latents.shape[2:] != latents.shape[2:]:
            raise ValueError(
                "Trajectory latent shape must match discriminator latent batch/time/space, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(latents.shape)}"
            )
        if trajectory_latents.shape[1] != self.trajectory_latent_dim:
            raise ValueError(
                f"`trajectory_latents` channel mismatch: got {trajectory_latents.shape[1]}, "
                f"expected {self.trajectory_latent_dim}."
            )
        pre = self.backbone.pre_dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        trajectory_latents = trajectory_latents.to(device=latents.device, dtype=latents.dtype)
        if self.trajectory_patch_embedding is None:
            trajectory_tokens = self.backbone.patch_embedding(trajectory_latents)
        else:
            trajectory_tokens = self.trajectory_patch_embedding(trajectory_latents)
        trajectory_tokens = trajectory_tokens.flatten(2).transpose(1, 2).contiguous()
        x_tokens = pre["tokens"]
        tokens_per_frame = int(pre["meta"]["tokens_per_frame"])
        image_tokens = x_tokens[:, :tokens_per_frame]
        if context_mask is None:
            text_mask = torch.ones(
                pre["context"].shape[:2],
                device=x_tokens.device,
                dtype=torch.bool,
            )
        else:
            text_mask = context_mask.to(device=x_tokens.device, dtype=torch.bool)
        self_attn_mask = self.backbone.build_video_to_video_mask(
            video_seq_len=x_tokens.shape[1],
            video_tokens_per_frame=tokens_per_frame,
            device=x_tokens.device,
        ) if self.backbone.video_attention_mask_mode != "bidirectional" else None
        registers = self.register_norm(self.register_tokens).to(device=x_tokens.device, dtype=x_tokens.dtype)
        registers = registers.unsqueeze(0).expand(x_tokens.shape[0], -1, -1)
        classifier_tokens = []
        head_idx = 0
        for layer_idx, block in enumerate(self.backbone.blocks):
            x_tokens = gradient_checkpoint_forward(
                block,
                bool(getattr(self.backbone, "use_gradient_checkpointing", False))
                and torch.is_grad_enabled()
                and x_tokens.requires_grad,
                x_tokens,
                pre["context"],
                pre["t_mod"],
                pre["freqs"],
                context_mask=pre["context_mask"],
                self_attn_mask=self_attn_mask,
            )
            if layer_idx in self.layer_indices:
                classifier_tokens.append(
                    self.attention_heads[head_idx](
                        query=registers[:, head_idx : head_idx + 1],
                        text_tokens=pre["context"],
                        text_mask=text_mask,
                        image_tokens=image_tokens,
                        trajectory_tokens=trajectory_tokens,
                        video_tokens=x_tokens,
                    )
                )
                head_idx += 1
        features = torch.cat(classifier_tokens, dim=1).flatten(1)
        if self.concat_time_embedding:
            t_emb = sinusoidal_embedding_1d(
                self.freq_dim,
                timestep.to(device=features.device, dtype=features.dtype),
            ).to(device=features.device, dtype=features.dtype)
            features = torch.cat([features, t_emb], dim=-1)
        return self.classifier(features).view(-1)


class VideoFastAdapterStage3Model(nn.Module, VideoDistillationMixin):
    """Stage 3 adapter alignment on top of a frozen few-step FastGenerator."""

    def __init__(
        self,
        *,
        generator: WanVideoDiT,
        discriminator_backbone: WanVideoDiT,
        trajectory_controlnet: WanTrajectoryControlNet,
        vae,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        train_shift: float = 5.0,
        infer_shift: float = 5.0,
        num_train_timesteps: int = 1000,
        student_steps: int = 2,
        trajectory_control_scale: float = 1.0,
        discriminator_layer_indices: Sequence[int] = (13, 21, 29),
        discriminator_hidden_dim: int = 1024,
        gan_g_weight: float = 1.0e-2,
        gan_d_weight: float = 1.0e-2,
        diffusion_weight_start: float = 0.1,
        diffusion_weight_end: float = 0.6,
        diffusion_weight_steps: int = 2000,
        min_score_timestep: float = 20.0,
        max_score_timestep: float = 980.0,
    ):
        super().__init__()
        self.generator = generator
        self.trajectory_controlnet = trajectory_controlnet
        self.discriminator = VideoDiffusionDiscriminator(
            backbone=discriminator_backbone,
            hidden_dim=int(generator.hidden_dim),
            freq_dim=int(generator.freq_dim),
            trajectory_latent_dim=int(generator.in_dim),
            patch_size=generator.patch_size,
            layer_indices=discriminator_layer_indices,
            mlp_hidden_dim=int(discriminator_hidden_dim),
            concat_time_embedding=False,
        )
        self.vae = vae
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.train_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=num_train_timesteps,
            shift=train_shift,
        )
        self.infer_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=num_train_timesteps,
            shift=infer_shift,
        )
        self.student_steps = int(student_steps)
        self.trajectory_control_scale = float(trajectory_control_scale)
        self.gan_g_weight = float(gan_g_weight)
        self.gan_d_weight = float(gan_d_weight)
        self.diffusion_weight_start = float(diffusion_weight_start)
        self.diffusion_weight_end = float(diffusion_weight_end)
        self.diffusion_weight_steps = int(diffusion_weight_steps)
        self.min_score_timestep = float(min_score_timestep)
        self.max_score_timestep = float(max_score_timestep)
        if self.student_steps <= 0:
            raise ValueError(f"`student_steps` must be positive, got {self.student_steps}")
        self.to(self.device)
        self.set_trainable_modules(mode="both")

    def set_trainable_modules(self, mode: str = "generator") -> None:
        self.generator.eval()
        self.generator.requires_grad_(False)
        self.vae.eval()
        self.vae.requires_grad_(False)
        self.discriminator.backbone.eval()
        self.discriminator.backbone.requires_grad_(False)
        if mode == "both":
            self.trajectory_controlnet.train()
            self.trajectory_controlnet.requires_grad_(True)
            self.discriminator.set_classifier_trainable(True)
        elif mode == "generator":
            self.trajectory_controlnet.train()
            self.trajectory_controlnet.requires_grad_(True)
            self.discriminator.set_classifier_trainable(False)
        elif mode == "discriminator":
            self.trajectory_controlnet.eval()
            self.trajectory_controlnet.requires_grad_(False)
            self.discriminator.set_classifier_trainable(True)
        else:
            raise ValueError(f"Unsupported train mode: {mode}")

    def get_optimizer_param_groups(
        self,
        *,
        adapter_lr: float,
        discriminator_lr: float,
        weight_decay: float,
    ) -> list[dict[str, Any]]:
        return [
            {
                "params": [p for p in self.trajectory_controlnet.parameters() if p.requires_grad],
                "lr": float(adapter_lr),
                "weight_decay": float(weight_decay),
                "name": "trajectory_adapter",
            },
            {
                "params": list(self.discriminator.trainable_parameters()),
                "lr": float(discriminator_lr),
                "weight_decay": float(weight_decay),
                "name": "diffusion_discriminator",
            },
        ]

    def diffusion_weight(self, step: int) -> float:
        if self.diffusion_weight_steps <= 0 or step >= self.diffusion_weight_steps:
            return self.diffusion_weight_end
        ratio = max(float(step), 0.0) / float(self.diffusion_weight_steps)
        return self.diffusion_weight_start + (self.diffusion_weight_end - self.diffusion_weight_start) * ratio

    def sample_discriminator_timestep(self, batch_size: int, *, dtype: torch.dtype) -> torch.Tensor:
        """Sample uniform time, apply the training shift, then clamp as in FlashMotion."""
        timestep = self.train_scheduler.sample_training_t(
            batch_size=int(batch_size),
            device=self.device,
            dtype=dtype,
        )
        return timestep.clamp(self.min_score_timestep, self.max_score_timestep)

    def build_inputs(self, sample: dict[str, Any], *, tiled: bool = False) -> dict[str, Any]:
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError("FastAdapter training requires cached `context` and `context_mask`.")
        if "trajectory_mask" not in sample:
            raise ValueError("FastAdapter training requires `trajectory_mask`.")
        video = sample["video"]
        trajectory_mask = sample["trajectory_mask"]
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError(f"`sample['video']` must be [B,3,T,H,W], got {tuple(video.shape)}")
        if trajectory_mask.ndim != 5 or trajectory_mask.shape[1] != 1:
            raise ValueError(
                f"`sample['trajectory_mask']` must be [B,1,T,H,W], got {tuple(trajectory_mask.shape)}"
            )
        if trajectory_mask.shape[0] != video.shape[0] or trajectory_mask.shape[2:] != video.shape[2:]:
            raise ValueError(
                f"Trajectory mask shape {tuple(trajectory_mask.shape)} does not match video {tuple(video.shape)}"
            )
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        with torch.no_grad():
            input_latents = self.vae.encode(input_video, device=self.device, tiled=tiled)
        trajectory_video = trajectory_mask.to(device=self.device, dtype=torch.float32, non_blocking=True)
        trajectory_video = trajectory_video.clamp(0.0, 1.0).repeat(1, 3, 1, 1, 1)
        trajectory_video = trajectory_video.to(dtype=self.torch_dtype).mul(2.0).sub(1.0)
        with torch.no_grad():
            trajectory_latents = self.vae.encode(trajectory_video, device=self.device, tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                f"Trajectory latent shape must match video latent shape, got {tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}"
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        trajectory_control_gate = sample.get("trajectory_control_gate")
        if trajectory_control_gate is not None:
            trajectory_control_gate = self._prepare_trajectory_control_gate(
                trajectory_control_gate,
                num_video_frames=int(video.shape[2]),
                num_latent_frames=int(input_latents.shape[2]),
            )
        fuse_flag = bool(getattr(self.generator, "fuse_vae_embedding_in_latents", False))
        first_frame_latents = input_latents[:, :, 0:1].detach() if fuse_flag else None
        return {
            "input_latents": input_latents,
            "trajectory_latents": trajectory_latents,
            "first_frame_latents": first_frame_latents,
            "context": context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            "context_mask": context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True),
            "fuse_vae_embedding_in_latents": fuse_flag,
            "image_is_pad": image_is_pad,
            "trajectory_control_gate": trajectory_control_gate,
        }

    def _prepare_trajectory_control_gate(
        self,
        gate: torch.Tensor,
        *,
        num_video_frames: int,
        num_latent_frames: int,
    ) -> torch.Tensor:
        if gate.ndim == 5:
            if gate.shape[1] != 1 or gate.shape[3:] != (1, 1):
                raise ValueError(
                    "5D `trajectory_control_gate` must be [B,1,T,1,1], "
                    f"got {tuple(gate.shape)}."
                )
            gate = gate[:, 0, :, 0, 0]
        elif gate.ndim == 4:
            if gate.shape[2:] != (1, 1):
                raise ValueError(
                    "4D `trajectory_control_gate` must be [B,T,1,1], "
                    f"got {tuple(gate.shape)}."
                )
            gate = gate[:, :, 0, 0]
        elif gate.ndim == 1:
            gate = gate.unsqueeze(0)
        if gate.ndim != 2 or gate.shape[1] != num_video_frames:
            raise ValueError(
                "`trajectory_control_gate` must resolve to [B,T_video], "
                f"got {tuple(gate.shape)} for T_video={num_video_frames}."
            )
        gate = gate.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if not torch.isfinite(gate).all() or bool(((gate < 0.0) | (gate > 1.0)).any().item()):
            raise ValueError("`trajectory_control_gate` values must be finite and in [0, 1].")
        temporal_factor = int(self.vae.temporal_downsample_factor)
        if (num_video_frames - 1) % temporal_factor != 0:
            raise ValueError(
                f"Cannot align T_video={num_video_frames} with temporal factor={temporal_factor}."
            )
        first = gate[:, :1]
        future = gate[:, 1:].reshape(gate.shape[0], -1, temporal_factor).amin(dim=2)
        latent_gate = torch.cat([first, future], dim=1)
        if latent_gate.shape[1] != num_latent_frames:
            raise ValueError(
                f"Latent trajectory gate has {latent_gate.shape[1]} frames, expected {num_latent_frames}."
            )
        return latent_gate

    @staticmethod
    def _gate_control_residuals(
        residuals: list[torch.Tensor],
        gate: Optional[torch.Tensor],
        *,
        tokens_per_frame: int,
    ) -> list[torch.Tensor]:
        if gate is None:
            return residuals
        token_gate = gate.repeat_interleave(tokens_per_frame, dim=1).unsqueeze(-1)
        return [
            residual * token_gate.to(device=residual.device, dtype=residual.dtype)
            for residual in residuals
        ]

    @staticmethod
    def _active_control_samples(
        gate: Optional[torch.Tensor],
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if gate is None:
            return torch.ones(batch_size, device=device, dtype=torch.bool)
        if gate.ndim != 2 or gate.shape[0] != batch_size:
            raise ValueError(
                "Latent trajectory gate must be [B,T], "
                f"got {tuple(gate.shape)} for batch={batch_size}."
            )
        return gate.amax(dim=1) > 0.0

    def _controlled_velocity(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        trajectory_latents: torch.Tensor,
        trajectory_control_gate: Optional[torch.Tensor],
        *,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        pre = self.generator.pre_dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        self_attn_mask = self.generator.build_video_to_video_mask(
            video_seq_len=pre["tokens"].shape[1],
            video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
            device=pre["tokens"].device,
        ) if self.generator.video_attention_mask_mode != "bidirectional" else None
        conditioning_mode = getattr(
            self.trajectory_controlnet,
            "conditioning_mode",
            TRAJECTORY_VIDEO_CONTEXT,
        )
        if conditioning_mode == TRAJECTORY_ONLY:
            residuals = self.trajectory_controlnet(
                trajectory_latents=trajectory_latents,
                timestep=timestep.detach(),
            )
        elif conditioning_mode == TRAJECTORY_VIDEO_CONTEXT:
            residuals = self.trajectory_controlnet(
                video_latents=latents.detach(),
                trajectory_latents=trajectory_latents,
                timestep=timestep.detach(),
                context=pre["context"].detach(),
                context_mask=pre["context_mask"].detach(),
                self_attn_mask=self_attn_mask,
            )
        else:
            raise ValueError(
                f"Unsupported trajectory adapter conditioning mode: {conditioning_mode!r}."
            )
        residuals = self._gate_control_residuals(
            residuals,
            trajectory_control_gate,
            tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
        )
        x_tokens = pre["tokens"]
        for layer_idx, block in enumerate(self.generator.blocks):
            x_tokens = gradient_checkpoint_forward(
                block,
                bool(getattr(self.generator, "use_gradient_checkpointing", False))
                and torch.is_grad_enabled()
                and x_tokens.requires_grad,
                x_tokens,
                pre["context"],
                pre["t_mod"],
                pre["freqs"],
                context_mask=pre["context_mask"],
                self_attn_mask=self_attn_mask,
            )
            x_tokens = x_tokens + float(self.trajectory_control_scale) * residuals[layer_idx].to(
                device=x_tokens.device,
                dtype=x_tokens.dtype,
            )
        return self.generator.post_dit(x_tokens, pre)

    def _sample_fast_denoising_input(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        clean = inputs["input_latents"]
        batch_size = int(clean.shape[0])
        timesteps, _ = self.infer_scheduler.build_inference_schedule(
            num_inference_steps=self.student_steps,
            device=self.device,
            dtype=clean.dtype,
        )
        idx = torch.randint(0, timesteps.shape[0], (batch_size,), device=self.device)
        timestep = timesteps[idx].to(device=self.device, dtype=clean.dtype)
        noise = torch.randn_like(clean)
        noisy = self.train_scheduler.add_noise(clean, noise, timestep)
        first_frame = inputs["first_frame_latents"]
        if first_frame is not None:
            noisy = noisy.clone()
            noisy[:, :, 0:1] = first_frame
        return {
            "noisy": noisy,
            "noise": noise,
            "timestep": timestep,
        }

    def rollout_generator(
        self,
        *,
        input_latents: torch.Tensor,
        trajectory_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        trajectory_control_gate: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        initial_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if num_steps is None:
            num_steps = self.student_steps
        if initial_latents is None:
            latents = torch.randn_like(input_latents)
        else:
            if initial_latents.shape != input_latents.shape:
                raise ValueError(
                    f"`initial_latents` shape mismatch: {tuple(initial_latents.shape)} vs {tuple(input_latents.shape)}"
                )
            latents = initial_latents.to(device=self.device, dtype=self.torch_dtype)
        if first_frame_latents is not None:
            latents = latents.clone()
            latents[:, :, 0:1] = first_frame_latents

        timesteps, deltas = self.infer_scheduler.build_inference_schedule(
            num_inference_steps=int(num_steps),
            device=self.device,
            dtype=latents.dtype,
        )
        batch_size = int(latents.shape[0])
        for step_t, step_delta in zip(timesteps, deltas):
            timestep = step_t.expand(batch_size).to(device=self.device, dtype=latents.dtype)
            velocity = self._controlled_velocity(
                latents,
                timestep,
                context,
                context_mask,
                trajectory_latents,
                trajectory_control_gate,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            )
            latents = self.infer_scheduler.step(velocity, step_delta, latents)
            if first_frame_latents is not None:
                latents = latents.clone()
                latents[:, :, 0:1] = first_frame_latents
        return latents

    @torch.no_grad()
    def infer_latents(
        self,
        *,
        input_latents: torch.Tensor,
        trajectory_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        trajectory_control_gate: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        initial_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.rollout_generator(
            input_latents=input_latents,
            trajectory_latents=trajectory_latents,
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=bool(getattr(self.generator, "fuse_vae_embedding_in_latents", False)),
            trajectory_control_gate=trajectory_control_gate,
            num_steps=self.student_steps if num_steps is None else int(num_steps),
            initial_latents=initial_latents,
        )

    def generator_loss(self, sample: dict[str, Any], *, global_step: int = 0, tiled: bool = False):
        self.set_trainable_modules(mode="generator")
        inputs = self.build_inputs(sample, tiled=tiled)
        denoise = self._sample_fast_denoising_input(inputs)
        pred_velocity = self._controlled_velocity(
            denoise["noisy"],
            denoise["timestep"],
            inputs["context"],
            inputs["context_mask"],
            inputs["trajectory_latents"],
            inputs["trajectory_control_gate"],
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        first_frame = inputs["first_frame_latents"]
        fake_x0 = self._flow_x0_prediction(
            pred_velocity,
            denoise["noisy"],
            denoise["timestep"],
            num_train_timesteps=self.train_scheduler.num_train_timesteps,
        )
        if first_frame is not None:
            fake_x0 = fake_x0.clone()
            fake_x0[:, :, 0:1] = first_frame
        diffusion_pred = fake_x0[:, :, 1:] if first_frame is not None else fake_x0
        diffusion_target = (
            inputs["input_latents"][:, :, 1:]
            if first_frame is not None
            else inputs["input_latents"]
        )
        active_samples = self._active_control_samples(
            inputs["trajectory_control_gate"],
            batch_size=int(fake_x0.shape[0]),
            device=fake_x0.device,
        )
        if bool(active_samples.any().item()):
            image_is_pad = inputs["image_is_pad"]
            diffusion_loss = self._masked_video_mse(
                diffusion_pred[active_samples],
                diffusion_target[active_samples],
                None if image_is_pad is None else image_is_pad[active_samples],
                temporal_downsample_factor=int(self.vae.temporal_downsample_factor),
                include_initial_video_step=first_frame is None,
            )
        else:
            diffusion_loss = fake_x0.sum() * 0.0

        critic_t = self.sample_discriminator_timestep(
            fake_x0.shape[0],
            dtype=fake_x0.dtype,
        )
        critic_noise = torch.randn_like(fake_x0)
        noisy_fake = self.train_scheduler.add_noise(fake_x0, critic_noise, critic_t)
        if first_frame is not None:
            noisy_fake = noisy_fake.clone()
            noisy_fake[:, :, 0:1] = first_frame
        fake_logit = self.discriminator(
            latents=noisy_fake,
            trajectory_latents=inputs["trajectory_latents"],
            timestep=critic_t,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        if bool(active_samples.any().item()):
            active_fake_logit = fake_logit[active_samples]
            gan_g_loss = F.softplus(-active_fake_logit.float()).mean() * self.gan_g_weight
            fake_logit_mean = active_fake_logit.detach().float().mean()
        else:
            gan_g_loss = fake_logit.float().sum() * 0.0
            fake_logit_mean = fake_logit.detach().float().new_zeros(())
        diffusion_scale = self.diffusion_weight(global_step)
        total = gan_g_loss + diffusion_loss * diffusion_scale
        return total, {
            "loss_stage3_generator": float(total.detach().item()),
            "loss_stage3_diffusion": float(diffusion_loss.detach().item()),
            "loss_stage3_gan_g": float(gan_g_loss.detach().item()),
            "diffusion_loss_scale": float(diffusion_scale),
            "fake_logit_g": float(fake_logit_mean.item()),
            "adapter_control_active_fraction": float(active_samples.float().mean().item()),
        }

    def discriminator_loss(self, sample: dict[str, Any], *, tiled: bool = False):
        self.set_trainable_modules(mode="discriminator")
        inputs = self.build_inputs(sample, tiled=tiled)
        denoise = self._sample_fast_denoising_input(inputs)
        first_frame = inputs["first_frame_latents"]
        with torch.no_grad():
            pred_velocity = self._controlled_velocity(
                denoise["noisy"],
                denoise["timestep"],
                inputs["context"],
                inputs["context_mask"],
                inputs["trajectory_latents"],
                inputs["trajectory_control_gate"],
                fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            )
            fake_x0 = self._flow_x0_prediction(
                pred_velocity,
                denoise["noisy"],
                denoise["timestep"],
                num_train_timesteps=self.train_scheduler.num_train_timesteps,
            )
            if first_frame is not None:
                fake_x0 = fake_x0.clone()
                fake_x0[:, :, 0:1] = first_frame
        real_x0 = inputs["input_latents"]
        critic_t = self.sample_discriminator_timestep(
            real_x0.shape[0],
            dtype=real_x0.dtype,
        )
        critic_noise = torch.randn_like(real_x0)
        noisy_real = self.train_scheduler.add_noise(real_x0, critic_noise, critic_t)
        noisy_fake = self.train_scheduler.add_noise(fake_x0.detach(), critic_noise, critic_t)
        if first_frame is not None:
            noisy_real = noisy_real.clone()
            noisy_fake = noisy_fake.clone()
            noisy_real[:, :, 0:1] = first_frame
            noisy_fake[:, :, 0:1] = first_frame
        real_logit = self.discriminator(
            latents=noisy_real,
            trajectory_latents=inputs["trajectory_latents"],
            timestep=critic_t,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        fake_logit = self.discriminator(
            latents=noisy_fake,
            trajectory_latents=inputs["trajectory_latents"],
            timestep=critic_t,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        active_samples = self._active_control_samples(
            inputs["trajectory_control_gate"],
            batch_size=int(real_x0.shape[0]),
            device=real_x0.device,
        )
        if bool(active_samples.any().item()):
            active_real_logit = real_logit[active_samples]
            active_fake_logit = fake_logit[active_samples]
            gan_d_loss = (
                F.softplus(-active_real_logit.float()).mean()
                + F.softplus(active_fake_logit.float()).mean()
            ) * self.gan_d_weight
            real_logit_mean = active_real_logit.detach().float().mean()
            fake_logit_mean = active_fake_logit.detach().float().mean()
        else:
            gan_d_loss = (real_logit.float().sum() + fake_logit.float().sum()) * 0.0
            real_logit_mean = real_logit.detach().float().new_zeros(())
            fake_logit_mean = fake_logit.detach().float().new_zeros(())
        return gan_d_loss, {
            "loss_stage3_discriminator": float(gan_d_loss.detach().item()),
            "real_logit": float(real_logit_mean.item()),
            "fake_logit": float(fake_logit_mean.item()),
            "discriminator_control_active_fraction": float(active_samples.float().mean().item()),
        }

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: Optional[int] = None,
        fast_generator_checkpoint: Optional[str] = None,
        include_generator: bool = False,
        adapter_lr: Optional[float] = None,
        discriminator_lr: Optional[float] = None,
        adapter_update_ratio: Optional[int] = None,
        stage3_require_active_control: Optional[bool] = None,
        stage3_active_control_max_draws: Optional[int] = None,
    ) -> None:
        payload: dict[str, Any] = {
            "architecture_version": getattr(
                self.trajectory_controlnet,
                "ARCHITECTURE_VERSION",
                WanTrajectoryControlNet.ARCHITECTURE_VERSION,
            ),
            "conditioning_mode": getattr(
                self.trajectory_controlnet,
                "conditioning_mode",
                TRAJECTORY_VIDEO_CONTEXT,
            ),
            "trajectory_controlnet": _detach_cpu_state_dict(self.trajectory_controlnet),
            "trajectory_controlnet_config": self.trajectory_controlnet.to_config(),
            "discriminator_classifier": _detach_cpu_state_dict(self.discriminator.classifier),
            "discriminator_head": self.discriminator.head_state_dict(),
            "student_steps": self.student_steps,
            "trajectory_control_scale": self.trajectory_control_scale,
            "fast_generator_checkpoint": fast_generator_checkpoint,
            "gan_g_weight": self.gan_g_weight,
            "gan_d_weight": self.gan_d_weight,
            "diffusion_weight_start": self.diffusion_weight_start,
            "diffusion_weight_end": self.diffusion_weight_end,
            "diffusion_weight_steps": self.diffusion_weight_steps,
            "adapter_lr": adapter_lr,
            "discriminator_lr": discriminator_lr,
            "adapter_update_ratio": adapter_update_ratio,
            "stage3_require_active_control": stage3_require_active_control,
            "stage3_active_control_max_draws": stage3_active_control_max_draws,
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if include_generator:
            payload["generator"] = _detach_cpu_state_dict(self.generator)
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path, *, load_discriminator: bool = True) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu")
        state_dict = _extract_trajectory_state_dict(payload)
        if state_dict is None:
            raise ValueError(f"Checkpoint has no trajectory ControlNet state: {path}")
        validate_checkpoint_conditioning_mode(self.trajectory_controlnet, payload, state_dict)
        self.trajectory_controlnet.load_state_dict(state_dict, strict=True)
        if load_discriminator and isinstance(payload, dict):
            if "discriminator_head" in payload:
                self.discriminator.load_head_state_dict(payload["discriminator_head"], strict=False)
            elif "discriminator_classifier" in payload:
                self.discriminator.load_head_state_dict(payload, strict=False)
        if isinstance(payload, dict) and "generator" in payload:
            self.generator.load_state_dict(payload["generator"], strict=False)
        return payload


def build_video_dmd_stage2_model(
    *,
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config: dict[str, Any],
    tokenizer_max_len: int = 128,
    load_text_encoder: bool = False,
    redirect_common_files: bool = True,
    teacher_checkpoint: Optional[str] = None,
    init_checkpoint: Optional[str] = None,
    init_load_critic: bool = True,
    train_shift: float = 5.0,
    infer_shift: float = 5.0,
    num_train_timesteps: int = 1000,
    student_steps: int = 2,
    teacher_eval_steps: int = 10,
    min_score_timestep: float = 20.0,
    max_score_timestep: float = 980.0,
    action_probe: Optional[dict[str, Any]] = None,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> VideoDMDStage2Model:
    action_probe = _as_plain_dict(action_probe)
    action_probe_enabled = bool(action_probe.get("enabled", False))
    if action_probe_enabled:
        if teacher_checkpoint not in (None, "", "null"):
            raise ValueError(
                "JOINT action-probe DMD uses `action_probe.joint_base_checkpoint` as its "
                "authoritative video teacher; set `teacher_checkpoint=null`."
            )
        required = (
            "joint_base_checkpoint",
            "joint_adapter_checkpoint",
            "action_dit_config",
            "trajectory_control_config",
            "proprio_dim",
            "action_scheduler",
        )
        missing = [key for key in required if action_probe.get(key) in (None, "", "null")]
        if missing:
            raise ValueError(f"JOINT action probe is missing config keys: {missing}.")
        from .fastwam import FastWAM

        action_scheduler = _as_plain_dict(action_probe["action_scheduler"])
        joint = FastWAM.from_wan22_pretrained(
            device=device,
            torch_dtype=model_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=int(tokenizer_max_len),
            load_text_encoder=bool(load_text_encoder),
            proprio_dim=int(action_probe["proprio_dim"]),
            redirect_common_files=bool(redirect_common_files),
            video_dit_config=video_dit_config,
            action_dit_config=_as_plain_dict(action_probe["action_dit_config"]),
            action_dit_pretrained_path=None,
            skip_dit_load_from_pretrain=True,
            mot_checkpoint_mixed_attn=bool(action_probe.get("mot_checkpoint_mixed_attn", True)),
            video_train_shift=float(train_shift),
            video_infer_shift=float(infer_shift),
            video_num_train_timesteps=int(num_train_timesteps),
            action_train_shift=float(action_scheduler.get("train_shift", 5.0)),
            action_infer_shift=float(action_scheduler.get("infer_shift", 5.0)),
            action_num_train_timesteps=int(action_scheduler.get("num_train_timesteps", 1000)),
            trajectory_control_config=_as_plain_dict(action_probe["trajectory_control_config"]),
            trajectory_control_scale=float(action_probe.get("trajectory_control_scale", 1.0)),
            action_video_attention_mode="all_video",
        )
        base_checkpoint = str(action_probe["joint_base_checkpoint"])
        adapter_checkpoint = str(action_probe["joint_adapter_checkpoint"])
        joint.load_checkpoint(base_checkpoint, optimizer=None)
        joint.load_checkpoint(adapter_checkpoint, optimizer=None)
        if joint.trajectory_controlnet is None:
            raise RuntimeError("JOINT probe construction did not create a trajectory ControlNet.")

        generator = joint.video_expert
        real_score = copy.deepcopy(generator)
        fake_score = copy.deepcopy(generator)
        student_controlnet = joint.trajectory_controlnet
        model = VideoDMDStage2Model(
            generator=generator,
            real_score=real_score,
            fake_score=fake_score,
            vae=joint.vae,
            action_expert=joint.action_expert,
            student_mot=joint.mot,
            proprio_encoder=joint.proprio_encoder,
            student_controlnet=student_controlnet,
            real_controlnet=copy.deepcopy(student_controlnet),
            fake_controlnet=copy.deepcopy(student_controlnet),
            device=device,
            torch_dtype=model_dtype,
            train_shift=train_shift,
            infer_shift=infer_shift,
            num_train_timesteps=num_train_timesteps,
            student_steps=student_steps,
            teacher_eval_steps=teacher_eval_steps,
            min_score_timestep=min_score_timestep,
            max_score_timestep=max_score_timestep,
            action_train_shift=float(action_scheduler.get("train_shift", 5.0)),
            action_infer_shift=float(action_scheduler.get("infer_shift", 5.0)),
            action_num_train_timesteps=int(action_scheduler.get("num_train_timesteps", 1000)),
            action_fm_weight=float(action_probe.get("fm_weight", 0.0)),
            trajectory_control_scale=float(action_probe.get("trajectory_control_scale", 1.0)),
            action_probe_enabled=True,
            probe_metadata={
                "joint_base_checkpoint": base_checkpoint,
                "joint_adapter_checkpoint": adapter_checkpoint,
                "schedule": {"video": int(student_steps), "action": int(student_steps)},
                "gradient_target_ratio": float(action_probe.get("gradient_target_ratio", 0.25)),
            },
        )
        if init_checkpoint not in (None, "", "null"):
            model.load_checkpoint(str(init_checkpoint), load_critic=bool(init_load_critic))
        return model

    components = load_wan22_ti2v_5b_components(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        redirect_common_files=bool(redirect_common_files),
        dit_config=video_dit_config,
        load_text_encoder=bool(load_text_encoder),
    )
    generator = components.dit
    if teacher_checkpoint not in (None, "", "null"):
        load_video_dit_checkpoint(
            generator,
            str(teacher_checkpoint),
            strict=False,
            allow_adapter_only=True,
        )

    real_score = copy.deepcopy(generator)
    fake_score = copy.deepcopy(generator)
    model = VideoDMDStage2Model(
        generator=generator,
        real_score=real_score,
        fake_score=fake_score,
        vae=components.vae,
        device=device,
        torch_dtype=model_dtype,
        train_shift=train_shift,
        infer_shift=infer_shift,
        num_train_timesteps=num_train_timesteps,
        student_steps=student_steps,
        teacher_eval_steps=teacher_eval_steps,
        min_score_timestep=min_score_timestep,
        max_score_timestep=max_score_timestep,
    )
    if init_checkpoint not in (None, "", "null"):
        model.load_checkpoint(str(init_checkpoint), load_critic=bool(init_load_critic))
    return model


def build_video_fastadapter_stage3_model(
    *,
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config: dict[str, Any],
    trajectory_control_config: dict[str, Any],
    tokenizer_max_len: int = 128,
    load_text_encoder: bool = False,
    redirect_common_files: bool = True,
    fast_generator_checkpoint: str,
    slow_adapter_checkpoint: str,
    discriminator_checkpoint: Optional[str] = None,
    train_shift: float = 5.0,
    infer_shift: float = 5.0,
    num_train_timesteps: int = 1000,
    student_steps: int = 2,
    trajectory_control_scale: float = 1.0,
    discriminator_layer_indices: Sequence[int] = (13, 21, 29),
    discriminator_hidden_dim: int = 3072,
    gan_g_weight: float = 1.0e-2,
    gan_d_weight: float = 1.0e-2,
    diffusion_weight_start: float = 0.1,
    diffusion_weight_end: float = 0.6,
    diffusion_weight_steps: int = 2000,
    min_score_timestep: float = 20.0,
    max_score_timestep: float = 980.0,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> VideoFastAdapterStage3Model:
    components = load_wan22_ti2v_5b_components(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        redirect_common_files=bool(redirect_common_files),
        dit_config=video_dit_config,
        load_text_encoder=bool(load_text_encoder),
    )
    generator = components.dit
    load_video_dit_checkpoint(generator, fast_generator_checkpoint, strict=False)
    discriminator_backbone = copy.deepcopy(generator)
    if discriminator_checkpoint not in (None, "", "null"):
        load_video_dit_checkpoint(discriminator_backbone, str(discriminator_checkpoint), strict=False)

    trajectory_config = _as_plain_dict(trajectory_control_config)
    if "conditioning_mode" not in trajectory_config:
        raise ValueError(
            "`trajectory_control_config.conditioning_mode` is required. Use "
            "`trajectory_only` for FlashMotion or `trajectory_video_context` "
            "for legacy baseline checkpoints."
        )
    trajectory_config.setdefault("video_latent_dim", int(video_dit_config["in_dim"]))
    trajectory_config.setdefault("trajectory_latent_dim", int(video_dit_config["in_dim"]))
    trajectory_config.setdefault("output_dim", int(video_dit_config["hidden_dim"]))
    trajectory_config.setdefault("context_dim", int(video_dit_config["hidden_dim"]))
    trajectory_config.setdefault("freq_dim", int(video_dit_config["freq_dim"]))
    trajectory_config.setdefault("patch_size", video_dit_config["patch_size"])
    trajectory_config.setdefault("num_layers", int(video_dit_config["num_layers"]))
    generator_mask_mode = str(video_dit_config.get("video_attention_mask_mode", "bidirectional"))
    adapter_mask_mode = trajectory_config.setdefault(
        "video_attention_mask_mode", generator_mask_mode
    )
    if str(adapter_mask_mode) != generator_mask_mode:
        raise ValueError(
            "Trajectory adapter and Generator must use the same "
            "`video_attention_mask_mode`, got "
            f"{adapter_mask_mode!r} and {generator_mask_mode!r}."
        )
    trajectory_controlnet = WanTrajectoryControlNet(**trajectory_config).to(device=device, dtype=model_dtype)
    load_trajectory_checkpoint(trajectory_controlnet, slow_adapter_checkpoint, strict=True)

    return VideoFastAdapterStage3Model(
        generator=generator,
        discriminator_backbone=discriminator_backbone,
        trajectory_controlnet=trajectory_controlnet,
        vae=components.vae,
        device=device,
        torch_dtype=model_dtype,
        train_shift=train_shift,
        infer_shift=infer_shift,
        num_train_timesteps=num_train_timesteps,
        student_steps=student_steps,
        trajectory_control_scale=trajectory_control_scale,
        discriminator_layer_indices=discriminator_layer_indices,
        discriminator_hidden_dim=discriminator_hidden_dim,
        gan_g_weight=gan_g_weight,
        gan_d_weight=gan_d_weight,
        diffusion_weight_start=diffusion_weight_start,
        diffusion_weight_end=diffusion_weight_end,
        diffusion_weight_steps=diffusion_weight_steps,
        min_score_timestep=min_score_timestep,
        max_score_timestep=max_score_timestep,
    )

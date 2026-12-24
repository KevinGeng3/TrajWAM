from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from trajwam.utils.logging_config import get_logger
from trajwam.models.trajectory import WanTrajectoryControlNet
from trajwam.models.trajectory.wan_trajectory_controlnet import (
    TRAJECTORY_ONLY,
    TRAJECTORY_VIDEO_CONTEXT,
    validate_checkpoint_conditioning_mode,
)

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


def _optional_float(value: Any) -> Optional[float]:
    if value in (None, "", "null", "None"):
        return None
    return float(value)


class FastWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        trajectory_controlnet: Optional[WanTrajectoryControlNet] = None,
        trajectory_control_scale: float = 1.0,
        train_action_dit_with_trajectory_control: bool = False,
        train_video_dit_with_trajectory_control: bool = False,
        freeze_trajectory_controlnet_during_action_training: bool = False,
        video_cond_noise_prob: float = 0.5,
        action_lora_config: Optional[dict[str, Any]] = None,
        video_lora_config: Optional[dict[str, Any]] = None,
        action_video_attention_mode: str = "first_frame",
        idm_action_conditioning_with_trajectory_control: bool = False,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.trajectory_controlnet = trajectory_controlnet
        self.trajectory_control_scale = float(trajectory_control_scale)
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.train_action_dit_with_trajectory_control = bool(train_action_dit_with_trajectory_control)
        self.train_video_dit_with_trajectory_control = bool(train_video_dit_with_trajectory_control)
        self.freeze_trajectory_controlnet_during_action_training = bool(
            freeze_trajectory_controlnet_during_action_training
        )
        self.video_cond_noise_prob = float(video_cond_noise_prob)
        if not 0.0 <= self.video_cond_noise_prob <= 1.0:
            raise ValueError(
                "`video_cond_noise_prob` must be in [0, 1], "
                f"got {self.video_cond_noise_prob}."
            )
        self.action_lora_config = ActionDiT.normalize_lora_config(action_lora_config)
        self.train_action_lora_with_trajectory_control = self.action_lora_config is not None
        self.action_cd_full_student_mode = False
        self.video_lora_config = self.video_expert.normalize_lora_config(video_lora_config)
        self.train_video_lora_with_trajectory_control = self.video_lora_config is not None
        self.action_video_attention_mode = self._normalize_action_video_attention_mode(action_video_attention_mode)
        self.idm_action_conditioning_with_trajectory_control = bool(
            idm_action_conditioning_with_trajectory_control
        )
        if self.idm_action_conditioning_with_trajectory_control and self.trajectory_controlnet is None:
            raise ValueError(
                "`idm_action_conditioning_with_trajectory_control=true` requires a trajectory ControlNet."
            )
        if self.freeze_trajectory_controlnet_during_action_training:
            if self.trajectory_controlnet is None:
                raise ValueError(
                    "`freeze_trajectory_controlnet_during_action_training=true` requires a "
                    "trajectory ControlNet."
                )
            if not (
                self.train_action_dit_with_trajectory_control
                or self.train_action_lora_with_trajectory_control
            ):
                raise ValueError(
                    "`freeze_trajectory_controlnet_during_action_training=true` requires "
                    "either full ActionDiT training or an enabled `action_lora_config`."
                )
        logger.info(
            "IDM action conditioning with trajectory ControlNet: %s",
            self.idm_action_conditioning_with_trajectory_control,
        )
        logger.info(
            "IDM teacher-forcing video noise probability: %.3f; freeze trajectory ControlNet: %s",
            self.video_cond_noise_prob,
            self.freeze_trajectory_controlnet_during_action_training,
        )
        if self.action_lora_config is not None:
            self.action_expert.apply_lora(self.action_lora_config)
            if self.train_action_dit_with_trajectory_control:
                logger.warning(
                    "`action_lora_config` is set together with "
                    "`train_action_dit_with_trajectory_control=true`; only LoRA "
                    "parameters will be trainable for ActionDiT."
                )
        if self.video_lora_config is not None:
            self.video_expert.apply_lora(self.video_lora_config)
        if (
            (self.train_action_dit_with_trajectory_control or self.train_action_lora_with_trajectory_control)
            and self.loss_lambda_action == 0.0
        ):
            logger.warning(
                "ActionDiT training is enabled but `loss_lambda_action=0`; "
                "ActionDiT trainable parameters will receive no action-loss gradient."
            )

        self.to(self.device)

    @staticmethod
    def _normalize_action_video_attention_mode(mode: str) -> str:
        mode_key = str(mode).strip().lower()
        aliases = {
            "first": "first_frame",
            "first_frame": "first_frame",
            "first-frame": "first_frame",
            "fastwam": "first_frame",
            "all": "all_video",
            "all_video": "all_video",
            "all-video": "all_video",
            "future": "all_video",
            "slow": "all_video",
        }
        normalized = aliases.get(mode_key, mode_key)
        if normalized not in {"first_frame", "all_video"}:
            raise ValueError(
                "`action_video_attention_mode` must be one of first_frame/all_video, "
                f"got {mode!r}."
            )
        return normalized

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        trajectory_control_config: Optional[dict[str, Any]] = None,
        trajectory_control_scale: float = 1.0,
        train_action_dit_with_trajectory_control: bool = False,
        train_video_dit_with_trajectory_control: bool = False,
        freeze_trajectory_controlnet_during_action_training: bool = False,
        video_cond_noise_prob: float = 0.5,
        action_lora_config: Optional[dict[str, Any]] = None,
        video_lora_config: Optional[dict[str, Any]] = None,
        action_video_attention_mode: str = "first_frame",
        idm_action_conditioning_with_trajectory_control: bool = False,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for FastWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for FastWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )
        trajectory_controlnet = None
        if trajectory_control_config is not None:
            trajectory_control_config = dict(trajectory_control_config)
            if "conditioning_mode" not in trajectory_control_config:
                raise ValueError(
                    "`trajectory_control_config.conditioning_mode` is required. Use "
                    "`trajectory_only` for FlashMotion or `trajectory_video_context` "
                    "for legacy baseline checkpoints."
                )
            trajectory_control_config.setdefault("video_latent_dim", int(video_dit_config["in_dim"]))
            trajectory_control_config.setdefault("trajectory_latent_dim", int(video_dit_config["in_dim"]))
            trajectory_control_config.setdefault("output_dim", int(video_dit_config["hidden_dim"]))
            trajectory_control_config.setdefault("context_dim", int(video_dit_config["hidden_dim"]))
            trajectory_control_config.setdefault("freq_dim", int(video_dit_config["freq_dim"]))
            trajectory_control_config.setdefault("patch_size", video_dit_config["patch_size"])
            trajectory_control_config.setdefault("num_layers", int(video_dit_config["num_layers"]))
            generator_mask_mode = str(
                video_dit_config.get("video_attention_mask_mode", "bidirectional")
            )
            adapter_mask_mode = trajectory_control_config.setdefault(
                "video_attention_mask_mode", generator_mask_mode
            )
            if str(adapter_mask_mode) != generator_mask_mode:
                raise ValueError(
                    "Trajectory adapter and Generator must use the same "
                    "`video_attention_mask_mode`, got "
                    f"{adapter_mask_mode!r} and {generator_mask_mode!r}."
                )
            trajectory_controlnet = WanTrajectoryControlNet(**trajectory_control_config)
            trajectory_controlnet.to(device=torch.device(device), dtype=torch_dtype)

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            trajectory_controlnet=trajectory_controlnet,
            trajectory_control_scale=trajectory_control_scale,
            train_action_dit_with_trajectory_control=train_action_dit_with_trajectory_control,
            train_video_dit_with_trajectory_control=train_video_dit_with_trajectory_control,
            freeze_trajectory_controlnet_during_action_training=(
                freeze_trajectory_controlnet_during_action_training
            ),
            video_cond_noise_prob=video_cond_noise_prob,
            action_lora_config=action_lora_config,
            video_lora_config=video_lora_config,
            action_video_attention_mode=action_video_attention_mode,
            idm_action_conditioning_with_trajectory_control=(
                idm_action_conditioning_with_trajectory_control
            ),
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        if trajectory_controlnet is not None:
            model.model_paths["trajectory_controlnet"] = "TRAIN_FROM_SCRATCH"
        return model

    def _run_trajectory_controlnet(
        self,
        *,
        video_latents: torch.Tensor,
        trajectory_latents: torch.Tensor,
        timestep: torch.Tensor,
        video_pre: dict[str, Any],
        trajectory_control_gate: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        if self.trajectory_controlnet is None:
            raise ValueError("`trajectory_controlnet` is disabled.")
        conditioning_mode = getattr(
            self.trajectory_controlnet,
            "conditioning_mode",
            TRAJECTORY_VIDEO_CONTEXT,
        )
        if conditioning_mode == TRAJECTORY_ONLY:
            residuals = self.trajectory_controlnet(
                trajectory_latents=trajectory_latents,
                timestep=timestep,
            )
        elif conditioning_mode == TRAJECTORY_VIDEO_CONTEXT:
            video_self_attn_mask = self.video_expert.build_video_to_video_mask(
                video_seq_len=video_pre["tokens"].shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
            )
            residuals = self.trajectory_controlnet(
                video_latents=video_latents,
                trajectory_latents=trajectory_latents,
                timestep=timestep,
                context=video_pre["context"].detach(),
                context_mask=video_pre["context_mask"].detach(),
                self_attn_mask=video_self_attn_mask,
            )
        else:
            raise ValueError(
                f"Unsupported trajectory adapter conditioning mode: {conditioning_mode!r}."
            )
        return FastWAM._gate_trajectory_control_residuals(
            residuals,
            trajectory_control_gate=trajectory_control_gate,
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        )

    @staticmethod
    def _gate_trajectory_control_residuals(
        residuals: list[torch.Tensor],
        *,
        trajectory_control_gate: Optional[torch.Tensor],
        video_tokens_per_frame: int,
    ) -> list[torch.Tensor]:
        """Apply a latent-frame gate to ControlNet residuals before MoT injection."""
        if trajectory_control_gate is None:
            return residuals
        if trajectory_control_gate.ndim == 1:
            trajectory_control_gate = trajectory_control_gate.unsqueeze(0)
        if trajectory_control_gate.ndim != 2:
            raise ValueError(
                "`trajectory_control_gate` must be [B,F] or [F] in latent-frame space, "
                f"got {tuple(trajectory_control_gate.shape)}."
            )
        if video_tokens_per_frame <= 0:
            raise ValueError(
                f"`video_tokens_per_frame` must be positive, got {video_tokens_per_frame}."
            )
        if not residuals:
            return residuals

        batch_size, video_seq_len, _ = residuals[0].shape
        if video_seq_len % video_tokens_per_frame != 0:
            raise ValueError(
                "Control residual sequence length must be divisible by tokens per frame, "
                f"got {video_seq_len} and {video_tokens_per_frame}."
            )
        num_latent_frames = video_seq_len // video_tokens_per_frame
        if tuple(trajectory_control_gate.shape) != (batch_size, num_latent_frames):
            raise ValueError(
                "`trajectory_control_gate` shape must match ControlNet batch/latent time, "
                f"got {tuple(trajectory_control_gate.shape)} vs {(batch_size, num_latent_frames)}."
            )
        gate = trajectory_control_gate.to(
            device=residuals[0].device,
            dtype=residuals[0].dtype,
        )
        if not torch.isfinite(gate).all():
            raise ValueError("`trajectory_control_gate` must contain only finite values.")
        if bool(((gate < 0.0) | (gate > 1.0)).any().item()):
            raise ValueError("`trajectory_control_gate` values must be in [0, 1].")
        token_gate = gate.repeat_interleave(video_tokens_per_frame, dim=1).unsqueeze(-1)
        gated = []
        for layer_idx, residual in enumerate(residuals):
            if residual.shape[:2] != (batch_size, video_seq_len):
                raise ValueError(
                    f"Control residual shape mismatch at layer {layer_idx}: "
                    f"got {tuple(residual.shape[:2])}, expected {(batch_size, video_seq_len)}."
                )
            gated.append(residual * token_gate.to(device=residual.device, dtype=residual.dtype))
        return gated

    def _prepare_trajectory_control_gate(
        self,
        trajectory_control_gate: torch.Tensor,
        *,
        num_video_frames: int,
        num_latent_frames: int,
    ) -> torch.Tensor:
        """Map a rendered-video frame gate onto the VAE latent time anchors."""
        if trajectory_control_gate.ndim == 5:
            if trajectory_control_gate.shape[1] != 1 or trajectory_control_gate.shape[3:] != (1, 1):
                raise ValueError(
                    "5D `trajectory_control_gate` must have shape [B,1,T,1,1], "
                    f"got {tuple(trajectory_control_gate.shape)}."
                )
            trajectory_control_gate = trajectory_control_gate[:, 0, :, 0, 0]
        if trajectory_control_gate.ndim == 1:
            trajectory_control_gate = trajectory_control_gate.unsqueeze(0)
        if trajectory_control_gate.ndim != 2:
            raise ValueError(
                "`trajectory_control_gate` must have shape [B,1,T,1,1], [B,T], or [T], "
                f"got {tuple(trajectory_control_gate.shape)}."
            )
        if trajectory_control_gate.shape[1] != num_video_frames:
            raise ValueError(
                "`trajectory_control_gate` time dimension must match inference video frames, "
                f"got {trajectory_control_gate.shape[1]} vs {num_video_frames}."
            )
        gate = trajectory_control_gate.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if not torch.isfinite(gate).all():
            raise ValueError("`trajectory_control_gate` must contain only finite values.")
        if bool(((gate < 0.0) | (gate > 1.0)).any().item()):
            raise ValueError("`trajectory_control_gate` values must be in [0, 1].")
        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(
                f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}."
            )
        if (num_video_frames - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `trajectory_control_gate` with latent frames: "
                f"num_video_frames={num_video_frames}, temporal_downsample_factor={temporal_factor}."
            )
        first_frame_gate = gate[:, :1]
        future_gate = gate[:, 1:].reshape(gate.shape[0], -1, temporal_factor).amin(dim=2)
        gate = torch.cat([first_frame_gate, future_gate], dim=1)
        if gate.shape[1] != num_latent_frames:
            raise ValueError(
                "VAE temporal gate mapping produced the wrong latent length, "
                f"got {gate.shape[1]} vs {num_latent_frames}."
            )
        return gate

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.trajectory_controlnet is not None:
            self.trajectory_controlnet.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        return self

    def set_trainable_modules(self):
        """Freeze the base model and expose only the intended training modules."""
        self.eval()
        self.requires_grad_(False)

        if self.action_cd_full_student_mode:
            self.mot.train()
            self.action_expert.train()
            self.action_expert.requires_grad_(True)
            if self.train_video_dit_with_trajectory_control:
                self.video_expert.train()
                self.video_expert.requires_grad_(True)
                if self.trajectory_controlnet is not None:
                    self.trajectory_controlnet.train()
                    self.trajectory_controlnet.requires_grad_(True)
            return

        if self.trajectory_controlnet is not None:
            if not self.freeze_trajectory_controlnet_during_action_training:
                self.trajectory_controlnet.train()
                self.trajectory_controlnet.requires_grad_(True)
            if (
                self.train_action_lora_with_trajectory_control
                or self.train_action_dit_with_trajectory_control
                or self.train_video_lora_with_trajectory_control
                or self.train_video_dit_with_trajectory_control
            ):
                self.mot.train()
                if self.train_video_dit_with_trajectory_control:
                    self.video_expert.train()
                    self.video_expert.requires_grad_(True)
                elif self.train_video_lora_with_trajectory_control:
                    self.video_expert.train()
                    self.video_expert.set_lora_trainable(True)
                else:
                    self.video_expert.eval()
                    self.video_expert.requires_grad_(False)

            if self.train_action_lora_with_trajectory_control:
                self.action_expert.train()
                self.action_expert.set_lora_trainable(True)
            elif self.train_action_dit_with_trajectory_control:
                self.action_expert.train()
                self.action_expert.requires_grad_(True)
            return

        if self.train_action_lora_with_trajectory_control:
            self.mot.train()
            if self.train_video_lora_with_trajectory_control:
                self.video_expert.train()
                self.video_expert.set_lora_trainable(True)
            else:
                self.video_expert.eval()
                self.video_expert.requires_grad_(False)
            self.action_expert.train()
            self.action_expert.set_lora_trainable(True)
            return

        self.dit.train()
        self.dit.requires_grad_(True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.train()
            self.proprio_encoder.requires_grad_(True)

    def get_trainable_parameters(self) -> list[nn.Parameter]:
        if self.action_cd_full_student_mode:
            params = list(self.action_expert.parameters())
            if self.train_video_dit_with_trajectory_control:
                params.extend(list(self.video_expert.parameters()))
                if self.trajectory_controlnet is not None:
                    params.extend(list(self.trajectory_controlnet.parameters()))
            return params

        if self.trajectory_controlnet is not None:
            params = (
                []
                if self.freeze_trajectory_controlnet_during_action_training
                else list(self.trajectory_controlnet.parameters())
            )
            if self.train_video_lora_with_trajectory_control:
                params.extend(list(self.video_expert.lora_parameters()))
            elif self.train_video_dit_with_trajectory_control:
                params.extend(list(self.video_expert.parameters()))
            if self.train_action_lora_with_trajectory_control:
                params.extend(list(self.action_expert.lora_parameters()))
            elif self.train_action_dit_with_trajectory_control:
                params.extend(list(self.action_expert.parameters()))
            return params

        if self.train_action_lora_with_trajectory_control:
            params = []
            if self.train_video_lora_with_trajectory_control:
                params.extend(list(self.video_expert.lora_parameters()))
            params.extend(list(self.action_expert.lora_parameters()))
            return params

        params = list(self.dit.parameters())
        if self.proprio_encoder is not None:
            params.extend(list(self.proprio_encoder.parameters()))
        return params

    def enable_action_cd_full_student(self) -> list[str]:
        merged = self.action_expert.merge_lora()
        self.action_lora_config = None
        self.train_action_lora_with_trajectory_control = False
        self.train_action_dit_with_trajectory_control = True
        self.action_cd_full_student_mode = True
        self.action_expert.to(device=self.device, dtype=self.torch_dtype)
        logger.info(
            "Enabled full ActionDiT student for action consistency distillation "
            "(merged_lora_modules=%d).",
            len(merged),
        )
        return merged

    def enable_joint_distill_student(self) -> list[str]:
        """Enable full video/action student updates for direct joint ablations.

        Action checkpoints may contain LoRA weights, so merge them before exposing
        the full ActionDiT. The video expert and trajectory adapter are enabled by
        the constructor flag used by the joint DMD/CD configs.
        """
        merged = self.enable_action_cd_full_student()
        self.train_video_dit_with_trajectory_control = True
        self.set_trainable_modules()
        logger.info(
            "Enabled joint video+action distillation student: video_dit=%s trajectory_controlnet=%s",
            self.train_video_dit_with_trajectory_control,
            self.trajectory_controlnet is not None,
        )
        return merged

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_trajectory_latents(
        self,
        trajectory_mask: torch.Tensor,
        *,
        tiled: bool = False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ) -> torch.Tensor:
        if trajectory_mask.ndim != 5:
            raise ValueError(
                f"`trajectory_mask` must be 5D [B,1,T,H,W], got {tuple(trajectory_mask.shape)}."
            )
        if trajectory_mask.shape[1] != 1:
            raise ValueError(
                f"`trajectory_mask` channel dimension must be 1, got {trajectory_mask.shape[1]}."
            )
        trajectory_video = trajectory_mask.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        trajectory_video = trajectory_video.clamp(0.0, 1.0).repeat(1, 3, 1, 1, 1)
        trajectory_video = trajectory_video.mul(2.0).sub(1.0)
        return self._encode_video_latents(
            trajectory_video,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "FastWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        trajectory_mask = None
        trajectory_control_gate = None
        if self.trajectory_controlnet is not None:
            if "trajectory_mask" not in sample:
                raise ValueError(
                    "`sample['trajectory_mask']` is required when `trajectory_controlnet` is enabled."
                )
            trajectory_mask = sample["trajectory_mask"]
            if trajectory_mask.ndim != 5:
                raise ValueError(
                    "`sample['trajectory_mask']` must be [B,1,T,H,W], "
                    f"got shape {tuple(trajectory_mask.shape)}."
                )
            if trajectory_mask.shape[0] != batch_size or trajectory_mask.shape[2] != num_frames:
                raise ValueError(
                    "`sample['trajectory_mask']` batch/time mismatch: "
                    f"got {tuple(trajectory_mask.shape)} vs video batch/time ({batch_size}, {num_frames})."
                )
            if trajectory_mask.shape[-2:] != (height, width):
                raise ValueError(
                    "`sample['trajectory_mask']` spatial shape must match video after dataset transforms, "
                    f"got {tuple(trajectory_mask.shape[-2:])} vs {(height, width)}."
                )
            trajectory_mask = trajectory_mask.to(device=self.device, dtype=torch.float32, non_blocking=True)
            if "trajectory_control_gate" in sample:
                trajectory_control_gate = self._prepare_trajectory_control_gate(
                    sample["trajectory_control_gate"],
                    num_video_frames=num_frames,
                    num_latent_frames=int(input_latents.shape[2]),
                )
                if trajectory_control_gate.shape[0] != batch_size:
                    raise ValueError(
                        "`sample['trajectory_control_gate']` batch mismatch: "
                        f"got {trajectory_control_gate.shape[0]} vs {batch_size}."
                    )

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
            "trajectory_mask": trajectory_mask,
            "trajectory_control_gate": trajectory_control_gate,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        if self.action_video_attention_mode == "first_frame":
            # FastWAM fast path: action tokens only see first-frame video tokens.
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            mask[video_seq_len:, :first_frame_tokens] = True
        elif self.action_video_attention_mode == "all_video":
            # Slow diagnostic path: action tokens can use controlled future video tokens.
            mask[video_seq_len:, :video_seq_len] = True
        else:
            raise ValueError(f"Unsupported action_video_attention_mode={self.action_video_attention_mode!r}")
        return mask

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]
        video_control_residuals = None
        if self.trajectory_controlnet is not None:
            trajectory_mask = inputs["trajectory_mask"]
            if trajectory_mask is None:
                raise ValueError("`trajectory_mask` must be available when trajectory control is enabled.")
            trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
            if trajectory_latents.shape != latents.shape:
                raise ValueError(
                    "Trajectory latent shape must match noisy video latent shape, "
                    f"got {tuple(trajectory_latents.shape)} vs {tuple(latents.shape)}."
                )
            video_control_residuals = self._run_trajectory_controlnet(
                video_latents=latents.detach(),
                trajectory_latents=trajectory_latents.detach(),
                timestep=timestep_video.detach(),
                video_pre=video_pre,
                trajectory_control_gate=inputs["trajectory_control_gate"],
            )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_tokens,
                "action": action_tokens,
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            video_control_residuals=video_control_residuals,
            control_scale=self.trajectory_control_scale,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        if self.trajectory_controlnet is not None:
            train_action_branch = (
                self.train_action_dit_with_trajectory_control
                or self.train_action_lora_with_trajectory_control
            )
            if train_action_branch:
                pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
                action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
                if action_is_pad is not None:
                    valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
                    valid_sum = valid.sum(dim=1).clamp(min=1.0)
                    action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
                else:
                    action_loss_per_sample = action_loss_token.mean(dim=1)

                action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
                    action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
                )
                loss_action = (action_loss_per_sample * action_weight).mean()
            else:
                loss_action = loss_video.new_zeros(())

            loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
            loss_dict = {
                "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            }
            if train_action_branch:
                loss_dict["loss_action"] = self.loss_lambda_action * float(loss_action.detach().item())
            return loss_total, loss_dict

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2) # [B, T]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        return loss_total, loss_dict

    @staticmethod
    def _cm_scalings_for_boundary_conditions(
        sigma: torch.Tensor,
        sigma_data: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sigma_data_t = torch.as_tensor(float(sigma_data), device=sigma.device, dtype=sigma.dtype)
        c_skip = sigma_data_t.square() / (sigma.square() + sigma_data_t.square())
        c_out = sigma * sigma_data_t / (sigma.square() + sigma_data_t.square()).sqrt()
        return c_skip, c_out

    @staticmethod
    def _huber_like_loss(diff: torch.Tensor, c: float) -> torch.Tensor:
        c_t = torch.as_tensor(float(c), device=diff.device, dtype=diff.dtype)
        return torch.sqrt(diff.square() + c_t.square()) - c_t

    def _flow_consistency_prediction(
        self,
        pred_velocity: torch.Tensor,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        *,
        num_train_timesteps: int,
        sigma_data: float = 0.5,
    ) -> torch.Tensor:
        sigma = (timestep.to(device=noisy_latents.device, dtype=noisy_latents.dtype) / float(num_train_timesteps))
        sigma = sigma.view(-1, *([1] * (noisy_latents.ndim - 1)))
        pred_x0 = noisy_latents - sigma * pred_velocity
        c_skip, c_out = self._cm_scalings_for_boundary_conditions(sigma, sigma_data=sigma_data)
        return c_skip * noisy_latents + c_out * pred_x0

    @staticmethod
    def _flow_x0_prediction(
        pred_velocity: torch.Tensor,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        *,
        num_train_timesteps: int,
    ) -> torch.Tensor:
        sigma = (timestep.to(device=noisy_latents.device, dtype=noisy_latents.dtype) / float(num_train_timesteps))
        sigma = sigma.view(-1, *([1] * (noisy_latents.ndim - 1)))
        return noisy_latents - sigma * pred_velocity

    @staticmethod
    def _phi_inverse(sigma: torch.Tensor, shift: float, eps: float = 1e-6) -> torch.Tensor:
        sigma = sigma.clamp(min=0.0, max=1.0 - eps)
        return sigma / (float(shift) - sigma * (float(shift) - 1.0))

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return float(shift) * u / (1.0 + (float(shift) - 1.0) * u)

    def _distill_end_timestep(
        self,
        timestep: torch.Tensor,
        *,
        scheduler: WanContinuousFlowMatchScheduler,
        num_ddim_timesteps: int,
        shift_override: Optional[float] = None,
    ) -> torch.Tensor:
        if num_ddim_timesteps <= 0:
            raise ValueError(f"`num_ddim_timesteps` must be positive, got {num_ddim_timesteps}")
        shift = scheduler.shift if shift_override is None else float(shift_override)
        steps = float(scheduler.num_train_timesteps)
        sigma_start = (timestep.to(dtype=torch.float32) / steps).clamp(min=0.0, max=1.0)
        u_start = self._phi_inverse(sigma_start, shift)
        u_end = (u_start - 1.0 / float(num_ddim_timesteps)).clamp(min=0.0)
        sigma_end = self._phi(u_end, shift)
        return (sigma_end * steps).to(device=timestep.device, dtype=timestep.dtype)

    @staticmethod
    def _masked_action_mse(
        pred: torch.Tensor,
        target: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        *,
        loss_type: str = "l2",
        huber_c: float = 0.001,
    ) -> torch.Tensor:
        diff = pred.float() - target.float()
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=diff.device, dtype=diff.dtype).unsqueeze(-1)
            diff = diff * valid
            denom = valid.sum().clamp(min=1.0) * float(diff.shape[-1])
        else:
            denom = torch.as_tensor(diff.numel(), device=diff.device, dtype=diff.dtype).clamp(min=1.0)
        if loss_type == "huber":
            return FastWAM._huber_like_loss(diff, huber_c).sum() / denom
        return diff.square().sum() / denom

    def _masked_video_consistency_loss(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        *,
        include_initial_video_step: bool,
        loss_type: str = "l2",
        huber_c: float = 0.001,
    ) -> torch.Tensor:
        diff = pred_video.float() - target_video.float()
        if image_is_pad is None:
            if loss_type == "huber":
                return self._huber_like_loss(diff, huber_c).mean()
            return diff.square().mean()

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )
        latent_tail_is_pad = image_is_pad[:, 1:].view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            latent_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            latent_is_pad = latent_tail_is_pad
        if latent_is_pad.shape[1] != diff.shape[2]:
            raise ValueError(
                "Video consistency mask shape mismatch: "
                f"mask steps={latent_is_pad.shape[1]}, latent steps={diff.shape[2]}."
            )
        valid = (~latent_is_pad).to(device=diff.device, dtype=diff.dtype)[:, None, :, None, None]
        diff = diff * valid
        denom = valid.sum().clamp(min=1.0) * float(diff.shape[1] * diff.shape[3] * diff.shape[4])
        if loss_type == "huber":
            return self._huber_like_loss(diff, huber_c).sum() / denom
        return diff.square().sum() / denom

    def trajectory_flash_consistency_distill_loss(
        self,
        sample,
        *,
        teacher_model: Optional["FastWAM"] = None,
        target_model: Optional["FastWAM"] = None,
        student_steps: int = 2,
        action_distill_weight: float = 1.0,
        gt_action_weight: float = 0.01,
        video_distill_weight: float = 1.0,
        sigma_shift: Optional[float] = None,
        video_distill_shift: Optional[float] = None,
        action_distill_shift: Optional[float] = None,
        loss_type: str = "huber",
        huber_c: float = 0.001,
        sigma_data: float = 0.5,
        tiled: bool = False,
    ):
        if self.trajectory_controlnet is None:
            raise ValueError("Flash-style distillation requires `trajectory_controlnet`.")
        if teacher_model is not None and teacher_model.trajectory_controlnet is None:
            raise ValueError("Frozen teacher for Flash-style distillation requires `trajectory_controlnet`.")
        if target_model is not None and target_model.trajectory_controlnet is None:
            raise ValueError("EMA target student for Flash-style distillation requires `trajectory_controlnet`.")
        if student_steps <= 0:
            raise ValueError(f"`student_steps` must be positive, got {student_steps}")

        loss_type = str(loss_type).lower()
        if loss_type not in {"l2", "mse", "huber"}:
            raise ValueError(f"Unsupported Flash-style distill loss_type={loss_type!r}")
        if loss_type == "mse":
            loss_type = "l2"
        video_distill_shift = _optional_float(video_distill_shift)
        action_distill_shift = _optional_float(action_distill_shift)

        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        batch_size = int(input_latents.shape[0])

        trajectory_mask = inputs["trajectory_mask"]
        if trajectory_mask is None:
            raise ValueError("`sample['trajectory_mask']` must be available for Flash-style distillation.")
        trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                "Trajectory latent shape must match input latent shape, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}."
            )

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        noisy_video = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video_velocity = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)
        if inputs["first_frame_latents"] is not None:
            noisy_video = noisy_video.clone()
            noisy_video[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action_velocity = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        timestep_video_end = self._distill_end_timestep(
            timestep_video,
            scheduler=self.infer_video_scheduler,
            num_ddim_timesteps=int(student_steps),
            shift_override=video_distill_shift if video_distill_shift is not None else sigma_shift,
        )
        timestep_action_end = self._distill_end_timestep(
            timestep_action,
            scheduler=self.infer_action_scheduler,
            num_ddim_timesteps=int(student_steps),
            shift_override=action_distill_shift if action_distill_shift is not None else sigma_shift,
        )

        sigma_video_start = timestep_video / float(self.train_video_scheduler.num_train_timesteps)
        sigma_video_end = timestep_video_end / float(self.train_video_scheduler.num_train_timesteps)
        sigma_action_start = timestep_action / float(self.train_action_scheduler.num_train_timesteps)
        sigma_action_end = timestep_action_end / float(self.train_action_scheduler.num_train_timesteps)

        teacher = self if teacher_model is None else teacher_model
        with torch.no_grad():
            if teacher_model is None:
                module_training_modes = {
                    "trajectory_controlnet": (
                        None if self.trajectory_controlnet is None else bool(self.trajectory_controlnet.training)
                    ),
                    "mot": bool(self.mot.training),
                    "video_expert": bool(self.video_expert.training),
                    "action_expert": bool(self.action_expert.training),
                }
                self.eval()
                teacher_inputs = inputs
                teacher_trajectory_latents = trajectory_latents
                teacher_noisy_video = noisy_video
                teacher_noisy_action = noisy_action
                teacher_timestep_video = timestep_video
                teacher_timestep_action = timestep_action
                teacher_timestep_video_end = timestep_video_end
                teacher_timestep_action_end = timestep_action_end
                teacher_sigma_video_start = sigma_video_start
                teacher_sigma_video_end = sigma_video_end
                teacher_sigma_action_start = sigma_action_start
                teacher_sigma_action_end = sigma_action_end
            else:
                module_training_modes = None
                teacher_inputs = teacher.build_inputs(sample, tiled=tiled)
                teacher_trajectory_mask = teacher_inputs["trajectory_mask"]
                if teacher_trajectory_mask is None:
                    raise ValueError("Teacher input batch is missing `trajectory_mask`.")
                teacher_trajectory_latents = teacher._encode_trajectory_latents(teacher_trajectory_mask, tiled=tiled)
                teacher_noisy_video = noisy_video.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_noisy_action = noisy_action.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_timestep_video = timestep_video.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_timestep_action = timestep_action.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_timestep_video_end = timestep_video_end.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_timestep_action_end = timestep_action_end.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_sigma_video_start = sigma_video_start.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_sigma_video_end = sigma_video_end.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_sigma_action_start = sigma_action_start.to(device=teacher.device, dtype=teacher.torch_dtype)
                teacher_sigma_action_end = sigma_action_end.to(device=teacher.device, dtype=teacher.torch_dtype)
                if teacher_inputs["first_frame_latents"] is not None:
                    teacher_noisy_video = teacher_noisy_video.clone()
                    teacher_noisy_video[:, :, 0:1] = teacher_inputs["first_frame_latents"]

            teacher_video_v, teacher_action_v = teacher._predict_joint_noise_grad(
                latents_video=teacher_noisy_video,
                latents_action=teacher_noisy_action,
                timestep_video=teacher_timestep_video,
                timestep_action=teacher_timestep_action,
                context=teacher_inputs["context"],
                context_mask=teacher_inputs["context_mask"],
                fuse_vae_embedding_in_latents=teacher_inputs["fuse_vae_embedding_in_latents"],
                gt_action=teacher_inputs["action"],
                trajectory_latents=teacher_trajectory_latents,
            )
            teacher_video_delta = (teacher_sigma_video_end - teacher_sigma_video_start).view(
                -1, *([1] * (teacher_noisy_video.ndim - 1))
            )
            teacher_action_delta = (teacher_sigma_action_end - teacher_sigma_action_start).view(
                -1, *([1] * (teacher_noisy_action.ndim - 1))
            )
            teacher_video_prev = teacher_noisy_video + teacher_video_v * teacher_video_delta
            teacher_action_prev = teacher_noisy_action + teacher_action_v * teacher_action_delta
            if teacher_inputs["first_frame_latents"] is not None:
                teacher_video_prev = teacher_video_prev.clone()
                teacher_video_prev[:, :, 0:1] = teacher_inputs["first_frame_latents"]

            target = teacher if target_model is None else target_model
            target_noisy_video = teacher_video_prev.to(device=target.device, dtype=target.torch_dtype)
            target_noisy_action = teacher_action_prev.to(device=target.device, dtype=target.torch_dtype)
            target_timestep_video_end = teacher_timestep_video_end.to(device=target.device, dtype=target.torch_dtype)
            target_timestep_action_end = teacher_timestep_action_end.to(device=target.device, dtype=target.torch_dtype)
            target_context = teacher_inputs["context"].to(device=target.device, dtype=target.torch_dtype)
            target_context_mask = teacher_inputs["context_mask"].to(device=target.device, dtype=torch.bool)
            target_action = teacher_inputs["action"].to(device=target.device, dtype=target.torch_dtype)
            target_trajectory_latents = teacher_trajectory_latents.to(device=target.device, dtype=target.torch_dtype)
            if teacher_inputs["first_frame_latents"] is not None:
                target_first_frame = teacher_inputs["first_frame_latents"].to(
                    device=target.device,
                    dtype=target.torch_dtype,
                )
                target_noisy_video = target_noisy_video.clone()
                target_noisy_video[:, :, 0:1] = target_first_frame

            target_video_end_v, target_action_end_v = target._predict_joint_noise_grad(
                latents_video=target_noisy_video,
                latents_action=target_noisy_action,
                timestep_video=target_timestep_video_end,
                timestep_action=target_timestep_action_end,
                context=target_context,
                context_mask=target_context_mask,
                fuse_vae_embedding_in_latents=teacher_inputs["fuse_vae_embedding_in_latents"],
                gt_action=target_action,
                trajectory_latents=target_trajectory_latents,
            )
            target_video_pred = target._flow_consistency_prediction(
                target_video_end_v,
                target_noisy_video,
                target_timestep_video_end,
                num_train_timesteps=target.train_video_scheduler.num_train_timesteps,
                sigma_data=sigma_data,
            ).to(device=self.device, dtype=self.torch_dtype)
            target_action_pred = target._flow_x0_prediction(
                target_action_end_v,
                target_noisy_action,
                target_timestep_action_end,
                num_train_timesteps=target.train_action_scheduler.num_train_timesteps,
            ).to(device=self.device, dtype=self.torch_dtype)

            if module_training_modes is not None:
                if self.trajectory_controlnet is not None and module_training_modes["trajectory_controlnet"] is not None:
                    self.trajectory_controlnet.train(module_training_modes["trajectory_controlnet"])
                self.mot.train(module_training_modes["mot"])
                self.video_expert.train(module_training_modes["video_expert"])
                self.action_expert.train(module_training_modes["action_expert"])

        student_video_v, student_action_v = self._predict_joint_noise_grad(
            latents_video=noisy_video,
            latents_action=noisy_action,
            timestep_video=timestep_video,
            timestep_action=timestep_action,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            gt_action=action,
            trajectory_latents=trajectory_latents.detach(),
        )
        student_video_pred = self._flow_consistency_prediction(
            student_video_v,
            noisy_video,
            timestep_video,
            num_train_timesteps=self.train_video_scheduler.num_train_timesteps,
            sigma_data=sigma_data,
        )
        student_action_pred = self._flow_x0_prediction(
            student_action_v,
            noisy_action,
            timestep_action,
            num_train_timesteps=self.train_action_scheduler.num_train_timesteps,
        )

        if float(video_distill_weight) != 0.0:
            video_consistency = self._masked_video_consistency_loss(
                student_video_pred[:, :, 1:],
                target_video_pred.detach()[:, :, 1:],
                image_is_pad,
                include_initial_video_step=False,
                loss_type=loss_type,
                huber_c=huber_c,
            )
        else:
            video_consistency = student_action_pred.new_zeros(())

        action_consistency = self._masked_action_mse(
            student_action_pred,
            target_action_pred.detach(),
            action_is_pad,
            loss_type=loss_type,
            huber_c=huber_c,
        )
        action_aware = self._masked_action_mse(
            student_action_v,
            target_action_velocity.detach(),
            action_is_pad,
            loss_type="l2",
        )
        action_x0_gt = self._masked_action_mse(
            student_action_pred,
            action.detach(),
            action_is_pad,
            loss_type="l2",
        )

        loss_total = (
            float(video_distill_weight) * video_consistency
            + float(action_distill_weight) * action_consistency
            + float(gt_action_weight) * action_aware
        )
        return loss_total, {
            "loss_flash_video": float(video_consistency.detach().item()),
            "loss_flash_action": float(action_consistency.detach().item()),
            "loss_flash_action_aware": float(action_aware.detach().item()),
            "loss_flash_action_x0_gt": float(action_x0_gt.detach().item()),
        }

    def trajectory_joint_ode_distill_loss(
        self,
        sample,
        *,
        teacher_model: Optional["FastWAM"] = None,
        target_model: Optional["FastWAM"] = None,
        teacher_steps: int = 10,
        student_steps: int = 2,
        action_distill_weight: float = 1.0,
        gt_action_weight: float = 0.25,
        video_distill_weight: float = 0.05,
        sigma_shift: Optional[float] = None,
        mode: str = "final",
        loss_type: str = "l2",
        huber_c: float = 0.001,
        sigma_data: float = 0.5,
        video_distill_shift: Optional[float] = None,
        action_distill_shift: Optional[float] = None,
        tiled: bool = False,
    ):
        mode_normalized = str(mode).strip().lower()
        if mode_normalized in {"joint_dmd", "dmd_joint", "joint_distribution_matching"}:
            return self.trajectory_joint_dmd_distill_loss(
                sample,
                teacher_model=teacher_model,
                target_model=target_model,
                teacher_steps=teacher_steps,
                student_steps=student_steps,
                action_distill_weight=action_distill_weight,
                gt_action_weight=gt_action_weight,
                video_distill_weight=video_distill_weight,
                sigma_shift=sigma_shift,
                video_distill_shift=video_distill_shift,
                action_distill_shift=action_distill_shift,
                loss_type=loss_type,
                huber_c=huber_c,
                sigma_data=sigma_data,
                tiled=tiled,
            )
        if mode_normalized in {"joint_consistency", "joint_flash_ema"}:
            mode = "flash_ema"
            mode_normalized = "flash_ema"
        if mode_normalized in {"flash", "flashwam", "consistency", "flash_consistency"}:
            return self.trajectory_flash_consistency_distill_loss(
                sample,
                teacher_model=teacher_model,
                target_model=None,
                student_steps=student_steps,
                action_distill_weight=action_distill_weight,
                gt_action_weight=gt_action_weight,
                video_distill_weight=video_distill_weight,
                sigma_shift=sigma_shift,
                video_distill_shift=video_distill_shift,
                action_distill_shift=action_distill_shift,
                loss_type=loss_type,
                huber_c=huber_c,
                sigma_data=sigma_data,
                tiled=tiled,
            )
        if mode_normalized in {"flash_ema", "flash_v2", "flashwam_ema", "consistency_ema"}:
            if target_model is None:
                raise ValueError(
                    f"`ode_distill.mode={mode}` requires an EMA target student, "
                    "but trainer did not provide `target_model`."
                )
            return self.trajectory_flash_consistency_distill_loss(
                sample,
                teacher_model=teacher_model,
                target_model=target_model,
                student_steps=student_steps,
                action_distill_weight=action_distill_weight,
                gt_action_weight=gt_action_weight,
                video_distill_weight=video_distill_weight,
                sigma_shift=sigma_shift,
                video_distill_shift=video_distill_shift,
                action_distill_shift=action_distill_shift,
                loss_type=loss_type,
                huber_c=huber_c,
                sigma_data=sigma_data,
                tiled=tiled,
            )
        if mode_normalized not in {"final", "ode", "final_output"}:
            raise ValueError(f"Unsupported trajectory ODE distillation mode: {mode!r}")
        if self.trajectory_controlnet is None:
            raise ValueError("Trajectory joint ODE distillation requires `trajectory_controlnet`.")
        if teacher_model is not None and teacher_model.trajectory_controlnet is None:
            raise ValueError("Frozen teacher for ODE distillation requires `trajectory_controlnet`.")
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        action = inputs["action"]
        batch_size = int(input_latents.shape[0])
        action_horizon = int(action.shape[1])

        trajectory_mask = inputs["trajectory_mask"]
        if trajectory_mask is None:
            raise ValueError("`sample['trajectory_mask']` must be available for ODE distillation.")
        trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                "Trajectory latent shape must match input latent shape, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}."
            )

        initial_video_latents = torch.randn_like(input_latents)
        initial_action_latents = torch.randn_like(action)
        if inputs["first_frame_latents"] is not None:
            initial_video_latents[:, :, 0:1] = inputs["first_frame_latents"]

        teacher = self if teacher_model is None else teacher_model
        with torch.no_grad():
            if teacher_model is None:
                module_training_modes = {
                    "trajectory_controlnet": (
                        None if self.trajectory_controlnet is None else bool(self.trajectory_controlnet.training)
                    ),
                    "mot": bool(self.mot.training),
                    "video_expert": bool(self.video_expert.training),
                    "action_expert": bool(self.action_expert.training),
                }
                self.eval()
            else:
                module_training_modes = None

            if teacher_model is None:
                teacher_inputs = inputs
                teacher_trajectory_latents = trajectory_latents
                teacher_trajectory_control_gate = inputs.get("trajectory_control_gate")
                teacher_initial_video_latents = initial_video_latents
                teacher_initial_action_latents = initial_action_latents
            else:
                teacher_inputs = teacher.build_inputs(sample, tiled=tiled)
                teacher_trajectory_mask = teacher_inputs["trajectory_mask"]
                if teacher_trajectory_mask is None:
                    raise ValueError("Teacher input batch is missing `trajectory_mask`.")
                teacher_trajectory_latents = teacher._encode_trajectory_latents(teacher_trajectory_mask, tiled=tiled)
                teacher_trajectory_control_gate = teacher_inputs.get("trajectory_control_gate")
                teacher_initial_video_latents = initial_video_latents.to(
                    device=teacher.device,
                    dtype=teacher.torch_dtype,
                )
                teacher_initial_action_latents = initial_action_latents.to(
                    device=teacher.device,
                    dtype=teacher.torch_dtype,
                )
                if teacher_inputs["first_frame_latents"] is not None:
                    teacher_initial_video_latents = teacher_initial_video_latents.clone()
                    teacher_initial_video_latents[:, :, 0:1] = teacher_inputs["first_frame_latents"]

            teacher_out = teacher.denoise_joint_latents(
                input_latents=teacher_inputs["input_latents"],
                first_frame_latents=teacher_inputs["first_frame_latents"],
                context=teacher_inputs["context"],
                context_mask=teacher_inputs["context_mask"],
                action_horizon=action_horizon,
                fuse_vae_embedding_in_latents=teacher_inputs["fuse_vae_embedding_in_latents"],
                gt_action=teacher_inputs["action"],
                trajectory_latents=teacher_trajectory_latents,
                trajectory_control_gate=teacher_trajectory_control_gate,
                initial_video_latents=teacher_initial_video_latents,
                initial_action_latents=teacher_initial_action_latents,
                video_num_inference_steps=int(teacher_steps),
                action_num_inference_steps=int(teacher_steps),
                sigma_shift=sigma_shift,
            )
            teacher_action = teacher_out["action"].to(device=self.device, dtype=self.torch_dtype).detach()
            teacher_video = teacher_out["video_latents"].to(device=self.device, dtype=self.torch_dtype).detach()
            if teacher_action.shape != action.shape:
                raise ValueError(
                    "Teacher action shape must match student/GT action shape, "
                    f"got {tuple(teacher_action.shape)} vs {tuple(action.shape)}."
                )
            if teacher_video.shape != input_latents.shape:
                raise ValueError(
                    "Teacher video latent shape must match student video latent shape, "
                    f"got {tuple(teacher_video.shape)} vs {tuple(input_latents.shape)}."
                )
            if module_training_modes is not None:
                if self.trajectory_controlnet is not None and module_training_modes["trajectory_controlnet"] is not None:
                    self.trajectory_controlnet.train(module_training_modes["trajectory_controlnet"])
                self.mot.train(module_training_modes["mot"])
                self.video_expert.train(module_training_modes["video_expert"])
                self.action_expert.train(module_training_modes["action_expert"])

        student_out = self.denoise_joint_latents(
            input_latents=input_latents,
            first_frame_latents=inputs["first_frame_latents"],
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            action_horizon=action_horizon,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            gt_action=action,
            trajectory_latents=trajectory_latents.detach(),
            trajectory_control_gate=inputs.get("trajectory_control_gate"),
            initial_video_latents=initial_video_latents.detach(),
            initial_action_latents=initial_action_latents.detach(),
            video_num_inference_steps=int(student_steps),
            action_num_inference_steps=int(student_steps),
            sigma_shift=sigma_shift,
        )
        student_action = student_out["action"]
        student_video = student_out["video_latents"]

        action_distill_token = F.mse_loss(
            student_action.float(),
            teacher_action.float(),
            reduction="none",
        ).mean(dim=2)
        gt_action_token = F.mse_loss(
            student_action.float(),
            action.float(),
            reduction="none",
        ).mean(dim=2)
        action_is_pad = inputs["action_is_pad"]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_distill_token.device, dtype=action_distill_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_distill = (action_distill_token * valid).sum(dim=1) / valid_sum
            gt_action_loss = (gt_action_token * valid).sum(dim=1) / valid_sum
        else:
            action_distill = action_distill_token.mean(dim=1)
            gt_action_loss = gt_action_token.mean(dim=1)
        action_distill = action_distill.mean()
        gt_action_loss = gt_action_loss.mean()

        if float(video_distill_weight) != 0.0:
            video_distill_per_sample = self._compute_video_loss_per_sample(
                pred_video=student_video[:, :, 1:],
                target_video=teacher_video[:, :, 1:],
                image_is_pad=inputs["image_is_pad"],
                include_initial_video_step=False,
            )
            video_distill = video_distill_per_sample.mean()
        else:
            video_distill = student_action.new_zeros(())

        loss_total = (
            float(action_distill_weight) * action_distill
            + float(gt_action_weight) * gt_action_loss
            + float(video_distill_weight) * video_distill
        )
        return loss_total, {
            "loss_action_distill": float(action_distill.detach().item()),
            "loss_gt_action": float(gt_action_loss.detach().item()),
            "loss_video_distill": float(video_distill.detach().item()),
        }

    def trajectory_joint_dmd_distill_loss(
        self,
        sample,
        *,
        teacher_model: Optional["FastWAM"] = None,
        target_model: Optional["FastWAM"] = None,
        teacher_steps: int = 10,
        student_steps: int = 1,
        action_distill_weight: float = 1.0,
        gt_action_weight: float = 0.0,
        video_distill_weight: float = 1.0,
        sigma_shift: Optional[float] = None,
        video_distill_shift: Optional[float] = None,
        action_distill_shift: Optional[float] = None,
        loss_type: str = "l2",
        huber_c: float = 0.001,
        sigma_data: float = 0.5,
        tiled: bool = False,
    ):
        """Direct conditional DMD on the deployed one-step video/action pair.

        Video and action use their own noise schedules and score normalizers, but
        share the same joint one-step sample and trajectory-conditioned forward.
        ``teacher_model`` supplies the frozen real score and ``target_model`` is
        the EMA fake score, matching the DMD surrogate used by VideoDMD Stage 2.
        """
        del teacher_steps, loss_type, huber_c, sigma_data
        if teacher_model is None or target_model is None:
            raise ValueError("Joint DMD requires both a frozen teacher and an EMA target model.")
        if int(student_steps) != 1:
            raise ValueError("The direct joint DMD ablation is defined for student_steps=1.")

        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        action = inputs["action"]
        trajectory_latents = self._encode_trajectory_latents(inputs["trajectory_mask"], tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                "Trajectory latent shape must match input latent shape, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}."
            )
        batch_size = int(input_latents.shape[0])
        initial_video = torch.randn_like(input_latents)
        initial_action = torch.randn_like(action)
        if inputs["first_frame_latents"] is not None:
            initial_video = initial_video.clone()
            initial_video[:, :, 0:1] = inputs["first_frame_latents"]

        # The student sample is differentiable; all score evaluations below are
        # detached so the DMD direction is used only as a surrogate target.
        student_out = self.denoise_joint_latents(
            input_latents=input_latents,
            first_frame_latents=inputs["first_frame_latents"],
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            action_horizon=int(action.shape[1]),
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            gt_action=action,
            trajectory_latents=trajectory_latents.detach(),
            trajectory_control_gate=inputs.get("trajectory_control_gate"),
            initial_video_latents=initial_video,
            initial_action_latents=initial_action,
            video_num_inference_steps=1,
            action_num_inference_steps=1,
            sigma_shift=sigma_shift,
        )
        generated_video = student_out["video_latents"]
        generated_action = student_out["action"]

        video_shift = self.infer_video_scheduler.shift if video_distill_shift is None else float(video_distill_shift)
        action_shift = self.infer_action_scheduler.shift if action_distill_shift is None else float(action_distill_shift)
        score_video_t = torch.empty(
            (batch_size,), device=self.device, dtype=torch.float32
        ).uniform_(0.02, 0.98)
        score_video_t = self._phi(score_video_t, video_shift).mul(
            float(self.train_video_scheduler.num_train_timesteps)
        ).to(dtype=generated_video.dtype)
        score_action_t = torch.empty(
            (batch_size,), device=self.device, dtype=torch.float32
        ).uniform_(0.02, 0.98)
        score_action_t = self._phi(score_action_t, action_shift).mul(
            float(self.train_action_scheduler.num_train_timesteps)
        ).to(dtype=generated_action.dtype)
        noise_video = torch.randn_like(generated_video)
        noise_action = torch.randn_like(generated_action)
        noisy_video = self.train_video_scheduler.add_noise(generated_video.detach(), noise_video, score_video_t)
        noisy_action = self.train_action_scheduler.add_noise(generated_action.detach(), noise_action, score_action_t)
        if inputs["first_frame_latents"] is not None:
            noisy_video = noisy_video.clone()
            noisy_video[:, :, 0:1] = inputs["first_frame_latents"]

        with torch.no_grad():
            teacher_video_v, teacher_action_v = teacher_model._predict_joint_noise_grad(
                latents_video=noisy_video.to(device=teacher_model.device, dtype=teacher_model.torch_dtype),
                latents_action=noisy_action.to(device=teacher_model.device, dtype=teacher_model.torch_dtype),
                timestep_video=score_video_t.to(device=teacher_model.device, dtype=teacher_model.torch_dtype),
                timestep_action=score_action_t.to(device=teacher_model.device, dtype=teacher_model.torch_dtype),
                context=inputs["context"].to(device=teacher_model.device, dtype=teacher_model.torch_dtype),
                context_mask=inputs["context_mask"].to(device=teacher_model.device, dtype=torch.bool),
                fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
                gt_action=action.to(device=teacher_model.device, dtype=teacher_model.torch_dtype),
                trajectory_latents=trajectory_latents.to(device=teacher_model.device, dtype=teacher_model.torch_dtype),
                trajectory_control_gate=(
                    None
                    if inputs.get("trajectory_control_gate") is None
                    else inputs["trajectory_control_gate"].to(device=teacher_model.device)
                ),
            )
            target_video_v, target_action_v = target_model._predict_joint_noise_grad(
                latents_video=noisy_video.to(device=target_model.device, dtype=target_model.torch_dtype),
                latents_action=noisy_action.to(device=target_model.device, dtype=target_model.torch_dtype),
                timestep_video=score_video_t.to(device=target_model.device, dtype=target_model.torch_dtype),
                timestep_action=score_action_t.to(device=target_model.device, dtype=target_model.torch_dtype),
                context=inputs["context"].to(device=target_model.device, dtype=target_model.torch_dtype),
                context_mask=inputs["context_mask"].to(device=target_model.device, dtype=torch.bool),
                fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
                gt_action=action.to(device=target_model.device, dtype=target_model.torch_dtype),
                trajectory_latents=trajectory_latents.to(device=target_model.device, dtype=target_model.torch_dtype),
                trajectory_control_gate=(
                    None
                    if inputs.get("trajectory_control_gate") is None
                    else inputs["trajectory_control_gate"].to(device=target_model.device)
                ),
            )
            teacher_video_v = teacher_video_v.to(device=self.device, dtype=self.torch_dtype)
            teacher_action_v = teacher_action_v.to(device=self.device, dtype=self.torch_dtype)
            target_video_v = target_video_v.to(device=self.device, dtype=self.torch_dtype)
            target_action_v = target_action_v.to(device=self.device, dtype=self.torch_dtype)
            real_video = self._flow_x0_prediction(
                teacher_video_v, noisy_video, score_video_t,
                num_train_timesteps=self.train_video_scheduler.num_train_timesteps,
            )
            fake_video = self._flow_x0_prediction(
                target_video_v, noisy_video, score_video_t,
                num_train_timesteps=self.train_video_scheduler.num_train_timesteps,
            )
            real_action = self._flow_x0_prediction(
                teacher_action_v, noisy_action, score_action_t,
                num_train_timesteps=self.train_action_scheduler.num_train_timesteps,
            )
            fake_action = self._flow_x0_prediction(
                target_action_v, noisy_action, score_action_t,
                num_train_timesteps=self.train_action_scheduler.num_train_timesteps,
            )
            video_grad = torch.nan_to_num(
                (fake_video - real_video)
                / (generated_video.detach() - real_video).abs().mean(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1.0e-6)
            )
            action_grad = torch.nan_to_num(
                (fake_action - real_action)
                / (generated_action.detach() - real_action).abs().mean(dim=(1, 2), keepdim=True).clamp(min=1.0e-6)
            )
            if inputs["first_frame_latents"] is not None:
                video_grad = video_grad.clone()
                video_grad[:, :, 0:1] = 0.0

        video_target = (generated_video.detach() - video_grad).detach()
        action_target = (generated_action.detach() - action_grad).detach()
        video_loss = self._compute_video_loss_per_sample(
            pred_video=generated_video[:, :, 1:],
            target_video=video_target[:, :, 1:],
            image_is_pad=inputs.get("image_is_pad"),
            include_initial_video_step=False,
        ).mean()
        action_loss = self._masked_action_mse(
            generated_action,
            action_target,
            inputs.get("action_is_pad"),
            loss_type="l2",
        )
        loss_total = float(video_distill_weight) * video_loss + float(action_distill_weight) * action_loss
        return loss_total, {
            "loss_joint_dmd_video": float(video_loss.detach().item()),
            "loss_joint_dmd_action": float(action_loss.detach().item()),
            "joint_dmd_video_gradient_norm": float(video_grad.detach().abs().mean().item()),
            "joint_dmd_action_gradient_norm": float(action_grad.detach().abs().mean().item()),
            "joint_dmd_video_weight": float(video_distill_weight),
            "joint_dmd_action_weight": float(action_distill_weight),
        }

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
        trajectory_latents: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_control_residuals = None
        if trajectory_latents is not None:
            if self.trajectory_controlnet is None:
                raise ValueError("`trajectory_latents` was provided but `trajectory_controlnet` is disabled.")
            if trajectory_latents.shape != latents_video.shape:
                raise ValueError(
                    "Trajectory latent shape must match video latent shape, "
                    f"got {tuple(trajectory_latents.shape)} vs {tuple(latents_video.shape)}."
                )
            video_control_residuals = self._run_trajectory_controlnet(
                video_latents=latents_video.detach(),
                trajectory_latents=trajectory_latents,
                timestep=timestep_video.detach(),
                video_pre=video_pre,
                trajectory_control_gate=trajectory_control_gate,
            )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            video_control_residuals=video_control_residuals,
            control_scale=self.trajectory_control_scale,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    def _predict_joint_noise_grad(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
        trajectory_latents: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_control_residuals = None
        if trajectory_latents is not None:
            if self.trajectory_controlnet is None:
                raise ValueError("`trajectory_latents` was provided but `trajectory_controlnet` is disabled.")
            if trajectory_latents.shape != latents_video.shape:
                raise ValueError(
                    "Trajectory latent shape must match video latent shape, "
                    f"got {tuple(trajectory_latents.shape)} vs {tuple(latents_video.shape)}."
                )
            video_control_residuals = self._run_trajectory_controlnet(
                video_latents=latents_video.detach(),
                trajectory_latents=trajectory_latents,
                timestep=timestep_video.detach(),
                video_pre=video_pre,
                trajectory_control_gate=trajectory_control_gate,
            )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            video_control_residuals=video_control_residuals,
            control_scale=self.trajectory_control_scale,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    def denoise_joint_latents(
        self,
        *,
        input_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        action_horizon: int,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
        trajectory_latents: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
        initial_video_latents: Optional[torch.Tensor] = None,
        initial_action_latents: Optional[torch.Tensor] = None,
        video_num_inference_steps: int = 10,
        action_num_inference_steps: int = 10,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if video_num_inference_steps != action_num_inference_steps:
            raise NotImplementedError(
                "`denoise_joint_latents` currently requires equal video/action step counts "
                f"for differentiable joint ODE distillation, got {video_num_inference_steps} "
                f"and {action_num_inference_steps}."
            )
        if video_num_inference_steps <= 0:
            raise ValueError(f"`video_num_inference_steps` must be positive, got {video_num_inference_steps}")
        if action_num_inference_steps <= 0:
            raise ValueError(f"`action_num_inference_steps` must be positive, got {action_num_inference_steps}")
        if input_latents.ndim != 5:
            raise ValueError(f"`input_latents` must be [B,C,T,H,W], got {tuple(input_latents.shape)}")
        batch_size = int(input_latents.shape[0])
        action_horizon = int(action_horizon)
        if action_horizon <= 0:
            raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(int(seed))
        if initial_video_latents is None:
            latents_video = torch.randn(
                input_latents.shape,
                generator=generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
        else:
            if initial_video_latents.shape != input_latents.shape:
                raise ValueError(
                    "`initial_video_latents` shape must match `input_latents`, "
                    f"got {tuple(initial_video_latents.shape)} vs {tuple(input_latents.shape)}."
                )
            latents_video = initial_video_latents.to(device=self.device, dtype=self.torch_dtype)

        if initial_action_latents is None:
            latents_action = torch.randn(
                (batch_size, action_horizon, self.action_expert.action_dim),
                generator=generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
        else:
            expected_action_shape = (batch_size, action_horizon, self.action_expert.action_dim)
            if tuple(initial_action_latents.shape) != expected_action_shape:
                raise ValueError(
                    "`initial_action_latents` shape mismatch: "
                    f"got {tuple(initial_action_latents.shape)} vs {expected_action_shape}."
                )
            latents_action = initial_action_latents.to(device=self.device, dtype=self.torch_dtype)

        if first_frame_latents is not None:
            if first_frame_latents.shape != latents_video[:, :, 0:1].shape:
                raise ValueError(
                    "`first_frame_latents` shape mismatch: "
                    f"got {tuple(first_frame_latents.shape)} vs {tuple(latents_video[:, :, 0:1].shape)}."
                )
            latents_video = latents_video.clone()
            latents_video[:, :, 0:1] = first_frame_latents.to(device=self.device, dtype=self.torch_dtype)

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=video_num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=action_num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )

        video_intermediates: list[torch.Tensor] = []
        action_intermediates: list[torch.Tensor] = []
        if return_intermediates:
            video_intermediates.append(latents_video)
            action_intermediates.append(latents_action)

        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.expand(batch_size).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.expand(batch_size).to(dtype=latents_action.dtype, device=self.device)
            pred_video, pred_action = self._predict_joint_noise_grad(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                gt_action=gt_action,
                trajectory_latents=trajectory_latents,
                trajectory_control_gate=trajectory_control_gate,
            )
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            if first_frame_latents is not None:
                latents_video = latents_video.clone()
                latents_video[:, :, 0:1] = first_frame_latents.to(device=self.device, dtype=self.torch_dtype)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            if return_intermediates:
                video_intermediates.append(latents_video)
                action_intermediates.append(latents_action)

        result: dict[str, torch.Tensor | list[torch.Tensor]] = {
            "video_latents": latents_video,
            "action": latents_action,
        }
        if return_intermediates:
            result["video_intermediates"] = video_intermediates
            result["action_intermediates"] = action_intermediates
        return result

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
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

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def _prefill_controlled_video_cache(
        self,
        latents_video: torch.Tensor,
        timestep_video: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        trajectory_latents: Optional[torch.Tensor],
        action_seq_len: int,
        trajectory_control_gate: Optional[torch.Tensor] = None,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor, int]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        video_tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        video_self_attn_mask = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=video_pre["tokens"].device,
        )

        video_control_residuals = None
        if trajectory_latents is not None:
            if self.trajectory_controlnet is None:
                raise ValueError("`trajectory_latents` was provided but `trajectory_controlnet` is disabled.")
            if trajectory_latents.shape != latents_video.shape:
                raise ValueError(
                    "Trajectory latent shape must match video latent shape, "
                    f"got {tuple(trajectory_latents.shape)} vs {tuple(latents_video.shape)}."
                )
            video_control_residuals = self._run_trajectory_controlnet(
                video_latents=latents_video.detach(),
                trajectory_latents=trajectory_latents,
                timestep=timestep_video.detach(),
                video_pre=video_pre,
                trajectory_control_gate=trajectory_control_gate,
            )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=video_self_attn_mask,
            video_control_residuals=video_control_residuals,
            control_scale=self.trajectory_control_scale,
        )
        return video_kv_cache, attention_mask, video_seq_len

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None, # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        video_num_inference_steps: Optional[int] = None,
        action_num_inference_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
        trajectory_mask: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
        decode_video: bool = True,
    ) -> dict[str, Any]:
        self.eval()
        if video_num_inference_steps is None:
            video_num_inference_steps = num_inference_steps
        if action_num_inference_steps is None:
            action_num_inference_steps = num_inference_steps
        video_num_inference_steps = int(video_num_inference_steps)
        action_num_inference_steps = int(action_num_inference_steps)
        if video_num_inference_steps <= 0:
            raise ValueError(
                f"`video_num_inference_steps` must be positive, got {video_num_inference_steps}"
            )
        if action_num_inference_steps <= 0:
            raise ValueError(
                f"`action_num_inference_steps` must be positive, got {action_num_inference_steps}"
            )
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=action_num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]
        
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))
        trajectory_latents = None
        latent_trajectory_control_gate = None

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )
        if trajectory_mask is not None:
            if self.trajectory_controlnet is None:
                raise ValueError("`trajectory_mask` was provided but trajectory control is disabled.")
            if trajectory_mask.ndim == 4:
                trajectory_mask = trajectory_mask.unsqueeze(0)
            if trajectory_mask.ndim != 5 or trajectory_mask.shape[0] != 1 or trajectory_mask.shape[1] != 1:
                raise ValueError(
                    "`trajectory_mask` must have shape [1,1,T,H,W] or [1,T,H,W], "
                    f"got {tuple(trajectory_mask.shape)}."
                )
            if trajectory_mask.shape[2:] != (num_video_frames, height, width):
                raise ValueError(
                    "`trajectory_mask` shape must match inference video T/H/W, "
                    f"got {tuple(trajectory_mask.shape[2:])} vs {(num_video_frames, height, width)}."
                )
            trajectory_mask = trajectory_mask.to(device=self.device, dtype=torch.float32, non_blocking=True)
            trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
        if trajectory_control_gate is not None:
            if trajectory_latents is None:
                raise ValueError("`trajectory_control_gate` requires a non-null `trajectory_mask`.")
            latent_trajectory_control_gate = self._prepare_trajectory_control_gate(
                trajectory_control_gate,
                num_video_frames=num_video_frames,
                num_latent_frames=int(trajectory_latents.shape[2]),
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=video_num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=action_num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        num_video_schedule_steps = int(infer_timesteps_video.shape[0])
        final_video_timestep = torch.zeros((), device=self.device, dtype=latents_video.dtype)
        cached_video_for_action = None
        for action_step_idx, (step_t_action, step_delta_action) in enumerate(
            zip(infer_timesteps_action, infer_deltas_action)
        ):
            update_video_latents = action_step_idx < num_video_schedule_steps
            if update_video_latents:
                step_t_video = infer_timesteps_video[action_step_idx]
                step_delta_video = infer_deltas_video[action_step_idx]
            else:
                step_t_video = final_video_timestep
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            if update_video_latents:
                pred_video_posi, pred_action_posi = self._predict_joint_noise(
                    latents_video=latents_video,
                    latents_action=latents_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    gt_action=action,
                    trajectory_latents=trajectory_latents,
                    trajectory_control_gate=latent_trajectory_control_gate,
                )
                pred_video = pred_video_posi
                pred_action = pred_action_posi

                latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
                latents_video[:, :, 0:1] = first_frame_latents.clone()
                if action_step_idx == num_video_schedule_steps - 1 and action_step_idx + 1 < len(infer_timesteps_action):
                    cached_video_for_action = self._prefill_controlled_video_cache(
                        latents_video=latents_video,
                        timestep_video=final_video_timestep.unsqueeze(0).to(
                            dtype=latents_video.dtype,
                            device=self.device,
                        ),
                        context=context,
                        context_mask=context_mask,
                        fuse_vae_embedding_in_latents=fuse_flag,
                        trajectory_latents=trajectory_latents,
                        trajectory_control_gate=latent_trajectory_control_gate,
                        action_seq_len=latents_action.shape[1],
                        gt_action=action,
                    )
            else:
                if cached_video_for_action is None:
                    cached_video_for_action = self._prefill_controlled_video_cache(
                        latents_video=latents_video,
                        timestep_video=timestep_video,
                        context=context,
                        context_mask=context_mask,
                        fuse_vae_embedding_in_latents=fuse_flag,
                        trajectory_latents=trajectory_latents,
                        trajectory_control_gate=latent_trajectory_control_gate,
                        action_seq_len=latents_action.shape[1],
                        gt_action=action,
                    )
                video_kv_cache, attention_mask, video_seq_len = cached_video_for_action
                pred_action = self._predict_action_noise_with_cache(
                    latents_action=latents_action,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                )
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled) if decode_video else None,
            "action": action_out,
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=latents_action.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        video_num_inference_steps: Optional[int] = None,
        action_num_inference_steps: Optional[int] = None,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        trajectory_mask: Optional[torch.Tensor] = None,
        trajectory_control_gate: Optional[torch.Tensor] = None,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            video_num_inference_steps=video_num_inference_steps,
            action_num_inference_steps=action_num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            trajectory_mask=trajectory_mask,
            trajectory_control_gate=trajectory_control_gate,
        )

    @staticmethod
    def _checkpoint_state_dict(module):
        state_dict = module.state_dict()
        return {
            key: value.detach().cpu().clone() if torch.is_tensor(value) else value
            for key, value in state_dict.items()
        }

    def save_checkpoint(self, path, optimizer=None, step=None):
        model_paths = getattr(self, "model_paths", {})
        if self.trajectory_controlnet is not None:
            payload = {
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
                "trajectory_controlnet": self._checkpoint_state_dict(self.trajectory_controlnet),
                "trajectory_controlnet_config": self.trajectory_controlnet.to_config(),
                "trajectory_control_scale": self.trajectory_control_scale,
                "train_action_dit_with_trajectory_control": self.train_action_dit_with_trajectory_control,
                "train_video_dit_with_trajectory_control": self.train_video_dit_with_trajectory_control,
                "freeze_trajectory_controlnet_during_action_training": (
                    self.freeze_trajectory_controlnet_during_action_training
                ),
                "video_cond_noise_prob": self.video_cond_noise_prob,
                "train_action_lora_with_trajectory_control": self.train_action_lora_with_trajectory_control,
                "train_video_lora_with_trajectory_control": self.train_video_lora_with_trajectory_control,
                "action_lora_config": self.action_lora_config,
                "video_lora_config": self.video_lora_config,
                "action_video_attention_mode": self.action_video_attention_mode,
                "idm_action_conditioning_with_trajectory_control": (
                    self.idm_action_conditioning_with_trajectory_control
                ),
                "step": step,
                "torch_dtype": str(self.torch_dtype),
            }
            if self.freeze_trajectory_controlnet_during_action_training or self.action_cd_full_student_mode:
                payload["conditioning_stack"] = {
                    key: model_paths[key]
                    for key in (
                        "video_dit_checkpoint",
                        "trajectory_checkpoint",
                        "proprio_encoder_checkpoint",
                    )
                    if key in model_paths
                }
                if self.idm_action_conditioning_with_trajectory_control or self.freeze_trajectory_controlnet_during_action_training:
                    payload["video_condition_training"] = "idm_teacher_forcing"
                    payload["recommended_inference_steps"] = {"video": 1, "action": 10}
            if self.train_video_lora_with_trajectory_control:
                payload["video_lora"] = {
                    key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                    for key, value in self.video_expert.lora_state_dict().items()
                }
            if self.train_action_lora_with_trajectory_control:
                payload["action_lora"] = {
                    key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                    for key, value in self.action_expert.lora_state_dict().items()
                }
            elif self.train_action_dit_with_trajectory_control or self.action_cd_full_student_mode:
                payload["action_expert"] = self._checkpoint_state_dict(self.action_expert)
            if self.train_video_dit_with_trajectory_control:
                payload["video_expert"] = self._checkpoint_state_dict(self.video_expert)
        elif self.train_action_lora_with_trajectory_control:
            payload = {
                "action_lora": {
                    key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                    for key, value in self.action_expert.lora_state_dict().items()
                },
                "action_lora_config": self.action_lora_config,
                "video_lora_config": self.video_lora_config,
                "action_video_attention_mode": self.action_video_attention_mode,
                "step": step,
                "torch_dtype": str(self.torch_dtype),
            }
            if self.train_video_lora_with_trajectory_control:
                payload["video_lora"] = {
                    key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                    for key, value in self.video_expert.lora_state_dict().items()
                }
        else:
            payload = {
                "mot": self._checkpoint_state_dict(self.mot),
                "step": step,
                "torch_dtype": str(self.torch_dtype),
            }
        # Proprio is small and may be frozen, but every deployable checkpoint
        # should remain self-contained regardless of the training branch above.
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self._checkpoint_state_dict(self.proprio_encoder)
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def _load_action_lora_from_payload(self, payload: dict[str, Any]) -> bool:
        if "action_lora" not in payload:
            return False
        lora_config = payload.get("action_lora_config", self.action_lora_config)
        normalized_payload_lora_config = ActionDiT.normalize_lora_config(lora_config)
        if not self.action_expert.has_lora():
            if normalized_payload_lora_config is None:
                raise ValueError(
                    "Checkpoint contains `action_lora` but no `action_lora_config`, "
                    "and current model has no ActionDiT LoRA modules."
                )
            self.action_lora_config = normalized_payload_lora_config
            self.train_action_lora_with_trajectory_control = self.action_lora_config is not None
            self.action_expert.apply_lora(self.action_lora_config)
            self.action_expert.to(device=self.device, dtype=self.torch_dtype)
        elif (
            normalized_payload_lora_config is not None
            and self.action_lora_config is not None
            and normalized_payload_lora_config != self.action_lora_config
        ):
            raise ValueError(
                "ActionDiT LoRA config mismatch between checkpoint and current model: "
                f"checkpoint={normalized_payload_lora_config}, current={self.action_lora_config}"
            )
        self.action_expert.load_lora_state_dict(payload["action_lora"], strict=True)
        return True

    def _load_video_lora_from_payload(self, payload: dict[str, Any]) -> bool:
        if "video_lora" not in payload:
            return False
        lora_config = payload.get("video_lora_config", self.video_lora_config)
        normalized_payload_lora_config = self.video_expert.normalize_lora_config(lora_config)
        if not self.video_expert.has_lora():
            if normalized_payload_lora_config is None:
                raise ValueError(
                    "Checkpoint contains `video_lora` but no `video_lora_config`, "
                    "and current model has no WanVideoDiT LoRA modules."
                )
            self.video_lora_config = normalized_payload_lora_config
            self.train_video_lora_with_trajectory_control = self.video_lora_config is not None
            self.video_expert.apply_lora(self.video_lora_config)
            self.video_expert.to(device=self.device, dtype=self.torch_dtype)
        elif (
            normalized_payload_lora_config is not None
            and self.video_lora_config is not None
            and normalized_payload_lora_config != self.video_lora_config
        ):
            raise ValueError(
                "WanVideoDiT LoRA config mismatch between checkpoint and current model: "
                f"checkpoint={normalized_payload_lora_config}, current={self.video_lora_config}"
            )
        self.video_expert.load_lora_state_dict(payload["video_lora"], strict=True)
        return True

    def _validate_checkpoint_conditioning_stack(self, payload: dict[str, Any]) -> None:
        checkpoint_stack = payload.get("conditioning_stack")
        if not isinstance(checkpoint_stack, dict):
            return
        for key in (
            "video_dit_checkpoint",
            "trajectory_checkpoint",
            "proprio_encoder_checkpoint",
        ):
            checkpoint_path = checkpoint_stack.get(key)
            configured_path = getattr(self, "model_paths", {}).get(key)
            if checkpoint_path in (None, "", "null") or configured_path in (None, "", "null"):
                continue
            if Path(str(checkpoint_path)).expanduser().resolve() != Path(
                str(configured_path)
            ).expanduser().resolve():
                raise ValueError(
                    f"Checkpoint conditioning stack mismatch for `{key}`: "
                    f"checkpoint={checkpoint_path}, configured={configured_path}."
                )

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict):
            self._validate_checkpoint_conditioning_stack(payload)
        if isinstance(payload, dict) and "idm_action_conditioning_with_trajectory_control" in payload:
            checkpoint_mode = bool(payload["idm_action_conditioning_with_trajectory_control"])
            if checkpoint_mode != self.idm_action_conditioning_with_trajectory_control:
                logger.info(
                    "Adopting IDM controlled action-conditioning mode from checkpoint: %s -> %s",
                    self.idm_action_conditioning_with_trajectory_control,
                    checkpoint_mode,
                )
                self.idm_action_conditioning_with_trajectory_control = checkpoint_mode
        if (
            self.trajectory_controlnet is not None
            and isinstance(payload, dict)
            and isinstance(payload.get("trajectory_controlnet"), dict)
        ):
            validate_checkpoint_conditioning_mode(
                self.trajectory_controlnet,
                payload,
                payload["trajectory_controlnet"],
            )
        if (
            "action_expert" in payload
            and hasattr(self.action_expert, "has_lora")
            and self.action_expert.has_lora()
        ):
            logger.info(
                "Checkpoint contains a full `action_expert`; "
                "removing ActionDiT LoRA wrappers before loading."
            )
            self.enable_action_cd_full_student()
        is_trajectory_only_checkpoint = (
            "trajectory_controlnet" in payload
            and "mot" not in payload
            and "dit" not in payload
        )
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=False)
        elif "video_expert" in payload:
            self.video_expert.load_state_dict(payload["video_expert"], strict=False)
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        elif "generator" in payload:
            logger.info("Loading distilled `generator` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["generator"], strict=False)
        elif "trajectory_controlnet" in payload and self.trajectory_controlnet is not None:
            logger.info("Loading trajectory-control-only checkpoint: %s", path)
        elif "action_lora" in payload or "video_lora" in payload:
            logger.info("Loading LoRA-only checkpoint: %s", path)
        else:
            raise ValueError(
                f"Checkpoint missing `mot`, `dit`, `generator`, compatible "
                f"`trajectory_controlnet`, `action_lora`, `video_lora`, or `video_expert` keys: {path}"
            )
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            elif not is_trajectory_only_checkpoint and "action_lora" not in payload:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        if self.trajectory_controlnet is not None:
            if "trajectory_controlnet" in payload:
                self.trajectory_controlnet.load_state_dict(payload["trajectory_controlnet"], strict=True)
            else:
                logger.warning(
                    "Checkpoint has no `trajectory_controlnet` weights; keeping current trajectory control params."
                )
            if "action_expert" in payload:
                self.action_expert.load_state_dict(payload["action_expert"], strict=True)
            elif "action_lora" in payload:
                self._load_action_lora_from_payload(payload)
            elif self.train_action_dit_with_trajectory_control:
                logger.warning(
                    "Checkpoint has no `action_expert` weights; keeping current ActionDiT params."
                )
            elif self.train_action_lora_with_trajectory_control and is_trajectory_only_checkpoint:
                logger.warning(
                    "Checkpoint has no `action_lora` weights; keeping current ActionDiT LoRA params."
                )
            if "video_lora" in payload:
                self._load_video_lora_from_payload(payload)
            elif self.train_video_lora_with_trajectory_control:
                logger.warning(
                    "Checkpoint has no `video_lora` weights; keeping current WanVideoDiT LoRA params."
                )
        elif "trajectory_controlnet" in payload:
            logger.warning(
                "Checkpoint contains `trajectory_controlnet` weights but current model has no controlnet; ignoring."
            )
        else:
            if "action_lora" in payload:
                self._load_action_lora_from_payload(payload)
            if "video_lora" in payload:
                self._load_video_lora_from_payload(payload)

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)

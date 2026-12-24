import logging
import os
import inspect
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image
import numpy as np
from einops import repeat
from omegaconf import OmegaConf

from .trainer import Wan22Trainer, instantiate_model_for_training
from .video_distillation_trainer import VideoDistillationTrainer
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.video_io import save_mp4
from .utils import misc

logger = get_logger(__name__)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    if not isinstance(mixed_precision, str):
        raise ValueError(f"`mixed_precision` must be str, got {type(mixed_precision)}")
    key = mixed_precision.strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def create_wan22_model(
    model_id: str,
    tokenizer_model_id: str,
    dit_config,
    tokenizer_max_len: int = 512,
    train_shift: float = 5.0,
    infer_shift: float = 5.0,
    num_train_timesteps: int = 1000,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.wan22 import Wan22Core

    if isinstance(dit_config, DictConfig):
        dit_config = OmegaConf.to_container(dit_config, resolve=True)
    if not isinstance(dit_config, dict):
        raise ValueError(f"`dit_config` must resolve to a dict, got {type(dit_config)}")

    return Wan22Core.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        redirect_common_files=bool(redirect_common_files),
        dit_config=dit_config,
        train_shift=float(train_shift),
        infer_shift=float(infer_shift),
        num_train_timesteps=int(num_train_timesteps),
    )


def create_video_dmd_stage2(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 128,
    load_text_encoder: bool = False,
    redirect_common_files: bool = True,
    teacher_checkpoint: str | None = None,
    init_checkpoint: str | None = None,
    init_load_critic: bool = True,
    require_teacher_checkpoint: bool = False,
    require_init_checkpoint: bool = False,
    video_scheduler=None,
    student_steps: int = 2,
    teacher_eval_steps: int = 10,
    min_score_timestep: float = 20.0,
    max_score_timestep: float = 980.0,
    action_probe=None,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.video_distillation import build_video_dmd_stage2_model

    default_stage2_teacher_checkpoint = "./checkpoints/fastwam_release/robotwin_uncond_3cam_384_joint.pt"
    if isinstance(action_probe, DictConfig):
        action_probe = OmegaConf.to_container(action_probe, resolve=True)
    if action_probe is None:
        action_probe = {}
    if not isinstance(action_probe, dict):
        raise ValueError(f"`action_probe` must be dict-like, got {type(action_probe)}")
    action_probe_enabled = bool(action_probe.get("enabled", False))
    if teacher_checkpoint in (None, "", "null") and not action_probe_enabled:
        teacher_checkpoint = default_stage2_teacher_checkpoint

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")
    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")
    if bool(require_teacher_checkpoint) and teacher_checkpoint in (None, "", "null"):
        raise ValueError("`teacher_checkpoint` is required for video DMD Stage 2.")
    if bool(require_init_checkpoint) and init_checkpoint in (None, "", "null"):
        raise ValueError("`init_checkpoint` is required for this video DMD Stage 2 config.")

    return build_video_dmd_stage2_model(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        redirect_common_files=bool(redirect_common_files),
        teacher_checkpoint=teacher_checkpoint,
        init_checkpoint=init_checkpoint,
        init_load_critic=bool(init_load_critic),
        train_shift=float(video_scheduler.get("train_shift", 5.0)),
        infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        student_steps=int(student_steps),
        teacher_eval_steps=int(teacher_eval_steps),
        min_score_timestep=float(min_score_timestep),
        max_score_timestep=float(max_score_timestep),
        action_probe=action_probe,
        model_dtype=model_dtype,
        device=device,
    )


def create_video_fastadapter_stage3(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    trajectory_control_config,
    tokenizer_max_len: int = 128,
    load_text_encoder: bool = False,
    redirect_common_files: bool = True,
    fast_generator_checkpoint: str | None = None,
    slow_adapter_checkpoint: str | None = None,
    discriminator_checkpoint: str | None = None,
    video_scheduler=None,
    student_steps: int = 2,
    trajectory_control_scale: float = 1.0,
    discriminator_layer_indices=None,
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
):
    from .models.wan22.video_distillation import build_video_fastadapter_stage3_model

    if fast_generator_checkpoint in (None, "", "null"):
        raise ValueError("`fast_generator_checkpoint` is required for Stage 3.")
    if slow_adapter_checkpoint in (None, "", "null"):
        raise ValueError("`slow_adapter_checkpoint` is required for Stage 3.")
    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if isinstance(trajectory_control_config, DictConfig):
        trajectory_control_config = OmegaConf.to_container(trajectory_control_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")
    if not isinstance(trajectory_control_config, dict):
        raise ValueError(
            f"`trajectory_control_config` must resolve to a dict, got {type(trajectory_control_config)}"
        )
    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")
    if discriminator_layer_indices is None:
        discriminator_layer_indices = [13, 21, 29]

    return build_video_fastadapter_stage3_model(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        video_dit_config=video_dit_config,
        trajectory_control_config=trajectory_control_config,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        redirect_common_files=bool(redirect_common_files),
        fast_generator_checkpoint=str(fast_generator_checkpoint),
        slow_adapter_checkpoint=str(slow_adapter_checkpoint),
        discriminator_checkpoint=discriminator_checkpoint,
        train_shift=float(video_scheduler.get("train_shift", 5.0)),
        infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        student_steps=int(student_steps),
        trajectory_control_scale=float(trajectory_control_scale),
        discriminator_layer_indices=discriminator_layer_indices,
        discriminator_hidden_dim=int(discriminator_hidden_dim),
        gan_g_weight=float(gan_g_weight),
        gan_d_weight=float(gan_d_weight),
        diffusion_weight_start=float(diffusion_weight_start),
        diffusion_weight_end=float(diffusion_weight_end),
        diffusion_weight_steps=int(diffusion_weight_steps),
        min_score_timestep=float(min_score_timestep),
        max_score_timestep=float(max_score_timestep),
        model_dtype=model_dtype,
        device=device,
    )


def create_fastwam(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    trajectory_control_config=None,
    trajectory_control_scale: float = 1.0,
    train_action_dit_with_trajectory_control: bool = False,
    train_video_dit_with_trajectory_control: bool = False,
    freeze_trajectory_controlnet_during_action_training: bool = False,
    action_lora_config=None,
    video_lora_config=None,
    action_video_attention_mode: str = "first_frame",
    trajectory_checkpoint: str | None = None,
    require_trajectory_checkpoint: bool = False,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam import FastWAM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    if isinstance(trajectory_control_config, DictConfig):
        trajectory_control_config = OmegaConf.to_container(trajectory_control_config, resolve=True)
    if trajectory_control_config is not None and not isinstance(trajectory_control_config, dict):
        raise ValueError(
            "`trajectory_control_config` must resolve to a dict or None, "
            f"got {type(trajectory_control_config)}"
        )
    if isinstance(action_lora_config, DictConfig):
        action_lora_config = OmegaConf.to_container(action_lora_config, resolve=True)
    if action_lora_config is not None and not isinstance(action_lora_config, dict):
        raise ValueError(
            "`action_lora_config` must resolve to a dict or None, "
            f"got {type(action_lora_config)}"
        )
    if isinstance(video_lora_config, DictConfig):
        video_lora_config = OmegaConf.to_container(video_lora_config, resolve=True)
    if video_lora_config is not None and not isinstance(video_lora_config, dict):
        raise ValueError(
            "`video_lora_config` must resolve to a dict or None, "
            f"got {type(video_lora_config)}"
        )

    model = FastWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        trajectory_control_config=trajectory_control_config,
        trajectory_control_scale=float(trajectory_control_scale),
        train_action_dit_with_trajectory_control=bool(train_action_dit_with_trajectory_control),
        train_video_dit_with_trajectory_control=bool(train_video_dit_with_trajectory_control),
        freeze_trajectory_controlnet_during_action_training=bool(
            freeze_trajectory_controlnet_during_action_training
        ),
        action_lora_config=action_lora_config,
        video_lora_config=video_lora_config,
        action_video_attention_mode=str(action_video_attention_mode),
    )

    has_trajectory_checkpoint = trajectory_checkpoint not in (None, "", "null")
    if not has_trajectory_checkpoint and bool(require_trajectory_checkpoint):
        raise ValueError("`model.trajectory_checkpoint` is required for this FastWAM config.")
    if has_trajectory_checkpoint:
        if model.trajectory_controlnet is None:
            raise ValueError(
                "`model.trajectory_checkpoint` was provided, but trajectory control is disabled."
            )
        from .models.wan22.video_distillation import load_trajectory_checkpoint

        load_trajectory_checkpoint(
            model.trajectory_controlnet,
            str(trajectory_checkpoint),
            strict=True,
        )
        model.model_paths["trajectory_checkpoint"] = str(trajectory_checkpoint)
        logger.info("Loaded FastWAM trajectory ControlNet checkpoint: %s", trajectory_checkpoint)
    return model


def create_fastwam_joint(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam_joint import FastWAMJoint

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAMJoint.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_fastwam_idm(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    trajectory_control_config=None,
    trajectory_control_scale: float = 1.0,
    train_action_dit_with_trajectory_control: bool = False,
    train_video_dit_with_trajectory_control: bool = False,
    freeze_trajectory_controlnet_during_action_training: bool = False,
    video_cond_noise_prob: float = 0.5,
    action_lora_config=None,
    action_video_attention_mode: str = "all_video",
    idm_action_conditioning_with_trajectory_control: bool = False,
    video_dit_checkpoint: str | None = None,
    require_video_dit_checkpoint: bool = False,
    trajectory_checkpoint: str | None = None,
    require_trajectory_checkpoint: bool = False,
    proprio_encoder_checkpoint: str | None = None,
    require_proprio_encoder_checkpoint: bool = False,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam_idm import (
        FastWAMIDM,
    )

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    if isinstance(trajectory_control_config, DictConfig):
        trajectory_control_config = OmegaConf.to_container(trajectory_control_config, resolve=True)
    if trajectory_control_config is not None and not isinstance(trajectory_control_config, dict):
        raise ValueError(
            "`trajectory_control_config` must resolve to a dict or None, "
            f"got {type(trajectory_control_config)}"
        )
    if isinstance(action_lora_config, DictConfig):
        action_lora_config = OmegaConf.to_container(action_lora_config, resolve=True)
    if action_lora_config is not None and not isinstance(action_lora_config, dict):
        raise ValueError(
            "`action_lora_config` must resolve to a dict or None, "
            f"got {type(action_lora_config)}"
        )

    model = FastWAMIDM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        trajectory_control_config=trajectory_control_config,
        trajectory_control_scale=float(trajectory_control_scale),
        train_action_dit_with_trajectory_control=bool(train_action_dit_with_trajectory_control),
        train_video_dit_with_trajectory_control=bool(train_video_dit_with_trajectory_control),
        freeze_trajectory_controlnet_during_action_training=bool(
            freeze_trajectory_controlnet_during_action_training
        ),
        video_cond_noise_prob=float(video_cond_noise_prob),
        action_lora_config=action_lora_config,
        action_video_attention_mode=str(action_video_attention_mode),
        idm_action_conditioning_with_trajectory_control=bool(
            idm_action_conditioning_with_trajectory_control
        ),
    )
    has_video_checkpoint = video_dit_checkpoint not in (None, "", "null")
    has_trajectory_checkpoint = trajectory_checkpoint not in (None, "", "null")
    has_proprio_checkpoint = proprio_encoder_checkpoint not in (None, "", "null")
    if not has_video_checkpoint and bool(require_video_dit_checkpoint):
        raise ValueError("`model.video_dit_checkpoint` is required for this FastWAMIDM config.")
    if not has_proprio_checkpoint and bool(require_proprio_encoder_checkpoint):
        raise ValueError("`model.proprio_encoder_checkpoint` is required for this FastWAMIDM config.")
    if not has_trajectory_checkpoint and bool(require_trajectory_checkpoint):
        raise ValueError("`model.trajectory_checkpoint` is required for this FastWAMIDM config.")
    if has_trajectory_checkpoint and model.trajectory_controlnet is None:
        raise ValueError(
            "`model.trajectory_checkpoint` was provided, but trajectory control is disabled."
        )

    from .models.wan22.video_distillation import (
        load_idm_base_components_checkpoint,
        load_proprio_encoder_checkpoint,
        load_trajectory_checkpoint,
        load_video_dit_checkpoint,
    )

    same_base_checkpoint = (
        has_video_checkpoint
        and has_proprio_checkpoint
        and Path(str(video_dit_checkpoint)).expanduser().resolve()
        == Path(str(proprio_encoder_checkpoint)).expanduser().resolve()
    )
    if same_base_checkpoint:
        load_idm_base_components_checkpoint(
            model.video_expert,
            model.proprio_encoder,
            str(video_dit_checkpoint),
            video_strict=False,
        )
        logger.info(
            "Loaded frozen IDM video expert and proprio encoder from base checkpoint: %s",
            video_dit_checkpoint,
        )
    else:
        if has_video_checkpoint:
            load_video_dit_checkpoint(model.video_expert, str(video_dit_checkpoint), strict=False)
            logger.info("Loaded frozen IDM video expert checkpoint: %s", video_dit_checkpoint)
        if has_proprio_checkpoint:
            load_proprio_encoder_checkpoint(model.proprio_encoder, str(proprio_encoder_checkpoint))
            logger.info("Loaded frozen IDM proprio encoder checkpoint: %s", proprio_encoder_checkpoint)
    if has_trajectory_checkpoint:
        load_trajectory_checkpoint(
            model.trajectory_controlnet,
            str(trajectory_checkpoint),
            strict=True,
        )
        logger.info("Loaded IDM trajectory ControlNet checkpoint: %s", trajectory_checkpoint)

    if has_video_checkpoint:
        model.model_paths["video_dit_checkpoint"] = str(video_dit_checkpoint)
    if has_proprio_checkpoint:
        model.model_paths["proprio_encoder_checkpoint"] = str(proprio_encoder_checkpoint)
    if has_trajectory_checkpoint:
        model.model_paths["trajectory_checkpoint"] = str(trajectory_checkpoint)
    return model


def build_datasets(data_cfg: DictConfig):
    train_ds = instantiate(data_cfg.train)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if data_cfg.get("val") is None:
        val_ds = train_ds
    else:
        train_stats_path = data_cfg.train.get("pretrained_norm_stats")
        default_stats_path = os.path.join(misc.get_work_dir(), "dataset_stats.json")
        val_stats_path = data_cfg.val.get("pretrained_norm_stats")
        pretrained_norm_stats = val_stats_path or train_stats_path or default_stats_path
        logger.info("Building val dataset with pretrained_norm_stats: %s", pretrained_norm_stats)
        val_ds = instantiate(data_cfg.val, pretrained_norm_stats=pretrained_norm_stats)
    return train_ds, val_ds


def _resolve_train_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    device_count = torch.cuda.device_count()
    if device_count <= 1:
        return "cuda:0"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank < 0 or local_rank >= device_count:
        return "cuda:0"
    return f"cuda:{local_rank}"


def run_training(cfg: DictConfig):
    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(cfg.output_dir)
    config_payload = OmegaConf.to_container(cfg, resolve=True)
    with open(Path(cfg.output_dir) / "config.yaml", "w") as f:
        OmegaConf.save(config_payload, f)

    model_device = _resolve_train_device()
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
    model_init_seed = cfg.get("model_init_seed", None)
    if model_init_seed is not None:
        logger.info("Seeding model initialization with model_init_seed=%d", int(model_init_seed))
        set_global_seed(int(model_init_seed))
    model = instantiate_model_for_training(
        cfg,
        model_dtype=model_dtype,
        device=model_device,
        role="student",
    )
    train_ds, val_ds = build_datasets(cfg.data)

    trainer_name = str(cfg.get("trainer", "wan22")).strip().lower()
    trainer_cls = VideoDistillationTrainer if trainer_name in {
        "video_dmd_stage2",
        "video_fastadapter_stage3",
    } else Wan22Trainer

    trainer = trainer_cls(
        cfg=cfg,
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
    )
    trainer.train()

def run_inference(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)
    inference_cfg = cfg.inference
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(inference_cfg.device))
    checkpoint_path = inference_cfg.get("checkpoint_path")
    if checkpoint_path:
        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            logger.info("Loading finetuned checkpoint: %s", checkpoint_path)
            model.load_checkpoint(checkpoint_path)
        else:
            logger.warning("Checkpoint not found, skipping load: %s", checkpoint_path)
    model.eval()
    
    def center_crop_resize(img: Image, width: int, height: int) -> Image.Image:
        src_w, src_h = img.size
        scale = max(width / src_w, height / src_h)
        resized = img.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
        rw, rh = resized.size
        left = max((rw - width) // 2, 0)
        top = max((rh - height) // 2, 0)
        return resized.crop((left, top, left + width, top + height))

    input_image = Image.open(str(inference_cfg.input_image_path)).convert("RGB")
    input_image = center_crop_resize(input_image, width=inference_cfg.width, height=inference_cfg.height)
    arr = np.array(input_image, dtype=np.float32)
    x = torch.from_numpy(arr)
    x = x.to(device=model.device, dtype=model.torch_dtype)
    x = x * (2.0 / 255.0) - 1.0
    x = repeat(x, "H W C -> B C H W", B=1)
    output_mp4 = str(inference_cfg.output_mp4)

    infer_kwargs = {
        "prompt": str(inference_cfg.prompt),
        "negative_prompt": str(inference_cfg.negative_prompt),
        "text_cfg_scale": float(inference_cfg.text_cfg_scale),
        "action_cfg_scale": float(inference_cfg.action_cfg_scale),
        "input_image": x,
        "num_frames": int(inference_cfg.num_frames),
        "num_inference_steps": int(inference_cfg.num_inference_steps),
        "sigma_shift": None if inference_cfg.get("sigma_shift") is None else float(inference_cfg.sigma_shift),
        "seed": int(inference_cfg.seed),
        "rand_device": str(inference_cfg.rand_device),
        "tiled": bool(inference_cfg.tiled),
    }

    infer_out = model.infer(**infer_kwargs)
    video = infer_out["video"]
    save_mp4(video, output_mp4, fps=15)
    logger.info("Saved inference video to %s", output_mp4)
    return output_mp4

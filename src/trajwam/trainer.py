import logging
import json
import inspect
import os
import re
from math import ceil, cos, pi
from pathlib import Path
import time

import numpy as np
import torch
from accelerate import Accelerator
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .fixed_validation import (
    DOMINO_TASKS,
    FixedValidationPanel,
    collect_window_metadata,
    evaluate_fixed_denoising_panel,
    select_fixed_validation_panel,
)
from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


def instantiate_model_for_training(
    cfg: DictConfig,
    *,
    model_dtype: torch.dtype,
    device: str,
    role: str = "student",
    skip_transient_loads: bool = True,
):
    """Build a training model without loading weights that Action-CD replaces."""
    ode_distill_cfg = cfg.get("ode_distill", None)
    action_cd_enabled = bool(
        ode_distill_cfg is not None
        and bool(ode_distill_cfg.get("enabled", False))
        and bool(ode_distill_cfg.get("action_only", False))
    )
    if not action_cd_enabled:
        return instantiate(cfg.model, model_dtype=model_dtype, device=device)

    if not skip_transient_loads:
        logger.info(
            "Building independent Action-CD %s model with pretrained video/action "
            "components for the fake-score initialization.",
            role,
        )
        return instantiate(
            cfg.model,
            model_dtype=model_dtype,
            device=device,
            action_lora_config=None,
        )

    logger.info(
        "Building lightweight Action-CD %s model skeleton; skipping transient "
        "pretrained DiT, video/proprio checkpoint, and ActionDiT LoRA loads.",
        role,
    )
    overrides = {
        "model_dtype": model_dtype,
        "device": device,
        "skip_dit_load_from_pretrain": True,
        "action_lora_config": None,
    }
    for checkpoint_key, required_key in (
        ("video_dit_checkpoint", "require_video_dit_checkpoint"),
        ("proprio_encoder_checkpoint", "require_proprio_encoder_checkpoint"),
    ):
        if checkpoint_key in cfg.model:
            overrides[checkpoint_key] = None
        if required_key in cfg.model:
            overrides[required_key] = False
    return instantiate(cfg.model, **overrides)


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.prefetch_factor = cfg.get("prefetch_factor", None)
        self.prefetch_factor = None if self.prefetch_factor in (None, "null") else int(self.prefetch_factor)
        self.persistent_workers = bool(cfg.get("persistent_workers", False))
        self.pin_memory = bool(cfg.get("pin_memory", torch.cuda.is_available()))
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.save_training_state = bool(cfg.get("save_training_state", True))
        save_state_every = cfg.get("save_state_every", None)
        self.save_state_every = (
            None if save_state_every in (None, "null") else int(save_state_every)
        )
        if self.save_state_every is not None and self.save_state_every <= 0:
            raise ValueError("`save_state_every` must be positive when configured.")
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        fixed_validation_cfg = cfg.get("fixed_validation", None)
        self.fixed_validation_enabled = bool(
            fixed_validation_cfg is not None
            and bool(fixed_validation_cfg.get("enabled", False))
        )
        self.fixed_validation_every = (
            int(fixed_validation_cfg.get("every_steps", 500))
            if self.fixed_validation_enabled
            else 0
        )
        if self.fixed_validation_enabled and self.fixed_validation_every <= 0:
            raise ValueError("`fixed_validation.every_steps` must be positive when enabled.")
        self.fixed_validation_samples_per_task = (
            int(fixed_validation_cfg.get("samples_per_task", 8))
            if self.fixed_validation_enabled
            else 0
        )
        self.fixed_validation_selection_seed = (
            int(fixed_validation_cfg.get("selection_seed", fixed_validation_cfg.get("seed", 42)))
            if self.fixed_validation_enabled
            else 0
        )
        self.fixed_validation_noise_seed = (
            int(fixed_validation_cfg.get("noise_seed", fixed_validation_cfg.get("seed", 42000)))
            if self.fixed_validation_enabled
            else 0
        )
        self.fixed_validation_panel: FixedValidationPanel | None = None
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        
        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        self._weight_resume_preloaded = False
        self._action_cd_weight_resume_global_step = None
        self._preload_action_cd_student_if_needed()
        self._preload_weight_resume_if_needed()
        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT (+ optional proprio encoder) as trainable when ZeRO builds optimizer state.
        self._apply_model_train_mode(self.model)
        self._validate_action_cd_trainable_modules_if_needed()
        self._validate_frozen_idm_trainable_modules_if_needed()
        self._validate_full_joint_action_trainable_modules_if_needed()
        self._validate_fixed_controlnet_action_lora_training_if_needed()
        self._validate_no_controlnet_action_lora_training_if_needed()
        trainable_params = self._get_trainable_parameters(self.model)
        optimizer_params = self._build_optimizer_param_groups(trainable_params)
        deepspeed_plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
        deepspeed_config = getattr(deepspeed_plugin, "deepspeed_config", {}) or {}
        zero_config = deepspeed_config.get("zero_optimization", {}) or {}
        offload_optimizer = zero_config.get("offload_optimizer", {}) or {}
        optimizer_offload_device = str(offload_optimizer.get("device", "none")).strip().lower()
        self.optimizer_uses_cpu_offload = optimizer_offload_device == "cpu"
        if self.optimizer_uses_cpu_offload:
            from deepspeed.ops.adam import DeepSpeedCPUAdam

            self.optimizer = DeepSpeedCPUAdam(
                optimizer_params,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.95),
                adamw_mode=True,
                fp32_optimizer_states=True,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                optimizer_params,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.95),
            )
        logger.info(
            "Optimizer groups: %s",
            ", ".join(
                "%s(params=%.3fM, lr=%.3e)"
                % (
                    group.get("name", f"group_{index}"),
                    sum(parameter.numel() for parameter in group["params"]) / 1.0e6,
                    float(group["lr"]),
                )
                for index, group in enumerate(self.optimizer.param_groups)
            ),
        )
        logger.info("Optimizer CPU offload: %s", self.optimizer_uses_cpu_offload)
        
        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        scheduler_total_steps = cfg.get("scheduler_total_steps", None)
        self.scheduler_total_steps = (
            total_train_steps
            if scheduler_total_steps in (None, "null")
            else int(scheduler_total_steps)
        )
        if self.scheduler_total_steps < self.max_steps:
            raise ValueError(
                "`scheduler_total_steps` must be greater than or equal to `max_steps`: "
                f"scheduler_total_steps={self.scheduler_total_steps}, max_steps={self.max_steps}."
            )
        self.lr_scheduler_type = str(cfg.lr_scheduler_type).strip().lower()
        cfg_warmup_steps = cfg.get("warmup_steps", None)
        warmup_steps = (
            int(self.scheduler_total_steps * 0.05)
            if cfg_warmup_steps is None
            else int(cfg_warmup_steps)
        )
        self.warmup_steps = min(
            max(warmup_steps, 0), self.scheduler_total_steps - 1
        )
        self.scheduler = self._build_scheduler(
            scheduler_type=self.lr_scheduler_type,
            total_train_steps=self.scheduler_total_steps,
            warmup_steps=self.warmup_steps,
        )
        logger.info(
            "Training stop/scheduler horizon: max_steps=%d scheduler_total_steps=%d warmup_steps=%d.",
            self.max_steps,
            self.scheduler_total_steps,
            self.warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")
        self.fixed_validation_dir = os.path.join(self.output_dir, "fixed_validation")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)
        ensure_dir(self.fixed_validation_dir)

        self._init_fixed_validation_panel()

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.teacher_model = None
        self.ode_target_model = None
        self.ode_target_param_names: list[str] = []
        self.ode_target_ema_decay = 0.0
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()
        self._init_ode_distill_teacher()
        self._init_ode_distill_target_student()

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _init_fixed_validation_panel(self):
        if not self.fixed_validation_enabled:
            return
        if self.val_dataset is None:
            raise ValueError("Fixed validation requires a validation dataset.")
        panel = select_fixed_validation_panel(
            collect_window_metadata(self.val_dataset),
            windows_per_task=self.fixed_validation_samples_per_task,
            selection_seed=self.fixed_validation_selection_seed,
            noise_seed=self.fixed_validation_noise_seed,
            expected_tasks=DOMINO_TASKS,
        )
        self.fixed_validation_panel = panel
        if self.accelerator.is_main_process:
            panel_path = os.path.join(self.fixed_validation_dir, "panel.json")
            panel.save(panel_path)
            logger.info(
                "Fixed validation panel: path=%s tasks=%d samples=%d every_steps=%d.",
                panel_path,
                len(panel.tasks),
                len(panel.entries),
                self.fixed_validation_every,
            )
        self.accelerator.wait_for_everyone()

    def evaluate_fixed_validation(self):
        if self.fixed_validation_panel is None:
            return None
        model = self.accelerator.unwrap_model(self.model)
        result = evaluate_fixed_denoising_panel(
            model,
            self.val_dataset,
            self.fixed_validation_panel,
            device=self.accelerator.device,
            autocast_context=self.accelerator.autocast,
        )
        result["step"] = int(self.global_step)
        result["global_step"] = int(self.global_step)
        if self.accelerator.is_main_process:
            output_path = os.path.join(
                self.fixed_validation_dir,
                f"step_{self.global_step:06d}.json",
            )
            with open(output_path, "w", encoding="utf-8") as handle:
                json.dump(result, handle, ensure_ascii=True, indent=2, sort_keys=True)
                handle.write("\n")
            metrics = result["metrics"]
            logger.info(
                "[fixed-val] step=%d action_loss=%.6f video_loss=%.6f samples=%d path=%s",
                self.global_step,
                float(metrics.get("task_macro_loss_action", float("nan"))),
                float(metrics.get("task_macro_loss_video", float("nan"))),
                int(metrics["sample_count"]),
                output_path,
            )
            self._wandb_log(
                {
                    f"fixed_validation/{key}": float(value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                }
            )
        self.accelerator.wait_for_everyone()
        return result

    @staticmethod
    def _action_cd_enabled(ode_distill_cfg) -> bool:
        return bool(
            ode_distill_cfg is not None
            and bool(ode_distill_cfg.get("enabled", False))
            and bool(ode_distill_cfg.get("action_only", False))
        )

    @staticmethod
    def _joint_action_cd_enabled(ode_distill_cfg) -> bool:
        if not Wan22Trainer._action_cd_enabled(ode_distill_cfg):
            return False
        mode = str(ode_distill_cfg.get("mode", "")).strip().lower()
        return mode in {
            "joint_endpoint",
            "joint_ode_endpoint",
            "joint_final",
            "joint_consistency",
            "joint_flash_ema",
            "joint_dmd",
        }

    @staticmethod
    def _action_cd_loss_method(ode_distill_cfg) -> str:
        mode = str(ode_distill_cfg.get("mode", "flash_ema")).strip().lower()
        if mode in {"action_dmd", "dmd_action", "action_distribution_matching"}:
            return "action_dmd_distill_loss"
        if mode in {"joint_dmd", "dmd_joint", "joint_distribution_matching"}:
            return "trajectory_joint_dmd_distill_loss"
        if mode in {"joint_endpoint", "joint_ode_endpoint", "joint_final"}:
            return "trajectory_joint_ode_distill_loss"
        if mode in {"joint_consistency", "joint_flash_ema"}:
            return "trajectory_joint_ode_distill_loss"
        if mode in {"teacher_endpoint", "ode_endpoint", "trajectory_endpoint"}:
            return "action_teacher_endpoint_distill_loss"
        if mode in {"flash_ema", "flash_v2", "flashwam_ema", "consistency_ema"}:
            return "action_consistency_distill_loss"
        raise ValueError(f"Unsupported action-only ODE distillation mode: {mode!r}")

    def _load_action_cd_base_checkpoint(self, model, ode_distill_cfg, *, role: str):
        base_checkpoint = ode_distill_cfg.get("base_checkpoint", None)
        if base_checkpoint in (None, "", "null"):
            raise ValueError(
                "Action CD requires `ode_distill.base_checkpoint` so the ActionDiT "
                "is composed with the intended pretrained backbone."
            )
        base_path = Path(str(base_checkpoint))
        if not base_path.exists():
            raise FileNotFoundError(f"Action-CD base checkpoint not found: {base_path}")

        logger.info("Loading Action-CD %s base checkpoint: %s", role, base_path)
        model.load_checkpoint(str(base_path), optimizer=None)

        model_paths = getattr(model, "model_paths", None)
        if isinstance(model_paths, dict):
            model_paths["proprio_encoder_checkpoint"] = str(base_path)

        model_cfg = self.cfg.get("model", None)
        proprio_checkpoint = (
            None
            if model_cfg is None
            else model_cfg.get("proprio_encoder_checkpoint", None)
        )
        if proprio_checkpoint in (None, "", "null"):
            return

        proprio_path = Path(str(proprio_checkpoint))
        if proprio_path.expanduser().resolve() == base_path.expanduser().resolve():
            return
        if not proprio_path.exists():
            raise FileNotFoundError(f"Action-CD proprio checkpoint not found: {proprio_path}")

        from .models.wan22.video_distillation import load_proprio_encoder_checkpoint

        load_proprio_encoder_checkpoint(model.proprio_encoder, str(proprio_path))
        if isinstance(model_paths, dict):
            model_paths["proprio_encoder_checkpoint"] = str(proprio_path)
        logger.info(
            "Overrode Action-CD %s frozen proprio encoder from checkpoint: %s",
            role,
            proprio_path,
        )

    @staticmethod
    def _load_action_cd_action_checkpoint(
        model,
        checkpoint_path: Path,
        *,
        role: str,
        expected_step: int | None = None,
    ) -> list[str]:
        payload = torch.load(checkpoint_path, map_location="cpu")
        if expected_step is not None:
            checkpoint_step = payload.get("step") if isinstance(payload, dict) else None
            if checkpoint_step is None:
                raise ValueError(
                    "Action-CD weight resume requires a checkpoint with top-level `step` metadata; "
                    f"none was found in {checkpoint_path}."
                )
            if int(checkpoint_step) != int(expected_step):
                raise ValueError(
                    "Action-CD weight resume step mismatch: "
                    f"checkpoint={checkpoint_step}, configured={expected_step}, path={checkpoint_path}."
                )
        action_state = payload.get("action_expert") if isinstance(payload, dict) else None
        if not hasattr(model, "action_expert") or not hasattr(model, "enable_action_cd_full_student"):
            raise ValueError("Action CD requires a model with `action_expert` and `enable_action_cd_full_student()`.")

        if isinstance(action_state, dict):
            merged = model.enable_action_cd_full_student()
            model.action_expert.load_state_dict(action_state, strict=True)
            source = "action_expert"
        elif isinstance(payload, dict) and isinstance(payload.get("action_lora"), dict):
            if not hasattr(model, "_load_action_lora_from_payload"):
                raise ValueError("Action CD model cannot load an `action_lora` checkpoint.")
            model._load_action_lora_from_payload(payload)
            merged = model.enable_action_cd_full_student()
            source = "action_lora"
        else:
            raise ValueError(
                "Action CD requires a checkpoint with top-level `action_expert` or `action_lora` weights; "
                f"neither was found in {checkpoint_path}"
            )

        proprio_state = payload.get("proprio_encoder") if isinstance(payload, dict) else None
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if isinstance(proprio_state, dict):
            if proprio_encoder is None:
                raise ValueError(
                    "Action checkpoint contains `proprio_encoder`, but the Action-CD model has "
                    "`proprio_dim=None`."
                )
            proprio_encoder.load_state_dict(proprio_state, strict=True)
            logger.info(
                "Loaded Action-CD %s frozen proprio encoder from checkpoint: %s",
                role,
                checkpoint_path,
            )
        else:
            proprio_source = getattr(model, "model_paths", {}).get(
                "proprio_encoder_checkpoint",
                "Action-CD base checkpoint",
            )
            logger.info(
                "Action-CD %s checkpoint has no `proprio_encoder`; retaining the frozen "
                "proprio encoder loaded from %s (action checkpoint=%s)",
                role,
                proprio_source,
                checkpoint_path,
            )
        logger.info(
            "Loaded Action-CD %s ActionDiT only from checkpoint: %s (source=%s)",
            role,
            checkpoint_path,
            source,
        )
        return merged

    def _restore_action_cd_conditioning_stack(self, model, ode_distill_cfg, *, role: str):
        joint_action_cd = self._joint_action_cd_enabled(ode_distill_cfg)
        role_key = str(role).strip().lower().replace(" ", "_")
        if role_key.startswith("teacher"):
            stack_role = "teacher"
        elif role_key.startswith("student"):
            stack_role = "student"
        else:
            stack_role = "target"

        model_cfg = self.cfg.get("model", None)
        legacy_video_checkpoint = (
            None if model_cfg is None else model_cfg.get("video_dit_checkpoint", None)
        )
        if joint_action_cd:
            video_checkpoint = ode_distill_cfg.get(
                f"{stack_role}_video_checkpoint",
                None if stack_role == "teacher" else ode_distill_cfg.get("student_video_checkpoint", None),
            )
        else:
            video_checkpoint = legacy_video_checkpoint

        video_path = None
        if video_checkpoint not in (None, "", "null"):
            video_path = Path(str(video_checkpoint))
            if not video_path.exists():
                raise FileNotFoundError(f"Action-CD video checkpoint not found: {video_path}")
        elif not (joint_action_cd and stack_role == "teacher"):
            required_key = (
                "ode_distill.student_video_checkpoint"
                if joint_action_cd
                else "model.video_dit_checkpoint"
            )
            raise ValueError(
                f"Action CD requires `{required_key}` so the student uses the selected "
                "distilled FastGenerator checkpoint."
            )

        trajectory_checkpoint = ode_distill_cfg.get(
            f"{stack_role}_trajectory_checkpoint",
            ode_distill_cfg.get("trajectory_checkpoint", None),
        )
        if trajectory_checkpoint in (None, "", "null"):
            raise ValueError(
                "Action CD requires `ode_distill.trajectory_checkpoint` so online video rollout "
                "uses an explicitly selected trajectory ControlNet."
            )
        trajectory_path = Path(str(trajectory_checkpoint))
        if not trajectory_path.exists():
            raise FileNotFoundError(f"Action-CD trajectory checkpoint not found: {trajectory_path}")
        if getattr(model, "trajectory_controlnet", None) is None:
            raise ValueError("Action CD requires a model with `trajectory_controlnet`.")

        from .models.wan22.video_distillation import (
            load_trajectory_checkpoint,
            load_video_dit_checkpoint,
        )

        if video_path is not None:
            load_video_dit_checkpoint(model.video_expert, str(video_path), strict=False)
        load_trajectory_checkpoint(model.trajectory_controlnet, str(trajectory_path), strict=True)
        model_paths = getattr(model, "model_paths", None)
        if isinstance(model_paths, dict):
            if video_path is not None:
                model_paths["video_dit_checkpoint"] = str(video_path)
            model_paths["trajectory_checkpoint"] = str(trajectory_path)
        logger.info(
            "Restored Action-CD %s conditioning stack: video=%s trajectory=%s",
            role,
            "pretrained slow base" if video_path is None else video_path,
            trajectory_path,
        )

    def _load_action_cd_model_stack(
        self,
        model,
        ode_distill_cfg,
        checkpoint_path: Path,
        *,
        role: str,
        expected_step: int | None = None,
    ) -> list[str]:
        self._load_action_cd_base_checkpoint(model, ode_distill_cfg, role=role)
        merged = self._load_action_cd_action_checkpoint(
            model,
            checkpoint_path,
            role=role,
            expected_step=expected_step,
        )
        # The Action checkpoint can contain stale video/control weights. Always restore
        # the deployment-time 1-step conditioning stack after loading ActionDiT.
        self._restore_action_cd_conditioning_stack(model, ode_distill_cfg, role=role)
        return merged

    def _preload_action_cd_student_if_needed(self):
        ode_distill_cfg = self.cfg.get("ode_distill", None)
        if not self._action_cd_enabled(ode_distill_cfg):
            return
        model = self.model
        if not hasattr(model, "enable_action_cd_full_student"):
            raise ValueError("`ode_distill.action_only=true` requires a model with `enable_action_cd_full_student()`.")

        init_checkpoint = ode_distill_cfg.get("student_init_checkpoint", None)
        if init_checkpoint in (None, "", "null"):
            init_checkpoint = self.resume
        if init_checkpoint in (None, "", "null"):
            init_checkpoint = ode_distill_cfg.get("teacher_checkpoint", None)
        if init_checkpoint in (None, "", "null"):
            raise ValueError("Action CD requires `ode_distill.student_init_checkpoint` or `resume`.")
        init_path = Path(str(init_checkpoint))
        if not init_path.exists():
            raise FileNotFoundError(f"Action CD student init checkpoint not found: {init_path}")

        weight_resume_step = ode_distill_cfg.get("weight_resume_global_step", None)
        if weight_resume_step in (None, "", "null"):
            weight_resume_step = None
        else:
            weight_resume_step = int(weight_resume_step)
            if weight_resume_step <= 0:
                raise ValueError("`ode_distill.weight_resume_global_step` must be positive.")

        logger.info("Initializing action-CD full student from checkpoint: %s", init_path)
        merged = self._load_action_cd_model_stack(
            model,
            ode_distill_cfg,
            init_path,
            role="student",
            expected_step=weight_resume_step,
        )
        if self._joint_action_cd_enabled(ode_distill_cfg):
            if not hasattr(model, "enable_joint_distill_student"):
                raise ValueError(
                    "Joint video+action distillation requires `enable_joint_distill_student()`."
                )
            model.enable_joint_distill_student()
        self._action_cd_weight_resume_global_step = weight_resume_step
        logger.info("Action-CD student initialization complete; merged_lora_modules=%d", len(merged))

    def _preload_weight_resume_if_needed(self):
        """Load weight-only initialization before optimizer master weights are built."""
        ode_distill_cfg = self.cfg.get("ode_distill", None)
        if self._action_cd_enabled(ode_distill_cfg):
            return
        resume = self.resume
        if resume in (None, "", "null"):
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info(
            "Preloading weight checkpoint before optimizer/DeepSpeed initialization: %s",
            resume,
        )
        self.model.load_checkpoint(str(resume_path), optimizer=None)
        self._weight_resume_preloaded = True

    def _validate_action_cd_trainable_modules_if_needed(self):
        ode_distill_cfg = self.cfg.get("ode_distill", None)
        if not self._action_cd_enabled(ode_distill_cfg):
            return
        trainable_names = [
            name
            for name, param in self.model.named_parameters()
            if param.requires_grad
        ]
        joint_mode = self._joint_action_cd_enabled(ode_distill_cfg)
        allowed_prefixes = (
            ("action_expert.", "mot.mixtures.action.", "video_expert.", "mot.mixtures.video.", "trajectory_controlnet.")
            if joint_mode
            else ("action_expert.", "mot.mixtures.action.")
        )
        invalid = [
            name
            for name in trainable_names
            if not name.startswith(allowed_prefixes)
        ]
        if invalid:
            raise ValueError(
            "Action-CD full-student mode has unexpected trainable parameters; "
                f"unexpected trainable params={invalid[:20]}{'...' if len(invalid) > 20 else ''}"
            )
        if not trainable_names:
            raise ValueError("Action-CD full-student mode found no trainable ActionDiT parameters.")
        logger.info(
            "Action-CD trainable parameter check passed: tensors=%d examples=%s",
            len(trainable_names),
            trainable_names[:8],
        )

    def _validate_frozen_idm_trainable_modules_if_needed(self):
        model = self.model
        if not bool(
            getattr(model, "freeze_trajectory_controlnet_during_action_training", False)
            and getattr(model, "idm_action_conditioning_with_trajectory_control", False)
        ):
            return
        trainable_names = [
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        ]
        invalid = [
            name
            for name in trainable_names
            if not (
                name.startswith("action_expert.")
                or name.startswith("mot.mixtures.action.")
            )
        ]
        if invalid:
            raise ValueError(
                "Frozen-stack IDM training expects only ActionDiT parameters to be trainable; "
                f"unexpected trainable params={invalid[:20]}"
            )
        if not trainable_names:
            raise ValueError("Frozen-stack IDM training found no trainable ActionDiT parameters.")
        logger.info(
            "Frozen-stack IDM trainable parameter check passed: tensors=%d examples=%s",
            len(trainable_names),
            trainable_names[:8],
        )

    def _validate_fixed_controlnet_action_lora_training_if_needed(self):
        if not bool(self.cfg.get("validate_fixed_controlnet_action_lora_training", False)):
            return

        model = self.model
        trajectory_controlnet = getattr(model, "trajectory_controlnet", None)
        action_expert = getattr(model, "action_expert", None)
        video_expert = getattr(model, "video_expert", None)
        if trajectory_controlnet is None or action_expert is None or video_expert is None:
            raise ValueError(
                "Fixed-ControlNet action-LoRA training requires video, action, and trajectory modules."
            )
        if not bool(getattr(model, "freeze_trajectory_controlnet_during_action_training", False)):
            raise ValueError("Fixed-ControlNet action-LoRA training must freeze the trajectory ControlNet.")
        if bool(getattr(model, "train_action_dit_with_trajectory_control", False)):
            raise ValueError("Fixed-ControlNet action-LoRA training must not train the full ActionDiT.")
        if not bool(getattr(model, "train_action_lora_with_trajectory_control", False)):
            raise ValueError("Fixed-ControlNet action-LoRA training requires a fresh action LoRA.")
        if str(getattr(model, "action_video_attention_mode", "")) != "all_video":
            raise ValueError("Fixed-ControlNet action-LoRA training requires `action_video_attention_mode=all_video`.")
        if "trajectory_checkpoint" not in getattr(model, "model_paths", {}):
            raise ValueError("Fixed-ControlNet action-LoRA training requires an explicit trajectory checkpoint.")

        lora_params = list(action_expert.lora_parameters())
        if not lora_params:
            raise ValueError("Fixed-ControlNet action-LoRA training found no action LoRA parameters.")
        expected_ids = {id(parameter) for parameter in lora_params}
        named_params = list(model.named_parameters())
        actual_ids = {id(parameter) for _, parameter in named_params if parameter.requires_grad}
        if actual_ids != expected_ids:
            unexpected_names = [
                name for name, parameter in named_params if id(parameter) in actual_ids - expected_ids
            ]
            missing_names = [
                name for name, parameter in named_params if id(parameter) in expected_ids - actual_ids
            ]
            raise ValueError(
                "Fixed-ControlNet action-LoRA trainable parameter mismatch: "
                f"missing={missing_names[:20]} unexpected={unexpected_names[:20]}"
            )
        logger.info(
            "Fixed-ControlNet action-LoRA validation passed: tensors=%d params=%.3fM checkpoint=%s",
            len(lora_params),
            sum(parameter.numel() for parameter in lora_params) / 1.0e6,
            model.model_paths["trajectory_checkpoint"],
        )

    def _validate_no_controlnet_action_lora_training_if_needed(self):
        if not bool(self.cfg.get("validate_no_controlnet_action_lora_training", False)):
            return

        model = self.model
        trajectory_controlnet = getattr(model, "trajectory_controlnet", None)
        action_expert = getattr(model, "action_expert", None)
        video_expert = getattr(model, "video_expert", None)
        if trajectory_controlnet is not None:
            raise ValueError("No-ControlNet action-LoRA training must not instantiate a trajectory ControlNet.")
        if action_expert is None or video_expert is None:
            raise ValueError("No-ControlNet action-LoRA training requires video and action experts.")
        if bool(getattr(model, "train_action_dit_with_trajectory_control", False)):
            raise ValueError("No-ControlNet action-LoRA training must not train the full ActionDiT.")
        if not bool(getattr(model, "train_action_lora_with_trajectory_control", False)):
            raise ValueError("No-ControlNet action-LoRA training requires an enabled action LoRA.")
        if str(getattr(model, "action_video_attention_mode", "")) != "all_video":
            raise ValueError("No-ControlNet action-LoRA training requires `action_video_attention_mode=all_video`.")
        if self.cfg.get("joint_optimizer", None) is not None:
            raise ValueError("No-ControlNet action-LoRA training must not configure a JOINT ControlNet optimizer.")

        for split in ("train", "val"):
            split_cfg = self.cfg.get("data", {}).get(split, None)
            if split_cfg is None:
                continue
            if split_cfg.get("trajectory_mask_root", None) not in (None, "", "null"):
                raise ValueError(
                    f"No-ControlNet action-LoRA {split} data must set `trajectory_mask_root=null`."
                )
            if str(split_cfg.get("trajectory_control_gate_mode", "none")) != "none":
                raise ValueError(
                    f"No-ControlNet action-LoRA {split} data must disable trajectory control gates."
                )

        lora_params = list(action_expert.lora_parameters())
        if not lora_params:
            raise ValueError("No-ControlNet action-LoRA training found no action LoRA parameters.")
        expected_ids = {id(parameter) for parameter in lora_params}
        named_params = list(model.named_parameters())
        actual_ids = {id(parameter) for _, parameter in named_params if parameter.requires_grad}
        if actual_ids != expected_ids:
            unexpected_names = [
                name for name, parameter in named_params if id(parameter) in actual_ids - expected_ids
            ]
            missing_names = [
                name for name, parameter in named_params if id(parameter) in expected_ids - actual_ids
            ]
            raise ValueError(
                "No-ControlNet action-LoRA trainable parameter mismatch: "
                f"missing={missing_names[:20]} unexpected={unexpected_names[:20]}"
            )
        logger.info(
            "No-ControlNet action-LoRA validation passed: tensors=%d params=%.3fM "
            "trajectory_controlnet=false trajectory_masks=false",
            len(lora_params),
            sum(parameter.numel() for parameter in lora_params) / 1.0e6,
        )

    def _validate_full_joint_action_trainable_modules_if_needed(self):
        """Fail fast when the full JOINT task accidentally falls back to LoRA."""
        if not bool(self.cfg.get("validate_full_joint_action_training", False)):
            return

        model = self.model
        trajectory_controlnet = getattr(model, "trajectory_controlnet", None)
        action_expert = getattr(model, "action_expert", None)
        video_expert = getattr(model, "video_expert", None)
        if trajectory_controlnet is None or action_expert is None or video_expert is None:
            raise ValueError(
                "Full JOINT action training requires video_expert, action_expert, and trajectory_controlnet."
            )
        if not bool(getattr(model, "train_action_dit_with_trajectory_control", False)):
            raise ValueError(
                "Full JOINT action training requires `train_action_dit_with_trajectory_control=true`."
            )
        if bool(getattr(model, "freeze_trajectory_controlnet_during_action_training", False)):
            raise ValueError("Full JOINT action training must keep trajectory ControlNet trainable.")
        if str(getattr(model, "action_video_attention_mode", "")) != "all_video":
            raise ValueError("Full JOINT action training requires `action_video_attention_mode=all_video`.")

        action_has_lora = bool(
            hasattr(action_expert, "has_lora") and action_expert.has_lora()
        )
        video_has_lora = bool(
            hasattr(video_expert, "has_lora") and video_expert.has_lora()
        )
        if (
            getattr(model, "action_lora_config", None) is not None
            or bool(getattr(model, "train_action_lora_with_trajectory_control", False))
            or action_has_lora
        ):
            raise ValueError("Full JOINT action training must not instantiate ActionDiT LoRA modules.")
        if (
            getattr(model, "video_lora_config", None) is not None
            or bool(getattr(model, "train_video_lora_with_trajectory_control", False))
            or video_has_lora
        ):
            raise ValueError("Full JOINT action training must keep VideoDiT fully frozen without LoRA.")

        adapter_params = list(trajectory_controlnet.parameters())
        action_params = list(action_expert.parameters())
        if not adapter_params or not action_params:
            raise ValueError("Full JOINT action training found an empty Adapter or ActionDiT.")

        expected_ids = {id(param) for param in adapter_params + action_params}
        named_params = list(model.named_parameters())
        actual_ids = {id(param) for _, param in named_params if param.requires_grad}
        missing_ids = expected_ids - actual_ids
        unexpected_ids = actual_ids - expected_ids
        if missing_ids or unexpected_ids:
            missing_names = [
                name for name, param in named_params if id(param) in missing_ids
            ]
            unexpected_names = [
                name for name, param in named_params if id(param) in unexpected_ids
            ]
            raise ValueError(
                "Full JOINT trainable parameter mismatch: "
                f"missing={missing_names[:20]} unexpected={unexpected_names[:20]}"
            )

        adapter_numel = sum(param.numel() for param in adapter_params)
        action_numel = sum(param.numel() for param in action_params)
        logger.info(
            "Full JOINT trainable parameter check passed: Adapter tensors=%d params=%.3fM; "
            "full ActionDiT tensors=%d params=%.3fM; VideoDiT frozen params=%.3fB",
            len(adapter_params),
            adapter_numel / 1.0e6,
            len(action_params),
            action_numel / 1.0e6,
            sum(param.numel() for param in video_expert.parameters()) / 1.0e9,
        )

    def _init_ode_distill_teacher(self):
        ode_distill_cfg = self.cfg.get("ode_distill", None)
        if ode_distill_cfg is None or not bool(ode_distill_cfg.get("enabled", False)):
            return

        teacher_checkpoint = ode_distill_cfg.get("teacher_checkpoint", None)
        if teacher_checkpoint in (None, "", "null"):
            if self.accelerator.is_main_process:
                logger.warning(
                    "ODE distillation has no `ode_distill.teacher_checkpoint`; "
                    "falling back to same-model no-grad self-distillation."
                )
            return

        teacher_path = Path(str(teacher_checkpoint))
        if not teacher_path.exists():
            raise FileNotFoundError(f"ODE distillation teacher checkpoint not found: {teacher_checkpoint}")

        model_dtype = next(self.accelerator.unwrap_model(self.model).parameters()).dtype
        if self.accelerator.is_main_process:
            logger.info("Building frozen ODE teacher model from checkpoint: %s", teacher_path)
        teacher = instantiate_model_for_training(
            self.cfg,
            model_dtype=model_dtype,
            device=str(self.accelerator.device),
            role="teacher",
        )
        if self._action_cd_enabled(ode_distill_cfg):
            self._load_action_cd_model_stack(
                teacher,
                ode_distill_cfg,
                teacher_path,
                role="teacher",
            )
        else:
            teacher.load_checkpoint(str(teacher_path), optimizer=None)
        teacher.eval()
        teacher.requires_grad_(False)
        self.teacher_model = teacher
        if self.accelerator.is_main_process:
            logger.info("Frozen ODE teacher is ready on %s.", self.accelerator.device)

    @staticmethod
    def _ode_distill_uses_ema_target(ode_distill_cfg) -> bool:
        if ode_distill_cfg is None or not bool(ode_distill_cfg.get("enabled", False)):
            return False
        mode = str(ode_distill_cfg.get("mode", "final")).strip().lower()
        return mode in {
            "flash_ema",
            "flash_v2",
            "flashwam_ema",
            "consistency_ema",
            "action_dmd",
            "dmd_action",
            "action_distribution_matching",
            "joint_consistency",
            "joint_flash_ema",
            "joint_dmd",
        }

    def _candidate_target_checkpoint(self, ode_distill_cfg):
        target_checkpoint = ode_distill_cfg.get("target_checkpoint", None)
        if target_checkpoint not in (None, "", "null"):
            return Path(str(target_checkpoint))

        if self._action_cd_enabled(ode_distill_cfg):
            student_init_checkpoint = ode_distill_cfg.get("student_init_checkpoint", None)
            if student_init_checkpoint not in (None, "", "null"):
                return Path(str(student_init_checkpoint))

        resume = self.resume
        if resume not in (None, "", "null"):
            resume_path = Path(str(resume))
            if resume_path.is_file():
                return resume_path

        teacher_checkpoint = ode_distill_cfg.get("teacher_checkpoint", None)
        if teacher_checkpoint not in (None, "", "null"):
            return Path(str(teacher_checkpoint))
        return None

    @torch.no_grad()
    def _copy_target_trainable_params_from_student(self):
        if self.ode_target_model is None:
            return
        student = self.accelerator.unwrap_model(self.model)
        student_params = dict(student.named_parameters())
        target_params = dict(self.ode_target_model.named_parameters())
        trainable_names = [name for name, param in student_params.items() if param.requires_grad]
        if not trainable_names:
            raise ValueError("EMA target initialization found no trainable student parameters.")

        missing = sorted(name for name in trainable_names if name not in target_params)
        if missing:
            raise RuntimeError(
                "EMA target model is missing trainable student parameters: "
                f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
            )

        for name in trainable_names:
            src = student_params[name].detach()
            dst = target_params[name]
            if tuple(src.shape) != tuple(dst.shape):
                raise RuntimeError(
                    f"EMA target parameter shape mismatch for `{name}`: "
                    f"student={tuple(src.shape)} target={tuple(dst.shape)}"
                )
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        self.ode_target_param_names = trainable_names

    def _init_ode_distill_target_student(self):
        ode_distill_cfg = self.cfg.get("ode_distill", None)
        if not self._ode_distill_uses_ema_target(ode_distill_cfg):
            return

        mode = str(ode_distill_cfg.get("mode", "final")).strip().lower()
        dmd_fake_score_init = str(
            ode_distill_cfg.get("dmd_fake_score_init", "pretrained")
        ).strip().lower()
        dmd_pretrained_target = mode in {
            "action_dmd",
            "dmd_action",
            "action_distribution_matching",
            "joint_dmd",
            "dmd_joint",
            "joint_distribution_matching",
        } and dmd_fake_score_init in {"pretrained", "pretrained_action", "independent"}

        decay = float(ode_distill_cfg.get("target_ema_decay", 0.995))
        if decay < 0.0 or decay >= 1.0:
            raise ValueError(f"`ode_distill.target_ema_decay` must be in [0, 1), got {decay}")
        self.ode_target_ema_decay = decay

        model_dtype = next(self.accelerator.unwrap_model(self.model).parameters()).dtype
        if self.accelerator.is_main_process:
            logger.info(
                "Building %s target for distillation: decay=%.6f",
                "independent DMD fake score" if dmd_pretrained_target else "EMA student",
                self.ode_target_ema_decay,
            )
        target = instantiate_model_for_training(
            self.cfg,
            model_dtype=model_dtype,
            device=str(self.accelerator.device),
            role="DMD fake score" if dmd_pretrained_target else "EMA target",
            skip_transient_loads=not dmd_pretrained_target,
        )
        checkpoint_path = (
            None if dmd_pretrained_target else self._candidate_target_checkpoint(ode_distill_cfg)
        )
        target_student_enabled = False
        if dmd_pretrained_target:
            self._restore_action_cd_conditioning_stack(
                target,
                ode_distill_cfg,
                role="EMA target",
            )
            proprio_checkpoint = ode_distill_cfg.get(
                "teacher_checkpoint",
                ode_distill_cfg.get("student_init_checkpoint", None),
            )
            if (
                proprio_checkpoint not in (None, "", "null")
                and getattr(target, "proprio_encoder", None) is not None
            ):
                from .models.wan22.video_distillation import load_proprio_encoder_checkpoint

                load_proprio_encoder_checkpoint(
                    target.proprio_encoder,
                    str(proprio_checkpoint),
                )
                logger.info(
                    "Loaded DMD fake-score target proprio encoder from checkpoint: %s",
                    proprio_checkpoint,
                )
            if self._joint_action_cd_enabled(ode_distill_cfg):
                if not hasattr(target, "enable_joint_distill_student"):
                    raise ValueError("Joint DMD fake-score target has no `enable_joint_distill_student()`.")
                target.enable_joint_distill_student()
            else:
                if not hasattr(target, "enable_action_cd_full_student"):
                    raise ValueError("Action DMD fake-score target has no `enable_action_cd_full_student()`.")
                target.enable_action_cd_full_student()
            target_student_enabled = True
            logger.info(
                "Initialized independent DMD fake-score target from pretrained "
                "video/action components; preserving it before EMA updates."
            )
        if checkpoint_path is not None:
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"EMA target checkpoint not found: {checkpoint_path}")
            if self._action_cd_enabled(ode_distill_cfg):
                self._load_action_cd_model_stack(
                    target,
                    ode_distill_cfg,
                    checkpoint_path,
                    role="EMA target",
                )
            else:
                target.load_checkpoint(str(checkpoint_path), optimizer=None)
            if self.accelerator.is_main_process:
                logger.info("Initialized EMA target student from checkpoint: %s", checkpoint_path)
        elif self.accelerator.is_main_process and not dmd_pretrained_target:
            logger.warning(
                "EMA target student has no checkpoint seed; copying trainable params "
                "from the online student after random initialization."
            )
        if self._action_cd_enabled(ode_distill_cfg) and not target_student_enabled:
            if not hasattr(target, "enable_action_cd_full_student"):
                raise ValueError("Action-CD EMA target model has no `enable_action_cd_full_student()`.")
            if self._joint_action_cd_enabled(ode_distill_cfg) and hasattr(
                target, "enable_joint_distill_student"
            ):
                target.enable_joint_distill_student()
            else:
                target.enable_action_cd_full_student()
        target.eval()
        target.requires_grad_(False)
        self.ode_target_model = target
        if dmd_pretrained_target:
            student = self.accelerator.unwrap_model(self.model)
            self.ode_target_param_names = [
                name for name, param in student.named_parameters() if param.requires_grad
            ]
            if not self.ode_target_param_names:
                raise ValueError("DMD fake-score target found no trainable student parameters to track.")
        else:
            self._copy_target_trainable_params_from_student()
        if self.accelerator.is_main_process:
            logger.info(
                "EMA target student is ready on %s with %d tracked trainable tensors.",
                self.accelerator.device,
                len(self.ode_target_param_names),
            )

    @torch.no_grad()
    def _update_ode_distill_target_student(self):
        if self.ode_target_model is None:
            return
        decay = float(self.ode_target_ema_decay)
        student = self.accelerator.unwrap_model(self.model)
        student_params = dict(student.named_parameters())
        target_params = dict(self.ode_target_model.named_parameters())
        for name in self.ode_target_param_names:
            if name not in student_params or name not in target_params:
                raise RuntimeError(f"EMA target parameter `{name}` disappeared from student/target model.")
            src = student_params[name].detach()
            dst = target_params[name]
            if tuple(src.shape) != tuple(dst.shape):
                raise RuntimeError(
                    f"EMA target parameter shape mismatch during update for `{name}`: "
                    f"student={tuple(src.shape)} target={tuple(dst.shape)}"
                )
            dst.mul_(decay).add_(src.to(device=dst.device, dtype=dst.dtype), alpha=1.0 - decay)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        dataloader_kwargs = {}
        if self.num_workers > 0:
            if self.prefetch_factor is not None:
                dataloader_kwargs["prefetch_factor"] = self.prefetch_factor
            dataloader_kwargs["persistent_workers"] = self.persistent_workers
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            worker_init_fn=worker_init_fn,
            **dataloader_kwargs,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_optimizer_param_groups(self, trainable_params):
        """Use discriminative LRs for the pretrained ActionDiT and fresh ControlNet."""
        joint_cfg = self.cfg.get("joint_optimizer", None)
        legacy_joint_cfg = self.cfg.get("joint_full_optimizer", None)
        if joint_cfg is not None and legacy_joint_cfg is not None:
            raise ValueError(
                "Configure only one of `joint_optimizer` and legacy "
                "`joint_full_optimizer`, not both."
            )
        if joint_cfg is None:
            joint_cfg = legacy_joint_cfg
        if joint_cfg is None:
            return trainable_params
        if (
            legacy_joint_cfg is not None
            and not bool(self.cfg.get("validate_full_joint_action_training", False))
        ):
            raise ValueError(
                "`joint_full_optimizer` requires `validate_full_joint_action_training=true`."
            )

        action_expert = getattr(self.model, "action_expert", None)
        trajectory_controlnet = getattr(self.model, "trajectory_controlnet", None)
        if action_expert is None or trajectory_controlnet is None:
            raise ValueError(
                "The JOINT optimizer requires both ActionDiT and trajectory ControlNet."
            )

        action_params = [
            parameter for parameter in action_expert.parameters() if parameter.requires_grad
        ]
        trajectory_params = [
            parameter
            for parameter in trajectory_controlnet.parameters()
            if parameter.requires_grad
        ]
        video_expert = getattr(self.model, "video_expert", None)
        video_params = (
            [parameter for parameter in video_expert.parameters() if parameter.requires_grad]
            if bool(getattr(self.model, "train_video_dit_with_trajectory_control", False))
            and video_expert is not None
            else []
        )
        if not action_params or not trajectory_params:
            raise ValueError(
                "JOINT optimizer requires non-empty trainable ActionDiT and trajectory "
                f"ControlNet groups; action_tensors={len(action_params)} "
                f"trajectory_tensors={len(trajectory_params)}."
            )

        trainable_param_ids = [id(parameter) for parameter in trainable_params]
        action_ids = [id(parameter) for parameter in action_params]
        trajectory_ids = [id(parameter) for parameter in trajectory_params]
        video_ids = [id(parameter) for parameter in video_params]
        if len(set(trainable_param_ids)) != len(trainable_param_ids):
            raise ValueError("Trainable parameter list contains duplicate tensors.")
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("ActionDiT optimizer group contains duplicate tensors.")
        if len(set(trajectory_ids)) != len(trajectory_ids):
            raise ValueError("Trajectory ControlNet optimizer group contains duplicate tensors.")
        overlap = set(action_ids) & set(trajectory_ids)
        if overlap:
            raise ValueError(
                "JOINT optimizer groups must be disjoint; "
                f"found {len(overlap)} tensors in both groups."
            )
        if set(action_ids) & set(video_ids) or set(trajectory_ids) & set(video_ids):
            raise ValueError("JOINT optimizer groups must be disjoint across action, video, and ControlNet.")

        grouped_ids = set(action_ids + trajectory_ids + video_ids)
        trainable_ids = set(trainable_param_ids)
        if grouped_ids != trainable_ids:
            raise ValueError(
                "JOINT optimizer groups must cover every trainable parameter exactly; "
                f"missing={len(trainable_ids - grouped_ids)} "
                f"unexpected={len(grouped_ids - trainable_ids)}."
            )

        action_lr = float(joint_cfg.get("action_learning_rate", self.learning_rate))
        trajectory_lr = float(
            joint_cfg.get("trajectory_controlnet_learning_rate", self.learning_rate)
        )
        video_lr = float(joint_cfg.get("video_learning_rate", self.learning_rate))
        if action_lr <= 0.0 or trajectory_lr <= 0.0 or (video_params and video_lr <= 0.0):
            raise ValueError("JOINT optimizer learning rates must be positive.")

        groups = [
            {"name": "action_dit", "params": action_params, "lr": action_lr},
            {
                "name": "trajectory_controlnet",
                "params": trajectory_params,
                "lr": trajectory_lr,
            },
        ]
        if video_params:
            groups.append({"name": "video_dit", "params": video_params, "lr": video_lr})
        return groups

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine" and len(self.optimizer.param_groups) > 1:
            def grouped_cosine_multiplier(step: int) -> float:
                if warmup_steps > 0 and step < warmup_steps:
                    return float(step + 1) / warmup_steps
                progress = min(
                    max(float(step - warmup_steps) / remaining_steps, 0.0),
                    1.0,
                )
                return 0.01 + 0.99 * 0.5 * (1.0 + cos(pi * progress))

            return LambdaLR(
                self.optimizer,
                lr_lambda=grouped_cosine_multiplier,
            )

        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _optimizer_group_gradient_norms(self):
        """Return pre-clipping L2 gradient norms for each optimizer group.

        ZeRO-1/2 clears ``param.grad`` after reduce-scatter, so use its retained
        averaged gradients when available. Under DDP gradients are replicated;
        averaging squared norms across ranks avoids multiplying by world size.
        """
        deepspeed_optimizer = getattr(self.optimizer, "optimizer", None)
        averaged_gradients = getattr(deepspeed_optimizer, "averaged_gradients", None)
        partition_params = getattr(deepspeed_optimizer, "params_in_partition", None)
        if (
            isinstance(averaged_gradients, dict)
            and partition_params is not None
            and hasattr(deepspeed_optimizer, "get_grad_norm_direct")
            and len(partition_params) == len(self.optimizer.param_groups)
        ):
            group_norms = {}
            for index, group in enumerate(self.optimizer.param_groups):
                gradients = averaged_gradients.get(index)
                if gradients is None:
                    break
                if bool(getattr(deepspeed_optimizer, "cpu_offload", False)):
                    norm = deepspeed_optimizer.complete_grad_norm_calculation_for_cpu_offload(
                        partition_params[index]
                    )
                else:
                    norm = deepspeed_optimizer.get_grad_norm_direct(
                        gradients, partition_params[index]
                    )
                name = str(group.get("name", f"group_{index}"))
                group_norms[name] = float(norm.detach().float().item())
            if len(group_norms) == len(self.optimizer.param_groups):
                return group_norms

        group_norms = {}
        for index, group in enumerate(self.optimizer.param_groups):
            squared_norm = torch.zeros(
                (), device=self.accelerator.device, dtype=torch.float32
            )
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                gradient = gradient.detach()
                if gradient.is_sparse:
                    gradient = gradient.coalesce().values()
                squared_norm += gradient.float().pow(2).sum()
            squared_norm = self.accelerator.reduce(squared_norm, reduction="mean")
            name = str(group.get("name", f"group_{index}"))
            group_norms[name] = float(squared_norm.clamp_min(0.0).sqrt().item())
        return group_norms
    
    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _write_training_heartbeat(self):
        """Publish step progress for external watchdogs on the shared filesystem."""
        if not self.accelerator.is_main_process:
            return
        heartbeat = Path(self.output_dir) / ".training_heartbeat"
        temporary = heartbeat.with_name(f"{heartbeat.name}.tmp.{os.getpid()}")
        temporary.write_text(f"step={self.global_step}\n", encoding="ascii")
        temporary.replace(heartbeat)

    def _restore_action_cd_weight_resume_progress(self):
        resume_step = self._action_cd_weight_resume_global_step
        if resume_step is None:
            return
        if self.lr_scheduler_type != "constant" or self.warmup_steps != 0:
            raise ValueError(
                "Action-CD weight-only resume intentionally starts with a fresh optimizer and "
                "scheduler, so it currently requires `lr_scheduler_type=constant` and "
                "`warmup_steps=0`. Use a saved training-state directory for other schedules."
            )
        if resume_step >= self.max_steps:
            raise ValueError(
                "Action-CD weight resume must continue beyond the checkpoint step: "
                f"resume_step={resume_step}, max_steps={self.max_steps}."
            )

        global_batch_size = self.batch_size * self.accelerator.num_processes
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        consumed_micro_steps = resume_step * self.gradient_accumulation_steps
        epoch, batch_in_epoch = divmod(consumed_micro_steps, micro_steps_per_epoch)

        self.global_step = int(resume_step)
        self.epoch = int(epoch)
        self.batch_in_epoch = int(batch_in_epoch)
        self.train_sampler.set_epoch_offset(self.epoch)
        self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
        logger.warning(
            "Resuming Action-CD from weights only with a fresh optimizer/scheduler: "
            "global_step=%d epoch=%d batch_in_epoch=%d sample_offset=%d checkpoint_step_validated=true",
            self.global_step,
            self.epoch,
            self.batch_in_epoch,
            self.batch_in_epoch * global_batch_size,
        )

    def _resume_or_load_checkpoint(self):
        ode_distill_cfg = self.cfg.get("ode_distill", None)
        if self._action_cd_enabled(ode_distill_cfg):
            resume = self.resume
            if resume and Path(str(resume)).is_dir():
                if self._action_cd_weight_resume_global_step is not None:
                    raise ValueError(
                        "Configure either a full training-state `resume` directory or "
                        "`ode_distill.weight_resume_global_step`, not both."
                    )
                logger.info("Resuming action-CD full training state from directory: %s", resume)
                self.load_training_state(str(resume))
            elif resume:
                logger.info(
                    "Action-CD uses `resume` as pre-optimizer student init only; "
                    "skipping second weight load after optimizer setup: %s",
                    resume,
                )
            self._restore_action_cd_weight_resume_progress()
            return
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        if self._weight_resume_preloaded:
            logger.info(
                "Weight checkpoint was preloaded before optimizer/DeepSpeed initialization; "
                "skipping post-prepare weight reload: %s",
                resume,
            )
            return
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning("Loaded .pt weights only; optimizer/scheduler/step were not restored under ZeRO2.")

    def _set_train_mode(self):
        logger.info("Setting configured trainable modules to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        self._apply_model_train_mode(model)

    @staticmethod
    def _apply_model_train_mode(model):
        if hasattr(model, "set_trainable_modules"):
            model.set_trainable_modules()
            return
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)

    @staticmethod
    def _get_trainable_parameters(model):
        if hasattr(model, "get_trainable_parameters"):
            params = list(model.get_trainable_parameters())
        else:
            params = list(model.dit.parameters())
            proprio_encoder = getattr(model, "proprio_encoder", None)
            if proprio_encoder is not None:
                params.extend(list(proprio_encoder.parameters()))
        params = [param for param in params if param.requires_grad]
        if not params:
            raise ValueError("No trainable parameters found after applying train mode.")
        return params

    @staticmethod
    def _has_trainable_module_in_train_mode(model):
        if bool(getattr(model, "freeze_trajectory_controlnet_during_action_training", False)):
            action_expert = getattr(model, "action_expert", None)
            return action_expert is not None and action_expert.training
        trajectory_controlnet = getattr(model, "trajectory_controlnet", None)
        if trajectory_controlnet is not None:
            return trajectory_controlnet.training
        if getattr(model, "dit", None) is not None and model.dit.training:
            return True
        proprio_encoder = getattr(model, "proprio_encoder", None)
        return proprio_encoder is not None and proprio_encoder.training

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)
        trajectory_mask = sample.get("trajectory_mask", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")
        
        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )

        if trajectory_mask is not None:
            if not isinstance(trajectory_mask, torch.Tensor):
                raise TypeError(f"`sample['trajectory_mask']` must be a torch.Tensor, got {type(trajectory_mask)}")
            if trajectory_mask.ndim == 4:
                trajectory_mask = trajectory_mask.unsqueeze(0)
            if trajectory_mask.ndim != 5:
                raise ValueError(
                    f"`sample['trajectory_mask']` must be [B,1,T,H,W], got {tuple(trajectory_mask.shape)}"
                )

        return {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "trajectory_mask": trajectory_mask,
            "action_horizon": action_horizon,
        }

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_training = self._has_trainable_module_in_train_mode(model)
        uses_trajectory_control = getattr(model, "trajectory_controlnet", None) is not None
        model.eval()

        # eval_index = (self.global_step + self.accelerator.process_index) % len(self.val_dataset)
        rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])

        # 1. training loss
        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(sample)
            val_loss = val_loss.float().item()
        
        prompt = sample["prompt"][0]
        video0 = sample["video"][0] # Tensor [3, T, H, W] in (-1, 1)
        action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
        use_proprio = getattr(model, "proprio_encoder", None) is not None
        proprio = None
        if use_proprio and "proprio" in sample and sample["proprio"] is not None:
            proprio = sample["proprio"][0, 0] # from [1, T, d] to [d]
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        # 2. inference and video saving
        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample['action_horizon'],
            "proprio": proprio,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
        }
        if uses_trajectory_control and sample["trajectory_mask"] is not None:
            infer_kwargs["trajectory_mask"] = sample["trajectory_mask"]
        if sample["context"] is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt

        pred = model.infer(
            **infer_kwargs,
        )
        
        pred_video = pred["video"]
        pred_action = pred.get("action", None)

        # 3. inference metrics against GT video
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()

        assert pred_video_tensor.shape == gt_video_tensor.shape, (
            "Eval infer prediction/GT shape mismatch: "
            f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
        ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            if sample["proprio"] is None:
                raise ValueError("Eval sample must contain `proprio` for action denormalization.")
            proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)
            
            processor = self.val_dataset.lerobot_dataset.processor

            denorm_actions = {}
            action_meta = processor.shape_meta["action"]
            state_meta = processor.shape_meta["state"]
            for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                if not isinstance(raw_action, torch.Tensor):
                    raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                if raw_action.ndim == 2:
                    action_btd = raw_action.unsqueeze(0)
                elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                    action_btd = raw_action
                else:
                    raise ValueError(
                        f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                    )
                action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                batch = {
                    "action": action_btd,
                    "state": proprio,
                }
                batch = processor.action_state_merger.backward(batch)
                batch = processor.normalizer.backward(batch)
                merged_batch = {
                    "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                    "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                }
                merged_batch = processor.action_state_merger.forward(merged_batch)
                denorm_action = merged_batch["action"].unsqueeze(0)
                if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                    raise ValueError(
                        f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                    )
                denorm_actions[action_name] = denorm_action

            pred_action_denorm = denorm_actions["pred"]
            gt_action_denorm = denorm_actions["gt"]

            if pred_action_denorm.shape != gt_action_denorm.shape:
                raise ValueError(
                    "Predicted action/GT action shape mismatch after denormalization: "
                    f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                )
            action_diff = pred_action_denorm - gt_action_denorm
            action_l1 = action_diff.abs().mean().item()
            action_l2 = action_diff.pow(2).mean().item()

        # 4. VAE reconstruction metrics against GT video
        gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

        assert vae_video_tensor.shape == gt_video_tensor.shape, (
            "Eval VAE reconstruction/GT shape mismatch: "
            f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
        ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

        psnr_rollout_vs_decode = video_psnr(pred=pred_video_tensor, target=vae_video_tensor)
        ssim_rollout_vs_decode = video_ssim(pred=pred_video_tensor, target=vae_video_tensor)

        stitched_video_tensor = torch.cat(
            [pred_video_tensor, vae_video_tensor, gt_video_tensor],
            dim=2,
        ).contiguous()
        stitched_frames = []
        for t in range(stitched_video_tensor.shape[1]):
            frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            stitched_frames.append(Image.fromarray(frame))

        video_path = os.path.join(
            self.eval_dir,
            f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
        )
        save_mp4(stitched_frames, video_path, fps=8)

        local_metrics = torch.tensor(
            [
                float(val_loss),
                float(psnr_rollout_vs_gt),
                float(ssim_rollout_vs_gt),
                float(psnr_rollout_vs_decode),
                float(ssim_rollout_vs_decode),
                float(psnr_decode_vs_gt),
                float(ssim_decode_vs_gt),
                float(action_l2) if action_l2 is not None else -1.0,
                float(action_l1) if action_l1 is not None else -1.0,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_l2_mean = gathered_metrics[:, 7].mean().item() if action_l2 is not None else None
        action_l1_mean = gathered_metrics[:, 8].mean().item() if action_l1 is not None else None

        if was_training:
            self._set_train_mode()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
            "scheduler_total_steps": int(self.scheduler_total_steps),
            "warmup_steps": int(self.warmup_steps),
            "lr_scheduler_type": str(self.lr_scheduler_type),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def _validate_resume_scheduler_metadata(self, payload, state_file: Path):
        expected = {
            "scheduler_total_steps": int(self.scheduler_total_steps),
            "warmup_steps": int(self.warmup_steps),
            "lr_scheduler_type": str(self.lr_scheduler_type),
        }
        missing = [key for key in expected if key not in payload]
        if missing:
            logger.warning(
                "Training state `%s` predates scheduler metadata (%s); resume cannot "
                "verify that the LR trajectory is unchanged.",
                state_file,
                ", ".join(missing),
            )
            return

        mismatches = {
            key: (payload[key], expected_value)
            for key, expected_value in expected.items()
            if payload[key] != expected_value
        }
        if mismatches:
            details = ", ".join(
                f"{key}: checkpoint={saved!r} current={current!r}"
                for key, (saved, current) in mismatches.items()
            )
            raise ValueError(
                "Refusing to resume with a changed scheduler trajectory; " + details
            )

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = None
        should_save_training_state = self.save_training_state and (
            self.save_state_every is None
            or self.global_step % self.save_state_every == 0
            or self.global_step >= self.max_steps
        )
        if should_save_training_state:
            state_path = os.path.join(self.state_dir, step_tag)
            ensure_dir(state_path)
            self.accelerator.save_state(output_dir=state_path)
            if self.accelerator.is_main_process:
                self._save_trainer_state(state_path)
            self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        state_file = Path(state_dir) / "trainer_state.json"
        payload = None
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self._validate_resume_scheduler_metadata(payload, state_file)

        self.accelerator.load_state(input_dir=state_dir)
        if payload is not None:
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        ode_distill_cfg = self.cfg.get("ode_distill", None)
        ode_distill_enabled = bool(ode_distill_cfg is not None and ode_distill_cfg.get("enabled", False))
        action_cd_enabled = self._action_cd_enabled(ode_distill_cfg)
        joint_action_cd_enabled = self._joint_action_cd_enabled(ode_distill_cfg)
        default_teacher_grid_steps = 10 if joint_action_cd_enabled or not action_cd_enabled else 2
        if ode_distill_enabled:
            required_method = (
                self._action_cd_loss_method(ode_distill_cfg)
                if action_cd_enabled
                else "trajectory_joint_ode_distill_loss"
            )
            if not hasattr(unwrapped_model, required_method):
                raise ValueError(f"`ode_distill.enabled=true` but model has no `{required_method}`.")
            if self.accelerator.is_main_process:
                logger.info(
                    "Using ODE/consistency distillation loss: action_only=%s teacher_steps=%s "
                    "student_steps=%s video_steps=%s video_condition_source=%s "
                    "action_weight=%s gt_weight=%s video_weight=%s "
                    "mode=%s loss_type=%s anchors=%s video_distill_shift=%s action_distill_shift=%s "
                    "teacher_checkpoint=%s student_init_checkpoint=%s",
                    action_cd_enabled,
                    ode_distill_cfg.get("teacher_steps", default_teacher_grid_steps),
                    ode_distill_cfg.get("student_steps", 2),
                    ode_distill_cfg.get("video_steps", 2),
                    ode_distill_cfg.get("video_condition_source", "fast_rollout"),
                    ode_distill_cfg.get("action_distill_weight", 1.0),
                    ode_distill_cfg.get("gt_action_weight", 0.01),
                    ode_distill_cfg.get("video_distill_weight", 0.05),
                    ode_distill_cfg.get("mode", "final"),
                    ode_distill_cfg.get("loss_type", "l2"),
                    ode_distill_cfg.get("teacher_anchor_steps", None),
                    ode_distill_cfg.get("video_distill_shift", None),
                    ode_distill_cfg.get("action_distill_shift", None),
                    ode_distill_cfg.get("teacher_checkpoint", None),
                    ode_distill_cfg.get("student_init_checkpoint", None),
                )

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()
        last_saved_step = None
        last_ckpt_info = None

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                if ode_distill_enabled:
                    required_method = (
                        self._action_cd_loss_method(ode_distill_cfg)
                        if action_cd_enabled
                        else "trajectory_joint_ode_distill_loss"
                    )
                    train_model = (
                        self.model
                        if hasattr(self.model, required_method)
                        else self.accelerator.unwrap_model(self.model)
                    )
                else:
                    train_model = self.model if hasattr(self.model, "training_loss") else self.accelerator.unwrap_model(self.model)

                with self.accelerator.autocast():
                    if ode_distill_enabled:
                        common_kwargs = {
                            "sample": sample,
                            "teacher_model": self.teacher_model,
                            "target_model": self.ode_target_model,
                            "teacher_steps": int(
                                ode_distill_cfg.get("teacher_steps", default_teacher_grid_steps)
                            ),
                            "student_steps": int(ode_distill_cfg.get("student_steps", 2)),
                            "action_distill_weight": float(ode_distill_cfg.get("action_distill_weight", 1.0)),
                            "gt_action_weight": float(ode_distill_cfg.get("gt_action_weight", 0.01)),
                            "sigma_shift": (
                                None
                                if ode_distill_cfg.get("sigma_shift", None) is None
                                else float(ode_distill_cfg.get("sigma_shift"))
                            ),
                            "action_distill_shift": (
                                None
                                if ode_distill_cfg.get("action_distill_shift", None) is None
                                else float(ode_distill_cfg.get("action_distill_shift"))
                            ),
                            "loss_type": str(ode_distill_cfg.get("loss_type", "l2")),
                            "huber_c": float(ode_distill_cfg.get("huber_c", 0.001)),
                        }
                        if action_cd_enabled:
                            action_cd_method = self._action_cd_loss_method(ode_distill_cfg)
                            if action_cd_method == "action_dmd_distill_loss":
                                loss, loss_dict = train_model.action_dmd_distill_loss(
                                    video_steps=int(ode_distill_cfg.get("video_steps", 1)),
                                    sigma_data=float(ode_distill_cfg.get("sigma_data", 0.5)),
                                    **common_kwargs,
                                )
                            elif action_cd_method == "trajectory_joint_dmd_distill_loss":
                                loss, loss_dict = train_model.trajectory_joint_dmd_distill_loss(
                                    video_distill_weight=float(
                                        ode_distill_cfg.get("video_distill_weight", 1.0)
                                    ),
                                    video_distill_shift=(
                                        None
                                        if ode_distill_cfg.get("video_distill_shift", None) is None
                                        else float(ode_distill_cfg.get("video_distill_shift"))
                                    ),
                                    sigma_data=float(ode_distill_cfg.get("sigma_data", 0.5)),
                                    **common_kwargs,
                                )
                            elif action_cd_method == "trajectory_joint_ode_distill_loss":
                                configured_mode = str(ode_distill_cfg.get("mode", "final")).strip().lower()
                                consistency_modes = {"joint_consistency", "joint_flash_ema"}
                                loss_mode = "flash_ema" if configured_mode in consistency_modes else "final"
                                loss, loss_dict = train_model.trajectory_joint_ode_distill_loss(
                                    video_distill_weight=float(
                                        ode_distill_cfg.get("video_distill_weight", 0.0)
                                    ),
                                    video_distill_shift=(
                                        None
                                        if ode_distill_cfg.get("video_distill_shift", None) is None
                                        else float(ode_distill_cfg.get("video_distill_shift"))
                                    ),
                                    mode=loss_mode,
                                    sigma_data=float(ode_distill_cfg.get("sigma_data", 0.5)),
                                    **common_kwargs,
                                )
                            elif action_cd_method == "action_teacher_endpoint_distill_loss":
                                loss, loss_dict = train_model.action_teacher_endpoint_distill_loss(
                                    sample=sample,
                                    teacher_model=self.teacher_model,
                                    teacher_steps=int(
                                        ode_distill_cfg.get("teacher_steps", 10)
                                    ),
                                    teacher_anchor_steps=tuple(
                                        int(step)
                                        for step in ode_distill_cfg.get(
                                            "teacher_anchor_steps",
                                            [0, 1, 2, 4, 6, 8, 10],
                                        )
                                    ),
                                    student_steps=int(
                                        ode_distill_cfg.get("student_steps", 1)
                                    ),
                                    video_steps=int(ode_distill_cfg.get("video_steps", 1)),
                                    video_condition_source=str(
                                        ode_distill_cfg.get(
                                            "video_condition_source", "fast_rollout"
                                        )
                                    ),
                                    action_distill_weight=float(
                                        ode_distill_cfg.get("action_distill_weight", 1.0)
                                    ),
                                    gt_action_weight=float(
                                        ode_distill_cfg.get("gt_action_weight", 0.0)
                                    ),
                                    action_distill_shift=(
                                        None
                                        if ode_distill_cfg.get(
                                            "action_distill_shift", None
                                        )
                                        is None
                                        else float(
                                            ode_distill_cfg.get("action_distill_shift")
                                        )
                                    ),
                                    loss_type=str(ode_distill_cfg.get("loss_type", "l2")),
                                )
                            else:
                                loss, loss_dict = train_model.action_consistency_distill_loss(
                                    video_steps=int(ode_distill_cfg.get("video_steps", 2)),
                                    video_condition_source=str(
                                        ode_distill_cfg.get("video_condition_source", "fast_rollout")
                                    ),
                                    **common_kwargs,
                                )
                            if (
                                action_cd_enabled
                                and action_cd_method
                                in {"action_dmd_distill_loss", "trajectory_joint_dmd_distill_loss"}
                                and bool(ode_distill_cfg.get("require_nonzero_dmd_signal", False))
                            ):
                                if action_cd_method == "action_dmd_distill_loss":
                                    dmd_signal = abs(
                                        float(loss_dict.get("action_dmd_gradient_norm", 0.0))
                                    )
                                else:
                                    dmd_signal = max(
                                        abs(float(loss_dict.get("joint_dmd_video_gradient_norm", 0.0))),
                                        abs(float(loss_dict.get("joint_dmd_action_gradient_norm", 0.0))),
                                    )
                                if not np.isfinite(dmd_signal) or dmd_signal <= float(
                                    ode_distill_cfg.get("dmd_signal_min", 1.0e-8)
                                ):
                                    raise RuntimeError(
                                        "Joint DMD produced no fake-vs-real score signal; "
                                        "configure an independent `dmd_fake_score_init` target. "
                                        f"signal={dmd_signal:.3e}"
                                    )
                        else:
                            loss, loss_dict = train_model.trajectory_joint_ode_distill_loss(
                                video_distill_weight=float(ode_distill_cfg.get("video_distill_weight", 0.05)),
                                video_distill_shift=(
                                    None
                                    if ode_distill_cfg.get("video_distill_shift", None) is None
                                    else float(ode_distill_cfg.get("video_distill_shift"))
                                ),
                                mode=str(ode_distill_cfg.get("mode", "final")),
                                sigma_data=float(ode_distill_cfg.get("sigma_data", 0.5)),
                                **common_kwargs,
                            )
                    else:
                        loss, loss_dict = train_model.training_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    should_log_step = (
                        self.log_every > 0
                        and (self.global_step + 1) % self.log_every == 0
                    )
                    group_grad_norms = (
                        self._optimizer_group_gradient_norms()
                        if should_log_step
                        else {}
                    )
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                        self._update_ode_distill_target_student()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    self._write_training_heartbeat()
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    grad_norm_tensor = torch.tensor(grad_norm, device=loss.device, dtype=torch.float32)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())

                    current_lrs = {
                        str(group.get("name", f"group_{index}")): float(group["lr"])
                        for index, group in enumerate(self.optimizer.param_groups)
                    }
                    current_lr = next(iter(current_lrs.values()))

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())])
                            description += detail_str + " "
                        lr_description = ",".join(
                            f"{name}={value:.2e}" for name, value in current_lrs.items()
                        )
                        grad_description = ",".join(
                            f"{name}={value:.3e}"
                            for name, value in group_grad_norms.items()
                        )
                        description += (
                            "lr=%s grad=%.3e group_grad=%s speed=%.2f step/s, "
                            "%.2f samples/s eta=%s"
                            % (
                                lr_description,
                                global_grad_norm,
                                grad_description,
                                steps_per_sec,
                                steps_per_sec
                                * self.batch_size
                                * self.accelerator.num_processes,
                                eta_str,
                            )
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        for name, value in current_lrs.items():
                            wandb_payload[f"train/lr_{name}"] = value
                        for name, value in group_grad_norms.items():
                            wandb_payload[f"train/grad_norm_{name}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            self._wandb_log(eval_payload)

                    if (
                        self.fixed_validation_enabled
                        and self.global_step % self.fixed_validation_every == 0
                    ):
                        self.evaluate_fixed_validation()

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        last_saved_step = self.global_step
                        last_ckpt_info = ckpt_info
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        if last_saved_step == self.global_step and last_ckpt_info is not None:
                            ckpt_info = last_ckpt_info
                        else:
                            ckpt_info = self.save_checkpoint()
                            last_saved_step = self.global_step
                            last_ckpt_info = ckpt_info
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        if last_saved_step == self.global_step and last_ckpt_info is not None:
            ckpt_info = last_ckpt_info
        else:
            ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
        

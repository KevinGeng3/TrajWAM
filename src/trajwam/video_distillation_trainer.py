from __future__ import annotations

import json
import os
from math import ceil
from pathlib import Path
import time
from typing import Any, Optional

import torch
from accelerate import Accelerator
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .models.wan22.video_distillation import VideoDMDStage2Model, VideoFastAdapterStage3Model
from .utils.fs import ensure_dir
from .utils.logging_config import get_logger
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler

logger = get_logger(__name__)


class GeneratorEMA:
    """EMA shadow weights kept outside the wrapped training module."""

    def __init__(self, decay: float):
        decay = float(decay)
        if not 0.0 < decay < 1.0:
            raise ValueError(f"`decay` must be in (0, 1), got {decay}.")
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.num_updates = 0

    @property
    def initialized(self) -> bool:
        return bool(self.shadow)

    @torch.no_grad()
    def initialize(self, module: torch.nn.Module) -> None:
        self.shadow = {
            name: param.detach().clone()
            for name, param in module.named_parameters()
        }

    @torch.no_grad()
    def update(self, module: torch.nn.Module) -> None:
        if not self.initialized:
            self.initialize(module)
        current = dict(module.named_parameters())
        if current.keys() != self.shadow.keys():
            raise RuntimeError("Generator parameters changed after EMA initialization.")
        update_weight = 1.0 - self.decay
        for name, shadow_param in self.shadow.items():
            current_param = current[name].detach()
            if shadow_param.device != current_param.device or shadow_param.dtype != current_param.dtype:
                shadow_param = shadow_param.to(device=current_param.device, dtype=current_param.dtype)
                self.shadow[name] = shadow_param
            shadow_param.lerp_(current_param, update_weight)
        self.num_updates += 1

    def export_module_state_dict(self, module: torch.nn.Module) -> dict[str, torch.Tensor]:
        if not self.initialized:
            raise RuntimeError("Cannot export generator EMA before it is initialized.")
        state_dict = module.state_dict()
        return {
            name: (self.shadow[name] if name in self.shadow else value).detach().cpu().clone()
            for name, value in state_dict.items()
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        loaded_decay = float(state_dict.get("decay", self.decay))
        if abs(loaded_decay - self.decay) > 1.0e-12:
            raise ValueError(f"EMA decay mismatch: checkpoint={loaded_decay} config={self.decay}")
        self.num_updates = int(state_dict.get("num_updates", 0))
        self.shadow = dict(state_dict.get("shadow", {}))


class VideoDistillationTrainer:
    """Accelerate trainer for video-only FlashMotion-style Stage 2/3."""

    def __init__(self, model, train_dataset, val_dataset=None, *, cfg):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        trainer_name = str(cfg.get("trainer", "video_dmd_stage2")).strip().lower()
        if trainer_name not in {"video_dmd_stage2", "video_fastadapter_stage3"}:
            raise ValueError(
                f"VideoDistillationTrainer got unsupported trainer={trainer_name!r}; "
                "expected video_dmd_stage2 or video_fastadapter_stage3."
            )
        self.trainer_name = trainer_name
        self.output_dir = str(cfg.output_dir)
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
        self.eval_every = int(cfg.eval_every)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError("`mixed_precision` must be one of no/fp16/bf16.")

        self.distill_cfg = cfg.get("video_distill", {})
        self.critic_only_warmup = bool(self.distill_cfg.get("critic_only_warmup", False))
        if self.critic_only_warmup:
            if self.trainer_name != "video_dmd_stage2":
                raise ValueError("`critic_only_warmup` is only supported for video_dmd_stage2.")
            self.model.generator.requires_grad_(False)
        self.save_training_state = bool(self.distill_cfg.get("save_training_state", True))
        self.stage2_update_mode = str(self.distill_cfg.get("stage2_update_mode", "alternating")).strip().lower()
        if self.stage2_update_mode not in {"alternating", "flashmotion"}:
            raise ValueError(
                "`video_distill.stage2_update_mode` must be alternating or flashmotion, "
                f"got {self.stage2_update_mode!r}."
            )
        if self.trainer_name != "video_dmd_stage2" and self.stage2_update_mode != "alternating":
            raise ValueError("FlashMotion update mode is only supported for video_dmd_stage2.")
        if self.stage2_update_mode == "flashmotion" and self.gradient_accumulation_steps != 1:
            raise ValueError("FlashMotion update mode currently requires gradient_accumulation_steps=1.")
        if self.trainer_name == "video_fastadapter_stage3" and self.gradient_accumulation_steps != 1:
            raise ValueError("FlashMotion Stage 3 requires gradient_accumulation_steps=1.")
        self.stage3_require_active_control = bool(
            self.distill_cfg.get("stage3_require_active_control", False)
        )
        self.stage3_active_control_max_draws = int(
            self.distill_cfg.get("stage3_active_control_max_draws", 1000)
        )
        if self.stage3_require_active_control and self.trainer_name != "video_fastadapter_stage3":
            raise ValueError(
                "`video_distill.stage3_require_active_control` is only supported for "
                "video_fastadapter_stage3."
            )
        if self.stage3_active_control_max_draws <= 0:
            raise ValueError("`stage3_active_control_max_draws` must be positive.")
        ema_decay = float(self.distill_cfg.get("ema_decay", 0.0))
        self.ema_start_step = int(self.distill_cfg.get("ema_start_step", 0))
        self.save_ema_as_generator = bool(self.distill_cfg.get("save_ema_as_generator", ema_decay > 0.0))
        if self.ema_start_step < 0:
            raise ValueError("`video_distill.ema_start_step` must be non-negative.")
        self.generator_ema = GeneratorEMA(ema_decay) if ema_decay > 0.0 else None
        self.wandb_enabled = bool(cfg.wandb.enabled)
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )

        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        param_groups = self._build_param_groups()
        beta1 = float(self.distill_cfg.get("beta1", 0.0))
        beta2 = float(self.distill_cfg.get("beta2", 0.999))
        optimizer_kwargs: dict[str, Any] = {"betas": (beta1, beta2)}
        deepspeed_plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
        deepspeed_config = getattr(deepspeed_plugin, "deepspeed_config", {}) or {}
        zero_config = deepspeed_config.get("zero_optimization", {}) or {}
        offload_config = zero_config.get("offload_optimizer", {}) or {}
        optimizer_offload_device = str(offload_config.get("device", "none")).strip().lower()
        self.optimizer_uses_cpu_offload = optimizer_offload_device == "cpu"
        if self.optimizer_uses_cpu_offload:
            from deepspeed.ops.adam import DeepSpeedCPUAdam

            self.optimizer = DeepSpeedCPUAdam(
                param_groups,
                betas=(beta1, beta2),
                adamw_mode=True,
                fp32_optimizer_states=True,
            )
        else:
            if self.critic_only_warmup:
                # ZeRO-2 flattens the 5B critic partition. The standard Adam paths
                # materialize a partition-sized sqrt temporary at the first step;
                # the fused CUDA kernel performs that update in place.
                optimizer_kwargs.update(foreach=False, fused=True)
            self.optimizer = torch.optim.AdamW(param_groups, **optimizer_kwargs)

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps_cfg = cfg.get("warmup_steps", None)
        warmup_steps = int(total_train_steps * 0.05) if warmup_steps_cfg is None else int(warmup_steps_cfg)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        if self.generator_ema is not None:
            self.accelerator.register_for_checkpointing(self.generator_ema)
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        if self.accelerator.is_main_process:
            logger.info(
                "Video distillation trainer ready: trainer=%s max_steps=%d world_size=%d batch=%d "
                "grad_accum=%d stage2_update_mode=%s optimizer_cpu_offload=%s "
                "ema_decay=%.4f ema_start_step=%d",
                self.trainer_name,
                self.max_steps,
                self.accelerator.num_processes,
                self.batch_size,
                self.gradient_accumulation_steps,
                self.stage2_update_mode,
                self.optimizer_uses_cpu_offload,
                0.0 if self.generator_ema is None else self.generator_ema.decay,
                self.ema_start_step,
            )

    def _build_param_groups(self) -> list[dict[str, Any]]:
        if isinstance(self.model, VideoDMDStage2Model):
            groups = self.model.get_optimizer_param_groups(
                generator_lr=float(self.distill_cfg.get("generator_lr", self.cfg.learning_rate)),
                critic_lr=float(self.distill_cfg.get("critic_lr", self.cfg.learning_rate)),
                weight_decay=float(self.cfg.weight_decay),
            )
            if self.critic_only_warmup:
                groups = [group for group in groups if group.get("name") == "fake_score"]
            return groups
        if isinstance(self.model, VideoFastAdapterStage3Model):
            return self.model.get_optimizer_param_groups(
                adapter_lr=float(self.distill_cfg.get("adapter_lr", self.cfg.learning_rate)),
                discriminator_lr=float(self.distill_cfg.get("discriminator_lr", self.cfg.learning_rate)),
                weight_decay=float(self.cfg.weight_decay),
            )
        raise TypeError(f"Unsupported video distillation model type: {type(self.model)}")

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
            raise TypeError(f"`{dataset_name}` must implement __len__.")
        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return
        raise RuntimeError(f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}")

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)
        global_batch_size = max(self.batch_size * max(self.accelerator.num_processes, 1), 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(ceil(micro_steps_per_epoch / self.gradient_accumulation_steps), 1)
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)
        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=float(self.cfg.learning_rate) * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(f"Unsupported lr_scheduler_type={scheduler_type!r}")
        if warmup_steps <= 0:
            return main_scheduler
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / max(warmup_steps, 1),
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as exc:
            raise ImportError("wandb logging is enabled but wandb is not installed.") from exc
        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )

    def _wandb_log(self, payload: dict[str, Any]):
        if self.wandb_run is not None:
            self.wandb_run.log(payload, step=self.global_step)

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            self.accelerator.load_state(input_dir=str(resume_path))
            state_file = resume_path / "trainer_state.json"
            if state_file.exists():
                payload = json.loads(state_file.read_text(encoding="utf-8"))
                self.global_step = int(payload.get("global_step", 0))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        model = self.accelerator.unwrap_model(self.model)
        if hasattr(model, "load_checkpoint"):
            model.load_checkpoint(str(resume_path))
        else:
            raise TypeError(f"Model {type(model)} has no load_checkpoint method.")

    def _save_weights_checkpoint(self, step_tag: str) -> Optional[str]:
        if not self.accelerator.is_main_process:
            return None
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        if isinstance(model, VideoDMDStage2Model):
            generator_state_dict = None
            generator_is_ema = False
            if self.save_ema_as_generator and self.generator_ema is not None and self.generator_ema.initialized:
                generator_state_dict = self.generator_ema.export_module_state_dict(model.generator)
                generator_is_ema = True
            model.save_checkpoint(
                ckpt_path,
                step=self.global_step,
                include_critic=True,
                generator_state_dict=generator_state_dict,
                generator_is_ema=generator_is_ema,
            )
        elif isinstance(model, VideoFastAdapterStage3Model):
            model.save_checkpoint(
                ckpt_path,
                step=self.global_step,
                fast_generator_checkpoint=self.distill_cfg.get("fast_generator_checkpoint", None),
                include_generator=bool(self.distill_cfg.get("save_generator_with_adapter", False)),
                adapter_lr=float(self.distill_cfg.get("adapter_lr", self.cfg.learning_rate)),
                discriminator_lr=float(
                    self.distill_cfg.get("discriminator_lr", self.cfg.learning_rate)
                ),
                adapter_update_ratio=int(self.distill_cfg.get("adapter_update_ratio", 5)),
                stage3_require_active_control=self.stage3_require_active_control,
                stage3_active_control_max_draws=self.stage3_active_control_max_draws,
            )
        else:
            raise TypeError(f"Unsupported model type for checkpoint: {type(model)}")
        return ckpt_path

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"
        self.accelerator.wait_for_everyone()
        weights_path = self._save_weights_checkpoint(step_tag)
        self.accelerator.wait_for_everyone()
        state_path = os.path.join(self.state_dir, step_tag)
        if self.save_training_state:
            ensure_dir(state_path)
            self.accelerator.save_state(output_dir=state_path)
            if self.accelerator.is_main_process:
                with open(os.path.join(state_path, "trainer_state.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "global_step": int(self.global_step),
                            "epoch": int(self.epoch),
                            "batch_in_epoch": int(self.batch_in_epoch),
                        },
                        f,
                        indent=2,
                    )
            self.accelerator.wait_for_everyone()
        else:
            state_path = None
        return {"weights_path": weights_path, "state_path": state_path}

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _set_requires_grad_for_group(self, group_name: str) -> None:
        for group in self.optimizer.param_groups:
            train_this = group.get("name") == group_name
            for param in group["params"]:
                param.requires_grad_(bool(train_this))

    def _next_train_sample(self, data_iter):
        while True:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
                return sample, data_iter
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)

    @staticmethod
    def _batch_has_active_control(sample: dict[str, Any]) -> bool:
        enabled = sample.get("trajectory_control_enabled")
        if enabled is not None:
            return bool(torch.as_tensor(enabled, dtype=torch.bool).all().item())

        gate = sample.get("trajectory_control_gate")
        if gate is None:
            raise ValueError(
                "Active-control Stage 3 sampling requires `trajectory_control_enabled` "
                "or `trajectory_control_gate` in every batch."
            )
        gate = torch.as_tensor(gate)
        if gate.ndim < 2 or gate.shape[0] <= 0:
            raise ValueError(
                "`trajectory_control_gate` must be batched with shape [B,...], "
                f"got {tuple(gate.shape)}."
            )
        active_per_sample = gate.reshape(gate.shape[0], -1).amax(dim=1) > 0
        return bool(active_per_sample.all().item())

    def _next_stage3_sample(self, data_iter):
        if not self.stage3_require_active_control:
            sample, data_iter = self._next_train_sample(data_iter)
            return sample, data_iter, 1

        for draw_count in range(1, self.stage3_active_control_max_draws + 1):
            sample, data_iter = self._next_train_sample(data_iter)
            if self._batch_has_active_control(sample):
                return sample, data_iter, draw_count
        raise RuntimeError(
            "Could not draw an all-active trajectory-control batch for Stage 3 after "
            f"{self.stage3_active_control_max_draws} attempts. Check the handoff manifest "
            "and dataset split."
        )

    def _gather_draw_metrics(self, draw_count: int, *, prefix: str) -> dict[str, float]:
        draws = self.accelerator.gather(
            torch.tensor(
                [float(draw_count)],
                device=self.accelerator.device,
                dtype=torch.float32,
            )
        ).reshape(-1)
        return {
            f"{prefix}_sample_draws_mean": float(draws.mean().item()),
            f"{prefix}_sample_draws_max": float(draws.max().item()),
        }

    def _run_stage2_group_update(self, sample, group_name: str):
        self._set_requires_grad_for_group(group_name)
        self.optimizer.zero_grad(set_to_none=True)
        cuda_device = self.accelerator.device if self.accelerator.device.type == "cuda" else None
        if cuda_device is not None:
            torch.cuda.reset_peak_memory_stats(cuda_device)
        model = self.model if hasattr(self.model, "generator_loss") else self.accelerator.unwrap_model(self.model)
        with self.accelerator.accumulate(self.model):
            with self.accelerator.autocast():
                if group_name == "generator":
                    loss, loss_dict = model.generator_loss(sample)
                elif group_name == "fake_score":
                    loss, loss_dict = model.critic_loss(sample)
                else:
                    raise ValueError(f"Unsupported Stage 2 optimizer group: {group_name}")
            self.accelerator.backward(loss)
            if not self.accelerator.sync_gradients:
                raise RuntimeError("FlashMotion update mode requires every backward pass to synchronize gradients.")
            active_params = [
                param
                for group in self.optimizer.param_groups
                for param in group["params"]
                if param.requires_grad
            ]
            grad_norm = self.accelerator.clip_grad_norm_(active_params, self.max_grad_norm)
            self.optimizer.step()
            optimizer_step_skipped = bool(self.accelerator.optimizer_step_was_skipped)
            self.optimizer.zero_grad(set_to_none=True)
        memory_metrics: dict[str, float] = {}
        if cuda_device is not None:
            gib = float(1024**3)
            memory_metrics = {
                "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(cuda_device) / gib,
                "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(cuda_device) / gib,
                "cuda_allocated_after_step_gib": torch.cuda.memory_allocated(cuda_device) / gib,
                "cuda_reserved_after_step_gib": torch.cuda.memory_reserved(cuda_device) / gib,
            }
        return loss, loss_dict, grad_norm, optimizer_step_skipped, memory_metrics

    def _run_stage3_group_update(self, sample, group_name: str):
        self._set_requires_grad_for_group(group_name)
        self.optimizer.zero_grad(set_to_none=True)
        model = self.model if hasattr(self.model, "generator_loss") else self.accelerator.unwrap_model(self.model)
        with self.accelerator.accumulate(self.model):
            with self.accelerator.autocast():
                if group_name == "trajectory_adapter":
                    loss, loss_dict = model.generator_loss(sample, global_step=self.global_step)
                elif group_name == "diffusion_discriminator":
                    loss, loss_dict = model.discriminator_loss(sample)
                else:
                    raise ValueError(f"Unsupported Stage 3 optimizer group: {group_name}")
            self.accelerator.backward(loss)
            if not self.accelerator.sync_gradients:
                raise RuntimeError("FlashMotion Stage 3 requires every backward pass to synchronize gradients.")
            active_params = [
                param
                for group in self.optimizer.param_groups
                for param in group["params"]
                if param.requires_grad
            ]
            grad_norm = self.accelerator.clip_grad_norm_(active_params, self.max_grad_norm)
            self.optimizer.step()
            optimizer_step_skipped = bool(self.accelerator.optimizer_step_was_skipped)
            self.optimizer.zero_grad(set_to_none=True)
        return loss, loss_dict, grad_norm, optimizer_step_skipped

    def _gather_update_metrics(self, loss, loss_dict, grad_norm, *, prefix: str, memory_metrics=None):
        global_loss = float(self.accelerator.gather(loss.detach().float().reshape(1)).mean().item())
        metrics = {f"{prefix}_loss": global_loss}
        for key, value in loss_dict.items():
            metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
            metrics[key] = float(self.accelerator.gather(metric_tensor).mean().item())
        grad_norm_tensor = torch.tensor(float(grad_norm), device=loss.device, dtype=torch.float32).reshape(1)
        metrics[f"{prefix}_grad_norm"] = float(
            self.accelerator.gather(grad_norm_tensor).mean().item()
        )
        for key, value in (memory_metrics or {}).items():
            metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
            metrics[f"{prefix}_{key}"] = float(self.accelerator.gather(metric_tensor).max().item())
        return metrics

    def _maybe_initialize_generator_ema(self) -> None:
        if self.generator_ema is None or self.generator_ema.initialized or self.global_step < self.ema_start_step:
            return
        model = self.accelerator.unwrap_model(self.model)
        if not isinstance(model, VideoDMDStage2Model):
            raise TypeError("Generator EMA is only supported for VideoDMDStage2Model.")
        self.generator_ema.initialize(model.generator)
        logger.info(
            "Initialized generator EMA at global_step=%d decay=%.4f",
            self.global_step,
            self.generator_ema.decay,
        )

    def _update_generator_ema(self) -> None:
        if self.generator_ema is None or self.global_step < self.ema_start_step:
            return
        self._maybe_initialize_generator_ema()
        model = self.accelerator.unwrap_model(self.model)
        self.generator_ema.update(model.generator)

    def _train_flashmotion_stage2(self):
        ratio = max(int(self.distill_cfg.get("dfake_gen_update_ratio", 5)), 1)
        data_iter = iter(self.train_loader)
        latest_generator_metrics: dict[str, float] = {}
        latest_generator_step = -1

        while self.global_step < self.max_steps:
            step_index = self.global_step
            train_generator = not self.critic_only_warmup and step_index % ratio == 0
            generator_metrics: dict[str, float] = {}
            generator_step_skipped = False

            if train_generator:
                generator_sample, data_iter = self._next_train_sample(data_iter)
                self._maybe_initialize_generator_ema()
                (
                    generator_loss,
                    generator_loss_dict,
                    generator_grad_norm,
                    generator_step_skipped,
                    generator_memory_metrics,
                ) = (
                    self._run_stage2_group_update(generator_sample, "generator")
                )
                generator_metrics = self._gather_update_metrics(
                    generator_loss,
                    generator_loss_dict,
                    generator_grad_norm,
                    prefix="generator",
                    memory_metrics=generator_memory_metrics,
                )
                if not generator_step_skipped:
                    self._update_generator_ema()
                latest_generator_metrics = generator_metrics
                latest_generator_step = step_index

            critic_sample, data_iter = self._next_train_sample(data_iter)
            (
                critic_loss,
                critic_loss_dict,
                critic_grad_norm,
                critic_step_skipped,
                critic_memory_metrics,
            ) = self._run_stage2_group_update(critic_sample, "fake_score")
            critic_metrics = self._gather_update_metrics(
                critic_loss,
                critic_loss_dict,
                critic_grad_norm,
                prefix="critic",
                memory_metrics=critic_memory_metrics,
            )
            if not critic_step_skipped:
                self.scheduler.step()
            self.global_step += 1

            global_metrics = dict(critic_metrics)
            global_metrics.update(generator_metrics or latest_generator_metrics)
            global_metrics["generator_updated"] = float(train_generator and not generator_step_skipped)
            if latest_generator_step >= 0:
                global_metrics["generator_metric_age"] = float(step_index - latest_generator_step)
            if self.generator_ema is not None:
                global_metrics["generator_ema_updates"] = float(self.generator_ema.num_updates)

            lr_values = {
                str(group.get("name", idx)): float(group["lr"])
                for idx, group in enumerate(self.optimizer.param_groups)
            }
            if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                eta_str, steps_per_sec = self._estimate_eta()
                detail = " ".join(f"{key}={value:.4f}" for key, value in sorted(global_metrics.items()))
                logger.info(
                    "[video-distill] trainer=%s epoch=%d step=%d/%d %s speed=%.2f step/s eta=%s",
                    self.trainer_name,
                    self.epoch,
                    self.global_step,
                    self.max_steps,
                    detail,
                    steps_per_sec,
                    eta_str,
                )
                payload = {"performance/steps_per_sec": steps_per_sec}
                for key, value in global_metrics.items():
                    payload[f"train/{key}"] = value
                for key, value in lr_values.items():
                    payload[f"train/lr_{key}"] = value
                self._wandb_log(payload)
                metrics_record = {
                    "global_step": int(self.global_step),
                    "epoch": int(self.epoch),
                    "steps_per_sec": float(steps_per_sec),
                    **{key: float(value) for key, value in global_metrics.items()},
                    **{f"lr_{key}": float(value) for key, value in lr_values.items()},
                }
                metrics_path = os.path.join(self.output_dir, "train_metrics.jsonl")
                with open(metrics_path, "a", encoding="utf-8") as metrics_file:
                    metrics_file.write(json.dumps(metrics_record, sort_keys=True) + "\n")

            is_final_step = self.global_step >= self.max_steps
            if self.save_every > 0 and self.global_step % self.save_every == 0 and not is_final_step:
                ckpt_info = self.save_checkpoint()
                if self.accelerator.is_main_process:
                    logger.info(
                        "[video-distill-ckpt] step=%d weights=%s state=%s generator_is_ema=%s",
                        self.global_step,
                        ckpt_info["weights_path"],
                        ckpt_info["state_path"],
                        self.save_ema_as_generator and self.generator_ema is not None,
                    )

            if is_final_step:
                ckpt_info = self.save_checkpoint()
                if self.accelerator.is_main_process:
                    logger.info(
                        "[video-distill-done] step=%d weights=%s state=%s generator_is_ema=%s",
                        self.global_step,
                        ckpt_info["weights_path"],
                        ckpt_info["state_path"],
                        self.save_ema_as_generator and self.generator_ema is not None,
                    )
                return

    def _train_flashmotion_stage3(self):
        ratio = max(int(self.distill_cfg.get("adapter_update_ratio", 5)), 1)
        data_iter = iter(self.train_loader)
        latest_adapter_metrics: dict[str, float] = {}
        latest_adapter_step = -1

        while self.global_step < self.max_steps:
            step_index = self.global_step
            train_adapter = step_index % ratio == 0
            adapter_metrics: dict[str, float] = {}
            adapter_step_skipped = False

            if train_adapter:
                adapter_sample, data_iter, adapter_draw_count = self._next_stage3_sample(data_iter)
                adapter_loss, adapter_loss_dict, adapter_grad_norm, adapter_step_skipped = (
                    self._run_stage3_group_update(adapter_sample, "trajectory_adapter")
                )
                adapter_metrics = self._gather_update_metrics(
                    adapter_loss,
                    adapter_loss_dict,
                    adapter_grad_norm,
                    prefix="adapter",
                )
                adapter_metrics.update(
                    self._gather_draw_metrics(adapter_draw_count, prefix="adapter")
                )
                latest_adapter_metrics = adapter_metrics
                latest_adapter_step = step_index

            discriminator_sample, data_iter, discriminator_draw_count = self._next_stage3_sample(
                data_iter
            )
            discriminator_loss, discriminator_loss_dict, discriminator_grad_norm, discriminator_step_skipped = (
                self._run_stage3_group_update(discriminator_sample, "diffusion_discriminator")
            )
            discriminator_metrics = self._gather_update_metrics(
                discriminator_loss,
                discriminator_loss_dict,
                discriminator_grad_norm,
                prefix="discriminator",
            )
            discriminator_metrics.update(
                self._gather_draw_metrics(discriminator_draw_count, prefix="discriminator")
            )
            if not discriminator_step_skipped:
                self.scheduler.step()
            self.global_step += 1

            global_metrics = dict(discriminator_metrics)
            global_metrics.update(adapter_metrics or latest_adapter_metrics)
            global_metrics["adapter_updated"] = float(train_adapter and not adapter_step_skipped)
            if latest_adapter_step >= 0:
                global_metrics["adapter_metric_age"] = float(step_index - latest_adapter_step)

            lr_values = {
                str(group.get("name", idx)): float(group["lr"])
                for idx, group in enumerate(self.optimizer.param_groups)
            }
            if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                eta_str, steps_per_sec = self._estimate_eta()
                detail = " ".join(f"{key}={value:.4f}" for key, value in sorted(global_metrics.items()))
                logger.info(
                    "[video-distill] trainer=%s epoch=%d step=%d/%d %s speed=%.2f step/s eta=%s",
                    self.trainer_name,
                    self.epoch,
                    self.global_step,
                    self.max_steps,
                    detail,
                    steps_per_sec,
                    eta_str,
                )
                payload = {"performance/steps_per_sec": steps_per_sec}
                for key, value in global_metrics.items():
                    payload[f"train/{key}"] = value
                for key, value in lr_values.items():
                    payload[f"train/lr_{key}"] = value
                self._wandb_log(payload)
                metrics_record = {
                    "global_step": int(self.global_step),
                    "epoch": int(self.epoch),
                    "steps_per_sec": float(steps_per_sec),
                    **{key: float(value) for key, value in global_metrics.items()},
                    **{f"lr_{key}": float(value) for key, value in lr_values.items()},
                }
                metrics_path = os.path.join(self.output_dir, "train_metrics.jsonl")
                with open(metrics_path, "a", encoding="utf-8") as metrics_file:
                    metrics_file.write(json.dumps(metrics_record, sort_keys=True) + "\n")

            is_final_step = self.global_step >= self.max_steps
            if self.save_every > 0 and self.global_step % self.save_every == 0 and not is_final_step:
                ckpt_info = self.save_checkpoint()
                if self.accelerator.is_main_process:
                    logger.info(
                        "[video-distill-ckpt] step=%d weights=%s state=%s",
                        self.global_step,
                        ckpt_info["weights_path"],
                        ckpt_info["state_path"],
                    )

            if is_final_step:
                ckpt_info = self.save_checkpoint()
                if self.accelerator.is_main_process:
                    logger.info(
                        "[video-distill-done] step=%d weights=%s state=%s",
                        self.global_step,
                        ckpt_info["weights_path"],
                        ckpt_info["state_path"],
                    )
                return

    def _stage2_loss(self, sample):
        train_generator = (
            not self.critic_only_warmup
            and self.global_step % int(self.distill_cfg.get("dfake_gen_update_ratio", 5)) == 0
        )
        model = self.model if hasattr(self.model, "generator_loss") else self.accelerator.unwrap_model(self.model)
        if train_generator:
            self._set_requires_grad_for_group("generator")
            loss, loss_dict = model.generator_loss(sample)
            loss_dict["update_kind"] = 1.0
            return loss, loss_dict
        self._set_requires_grad_for_group("fake_score")
        loss, loss_dict = model.critic_loss(sample)
        loss_dict["update_kind"] = 0.0
        return loss, loss_dict

    def _stage3_loss(self, sample):
        adapter_interval = max(
            int(
                self.distill_cfg.get(
                    "adapter_update_ratio",
                    self.distill_cfg.get("discriminator_update_ratio", 5),
                )
            ),
            1,
        )
        train_adapter = self.global_step % adapter_interval == 0
        model = self.model if hasattr(self.model, "generator_loss") else self.accelerator.unwrap_model(self.model)
        if train_adapter:
            self._set_requires_grad_for_group("trajectory_adapter")
            loss, loss_dict = model.generator_loss(sample, global_step=self.global_step)
            loss_dict["update_kind"] = 1.0
            return loss, loss_dict
        self._set_requires_grad_for_group("diffusion_discriminator")
        loss, loss_dict = model.discriminator_loss(sample)
        loss_dict["update_kind"] = 0.0
        return loss, loss_dict

    def train(self):
        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before training.")
        logger.info("Starting video distillation training: trainer=%s max_steps=%d", self.trainer_name, self.max_steps)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()
        if self.trainer_name == "video_dmd_stage2" and self.stage2_update_mode == "flashmotion":
            return self._train_flashmotion_stage2()
        if self.trainer_name == "video_fastadapter_stage3":
            return self._train_flashmotion_stage3()
        data_iter = iter(self.train_loader)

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
                with self.accelerator.autocast():
                    if self.trainer_name == "video_dmd_stage2":
                        loss, loss_dict = self._stage2_loss(sample)
                    else:
                        loss, loss_dict = self._stage3_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    active_params = [
                        param
                        for group in self.optimizer.param_groups
                        for param in group["params"]
                        if param.requires_grad
                    ]
                    grad_norm = self.accelerator.clip_grad_norm_(active_params, self.max_grad_norm)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        global_metrics[key] = float(self.accelerator.gather(metric_tensor).mean().item())
                    grad_norm_tensor = torch.tensor(float(grad_norm), device=loss.device, dtype=torch.float32)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())
                    lr_values = {str(group.get("name", idx)): float(group["lr"]) for idx, group in enumerate(self.optimizer.param_groups)}

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        detail = " ".join(f"{key}={value:.4f}" for key, value in sorted(global_metrics.items()))
                        logger.info(
                            "[video-distill] trainer=%s epoch=%d step=%d/%d loss=%.4f %s grad=%.4f speed=%.2f step/s eta=%s",
                            self.trainer_name,
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                            detail,
                            global_grad_norm,
                            steps_per_sec,
                            eta_str,
                        )
                        payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "performance/steps_per_sec": steps_per_sec,
                        }
                        for key, value in global_metrics.items():
                            payload[f"train/{key}"] = value
                        for key, value in lr_values.items():
                            payload[f"train/lr_{key}"] = value
                        self._wandb_log(payload)

                    is_final_step = self.global_step >= self.max_steps
                    if self.save_every > 0 and self.global_step % self.save_every == 0 and not is_final_step:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[video-distill-ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if is_final_step:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[video-distill-done] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

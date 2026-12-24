from typing import Any, Optional

import torch
import torch.nn.functional as F

from trajwam.utils.logging_config import get_logger

from .fastwam_joint import FastWAMJoint

logger = get_logger(__name__)


class FastWAMIDM(FastWAMJoint):
    """IDM variant with teacher-forcing video conditioning for action denoising."""

    def _sample_teacher_forcing_video_condition(
        self,
        *,
        input_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = int(input_latents.shape[0])
        cond_noise_mask = (
            torch.rand((batch_size,), device=self.device) < self.video_cond_noise_prob
        )
        timestep_video_cond = torch.zeros(
            (batch_size,), dtype=input_latents.dtype, device=self.device
        )
        latents_cond = input_latents
        if bool(cond_noise_mask.any()):
            timestep_video_cond_sampled = self.train_video_scheduler.sample_training_t(
                batch_size=batch_size,
                device=self.device,
                dtype=input_latents.dtype,
            )
            timestep_video_cond = torch.where(
                cond_noise_mask,
                timestep_video_cond_sampled,
                timestep_video_cond,
            )
            noise_video_cond = torch.randn_like(input_latents)
            latents_cond_noisy = self.train_video_scheduler.add_noise(
                input_latents,
                noise_video_cond,
                timestep_video_cond_sampled,
            )
            cond_noise_selector = cond_noise_mask.view(batch_size, 1, 1, 1, 1)
            latents_cond = torch.where(cond_noise_selector, latents_cond_noisy, input_latents)
        if first_frame_latents is not None:
            latents_cond = latents_cond.clone()
            latents_cond[:, :, 0:1] = first_frame_latents
        return latents_cond, timestep_video_cond, cond_noise_mask

    def _trajectory_video_control_residuals(
        self,
        *,
        latents_video: torch.Tensor,
        trajectory_latents: torch.Tensor,
        timestep_video: torch.Tensor,
        video_pre: dict[str, Any],
    ) -> list[torch.Tensor]:
        if self.trajectory_controlnet is None:
            raise ValueError("`trajectory_controlnet` is disabled.")
        if trajectory_latents.shape != latents_video.shape:
            raise ValueError(
                "Trajectory latent shape must match video latent shape, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(latents_video.shape)}."
            )
        return self._run_trajectory_controlnet(
            video_latents=latents_video.detach(),
            trajectory_latents=trajectory_latents.detach(),
            timestep=timestep_video.detach(),
            video_pre=video_pre,
        )

    def _predict_controlled_video_noise(
        self,
        *,
        latents_video: torch.Tensor,
        timestep_video: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        trajectory_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        video_self_attn_mask = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_control_residuals = None
        if trajectory_latents is not None:
            video_control_residuals = self._trajectory_video_control_residuals(
                latents_video=latents_video,
                trajectory_latents=trajectory_latents,
                timestep_video=timestep_video,
                video_pre=video_pre,
            )
        video_tokens = self.mot.forward_video_only(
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
        return self.video_expert.post_dit(video_tokens, video_pre)

    def _build_teacher_forcing_video_control_residuals(
        self,
        *,
        latents_noisy: torch.Tensor,
        timestep_video: torch.Tensor,
        video_pre_noisy: dict[str, Any],
        latents_cond: torch.Tensor,
        timestep_video_cond: torch.Tensor,
        video_pre_cond: dict[str, Any],
        trajectory_latents: torch.Tensor,
    ) -> list[torch.Tensor]:
        noisy_residuals = self._trajectory_video_control_residuals(
            latents_video=latents_noisy,
            trajectory_latents=trajectory_latents,
            timestep_video=timestep_video,
            video_pre=video_pre_noisy,
        )
        if not getattr(self, "idm_action_conditioning_with_trajectory_control", False):
            return [
                torch.cat([residual, torch.zeros_like(video_pre_cond["tokens"])], dim=1)
                for residual in noisy_residuals
            ]

        # Keep the residual attached: action loss must update ControlNet through
        # the cond-video K/V read by ActionDiT.
        cond_residuals = self._trajectory_video_control_residuals(
            latents_video=latents_cond,
            trajectory_latents=trajectory_latents,
            timestep_video=timestep_video_cond,
            video_pre=video_pre_cond,
        )
        if len(noisy_residuals) != len(cond_residuals):
            raise ValueError(
                "Noisy/cond trajectory residual layer count mismatch: "
                f"{len(noisy_residuals)} vs {len(cond_residuals)}."
            )
        return [
            torch.cat([noisy_residual, cond_residual], dim=1)
            for noisy_residual, cond_residual in zip(noisy_residuals, cond_residuals)
        ]

    @torch.no_grad()
    def _build_teacher_forcing_attention_mask(
        self,
        noisy_video_seq_len: int,
        cond_video_seq_len: int,
        action_seq_len: int,
        noisy_video_tokens_per_frame: int,
        cond_video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        if noisy_video_tokens_per_frame != cond_video_tokens_per_frame:
            raise ValueError(
                "Teacher-forcing requires identical `tokens_per_frame` for noisy and cond video branches, "
                f"got {noisy_video_tokens_per_frame} and {cond_video_tokens_per_frame}."
            )

        noisy_end = noisy_video_seq_len
        cond_end = noisy_video_seq_len + cond_video_seq_len
        total_seq_len = cond_end + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        # noisy_video -> noisy_video
        mask[:noisy_end, :noisy_end] = self.video_expert.build_video_to_video_mask(
            video_seq_len=noisy_video_seq_len,
            video_tokens_per_frame=noisy_video_tokens_per_frame,
            device=device,
        )
        # cond_video -> cond_video
        mask[noisy_end:cond_end, noisy_end:cond_end] = self.video_expert.build_video_to_video_mask(
            video_seq_len=cond_video_seq_len,
            video_tokens_per_frame=cond_video_tokens_per_frame,
            device=device,
        )
        # action -> action
        mask[cond_end:, cond_end:] = True
        # action -> cond_video only
        mask[cond_end:, noisy_end:cond_end] = True
        return mask

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        fuse_flag = inputs["fuse_vae_embedding_in_latents"]

        # Branch A: noisy video (for video denoising target).
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents_noisy = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)
        if inputs["first_frame_latents"] is not None:
            latents_noisy[:, :, 0:1] = inputs["first_frame_latents"]

        # Branch B: noisy action.
        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        # Branch C: teacher-forcing cond-video. Each sample independently uses
        # either clean GT video or a scheduler-noised GT video.
        latents_cond, timestep_video_cond, cond_noise_mask = (
            self._sample_teacher_forcing_video_condition(
                input_latents=input_latents,
                first_frame_latents=inputs["first_frame_latents"],
            )
        )

        video_pre_noisy = self.video_expert.pre_dit(
            x=latents_noisy,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_pre_cond = self.video_expert.pre_dit(
            x=latents_cond,
            timestep=timestep_video_cond,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        if video_pre_noisy["t_mod"].ndim != 4 or video_pre_cond["t_mod"].ndim != 4:
            raise ValueError(
                "Teacher-forcing requires token-wise `t_mod`; "
                "ensure `seperated_timestep=true` and `fuse_vae_embedding_in_latents=true`."
            )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        noisy_video_seq_len = int(video_pre_noisy["tokens"].shape[1])
        cond_video_seq_len = int(video_pre_cond["tokens"].shape[1])
        noisy_video_tokens_per_frame = int(video_pre_noisy["meta"]["tokens_per_frame"])
        cond_video_tokens_per_frame = int(video_pre_cond["meta"]["tokens_per_frame"])

        # Concatenate [noisy_video, cond_video] as the video expert sequence.
        merged_video_tokens = torch.cat([video_pre_noisy["tokens"], video_pre_cond["tokens"]], dim=1)
        merged_video_freqs = torch.cat([video_pre_noisy["freqs"], video_pre_cond["freqs"]], dim=0)
        merged_video_t_mod = torch.cat([video_pre_noisy["t_mod"], video_pre_cond["t_mod"]], dim=1)
        merged_video_context_mask = torch.cat([video_pre_noisy["context_mask"], video_pre_cond["context_mask"]], dim=1)
        video_control_residuals = None
        if self.trajectory_controlnet is not None:
            trajectory_mask = inputs["trajectory_mask"]
            if trajectory_mask is None:
                raise ValueError("`trajectory_mask` must be available when trajectory control is enabled.")
            trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
            video_control_residuals = self._build_teacher_forcing_video_control_residuals(
                latents_noisy=latents_noisy,
                timestep_video=timestep_video,
                video_pre_noisy=video_pre_noisy,
                latents_cond=latents_cond,
                timestep_video_cond=timestep_video_cond,
                video_pre_cond=video_pre_cond,
                trajectory_latents=trajectory_latents,
            )

        attention_mask = self._build_teacher_forcing_attention_mask(
            noisy_video_seq_len=noisy_video_seq_len,
            cond_video_seq_len=cond_video_seq_len,
            action_seq_len=action_pre["tokens"].shape[1],
            noisy_video_tokens_per_frame=noisy_video_tokens_per_frame,
            cond_video_tokens_per_frame=cond_video_tokens_per_frame,
            device=merged_video_tokens.device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": merged_video_tokens,
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": merged_video_freqs,
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre_noisy["context"],
                    "mask": merged_video_context_mask,
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": merged_video_t_mod,
                "action": action_pre["t_mod"],
            },
            video_control_residuals=video_control_residuals,
            control_scale=self.trajectory_control_scale,
        )

        # Only the noisy-video half contributes to video denoising loss.
        pred_video_tokens = tokens_out["video"][:, :noisy_video_seq_len]
        pred_video = self.video_expert.post_dit(pred_video_tokens, video_pre_noisy)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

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

        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "video_cond_noisy_fraction": float(cond_noise_mask.float().mean().item()),
        }
        return loss_total, loss_dict

    def _predict_action_noise_with_cache_grad(
        self,
        *,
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
    def _rollout_controlled_video_latents(
        self,
        *,
        input_latents: torch.Tensor,
        first_frame_latents: Optional[torch.Tensor],
        context: torch.Tensor,
        context_mask: torch.Tensor,
        trajectory_latents: Optional[torch.Tensor],
        fuse_vae_embedding_in_latents: bool,
        video_num_inference_steps: int,
        initial_video_latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if video_num_inference_steps <= 0:
            raise ValueError(f"`video_num_inference_steps` must be positive, got {video_num_inference_steps}")
        if initial_video_latents is None:
            latents_video = torch.randn_like(input_latents)
        else:
            if tuple(initial_video_latents.shape) != tuple(input_latents.shape):
                raise ValueError(
                    "`initial_video_latents` shape must match `input_latents`, "
                    f"got {tuple(initial_video_latents.shape)} vs {tuple(input_latents.shape)}."
                )
            latents_video = initial_video_latents.to(device=self.device, dtype=self.torch_dtype)
        if first_frame_latents is not None:
            latents_video = latents_video.clone()
            latents_video[:, :, 0:1] = first_frame_latents.to(device=self.device, dtype=self.torch_dtype)

        timesteps, deltas = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=int(video_num_inference_steps),
            device=self.device,
            dtype=latents_video.dtype,
        )
        batch_size = int(latents_video.shape[0])
        for step_t, step_delta in zip(timesteps, deltas):
            timestep_video = step_t.expand(batch_size).to(dtype=latents_video.dtype, device=self.device)
            pred_video = self._predict_controlled_video_noise(
                latents_video=latents_video,
                timestep_video=timestep_video,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
                trajectory_latents=trajectory_latents,
            )
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta, latents_video)
            if first_frame_latents is not None:
                latents_video = latents_video.clone()
                latents_video[:, :, 0:1] = first_frame_latents.to(device=self.device, dtype=self.torch_dtype)
        return latents_video

    @torch.no_grad()
    def _build_action_cd_cache_from_shared_video(
        self,
        sample,
        *,
        shared_video_latents: torch.Tensor,
        tiled: bool,
    ) -> tuple[dict[str, Any], list[dict[str, torch.Tensor]], torch.Tensor, int]:
        inputs = self.build_inputs(sample, tiled=tiled)
        timestep_video_cond = torch.zeros(
            (shared_video_latents.shape[0],),
            dtype=shared_video_latents.dtype,
            device=self.device,
        )
        trajectory_latents = None
        if getattr(self, "idm_action_conditioning_with_trajectory_control", False):
            trajectory_mask = inputs["trajectory_mask"]
            if trajectory_mask is None:
                raise ValueError(
                    "Controlled IDM action conditioning requires `trajectory_mask` for Action-CD."
                )
            trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
        video_kv_cache, attention_mask, video_seq_len = self._prefill_controlled_video_cache(
            latents_video=shared_video_latents.to(device=self.device, dtype=self.torch_dtype),
            timestep_video=timestep_video_cond,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            fuse_vae_embedding_in_latents=bool(inputs["fuse_vae_embedding_in_latents"]),
            trajectory_latents=trajectory_latents,
            action_seq_len=int(inputs["action"].shape[1]),
            gt_action=None,
        )
        return inputs, video_kv_cache, attention_mask, video_seq_len

    def action_teacher_endpoint_distill_loss(
        self,
        sample,
        *,
        teacher_model: Optional["FastWAMIDM"] = None,
        teacher_steps: int = 10,
        teacher_anchor_steps: tuple[int, ...] | list[int] = (0, 1, 2, 4, 6, 8, 10),
        student_steps: int = 1,
        video_steps: int = 1,
        video_condition_source: str = "fast_rollout",
        action_distill_weight: float = 1.0,
        gt_action_weight: float = 0.0,
        action_distill_shift: Optional[float] = None,
        loss_type: str = "l2",
        tiled: bool = False,
        return_components: bool = False,
    ):
        """Regress teacher-trajectory anchors directly to the teacher ODE endpoint."""
        if teacher_model is None:
            raise ValueError("Teacher-endpoint action distillation requires a frozen `teacher_model`.")
        if self.trajectory_controlnet is None:
            raise ValueError("Teacher-endpoint action distillation requires `trajectory_controlnet`.")
        if int(teacher_steps) != 10:
            raise ValueError(
                "The first teacher-endpoint experiment requires exactly 10 teacher steps, "
                f"got {teacher_steps}."
            )
        if int(student_steps) != 1:
            raise ValueError(
                "Teacher-endpoint action distillation is configured for a 1-step student, "
                f"got student_steps={student_steps}."
            )
        if int(video_steps) != 1:
            raise ValueError(
                "Teacher-endpoint action distillation requires the fixed 1-step FastGenerator, "
                f"got video_steps={video_steps}."
            )
        if str(video_condition_source).strip().lower() != "fast_rollout":
            raise ValueError(
                "Teacher-endpoint action distillation requires deployment-aligned "
                "`video_condition_source=fast_rollout`."
            )
        if float(gt_action_weight) != 0.0:
            raise ValueError(
                "The first teacher-endpoint experiment must not use a GT action regularizer; "
                f"got gt_action_weight={gt_action_weight}."
            )
        if str(loss_type).strip().lower() not in {"l2", "mse"}:
            raise ValueError(
                "Teacher-endpoint action distillation uses endpoint MSE only; "
                f"got loss_type={loss_type!r}."
            )

        anchor_steps = tuple(int(step) for step in teacher_anchor_steps)
        if not anchor_steps:
            raise ValueError("`teacher_anchor_steps` must not be empty.")
        if anchor_steps != tuple(sorted(set(anchor_steps))):
            raise ValueError(
                "`teacher_anchor_steps` must be strictly increasing with no duplicates, "
                f"got {anchor_steps}."
            )
        if anchor_steps[0] != 0 or anchor_steps[-1] != int(teacher_steps):
            raise ValueError(
                "`teacher_anchor_steps` must start at 0 and end at teacher_steps, "
                f"got anchors={anchor_steps}, teacher_steps={teacher_steps}."
            )
        anchor_candidates = anchor_steps[:-1]
        if not anchor_candidates:
            raise ValueError("At least one non-final teacher trajectory anchor is required.")

        action_distill_shift = (
            None
            if action_distill_shift in (None, "", "null", "None")
            else float(action_distill_shift)
        )
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        batch_size = int(action.shape[0])
        trajectory_mask = inputs["trajectory_mask"]
        if trajectory_mask is None:
            raise ValueError("`sample['trajectory_mask']` is required for teacher-endpoint distillation.")
        trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                "Trajectory latent shape must match input latent shape, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}."
            )

        teacher_scheduler = teacher_model.infer_action_scheduler
        student_num_train_timesteps = int(self.train_action_scheduler.num_train_timesteps)
        teacher_num_train_timesteps = int(teacher_scheduler.num_train_timesteps)
        if teacher_num_train_timesteps != student_num_train_timesteps:
            raise ValueError(
                "Teacher and student action schedulers must use the same training grid, "
                f"got teacher={teacher_num_train_timesteps}, student={student_num_train_timesteps}."
            )

        with torch.no_grad():
            shared_initial_video = torch.randn_like(input_latents)
            if inputs["first_frame_latents"] is not None:
                shared_initial_video[:, :, 0:1] = inputs["first_frame_latents"]
            shared_video_latents = self._rollout_controlled_video_latents(
                input_latents=input_latents,
                first_frame_latents=inputs["first_frame_latents"],
                context=inputs["context"],
                context_mask=inputs["context_mask"],
                trajectory_latents=trajectory_latents,
                fuse_vae_embedding_in_latents=bool(inputs["fuse_vae_embedding_in_latents"]),
                video_num_inference_steps=int(video_steps),
                initial_video_latents=shared_initial_video,
            ).detach()

            # Build one immutable deployment-time video condition and share the exact
            # same cache tensors between the frozen teacher and online student.
            cache_inputs, video_kv_cache, attention_mask, video_seq_len = (
                self._build_action_cd_cache_from_shared_video(
                    sample,
                    shared_video_latents=shared_video_latents,
                    tiled=tiled,
                )
            )
            video_kv_cache = [
                {key: value.detach() for key, value in layer.items()}
                for layer in video_kv_cache
            ]
            attention_mask = attention_mask.detach()

            teacher_timesteps, teacher_deltas = teacher_scheduler.build_inference_schedule(
                num_inference_steps=int(teacher_steps),
                device=teacher_model.device,
                dtype=teacher_model.torch_dtype,
                shift_override=action_distill_shift,
            )
            teacher_latents = torch.randn_like(action).to(
                device=teacher_model.device,
                dtype=teacher_model.torch_dtype,
            )
            captured_states: dict[int, torch.Tensor] = {}
            capture_set = set(anchor_steps)
            for step_index, (step_timestep, step_delta) in enumerate(
                zip(teacher_timesteps, teacher_deltas)
            ):
                if step_index in capture_set:
                    captured_states[step_index] = teacher_latents.detach().clone()
                timestep_action = step_timestep.expand(batch_size).to(
                    device=teacher_model.device,
                    dtype=teacher_model.torch_dtype,
                )
                teacher_flow = teacher_model._predict_action_noise_with_cache(
                    latents_action=teacher_latents,
                    timestep_action=timestep_action,
                    context=cache_inputs["context"],
                    context_mask=cache_inputs["context_mask"],
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                )
                teacher_latents = teacher_scheduler.step(
                    teacher_flow,
                    step_delta,
                    teacher_latents,
                )
            captured_states[int(teacher_steps)] = teacher_latents.detach().clone()

            anchor_index = torch.randint(
                low=0,
                high=len(anchor_candidates),
                size=(batch_size,),
                device=self.device,
            )
            anchor_step_tensor = torch.tensor(
                anchor_candidates,
                device=self.device,
                dtype=torch.long,
            )[anchor_index]
            captured_stack = torch.stack(
                [captured_states[step] for step in anchor_candidates],
                dim=1,
            ).to(device=self.device, dtype=self.torch_dtype)
            batch_index = torch.arange(batch_size, device=self.device)
            student_anchor_latents = captured_stack[batch_index, anchor_index]
            student_anchor_timestep = teacher_timesteps.to(
                device=self.device,
                dtype=self.torch_dtype,
            )[anchor_step_tensor]
            teacher_endpoint = captured_states[int(teacher_steps)].to(
                device=self.device,
                dtype=self.torch_dtype,
            )

        student_flow = self._predict_action_noise_with_cache_grad(
            latents_action=student_anchor_latents,
            timestep_action=student_anchor_timestep,
            context=cache_inputs["context"],
            context_mask=cache_inputs["context_mask"],
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        student_endpoint = self._flow_x0_prediction(
            student_flow,
            student_anchor_latents,
            student_anchor_timestep,
            num_train_timesteps=student_num_train_timesteps,
        )
        endpoint_mse = self._masked_action_mse(
            student_endpoint,
            teacher_endpoint,
            action_is_pad,
            loss_type="l2",
        )
        teacher_endpoint_vs_gt = self._masked_action_mse(
            teacher_endpoint,
            action.detach(),
            action_is_pad,
            loss_type="l2",
        )
        total = float(action_distill_weight) * endpoint_mse
        metrics = {
            "loss_action_teacher_endpoint": float(endpoint_mse.detach().item()),
            "action_teacher_endpoint_vs_gt": float(teacher_endpoint_vs_gt.detach().item()),
            "action_endpoint_anchor_step": float(anchor_step_tensor.float().mean().item()),
            "action_endpoint_anchor_timestep": float(student_anchor_timestep.float().mean().item()),
            "action_endpoint_noisy_anchor_fraction": float(
                (anchor_step_tensor == 0).float().mean().item()
            ),
            "action_endpoint_teacher_evals": float(teacher_steps),
            "action_endpoint_student_steps": float(student_steps),
            "action_endpoint_video_steps": float(video_steps),
        }
        if return_components:
            return total, metrics, {
                "endpoint_mse": endpoint_mse,
                "teacher_endpoint_vs_gt": teacher_endpoint_vs_gt,
                "anchor_steps": anchor_step_tensor.detach(),
            }
        return total, metrics

    def action_consistency_distill_loss(
        self,
        sample,
        *,
        teacher_model: Optional["FastWAMIDM"] = None,
        target_model: Optional["FastWAMIDM"] = None,
        teacher_steps: int = 2,
        student_steps: int = 2,
        video_steps: int = 2,
        video_condition_source: str = "fast_rollout",
        action_distill_weight: float = 1.0,
        gt_action_weight: float = 0.01,
        sigma_shift: Optional[float] = None,
        action_distill_shift: Optional[float] = None,
        loss_type: str = "huber",
        huber_c: float = 0.001,
        tiled: bool = False,
        return_components: bool = False,
        timestep_action_override: Optional[float] = None,
    ):
        """Distill ActionDiT with a frozen ODE teacher and an EMA student target."""
        if teacher_model is None:
            raise ValueError("Action consistency distillation requires a frozen `teacher_model`.")
        if target_model is None:
            raise ValueError("Action consistency distillation requires an EMA `target_model`.")
        if self.trajectory_controlnet is None:
            raise ValueError("Action consistency distillation requires `trajectory_controlnet`.")
        if teacher_steps <= 0:
            raise ValueError(f"`teacher_steps` must be positive, got {teacher_steps}")
        if student_steps <= 0:
            raise ValueError(f"`student_steps` must be positive, got {student_steps}")
        if video_steps <= 0:
            raise ValueError(f"`video_steps` must be positive, got {video_steps}")
        video_condition_source = str(video_condition_source).strip().lower()
        if video_condition_source not in {"fast_rollout", "gt_clean"}:
            raise ValueError(
                "Unsupported action CD video_condition_source="
                f"{video_condition_source!r}; expected 'fast_rollout' or 'gt_clean'."
            )

        loss_type = str(loss_type).lower()
        if loss_type == "mse":
            loss_type = "l2"
        if loss_type not in {"l2", "huber"}:
            raise ValueError(f"Unsupported action CD loss_type={loss_type!r}")
        action_distill_shift = (
            None
            if action_distill_shift in (None, "", "null", "None")
            else float(action_distill_shift)
        )

        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        batch_size = int(input_latents.shape[0])
        trajectory_mask = inputs["trajectory_mask"]
        if trajectory_mask is None:
            raise ValueError("`sample['trajectory_mask']` is required for action consistency distillation.")
        trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                "Trajectory latent shape must match input latent shape, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}."
            )

        noise_action = torch.randn_like(action)
        if timestep_action_override is None:
            timestep_action = self.train_action_scheduler.sample_training_t(
                batch_size=batch_size,
                device=self.device,
                dtype=action.dtype,
            )
        else:
            timestep_value = float(timestep_action_override)
            max_timestep = float(self.train_action_scheduler.num_train_timesteps)
            if not 0.0 <= timestep_value <= max_timestep:
                raise ValueError(
                    "`timestep_action_override` must be in "
                    f"[0, {max_timestep:g}], got {timestep_value:g}."
                )
            timestep_action = torch.full(
                (batch_size,),
                timestep_value,
                device=self.device,
                dtype=action.dtype,
            )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action_velocity = self.train_action_scheduler.training_target(
            action,
            noise_action,
            timestep_action,
        )
        action_shift = action_distill_shift if action_distill_shift is not None else sigma_shift
        timestep_action_end = self._distill_end_timestep(
            timestep_action,
            scheduler=self.infer_action_scheduler,
            # Train consistency across one interval of the configured teacher
            # grid. `student_steps` is the deployment budget
            # and must not collapse every training pair directly to t=0.
            num_ddim_timesteps=int(teacher_steps),
            shift_override=action_shift,
        )
        sigma_action_start = timestep_action / float(self.train_action_scheduler.num_train_timesteps)
        sigma_action_end = timestep_action_end / float(self.train_action_scheduler.num_train_timesteps)

        with torch.no_grad():
            if video_condition_source == "gt_clean":
                # Causal conditioning ablation: match the clean teacher-forcing
                # branch used to train the slow ActionDiT while keeping the
                # deployment-style video timestep fixed at zero.
                shared_video_latents = input_latents.detach()
            else:
                shared_initial_video = torch.randn_like(input_latents)
                if inputs["first_frame_latents"] is not None:
                    shared_initial_video[:, :, 0:1] = inputs["first_frame_latents"]
                shared_video_latents = self._rollout_controlled_video_latents(
                    input_latents=input_latents,
                    first_frame_latents=inputs["first_frame_latents"],
                    context=inputs["context"],
                    context_mask=inputs["context_mask"],
                    trajectory_latents=trajectory_latents,
                    fuse_vae_embedding_in_latents=bool(inputs["fuse_vae_embedding_in_latents"]),
                    video_num_inference_steps=int(video_steps),
                    initial_video_latents=shared_initial_video,
                ).detach()

            _, video_kv_cache, attention_mask, video_seq_len = self._build_action_cd_cache_from_shared_video(
                sample,
                shared_video_latents=shared_video_latents,
                tiled=tiled,
            )
            teacher_inputs, teacher_cache, teacher_mask, teacher_video_seq_len = (
                teacher_model._build_action_cd_cache_from_shared_video(
                    sample,
                    shared_video_latents=shared_video_latents.to(
                        device=teacher_model.device,
                        dtype=teacher_model.torch_dtype,
                    ),
                    tiled=tiled,
                )
            )
            target_inputs, target_cache, target_mask, target_video_seq_len = (
                target_model._build_action_cd_cache_from_shared_video(
                    sample,
                    shared_video_latents=shared_video_latents.to(
                        device=target_model.device,
                        dtype=target_model.torch_dtype,
                    ),
                    tiled=tiled,
                )
            )

            teacher_noisy_action = noisy_action.to(
                device=teacher_model.device,
                dtype=teacher_model.torch_dtype,
            )
            teacher_timestep_action = timestep_action.to(
                device=teacher_model.device,
                dtype=teacher_model.torch_dtype,
            )
            teacher_action_v = teacher_model._predict_action_noise_with_cache(
                latents_action=teacher_noisy_action,
                timestep_action=teacher_timestep_action,
                context=teacher_inputs["context"],
                context_mask=teacher_inputs["context_mask"],
                video_kv_cache=teacher_cache,
                attention_mask=teacher_mask,
                video_seq_len=teacher_video_seq_len,
            )
            teacher_action_delta = (
                sigma_action_end.to(device=teacher_model.device, dtype=teacher_model.torch_dtype)
                - sigma_action_start.to(device=teacher_model.device, dtype=teacher_model.torch_dtype)
            ).view(-1, *([1] * (teacher_noisy_action.ndim - 1)))
            teacher_action_prev = teacher_noisy_action + teacher_action_v * teacher_action_delta

            target_action_prev = teacher_action_prev.to(
                device=target_model.device,
                dtype=target_model.torch_dtype,
            )
            target_timestep_action_end = timestep_action_end.to(
                device=target_model.device,
                dtype=target_model.torch_dtype,
            )
            target_action_end_v = target_model._predict_action_noise_with_cache(
                latents_action=target_action_prev,
                timestep_action=target_timestep_action_end,
                context=target_inputs["context"],
                context_mask=target_inputs["context_mask"],
                video_kv_cache=target_cache,
                attention_mask=target_mask,
                video_seq_len=target_video_seq_len,
            )
            target_action_pred = target_model._flow_x0_prediction(
                target_action_end_v,
                target_action_prev,
                target_timestep_action_end,
                num_train_timesteps=target_model.train_action_scheduler.num_train_timesteps,
            ).to(device=self.device, dtype=self.torch_dtype)

        student_action_v = self._predict_action_noise_with_cache_grad(
            latents_action=noisy_action,
            timestep_action=timestep_action,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        )
        student_action_pred = self._flow_x0_prediction(
            student_action_v,
            noisy_action,
            timestep_action,
            num_train_timesteps=self.train_action_scheduler.num_train_timesteps,
        )

        action_consistency = self._masked_action_mse(
            student_action_pred,
            target_action_pred.detach(),
            action_is_pad,
            loss_type=loss_type,
            huber_c=huber_c,
        )
        action_velocity = self._masked_action_mse(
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
        total = (
            float(action_distill_weight) * action_consistency
            + float(gt_action_weight) * action_velocity
        )
        metrics = {
            "action_cd_timestep": float(timestep_action.detach().float().mean().item()),
            "action_cd_timestep_end": float(timestep_action_end.detach().float().mean().item()),
            "loss_action_cd": float(action_consistency.detach().item()),
            "loss_action_velocity": float(action_velocity.detach().item()),
            "loss_action_x0_gt": float(action_x0_gt.detach().item()),
            "action_cd_teacher_evals": 1.0,
            "action_cd_teacher_grid_steps": float(teacher_steps),
            "action_cd_student_steps": float(student_steps),
            "action_cd_video_condition_gt_clean": float(video_condition_source == "gt_clean"),
        }
        if return_components:
            return total, metrics, {
                "action_consistency": action_consistency,
                "action_velocity": action_velocity,
                "action_x0_gt": action_x0_gt,
            }
        return total, metrics

    def action_dmd_distill_loss(
        self,
        sample,
        *,
        teacher_model: Optional["FastWAMIDM"] = None,
        target_model: Optional["FastWAMIDM"] = None,
        teacher_steps: int = 10,
        student_steps: int = 1,
        video_steps: int = 1,
        action_distill_weight: float = 1.0,
        gt_action_weight: float = 0.0,
        action_distill_shift: Optional[float] = None,
        loss_type: str = "l2",
        huber_c: float = 0.001,
        sigma_data: float = 0.5,
        tiled: bool = False,
        **kwargs,
    ):
        """Apply DMD to ActionDiT while keeping the video condition frozen.

        The video branch is used only to create the deployment-time conditioning
        cache.  The differentiable path contains ActionDiT alone; frozen teacher
        and EMA fake-score models are evaluated on the perturbed action tokens.
        """
        del teacher_steps, gt_action_weight, sigma_data, kwargs
        if teacher_model is None or target_model is None:
            raise ValueError("Action DMD requires both a frozen teacher and an EMA fake-score target.")
        if int(student_steps) != 1:
            raise ValueError("Action DMD is defined for a one-step ActionDiT student.")
        if int(video_steps) != 1:
            raise ValueError("Action DMD requires the fixed one-step video condition.")
        loss_type = str(loss_type).strip().lower()
        if loss_type == "mse":
            loss_type = "l2"
        if loss_type not in {"l2", "huber"}:
            raise ValueError(f"Unsupported action DMD loss_type={loss_type!r}")

        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        batch_size = int(action.shape[0])
        trajectory_mask = inputs["trajectory_mask"]
        if trajectory_mask is None:
            raise ValueError("`sample['trajectory_mask']` is required for action DMD.")
        trajectory_latents = self._encode_trajectory_latents(trajectory_mask, tiled=tiled)
        if trajectory_latents.shape != input_latents.shape:
            raise ValueError(
                "Trajectory latent shape must match video latent shape, "
                f"got {tuple(trajectory_latents.shape)} vs {tuple(input_latents.shape)}."
            )

        if int(teacher_model.train_action_scheduler.num_train_timesteps) != int(
            self.train_action_scheduler.num_train_timesteps
        ):
            raise ValueError("Action DMD teacher and student schedulers must use the same training grid.")
        if int(target_model.train_action_scheduler.num_train_timesteps) != int(
            self.train_action_scheduler.num_train_timesteps
        ):
            raise ValueError("Action DMD target and student schedulers must use the same training grid.")

        with torch.no_grad():
            shared_initial_video = torch.randn_like(input_latents)
            if inputs["first_frame_latents"] is not None:
                shared_initial_video[:, :, 0:1] = inputs["first_frame_latents"]
            shared_video_latents = self._rollout_controlled_video_latents(
                input_latents=input_latents,
                first_frame_latents=inputs["first_frame_latents"],
                context=inputs["context"],
                context_mask=inputs["context_mask"],
                trajectory_latents=trajectory_latents,
                fuse_vae_embedding_in_latents=bool(inputs["fuse_vae_embedding_in_latents"]),
                video_num_inference_steps=int(video_steps),
                initial_video_latents=shared_initial_video,
            ).detach()

            student_inputs, student_cache, student_mask, student_video_seq_len = (
                self._build_action_cd_cache_from_shared_video(
                    sample,
                    shared_video_latents=shared_video_latents,
                    tiled=tiled,
                )
            )
            teacher_inputs, teacher_cache, teacher_mask, teacher_video_seq_len = (
                teacher_model._build_action_cd_cache_from_shared_video(
                    sample,
                    shared_video_latents=shared_video_latents.to(
                        device=teacher_model.device,
                        dtype=teacher_model.torch_dtype,
                    ),
                    tiled=tiled,
                )
            )
            target_inputs, target_cache, target_mask, target_video_seq_len = (
                target_model._build_action_cd_cache_from_shared_video(
                    sample,
                    shared_video_latents=shared_video_latents.to(
                        device=target_model.device,
                        dtype=target_model.torch_dtype,
                    ),
                    tiled=tiled,
                )
            )

        student_timesteps, student_deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=1,
            device=self.device,
            dtype=self.torch_dtype,
            shift_override=action_distill_shift,
        )
        initial_action = torch.randn_like(action)
        student_timestep = student_timesteps[0].expand(batch_size)
        student_flow = self._predict_action_noise_with_cache_grad(
            latents_action=initial_action,
            timestep_action=student_timestep,
            context=student_inputs["context"],
            context_mask=student_inputs["context_mask"],
            video_kv_cache=student_cache,
            attention_mask=student_mask,
            video_seq_len=student_video_seq_len,
        )
        generated_action = self.infer_action_scheduler.step(
            student_flow,
            student_deltas[0],
            initial_action,
        )

        action_shift = (
            self.infer_action_scheduler.shift
            if action_distill_shift is None
            else float(action_distill_shift)
        )
        score_t = torch.empty((batch_size,), device=self.device, dtype=torch.float32).uniform_(0.02, 0.98)
        score_t = self._phi(score_t, action_shift).mul(
            float(self.train_action_scheduler.num_train_timesteps)
        ).to(dtype=generated_action.dtype)
        noise_action = torch.randn_like(generated_action)
        noisy_action = self.train_action_scheduler.add_noise(
            generated_action.detach(),
            noise_action,
            score_t,
        )

        with torch.no_grad():
            teacher_action_v = teacher_model._predict_action_noise_with_cache(
                latents_action=noisy_action.to(
                    device=teacher_model.device,
                    dtype=teacher_model.torch_dtype,
                ),
                timestep_action=score_t.to(
                    device=teacher_model.device,
                    dtype=teacher_model.torch_dtype,
                ),
                context=teacher_inputs["context"],
                context_mask=teacher_inputs["context_mask"],
                video_kv_cache=teacher_cache,
                attention_mask=teacher_mask,
                video_seq_len=teacher_video_seq_len,
            )
            target_action_v = target_model._predict_action_noise_with_cache(
                latents_action=noisy_action.to(
                    device=target_model.device,
                    dtype=target_model.torch_dtype,
                ),
                timestep_action=score_t.to(
                    device=target_model.device,
                    dtype=target_model.torch_dtype,
                ),
                context=target_inputs["context"],
                context_mask=target_inputs["context_mask"],
                video_kv_cache=target_cache,
                attention_mask=target_mask,
                video_seq_len=target_video_seq_len,
            )
            teacher_action_v = teacher_action_v.to(device=self.device, dtype=self.torch_dtype)
            target_action_v = target_action_v.to(device=self.device, dtype=self.torch_dtype)
            real_action = self._flow_x0_prediction(
                teacher_action_v,
                noisy_action,
                score_t,
                num_train_timesteps=self.train_action_scheduler.num_train_timesteps,
            )
            fake_action = self._flow_x0_prediction(
                target_action_v,
                noisy_action,
                score_t,
                num_train_timesteps=self.train_action_scheduler.num_train_timesteps,
            )
            action_grad = torch.nan_to_num(
                (fake_action - real_action)
                / (
                    generated_action.detach() - real_action
                ).abs().mean(dim=(1, 2), keepdim=True).clamp(min=1.0e-6)
            )

        action_target = (generated_action.detach() - action_grad).detach()
        action_loss = self._masked_action_mse(
            generated_action,
            action_target,
            action_is_pad,
            loss_type=loss_type,
            huber_c=huber_c,
        )
        total = float(action_distill_weight) * action_loss
        return total, {
            "loss_action_dmd": float(action_loss.detach().item()),
            "action_dmd_gradient_norm": float(action_grad.detach().abs().mean().item()),
            "action_dmd_real_score_norm": float(real_action.detach().abs().mean().item()),
            "action_dmd_fake_score_norm": float(fake_action.detach().abs().mean().item()),
            "action_dmd_video_steps": float(video_steps),
            "action_dmd_student_steps": float(student_steps),
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int,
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
        trajectory_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        # Reuse infer_joint pipeline and keep infer_action output contract.
        out = self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            action=None,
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
            test_action_with_infer_action=False,
            trajectory_mask=trajectory_mask,
            decode_video=False,
        )
        return {"action": out["action"]}

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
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
        decode_video: bool = True,
    ) -> dict[str, Any]:
        del negative_prompt, text_cfg_scale, test_action_with_infer_action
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

        if action is not None:
            logger.warning(
                "`FastWAMIDM.infer_joint` ignores `action` input; "
                "video is denoised in a standalone first stage."
            )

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

        # Stage 1: denoise video only.
        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=video_num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video in zip(infer_timesteps_video, infer_deltas_video):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            pred_video = self._predict_controlled_video_noise(
                latents_video=latents_video,
                timestep_video=timestep_video,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                trajectory_latents=trajectory_latents,
            )
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        # Stage 2: freeze denoised video as cond and denoise action via video K/V cache.
        timestep_video_cond = torch.zeros(
            (latents_video.shape[0],), dtype=latents_video.dtype, device=self.device
        )
        if self.idm_action_conditioning_with_trajectory_control:
            video_kv_cache, attention_mask, video_seq_len = self._prefill_controlled_video_cache(
                latents_video=latents_video,
                timestep_video=timestep_video_cond,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                trajectory_latents=trajectory_latents,
                action_seq_len=latents_action.shape[1],
            )
        else:
            video_pre_cond = self.video_expert.pre_dit(
                x=latents_video,
                timestep=timestep_video_cond,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_flag,
            )
            video_seq_len = int(video_pre_cond["tokens"].shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                video_tokens_per_frame=int(video_pre_cond["meta"]["tokens_per_frame"]),
                device=video_pre_cond["tokens"].device,
            )
            video_kv_cache = self.mot.prefill_video_cache(
                video_tokens=video_pre_cond["tokens"],
                video_freqs=video_pre_cond["freqs"],
                video_t_mod=video_pre_cond["t_mod"],
                video_context_payload={
                    "context": video_pre_cond["context"],
                    "mask": video_pre_cond["context_mask"],
                },
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=action_num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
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

        return {
            "video": self._decode_latents(latents_video, tiled=tiled) if decode_video else None,
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

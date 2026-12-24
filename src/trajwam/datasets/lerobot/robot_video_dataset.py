import hashlib
import json
import os
from pathlib import Path
from typing import Optional
import time
import numpy as np
import traceback
import av
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from trajwam.utils.logging_config import get_logger
from trajwam.utils import misc, pytorch_utils
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        domino_task_filter: Optional[list[str]] = None,
        episode_split_manifest: Optional[str] = None,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        trajectory_mask_root: Optional[str] = None,
        trajectory_mask_video_key: str = "observation.images.cam_high",
        trajectory_mask_threshold: float = 0.5,
        trajectory_mask_conditioning: str = "real",
        trajectory_control_gate_mode: str = "none",
        interaction_phase_gates_path: Optional[str] = None,
    ):
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            domino_task_filter=domino_task_filter,
            episode_split_manifest=episode_split_manifest,
        )
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.trajectory_mask_root = None if trajectory_mask_root is None else Path(trajectory_mask_root).expanduser()
        self.trajectory_mask_video_key = str(trajectory_mask_video_key)
        self.trajectory_mask_threshold = float(trajectory_mask_threshold)
        self.trajectory_mask_conditioning = str(trajectory_mask_conditioning).strip().lower()
        if self.trajectory_mask_conditioning not in {"real", "zero"}:
            raise ValueError(
                "`trajectory_mask_conditioning` must be one of: real, zero; "
                f"got {trajectory_mask_conditioning!r}."
            )
        self.trajectory_control_gate_mode = str(trajectory_control_gate_mode).strip().lower()
        if self.trajectory_control_gate_mode not in {"none", "handoff", "handoff_window"}:
            raise ValueError(
                "`trajectory_control_gate_mode` must be one of: none, handoff, handoff_window; "
                f"got {trajectory_control_gate_mode!r}."
            )
        self.interaction_phase_gates_path = (
            None
            if interaction_phase_gates_path is None
            else Path(interaction_phase_gates_path).expanduser()
        )
        self._handoff_frames: dict[int, int] = {}
        if self.trajectory_control_gate_mode in {"handoff", "handoff_window"}:
            if self.trajectory_mask_root is None:
                raise ValueError(
                    "A handoff trajectory-control gate requires `trajectory_mask_root`."
                )
            if self.interaction_phase_gates_path is None:
                raise ValueError(
                    "A handoff trajectory-control gate requires `interaction_phase_gates_path`."
                )
            self._handoff_frames = self._load_handoff_frames(self.interaction_phase_gates_path)

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

    @staticmethod
    def _to_python_int(value) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.reshape(-1)[0].item())
        if isinstance(value, np.ndarray):
            return int(value.reshape(-1)[0].item())
        return int(value)

    @staticmethod
    def _load_handoff_frames(path: Path) -> dict[int, int]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing interaction phase gates file: {path}")

        handoff_frames: dict[int, int] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
                try:
                    episode_index = int(row["episode_index"])
                    handoff_frame = int(row["handoff_frame"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid interaction phase gate at {path}:{line_number}: "
                        "`episode_index` and `handoff_frame` must be integers."
                    ) from exc
                if episode_index < 0 or handoff_frame < 0:
                    raise ValueError(
                        f"Invalid interaction phase gate at {path}:{line_number}: "
                        f"episode_index={episode_index}, handoff_frame={handoff_frame}."
                    )
                if episode_index in handoff_frames:
                    raise ValueError(
                        f"Duplicate episode_index={episode_index} in interaction phase gates file: {path}"
                    )
                if "frame_count" in row and handoff_frame >= int(row["frame_count"]):
                    raise ValueError(
                        f"Invalid interaction phase gate at {path}:{line_number}: "
                        f"handoff_frame={handoff_frame} is outside frame_count={row['frame_count']}."
                    )
                handoff_frames[episode_index] = handoff_frame

        if not handoff_frames:
            raise ValueError(f"Interaction phase gates file contains no records: {path}")
        return handoff_frames

    def _trajectory_frame_indices(self, sample: dict, *, t_video: int) -> tuple[int, list[int]]:
        if "episode_index" not in sample or "frame_index" not in sample:
            raise KeyError(
                "Trajectory control alignment requires `episode_index` and `frame_index` in sample."
            )
        episode_index = self._to_python_int(sample["episode_index"])
        base_frame_index = self._to_python_int(sample["frame_index"])
        global_stride = int(self.lerobot_dataset.global_sample_stride)
        frame_indices = [
            base_frame_index + int(offset) * global_stride
            for offset in self.video_sample_indices
        ]
        if len(frame_indices) != t_video:
            raise ValueError(
                f"Trajectory control frame count mismatch: got {len(frame_indices)} frame indices "
                f"for T_video={t_video}."
            )
        return episode_index, frame_indices

    def _build_trajectory_control_gate(self, sample: dict, *, t_video: int) -> torch.Tensor:
        episode_index, frame_indices = self._trajectory_frame_indices(sample, t_video=t_video)
        handoff_frame = self._handoff_frames.get(episode_index)
        if self.trajectory_control_gate_mode == "handoff":
            if handoff_frame is None:
                return torch.ones((1, t_video, 1, 1), dtype=torch.float32)
            return torch.tensor(
                [frame_index < handoff_frame for frame_index in frame_indices],
                dtype=torch.float32,
            ).view(1, t_video, 1, 1)

        # Gate the whole window from its first rendered frame. Cross-handoff
        # windows stay fully controlled; only fully post-handoff windows turn off.
        window_enabled = handoff_frame is None or frame_indices[0] < handoff_frame
        return torch.full(
            (1, t_video, 1, 1),
            fill_value=float(window_enabled),
            dtype=torch.float32,
        )

    def get_window_metadata(self, idx: int) -> dict:
        """Return deterministic validation metadata without loading video or masks."""
        record = self.lerobot_dataset.get_sample_metadata(idx)
        sample = {
            "episode_index": record["episode_index"],
            "frame_index": record["frame_index"],
        }
        episode_index, frame_indices = self._trajectory_frame_indices(
            sample,
            t_video=len(self.video_sample_indices),
        )
        handoff_frame = self._handoff_frames.get(episode_index)
        if handoff_frame is None:
            phase_class = "always_mask"
            window_phase = "always_mask"
        elif frame_indices[0] >= handoff_frame:
            phase_class = "stage_split"
            window_phase = "post_handoff"
        elif frame_indices[-1] < handoff_frame:
            phase_class = "stage_split"
            window_phase = "pre_handoff"
        else:
            phase_class = "stage_split"
            window_phase = "cross_handoff"

        if self.trajectory_control_gate_mode == "none":
            window_control_enabled = True
        elif self.trajectory_control_gate_mode == "handoff_window":
            window_control_enabled = handoff_frame is None or frame_indices[0] < handoff_frame
        else:
            window_control_enabled = handoff_frame is None or any(
                frame_index < handoff_frame for frame_index in frame_indices
            )
        record.update(
            {
                "phase_class": phase_class,
                "window_phase": window_phase,
                "window_control_enabled": bool(window_control_enabled),
                "handoff_frame": handoff_frame,
                "video_frame_indices": frame_indices,
            }
        )
        return record

    def _mask_video_path(self, episode_index: int) -> Path:
        if self.trajectory_mask_root is None:
            raise ValueError("`trajectory_mask_root` is not set.")
        episode_chunk = episode_index // 1000
        return (
            self.trajectory_mask_root
            / f"chunk-{episode_chunk:03d}"
            / self.trajectory_mask_video_key
            / f"episode_{episode_index:06d}.mp4"
        )

    def _read_mask_frames(
        self,
        *,
        episode_index: int,
        frame_indices: list[int],
        raw_size: tuple[int, int],
    ) -> torch.Tensor:
        if not frame_indices:
            raise ValueError("`frame_indices` must not be empty.")
        mask_path = self._mask_video_path(episode_index)
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing trajectory mask video: {mask_path}")

        requested = {int(frame_idx): pos for pos, frame_idx in enumerate(frame_indices)}
        max_requested_frame_idx = max(requested)
        frames: list[torch.Tensor | None] = [None] * len(frame_indices)
        last_mask: torch.Tensor | None = None
        with av.open(str(mask_path)) as container:
            stream = container.streams.video[0]
            for decoded_idx, frame in enumerate(container.decode(stream)):
                if decoded_idx > max_requested_frame_idx:
                    break
                pos = requested.get(decoded_idx)
                arr = frame.to_ndarray(format="gray")
                mask = torch.from_numpy(arr.copy()).float().div_(255.0).unsqueeze(0)
                last_mask = (mask >= self.trajectory_mask_threshold).float()
                if pos is not None:
                    frames[pos] = last_mask

        missing = [frame_indices[i] for i, frame in enumerate(frames) if frame is None]
        if missing:
            if last_mask is None:
                raise RuntimeError(f"No frames decoded from trajectory mask video: {mask_path}")
            for i, frame in enumerate(frames):
                if frame is None:
                    frames[i] = last_mask.clone()

        mask_video = torch.stack([frame for frame in frames if frame is not None], dim=0)  # [T,1,H,W]
        if mask_video.shape[-2:] != raw_size:
            mask_video = transforms_F.resize(
                mask_video,
                size=list(raw_size),
                interpolation=transforms_F.InterpolationMode.NEAREST,
                antialias=False,
            )
        return mask_video

    def _build_trajectory_mask(self, sample: dict, *, t_video: int, raw_size: tuple[int, int]) -> torch.Tensor:
        if self.trajectory_mask_root is None:
            raise ValueError("`trajectory_mask_root` is not set.")
        episode_index, frame_indices = self._trajectory_frame_indices(sample, t_video=t_video)

        mask = self._read_mask_frames(
            episode_index=episode_index,
            frame_indices=frame_indices,
            raw_size=raw_size,
        )  # [T,1,H,W]

        if self.concat_multi_camera == "robotwin":
            cam_top = transforms_F.resize(
                mask,
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.NEAREST,
                antialias=False,
            )
            bottom = torch.zeros(
                (mask.shape[0], 1, 128, 320),
                dtype=cam_top.dtype,
                device=cam_top.device,
            )
            mask = torch.cat([cam_top, bottom], dim=-2)
        elif self.concat_multi_camera == "horizontal":
            num_cameras = 1
            pixel_values = sample.get("pixel_values", None)
            if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 5:
                num_cameras = int(pixel_values.shape[0])
            if num_cameras > 1:
                zeros = torch.zeros_like(mask)
                mask = torch.cat([mask] + [zeros for _ in range(num_cameras - 1)], dim=-1)
        elif self.concat_multi_camera == "vertical":
            num_cameras = 1
            pixel_values = sample.get("pixel_values", None)
            if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 5:
                num_cameras = int(pixel_values.shape[0])
            if num_cameras > 1:
                zeros = torch.zeros_like(mask)
                mask = torch.cat([mask] + [zeros for _ in range(num_cameras - 1)], dim=-2)

        mask = self.resize_transform(mask)
        mask = self.crop_transform(mask)
        mask = (mask >= 0.5).float()
        return mask.permute(1, 0, 2, 3).contiguous()  # [1,T,H,W]

    def _condition_trajectory_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if self.trajectory_mask_conditioning == "zero":
            return torch.zeros_like(mask)
        return mask
        
    def __len__(self):
        return len(self.lerobot_dataset)

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        
        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        trajectory_mask = None
        trajectory_control_gate = None
        if self.trajectory_mask_root is not None:
            trajectory_mask = self._build_trajectory_mask(
                sample,
                t_video=T_video,
                raw_size=(H, W),
            )
            trajectory_mask = self._condition_trajectory_mask(trajectory_mask)
            if self.trajectory_control_gate_mode in {"handoff", "handoff_window"}:
                trajectory_control_gate = self._build_trajectory_control_gate(
                    sample,
                    t_video=T_video,
                )

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        
        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context, context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)
        
        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        for key in ("episode_index", "frame_index", "dataset_index", "domino_task"):
            if key in sample:
                data[key] = sample[key]
        if self.trajectory_control_gate_mode in {"handoff", "handoff_window"}:
            window_metadata = self.get_window_metadata(int(sample["idx"]))
            data["trajectory_control_phase"] = window_metadata["window_phase"]
            data["trajectory_control_enabled"] = torch.tensor(
                window_metadata["window_control_enabled"],
                dtype=torch.bool,
            )
        if trajectory_mask is not None:
            if trajectory_mask.shape[1] != video.shape[1]:
                raise ValueError(
                    "`trajectory_mask` time dimension must match output video, "
                    f"got {tuple(trajectory_mask.shape)} and {tuple(video.shape)}."
                )
            if trajectory_mask.shape[-2:] != video.shape[-2:]:
                raise ValueError(
                    "`trajectory_mask` spatial shape must match output video, "
                    f"got {tuple(trajectory_mask.shape[-2:])} vs {tuple(video.shape[-2:])}."
                )
            data["trajectory_mask"] = trajectory_mask
            if trajectory_control_gate is not None:
                if trajectory_control_gate.shape != (1, video.shape[1], 1, 1):
                    raise ValueError(
                        "`trajectory_control_gate` must have shape [1,T,1,1], "
                        f"got {tuple(trajectory_control_gate.shape)}."
                    )
                data["trajectory_control_gate"] = trajectory_control_gate
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        try:
            data = self._get(idx)
        except Exception as e:
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            # trace back
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data

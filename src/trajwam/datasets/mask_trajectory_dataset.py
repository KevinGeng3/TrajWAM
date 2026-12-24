from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import av
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass(frozen=True)
class MaskWindow:
    video_index: int
    start_frame: int


@dataclass(frozen=True)
class MaskVideoInfo:
    path: Path
    frame_count: int


def find_mask_videos(
    mask_root: Path,
    video_key: str | None = None,
    mask_glob: str | None = None,
    domino_release: bool = False,
) -> list[Path]:
    mask_root = Path(mask_root).expanduser().resolve()
    if mask_glob:
        pattern = mask_glob
    elif video_key:
        pattern = f"**/{video_key}/*.mp4"
    else:
        pattern = "**/mask/episode*.mp4"
    paths = sorted(path for path in mask_root.glob(pattern) if path.is_file())
    if not domino_release:
        return paths

    episodes = mask_root.parent / "meta" / "episodes.jsonl"
    raw_order = {}
    with episodes.open(encoding="utf-8") as records:
        for line in records:
            episode = json.loads(line)
            name = f"episode_{episode['episode_index']:06d}.mp4"
            raw_order[name] = (episode["domino_task"], f"episode{episode['raw_episode_index']}.mp4")
    if len(paths) != len(raw_order) or {path.name for path in paths} != set(raw_order):
        raise ValueError(f"Expected exactly one mask video per episode in {episodes}")
    return sorted(paths, key=lambda path: raw_order[path.name])


def count_video_frames(path: Path) -> int:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.frames is not None and int(stream.frames) > 0:
            return int(stream.frames)
        return sum(1 for _ in container.decode(video=0))


def read_mask_video(
    path: Path,
    *,
    image_size: tuple[int, int] | None,
    threshold: float,
) -> torch.Tensor:
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            arr = frame.to_ndarray(format="gray")
            frames.append(torch.from_numpy(arr.copy()).unsqueeze(0))
    if not frames:
        raise RuntimeError(f"No frames decoded from mask video: {path}")

    video = torch.stack(frames, dim=0).float().div_(255.0)  # [T, 1, H, W]
    if image_size is not None:
        video = F.interpolate(video, size=image_size, mode="nearest")
    return (video >= float(threshold)).to(torch.uint8)


class MaskTrajectoryDataset(Dataset):
    """Sliding-window dataset for mask-only trajectory prediction.

    Each sample returns:
      - history_masks: [history_len, 1, H, W]
      - future_masks: [future_len, 1, H, W]

    The last history frame is the current mask.
    """

    def __init__(
        self,
        video_paths: Sequence[Path] | Iterable[Path],
        *,
        history_len: int = 4,
        future_len: int = 8,
        frame_stride: int = 1,
        sample_stride: int = 1,
        image_size: tuple[int, int] | None = (128, 128),
        threshold: float = 0.5,
        cache_videos: bool = True,
        video_cache_size: int | None = None,
        preload_videos: bool = False,
    ):
        self.video_paths = [Path(path).expanduser().resolve() for path in video_paths]
        if not self.video_paths:
            raise ValueError("`video_paths` must contain at least one mask video.")
        self.history_len = int(history_len)
        self.future_len = int(future_len)
        self.frame_stride = int(frame_stride)
        self.sample_stride = int(sample_stride)
        self.image_size = image_size
        self.threshold = float(threshold)
        self.cache_videos = bool(cache_videos)
        self.video_cache_size = None if video_cache_size is None else int(video_cache_size)
        self.preload_videos = bool(preload_videos)

        if self.history_len < 1:
            raise ValueError("--history-len must be positive.")
        if self.future_len < 1:
            raise ValueError("--future-len must be positive.")
        if self.frame_stride < 1:
            raise ValueError("--frame-stride must be positive.")
        if self.sample_stride < 1:
            raise ValueError("--sample-stride must be positive.")
        if self.video_cache_size is not None and self.video_cache_size < 1:
            raise ValueError("`video_cache_size` must be positive when provided.")
        if self.image_size is not None:
            h, w = self.image_size
            if h < 1 or w < 1:
                raise ValueError(f"`image_size` must be positive, got {self.image_size}.")

        self._preloaded_videos: dict[int, torch.Tensor] = {}
        if self.preload_videos:
            self.video_infos = []
            for video_index, path in enumerate(self.video_paths):
                video = read_mask_video(
                    path,
                    image_size=self.image_size,
                    threshold=self.threshold,
                )
                self._preloaded_videos[video_index] = video
                self.video_infos.append(
                    MaskVideoInfo(path=path, frame_count=int(video.shape[0]))
                )
        else:
            self.video_infos = [
                MaskVideoInfo(path=path, frame_count=count_video_frames(path))
                for path in self.video_paths
            ]
        self.windows: list[MaskWindow] = []
        total_len = self.history_len + self.future_len
        span = (total_len - 1) * self.frame_stride + 1
        for video_index, info in enumerate(self.video_infos):
            last_start = info.frame_count - span
            if last_start < 0:
                continue
            for start in range(0, last_start + 1, self.sample_stride):
                self.windows.append(MaskWindow(video_index=video_index, start_frame=start))
        if not self.windows:
            raise ValueError(
                "No valid mask windows found. Reduce history/future length or frame stride."
            )
        self._video_cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    def __len__(self) -> int:
        return len(self.windows)

    def _get_video(self, video_index: int) -> torch.Tensor:
        if video_index in self._preloaded_videos:
            return self._preloaded_videos[video_index]

        if self.cache_videos and video_index in self._video_cache:
            video = self._video_cache.pop(video_index)
            self._video_cache[video_index] = video
            return video

        info = self.video_infos[video_index]
        video = read_mask_video(
            info.path,
            image_size=self.image_size,
            threshold=self.threshold,
        )
        if self.cache_videos:
            self._video_cache[video_index] = video
            if self.video_cache_size is not None:
                while len(self._video_cache) > self.video_cache_size:
                    self._video_cache.popitem(last=False)
        return video

    def __getitem__(self, index: int) -> dict[str, object]:
        window = self.windows[index]
        video = self._get_video(window.video_index)
        total_len = self.history_len + self.future_len
        frame_indices = window.start_frame + torch.arange(total_len) * self.frame_stride
        clip = video.index_select(0, frame_indices)
        return {
            "history_masks": clip[: self.history_len].float(),
            "future_masks": clip[self.history_len :].float(),
            "video_path": str(self.video_infos[window.video_index].path),
            "start_frame": int(window.start_frame),
            "dataset_index": int(index),
        }

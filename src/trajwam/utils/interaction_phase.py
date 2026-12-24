from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def _index_unique(rows: list[dict[str, Any]], *, path: Path) -> dict[int, dict[str, Any]]:
    indexed: dict[int, dict[str, Any]] = {}
    for row in rows:
        episode_index = int(row["episode_index"])
        if episode_index in indexed:
            raise ValueError(f"Duplicate episode_index={episode_index} in {path}")
        indexed[episode_index] = row
    return indexed


def build_oracle_trajectory_control_gate(
    *,
    phase_gates_path: Path,
    episodes_metadata_path: Path,
    episode_index: int,
    frame_index: int,
    num_video_frames: int,
    video_frame_stride: int,
    gate_mode: str = "handoff_window",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build the reviewed DOMINO phase gate for one exact evaluation window."""
    if num_video_frames <= 0:
        raise ValueError(f"`num_video_frames` must be positive, got {num_video_frames}.")
    if video_frame_stride <= 0:
        raise ValueError(f"`video_frame_stride` must be positive, got {video_frame_stride}.")
    gate_mode = str(gate_mode).strip().lower()
    if gate_mode not in {"handoff", "handoff_window"}:
        raise ValueError(
            "`gate_mode` must be one of: handoff, handoff_window; "
            f"got {gate_mode!r}."
        )

    phase_rows = _read_jsonl(phase_gates_path)
    episode_rows = _read_jsonl(episodes_metadata_path)
    phase_by_episode = _index_unique(phase_rows, path=phase_gates_path)
    episode_by_index = _index_unique(episode_rows, path=episodes_metadata_path)
    if episode_index not in episode_by_index:
        raise KeyError(f"episode_index={episode_index} is missing from {episodes_metadata_path}")

    episode = episode_by_index[episode_index]
    task = str(episode.get("domino_task", "")).strip()
    if not task:
        raise ValueError(f"episode_index={episode_index} has no `domino_task` metadata.")
    stage_split_tasks = {str(row.get("task", "")).strip() for row in phase_rows}
    stage_split_tasks.discard("")
    phase = phase_by_episode.get(episode_index)
    absolute_frame_indices = [
        int(frame_index) + offset * int(video_frame_stride)
        for offset in range(int(num_video_frames))
    ]

    if phase is None:
        if task in stage_split_tasks:
            raise KeyError(
                f"Missing reviewed phase gate for stage-split task={task}, episode_index={episode_index}."
            )
        handoff_frame = None
        phase_class = "always_mask"
        window_enabled = True
    else:
        phase_task = str(phase.get("task", "")).strip()
        if phase_task != task:
            raise ValueError(
                f"Phase task mismatch for episode_index={episode_index}: {phase_task!r} vs {task!r}."
            )
        handoff_frame = int(phase["handoff_frame"])
        phase_class = "stage_split"
        window_enabled = int(frame_index) < handoff_frame

    if phase_class == "stage_split" and gate_mode == "handoff":
        frame_gate = torch.tensor(
            [float(absolute_index < handoff_frame) for absolute_index in absolute_frame_indices],
            dtype=torch.float32,
        )
        gate_policy = "per_frame_handoff"
    else:
        frame_gate = torch.full(
            (num_video_frames,),
            fill_value=float(window_enabled),
            dtype=torch.float32,
        )
        gate_policy = "window_start_all_or_none"

    metadata = {
        "phase_class": phase_class,
        "task": task,
        "episode_index": int(episode_index),
        "window_start_frame": int(frame_index),
        "video_frame_stride": int(video_frame_stride),
        "handoff_frame": handoff_frame,
        "gate_mode": gate_mode,
        "gate_policy": gate_policy,
        "window_control_enabled": bool(window_enabled),
        "window_crosses_handoff": bool(
            handoff_frame is not None
            and absolute_frame_indices[0] < handoff_frame <= absolute_frame_indices[-1]
        ),
        "absolute_frame_indices": absolute_frame_indices,
        "video_frame_gate": [float(value) for value in frame_gate.tolist()],
        "phase_gates_path": str(phase_gates_path),
        "episodes_metadata_path": str(episodes_metadata_path),
    }
    return frame_gate, metadata

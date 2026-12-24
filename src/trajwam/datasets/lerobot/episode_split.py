"""Lightweight helpers for dataset-bound episode split manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def read_domino_episode_metadata(dataset_root: Path) -> tuple[list[dict[str, Any]], str]:
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    if not episodes_path.is_file():
        return [], ""

    raw = episodes_path.read_bytes()
    rows = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            episode_index = int(row["episode_index"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid episode metadata at {episodes_path}:{line_number}") from exc
        row["episode_index"] = episode_index
        rows.append(row)
    return rows, hashlib.sha256(raw).hexdigest()


def load_episode_split_manifest(
    manifest_path: str | Path,
    *,
    dataset_root: Path,
    total_episodes: int,
) -> dict[str, Any]:
    """Load a dataset-bound, exhaustive train/validation episode split."""
    path = Path(manifest_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Episode split manifest does not exist: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON episode split manifest: {path}") from exc
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError(f"Unsupported episode split manifest schema_version in {path}")

    rows, episodes_sha256 = read_domino_episode_metadata(dataset_root)
    if not rows:
        raise FileNotFoundError(
            f"Episode split manifest validation requires {dataset_root / 'meta' / 'episodes.jsonl'}"
        )
    episode_to_task: dict[int, str] = {}
    for row in rows:
        episode_index = int(row["episode_index"])
        if episode_index in episode_to_task:
            raise ValueError(f"Duplicate episode_index={episode_index} in dataset episode metadata")
        task = str(row.get("domino_task", "")).strip()
        if not task:
            raise ValueError(f"Missing domino_task for episode_index={episode_index}")
        episode_to_task[episode_index] = task

    expected_episodes = set(range(int(total_episodes)))
    metadata_episodes = set(episode_to_task)
    if metadata_episodes != expected_episodes:
        missing = sorted(expected_episodes - metadata_episodes)
        extra = sorted(metadata_episodes - expected_episodes)
        raise ValueError(
            "Dataset episode metadata does not match LeRobot metadata: "
            f"missing={missing[:10]}, extra={extra[:10]}"
        )

    fingerprint = manifest.get("dataset_fingerprint", {})
    if int(fingerprint.get("total_episodes", -1)) != int(total_episodes):
        raise ValueError(
            "Episode split manifest total_episodes mismatch: "
            f"{fingerprint.get('total_episodes')} vs {total_episodes}"
        )
    if fingerprint.get("episodes_jsonl_sha256") != episodes_sha256:
        raise ValueError(
            "Episode split manifest fingerprint does not match dataset episodes.jsonl: "
            f"{fingerprint.get('episodes_jsonl_sha256')} vs {episodes_sha256}"
        )

    task_counts: dict[str, int] = {}
    for task in episode_to_task.values():
        task_counts[task] = task_counts.get(task, 0) + 1
    if int(fingerprint.get("task_count", -1)) != len(task_counts):
        raise ValueError(
            f"Episode split manifest task_count mismatch: {fingerprint.get('task_count')} vs {len(task_counts)}"
        )
    manifest_task_counts = {
        str(task): int(count)
        for task, count in fingerprint.get("task_episode_counts", {}).items()
    }
    if manifest_task_counts != task_counts:
        raise ValueError("Episode split manifest task_episode_counts do not match dataset metadata")

    split_indices: dict[str, list[int]] = {}
    for split_name in ("train", "val"):
        key = f"{split_name}_episode_indices"
        try:
            values = [int(value) for value in manifest[key]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Episode split manifest requires integer list `{key}`") from exc
        if len(values) != len(set(values)):
            raise ValueError(f"Episode split manifest `{key}` contains duplicates")
        invalid = sorted(set(values) - expected_episodes)
        if invalid:
            raise ValueError(f"Episode split manifest `{key}` has invalid episodes: {invalid[:10]}")
        split_indices[split_name] = values

    train_set = set(split_indices["train"])
    val_set = set(split_indices["val"])
    overlap = sorted(train_set & val_set)
    if overlap:
        raise ValueError(f"Episode split manifest train/val overlap: {overlap[:10]}")
    if train_set | val_set != expected_episodes:
        missing = sorted(expected_episodes - (train_set | val_set))
        raise ValueError(f"Episode split manifest is not exhaustive; missing={missing[:10]}")

    for split_name, indices in split_indices.items():
        expected_count = manifest.get("split_counts", {}).get(split_name)
        if expected_count is not None and int(expected_count) != len(indices):
            raise ValueError(
                f"Episode split manifest {split_name} count mismatch: {expected_count} vs {len(indices)}"
            )

    split_policy = manifest.get("split_policy", {})
    for split_name in ("train", "val"):
        expected_per_task = split_policy.get(f"{split_name}_per_task")
        if expected_per_task is None:
            raise ValueError(
                f"Episode split manifest split_policy requires `{split_name}_per_task`"
            )
        actual_by_task = {
            task: sorted(
                index for index in split_indices[split_name] if episode_to_task[index] == task
            )
            for task in sorted(task_counts)
        }
        invalid_counts = {
            task: len(values)
            for task, values in actual_by_task.items()
            if len(values) != int(expected_per_task)
        }
        if invalid_counts:
            raise ValueError(
                f"Episode split manifest is not {expected_per_task}-per-task for {split_name}: "
                f"{invalid_counts}"
            )
        by_task_key = f"{split_name}_by_task"
        if by_task_key in manifest:
            declared_by_task = {
                str(task): sorted(int(value) for value in values)
                for task, values in manifest[by_task_key].items()
            }
            if declared_by_task != actual_by_task:
                raise ValueError(
                    f"Episode split manifest {by_task_key} does not match {split_name}_episode_indices"
                )
        elif split_name == "val":
            raise ValueError("Episode split manifest requires `val_by_task`")

    return {
        "manifest": manifest,
        "train": split_indices["train"],
        "val": split_indices["val"],
        "episode_to_task": episode_to_task,
    }

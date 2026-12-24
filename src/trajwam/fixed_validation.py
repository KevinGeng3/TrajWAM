"""Deterministic validation panels for DOMINO Joint training.

The regular trainer evaluation performs a randomly selected, decoded rollout.
This module instead builds a persistent panel from cheap dataset metadata and
evaluates denoising losses with candidate-independent random seeds.  It is kept
independent from the trainer so it can also be used by rung evaluators.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate


STAGE_SPLIT_TASKS = (
    "adjust_bottle",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "move_can_pot",
    "move_playingcard_away",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_skillet",
    "place_can_basket",
    "place_object_basket",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
)

ALWAYS_MASK_TASKS = (
    "beat_block_hammer",
    "click_alarmclock",
    "click_bell",
    "move_pillbottle_pad",
    "move_stapler_pad",
    "place_bread_basket",
    "place_container_plate",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "stamp_seal",
)

DOMINO_TASKS = tuple(sorted((*STAGE_SPLIT_TASKS, *ALWAYS_MASK_TASKS)))
_STAGE_SPLIT_SET = frozenset(STAGE_SPLIT_TASKS)


def _stable_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    # Keep seeds in the range accepted by Python, NumPy, CPU and CUDA RNGs.
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)


def _python_scalar(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"Expected scalar tensor metadata, got shape {tuple(value.shape)}")
        return value.detach().cpu().item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _optional_int(value: Any) -> Optional[int]:
    value = _python_scalar(value)
    return None if value is None else int(value)


def _control_enabled(record: Mapping[str, Any]) -> bool:
    for key in ("window_control_enabled", "trajectory_control_enabled", "control_enabled"):
        if key in record:
            return bool(_python_scalar(record[key]))

    phase = str(record.get("window_phase", record.get("trajectory_control_phase", ""))).lower()
    if phase in {"post_handoff", "post", "control_off", "off"}:
        return False
    if phase in {"pre_handoff", "cross_handoff", "pre", "cross", "always_mask", "control_on", "on"}:
        return True

    gate = record.get("trajectory_control_gate")
    if gate is not None:
        gate_tensor = torch.as_tensor(gate).float()
        if bool((gate_tensor == 0).all().item()):
            return False
        if bool((gate_tensor == 1).all().item()):
            return True
        raise ValueError("A handoff_window validation record has a mixed trajectory-control gate.")
    raise KeyError("Validation metadata has no control phase or trajectory-control gate.")


@dataclass(frozen=True)
class PanelEntry:
    dataset_index: int
    task: str
    episode_index: int
    frame_index: int
    phase_class: str
    window_phase: str
    control_enabled: bool
    noise_seed: int
    source_dataset_index: int = 0
    handoff_frame: Optional[int] = None

    @classmethod
    def from_record(cls, record: Mapping[str, Any], *, noise_seed: int) -> "PanelEntry":
        task = str(record.get("domino_task", record.get("task", ""))).strip()
        if not task:
            raise ValueError("Validation metadata is missing `domino_task`.")
        dataset_index = record.get("sample_index", record.get("index"))
        if dataset_index is None:
            raise KeyError("Validation metadata is missing `sample_index`.")
        phase_class = str(
            record.get("phase_class", "stage_split" if task in _STAGE_SPLIT_SET else "always_mask")
        ).strip()
        window_phase = str(
            record.get(
                "window_phase",
                record.get("trajectory_control_phase", "unknown"),
            )
        ).strip()
        return cls(
            dataset_index=int(_python_scalar(dataset_index)),
            task=task,
            episode_index=int(_python_scalar(record["episode_index"])),
            frame_index=int(_python_scalar(record["frame_index"])),
            phase_class=phase_class,
            window_phase=window_phase,
            control_enabled=_control_enabled(record),
            noise_seed=int(noise_seed),
            source_dataset_index=int(_python_scalar(record.get("dataset_index", 0))),
            handoff_frame=_optional_int(record.get("handoff_frame")),
        )


@dataclass(frozen=True)
class FixedValidationPanel:
    entries: tuple[PanelEntry, ...]
    selection_seed: int
    noise_seed: int
    windows_per_task: int
    schema_version: int = 1

    @property
    def tasks(self) -> tuple[str, ...]:
        return tuple(sorted({entry.task for entry in self.entries}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "selection_seed": self.selection_seed,
            "noise_seed": self.noise_seed,
            "windows_per_task": self.windows_per_task,
            "task_count": len(self.tasks),
            "entry_count": len(self.entries),
            "entries": [asdict(entry) for entry in self.entries],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> "FixedValidationPanel":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if int(payload.get("schema_version", -1)) != 1:
            raise ValueError(f"Unsupported fixed-validation panel schema: {payload.get('schema_version')}")
        panel = cls(
            entries=tuple(PanelEntry(**entry) for entry in payload["entries"]),
            selection_seed=int(payload["selection_seed"]),
            noise_seed=int(payload["noise_seed"]),
            windows_per_task=int(payload["windows_per_task"]),
        )
        panel.validate()
        return panel

    def validate(self, expected_tasks: Optional[Iterable[str]] = None) -> None:
        by_task: dict[str, list[PanelEntry]] = defaultdict(list)
        seen_indices: set[int] = set()
        for entry in self.entries:
            if entry.dataset_index in seen_indices:
                raise ValueError(f"Duplicate validation dataset index: {entry.dataset_index}")
            seen_indices.add(entry.dataset_index)
            by_task[entry.task].append(entry)
        if expected_tasks is not None:
            expected = set(expected_tasks)
            actual = set(by_task)
            if actual != expected:
                raise ValueError(
                    f"Validation panel task mismatch: missing={sorted(expected - actual)}, "
                    f"extra={sorted(actual - expected)}"
                )
        wrong_counts = {
            task: len(entries)
            for task, entries in by_task.items()
            if len(entries) != self.windows_per_task
        }
        if wrong_counts:
            raise ValueError(f"Validation panel has wrong per-task counts: {wrong_counts}")


def _record_order_key(record: Mapping[str, Any], *, seed: int, salt: str) -> tuple[int, int]:
    sample_index = int(_python_scalar(record.get("sample_index", record.get("index", -1))))
    episode_index = int(_python_scalar(record.get("episode_index", -1)))
    frame_index = int(_python_scalar(record.get("frame_index", -1)))
    return (_stable_seed(seed, salt, sample_index, episode_index, frame_index), sample_index)


def _diverse_order(
    records: Sequence[Mapping[str, Any]], *, seed: int, salt: str
) -> list[Mapping[str, Any]]:
    """Order records deterministically while spreading picks across episodes."""
    by_episode: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_episode[int(_python_scalar(record["episode_index"]))].append(record)
    for episode, values in by_episode.items():
        values.sort(key=lambda row: _record_order_key(row, seed=seed, salt=f"{salt}:{episode}"))
    episode_order = sorted(by_episode, key=lambda episode: _stable_seed(seed, salt, episode))
    ordered: list[Mapping[str, Any]] = []
    cursor = 0
    while len(ordered) < len(records):
        for episode in episode_order:
            values = by_episode[episode]
            if cursor < len(values):
                ordered.append(values[cursor])
        cursor += 1
    return ordered


def _select_balanced(
    records: Sequence[Mapping[str, Any]], *, count: int, seed: int, task: str
) -> list[Mapping[str, Any]]:
    enabled = _diverse_order(
        [record for record in records if _control_enabled(record)],
        seed=seed,
        salt=f"{task}:on",
    )
    disabled = _diverse_order(
        [record for record in records if not _control_enabled(record)],
        seed=seed,
        salt=f"{task}:off",
    )
    target_on = count // 2
    target_off = count - target_on
    chosen = enabled[:target_on] + disabled[:target_off]
    chosen_ids = {int(_python_scalar(row["sample_index"])) for row in chosen}
    remaining = [
        row
        for row in (*enabled[target_on:], *disabled[target_off:])
        if int(_python_scalar(row["sample_index"])) not in chosen_ids
    ]
    remaining.sort(key=lambda row: _record_order_key(row, seed=seed, salt=f"{task}:fill"))
    return (chosen + remaining)[:count]


def select_fixed_validation_panel(
    records: Iterable[Mapping[str, Any]],
    *,
    windows_per_task: int = 8,
    selection_seed: int = 42,
    noise_seed: int = 42000,
    expected_tasks: Optional[Iterable[str]] = None,
    exclude_padded: bool = True,
) -> FixedValidationPanel:
    if windows_per_task <= 0:
        raise ValueError(f"`windows_per_task` must be positive, got {windows_per_task}.")
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if exclude_padded and bool(_python_scalar(record.get("window_is_padded", False))):
            continue
        task = str(record.get("domino_task", record.get("task", ""))).strip()
        if not task:
            raise ValueError("Validation metadata is missing `domino_task`.")
        grouped[task].append(record)

    tasks = sorted(set(expected_tasks) if expected_tasks is not None else grouped)
    selected: list[Mapping[str, Any]] = []
    for task in tasks:
        candidates = grouped.get(task, [])
        if len(candidates) < windows_per_task:
            raise ValueError(
                f"Task {task!r} has only {len(candidates)} usable windows; "
                f"need {windows_per_task}."
            )
        if task in _STAGE_SPLIT_SET:
            chosen = _select_balanced(
                candidates,
                count=windows_per_task,
                seed=selection_seed,
                task=task,
            )
        else:
            chosen = _diverse_order(
                candidates,
                seed=selection_seed,
                salt=f"{task}:uniform",
            )[:windows_per_task]
        if len(chosen) != windows_per_task:
            raise ValueError(f"Could not select {windows_per_task} windows for task={task}.")
        selected.extend(chosen)

    entries = []
    for record in selected:
        task = str(record.get("domino_task", record.get("task", ""))).strip()
        sample_index = int(_python_scalar(record["sample_index"]))
        entry_seed = _stable_seed(noise_seed, task, sample_index)
        entries.append(PanelEntry.from_record(record, noise_seed=entry_seed))
    entries.sort(key=lambda entry: (entry.task, not entry.control_enabled, entry.dataset_index))
    panel = FixedValidationPanel(
        entries=tuple(entries),
        selection_seed=int(selection_seed),
        noise_seed=int(noise_seed),
        windows_per_task=int(windows_per_task),
    )
    panel.validate(expected_tasks=tasks)
    return panel


def collect_window_metadata(dataset: Any) -> Iterator[dict[str, Any]]:
    """Yield cheap metadata records and mark windows that would use padding."""
    getter = getattr(dataset, "get_window_metadata", None)
    if getter is None:
        raise TypeError(
            "Dataset must expose `get_window_metadata(index)`; scanning decoded samples is intentionally disabled."
        )
    base = getattr(dataset, "lerobot_dataset", None)
    starts = getattr(base, "episode_data_index", {}).get("from") if base is not None else None
    ends = getattr(base, "episode_data_index", {}).get("to") if base is not None else None
    for index in range(len(dataset)):
        record = dict(getter(index))
        record.setdefault("sample_index", index)
        if starts is not None and ends is not None:
            position = int(torch.searchsorted(ends, torch.tensor(index), right=True).item())
            episode_length = int((ends[position] - starts[position]).item())
            record["episode_length"] = episode_length
            frame_indices = [int(value) for value in record.get("video_frame_indices", [])]
            if frame_indices:
                record["window_is_padded"] = max(frame_indices) >= episode_length
        yield record


@contextmanager
def preserve_rng_state(seed: Optional[int] = None) -> Iterator[None]:
    """Optionally seed all RNGs and restore their exact incoming states."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
    try:
        if seed is not None:
            seed = int(seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.manual_seed_all(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def partition_panel_by_task(
    panel: FixedValidationPanel, *, rank: int, world_size: int
) -> tuple[PanelEntry, ...]:
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError(f"Invalid distributed partition rank={rank}, world_size={world_size}.")
    owned_tasks = {task for index, task in enumerate(panel.tasks) if index % world_size == rank}
    return tuple(entry for entry in panel.entries if entry.task in owned_tasks)


def _move_to_device(value: Any, device: torch.device | str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def collate_model_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty validation sample list.")
    common_keys = set.intersection(*(set(sample) for sample in samples))
    collatable = {
        key: [sample[key] for sample in samples]
        for key in common_keys
        if all(sample[key] is not None for sample in samples)
    }
    return {key: default_collate(values) for key, values in collatable.items()}


def _module_training_state(model: torch.nn.Module) -> dict[torch.nn.Module, bool]:
    return {module: bool(module.training) for module in model.modules()}


def _restore_module_training_state(states: Mapping[torch.nn.Module, bool]) -> None:
    # Assign directly so restoring a parent does not overwrite the saved child state.
    for module, training in states.items():
        module.training = training


def _local_rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _merge_local_results(local_result: dict[str, Any]) -> dict[str, Any]:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return local_result
    gathered: list[Optional[dict[str, Any]]] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, local_result)
    merged_tasks: dict[str, Any] = {}
    for payload in gathered:
        if payload is None:
            continue
        for task, metrics in payload["tasks"].items():
            if task in merged_tasks:
                raise RuntimeError(f"Fixed validation task {task!r} was evaluated on multiple ranks.")
            merged_tasks[task] = metrics
    return {"tasks": merged_tasks}


def _finalize_metrics(tasks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if not tasks:
        raise ValueError("Fixed validation produced no task metrics.")
    loss_names = ("loss_total", "loss_action", "loss_video")
    metrics: dict[str, Any] = {
        "task_count": len(tasks),
        "sample_count": sum(int(row["count"]) for row in tasks.values()),
    }
    for name in loss_names:
        present = [float(row[name]) for row in tasks.values() if name in row]
        if present:
            metrics[f"task_macro_{name}"] = float(sum(present) / len(present))
    # Stable aliases used by the sweep's candidate-selection script.
    if "task_macro_loss_action" in metrics:
        metrics["task_macro_action_loss"] = metrics["task_macro_loss_action"]
    if "task_macro_loss_video" in metrics:
        metrics["task_macro_video_loss"] = metrics["task_macro_loss_video"]
    for phase_name in ("control_on", "control_off"):
        phase_rows = [row["phases"][phase_name] for row in tasks.values() if phase_name in row["phases"]]
        metrics[f"{phase_name}_task_count"] = len(phase_rows)
        metrics[f"{phase_name}_sample_count"] = sum(int(row["count"]) for row in phase_rows)
        for name in loss_names:
            present = [float(row[name]) for row in phase_rows if name in row]
            if present:
                metrics[f"{phase_name}_task_macro_{name}"] = float(sum(present) / len(present))
    return metrics


@torch.no_grad()
def evaluate_fixed_denoising_panel(
    model: torch.nn.Module,
    dataset: Any,
    panel: FixedValidationPanel,
    *,
    device: torch.device | str,
    autocast_context: Optional[Callable[[], Any]] = None,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
) -> dict[str, Any]:
    """Evaluate fixed denoising losses, grouped by task and control phase.

    Each task/phase subset gets its own deterministic seed.  Consequently the
    sampled diffusion noise and timesteps are identical across candidates and
    repeated calls.  The function restores both global RNG and every module's
    incoming train/eval state.
    """
    if rank is None or world_size is None:
        rank, world_size = _local_rank_world()
    entries = partition_panel_by_task(panel, rank=int(rank), world_size=int(world_size))
    by_task_phase: dict[str, dict[str, list[PanelEntry]]] = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        phase = "control_on" if entry.control_enabled else "control_off"
        by_task_phase[entry.task][phase].append(entry)

    module_states = _module_training_state(model)
    local_tasks: dict[str, Any] = {}
    context_factory = autocast_context or nullcontext
    try:
        model.eval()
        with preserve_rng_state():
            for task in sorted(by_task_phase):
                phase_results: dict[str, Any] = {}
                for phase in sorted(by_task_phase[task]):
                    phase_entries = by_task_phase[task][phase]
                    samples = [dataset[entry.dataset_index] for entry in phase_entries]
                    sample = _move_to_device(collate_model_samples(samples), device)
                    batch_seed = _stable_seed(
                        panel.noise_seed,
                        task,
                        phase,
                        *(entry.noise_seed for entry in phase_entries),
                    )
                    with preserve_rng_state(batch_seed), context_factory():
                        loss, loss_dict = model.training_loss(sample)
                    phase_result = {
                        "count": len(phase_entries),
                        "loss_total": float(loss.detach().float().item()),
                        "dataset_indices": [entry.dataset_index for entry in phase_entries],
                        "seed": batch_seed,
                    }
                    for name in ("loss_action", "loss_video"):
                        if name in loss_dict:
                            phase_result[name] = float(loss_dict[name])
                    phase_results[phase] = phase_result

                count = sum(int(row["count"]) for row in phase_results.values())
                task_result: dict[str, Any] = {"count": count, "phases": phase_results}
                for name in ("loss_total", "loss_action", "loss_video"):
                    values = [
                        (float(row[name]), int(row["count"]))
                        for row in phase_results.values()
                        if name in row
                    ]
                    if values:
                        task_result[name] = sum(value * weight for value, weight in values) / sum(
                            weight for _, weight in values
                        )
                local_tasks[task] = task_result
    finally:
        _restore_module_training_state(module_states)

    merged = _merge_local_results({"tasks": local_tasks})
    merged["metrics"] = _finalize_metrics(merged["tasks"])
    merged["panel"] = {
        "selection_seed": panel.selection_seed,
        "noise_seed": panel.noise_seed,
        "windows_per_task": panel.windows_per_task,
        "entry_count": len(panel.entries),
    }
    return merged


__all__ = [
    "ALWAYS_MASK_TASKS",
    "DOMINO_TASKS",
    "STAGE_SPLIT_TASKS",
    "FixedValidationPanel",
    "PanelEntry",
    "collect_window_metadata",
    "collate_model_samples",
    "evaluate_fixed_denoising_panel",
    "partition_panel_by_task",
    "preserve_rng_state",
    "select_fixed_validation_panel",
]

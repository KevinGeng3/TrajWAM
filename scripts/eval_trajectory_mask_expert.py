#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from trajwam.datasets.mask_trajectory_dataset import MaskTrajectoryDataset, find_mask_videos
from trajwam.models.trajectory import TrajectoryMaskExpert, dice_loss
from train_trajectory_mask_expert import DEFAULT_MASK_ROOT, resolve_device, split_indices


DEFAULT_RUN_DIR = Path("runs/domino_mask_predictor")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained pure mask-only TrajectoryMaskExpert.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--video-key", type=str, default="observation.images.cam_high")
    parser.add_argument(
        "--mask-glob",
        type=str,
        default=None,
        help="Glob under --mask-root for mask videos. Overrides --video-key.",
    )
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--num-viz", type=int, default=8)
    parser.add_argument(
        "--viz-per-task",
        type=int,
        default=0,
        help=(
            "Save this many visualization samples per DOMINO task. "
            "When >0, this overrides --num-viz sampling."
        ),
    )
    parser.add_argument(
        "--viz-sampling",
        choices=["first", "random"],
        default="random",
        help="How to pick samples for visualization from the selected split.",
    )
    parser.add_argument("--viz-fps", type=int, default=4)
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="Only run selected visualization samples instead of evaluating all selected samples.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache-videos", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--video-cache-size", type=int, default=None)
    parser.add_argument("--preload-videos", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    return parser.parse_args()


def load_run_config(run_dir: Path) -> dict[str, Any]:
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_run_split(run_dir: Path) -> dict[str, Any]:
    split_path = run_dir / "split.json"
    if not split_path.is_file():
        return {}
    return json.loads(split_path.read_text(encoding="utf-8"))


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    run_dir = resolve_run_dir(args.run_dir)
    for name in ("best.pt", "latest.pt"):
        checkpoint = run_dir / "checkpoints" / name
        if checkpoint.is_file():
            return checkpoint
    raise FileNotFoundError(f"No best.pt/latest.pt found under {run_dir / 'checkpoints'}")


def resolve_run_dir(run_dir: Path | None) -> Path:
    if run_dir is not None:
        resolved = run_dir.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Run dir not found: {resolved}")
        return resolved

    if (DEFAULT_RUN_DIR / "checkpoints").is_dir():
        return DEFAULT_RUN_DIR.resolve()

    candidates = [
        path
        for path in DEFAULT_RUN_DIR.glob("*")
        if path.is_dir() and (path / "checkpoints").is_dir()
    ]
    if not candidates:
        raise FileNotFoundError(
            "No --run-dir was provided and no default run was found under "
            f"{DEFAULT_RUN_DIR}"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime).resolve()


def build_dataset(args: argparse.Namespace, run_config: dict[str, Any], ckpt_config: dict[str, Any]) -> MaskTrajectoryDataset:
    mask_root = args.mask_root
    if mask_root is None:
        mask_root = Path(str(run_config.get("mask_root", DEFAULT_MASK_ROOT)))
    mask_root = mask_root.expanduser().resolve()
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Mask root not found: {mask_root}")

    image_size = ckpt_config.get("image_size", run_config.get("image_size", [120, 160]))
    image_size = tuple(int(v) for v in image_size)
    history_len = int(ckpt_config.get("history_len", run_config.get("history_len", 4)))
    future_len = int(ckpt_config.get("future_len", run_config.get("future_len", 8)))
    frame_stride = int(ckpt_config.get("frame_stride", run_config.get("frame_stride", 4)))
    sample_stride = int(ckpt_config.get("sample_stride", run_config.get("sample_stride", 1)))
    mask_threshold = float(ckpt_config.get("mask_threshold", run_config.get("mask_threshold", 0.5)))

    mask_glob = args.mask_glob
    if mask_glob is None:
        mask_glob = ckpt_config.get("mask_glob", run_config.get("mask_glob"))
    video_key = args.video_key
    if video_key == "observation.images.cam_high":
        video_key = str(ckpt_config.get("video_key", run_config.get("video_key", video_key)))

    video_paths = find_mask_videos(
        mask_root, video_key=video_key, mask_glob=mask_glob,
        domino_release=run_config.get("domino_release", False),
    )
    if not video_paths:
        raise FileNotFoundError(f"No mask mp4 files found under {mask_root}")

    print(
        "dataset: "
        f"root={mask_root}, glob={mask_glob!r}, video_key={video_key!r}, "
        f"videos={len(video_paths)}, preload={bool(args.preload_videos)}"
    )

    return MaskTrajectoryDataset(
        video_paths,
        history_len=history_len,
        future_len=future_len,
        frame_stride=frame_stride,
        sample_stride=sample_stride,
        image_size=image_size,
        threshold=mask_threshold,
        cache_videos=bool(args.cache_videos),
        video_cache_size=args.video_cache_size,
        preload_videos=bool(args.preload_videos),
    )


def infer_task_name(video_path: Path, mask_root: Path | None) -> str:
    path = Path(video_path)
    if mask_root is not None:
        try:
            return path.resolve().relative_to(mask_root.resolve()).parts[0]
        except (ValueError, IndexError):
            pass
    parts = path.parts
    if "aloha-agilex_clean_level1" in parts:
        idx = parts.index("aloha-agilex_clean_level1")
        if idx > 0:
            return parts[idx - 1]
    return path.parent.name


def select_viz_indices_per_task(
    dataset: MaskTrajectoryDataset,
    indices: list[int],
    *,
    per_task: int,
    seed: int,
    mask_root: Path | None,
) -> tuple[set[int], dict[str, list[int]]]:
    by_task: dict[str, list[int]] = {}
    for sample_idx in indices:
        window = dataset.windows[sample_idx]
        video_path = dataset.video_infos[int(window.video_index)].path
        task_name = infer_task_name(video_path, mask_root)
        by_task.setdefault(task_name, []).append(sample_idx)

    rng = random.Random(seed)
    selected: set[int] = set()
    selected_by_task: dict[str, list[int]] = {}
    for task_name in sorted(by_task):
        candidates = by_task[task_name]
        take = min(int(per_task), len(candidates))
        task_selected = rng.sample(candidates, k=take)
        selected.update(task_selected)
        selected_by_task[task_name] = task_selected
    return selected, selected_by_task


def select_indices(
    dataset: MaskTrajectoryDataset,
    args: argparse.Namespace,
    run_config: dict[str, Any],
    run_split: dict[str, Any],
) -> list[int]:
    if run_split.get("split_type") == "video":
        target_videos = None
        if args.split == "train":
            target_videos = set(str(path) for path in run_split.get("train_videos", []))
        elif args.split == "val":
            target_videos = set(str(path) for path in run_split.get("val_videos", []))
        if target_videos is None:
            return list(range(len(dataset)))
        return [
            sample_idx
            for sample_idx, window in enumerate(dataset.windows)
            if str(dataset.video_infos[int(window.video_index)].path) in target_videos
        ]

    seed = int(args.seed if args.seed is not None else run_config.get("seed", 42))
    val_ratio = float(run_config.get("val_ratio", 0.1))
    train_indices, val_indices = split_indices(len(dataset), val_ratio, seed)
    if args.split == "train":
        return train_indices
    if args.split == "val":
        return val_indices
    return list(range(len(dataset)))


def compute_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float) -> dict[str, float]:
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float()).item()
    dloss = float(dice_loss(logits.float(), target.float()).item())
    pred = logits.sigmoid() >= float(threshold)
    target_bool = target >= 0.5
    dims = tuple(range(1, pred.ndim))
    intersection = (pred & target_bool).sum(dim=dims).float()
    pred_sum = pred.sum(dim=dims).float()
    target_sum = target_bool.sum(dim=dims).float()
    union = pred_sum + target_sum - intersection
    iou = ((intersection + 1e-6) / (union + 1e-6)).mean().item()
    dice = ((2.0 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)).mean().item()
    return {"bce": bce, "dice_loss": dloss, "iou": float(iou), "dice": float(dice)}


def mask_to_rgb(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    out[mask > 0] = color
    return out


def label_frame(frame: np.ndarray, text: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 96, 18), fill=(0, 0, 0))
    draw.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(image)


def pad_to_macroblock(frame: np.ndarray, block_size: int = 16) -> np.ndarray:
    h, w = frame.shape[:2]
    pad_h = (-h) % block_size
    pad_w = (-w) % block_size
    if pad_h == 0 and pad_w == 0:
        return frame
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")


def save_visualization(
    path: Path,
    *,
    history: torch.Tensor,
    target: torch.Tensor,
    logits: torch.Tensor,
    threshold: float,
    fps: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    history_np = history.detach().cpu().numpy()[:, 0]
    target_np = target.detach().cpu().numpy()[:, 0]
    pred_np = (logits.detach().sigmoid().cpu().numpy()[:, 0] >= threshold).astype(np.uint8)

    frames = []
    for i, mask in enumerate(history_np):
        panel = mask_to_rgb((mask >= 0.5).astype(np.uint8), (255, 255, 255))
        blank = np.zeros_like(panel)
        frame = np.concatenate(
            [
                label_frame(panel, f"history {i}"),
                label_frame(blank, "pred"),
                label_frame(blank, "target"),
            ],
            axis=1,
        )
        frames.append(pad_to_macroblock(frame))
    for i in range(target_np.shape[0]):
        pred_panel = mask_to_rgb(pred_np[i], (0, 255, 0))
        target_panel = mask_to_rgb((target_np[i] >= 0.5).astype(np.uint8), (255, 255, 255))
        overlay = np.maximum(target_panel, pred_panel)
        panel = np.concatenate(
            [
                label_frame(pred_panel, f"pred {i}"),
                label_frame(target_panel, f"target {i}"),
                label_frame(overlay, f"overlay {i}"),
            ],
            axis=1,
        )
        frames.append(pad_to_macroblock(panel))

    writer = imageio.get_writer(
        str(path),
        fps=max(int(fps), 1),
        codec="libx264",
        format="FFMPEG",
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def main() -> int:
    args = parse_args()
    args.run_dir = resolve_run_dir(args.run_dir)
    checkpoint = resolve_checkpoint(args)
    payload = torch.load(checkpoint, map_location="cpu")
    ckpt_config = payload.get("config", {})
    run_config = load_run_config(args.run_dir)
    run_split = load_run_split(args.run_dir)

    dataset = build_dataset(args, run_config, ckpt_config)
    indices = select_indices(dataset, args, run_config, run_split)
    if not indices:
        raise ValueError(f"No samples selected for split={args.split!r}.")

    eval_indices = list(indices)
    if args.max_batches is not None:
        max_eval_samples = max(int(args.max_batches), 0) * int(args.batch_size)
        eval_indices = eval_indices[:max_eval_samples]
    viz_indices: set[int] = set()
    viz_indices_by_task: dict[str, list[int]] = {}
    seed = int(args.seed if args.seed is not None else run_config.get("seed", 42))
    mask_root_for_task = Path(str(run_config.get("mask_root", ckpt_config.get("mask_root", ""))))
    if args.viz_per_task > 0:
        viz_indices, viz_indices_by_task = select_viz_indices_per_task(
            dataset,
            list(indices),
            per_task=int(args.viz_per_task),
            seed=seed,
            mask_root=mask_root_for_task if str(mask_root_for_task) else None,
        )
        args.num_viz = len(viz_indices)
    elif args.num_viz > 0:
        if args.viz_sampling == "random":
            rng = random.Random(seed)
            viz_indices = set(rng.sample(eval_indices, k=min(args.num_viz, len(eval_indices))))
        else:
            viz_indices = set(eval_indices[: args.num_viz])

    loader_kwargs = {}
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)

    loader_indices = sorted(viz_indices) if args.viz_only and viz_indices else indices
    loader = DataLoader(
        Subset(dataset, loader_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        **loader_kwargs,
    )

    device = resolve_device(args.device)
    model = TrajectoryMaskExpert(
        history_len=int(ckpt_config["history_len"]),
        future_len=int(ckpt_config["future_len"]),
        base_channels=int(ckpt_config["base_channels"]),
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()

    print(f"checkpoint: {checkpoint}")
    print(f"split: {args.split}, samples: {len(indices)}, device: {device}")
    if args.viz_only:
        print(f"viz only samples: {len(loader_indices)}")
    if args.max_batches is not None:
        print(f"limited eval samples: {len(eval_indices)}")
    if args.viz_per_task > 0:
        print(
            f"viz per task: {args.viz_per_task}, "
            f"tasks={len(viz_indices_by_task)}, samples={len(viz_indices)}"
        )
    print(f"checkpoint metrics: {json.dumps(payload.get('metrics', {}), ensure_ascii=False, sort_keys=True)}")

    totals = {"bce": 0.0, "dice_loss": 0.0, "iou": 0.0, "dice": 0.0}
    count = 0
    viz_saved = 0
    viz_dir = args.run_dir / "eval_viz" / checkpoint.stem

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="eval")):
            if args.max_batches is not None and batch_idx >= int(args.max_batches):
                break
            history = batch["history_masks"].to(device=device, dtype=torch.float32)
            target = batch["future_masks"].to(device=device, dtype=torch.float32)
            logits = model(history)
            metrics = compute_metrics(logits, target, threshold=args.threshold)
            batch_size = int(history.shape[0])
            for key, value in metrics.items():
                totals[key] += value * batch_size
            count += batch_size

            batch_indices = batch.get("dataset_index")
            if batch_indices is None:
                batch_indices = torch.arange(batch_size)
            for sample_in_batch in range(batch_size):
                if viz_saved >= args.num_viz:
                    break
                dataset_index = int(batch_indices[sample_in_batch])
                if dataset_index not in viz_indices:
                    continue
                window = dataset.windows[dataset_index]
                video_path = dataset.video_infos[int(window.video_index)].path
                task_name = infer_task_name(video_path, mask_root_for_task)
                save_visualization(
                    viz_dir / task_name / f"sample_{viz_saved:04d}_idx_{dataset_index:06d}.mp4",
                    history=history[sample_in_batch],
                    target=target[sample_in_batch],
                    logits=logits[sample_in_batch],
                    threshold=args.threshold,
                    fps=args.viz_fps,
                )
                viz_saved += 1

    if count == 0:
        raise RuntimeError("No evaluation batches were processed.")

    metrics = {key: value / count for key, value in totals.items()}
    metrics.update(
        {
            "checkpoint": str(checkpoint),
            "split": args.split,
            "samples": count,
            "threshold": float(args.threshold),
            "viz_dir": str(viz_dir),
        }
    )
    max_batches_suffix = (
        "" if args.max_batches is None else f"_max_batches_{int(args.max_batches)}"
    )
    metrics_path = args.run_dir / f"eval_{checkpoint.stem}_{args.split}{max_batches_suffix}.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"wrote metrics: {metrics_path}")
    if args.num_viz > 0:
        if viz_saved > 0:
            print(f"wrote visualizations: {viz_dir} ({viz_saved})")
        else:
            print(f"wrote visualizations: none; no selected viz samples were visited")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

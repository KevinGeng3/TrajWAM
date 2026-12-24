#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from trajwam.datasets.mask_trajectory_dataset import MaskTrajectoryDataset, find_mask_videos
from trajwam.models.trajectory import TrajectoryMaskExpert, dice_loss


DEFAULT_MASK_ROOT = Path("datasets/domino/mask")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a pure mask-only TrajectoryMaskExpert.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT)
    parser.add_argument(
        "--domino-release", action="store_true",
        help="Restore the original DOMINO video order from ../meta/episodes.jsonl before splitting.",
    )
    parser.add_argument("--video-key", type=str, default="observation.images.cam_high")
    parser.add_argument(
        "--mask-glob",
        type=str,
        default=None,
        help=(
            "Glob under --mask-root for mask videos. Overrides --video-key. "
            "For raw DOMINO dataset use '*/aloha-agilex_clean_level1/mask/episode*.mp4'."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/domino_mask_predictor"))
    parser.add_argument("--history-len", type=int, default=4)
    parser.add_argument("--future-len", type=int, default=8)
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=4,
        help="Temporal stride between masks inside each sample. 4 matches FastWAM's RoboTwin video sampling.",
    )
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--image-size", type=int, nargs=2, default=(120, 160), metavar=("H", "W"))
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--cache-videos", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--video-cache-size",
        type=int,
        default=None,
        help="LRU decoded-video cache size per DataLoader worker. Only used with --cache-videos.",
    )
    parser.add_argument(
        "--preload-videos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Decode all mask videos once into CPU memory before training. "
            "This avoids repeated mp4 decode and is usually faster for this small binary-mask dataset."
        ),
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep DataLoader workers alive across epochs so per-worker video caches are not dropped.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=4,
        help="Number of batches prefetched per DataLoader worker when num_workers > 0.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument(
        "--val-max-batches",
        type=int,
        default=None,
        help="Limit validation batches. Useful for quick smoke tests.",
    )
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb-project", type=str, default="motionwam-mask-expert")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return device


def split_indices(length: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    if length < 2:
        return list(range(length)), []
    val_ratio = min(max(float(val_ratio), 0.0), 0.9)
    indices = list(range(length))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = int(round(length * val_ratio))
    val_size = min(max(val_size, 1 if val_ratio > 0 else 0), length - 1)
    return indices[val_size:], indices[:val_size]


def split_video_indices(length: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    return split_indices(length, val_ratio, seed)


def dataset_indices_for_video_indices(dataset: MaskTrajectoryDataset, video_indices: set[int]) -> list[int]:
    return [
        sample_idx
        for sample_idx, window in enumerate(dataset.windows)
        if int(window.video_index) in video_indices
    ]


def write_split_file(
    path: Path,
    *,
    dataset: MaskTrajectoryDataset,
    train_video_indices: list[int],
    val_video_indices: list[int],
    train_indices: list[int],
    val_indices: list[int],
    args: argparse.Namespace,
) -> None:
    payload = {
        "split_type": "video",
        "seed": int(args.seed),
        "val_ratio": float(args.val_ratio),
        "mask_root": str(args.mask_root),
        "mask_glob": args.mask_glob,
        "video_key": args.video_key,
        "train_video_indices": train_video_indices,
        "val_video_indices": val_video_indices,
        "train_videos": [str(dataset.video_infos[idx].path) for idx in train_video_indices],
        "val_videos": [str(dataset.video_infos[idx].path) for idx in val_video_indices],
        "train_window_count": len(train_indices),
        "val_window_count": len(val_indices),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def batch_to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    history = batch["history_masks"].to(device=device, dtype=torch.float32, non_blocking=True)
    future = batch["future_masks"].to(device=device, dtype=torch.float32, non_blocking=True)
    return history, future


def mask_metrics(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = logits.sigmoid() >= 0.5
    target_bool = target >= 0.5
    dims = tuple(range(1, pred.ndim))
    intersection = (pred & target_bool).sum(dim=dims).float()
    pred_sum = pred.sum(dim=dims).float()
    target_sum = target_bool.sum(dim=dims).float()
    union = pred_sum + target_sum - intersection
    iou = ((intersection + 1e-6) / (union + 1e-6)).mean().item()
    dice = ((2.0 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)).mean().item()
    return {"iou": float(iou), "dice": float(dice)}


def compute_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    bce_weight: float,
    dice_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float())
    dloss = dice_loss(logits.float(), target.float())
    loss = float(bce_weight) * bce + float(dice_weight) * dloss
    return loss, {
        "loss": float(loss.detach().item()),
        "bce": float(bce.detach().item()),
        "dice_loss": float(dloss.detach().item()),
    }


def init_wandb(args: argparse.Namespace, dataset: MaskTrajectoryDataset) -> Any | None:
    if not args.wandb or args.dry_run:
        return None
    try:
        import wandb
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "wandb logging was requested but wandb is not installed. "
            "Install wandb or run with --no-wandb."
        ) from exc

    config = vars(args).copy()
    config.update(
        {
            "num_mask_videos": len(dataset.video_infos),
            "num_windows": len(dataset),
        }
    )
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        mode=args.wandb_mode,
        config=config,
    )


def wandb_log(run: Any | None, data: dict[str, float | int], *, step: int) -> None:
    if run is not None:
        run.log(data, step=step)


@torch.no_grad()
def evaluate(
    model: TrajectoryMaskExpert,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float]:
    if loader is None:
        return {}
    model.eval()
    totals = {"loss": 0.0, "bce": 0.0, "dice_loss": 0.0, "iou": 0.0, "dice": 0.0}
    count = 0
    for batch_idx, batch in enumerate(loader):
        if args.val_max_batches is not None and batch_idx >= int(args.val_max_batches):
            break
        history, target = batch_to_device(batch, device)
        logits = model(history)
        loss, loss_parts = compute_loss(
            logits,
            target,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
        )
        metrics = mask_metrics(logits, target)
        batch_size = int(history.shape[0])
        for key in ("loss", "bce", "dice_loss"):
            totals[key] += loss_parts[key] * batch_size
        for key in ("iou", "dice"):
            totals[key] += metrics[key] * batch_size
        count += batch_size
    if count == 0:
        return {}
    return {f"val_{key}": value / count for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    *,
    model: TrajectoryMaskExpert,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    step: int,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "epoch": int(epoch),
        "metrics": metrics,
        "config": {
            "history_len": int(args.history_len),
            "future_len": int(args.future_len),
            "base_channels": int(args.base_channels),
            "image_size": list(args.image_size),
            "frame_stride": int(args.frame_stride),
            "sample_stride": int(args.sample_stride),
            "mask_threshold": float(args.mask_threshold),
            "mask_root": str(args.mask_root),
            "mask_glob": args.mask_glob,
            "video_key": args.video_key,
            "cache_videos": bool(args.cache_videos),
            "video_cache_size": args.video_cache_size,
        },
    }
    torch.save(payload, path)


def main() -> int:
    args = parse_args()
    args.mask_root = args.mask_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.dry_run and (args.output_dir / "config.json").exists():
        raise FileExistsError(f"Existing predictor run: {args.output_dir}. Choose a new PREDICTOR_RUN.")
    args.image_size = tuple(int(v) for v in args.image_size)
    if not args.mask_root.is_dir():
        raise FileNotFoundError(f"Mask root not found: {args.mask_root}")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive when provided.")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    video_paths = find_mask_videos(
        args.mask_root,
        video_key=args.video_key,
        mask_glob=args.mask_glob,
        domino_release=args.domino_release,
    )
    if not video_paths:
        raise FileNotFoundError(f"No mask mp4 files found under {args.mask_root}")
    print(f"Found {len(video_paths)} mask video(s).")

    dataset = MaskTrajectoryDataset(
        video_paths,
        history_len=args.history_len,
        future_len=args.future_len,
        frame_stride=args.frame_stride,
        sample_stride=args.sample_stride,
        image_size=args.image_size,
        threshold=args.mask_threshold,
        cache_videos=args.cache_videos,
        video_cache_size=args.video_cache_size,
        preload_videos=args.preload_videos,
    )
    train_video_indices, val_video_indices = split_video_indices(
        len(dataset.video_infos),
        args.val_ratio,
        args.seed,
    )
    train_video_index_set = set(train_video_indices)
    val_video_index_set = set(val_video_indices)
    train_indices = dataset_indices_for_video_indices(dataset, train_video_index_set)
    val_indices = dataset_indices_for_video_indices(dataset, val_video_index_set)
    print(
        "Dataset windows: "
        f"total={len(dataset)}, train={len(train_indices)}, val={len(val_indices)}, "
        f"videos={len(dataset.video_infos)}, train_videos={len(train_video_indices)}, "
        f"val_videos={len(val_video_indices)}, "
        f"history={args.history_len}, future={args.future_len}, "
        f"frame_stride={args.frame_stride}, image_size={args.image_size}"
    )
    if not train_indices:
        raise ValueError("No train windows selected. Check val ratio and dataset size.")

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices) if val_indices else None
    loader_kwargs = {}
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        loader_kwargs["prefetch_factor"] = int(args.prefetch_factor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            **loader_kwargs,
        )
        if val_dataset is not None
        else None
    )

    device = resolve_device(args.device)
    model = TrajectoryMaskExpert(
        history_len=args.history_len,
        future_len=args.future_len,
        base_channels=args.base_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"))

    first_batch = next(iter(train_loader))
    history, target = batch_to_device(first_batch, device)
    with torch.no_grad():
        logits = model(history)
    print(
        "First batch: "
        f"history={tuple(history.shape)}, target={tuple(target.shape)}, logits={tuple(logits.shape)}"
    )
    if logits.shape != target.shape:
        raise RuntimeError(f"Model output shape {tuple(logits.shape)} != target shape {tuple(target.shape)}")
    if args.dry_run:
        loss, parts = compute_loss(
            logits,
            target,
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
        )
        metrics = mask_metrics(logits, target)
        print(json.dumps({**parts, **metrics}, indent=2, sort_keys=True))
        return 0

    wandb_run = init_wandb(args, dataset)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    config_path.write_text(json.dumps(vars(args), ensure_ascii=False, indent=2, default=str) + "\n")
    write_split_file(
        args.output_dir / "split.json",
        dataset=dataset,
        train_video_indices=train_video_indices,
        val_video_indices=val_video_indices,
        train_indices=train_indices,
        val_indices=val_indices,
        args=args,
    )

    global_step = 0
    best_val = math.inf
    latest_metrics: dict[str, float] = {}
    for epoch in range(args.epochs):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            history, target = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(args.amp and device.type == "cuda")):
                logits = model(history)
                loss, parts = compute_loss(
                    logits,
                    target,
                    bce_weight=args.bce_weight,
                    dice_weight=args.dice_weight,
                )
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            if global_step % args.log_every == 0:
                metrics = mask_metrics(logits.detach(), target)
                latest_metrics = {**parts, **metrics}
                progress.set_postfix({k: f"{v:.4f}" for k, v in latest_metrics.items()})
                print(json.dumps({"step": global_step, "epoch": epoch, **latest_metrics}, sort_keys=True))
                wandb_log(
                    wandb_run,
                    {
                        "train/loss": latest_metrics["loss"],
                        "train/bce": latest_metrics["bce"],
                        "train/dice_loss": latest_metrics["dice_loss"],
                        "train/iou": latest_metrics["iou"],
                        "train/dice": latest_metrics["dice"],
                        "epoch": epoch,
                    },
                    step=global_step,
                )

            if global_step % args.save_every == 0:
                val_metrics = evaluate(model, val_loader, device, args) if val_loader is not None else {}
                latest_metrics = {**latest_metrics, **val_metrics}
                if val_metrics:
                    wandb_log(
                        wandb_run,
                        {
                            key.replace("val_", "val/"): value
                            for key, value in val_metrics.items()
                        },
                        step=global_step,
                    )
                save_checkpoint(
                    args.output_dir / "checkpoints" / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    args=args,
                    step=global_step,
                    epoch=epoch,
                    metrics=latest_metrics,
                )
                if val_metrics and val_metrics["val_loss"] < best_val:
                    best_val = val_metrics["val_loss"]
                    save_checkpoint(
                        args.output_dir / "checkpoints" / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        args=args,
                        step=global_step,
                        epoch=epoch,
                        metrics=latest_metrics,
                    )

            if args.max_steps is not None and global_step >= args.max_steps:
                break

        val_metrics = evaluate(model, val_loader, device, args) if val_loader is not None else {}
        latest_metrics = {**latest_metrics, **val_metrics}
        if val_metrics:
            wandb_log(
                wandb_run,
                {
                    key.replace("val_", "val/"): value
                    for key, value in val_metrics.items()
                },
                step=global_step,
            )
        save_checkpoint(
            args.output_dir / "checkpoints" / "latest.pt",
            model=model,
            optimizer=optimizer,
            args=args,
            step=global_step,
            epoch=epoch,
            metrics=latest_metrics,
        )
        if val_metrics and val_metrics["val_loss"] < best_val:
            best_val = val_metrics["val_loss"]
            save_checkpoint(
                args.output_dir / "checkpoints" / "best.pt",
                model=model,
                optimizer=optimizer,
                args=args,
                step=global_step,
                epoch=epoch,
                metrics=latest_metrics,
            )
        print(json.dumps({"epoch": epoch, "step": global_step, **latest_metrics}, sort_keys=True))

        if args.max_steps is not None and global_step >= args.max_steps:
            break

    if wandb_run is not None:
        wandb_run.finish()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

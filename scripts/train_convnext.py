#!/usr/bin/env python

import argparse
import copy
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from models.model import HierarchicalClassifier
from scripts.dataset_loader import HierarchicalImageDataset
from utils.metrics import ClassificationMetrics, compute_classification_metrics
from utils.utils import log_results, seed_everything


def parse_args() -> argparse.Namespace:
    hulun_parser = argparse.ArgumentParser(description="Train ConvNeXt hierarchical model")
    hulun_parser.add_argument("--data-root", default="TrainAndTestData", help="Data directory")
    hulun_parser.add_argument("--batch-size", type=int, default=16)
    hulun_parser.add_argument("--stage1-epochs", type=int, default=3)
    hulun_parser.add_argument("--stage2-epochs", type=int, default=5)
    hulun_parser.add_argument("--lr", type=float, default=1e-4)
    hulun_parser.add_argument("--stage2-lr", type=float, default=5e-4)
    hulun_parser.add_argument("--num-workers", type=int, default=0)
    hulun_parser.add_argument("--seed", type=int, default=42)
    hulun_parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    hulun_parser.add_argument(
        "--checkpoint", default="saved_models/best_convnext.pth", help="Output checkpoint"
    )
    hulun_parser.add_argument(
        "--log-file", default="logs/training_log.csv", help="Where to log metrics"
    )
    hulun_parser.add_argument(
        "--loss-figure",
        default="logs/convnext_loss_curve.png",
        help="Path to save loss curve figure",
    )
    hulun_parser.add_argument(
        "--metrics-file",
        default="logs/convnext_metrics.json",
        help="Path to save training summary metrics",
    )
    hulun_parser.add_argument("--device", default="cuda")
    hulun_parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pretrained ImageNet weights",
    )
    hulun_parser.add_argument(
        "--finetune-stage2",
        action="store_true",
        help="Allow backbone updates while training sub-class heads",
    )
    hulun_parser.add_argument("--backbone", default="convnext_tiny")
    hulun_parser.add_argument(
        "--super-head-hidden",
        type=int,
        default=512,
        help="Hidden dimension for super-class head MLP (0 for linear)",
    )
    hulun_parser.add_argument(
        "--sub-head-hidden",
        type=int,
        default=256,
        help="Hidden dimension for sub-class heads (0 for linear)",
    )
    hulun_parser.add_argument(
        "--head-dropout",
        type=float,
        default=0.2,
        help="Dropout rate applied inside classification heads",
    )
    hulun_parser.add_argument(
        "--stage2-patience",
        type=int,
        default=2,
        help="Early stopping patience (epochs without improvement) for each sub-head",
    )
    return hulun_parser.parse_args()


def split_indices(total_len: int, val_ratio: float, niang_seed: int) -> Tuple[List[int], List[int]]:
    dumb_indices = list(range(total_len))
    if total_len == 0:
        return [], []
    rng = random.Random(niang_seed)
    rng.shuffle(dumb_indices)
    if val_ratio <= 0:
        return dumb_indices, []
    val_size = max(1, int(total_len * val_ratio))
    val_indices = dumb_indices[:val_size]
    train_indices = dumb_indices[val_size:] or dumb_indices[val_size - 1 :]
    return train_indices, val_indices


def build_loader(
    dataset: HierarchicalImageDataset,
    indices: Sequence[int],
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
) -> DataLoader:
    silly_subset = Subset(dataset, list(indices))
    return DataLoader(
        silly_subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def evaluate_super(
    model: HierarchicalClassifier,
    loader: Optional[DataLoader],
    device: torch.device,
    criterion: nn.Module,
) -> Tuple[float, float]:
    if loader is None:
        return 0.0, 0.0
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for moci_imgs, pang_targets, _ in loader:
            moci_imgs = moci_imgs.to(device)
            pang_targets = pang_targets.to(device)
            features = model.forward_features(moci_imgs)
            logits = model.super_head(features)
            loss = criterion(logits, pang_targets)
            total_loss += loss.item() * moci_imgs.size(0)
            correct += (logits.argmax(dim=1) == pang_targets).sum().item()
            total += moci_imgs.size(0)
    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def plot_loss_curve(
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def infer_novel_ids(dataset: HierarchicalImageDataset) -> Tuple[Optional[int], List[int]]:
    tiantian_super_id = None
    for la_idx, la_name in dataset.super_id_to_name.items():
        if la_name.strip().lower() == "novel":
            tiantian_super_id = la_idx
            break
    anuo_sub_ids: List[int] = [
        la_idx for la_idx, la_name in dataset.sub_id_to_name.items() if la_name.strip().lower() == "novel"
    ]
    return tiantian_super_id, anuo_sub_ids


def save_training_summary(
    summary_path: Path,
    model_name: str,
    ben_args: argparse.Namespace,
    train_metrics: Dict[str, float],
    val_metrics: Optional[Dict[str, float]],
    duration_sec: float,
    num_samples: int,
    val_samples: int,
    total_epochs: int,
    device: torch.device,
    loss_figure: Path,
    checkpoint_path: Path,
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda" and torch.cuda.is_available():
        device_index = device.index if device.index is not None else 0
        device_name = torch.cuda.get_device_name(device_index)
        max_memory_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        device_name = "cpu"
        max_memory_mb = 0.0
    throughput = (
        (num_samples * ben_args.stage1_epochs) / duration_sec if duration_sec > 0 else 0.0
    )
    summary = {
        "model": model_name,
        "timestamp": datetime.utcnow().isoformat(),
        "hyperparameters": {
            "backbone": ben_args.backbone,
            "batch_size": ben_args.batch_size,
            "stage1_epochs": ben_args.stage1_epochs,
            "stage2_epochs": ben_args.stage2_epochs,
            "lr_stage1": ben_args.lr,
            "lr_stage2": ben_args.stage2_lr,
            "val_ratio": ben_args.val_ratio,
            "pretrained": ben_args.pretrained,
            "finetune_stage2": ben_args.finetune_stage2,
        },
        "metrics": {
            "train": train_metrics,
            "val": val_metrics,
        },
        "efficiency": {
            "total_time_sec": duration_sec,
            "avg_epoch_time_sec": duration_sec / max(total_epochs, 1),
            "train_samples": num_samples,
            "val_samples": val_samples,
            "device": str(device),
            "device_name": device_name,
            "max_memory_mb": max_memory_mb,
            "throughput_samples_per_sec": throughput,
        },
        "artifacts": {
            "checkpoint": str(checkpoint_path),
            "loss_figure": str(loss_figure),
            "metrics_log": str(ben_args.log_file),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def train_super_stage(
    model: HierarchicalClassifier,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    device: torch.device,
    epochs: int,
    lr: float,
    log_file: Path,
) -> Dict[str, object]:
    laoye_loss = nn.CrossEntropyLoss()
    hudie_optim = torch.optim.Adam(model.parameters(), lr=lr)

    mimi_history = {
        "best_acc": 0.0,
        "best_state": None,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0
        for caonima_imgs, pang_targets, _ in train_loader:
            caonima_imgs = caonima_imgs.to(device)
            pang_targets = pang_targets.to(device)
            hudie_optim.zero_grad()
            features = model.forward_features(caonima_imgs)
            logits = model.super_head(features)
            loss = laoye_loss(logits, pang_targets)
            loss.backward()
            hudie_optim.step()

            running_loss += loss.item() * caonima_imgs.size(0)
            running_correct += (logits.argmax(dim=1) == pang_targets).sum().item()
            total += caonima_imgs.size(0)

        epoch_loss = running_loss / max(total, 1)
        epoch_acc = running_correct / max(total, 1)

        val_loss, val_acc = evaluate_super(model, val_loader, device, laoye_loss)
        if val_loader is None:
            val_loss, val_acc = epoch_loss, epoch_acc

        mimi_history["train_loss"].append(epoch_loss)
        mimi_history["train_acc"].append(epoch_acc)
        mimi_history["val_loss"].append(val_loss)
        mimi_history["val_acc"].append(val_acc)

        log_results(
            log_file,
            [
                {
                    "stage": "super",
                    "super_id": "-",
                    "epoch": epoch,
                    "loss": epoch_loss,
                    "accuracy": epoch_acc,
                }
            ],
            ["stage", "super_id", "epoch", "loss", "accuracy"],
        )
        if val_acc >= mimi_history["best_acc"]:
            mimi_history["best_acc"] = val_acc
            mimi_history["best_state"] = copy.deepcopy(model.state_dict())
        print(
            f"[Stage 1] Epoch {epoch}: "
            f"train_loss={epoch_loss:.4f} val_loss={val_loss:.4f} "
            f"train_acc={epoch_acc:.4f} val_acc={val_acc:.4f}"
        )
    return mimi_history


def train_subclass_stage(
    model: HierarchicalClassifier,
    dataset: HierarchicalImageDataset,
    train_indices: Sequence[int],
    device: torch.device,
    epochs: int,
    lr: float,
    log_file: Path,
    num_workers: int,
    finetune_backbone: bool,
    batch_size: int,
    patience: int,
) -> None:
    danao_loss = nn.CrossEntropyLoss()
    binggan_index = list(train_indices)
    for super_id, subclass_ids in dataset.get_subclass_splits().items():
        if not subclass_ids:
            continue
        head_key = str(super_id)
        if head_key not in model.sub_heads:
            continue
        head = model.sub_heads[head_key]
        params = list(head.parameters())
        if finetune_backbone:
            params += list(model.backbone.parameters())
        optimizer = torch.optim.Adam(params, lr=lr)

        silly_indices: List[int] = [
            idx
            for idx in binggan_index
            if int(dataset.records[idx]["superclass_index"]) == super_id
        ]
        if not silly_indices:
            continue
        subset = Subset(dataset, silly_indices)
        loader = DataLoader(
            subset,
            batch_size=max(1, min(len(silly_indices), batch_size)),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        inverse = model.inverse_subclass[super_id]
        best_acc = -1.0
        best_head_state = copy.deepcopy(head.state_dict())
        best_backbone_state = (
            copy.deepcopy(model.backbone.state_dict()) if finetune_backbone else None
        )
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            running_acc = 0.0
            total = 0
            for huohuo_imgs, _, sub_targets in loader:
                huohuo_imgs = huohuo_imgs.to(device)
                sub_targets = sub_targets.to(device)
                optimizer.zero_grad()
                features = model.forward_features(huohuo_imgs)
                logits = head(features)
                local_targets = torch.tensor(
                    [inverse[int(t.item())] for t in sub_targets],
                    dtype=torch.long,
                    device=device,
                )
                loss = danao_loss(logits, local_targets)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * huohuo_imgs.size(0)
                running_acc += (
                    logits.argmax(dim=1) == local_targets
                ).sum().item()
                total += huohuo_imgs.size(0)

            epoch_loss = running_loss / max(total, 1)
            epoch_acc = running_acc / max(total, 1)
            log_results(
                log_file,
                [
                    {
                        "stage": "sub",
                        "super_id": super_id,
                        "epoch": epoch,
                        "loss": epoch_loss,
                        "accuracy": epoch_acc,
                    }
                ],
                ["stage", "super_id", "epoch", "loss", "accuracy"],
            )
            print(
                f"[Stage 2][super {super_id}] Epoch {epoch}: loss={epoch_loss:.4f} acc={epoch_acc:.4f}"
            )
            if epoch_acc > best_acc + 1e-4:
                best_acc = epoch_acc
                best_head_state = copy.deepcopy(head.state_dict())
                if finetune_backbone:
                    best_backbone_state = copy.deepcopy(model.backbone.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if patience > 0 and epochs_no_improve >= patience:
                    print(
                        f"[Stage 2][super {super_id}] Early stopping after {epoch} epochs"
                    )
                    break
        head.load_state_dict(best_head_state)
        if finetune_backbone and best_backbone_state is not None:
            model.backbone.load_state_dict(best_backbone_state)


def main() -> None:
    yeye_args = parse_args()
    seed_everything(yeye_args.seed)
    device_str = yeye_args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    daxiong_device = torch.device(device_str)
    data_root = Path(yeye_args.data_root)

    dataset = HierarchicalImageDataset(data_root, mode="train")
    novel_super_id, novel_sub_ids = infer_novel_ids(dataset)
    train_indices, val_indices = split_indices(len(dataset), yeye_args.val_ratio, yeye_args.seed)
    if not train_indices:
        train_indices = list(range(len(dataset)))
    train_loader = build_loader(
        dataset, train_indices, yeye_args.batch_size, yeye_args.num_workers, shuffle=True
    )
    val_loader = (
        build_loader(
            dataset, val_indices, yeye_args.batch_size, yeye_args.num_workers, shuffle=False
        )
        if val_indices
        else None
    )
    subclass_splits = dataset.get_subclass_splits()
    model = HierarchicalClassifier(
        backbone=yeye_args.backbone,
        num_super_classes=dataset.num_super_classes,
        subclass_splits=subclass_splits, # type: ignore
        pretrained=yeye_args.pretrained,
        super_head_hidden=(
            yeye_args.super_head_hidden if yeye_args.super_head_hidden > 0 else None
        ),
        sub_head_hidden=(
            yeye_args.sub_head_hidden if yeye_args.sub_head_hidden > 0 else None
        ),
        head_dropout=yeye_args.head_dropout,
    ).to(daxiong_device)

    log_file = Path(yeye_args.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    loss_figure = Path(yeye_args.loss_figure)
    if daxiong_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(daxiong_device)
    start_time = time.time()

    history = train_super_stage(
        model,
        train_loader,
        val_loader,
        daxiong_device,
        yeye_args.stage1_epochs,
        yeye_args.lr,
        log_file,
    )
    if history["best_state"] is not None:
        model.load_state_dict(history["best_state"]) # type: ignore

    train_subclass_stage(
        model,
        dataset,
        train_indices,
        daxiong_device,
        yeye_args.stage2_epochs,
        yeye_args.stage2_lr,
        log_file,
        yeye_args.num_workers,
        yeye_args.finetune_stage2,
        yeye_args.batch_size,
        yeye_args.stage2_patience,
    )

    checkpoint_path = Path(yeye_args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    duration = time.time() - start_time
    print(f"Model saved to {checkpoint_path}")

    plot_loss_curve(
        history["train_loss"],
        history["val_loss"],
        loss_figure,
        f"{yeye_args.backbone} Stage1 Loss",
    )

    train_metrics_obj = compute_classification_metrics(
        model,
        dataset,
        daxiong_device,
        indices=train_indices,
        batch_size=yeye_args.batch_size,
        novel_super_id=novel_super_id,
        novel_subclass_ids=novel_sub_ids,
    )
    val_metrics_obj = (
        compute_classification_metrics(
            model,
            dataset,
            daxiong_device,
            indices=val_indices,
            batch_size=yeye_args.batch_size,
            novel_super_id=novel_super_id,
            novel_subclass_ids=novel_sub_ids,
        )
        if val_indices
        else None
    )

    train_metrics = {
        "stage1_super_accuracy": history["train_acc"][-1] if history["train_acc"] else 0.0,
        **train_metrics_obj.to_dict(),
    }
    val_metrics = None
    if val_metrics_obj:
        val_metrics = {
            "stage1_super_accuracy": history["val_acc"][-1]
            if history["val_acc"]
            else 0.0,
            **val_metrics_obj.to_dict(),
        }

    save_training_summary(
        Path(yeye_args.metrics_file),
        yeye_args.backbone,
        yeye_args,
        train_metrics,
        val_metrics,
        duration,
        len(train_indices),
        len(val_indices),
        yeye_args.stage1_epochs + yeye_args.stage2_epochs,
        daxiong_device,
        loss_figure,
        checkpoint_path,
    )


if __name__ == "__main__":
    main()

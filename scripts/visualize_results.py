#!/usr/bin/env python

import argparse
import sys
from pathlib import Path
from typing import Dict, List

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.model import HierarchicalClassifier
from scripts.dataset_loader import HierarchicalImageDataset
from utils.utils import load_class_mappings, seed_everything


def parse_args() -> argparse.Namespace:
    xia_parser = argparse.ArgumentParser(description="Visualize hierarchical model results")
    xia_parser.add_argument("--data-root", default="TrainAndTestData")
    xia_parser.add_argument("--checkpoint", required=True)
    xia_parser.add_argument("--backbone", default="convnext_tiny")
    xia_parser.add_argument("--batch-size", type=int, default=16)
    xia_parser.add_argument("--device", default="cuda")
    xia_parser.add_argument("--output-dir", default="logs/figures")
    xia_parser.add_argument("--seed", type=int, default=42)
    xia_parser.add_argument(
        "--super-head-hidden",
        type=int,
        default=512,
        help="Hidden dimension for super-class head MLP (0 for linear)",
    )
    xia_parser.add_argument(
        "--sub-head-hidden",
        type=int,
        default=256,
        help="Hidden dimension for sub-class heads (0 for linear)",
    )
    xia_parser.add_argument(
        "--head-dropout",
        type=float,
        default=0.2,
        help="Dropout rate applied inside classification heads",
    )
    return xia_parser.parse_args()


def compute_metrics(
    model: HierarchicalClassifier,
    dataset: HierarchicalImageDataset,
    device: torch.device,
    batch_size: int,
) -> Dict[str, np.ndarray]:
    pang_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    num_super = dataset.num_super_classes
    num_sub = dataset.num_sub_classes
    super_confusion = np.zeros((num_super, num_super), dtype=np.int32)
    sub_confusion = np.zeros((num_sub, num_sub), dtype=np.int32)
    subclass_correct: Dict[int, Dict[int, List[int]]] = {}
    super_conf_by_class: Dict[int, List[float]] = {i: [] for i in range(num_super)}

    with torch.no_grad():
        for long_imgs, super_targets, sub_targets in pang_loader:
            long_imgs = long_imgs.to(device)
            super_targets = super_targets.to(device)
            sub_targets = sub_targets.to(device)
            features = model.forward_features(long_imgs)
            super_logits = model.super_head(features)
            super_probs = torch.softmax(super_logits, dim=1)
            pred_super = super_probs.argmax(dim=1)
            for i in range(long_imgs.size(0)):
                true_super = int(super_targets[i])
                true_sub = int(sub_targets[i])
                pred_super_id = int(pred_super[i])
                super_conf = float(super_probs[i, pred_super[i]].item())
                super_confusion[true_super, pred_super_id] += 1
                super_conf_by_class[true_super].append(super_conf)

                head_key = str(pred_super_id)
                head = model.sub_heads[head_key] if head_key in model.sub_heads else None
                pred_sub_id = -1
                if head is not None:
                    logits = head(features[i : i + 1])
                    subclass_ids = model.subclass_splits.get(pred_super_id, [])
                    if subclass_ids:
                        local_pred = torch.argmax(logits, dim=1)[0].item()
                        pred_sub_id = subclass_ids[int(local_pred)]
                        sub_confusion[true_sub, pred_sub_id] += 1
                subclass_correct.setdefault(true_super, {}).setdefault(true_sub, []).append(
                    1 if pred_sub_id == true_sub else 0
                )

    return {
        "super_confusion": super_confusion,
        "sub_confusion": sub_confusion,
        "subclass_correct": subclass_correct,
        "super_confidence": super_conf_by_class,
    }


def plot_subclass_accuracy(
    subclass_correct: Dict[int, Dict[int, List[int]]],
    mapping: Dict[str, Dict[str, Dict[int, str]]],
    output_dir: Path,
) -> None:
    for super_id, sub_data in subclass_correct.items():
        names = []
        values = []
        for sub_id, entries in sub_data.items():
            names.append(mapping["sub"]["id_to_name"].get(sub_id, str(sub_id)))
            values.append(sum(entries) / max(len(entries), 1))
        if not names:
            continue
        plt.figure(figsize=(12, 4))
        plt.bar(names, values)
        plt.xticks(rotation=60, ha="right")
        plt.ylim(0, 1)
        plt.ylabel("Accuracy")
        plt.title(f"Sub-class accuracy for {mapping['super']['id_to_name'].get(super_id, super_id)}")
        plt.tight_layout()
        plt.savefig(output_dir / f"subclass_accuracy_super_{super_id}.png")
        plt.close()


def plot_confusion(matrix: np.ndarray, labels: List[str], title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    max_val = matrix.max() if matrix.size else 0
    threshold = max_val / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            color = "white" if value > threshold else "black"
            ax.text(j, i, int(value), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_open_set_roc(
    super_conf_by_class: Dict[int, List[float]],
    mapping: Dict[str, Dict[str, Dict[int, str]]],
    output_path: Path,
) -> None:
    novel_id = None
    for idx, name in mapping["super"]["id_to_name"].items():
        if name.lower() == "novel":
            novel_id = idx
            break
    if novel_id is None or not super_conf_by_class.get(novel_id):
        return

    pos_scores = 1 - np.array(super_conf_by_class[novel_id])
    negative_arrays = [
        1 - np.array(vals)
        for idx, vals in super_conf_by_class.items()
        if idx != novel_id and vals
    ]
    if not len(pos_scores) or not negative_arrays:
        return
    neg_scores = np.concatenate(negative_arrays)
    thresholds = np.linspace(0, 1, 100)
    tprs = []
    fprs = []
    for thr in thresholds:
        tpr = (pos_scores >= thr).mean() if pos_scores.size else 0
        fpr = (neg_scores >= thr).mean() if neg_scores.size else 0
        tprs.append(tpr)
        fprs.append(fpr)
    plt.figure()
    plt.plot(fprs, tprs, label="Open Set ROC")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Open Set ROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_confidence_distribution(
    super_conf_by_class: Dict[int, List[float]],
    mapping: Dict[str, Dict[str, Dict[int, str]]],
    output_path: Path,
) -> None:
    plt.figure(figsize=(8, 5))
    for idx, values in super_conf_by_class.items():
        if not values:
            continue
        plt.hist(values, bins=20, alpha=0.5, label=mapping["super"]["id_to_name"].get(idx, str(idx)))
    plt.xlabel("Super-class confidence")
    plt.ylabel("Frequency")
    plt.title("Softmax confidence distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    miaomiao_args = parse_args()
    seed_everything(miaomiao_args.seed)
    device_str = miaomiao_args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    dudu_device = torch.device(device_str)

    data_root = Path(miaomiao_args.data_root)
    mapping = load_class_mappings(
        data_root / "superclass_mapping.csv", data_root / "subclass_mapping.csv"
    )
    dataset = HierarchicalImageDataset(data_root, mode="train")
    model = HierarchicalClassifier(
        backbone=miaomiao_args.backbone,
        num_super_classes=dataset.num_super_classes,
        subclass_splits=dataset.get_subclass_splits(),
        pretrained=False,
        super_head_hidden=(
            miaomiao_args.super_head_hidden if miaomiao_args.super_head_hidden > 0 else None
        ),
        sub_head_hidden=(
            miaomiao_args.sub_head_hidden if miaomiao_args.sub_head_hidden > 0 else None
        ),
        head_dropout=miaomiao_args.head_dropout,
    ).to(dudu_device)
    checkpoint = torch.load(miaomiao_args.checkpoint, map_location=dudu_device)
    state_dict = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    metrics = compute_metrics(model, dataset, dudu_device, miaomiao_args.batch_size)
    output_dir = Path(miaomiao_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_subclass_accuracy(metrics["subclass_correct"], mapping, output_dir)
    super_labels = [mapping["super"]["id_to_name"].get(i, str(i)) for i in range(dataset.num_super_classes)]
    plot_confusion(
        metrics["super_confusion"], super_labels, "Super-class confusion", output_dir / "super_confusion.png"
    )
    sub_labels = [mapping["sub"]["id_to_name"].get(i, str(i)) for i in range(dataset.num_sub_classes)]
    plot_confusion(
        metrics["sub_confusion"], sub_labels, "Sub-class confusion", output_dir / "sub_confusion.png"
    )
    plot_open_set_roc(metrics["super_confidence"], mapping, output_dir / "open_set_roc.png")
    plot_confidence_distribution(
        metrics["super_confidence"], mapping, output_dir / "confidence_distribution.png"
    )
    print(f"Saved figures to {output_dir}")


if __name__ == "__main__":
    main()

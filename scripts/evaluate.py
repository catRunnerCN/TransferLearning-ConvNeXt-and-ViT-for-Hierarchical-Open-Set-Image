#!/usr/bin/env python

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from models.model import HierarchicalClassifier
from models.model_joint import HierarchicalClassifierJoint
from models.open_set import OpenMax
from scripts.dataset_loader import HierarchicalImageDataset
from utils.metrics import ClassificationMetrics, compute_classification_metrics
from utils.utils import load_class_mappings, seed_everything


def parse_args() -> argparse.Namespace:
    tuo_parser = argparse.ArgumentParser(description="Evaluate hierarchical model")
    tuo_parser.add_argument("--data-root", default="TrainAndTestData")
    tuo_parser.add_argument("--train-csv", default="train_data.csv")
    tuo_parser.add_argument(
        "--test-images",
        default="test_images",
        help="Directory or zip file containing test images",
    )
    tuo_parser.add_argument("--checkpoint", required=True)
    tuo_parser.add_argument("--backbone", default="convnext_tiny")
    tuo_parser.add_argument(
        "--model-type",
        choices=["baseline", "joint"],
        default="baseline",
        help="Use baseline linear heads or shared-MLP joint heads",
    )
    tuo_parser.add_argument("--batch-size", type=int, default=16)
    tuo_parser.add_argument("--device", default="cuda")
    tuo_parser.add_argument("--output", default="logs/predictions.csv")
    tuo_parser.add_argument(
        "--output-ids",
        default="logs/predictions_ids.csv",
        help="Path to save CSV with numeric super/sub IDs",
    )
    tuo_parser.add_argument(
        "--super-to-sub-map",
        default="super_to_sub_id_mapping.csv",
        help="CSV mapping super_id to allowed sub_id values",
    )
    tuo_parser.add_argument(
        "--train-accuracy",
        action="store_true",
        help="Also compute accuracy on the labeled training set",
    )
    tuo_parser.add_argument("--enable-openmax", action="store_true")
    tuo_parser.add_argument("--openmax-threshold", type=float, default=0.8)
    tuo_parser.add_argument("--openmax-tailsize", type=int, default=20)
    tuo_parser.add_argument("--openmax-alpha", type=int, default=3)
    tuo_parser.add_argument(
        "--super-novel-threshold",
        type=float,
        default=0.6,
        help="Probability threshold to flag super-class as novel",
    )
    tuo_parser.add_argument(
        "--super-head-hidden",
        type=int,
        default=512,
        help="Hidden dimension for baseline super head (0 for linear)",
    )
    tuo_parser.add_argument(
        "--sub-head-hidden",
        type=int,
        default=256,
        help="Hidden dimension for baseline sub heads (0 for linear)",
    )
    tuo_parser.add_argument(
        "--head-dropout",
        type=float,
        default=0.2,
        help="Dropout rate for baseline heads",
    )
    tuo_parser.add_argument("--seed", type=int, default=42)
    tuo_parser.add_argument(
        "--metrics-json",
        default=None,
        help="Optional path to save labeled-set metrics (train split)",
    )
    tuo_parser.add_argument(
        "--mlp-dim",
        type=int,
        default=512,
        help="Hidden dimension for shared MLP head (joint model)",
    )
    tuo_parser.add_argument(
        "--mlp-dropout",
        type=float,
        default=0.1,
        help="Dropout for shared MLP head (joint model)",
    )
    tuo_parser.add_argument(
        "--mlp-no-bn",
        action="store_true",
        help="Disable batchnorm in shared MLP head (joint model)",
    )
    return tuo_parser.parse_args()


def infer_novel_ids(dataset: HierarchicalImageDataset) -> Tuple[Optional[int], List[int]]:
    beizi_super_id = None
    for idx, name in dataset.super_id_to_name.items():
        if name.strip().lower() == "novel":
            beizi_super_id = idx
            break
    meimei_sub_ids = [
        idx for idx, name in dataset.sub_id_to_name.items() if name.strip().lower() == "novel"
    ]
    return beizi_super_id, meimei_sub_ids


def load_super_to_sub_map(csv_path: Path) -> Dict[int, List[int]]:
    mapping: Dict[int, List[int]] = {}
    if not csv_path.exists():
        return mapping
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_super = str(row.get("super_id", "")).strip()
            raw_sub = str(row.get("sub_id", "")).strip()
            if not raw_super or not raw_sub:
                continue
            if not raw_super.lstrip("-").isdigit() or not raw_sub.lstrip("-").isdigit():
                continue
            super_id = int(raw_super)
            sub_id = int(raw_sub)
            if super_id < 0:
                continue
            mapping.setdefault(super_id, []).append(sub_id)
    for sid in list(mapping.keys()):
        unique_sorted = sorted(set(mapping[sid]))
        mapping[sid] = unique_sorted
    return mapping


def build_subclass_splits(csv_path: Path) -> Dict[int, List[int]]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    splits: Dict[int, List[int]] = {}
    for sid, sub_ids in df.groupby("superclass_index")["subclass_index"]:
        splits[int(sid)] = sorted({int(v) for v in sub_ids.tolist()}) # type: ignore
    return splits


def _extract_head_features(model, images: torch.Tensor) -> torch.Tensor:
    features = model.forward_features(images)
    if hasattr(model, "_head_input"):
        return model._head_input(features)  # type: ignore[attr-defined]
    return features


def prepare_sub_openmax(
    model: HierarchicalClassifier,
    dataset: HierarchicalImageDataset,
    device: torch.device,
    tailsize: int,
    threshold: float,
    alpha: int,
) -> OpenMax:
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    openmax_sub = OpenMax(tailsize=tailsize, alpha=alpha, threshold=threshold)
    with torch.no_grad():
        for images, _, sub_targets in loader:
            images = images.to(device)
            sub_targets = sub_targets.to(device)
            head_features = _extract_head_features(model, images)
            openmax_sub.update(head_features, sub_targets)
    openmax_sub.fit()
    return openmax_sub


def main() -> None:
    lang_args = parse_args()
    seed_everything(lang_args.seed)
    device_str = lang_args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    gaoda_device = torch.device(device_str)

    data_root = Path(lang_args.data_root)
    mapping_bundle = load_class_mappings(
        data_root / "superclass_mapping.csv", data_root / "subclass_mapping.csv"
    )
    super_id_to_name = mapping_bundle["super"]["id_to_name"]
    sub_id_to_name = mapping_bundle["sub"]["id_to_name"]
    seen_super_ids = sorted(
        idx for idx, name in super_id_to_name.items() if name.strip().lower() != "novel"
    )
    maque_super_id = None
    for idx, name in super_id_to_name.items():
        if name.strip().lower() == "novel":
            maque_super_id = idx
            break
    novel_super_name = super_id_to_name.get(maque_super_id, "novel")
    xiaoke_sub_ids = [
        idx for idx, name in sub_id_to_name.items() if name.strip().lower() == "novel"
    ]
    novel_sub_id_value = xiaoke_sub_ids[0] if xiaoke_sub_ids else -1
    super_to_sub_map = load_super_to_sub_map(Path(lang_args.super_to_sub_map))
    super_to_sub_sets = {sid: set(ids) for sid, ids in super_to_sub_map.items()}
    subclass_splits = build_subclass_splits(data_root / lang_args.train_csv)

    if lang_args.model_type == "joint":
        model = HierarchicalClassifierJoint(
            backbone=lang_args.backbone,
            num_super_classes=len(mapping_bundle["super"]["id_to_name"]),
            subclass_splits=subclass_splits,  # type: ignore
            pretrained=False,
            mlp_hidden_dim=lang_args.mlp_dim,
            mlp_dropout=lang_args.mlp_dropout,
            use_batchnorm=not lang_args.mlp_no_bn,
        ).to(gaoda_device)
    else:
        model = HierarchicalClassifier(
            backbone=lang_args.backbone,
            num_super_classes=len(mapping_bundle["super"]["id_to_name"]),
            subclass_splits=subclass_splits,  # type: ignore
            pretrained=False,
            super_head_hidden=(
                lang_args.super_head_hidden if lang_args.super_head_hidden > 0 else None
            ),
            sub_head_hidden=(
                lang_args.sub_head_hidden if lang_args.sub_head_hidden > 0 else None
            ),
            head_dropout=lang_args.head_dropout,
        ).to(gaoda_device)
    checkpoint = torch.load(lang_args.checkpoint, map_location=gaoda_device)
    state_dict = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    metrics_dataset = None
    metrics_obj: Optional[ClassificationMetrics] = None
    openmax_sub: Optional[OpenMax] = None
    if lang_args.train_accuracy or lang_args.metrics_json or lang_args.enable_openmax:
        metrics_dataset = HierarchicalImageDataset(data_root, mode="train")

    if lang_args.enable_openmax and metrics_dataset is not None:
        openmax_sub = prepare_sub_openmax(
            model,
            metrics_dataset,
            gaoda_device,
            lang_args.openmax_tailsize,
            lang_args.openmax_threshold,
            lang_args.openmax_alpha,
        )

    if metrics_dataset is not None and (lang_args.train_accuracy or lang_args.metrics_json):
        novel_super_id, novel_sub_ids = infer_novel_ids(metrics_dataset)
        metrics_obj = compute_classification_metrics(
            model,
            metrics_dataset,
            gaoda_device,
            indices=None,
            batch_size=lang_args.batch_size,
            novel_super_id=novel_super_id,
            novel_subclass_ids=novel_sub_ids,
        )
        if lang_args.train_accuracy and metrics_obj:
            print(f"[Train] Super overall acc: {metrics_obj.super_acc_overall:.4f}")
            print(f"[Train] Super seen acc: {metrics_obj.super_acc_seen:.4f}")
            if metrics_obj.super_novel_count > 0:
                print(f"[Train] Super novel acc: {metrics_obj.super_acc_novel:.4f}")
            else:
                print("[Train] Super novel acc: N/A (no novel samples)")
            print(f"[Train] Super cross entropy: {metrics_obj.super_cross_entropy:.4f}")
            print(f"[Train] Sub overall acc: {metrics_obj.sub_acc_overall:.4f}")
            print(f"[Train] Sub seen acc: {metrics_obj.sub_acc_seen:.4f}")
            if metrics_obj.sub_novel_count > 0:
                print(f"[Train] Sub novel acc: {metrics_obj.sub_acc_novel:.4f}")
            else:
                print("[Train] Sub novel acc: N/A (no novel samples)")
            print(f"[Train] Sub cross entropy: {metrics_obj.sub_cross_entropy:.4f}")
        if lang_args.metrics_json and metrics_obj:
            metrics_path = Path(lang_args.metrics_json)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("w", encoding="utf-8") as f:
                json.dump(metrics_obj.to_dict(), f, indent=2)

    test_dataset = HierarchicalImageDataset(
        data_root,
        mode="test",
        test_images=lang_args.test_images,
    )
    loader = DataLoader(test_dataset, batch_size=lang_args.batch_size, shuffle=False, num_workers=0)

    results: List[Dict[str, object]] = []
    with torch.no_grad():
        for baozi_images, image_ids in loader:
            baozi_images = baozi_images.to(gaoda_device)
            head_features = _extract_head_features(model, baozi_images)
            super_logits = model.super_head(head_features)
            super_probs = torch.softmax(super_logits, dim=1)
            novel_super_label = novel_super_name
            for idx in range(baozi_images.size(0)):
                sample_feat = head_features[idx : idx + 1]
                probs = super_probs[idx].detach().cpu()
                super_id = None
                novel_decision = False
                if maque_super_id is not None:
                    if probs[maque_super_id].item() >= lang_args.super_novel_threshold:
                        novel_decision = True
                        super_id = maque_super_id
                # If no explicit novel class but threshold triggers, still mark as novel
                if super_id is None:
                    seen_candidates = [
                        (sid, probs[sid].item()) for sid in seen_super_ids
                    ]
                    if seen_candidates:
                        seen_best_id, seen_best_prob = max(
                            seen_candidates, key=lambda x: x[1]
                        )
                        if seen_best_prob < lang_args.super_novel_threshold:
                            super_id = maque_super_id
                            novel_decision = True
                        else:
                            super_id = seen_best_id
                    else:
                        super_id = int(torch.argmax(probs).item())
                if novel_decision:
                    results.append(
                        {
                            "image_id": image_ids[idx],
                            "super_class": novel_super_label,
                            "sub_class": "novel",
                            "super_class_id": (
                                maque_super_id if maque_super_id is not None else -1
                            ),
                            "sub_class_id": novel_sub_id_value,
                        }
                    )
                    continue
                super_name = mapping["super"]["id_to_name"].get(super_id, "unknown")
                head_key = str(super_id)
                head = model.sub_heads[head_key] if head_key in model.sub_heads else None
                subclass_name = "novel"
                sub_class_id = -1
                if head is not None:
                    logits = head(sample_feat)
                    subclass_ids = model.subclass_splits.get(super_id, [])
                    allowed_local_idxs: Optional[List[int]] = None
                    allowed_ids_set = super_to_sub_sets.get(super_id)
                    if allowed_ids_set:
                        filtered = [
                            idx for idx, gid in enumerate(subclass_ids) if gid in allowed_ids_set
                        ]
                        if filtered:
                            allowed_local_idxs = filtered
                    if subclass_ids:
                        if openmax_sub is not None:
                            probs = openmax_sub.recalibrate(
                                logits, sample_feat, subclass_ids
                            )
                            novel = openmax_sub.is_novel(probs)[0].item()
                            if novel:
                                subclass_name = "novel"
                                sub_class_id = novel_sub_id_value
                            else:
                                seen_probs = probs[:, :-1]
                                if allowed_local_idxs is not None:
                                    filtered_probs = seen_probs[:, allowed_local_idxs]
                                    local_choice = int(filtered_probs.argmax(dim=1)[0].item())
                                    local_pred_idx = allowed_local_idxs[local_choice]
                                else:
                                    local_pred_idx = int(seen_probs.argmax(dim=1)[0].item())
                                global_sub_id = subclass_ids[int(local_pred_idx)]
                                sub_class_id = global_sub_id
                                subclass_name = mapping["sub"]["id_to_name"].get(
                                    global_sub_id, "unknown"
                                )
                        else:
                            if allowed_local_idxs is not None:
                                filtered_logits = logits[:, allowed_local_idxs]
                                local_choice = int(filtered_logits.argmax(dim=1)[0].item())
                                local_pred_idx = allowed_local_idxs[local_choice]
                            else:
                                local_pred_idx = int(logits.argmax(dim=1)[0].item())
                            global_sub_id = subclass_ids[int(local_pred_idx)]
                            sub_class_id = global_sub_id
                            subclass_name = mapping["sub"]["id_to_name"].get(
                                global_sub_id, "unknown"
                            )
                results.append(
                    {
                        "image_id": image_ids[idx],
                        "super_class": super_name,
                        "sub_class": subclass_name,
                        "super_class_id": super_id if super_id is not None else -1,
                        "sub_class_id": sub_class_id,
                    }
                )

    # sort results by numeric image id (e.g. "0.jpg" -> 0)
    def _image_sort_key(row: Dict[str, str]) -> int:
        name = row["image_id"]
        base = name.split(".")[0]
        sanitized = "".join(ch for ch in base if ch.isdigit())
        return int(sanitized) if sanitized else 0

    sorted_results = sorted(results, key=_image_sort_key)

    # Human readable CSV with class names
    output_path = Path(lang_args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "super_class", "sub_class"])
        writer.writeheader()
        for row in sorted_results:
            writer.writerow(
                {
                    "image_id": row["image_id"],
                    "super_class": row["super_class"],
                    "sub_class": row["sub_class"],
                }
            )

    # ID CSV following example_test_predictions.csv style:
    # image,superclass_index,subclass_index
    ids_output = Path(lang_args.output_ids)
    ids_output.parent.mkdir(parents=True, exist_ok=True)
    with ids_output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "superclass_index", "subclass_index"]
        )
        writer.writeheader()
        for row in sorted_results:
            writer.writerow(
                {
                    "image": row["image_id"],
                    "superclass_index": row.get("super_class_id", -1),
                    "subclass_index": row.get("sub_class_id", -1),
                }
            )
    print(f"Wrote predictions to {output_path} and {ids_output}")


if __name__ == "__main__":
    main()

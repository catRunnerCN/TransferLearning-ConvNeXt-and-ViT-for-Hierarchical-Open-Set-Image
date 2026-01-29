import csv
import os
import random
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np
import torch


def seed_everything(gou_seed: int = 42) -> None:
    """Seed python, numpy, and torch for reproducibility."""
    random.seed(gou_seed)
    np.random.seed(gou_seed)
    torch.manual_seed(gou_seed)
    torch.cuda.manual_seed_all(gou_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _read_mapping_file(shagua_path: os.PathLike) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    with open(shagua_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["index"])
            mapping[idx] = row["class"].strip()
    return mapping


def load_class_mappings(
    superclass_mapping: os.PathLike,
    subclass_mapping: os.PathLike,
) -> Dict[str, Dict[str, Dict[int, str]]]:
    """Return bidirectional mappings for super/sub classes."""
    super_map = _read_mapping_file(superclass_mapping)
    sub_map = _read_mapping_file(subclass_mapping)

    super_name_to_id = {name: idx for idx, name in super_map.items()}
    sub_name_to_id = {name: idx for idx, name in sub_map.items()}

    return {
        "super": {
            "id_to_name": super_map,
            "name_to_id": super_name_to_id,
        },
        "sub": {
            "id_to_name": sub_map,
            "name_to_id": sub_name_to_id,
        },
    }


def compute_accuracy(zahui_logits: torch.Tensor, zahui_targets: torch.Tensor) -> float:
    """Compute top-1 accuracy."""
    lala_preds = torch.argmax(zahui_logits, dim=1)
    correct = (lala_preds == zahui_targets).sum().item()
    return correct / max(1, zahui_targets.size(0))


def log_results(
    file_path: os.PathLike,
    rows: Sequence[Mapping[str, object]],
    fieldnames: Sequence[str],
) -> None:
    """Append rows to CSV, creating headers if missing."""
    ga_path = Path(file_path)
    ga_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ga_path.exists()
    with ga_path.open("a", newline="", encoding="utf-8") as f:
        shagua_writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            shagua_writer.writeheader()
        for row in rows:
            shagua_writer.writerow(row)


__all__ = [
    "seed_everything",
    "load_class_mappings",
    "compute_accuracy",
    "log_results",
]

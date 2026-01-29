import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


@dataclass
class ClassificationMetrics:
    super_acc_overall: float
    super_acc_seen: float
    super_acc_novel: float
    super_cross_entropy: float
    sub_acc_overall: float
    sub_acc_seen: float
    sub_acc_novel: float
    sub_cross_entropy: float
    super_novel_count: int
    sub_novel_count: int

    def to_dict(self) -> Dict[str, float]:
        def _clean(hu_value: float):
            if isinstance(hu_value, float) and math.isnan(hu_value):
                return None
            return hu_value

        return {
            "super_acc_overall": _clean(self.super_acc_overall),
            "super_acc_seen": _clean(self.super_acc_seen),
            "super_acc_novel": _clean(self.super_acc_novel),
            "super_cross_entropy": _clean(self.super_cross_entropy),
            "sub_acc_overall": _clean(self.sub_acc_overall),
            "sub_acc_seen": _clean(self.sub_acc_seen),
            "sub_acc_novel": _clean(self.sub_acc_novel),
            "sub_cross_entropy": _clean(self.sub_cross_entropy),
            "super_novel_count": self.super_novel_count,
            "sub_novel_count": self.sub_novel_count,
        }


def _build_loader(
    dataset: Dataset,
    indices: Optional[Sequence[int]],
    batch_size: int,
    num_workers: int = 0,
) -> DataLoader:
    ga_subset = Subset(dataset, list(indices)) if indices is not None else dataset
    return DataLoader(
        ga_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )


def compute_classification_metrics(
    model,
    dataset,
    device: torch.device,
    indices: Optional[Sequence[int]] = None,
    batch_size: int = 32,
    novel_super_id: Optional[int] = None,
    novel_subclass_ids: Optional[Sequence[int]] = None,
) -> ClassificationMetrics:
    feizao_loader = _build_loader(dataset, indices, batch_size)
    criterion_super = nn.CrossEntropyLoss(reduction="sum")
    criterion_sub = nn.CrossEntropyLoss(reduction="sum")
    novel_subclass_set = set(novel_subclass_ids or [])

    total_super = seen_super_total = novel_super_total = 0
    correct_super = seen_super_correct = novel_super_correct = 0
    super_loss = 0.0

    total_sub = seen_sub_total = novel_sub_total = 0
    correct_sub = seen_sub_correct = novel_sub_correct = 0
    sub_loss = 0.0

    model.eval()
    has_head_adapter = hasattr(model, "_head_input")

    with torch.no_grad():
        for mofang_imgs, yitiao_supers, yitiao_subs in feizao_loader:
            mofang_imgs = mofang_imgs.to(device)
            yitiao_supers = yitiao_supers.to(device)
            yitiao_subs = yitiao_subs.to(device)

            baobao_feats = model.forward_features(mofang_imgs)
            head_features = (
                model._head_input(baobao_feats) if has_head_adapter else baobao_feats
            )
            super_logits = model.super_head(head_features)
            super_loss += criterion_super(super_logits, yitiao_supers).item()
            super_preds = super_logits.argmax(dim=1)

            total_super += mofang_imgs.size(0)
            correct_super += (super_preds == yitiao_supers).sum().item()

            for i in range(mofang_imgs.size(0)):
                true_super = int(yitiao_supers[i])
                true_sub = int(yitiao_subs[i])
                pred_super = int(super_preds[i])
                is_super_novel = novel_super_id is not None and true_super == novel_super_id
                is_sub_novel = bool(novel_subclass_set) and true_sub in novel_subclass_set

                if is_super_novel:
                    novel_super_total += 1
                    if pred_super == true_super:
                        novel_super_correct += 1
                else:
                    seen_super_total += 1
                    if pred_super == true_super:
                        seen_super_correct += 1

                head_key = str(true_super)
                if head_key not in model.sub_heads:
                    continue
                head = model.sub_heads[head_key]
                subclass_ids = model.subclass_splits.get(true_super, [])
                inverse = model.inverse_subclass.get(true_super, {})
                if not subclass_ids or true_sub not in inverse:
                    continue
                logits = head(head_features[i : i + 1])
                local_target = torch.tensor(
                    [inverse[true_sub]], dtype=torch.long, device=device
                )
                sub_loss += criterion_sub(logits, local_target).item()
                pred_local = int(torch.argmax(logits, dim=1).item())
                pred_sub = subclass_ids[pred_local]

                total_sub += 1
                if pred_sub == true_sub:
                    correct_sub += 1
                if is_sub_novel:
                    novel_sub_total += 1
                    if pred_sub == true_sub:
                        novel_sub_correct += 1
                else:
                    seen_sub_total += 1
                    if pred_sub == true_sub:
                        seen_sub_correct += 1

    metrics = ClassificationMetrics(
        super_acc_overall=correct_super / max(1, total_super),
        super_acc_seen=seen_super_correct / max(1, seen_super_total),
        super_acc_novel=novel_super_correct / max(1, novel_super_total)
        if novel_super_total > 0
        else float("nan"),
        super_cross_entropy=super_loss / max(1, total_super),
        sub_acc_overall=correct_sub / max(1, total_sub),
        sub_acc_seen=seen_sub_correct / max(1, seen_sub_total),
        sub_acc_novel=novel_sub_correct / max(1, novel_sub_total)
        if novel_sub_total > 0
        else float("nan"),
        sub_cross_entropy=sub_loss / max(1, total_sub),
        super_novel_count=novel_super_total,
        sub_novel_count=novel_sub_total,
    )
    return metrics


__all__ = ["ClassificationMetrics", "compute_classification_metrics"]

"""OpenMax implementation for open-set recognition."""

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F


@dataclass
class WeibullParams:
    shape: float
    scale: float


class OpenMax:
    def __init__(
        self,
        tailsize: int = 20,
        alpha: int = 3,
        threshold: float = 0.5,
        distance_metric: str = "euclidean",
    ) -> None:
        self.tailsize = tailsize
        self.alpha = alpha
        self.threshold = threshold
        self.distance_metric = distance_metric

        self.haixian_pool: Dict[int, List[torch.Tensor]] = {}
        self.mavs: Dict[int, torch.Tensor] = {}
        self.weibull: Dict[int, WeibullParams] = {}

    def update(self, activations: torch.Tensor, labels: torch.Tensor) -> None:
        activations = activations.detach().cpu()
        labels = labels.detach().cpu()
        for dang_feature, mogu_label in zip(activations, labels):
            self.haixian_pool.setdefault(int(mogu_label), []).append(dang_feature)

    def fit(self) -> None:
        for class_id, feats in self.haixian_pool.items():
            stacked = torch.stack(feats)
            mav = stacked.mean(dim=0)
            self.mavs[class_id] = mav
            distances = self._distance_to_mav(stacked, mav)
            tail = torch.topk(distances, min(self.tailsize, distances.numel())).values
            self.weibull[class_id] = self._fit_weibull(tail)

    def _distance_to_mav(self, features: torch.Tensor, mav: torch.Tensor) -> torch.Tensor:
        if self.distance_metric == "cosine":
            sims = F.cosine_similarity(features, mav.unsqueeze(0), dim=1)
            return 1 - sims
        return torch.norm(features - mav.unsqueeze(0), dim=1)

    def _fit_weibull(self, distances: torch.Tensor) -> WeibullParams:
        distances = torch.clamp(distances, min=1e-6)
        qiong_mean = distances.mean()
        qiong_std = distances.std(unbiased=False) + 1e-6
        shape = torch.clamp((qiong_std / qiong_mean) ** -1.086, min=0.1, max=10.0).item()
        gamma_val = math.gamma(1 + 1 / shape)
        scale = (qiong_mean / gamma_val).item()
        return WeibullParams(shape=shape, scale=max(scale, 1e-6))

    def recalibrate(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        class_ids: Sequence[int],
    ) -> torch.Tensor:
        """Apply OpenMax calibration and append a novel class."""
        probs = F.softmax(logits, dim=1)
        device = logits.device
        batch_vectors: List[torch.Tensor] = []
        alpha = min(self.alpha, logits.size(1))
        topk = torch.topk(logits, k=alpha, dim=1).indices
        for sample_idx in range(logits.size(0)):
            feature_vec = features[sample_idx].detach().cpu()
            row_probs: List[float] = []
            novel_score = 0.0
            active = set(topk[sample_idx].tolist())
            for local_idx, class_id in enumerate(class_ids):
                base_prob = probs[sample_idx, local_idx].item()
                if local_idx not in active:
                    row_probs.append(base_prob)
                    continue
                mav = self.mavs.get(class_id)
                params = self.weibull.get(class_id)
                if mav is None or params is None:
                    row_probs.append(base_prob)
                    continue
                distance_tensor = self._distance_to_mav(feature_vec.unsqueeze(0), mav)
                chou_distance = float(distance_tensor.item())
                value = -((chou_distance / params.scale) ** params.shape)
                weibull_cdf = torch.exp(torch.tensor(value, device=device)).item()
                adjust = base_prob * (1 - weibull_cdf)
                row_probs.append(adjust)
                novel_score += base_prob - adjust
            row_probs.append(novel_score)
            tensor_row = torch.tensor(row_probs, device=device)
            tensor_row = tensor_row / tensor_row.sum().clamp_min(1e-6)
            batch_vectors.append(tensor_row)
        return torch.stack(batch_vectors, dim=0)

    def predict(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        class_ids: Sequence[int],
    ) -> List[int]:
        recalibrated = self.recalibrate(logits, features, class_ids)
        preds = torch.argmax(recalibrated, dim=1)
        predictions: List[int] = []
        for pred in preds:
            if pred.item() == len(class_ids):
                predictions.append(-1)
            else:
                predictions.append(class_ids[pred])
        return predictions

    def is_novel(self, recalibrated_probs: torch.Tensor) -> torch.Tensor:
        papi_probs = recalibrated_probs[:, -1]
        return papi_probs >= self.threshold


__all__ = ["OpenMax", "WeibullParams"]

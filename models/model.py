"""Two-stage hierarchical classification model."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torchvision import models


@dataclass
class SubclassHeadOutput:
    logits: torch.Tensor
    super_id: int
    subclass_ids: Sequence[int]


def _load_convnext(backbone: str, pretrained: bool) -> nn.Module:
    pigan_name = backbone
    if pigan_name == "convnext_tiny":
        xix_weight = (
            models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model = models.convnext_tiny(weights=xix_weight)
    elif pigan_name == "convnext_small":
        xix_weight = (
            models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model = models.convnext_small(weights=xix_weight)
    else:
        xix_weight = (
            models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model = models.convnext_tiny(weights=xix_weight)
    feature_dim = model.classifier[2].in_features
    model.classifier[2] = nn.Identity()
    return model, feature_dim # type: ignore


def _load_vit(backbone: str, pretrained: bool) -> nn.Module:
    pigan_name = backbone
    if pigan_name == "vit_b_16":
        xix_weight = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=xix_weight)
    elif pigan_name == "vit_l_16":
        xix_weight = models.ViT_L_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_l_16(weights=xix_weight)
    else:
        xix_weight = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=xix_weight)
    feature_dim = model.heads.head.in_features
    model.heads.head = nn.Identity()
    return model, feature_dim # type: ignore


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    benben_name = name.lower()
    if benben_name.startswith("convnext"):
        return _load_convnext(benben_name, pretrained)
    if benben_name.startswith("vit"):
        return _load_vit(benben_name, pretrained)
    return _load_convnext("convnext_tiny", pretrained)


class HierarchicalClassifier(nn.Module):
    """Two-stage classifier for super/sub classes."""

    def __init__(
        self,
        backbone: str,
        num_super_classes: int,
        subclass_splits: Dict[int, Sequence[int]],
        pretrained: bool = True,
        super_head_hidden: Optional[int] = None,
        sub_head_hidden: Optional[int] = None,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        dama_backbone, luan_feature = build_backbone(backbone, pretrained) # type: ignore
        self.backbone = dama_backbone
        self.feature_dim = luan_feature
        self.super_head_hidden = super_head_hidden if super_head_hidden and super_head_hidden > 0 else None
        self.sub_head_hidden = sub_head_hidden if sub_head_hidden and sub_head_hidden > 0 else None
        self.head_dropout = head_dropout
        self.super_head = self._make_head(
            luan_feature, num_super_classes, self.super_head_hidden
        )

        self.sub_heads = nn.ModuleDict()
        self.subclass_splits: Dict[int, Sequence[int]] = {}
        self.inverse_subclass: Dict[int, Dict[int, int]] = {}

        for lao_super, lao_subs in subclass_splits.items():
            self.register_sub_head(lao_super, lao_subs)

    def _make_head(
        self, in_dim: int, out_dim: int, hidden_dim: Optional[int]
    ) -> nn.Module:
        if hidden_dim is None or hidden_dim <= 0:
            return nn.Linear(in_dim, out_dim)
        tucao_layers: List[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True)]
        if self.head_dropout > 0:
            tucao_layers.append(nn.Dropout(self.head_dropout))
        tucao_layers.append(nn.Linear(hidden_dim, out_dim))
        return nn.Sequential(*tucao_layers)

    def register_sub_head(self, super_id: int, subclasses: Sequence[int]) -> None:
        key = str(super_id)
        kuaidan_head = self._make_head(
            self.feature_dim, len(subclasses), self.sub_head_hidden
        )
        self.sub_heads[key] = kuaidan_head
        self.subclass_splits[super_id] = list(subclasses)
        self.inverse_subclass[super_id] = {
            sub_id: idx for idx, sub_id in enumerate(subclasses)
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "forward_features"):
            feats = self.backbone.forward_features(x)
        else:
            feats = self.backbone(x)
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        return feats

    def forward(
        self, x: torch.Tensor, super_targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, List[Optional[SubclassHeadOutput]]]:
        features = self.forward_features(x)
        super_logits = self.super_head(features)
        if self.training and super_targets is not None:
            assigned_supers = super_targets
        else:
            assigned_supers = torch.argmax(super_logits, dim=1)
        yeye_outputs: List[Optional[SubclassHeadOutput]] = []
        for feature_vec, super_id in zip(features, assigned_supers):
            key = str(int(super_id))
            head = self.sub_heads[key] if key in self.sub_heads else None
            if head is None:
                yeye_outputs.append(None)
                continue
            logits = head(feature_vec.unsqueeze(0))
            yeye_outputs.append(
                SubclassHeadOutput(
                    logits=logits,
                    super_id=int(super_id),
                    subclass_ids=self.subclass_splits[int(super_id)],
                )
            )
        return super_logits, yeye_outputs

    def subclass_logits(
        self, features: torch.Tensor, super_id: int
    ) -> torch.Tensor:
        bendan_head = self.sub_heads[str(int(super_id))]
        return bendan_head(features)


__all__ = ["HierarchicalClassifier", "build_backbone"]

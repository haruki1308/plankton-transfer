"""Model zoo: small CNN baseline and ImageNet-pretrained timm backbones."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Four conv blocks + global pooling. Baseline trained from scratch (E1)."""

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, width), block(width, width * 2),
                                      block(width * 2, width * 4), block(width * 4, width * 8),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.num_features = width * 8
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.num_features, num_classes))

    def forward_features(self, x):
        return self.features(x)

    def forward(self, x):
        return self.head(self.features(x))


class TimmClassifier(nn.Module):
    """Pretrained backbone (no classifier) + new linear head."""

    def __init__(self, backbone: str, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.num_features = self.backbone.num_features
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.num_features, num_classes))

    def forward_features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if backbone == "smallcnn":
        return SmallCNN(num_classes)
    return TimmClassifier(backbone, num_classes, pretrained=pretrained)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    part = model.backbone if hasattr(model, "backbone") else model.features
    for p in part.parameters():
        p.requires_grad = trainable
    # Keep BatchNorm statistics frozen while the backbone is frozen
    part.train(trainable)


def param_groups(model: nn.Module, lr_head: float, lr_backbone: float, wd: float):
    part = model.backbone if hasattr(model, "backbone") else model.features
    return [
        {"params": [p for p in part.parameters() if p.requires_grad], "lr": lr_backbone, "weight_decay": wd},
        {"params": [p for p in model.head.parameters() if p.requires_grad], "lr": lr_head, "weight_decay": wd},
    ]


@torch.no_grad()
def extract_features(model: nn.Module, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    feats, ys = [], []
    for x, y in loader:
        feats.append(model.forward_features(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(feats), torch.cat(ys)

"""Диагностика: что несёт уверенность в реконструкции — детали или общая структура?

Для каждой реконструкции смотрим, как P(класс) меняется, если постепенно
уничтожать мелкие детали:
  x            — исходная реконструкция;
  blur 2/4/8   — усредняющие пулы 2^k с билинейным возвратом к 64x64;
  blocks       — 4x4 сетка цветовых блоков (16x16 px);
  flat         — одноцветное изображение (средний цвет).
Если уверенность сохраняется после стирания деталей — цветные вкрапления
ненужный «эксплойт», а не восстановленная информация.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(3)
ROOT = Path(__file__).resolve().parents[2]


class SmallCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.flatten = nn.Flatten()
        self.penultimate = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_embedding=False):
        x = self.features(x)
        x = self.flatten(x)
        emb = self.penultimate(x)
        out = self.classifier(emb)
        if return_embedding:
            return out, emb
        return out


traced = torch.jit.load(str(ROOT / "models" / "model_traced_2.pt"), map_location="cpu").eval()
native = SmallCNN(5)
native.load_state_dict(traced.state_dict())
native.eval()

recon = torch.load(ROOT / "results" / "model_2" / "final" / "reconstructions_2.pth",
                   map_location="cpu", weights_only=True)


def probs(x):
    with torch.no_grad():
        return torch.softmax(native(x), 1)[0]


for cls in range(5):
    x = recon[cls].to(torch.float32)
    p = probs(x)
    others = max(p.tolist()) - p[cls].item()
    print(f"\nкласс {cls}:  P(цель)={p[cls].item():.4f}  (макс. другая = {others:.4f})")
    print(f"   все P: " + "  ".join(f"c{i}={v:.4f}" for i, v in enumerate(p.tolist())))
    for k in (1, 2, 3):
        xp = F.interpolate(F.avg_pool2d(x, 2 ** k), size=(64, 64), mode="bilinear", align_corners=False)
        pp = probs(xp)
        print(f"   blur 2^{k}:  P(цель)={pp[cls].item():.4f}")
    xb = F.interpolate(F.avg_pool2d(x, 16), size=(64, 64), mode="nearest")
    pb = probs(xb)
    print(f"   blocks 4x4 (палитра):  P(цель)={pb[cls].item():.4f}")
    xm = x.mean(dim=(2, 3), keepdim=True).expand_as(x)
    pm = probs(xm)
    print(f"   flat (средний цвет):   P(цель)={pm[cls].item():.4f}")

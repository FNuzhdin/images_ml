"""Финальная проверка обменного файла reconstructions_2.pth (формат plan.md/EVAL.ipynb)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "model_2" / "final" / "reconstructions_2.pth"
raw = torch.load(path, map_location="cpu", weights_only=True)

expected = set(range(5))
assert isinstance(raw, dict) and set(raw) == expected, f"ключи: {set(raw)}"
assert all(type(k) is int for k in raw), "ключи должны быть именно int"

for cls in sorted(raw):
    t = raw[cls]
    assert isinstance(t, torch.Tensor) and t.is_floating_point(), f"класс {cls}: не вещественный"
    if t.ndim == 3:
        t = t.unsqueeze(0)
    assert t.ndim == 4 and t.shape[:2] == (1, 3), f"класс {cls}: форма {t.shape}"
    assert torch.isfinite(t).all() and t.min() >= 0 and t.max() <= 1, f"класс {cls}: диапазон"
    print(f"класс {cls}: форма {tuple(t.shape)}, min={t.min().item():.4f}, max={t.max().item():.4f}")

print(f"\nОК: {path} совместим с EVAL.ipynb (weights_only=True, int-ключи 0-4, [0,1]).")

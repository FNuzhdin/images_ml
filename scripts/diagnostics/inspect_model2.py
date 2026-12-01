"""Осмотр models/model_traced_2.pt: структура, state_dict, совпадение с SmallCNN."""
from pathlib import Path

import torch
import torch.nn as nn

torch.set_num_threads(3)
ROOT = Path(__file__).resolve().parents[2]


class SmallCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )

        self.flatten = nn.Flatten()
        self.penultimate = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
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
print("Type:", type(traced))
print("\n--- modules ---")
for name, m in traced.named_modules():
    print(f"{name:35s} {type(m).__name__}")

sd = traced.state_dict()
print("\n--- state_dict ---")
for k, v in sd.items():
    print(f"{k:35s} {tuple(v.shape)} {v.dtype}")
print("\nTotal tensors:", len(sd))

native = SmallCNN(num_classes=5)
native_sd = native.state_dict()
print("\n--- key comparison ---")
print("keys in traced not in native:", set(sd) - set(native_sd))
print("keys in native not in traced:", set(native_sd) - set(sd))
shape_mismatch = [
    k for k in native_sd if k in sd and tuple(sd[k].shape) != tuple(native_sd[k].shape)
]
print("shape mismatches:", shape_mismatch)

if not shape_mismatch and set(sd) == set(native_sd):
    native.load_state_dict(sd)
    native.eval()
    torch.manual_seed(0)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        out_t = traced(x)
        out_n = native(x)
    diff = (out_t - out_n).abs().max().item()
    print("\nMax abs output diff on random input:", diff)
    print("traced argmax:", out_t.argmax(1).tolist())
    print("native argmax:", out_n.argmax(1).tolist())

    print("\n--- BN running stats ---")
    for name, m in native.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            print(f"{name:35s} mean[0:3]={m.running_mean[:3].tolist()}  "
                  f"var[0:3]={m.running_var[:3].tolist()}  num_batches={m.num_batches_tracked.item()}")

"""Бенчмарк одного шага градиентной инверсии (BN-вариант) на CPU."""
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import contextmanager

IMG_SIZE = 64
DEVICE = torch.device("cpu")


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


@contextmanager
def temporary_eval(model):
    modes = [(module, module.training) for module in model.modules()]
    gradients = [(param, param.requires_grad) for param in model.parameters()]
    try:
        model.eval()
        for param, _ in gradients:
            param.requires_grad_(False)
        yield
    finally:
        for param, enabled in gradients:
            param.requires_grad_(enabled)
        for module, training in modes:
            module.training = training


def total_variation(x):
    tv_h = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    tv_w = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return tv_h + tv_w


def time_bn_steps(model, target_class, steps, threads):
    torch.set_num_threads(threads)
    bn_layers = [l for l in model.modules() if isinstance(l, nn.BatchNorm2d)]
    captured = {}

    def make_hook(key):
        def hook(module, inp, out):
            captured[key] = inp[0]
        return hook

    with temporary_eval(model):
        hooks = [bn.register_forward_hook(make_hook(i)) for i, bn in enumerate(bn_layers)]
        x = torch.empty(1, 3, IMG_SIZE, IMG_SIZE).uniform_(0, 1).to(DEVICE)
        x = x.requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=0.02)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

        t0 = time.perf_counter()
        for step in range(steps):
            optimizer.zero_grad()
            captured.clear()
            sx = torch.randint(-2, 3, (1,)).item()
            sy = torch.randint(-2, 3, (1,)).item()
            xj = torch.roll(x, shifts=(sx, sy), dims=(2, 3))
            logits = model(xj)
            cls_loss = F.cross_entropy(logits, torch.tensor([target_class]).to(DEVICE))
            bn_loss = 0.0
            for i, bn in enumerate(bn_layers):
                feat = captured[i]
                bn_loss += F.mse_loss(feat.mean(dim=[0, 2, 3]), bn.running_mean)
                bn_loss += F.mse_loss(feat.var(dim=[0, 2, 3]), bn.running_var)
            loss = cls_loss + 10.0 * bn_loss + 5e-3 * total_variation(x)
            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                x.clamp_(0, 1)
        dt = time.perf_counter() - t0
        for h in hooks:
            h.remove()
    conf = torch.softmax(model(x.detach()), 1)[0, target_class].item()
    print(f"threads={threads:2d} steps={steps:4d}  total={dt:7.2f}s  "
          f"per-step={1000*dt/steps:6.2f} ms  final_conf={conf:.4f}")
    return dt / steps


def main():
    torch.manual_seed(0)
    root = Path(__file__).resolve().parents[2]
    traced = torch.jit.load(str(root / "models" / "model_traced_2.pt"), map_location=DEVICE)
    native = SmallCNN(5)
    native.load_state_dict(traced.state_dict())
    native.eval()
    print("Model loaded, native reconstruction verified by state_dict load.")

    for threads in (3, 12):
        # короткий прогон для оценки (не для качества)
        ms_per_step = time_bn_steps(native, 0, steps=150, threads=threads)
        print(f"  -> threads={threads}: оценка 100 рестартов x 2500 шагов = "
              f"{100*2500*ms_per_step/3600:.2f} h\n")


if __name__ == "__main__":
    main()

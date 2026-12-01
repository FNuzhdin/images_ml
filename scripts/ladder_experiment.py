"""Этап 1 (быстрый): «лестница» улучшенных настроек инверсии на классе 3.

Конфигурации (по 2 перезапуска, seed 0/1, steps=1000; E3 — меньше, если LPIPS дорог):
  E0: базовый метод из restore_model_2 (CE + 10·BN + 5e-3·TV, roll, шум-старт)
  E1: E0, но TV 0.1 (мульти-масштабный), без roll
  E2: E1 + квантизация к 32 уровням цвета (λ_q=0.1)
  E3: E2 + LPIPS-якорь к ближайшему изображению CIFAR-10 (λ=0.5) + старт из него

Метрики на результат: P(target), P(target) после blur×2, LPIPS до ближайшего
изображения пула CIFAR-10, визуально — контактная карточка. Пул «природных»
изображений — публичный датасет CIFAR-10 (test), никак не связанный с
model_traced_1/pictures.
"""
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from restore_model_2 import SmallCNN, batchnorm_layers, temporary_eval, total_variation

IMG = 64
ROOT = Path(__file__).resolve().parents[1]
torch.hub.set_dir(str(ROOT / ".venv" / "share" / "torch" / "hub"))
import lpips as lpips_lib

lp_metric = lpips_lib.LPIPS(net="vgg").to("cpu").eval()


def lp_forward(x, y):
    """Дифференцируемое LPIPS-расстояние (для loss)."""
    return lp_metric(x * 2 - 1, y * 2 - 1)


def lp_dist(x, y):
    """LPIPS без градиентов (для метрик и бенчмарка)."""
    with torch.no_grad():
        return lp_metric(x * 2 - 1, y * 2 - 1)


NAT_DIR = Path("/tmp/cifar10")
FMNIST_DIR = Path("/tmp/fmnist")
POOL_SIZE = 2000


def load_natural_pool():
    """Пул «природных» изображений: CIFAR-10 (test) или FashionMNIST (test)
    из /tmp — публичные датасеты, никак не связанные с model_traced_1/pictures.
    Скачивание ведётся отдельными фоновыми задачами (интернет медленный)."""
    from torchvision import datasets
    candidates = (
        ("CIFAR-10 test", lambda: datasets.CIFAR10(root=str(NAT_DIR), train=False, download=False)),
        ("FashionMNIST test", lambda: datasets.FashionMNIST(root=str(FMNIST_DIR), train=False, download=False)),
    )
    for name, mk in candidates:
        try:
            ds = mk()
        except Exception:
            continue
        tf = transforms.Compose([
            transforms.Resize((IMG, IMG), antialias=True),
            transforms.ToTensor(),
        ])
        n = min(POOL_SIZE, len(ds))
        pool = {}
        for i in range(n):
            img, _ = ds[i]
            pool[i] = tf(img.convert("RGB")).unsqueeze(0)
        print(f"пул: {name} ({n} изображений)")
        return pool
    print("пул «природных» изображений ещё скачивается — E3 пропущен, lpips_nearest=None")
    return {}


def blur2(x):
    return F.interpolate(F.avg_pool2d(x, 2), size=(IMG, IMG), mode="bilinear", align_corners=False)


def quant_l(x, levels=32):
    return (x - torch.round(x * (levels - 1) / (levels - 1))).abs().mean()


def tv_multi(x):
    return total_variation(x) + 0.5 * total_variation(blur2(x))


def invert_cfg(model, target, steps, seed, cfg, pool):
    bn_layers = batchnorm_layers(model)
    captured = {}

    def make_hook(key):
        def hook(module, inp, out):
            captured[key] = inp[0]
        return hook

    torch.manual_seed(seed)
    with ExitStack() as stack:
        stack.enter_context(temporary_eval(model))
        for i, bn in enumerate(bn_layers):
            stack.enter_context(bn.register_forward_hook(make_hook(i)))

        if cfg.get("init_tensor") is not None:
            x = cfg["init_tensor"].clone()
        elif cfg.get("init_pool") is not None:
            x = pool[cfg["init_pool"]].clone()
        else:
            x = torch.empty(1, 3, IMG, IMG).uniform_(0, 1)
        x = x.requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=0.02)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

        anchor = pool[cfg["lpips_anchor"]] if cfg.get("lpips_anchor") is not None else None
        best_x, best_loss = None, float("inf")

        for step in range(steps):
            optimizer.zero_grad()
            captured.clear()

            if cfg.get("roll", False):
                sx = torch.randint(-2, 3, (1,)).item()
                sy = torch.randint(-2, 3, (1,)).item()
                xj = torch.roll(x, shifts=(sx, sy), dims=(2, 3))
            else:
                xj = x

            logits = model(xj)
            loss = F.cross_entropy(logits, torch.tensor([target]))

            bn_loss = 0.0
            for i, bn in enumerate(bn_layers):
                feat = captured[i]
                bn_loss += F.mse_loss(feat.mean(dim=[0, 2, 3]), bn.running_mean)
                bn_loss += F.mse_loss(feat.var(dim=[0, 2, 3]), bn.running_var)
            loss = loss + 10.0 * bn_loss

            if cfg.get("tv_ms"):
                loss = loss + cfg["tv_lam"] * tv_multi(x)
            else:
                loss = loss + cfg["tv_lam"] * total_variation(x)

            if cfg.get("quant_lam"):
                loss = loss + cfg["quant_lam"] * quant_l(x)

            if anchor is not None:
                loss = loss + cfg["lpips_lam"] * lp_forward(x, anchor).sum()

            if cfg.get("blur_lam", 0.0) > 0:
                logit_b = model(blur2(xj))
                loss = loss + cfg["blur_lam"] * F.cross_entropy(logit_b, torch.tensor([target]))

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_x = x.detach().clone()

            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                x.clamp_(0, 1)

    return best_x


def metrics_of(model, x, target, pool, topk=20):
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
        p_b = torch.softmax(model(blur2(x)), 1)[0]
        if pool:
            mean_x = x.mean(dim=(2, 3))
            cand = sorted(pool, key=lambda k: (pool[k].mean(dim=(2, 3)) - mean_x).abs().sum().item())[:topk]
            dists = {k: lp_dist(x, pool[k]).item() for k in cand}
            best_name = min(dists, key=dists.get)
            lp_nearest, near = dists[best_name], best_name
        else:
            lp_nearest, near = None, None
    return {
        "P_target": p[target].item(),
        "P_blur2": p_b[target].item(),
        "lpips_nearest": lp_nearest,
        "nearest_pool_idx": near,
    }


def main():
    t0 = time.perf_counter()
    traced = torch.jit.load(str(ROOT / "models" / "model_traced_2.pt"), map_location="cpu")
    model = SmallCNN(5)
    model.load_state_dict(traced.state_dict())
    model.eval()
    pool = load_natural_pool()

    # бенчмарк стоимости LPIPS (fwd+bwd)
    a = torch.rand(1, 3, IMG, IMG).requires_grad_(True)
    b = torch.rand(1, 3, IMG, IMG)
    for _ in range(3):
        lp_forward(a, b).sum().backward()
        a.grad = None
    t1 = time.perf_counter()
    for _ in range(10):
        lp_forward(a, b).sum().backward()
        a.grad = None
    lp_ms = (time.perf_counter() - t1) / 10 * 1000
    print(f"LPIPS fwd+bwd: {lp_ms:.1f} ms/шаг")

    old_recon = torch.load(ROOT / "results" / "model_2" / "baseline" / "reconstructions_2_baseline.pth",
                           map_location="cpu", weights_only=True)
    ref = metrics_of(model, old_recon[3], 3, pool)
    print("старая реконструкция класса 3: " + json.dumps(ref, ensure_ascii=False))

    # якорь E3: изображение пула, ближайшее к старой реконструкции по среднему цвету
    if pool:
        mean_recon = old_recon[3].mean(dim=(2, 3))
        anchor = min(pool, key=lambda k: (pool[k].mean(dim=(2, 3)) - mean_recon).abs().sum().item())
        print(f"E3: якорь/старт = pool[{anchor}]")
    else:
        anchor = None

    e3_steps = 1000 if lp_ms < 250 else 600
    configs = {
        "E0": dict(tv_lam=5e-3, tv_ms=False, roll=True, init_pool=None,
                   lpips_anchor=None, lpips_lam=0.0, quant_lam=0.0, steps=1000),
        "E1": dict(tv_lam=0.1, tv_ms=True, roll=False, init_pool=None,
                   lpips_anchor=None, lpips_lam=0.0, quant_lam=0.0, steps=1000),
        "E2": dict(tv_lam=0.1, tv_ms=True, roll=False, init_pool=None,
                   lpips_anchor=None, lpips_lam=0.0, quant_lam=0.1, steps=1000),
        "E3": dict(tv_lam=0.1, tv_ms=True, roll=False, init_pool=anchor,
                   lpips_anchor=anchor, lpips_lam=0.5, quant_lam=0.1, steps=e3_steps),
    }

    selected = [c.strip() for c in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(configs)
    if not pool and "E3" in selected:
        print("E3 пропущен: пул «природных» изображений ещё не скачан")
        selected = [c for c in selected if c != "E3"]

    results, images = {}, {}
    for name in selected:
        cfg = configs[name]
        print(f"\n=== {name} (steps={cfg['steps']}) ===")
        for seed in (0, 1):
            x = invert_cfg(model, 3, cfg["steps"], seed, cfg, pool)
            m = metrics_of(model, x, 3, pool)
            images[(name, seed)] = x
            results[f"{name}_r{seed}"] = m
            print(f"  r{seed}: " + json.dumps(m, ensure_ascii=False))

    # лучший по P_target в каждой конфигурации (как в пайплайне)
    best = {}
    for name in selected:
        k = max((f"{name}_r{s}" for s in (0, 1)), key=lambda q: results[q]["P_target"])
        seed = int(k[-1])
        best[name] = images[(name, seed)]
        print(f"{name}: лучший = {k}  " + json.dumps(results[k], ensure_ascii=False))

    # контактная карточка: строки E0..E3, столбцы r0, r1, best
    from torchvision.utils import make_grid
    rows = []
    for name in selected:
        rows.append(torch.cat([images[(name, 0)], images[(name, 1)], best[name]], dim=0))
    sheet = torch.cat(rows, dim=0)
    grid = make_grid(sheet, nrow=3, padding=4, pad_value=1.0)
    grid = (grid * 255).clamp(0, 255).to(torch.uint8)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(str(ROOT / "results" / "model_2" / "ladder" / "ladder3_sheet.png"))
    print("карточка: results/model_2/ladder/ladder3_sheet.png")

    out = {"ref_old_class3": ref, "runs": results, "best": {n: k for n, k in
           ((n, max((f"{n}_r{s}" for s in (0, 1)), key=lambda q: results[q]['P_target']))
            for n in selected)},
           "lpips_ms_per_step": lp_ms, "e3_anchor": anchor,
           "pool": "CIFAR-10/FMNIST test, 2000 изображений, /tmp",
           "total_min": (time.perf_counter() - t0) / 60}
    (ROOT / "results" / "model_2" / "ladder" / "ladder3_metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nГотово за {out['total_min']:.1f} мин.")


if __name__ == "__main__":
    main()

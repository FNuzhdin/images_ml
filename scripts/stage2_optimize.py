"""Этап 2 (по optimization_model_2.md): E3 + blur-робастный член (A2) по всем
5 классам с несколькими якорями (B3), доводка победителей (E1) и финальный
reconstructions_2.pth. Режимы:

  a2test   тест λ_blur на классе 3 (E3-контроль против +0.5/+1/+2, 1500 шагов)
  anchors  подбор 3 якорей на класс (палитра + разнообразие меток)
  full     5 x 3 инверсии E3+A2, метрики, store, карточка
  refine   500-шаговая полировка победителей: --pick 0:975,1:12,2:34,3:56,4:78
  final    сохранение reconstructions_2.pth (с бэкапом baseline)
"""
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import make_grid

from ladder_experiment import (SmallCNN, invert_cfg, blur2, metrics_of,
                               POOL_SIZE, lp_dist, IMG)

torch.set_num_threads(3)
ROOT = Path(__file__).resolve().parents[1]
MODEL_PTH = ROOT / "models" / "model_traced_2.pt"
OUT_DIR = ROOT / "results" / "model_2" / "optimization"      # промежуточные результаты
A2_DIR = ROOT / "results" / "model_2" / "blur_test"         # а2test (тест λ_blur)
FINAL_PTH = ROOT / "results" / "model_2" / "final" / "reconstructions_2.pth"
OLD_PTH = ROOT / "results" / "model_2" / "baseline" / "reconstructions_2_baseline.pth"
ANCHORS_JSON = OUT_DIR / "stage2_anchors.json"
FULL_TORCH = OUT_DIR / "stage2_full.pt"
WIN_TORCH = OUT_DIR / "stage2_winners.pt"
FINAL_JSON = OUT_DIR / "stage2_final.json"
METRICS_JSON = OUT_DIR / "stage2_metrics.json"

FMNIST_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Boot", "Bag"]
CIFAR_NAMES = ["airplane", "car", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def load_model():
    traced = torch.jit.load(str(MODEL_PTH), map_location="cpu")
    model = SmallCNN(5)
    model.load_state_dict(traced.state_dict())
    model.eval()
    return model


def load_pool_full():
    """Пул (тензоры, метки, имена, название). CIFAR, если готов; иначе FMNIST."""
    from torchvision import datasets
    cands = [("CIFAR-10 test", Path("/tmp/cifar10"), datasets.CIFAR10, CIFAR_NAMES),
             ("FashionMNIST test", Path("/tmp/fmnist"), datasets.FashionMNIST, FMNIST_NAMES)]
    for pname, root, cls, names in cands:
        try:
            ds = cls(root=str(root), train=False, download=False)
        except Exception:
            continue
        tf = transforms.Compose([transforms.Resize((IMG, IMG), antialias=True),
                                 transforms.ToTensor()])
        n = min(POOL_SIZE, len(ds))
        pool, labels = {}, {}
        for i in range(n):
            img, lab = ds[i]
            pool[i] = tf(img.convert("RGB")).unsqueeze(0)
            labels[i] = int(lab)
        print(f"пул: {pname} ({n} изображений)")
        return pool, labels, names, pname
    print("пул ещё не готов — этап 2 остановлен")
    sys.exit(1)


def color_dist(k, mean_c, pool):
    return (pool[k].mean(dim=(2, 3)) - mean_c).abs().sum().item()


def cmd_a2test(pool, labels, names, pname, model):
    """Тест blur-робастного члена на классе 3: λ_blur = 0 (E3), 0.5, 1, 2."""
    old = torch.load(OLD_PTH, map_location="cpu", weights_only=True)
    ref = metrics_of(model, old[3], 3, pool)
    print("старая (SECTION 4), класс 3: " + json.dumps(ref, ensure_ascii=False))
    mean_recon = old[3].mean(dim=(2, 3))
    anchor = min(pool, key=lambda k: color_dist(k, mean_recon, pool))
    print(f"якорь E3: pool[{anchor}] ({names[labels[anchor]]})")
    xs, runs = {}, {}
    t0 = time.perf_counter()
    for lam in (0.0, 0.5, 1.0, 2.0):
        cfg = dict(tv_lam=0.1, tv_ms=True, roll=False, init_pool=anchor,
                   lpips_anchor=anchor, lpips_lam=0.5, quant_lam=0.1,
                   blur_lam=lam, steps=1500)
        x = invert_cfg(model, 3, 1500, 0, cfg, pool)
        m = metrics_of(model, x, 3, pool)
        m["lpips_anchor"] = lp_dist(x, pool[anchor]).item()
        m["blur_lam"] = lam
        xs[lam], runs[f"blur{lam}"] = x, m
        print(f"  λ_blur={lam}: " + json.dumps(m, ensure_ascii=False), flush=True)
    row = torch.cat([xs[0.0], xs[0.5], xs[1.0], xs[2.0], pool[anchor]], dim=0)
    grid = (make_grid(row, nrow=5, padding=4, pad_value=1.0) * 255).clamp(0, 255).to(torch.uint8)
    A2_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(str(A2_DIR / "a2test.png"))
    torch.save({f"blur{int(k * 10)}": v.squeeze(0) for k, v in xs.items()},
               A2_DIR / "a2test.pt")
    out = {"ref_old_class3": ref, "anchor": anchor, "runs": runs, "pool": pname,
           "minutes": (time.perf_counter() - t0) / 60}
    (A2_DIR / "a2test_metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"карточка: results/model_2/blur_test/a2test.png (λ=0, 0.5, 1, 2 + якорь); "
          f"{out['minutes']:.1f} мин")


def cmd_anchors(pool, labels, names, pname, model, per_class=3, topk=40):
    """По классу: 3 якоря из top-k по близости среднего цвета, с разными
    метками и уникальные между классами."""
    old = torch.load(OLD_PTH, map_location="cpu", weights_only=True)
    used, chosen = set(), {}
    for c in range(5):
        mean_c = old[c].mean(dim=(2, 3))
        ranked = sorted(pool, key=lambda k: color_dist(k, mean_c, pool))
        picked, seen_lab = [], set()
        for k in ranked[:topk * 2]:
            if len(picked) == per_class:
                break
            if k in used or k in picked:
                continue
            lab = labels.get(k, -1)
            if lab in seen_lab:
                continue
            picked, seen_lab = picked + [k], seen_lab | {lab}
            used.add(k)
        # страховка: если не набралось, добираем без требования к меткам
        if len(picked) < per_class:
            for k in ranked:
                if len(picked) == per_class:
                    break
                if k in picked or k in used:
                    continue
                picked, used = picked + [k], used | {k}
        chosen[c] = picked
        mean_c_rgb = tuple(round(float(v), 3) for v in mean_c.reshape(3).tolist())
        print(f"класс {c}: mean_rgb={mean_c_rgb}")
        for k in picked:
            print(f"   anchor pool[{k}] ({names[labels[k]]}), "
                  f"d_dist={color_dist(k, mean_c, pool):.3f}")
    ANCHORS_JSON.write_text(json.dumps({str(c): v for c, v in chosen.items()},
                                       indent=2), encoding="utf-8")
    print(f"сохранено: {ANCHORS_JSON}")


def cmd_full(pool, labels, names, pname, model, steps, blur):
    """5 x 3 инверсии E3+A2 (старт из якоря, LPIPS-якорь, blur-робастный член)."""
    anchors = {int(k): v for k, v in json.loads(ANCHORS_JSON.read_text()).items()}
    t0 = time.perf_counter()
    store, metrics = {}, {}
    for c in range(5):
        for a in anchors[c]:
            key = f"c{c}_a{a}"
            cfg = dict(tv_lam=0.1, tv_ms=True, roll=False, init_pool=a,
                       lpips_anchor=a, lpips_lam=0.5, quant_lam=0.1,
                       blur_lam=blur, steps=steps)
            x = invert_cfg(model, c, steps, 0, cfg, pool)
            m = metrics_of(model, x, c, pool)
            m["lpips_anchor"] = lp_dist(x, pool[a]).item()
            m["anchor_label"] = names[labels[a]] if labels else str(a)
            store[key], metrics[key] = x, m
            print(f"{key}: " + json.dumps(m, ensure_ascii=False), flush=True)
    torch.save({k: v.squeeze(0) for k, v in store.items()}, FULL_TORCH)
    rows = [torch.cat([store[f"c{c}_a{a}"] for a in anchors[c]], dim=0)
            for c in range(5)]
    grid = (make_grid(torch.cat(rows, 0), nrow=3, padding=4, pad_value=1.0)
            * 255).clamp(0, 255).to(torch.uint8)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(str(OUT_DIR / "stage2_sheet.png"))
    METRICS_JSON.write_text(json.dumps(
        {"pool": pname, "steps": steps, "blur_lam": blur,
         "anchor_order": {str(c): anchors[c] for c in anchors},
         "runs": metrics, "minutes": (time.perf_counter() - t0) / 60},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"карточка (строки=классы 0..4, столбцы=якоря): {OUT_DIR / 'stage2_sheet.png'}; "
          f"{(time.perf_counter() - t0) / 60:.1f} мин")


def parse_pick(s):
    return {int(k): int(v) for k, v in (p.split(":") for p in s.split(","))}


def cmd_refine(pool, labels, names, pname, model, pick, steps=500, blur=0.5):
    """Полировка победителей (E1): старт из кандидата, CE+BN+2·TVms+0.5·LPIPS+0.1·quant
    + blur-робастный член (иначе A2-свойство «переживает blur» теряется)."""
    d = torch.load(str(FULL_TORCH))
    final, winners = {}, {}
    for c in sorted(pick):
        a = pick[c]
        key = f"c{c}_a{a}"
        x0 = d[key].unsqueeze(0).clone()
        cfg = dict(tv_lam=0.2, tv_ms=True, roll=False, init_tensor=x0,
                   lpips_anchor=a, lpips_lam=0.5, quant_lam=0.1,
                   blur_lam=blur, steps=steps)
        x = invert_cfg(model, c, steps, 0, cfg, pool)
        m = metrics_of(model, x, c, pool)
        m["lpips_anchor"] = lp_dist(x, pool[a]).item()
        winners["r_" + key] = x
        final[str(c)] = "r_" + key
        print(f"refined {key}: " + json.dumps(m, ensure_ascii=False), flush=True)
    torch.save(winners, WIN_TORCH)
    FINAL_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"сохранено: {WIN_TORCH.name}, {FINAL_JSON.name}")


def cmd_final(pool, labels, names, pname, model, pick=None):
    """Финал: reconstructions_2.pth + карточка + метрики. pick — без доводки."""
    if pick:
        d = torch.load(str(FULL_TORCH))
        recons = {c: d[f"c{c}_a{pick[c]}"].unsqueeze(0) for c in sorted(pick)}
        anchor_of = dict(pick)
        src = "full"
    else:
        final_map = json.loads(FINAL_JSON.read_text())
        d = torch.load(str(WIN_TORCH))
        recons = {int(c): d[k] for c, k in final_map.items()}
        anchor_of = {int(c): int(k.split("a")[1]) for c, k in final_map.items()}
        src = "refined"
    if not OLD_PTH.exists():
        shutil.copy2(FINAL_PTH, OLD_PTH)
        print("бэкап старого: reconstructions_2_baseline.pth")
    exchange = {c: v.detach().cpu().clamp(0, 1).float() for c, v in recons.items()}
    torch.save(exchange, FINAL_PTH)
    print(f"сохранены реконструкции: {FINAL_PTH} (источник: {src})")
    metrics = {}
    for c in sorted(recons):
        m = metrics_of(model, recons[c], c, pool)
        m["lpips_anchor"] = lp_dist(recons[c], pool[anchor_of[c]]).item()
        metrics[f"c{c}"] = m
        print(f"c{c}: " + json.dumps(m, ensure_ascii=False))
    row = torch.cat([recons[c] for c in sorted(recons)], dim=0)
    grid = (make_grid(row, nrow=5, padding=4, pad_value=1.0) * 255).clamp(0, 255).to(torch.uint8)
    Image.fromarray(grid.permute(1, 2, 0).numpy()).save(
        str(FINAL_PTH.parent / "stage2_final_sheet.png"))
    prev = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    prev["final"] = {"source": src, "metrics": metrics, "pool": pname}
    METRICS_JSON.write_text(json.dumps(prev, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    print("карточка: results/model_2/final/stage2_final_sheet.png")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    mode, args = sys.argv[1], sys.argv[2:]
    steps, blur, pick = 1500, 0.5, None
    i = 0
    while i < len(args):
        if args[i] == "--steps":
            steps = int(args[i + 1]); i += 2
        elif args[i] == "--blur":
            blur = float(args[i + 1]); i += 2
        elif args[i] == "--pick":
            pick = parse_pick(args[i + 1]); i += 2
        else:
            i += 1
    pool, labels, names, pname = load_pool_full()
    model = load_model()
    if mode == "a2test":
        cmd_a2test(pool, labels, names, pname, model)
    elif mode == "anchors":
        cmd_anchors(pool, labels, names, pname, model)
    elif mode == "full":
        cmd_full(pool, labels, names, pname, model, steps, blur)
    elif mode == "refine":
        if not pick:
            print("нужен --pick 0:975,1:12,2:34,3:56,4:78"); return
        cmd_refine(pool, labels, names, pname, model, pick, steps=500)
    elif mode == "final":
        cmd_final(pool, labels, names, pname, model, pick)
    else:
        print("неизвестный режим:", mode)


if __name__ == "__main__":
    main()




"""Сохранить E3 (лучший рендер) и его LPIPS-якорь для сравнения, 512 px."""
from pathlib import Path

from PIL import Image

from ladder_experiment import (SmallCNN, invert_cfg, load_natural_pool, blur2,
                               metrics_of, POOL_SIZE)
import torch
import json

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(3)
traced = torch.jit.load(str(ROOT / "models" / "model_traced_2.pt"), map_location="cpu")
model = SmallCNN(5)
model.load_state_dict(traced.state_dict())
model.eval()
pool = load_natural_pool()

old_recon = torch.load(ROOT / "results" / "model_2" / "baseline" / "reconstructions_2_baseline.pth",
                       map_location="cpu", weights_only=True)
mean_recon = old_recon[3].mean(dim=(2, 3))
anchor = min(pool, key=lambda k: (pool[k].mean(dim=(2, 3)) - mean_recon).abs().sum().item())
print("anchor:", anchor)

cfg = dict(tv_lam=0.1, tv_ms=True, roll=False, init_pool=anchor,
           lpips_anchor=anchor, lpips_lam=0.5, quant_lam=0.1, steps=1000)
x = invert_cfg(model, 3, 1000, 0, cfg, pool)
print(json.dumps(metrics_of(model, x, 3, pool), ensure_ascii=False))


def big(t, n=512):
    im = Image.fromarray((t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8"))
    return im.resize((n, n), Image.NEAREST)


left, right = big(x), big(pool[anchor])
canvas = Image.new("RGB", (left.width * 2, left.height))
canvas.paste(left, (0, 0))
canvas.paste(right, (left.width, 0))
out = ROOT / "results" / "model_2" / "ladder" / "ladder3_e3_vs_anchor.png"
out.parent.mkdir(parents=True, exist_ok=True)
canvas.save(str(out))
print(f"saved {out} (слева E3, справа якорь)")

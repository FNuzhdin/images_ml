"""Парсинг restore_model_2.log: уверенность всех перезапусков + статистика по классам."""
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
lines = open(ROOT / "results" / "model_2" / "baseline" / "restore_model_2.log",
             encoding="utf-8").read().splitlines()
current = None
data = defaultdict(list)
for ln in lines:
    m = re.search(r"Инвертирование класса (\d)", ln)
    if m:
        current = int(m.group(1))
        continue
    m = re.search(r"перезапуск\s*(\d+)/20\s+conf=([\d.]+)", ln)
    if m and current is not None:
        data[current].append((int(m.group(1)), float(m.group(2))))

assert all(len(data[c]) == 20 for c in range(5)), {c: len(data[c]) for c in range(5)}

print("| Перезапуск | Класс 0 | Класс 1 | Класс 2 | Класс 3 | Класс 4 |")
print("|---:|---:|---:|---:|---:|---:|")
for r in range(1, 21):
    row = [f"{data[c][r-1][1]:.4f}" for c in range(5)]
    print(f"| {r} | " + " | ".join(row) + " |")

print()
for c in range(5):
    vals = [v for _, v in data[c]]
    best = max(vals)
    best_idx = vals.index(best) + 1
    n999 = sum(1 for v in vals if v >= 0.999)
    sv = sorted(vals)
    median = (sv[9] + sv[10]) / 2
    print(f"класс {c}: best={best:.4f} (рестарт {best_idx})  >=0.999: {n999}/20  "
          f"median={median:.4f}  min={min(vals):.4f}  max={max(vals):.4f}  "
          f"первый_рестарт={vals[0]:.4f}")

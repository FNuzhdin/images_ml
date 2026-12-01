"""Быстрый smoke-тест пайплайн restore_model_2 (1 рестарт × 100 шагов).

Вывод save_results (обменный файл, карточка, метрики, фильтры) перенаправляется
в временный каталог, чтобы не затереть сохранённые baseline-артефакты.
"""
import tempfile
from pathlib import Path

import torch

import restore_model_2 as r

m = r.load_native_model(r.MODEL_PATH)

with tempfile.TemporaryDirectory() as td:
    # run_full_attack на шаге 1 пишет PNG фильтров — перенаправляем ДО запуска
    tmp = Path(td)
    r.RECON_PTH_PATH = tmp / "reconstructions_2.pth"
    r.FILTERS_PNG_PATH = tmp / "filters.png"
    r.RECON_PNG_PATH = tmp / "recon.png"
    r.METRICS_JSON_PATH = tmp / "metrics.json"
    rec, sens = r.run_full_attack(m, n_restarts=1, steps=100)
    r.save_results(rec, sens)

    # Проверка обменного файла
    loaded = torch.load(r.RECON_PTH_PATH, map_location="cpu", weights_only=True)
    assert set(loaded) == set(range(5)) and all(type(k) is int for k in loaded)
    for k, v in loaded.items():
        assert v.shape == (1, 3, 64, 64) and v.min() >= 0 and v.max() <= 1, (k, v.shape, v.min().item(), v.max().item())
print("SMOKE OK: обменный файл валиден")

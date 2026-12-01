"""Быстрый smoke-тест пайплайн restore_model_2 (1 рестарт × 100 шагов)."""
import restore_model_2 as r

m = r.load_native_model(r.MODEL_PATH)
rec, sens = r.run_full_attack(m, n_restarts=1, steps=100)
r.save_results(rec, sens)

# Проверка обменного файла
loaded = __import__("torch").load(r.RECON_PTH_PATH, map_location="cpu", weights_only=True)
assert set(loaded) == set(range(5)) and all(type(k) is int for k in loaded)
for k, v in loaded.items():
    assert v.shape == (1, 3, 64, 64) and v.min() >= 0 and v.max() <= 1, (k, v.shape, v.min().item(), v.max().item())
print("SMOKE OK: обменный файл валиден")

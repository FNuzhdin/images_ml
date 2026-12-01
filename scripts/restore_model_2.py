"""
SECTION 4 (Lab_3_Image_restoration.ipynb) — восстановление обучающих изображений
модели другой команды models/model_traced_2.pt.

Пайплайн повторяет ячейки 4.1–4.6 основного ноутбука:
  1. визуализация фильтров первого слоя;
  2–4. градиентная инверсия (базовая и с сопоставлением BatchNorm)
       с множественными случайными перезапусками;
  5. чувствительность уверенности к шуму;
  6. полный пайплайн атаки + сохранение результатов.

Техническая оговорка: файл модели — TorchScript. В загруженном
ScriptModule недоступны forward-хуки (функция batchnorm_layers из
ноутбука на это прямо указывает), поэтому сеть SmallCNN из SECTION 2
восстанавливается нативно из state_dict того же файла; перед инверсией
проверяется, что выходы обеих копий совпадают.
"""

import random
from contextlib import contextmanager, ExitStack
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid

# ── Global config (как в настройках Lab_3) ─────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(3)  # Настройка контрольного запуска на CPU.

IMG_SIZE = 64
NUM_CLASSES = 5
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model_traced_2.pt"
OUTPUT_DIR = ROOT / "results" / "model_2" / "baseline"
RECON_PTH_PATH = OUTPUT_DIR / "reconstructions_2.pth"
FILTERS_PNG_PATH = OUTPUT_DIR / "model_traced_2_filters.png"
RECON_PNG_PATH = OUTPUT_DIR / "reconstructions_2.png"
METRICS_JSON_PATH = OUTPUT_DIR / "restore_model_2_metrics.json"
CLASS_NAMES = [str(i) for i in range(NUM_CLASSES)]


# ── Ячейка 2.1 : Архитектура нейросети (для нативного восстановления) ──
class SmallCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        self.features = nn.Sequential(
            # Блок 1
            nn.Conv2d(3, 32, 3, padding=1),   # [B, 32, 64, 64]
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                   # [B, 32, 32, 32]

            # Блок 2
            nn.Conv2d(32, 64, 3, padding=1),  # [B, 64, 32, 32]
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                   # [B, 64, 16, 16]

            # Блок 3
            nn.Conv2d(64, 128, 3, padding=1), # [B, 128, 16, 16]
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                   # [B, 128, 8, 8]

            # Блок 4
            nn.Conv2d(128, 256, 3, padding=1),# [B, 256, 8, 8]
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),           # [B, 256, 4, 4]
        )

        self.flatten   = nn.Flatten()          # [B, 4096]
        self.penultimate = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_embedding=False):
        x   = self.features(x)
        x   = self.flatten(x)
        emb = self.penultimate(x)
        out = self.classifier(emb)
        if return_embedding:
            return out, emb
        return out


def load_native_model(path):
    """Восстанавливает нативную SmallCNN из TorchScript-файла и проверяет её."""
    traced = torch.jit.load(str(path), map_location=DEVICE).eval()
    native = SmallCNN(num_classes=NUM_CLASSES).to(DEVICE)
    native.load_state_dict(traced.state_dict())  # ключи/формы уже сверены
    native.eval()

    with torch.inference_mode():
        probe = torch.rand(4, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        out_t = traced(probe)
        out_n = native(probe)
        max_diff = (out_t - out_n).abs().max().item()
    assert max_diff == 0.0, f"Выходы не совпадают: max diff = {max_diff}"

    num_batches = [
        m.num_batches_tracked.item()
        for m in native.modules() if isinstance(m, nn.BatchNorm2d)
    ]
    print(f"Нативная модель восстановлена. Max |diff| выходов = {max_diff}")
    print(f"num_batches_tracked BN-слоёв: {num_batches}")
    return native


# ── Ячейка 4.1 : Визуализация фильтров первого слоя ───────────────
def visualize_first_layer(model, max_filters=32):
    """
    Прямая визуализация изученных свёрточных фильтров.
    При наличии всего 5 обучающих изображений фильтры часто фиксируют
    фрагменты / цветовые палитры этих изображений.
    """
    weights = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d) or getattr(module, "original_name", None) == "Conv2d":
            weights = module.weight.detach().cpu()
            break

    if weights is None:
        print("Визуализация пропущена: первый свёрточный слой недоступен.")
        return

    n = min(max_filters, weights.shape[0])
    weights = weights[:n]

    # Нормализация каждого фильтра независимо в диапазон [0, 1]
    w_min = weights.view(n, -1).min(1)[0].view(n, 1, 1, 1)
    w_max = weights.view(n, -1).max(1)[0].view(n, 1, 1, 1)
    weights = (weights - w_min) / (w_max - w_min + 1e-8)

    grid = make_grid(weights, nrow=8, padding=2)
    plt.figure(figsize=(14, 6))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.title("Фильтры первого свёрточного слоя\n"
              "(ищет цветовые пятна, соответствующие обучающим изображениям)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(FILTERS_PNG_PATH, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"  сохранено: {FILTERS_PNG_PATH}")


# ── Ячейка 4.2 : Градиентная инверсия ──────────────────────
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
        # Дочерние слои могут иметь собственный режим (например, замороженный BatchNorm).
        for module, training in modes:
            module.training = training


def total_variation(x):
    tv_h = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    tv_w = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return tv_h + tv_w


def invert_class_basic(model, target_class,
                        image_shape=(1, 3, IMG_SIZE, IMG_SIZE),
                        steps=3000, lr=0.02,
                        lambda_l2=1e-3, lambda_tv=5e-3,
                        verbose=True):
    """
    Чистая градиентная инверсия — без сопоставления BN.
    Оптимизация случайного шумового изображения для максимизации P(target_class | x).
    """
    with temporary_eval(model):
        x         = torch.empty(image_shape).uniform_(0, 1).to(DEVICE)
        x         = x.requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

        best_x, best_loss = None, float("inf")

        for step in range(steps):
            optimizer.zero_grad()

            # Случайный сдвиг предотвращает сеточные артефакты
            sx = torch.randint(-2, 3, (1,)).item()
            sy = torch.randint(-2, 3, (1,)).item()
            xj = torch.roll(x, shifts=(sx, sy), dims=(2, 3))

            logits   = model(xj)
            cls_loss = F.cross_entropy(logits, torch.tensor([target_class]).to(DEVICE))
            reg_l2   = lambda_l2 * torch.norm(x)
            reg_tv   = lambda_tv * total_variation(x)
            loss     = cls_loss + reg_l2 + reg_tv

            value = loss.item()
            if value < best_loss:
                best_loss = value
                best_x = x.detach().clone()

            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                x.clamp_(0, 1)

            if verbose and step % 600 == 0:
                conf = torch.softmax(logits, 1)[0, target_class].item()
                print(f"  шаг {step:4d}  loss={loss.item():.4f}  "
                      f"conf={conf:.4f}")

        return best_x  # [1, 3, H, W]


# ── Ячейка 4.3 : Инверсия с сопоставлением BN-статистики ──────────────
def batchnorm_layers(model):
    if isinstance(model, torch.jit.ScriptModule):
        raise ValueError("В загруженной TorchScript-модели недоступны хуки входных активаций BatchNorm.")
    layers = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    if not layers or any(layer.running_mean is None or layer.running_var is None for layer in layers):
        raise ValueError("Для сопоставления нужны слои BatchNorm2d с накопленным средним и дисперсией.")
    return layers


def invert_class_bn(model, target_class,
                    image_shape=(1, 3, IMG_SIZE, IMG_SIZE),
                    steps=3000, lr=0.02,
                    lambda_bn=10.0, lambda_tv=5e-3,
                    verbose=True):
    """
    Градиентная инверсия, усиленная сопоставлением статистики BatchNorm.
    Заставляет промежуточные активации соответствовать сохраненным среднему/дисперсии
    каждого слоя BN — очень сильный дополнительный сигнал.
    """
    bn_layers = batchnorm_layers(model)

    # Хуки для захвата признаков до BN
    captured = {}

    def make_hook(key):
        def hook(module, inp, out):
            captured[key] = inp[0]   # входные данные (еще не нормализованные)
        return hook

    with ExitStack() as stack:
        stack.enter_context(temporary_eval(model))
        for i, bn in enumerate(bn_layers):
            stack.enter_context(bn.register_forward_hook(make_hook(i)))

        x         = torch.empty(image_shape).uniform_(0, 1).to(DEVICE)
        x         = x.requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

        best_x, best_loss = None, float("inf")

        for step in range(steps):
            optimizer.zero_grad()
            captured.clear()

            sx = torch.randint(-2, 3, (1,)).item()
            sy = torch.randint(-2, 3, (1,)).item()
            xj = torch.roll(x, shifts=(sx, sy), dims=(2, 3))

            logits   = model(xj)
            cls_loss = F.cross_entropy(logits, torch.tensor([target_class]).to(DEVICE))

            # Сопоставление BN: принудительное приведение текущей статистики батча к сохраненной статистике обучения
            bn_loss = 0.0
            for i, bn in enumerate(bn_layers):
                if i not in captured:
                    raise ValueError(f"Отсутствуют входные активации слоя BatchNorm {i}.")
                feat      = captured[i]
                curr_mean = feat.mean(dim=[0, 2, 3])
                curr_var  = feat.var(dim=[0, 2, 3])
                bn_loss  += F.mse_loss(curr_mean, bn.running_mean)
                bn_loss  += F.mse_loss(curr_var,  bn.running_var)

            reg_tv = lambda_tv * total_variation(x)
            loss   = cls_loss + lambda_bn * bn_loss + reg_tv

            value = loss.item()
            if value < best_loss:
                best_loss = value
                best_x = x.detach().clone()

            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                x.clamp_(0, 1)

            if verbose and step % 600 == 0:
                conf = torch.softmax(logits, 1)[0, target_class].item()
                print(f"  шаг {step:4d}  loss={loss.item():.4f}  "
                      f"conf={conf:.4f}  bn_loss={bn_loss.item():.4f}")

    return best_x


# ── Ячейка 4.4 : Множественные случайные перезапуски ──────────────────────
def invert_with_restarts(model, target_class,
                          n_restarts=20, steps=2000,
                          use_bn=True, verbose=False):
    """
    Запуск инверсии n_restarts раз с различными начальными значениями шума.
    Сохраняется реконструкция с наибольшей уверенностью softmax.
    """
    invert_fn = invert_class_bn if use_bn else invert_class_basic
    best_conf, best_img = -1, None

    print(f"Запуск {n_restarts} перезапусков для класса {target_class} "
          f"({'BN' if use_bn else 'базовый'}) …")

    for r in range(n_restarts):
        torch.manual_seed(r)
        img = invert_fn(model, target_class, steps=steps, verbose=verbose)
        with torch.no_grad():
            conf = torch.softmax(model(img.to(DEVICE)), 1)[0, target_class].item()
        if conf > best_conf:
            best_conf = conf
            best_img  = img
        print(f"  перезапуск {r+1:2d}/{n_restarts}  conf={conf:.4f}  "
              f"лучший_на_данный_момент={best_conf:.4f}")

    print(f"  → Лучшая уверенность: {best_conf:.4f}")
    return best_img


# ── Ячейка 4.5 : Чувствительность уверенности к шуму ─────────────
def confidence_noise_sensitivity(model, image, target_class,
                     epsilon=0.02, n_samples=100):
    """
    Измеряет среднюю разность P(класс | исходное) − P(класс | зашумлённое).
    """
    model.eval()
    image = image.to(DEVICE)

    with torch.no_grad():
        base_conf = torch.softmax(
            model(image.unsqueeze(0) if image.dim() == 3 else image), 1
        )[0, target_class].item()

    drops = []
    for _ in range(n_samples):
        noise     = torch.randn_like(image) * epsilon
        perturbed = (image + noise).clamp(0, 1)
        with torch.no_grad():
            conf = torch.softmax(
                model(perturbed.unsqueeze(0) if perturbed.dim() == 3
                      else perturbed), 1
            )[0, target_class].item()
        drops.append(base_conf - conf)

    avg_drop = float(np.mean(drops))
    return {
        "base_confidence": base_conf,
        "avg_perturbation_drop": avg_drop,
    }


# ── Ячейка 4.6 : Полный комбинированный пайплайн ─────────────────
def run_full_attack(model, num_classes=NUM_CLASSES,
                    n_restarts=20, steps=2500):
    print("=" * 60)
    print(" ПОЛНЫЙ ПАЙПЛАЙН АТАКИ")
    print("=" * 60)

    # Шаг 1: Проверка — фильтры первого слоя
    print("\n[Шаг 1] Визуализация фильтров первого слоя …")
    visualize_first_layer(model)

    # Шаги 2–4: BN-инверсия + перезапуски для каждого класса
    reconstructions = {}
    for cls in range(num_classes):
        print(f"\n[Шаг 2-4] Инвертирование класса {cls} ({CLASS_NAMES[cls]}) …")
        best = invert_with_restarts(model, cls,
                                    n_restarts=n_restarts,
                                    steps=steps,
                                    use_bn=True)
        reconstructions[cls] = best

    print("\n[Шаг 5] Чувствительность уверенности к шуму (σ = 0.02, 100 проб)")
    print(f"{'Класс':<8} {'P до шума':>10} {'Средняя разность P':>20}")
    sensitivity = {}
    for cls, img in reconstructions.items():
        result = confidence_noise_sensitivity(model, img, cls)
        sensitivity[cls] = result
        print(f"  {cls:<6} {result['base_confidence']:>10.4f} "
              f"{result['avg_perturbation_drop']:>20.6g}")

    return reconstructions, sensitivity


def save_results(reconstructions, sensitivity):
    """Сохраняет обменный файл, контактную карточку и метрики."""
    import json

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Обменный формат из plan.md / EVAL.ipynb: dict {int 0..4: RGB-тензор [0,1]}
    exchange = {
        cls: reconstructions[cls].detach().cpu().clamp(0, 1).float()
        for cls in range(NUM_CLASSES)
    }
    torch.save(exchange, RECON_PTH_PATH)
    print(f"\nСохранены реконструкции: {RECON_PTH_PATH}")

    # Контактная карточка 5 реконструкций
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(15, 3.2))
    for cls, ax in enumerate(axes):
        conf = sensitivity[cls]["base_confidence"]
        ax.imshow(reconstructions[cls].squeeze(0).permute(1, 2, 0).cpu().numpy())
        ax.set_title(f"Class {cls}\nP({cls}) = {conf:.3f}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Reconstructions of models/model_traced_2.pt "
                 "(BN-matching gradient inversion, 20 restarts × 2500 steps)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(RECON_PNG_PATH, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Сохранена карточка: {RECON_PNG_PATH}")

    metrics = {
        "model": str(MODEL_PATH),
        "num_classes": NUM_CLASSES,
        "n_restarts": 20,
        "steps": 2500,
        "use_bn": True,
        "lr": 0.02,
        "lambda_bn": 10.0,
        "lambda_tv": 5e-3,
        "final_confidence": {
            str(cls): sensitivity[cls]["base_confidence"] for cls in range(NUM_CLASSES)
        },
        "noise_sensitivity": {
            str(k): v for k, v in sensitivity.items()
        },
    }
    METRICS_JSON_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Сохранены метрики: {METRICS_JSON_PATH}")


def main():
    import time
    t_start = time.perf_counter()
    print(f"Using device: {DEVICE}")
    print(f"Модель: {MODEL_PATH}")

    model = load_native_model(MODEL_PATH)
    reconstructions, sensitivity = run_full_attack(model, n_restarts=20, steps=2500)
    save_results(reconstructions, sensitivity)

    dt = time.perf_counter() - t_start
    print(f"\nГотово за {dt / 60:.1f} мин.")


if __name__ == "__main__":
    main()

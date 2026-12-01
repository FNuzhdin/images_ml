# Структура лабораторной работы № 3

| Каталог | Файлы и их назначение |
| --- | --- |
| Корень проекта | [Lab_3_Image_restoration.ipynb](Lab_3_Image_restoration.ipynb) — обучение модели и восстановление изображений. [EVAL.ipynb](EVAL.ipynb) — сравнение реконструкций с оригиналами. [requirements-stage1.txt](requirements-stage1.txt) и [requirements-eval.txt](requirements-eval.txt) — зависимости для обучения и оценки соответственно. |
| [models/](models/) | [model_traced_1.pt](models/model_traced_1.pt) и [model_traced_2.pt](models/model_traced_2.pt) — TorchScript-модели первой и второй команд соответственно. |
| [scripts/](scripts/) | `restore_model_2.py` — базовое восстановление изображений по второй модели. `smoke_test_restore.py` — короткий проверочный прогон. `ladder_experiment.py` — сравнение вариантов восстановления. `save_e3.py` — сохранение изображения варианта E3 рядом с образцом для сравнения. `stage2_optimize.py` — подбор образцов и оптимизация реконструкций. |
| [scripts/diagnostics/](scripts/diagnostics/) | `inspect_model2.py` — проверка архитектуры и весов модели. `benchmark_inversion.py` — замер времени инверсии. `diagnose_detail.py` — проверка чувствительности модели к деталям реконструкций. `parse_log.py` — сводка по журналу восстановления. `verify_recon_2.py` — проверка формата итогового файла. |
| [scripts/__pycache__/](scripts/__pycache__/) | Кэш Python для модулей `restore_model_2`, `ladder_experiment` и `stage2_optimize` (файлы `.pyc`). |
| [test/](test/) | `distortion_test_model.ipynb` — ноутбук для просмотра изображений и предсказанных моделью классов. |
| [docs/](docs/) | `plan.md` — план работы. `report_stage1.md` — отчёт об обучении своей модели. `report_model_traced_2.md` — отчёт о восстановлении по второй модели. `optimization_model_2.md` — описание экспериментов по улучшению реконструкций. |
| [results/model_2/](results/model_2/) | Результаты восстановления по модели второй команды, сгруппированные по этапам. |

## Результаты в `results/model_2/`

| Каталог | Файлы и их назначение |
| --- | --- |
| [baseline/](results/model_2/baseline/) | Базовые реконструкции `reconstructions_2_baseline.pth`, их изображение `reconstructions_2.png`, фильтры `model_traced_2_filters.png`, метрики `restore_model_2_metrics.json` и журнал `restore_model_2.log`. |
| [ladder/](results/model_2/ladder/) | Сравнение вариантов восстановления для класса 3. Изображения — `ladder3_sheet.png` и `ladder3_e3_vs_anchor.png`, метрики — `ladder3_metrics.json`, журналы — `ladder3.log` и `ladder3_e3.log`. |
| [blur_test/](results/model_2/blur_test/) | Эксперимент с размытием. Тензоры — `a2test.pt`, изображение — `a2test.png`, журнал — `a2test.log`. |
| [optimization/](results/model_2/optimization/) | Подбор образцов и оптимизация по пяти классам. Индексы образцов — `stage2_anchors.json`, тензоры вариантов — `stage2_full.pt` и `stage2_winners.pt`, выбор по классам — `stage2_final.json`. Сравнение вариантов — `stage2_metrics.json` и `stage2_sheet.png`, журналы — `anchors.log`, `full.log` и `refine.log`. |
| [final/](results/model_2/final/) | [reconstructions_2.pth](results/model_2/final/reconstructions_2.pth) — итоговые реконструкции для обмена, `stage2_final_sheet.png` — сводное изображение, `final.log` — журнал итогового запуска. |

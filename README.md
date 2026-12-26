# Chatty CV Solution

Офлайн-решение тестового задания Chatty CV Engineer под **Raspberry Pi 5 (`linux/arm64`)**: 6 из 6 выполненных задач на чистом `numpy + opencv-python-headless + onnxruntime` (без `torch`/`timm`/`sklearn`).

## Результаты на `test`

| Задача | Статус | `task points` | Время (`x86_64` CPU) |
|---|---|---|---|
| **ASD (`av`)** | **7/7 PASS** | **8.47 / 10** | `0.162x RT` (1 поток) |
| **ASD (`v`)** | **7/7 PASS** | **7.86 / 10** | `0.081x RT` (1 поток) |
| **Age** | **5/5 PASS** | **7.56 / 10** | `4.01 ms/face` (1 поток) |
| **Mood** | **3/4 PASS (main PASS)** | **5.84 / 10** | `6.07 ms/face` (1 поток) |
| **Gestures** | **3/3 PASS** | **9.06 / 10** | `8.92 ms/img` (1 поток) |
| **Pose** | **2/2 PASS** | **9.33 / 10** (`9.36` arm64) | `65.80 ms/img` (2 потока) |
| **Notebook** | **2/2 PASS** | **9.13 / 10** | `146.10 ms/sheet` (2 потока) |
| Teach / Lips | не реализованы | `exit 3` | - |

## Структура

- `solution/` — `Dockerfile`, диспетчер `/solution/run`, 6 модулей инференса (`tasks/`).
- `submission_bundle/results.md` — полный отчёт, метрики, анализ ошибок и аудит лицензий.
- `submission_bundle/TRAINING.md` — все датасеты и предобученные веса.
- `submission_bundle/*.csv`, `submission_bundle/pose.json` — финальные ответы на `test`.
- **Releases -> `v1.0`** — готовый офлайн-образ `solution.tar.gz` (`526 МБ`, `linux/arm64`, лимит `3 ГБ`).

## Запуск

    docker load < solution.tar.gz
    docker run --rm --network none --read-only --tmpfs /tmp:size=2g \
      -v /path/to/input:/in:ro -v /path/to/out:/out \
      chatty-cv-solution:latest /solution/run <task> /in /out/<file> [--variant av|v]

Задачи: `asd` (`--variant av|v`), `age`, `mood`, `gestures`, `pose`, `notebook` (`teach` и `lips` завершаются с кодом `3`).

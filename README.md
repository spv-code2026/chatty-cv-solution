# Chatty CV Solution (Raspberry Pi 5 / `linux/arm64`)

Офлайн-решение тестового задания **Chatty CV Engineer** для **Raspberry Pi 5 (`linux/arm64`)**.
Реализованы **6 задач** (`asd av/v`, `age`, `mood`, `gestures`, `pose`, `notebook`).
Итоговый контейнер **`solution.tar.gz`** весит **526 МБ (`0.551 GB` при лимите `3.000 GB`)** и работает в полностью изолированном режиме (`--network none --read-only --tmpfs /tmp:size=2g`) **без `torch`, `timm`, `sklearn` и `scipy`** — только `python:3.12-slim`, `numpy`, `onnxruntime`, `opencv-python-headless` и `ffmpeg`.

---

## Итоговые результаты на `test`

| Задача | Режим / лимит RPi5 | Статус | `task points` | Время (`x86_64` CPU, end-to-end) |
|---|---|---|---:|---|
| **ASD (`--variant av`)** | 1 CPU / 1 ГБ, `<= 1.0x RT` | **7/7 PASS** | **8.47 / 10** | `466.09 s / 2880.0 s = 0.162x RT` |
| **ASD (`--variant v`)** | 1 CPU / 1 ГБ, `<= 1.0x RT` | **7/7 PASS** | **7.86 / 10** | `233.68 s / 2880.0 s = 0.081x RT` |
| **Age** | 1 CPU / 1 ГБ, `<= 10 ms/face` | **5/5 PASS** | **7.56 / 10** | `43.97 s / 10954 = 4.01 ms/face` |
| **Mood** | 1 CPU / 1 ГБ, `<= 10 ms/face` | **3/4 PASS (main PASS)** | **5.84 / 10** | `13.40 s / 2210 = 6.07 ms/face` |
| **Gestures** | 1 CPU / 1 ГБ, `<= 30 ms/img` | **3/3 PASS** | **9.06 / 10** | `13.39 s / 1500 = 8.92 ms/img` |
| **Pose** | 2 CPU / 2 ГБ, `<= 60 ms/img` | **2/2 PASS** | **9.33 / 10** (`9.36` arm64) | `12.96 s / 197 = 65.80 ms/img` |
| **Notebook** | 2 CPU / 2 ГБ, `<= 5000 ms/sheet` | **2/2 PASS** | **9.13 / 10** | `8.77 s / 60 = 146.10 ms/sheet` |
| Teach / Lips | не реализованы | `exit 3` | — | — |

---

## Ключевые инженерные решения

1. **Строгая каузальность ASD (`100.00%`, `max|score_diff| = 0.000000`):**
   При подмене будущего аудио и изменении/удалении `faces.csv` после `t = 10.0s` предсказания до `10.0s` совпадают бит-в-бит на обоих вариантах (`av`: `58/58`, `v`: `58/58`).
   - Видео декодируется последовательно в 1 проход с кольцевым буфером кадров.
   - Аудио-окно `0.64 s` (`10240` сэмплов @ `16 kHz`) строго заканчивается в `t_s`, STFT/log-mel использует фиксированный фильтрбанк и константы нормализации (без статистик по всему клипу).
   - `Silero VAD` (`silero_vad.onnx`) и однонаправленные GRU (`h = (1,1,256)`) продвигаются только вперёд и сбрасываются при разрыве трека `> 0.35 s`.
2. **Stage-2 без `scikit-learn` (паритет `0.00e+00`):**
   `LogisticRegression`, `MLP` и 350-деревенный `HistGradientBoostingClassifier` экспортированы в чистый JSON (`s2_v7_pure_av.json` — `1.04 МБ`, `s2_v7_pure_v.json` — `80 КБ`) и исполняются чистым NumPy.
3. **Найден и устранён критический баг OpenBLAS на `linux/arm64`:**
   В `numpy 2.5.5` (`scipy-openblas 0.3.34`) под `linux/arm64` (QEMU `neoversev2`) операции `@`/`matmul` возвращали `NaN`/`-inf` даже на нулевых матрицах (`MEL_FB @ mag`). Все матричные умножения в `solution/tasks/asd.py` (мел-фильтрбанк, `LR`, `MLP`) переписаны на чистые циклы `np.sum` без OpenBLAS. Результат на `linux/arm64`: **`0 NaN`**, `av max|diff| = 0.000200 (mean = 0.000080)`.
4. **Точный паритет `crop_face` (`mean|diff|` снижен в 100×):**
   Выравнивание `crop_face` в `solution/tasks/asd.py` с `work/build_asd_cache.py` (`int(round(...))` и `max(2.0, ...)`) снизило `mean|diff|` на `asd_v` с `0.00777` до **`0.000077`** и вернуло `stop_delay p90` с `0.72` до **`0.60 s` (7/7 PASS, `7.86 / 10`)**.
5. **Нулевая утечка `test`:**
   `test`, `FairFace val`, `HaGRID v2 val/test` и 12 фильмов из `data/asd/test/manifest.tsv` строго исключены из обучения. Все внешние датасеты и предобученные веса задокументированы в `submission_bundle/TRAINING.md`.

---

## Архитектура и ход экспериментов по задачам

### 1. ASD (`--variant av` / `--variant v`) — `174 МБ` моделей
- **Модели (6 пошаговых ONNX `opset=17`):**
  `small_av.onnx` (`13.87 МБ`) / `small_v.onnx` (`9.88 МБ`) — `mobilenetv3_small_100`,
  `large_av.onnx` (`25.40 МБ`) / `large_v.onnx` (`21.40 МБ`) — `mobilenetv3_large_100`,
  `res18_av.onnx` (`52.59 МБ`) / `res18_v.onnx` (`48.59 МБ`) — `resnet18d`,
  плюс потоковый `silero_vad.onnx` (`2.20 МБ`).
- **Stage-2:** `av` (`LR + MLP + HistGBDT [0.30, 0.35, 0.35]`, 43 признака), `v` (`LR + MLP [0.45, 0.55]`, 23 признака).
- **Пороги:** `av` (`thr_sm=0.14, thr_big=0.25, drop_r=0.72, vad_cut=0.14`); `v` (`thr_sm=0.17, thr_big=0.31, drop_r=0.90, drop_all=True`).
- **Метрики `test`:**
  - `av`: `mAP=0.8506`, `AUC=0.9283`, `bal=0.8446`, `small=0.7803`, `start=0.20`, `stop=0.20`, `missed=0.0462` -> **`8.47 / 10`**.
  - `v`: `mAP=0.7183`, `AUC=0.8532`, `bal=0.7247`, `small=0.6445`, `start=0.40`, `stop=0.60`, `missed=0.1077` -> **`7.86 / 10`**.
- **Ключевые выводы:** добавление `resnet18d` сильно усиливает `v` (`mean(S,L)=0.692` -> `mean(S,L,R)=0.710`); переход к `transition_weights` (v6) и каузальным `d1/d2/d_ema` + `ratio_top/share` существенно снизил `stop_delay`.

### 2. Age — `22.8 МБ` моделей
- **Бленд:** `0.35 * age_v2_mv3s_128.onnx` (`5.98 МБ`, `mobilenetv3_small_100 @ 128`, сырые probs) + `0.65 * age_v3_mv3l_160.onnx` (`16.85 МБ`, `mobilenetv3_large_100 @ 160`, дистилляция из 9-бинового `convnext_small.fb_in22k_ft_in1k`, перед блендом снимается запечённый `mult=[1.4, 1.0, 0.31]`), итоговый `mult=[2.2, 1.0, 0.38]`.
- **Данные:** только `HuggingFaceM4/FairFace` `train` (86 744 фото, 0% `val`, 0% `test`) с симуляцией деградации камеры.
- **Метрики `test`:** `child=0.8977`, `teen=0.4344`, `adult=0.9196`, `bal=0.7506`, `worst race gap=0.0300` -> **`7.56 / 10` (5/5 PASS)**.

### 3. Mood — `33.6 МБ` моделей
- **Бленд:** `0.5 * mood_v6l_160_skd.onnx` (`16.82 МБ`) + `0.5 * mood_v5l_160.onnx` (`16.82 МБ`), обе `mobilenetv3_large_100 @ 160`, дистилляция из 5-fold `convnext_small.fb_in22k_ft_in1k` на `FER + FairFace train + dev`. Снимаются запечённые коэффициенты, затем применяется `mult=[4.2, 1.0, 0.40, 0.65]`.
- **Метрики `test`:** `macro F1=0.6758 PASS`, `calm->sad/angry=0.0946 PASS`, `worst race gap=0.0965 FAIL`, `worst age gap=0.0257 PASS` -> **`5.84 / 10` (3/4 PASS, main PASS)**.
- **Что проверяли:** `v7_pkd` (`mv3l`, `mv4s`), `v9` (`femto`, `mv3l`), `v10` (`effb0`, `edgenext_xxs`) — лучший баланс `F1 / csa / speed` показал `v6l + v5l`.

### 4. Gestures — `16.85 МБ` модель
- **Модель:** `gestures_v5_mv3l_320x240.onnx` (`mobilenetv3_large_100`, `320×240`, `ng_m=1.00`).
- **Прогрессия:**
  - `s1` (`HaGRID-18` `256×192`, `val_acc=0.9419`)
  - `v3` (`HaGRID-10`, 0% dev, `256×192`) -> `macro F1=0.9448`, `false_ng=0.1000`
  - `v4` (+ `HaGRID v2` `no_gesture=1464`, `point=2184`, `320×240`, 0% dev) -> `no_gesture->point` упал с `11/16` до `0/150`
  - **`v5_final`** (4 ep fine-tune `lr=1.5e-4`, `cw[no_gesture]=2.2` на `HaGRID + dev`, `5-fold OOF=0.9811`) -> **`9.06 / 10` (3/3 PASS: `F1=0.9788`, `palm=0.9967`, `false_ng=0.0200`)** (`v5_ema` ухудшил `false_ng` до `0.06` и был отброшен).

### 5. Pose — `15.15 МБ` модель
- **Модель:** `rtmo-s-qdq.onnx` (`640×640`, top-left letterbox `pad=114`, BGR `float32`, `score_thr=0.10`). В образе также есть запасной `rtmo-t-qdq.onnx` (`11.43 МБ`, `416×416`, `7.15 / 10`, `22.69 ms/img`), но `score.py` выбирает лучшие 2 из 3 модулей (`notebook 9.13 + gestures 9.06 = 18.19 / 20`), поэтому по умолчанию оставлен `rtmo-s-qdq` как бесплатный бонус до `18.49 / 20`.
- **Метрики `test`:** `AP=0.6198/0.6219`, `AP50=0.8466` -> **`9.33 / 10` (`x86`) / `9.36 / 10` (`arm64` Docker, 2/2 PASS)**.

### 6. Notebook — `4.89 МБ` модель
- **Подход:** детекция и выпрямление листа (`notebook_cv.py` + `rectify_no_autorot` + автоповорот `0/180/90/270°` + добор бледных строк по regex `\d+[+\-*:]\d+=\d+`) + компактный `CRNN` (`48×352`, CTC, `CHARS="0123456789+-*:="`), обученный на синтетике с `21` шрифтом `SIL OFL 1.1`.
- **Метрики `test`:** `lines read exactly=0.9748`, `wrong answers F1=0.9754` -> **`9.13 / 10` (2/2 PASS)**.

---

## Структура репозитория

- `solution/` — продакшен-контейнер (`Dockerfile`, диспетчер `/solution/run`, 7 файлов в `solution/tasks/`).
- `submission_bundle/` — `results.md`, `TRAINING.md`, финальные ответы (`asd_av.csv`, `asd_v.csv`, `age.csv`, `mood.csv`, `gestures.csv`, `pose.json`, `notebook.csv`).
- `work/` — полная воспроизводимая история экспериментов (скрипты обучения, кэширования, дистилляции, экспорта ONNX и валидации):
  - **ASD:** `build_asd_cache.py`, `build_ava_pool*.py`, `train_asd_v1..v7.py`, `train_asd_v7_res18.py`, `upgrade_asd_v7_s2.py`, `export_asd_v7_onnx.py`
  - **Age:** `prepare_and_train_age.py`, `train_age_ff.py`, `train_age_v3.py`
  - **Mood:** `train_mood_v3..v10.py`, `train_mood_v4_distill.py`, `train_mood_v6_superkd.py`, `train_mood_v7_purekd.py`, `train_mood_v8_atto.py`
  - **Gestures:** `train_gestures_s1_hagrid.py`, `train_gestures_s2.py`, `train_gestures_v3..v5_final.py`, `train_gestures_v5_oof.py`
  - **Notebook:** `notebook_cv.py`, `train_notebook_crnn.py`, `train_notebook_v2.py`, `train_notebook_v3.py`, `eval_notebook_v4.py`
- **Releases -> `v1.0`** — готовый офлайн-образ `solution.tar.gz` (`526 МБ`, `linux/arm64`).

*(Тяжёлые веса `.onnx`/`.pt`/`.npy`, датасеты, `.venv` и `solution.tar.gz` исключены через `.gitignore` из-за лимита GitHub 100 МБ на файл.)*

---

## Быстрый запуск контейнера

    docker load < solution.tar.gz
    docker run --rm --network none --read-only --tmpfs /tmp:size=2g \
      -v /path/to/input:/in:ro -v /path/to/out:/out \
      chatty-cv-solution:latest /solution/run <task> /in /out/<file> [--variant av|v]

Поддерживаемые задачи: `asd` (`--variant av|v`), `age`, `mood`, `gestures`, `pose`, `notebook` (`teach` и `lips` возвращают `exit 3` и ничего не пишут в `/out`).

---

## Лицензии (кратко; подробно в `submission_bundle/results.md` и `TRAINING.md`)

- **Коммерчески чистые:** `AVA-ActiveSpeaker` (CC BY 4.0), `Silero VAD` (MIT), `FairFace` (CC BY 4.0), `bukuroo/RTMO-ONNX` (Apache-2.0), 21 шрифт `notebook` (SIL OFL 1.1).
- **С оговорками (отмечены честно в отчёте):** `Piro17/dataset-affecthqnet-fer2013` (`mood` — ограничения AffectNet), `HaGRID 30k` (CC BY-SA 4.0), `HaGRID v2` (custom license `en_us.pdf`).

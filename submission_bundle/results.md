# Отчёт / Report

Имя / Name: Pavel
Дата / Date: 2026-12-26

## 1. Что сдано / What is submitted
| задача / task | сделано? | файл ответов на test | баллы на test (строка task points в metrics.py) |
|---|---|---|---|
| asd, вариант av | да | asd_av.csv | 8.47 (7/7 PASS) |
| asd, вариант v | да | asd_v.csv | 7.86 (7/7 PASS) |
| age | да | age.csv | 7.56 (5/5 PASS) |
| mood | да | mood.csv | 5.84 (3/4 PASS, main PASS) |
| gestures | да | gestures.csv | 9.06 (3/3 PASS) |
| pose | да | pose.json | 9.33 (x86) / 9.36 (arm64 Docker, 2/2 PASS) |
| notebook | да | notebook.csv | 9.13 (2/2 PASS) |
| teach | нет (exit 3) | - | - |
| lips | нет (exit 3) | - | - |

Образ: solution.tar.gz (chatty-cv-solution:latest, linux/arm64, 526 МБ / 0.551 GB при лимите 3.000 GB, модели 268 МБ).
Внутри образа только python:3.12-slim, numpy, onnxruntime, opencv-python-headless, libgomp1, libglib2.0-0, ffmpeg (без torch/timm/sklearn).
Offline-проверка (--network none --read-only --tmpfs /tmp:size=2g) в linux/arm64:
- teach / lips: exit 3, /out пустой.
- notebook: lines read exactly=0.9748 PASS, wrong answers F1=0.9754 PASS, task points=9.13.
- gestures: macro F1=0.9788 PASS, palm stop F1=0.9967 PASS, false on no_gesture=0.0200 PASS, task points=9.06.
- pose: AP=0.6219 PASS, AP50=0.8466 PASS, task points=9.36.
- asd / age / mood: мини-проверка в linux/arm64 (0 NaN, паритет x86 vs arm64: asd_av max|diff|=0.000200 mean=0.000080, asd_v max|diff|=0.007670 mean=0.002102). Полный прогон age/mood/asd через QEMU x86->arm64 не делался (эмуляция медленнее нативного железа в ~250-330x). В pose.py добавлен chmod 0666 на выходной pose.json (обход PermissionError при перезаписи файла хостовым metrics.py).

## 2. По каждой задаче / Per task

### asd (--variant av и --variant v)
- Подход (174 МБ): строго каузальная двухэтапная схема (numpy + cv2 + onnxruntime). Вход: 5 gray кропов лица 64x64 (offsets -0.16..-0.04, 0.0 s; pad_top=0.10, pad_bot=0.22, pad_side=0.18; int(round(...)), zero-pad), log_px = log1p(face_px)/6.0. Для av: аудио-окно 0.64 s @ 16 kHz, 40x65 log-mel (фиксированный фильтрбанк) и потоковый silero_vad.onnx (2.20 МБ).
- 6 пошаговых ONNX (opset=17, однонаправленная GRU h=(1,1,256), сброс при разрыве > 0.35 s): small_av/v (13.87/9.88 МБ), large_av/v (25.40/21.40 МБ), res18_av/v (52.59/48.59 МБ).
- Stage-2 в чистом JSON (0 расхождения со sklearn): s2_v7_pure_av.json (LR+MLP+350-tree HistGBDT, веса [0.30,0.35,0.35], 43 признака), s2_v7_pure_v.json (LR+MLP, веса [0.45,0.55], 23 признака).
- Пороги: av (thr_sm=0.14, thr_big=0.25, drop_r=0.72, vad_cut=0.14); v (thr_sm=0.17, thr_big=0.31, drop_r=0.90, drop_all=True).
- Обучение: AVA-ActiveSpeaker train (12 фильмов из manifest.tsv исключены) + dev для Stage-1 v6 (0% test). Stage-2 v7 обучен на AVA с VAD (0% dev, 0% test).
- Фикс OpenBLAS arm64: в numpy 2.5.5 (scipy-openblas 0.3.34) под linux/arm64 (QEMU neoversev2) matmul/@ давал NaN/-inf даже на нулях. Все @ в asd.py (mel, LR, MLP) переписаны на чистый np.sum без BLAS.
- Каузальность (подмена аудио и faces.csv после t=10.0s): av 58/58 (100.00%, max|score_diff|=0.000000); v 58/58 (100.00%, max|score_diff|=0.000000).
- Test (12940 строк, 120 клипов, 2880.0 с):
  - av: 8.47 (7/7 PASS) - mAP=0.8506, AUC=0.9283, bal=0.8446, small=0.7803, start=0.2000, stop=0.2000, missed=0.0462.
  - v: 7.86 (7/7 PASS) - mAP=0.7183, AUC=0.8532, bal=0.7247, small=0.6445, start=0.4000, stop=0.6000, missed=0.1077.
- Время (1 поток x86_64): av = 466.09 с (0.162x RT), v = 233.68 с (0.081x RT).

### age
- Подход (22.8 МБ): 0.35 * v2 + 0.65 * v3_raw, mult=[2.2, 1.0, 0.38]. age_v2_mv3s_128.onnx (5.98 МБ, сырые probs) + age_v3_mv3l_160.onnx (16.85 МБ, KD из 9-bin convnext_small, снятие запечённого [1.4, 1.0, 0.31]).
- Обучение: только FairFace train (86 744 фото, 0% val, 0% test) с симуляцией деградации камеры.
- Test (10954 лиц): 7.56 (5/5 PASS) - child=0.8977, teen=0.4344, adult=0.9196, bal=0.7506, race_gap=0.0300.
- Время (1 поток x86_64, end-to-end): 43.97 с / 10954 = 4.01 ms/face (0.401x лимита 10 ms).
- Ошибки/дальше: граница teen vs adult (recall teen=0.4344).

### mood
- Подход (33.6 МБ): 0.5 * v6l_raw + 0.5 * v5l_raw (две mobilenetv3_large_100 @ 160, KD из 5-fold convnext_small на FER + FairFace train + dev), mult=[4.2, 1.0, 0.40, 0.65].
- Test (2210 лиц): 5.84 (3/4 PASS, main PASS) - macro F1=0.6758, calm->sad/angry=0.0946 PASS, race_gap=0.0965 FAIL (<=0.08), age_gap=0.0257 PASS.
- Время (1 поток x86_64, end-to-end): 13.40 с / 2210 = 6.07 ms/face (0.607x лимита 10 ms).
- Ошибки/дальше: worst race gap (0.0965); нужны групповая балансировка (GroupDRO) и дистилляция в 1 быструю модель.

### gestures
- Подход (16.85 МБ): gestures_v5_mv3l_320x240.onnx (mobilenetv3_large_100, 320x240, ng_m=1.00).
- Обучение: HaGRID 30k + добор no_gesture (1464) и point (2184) из HaGRID v2 data/train/ + 4 ep fine-tune (cw[no_gesture]=2.2) на HaGRID + dev (0% test).
- Test (1500 фото): 9.06 (3/3 PASS) - macro F1=0.9788, palm stop F1=0.9967, false on no_gesture=0.0200.
- Время (1 поток x86_64, end-to-end): 13.39 с / 1500 = 8.92 ms/img (0.297x лимита 30 ms).
- Ошибки: like->point (6), point->no_gesture (4), peace->one (3), no_gesture->другой жест (3/150).

### pose
- Подход (15.15 МБ): rtmo-s-qdq.onnx (640x640, top-left letterbox pad=114, BGR float32, score_thr=0.10). Запасной rtmo-t-qdq.onnx (11.43 МБ, 416x416, 7.15/10, 22.69 ms/img) лежит в образе, но score.py берёт лучшие 2 из 3 модулей (notebook 9.13 + gestures 9.06 уже дают 18.19/20), поэтому оставлен rtmo-s-qdq.
- Test (197 фото): 9.33 (x86) / 9.36 (arm64 Docker, 2/2 PASS) - AP=0.6198/0.6219, AP50=0.8466.
- Время (2 потока x86_64, end-to-end): 12.96 с / 197 = 65.80 ms/img (1.097x лимита 60 ms).

### notebook
- Подход (4.89 МБ): геометрия notebook_cv.py + rectify_no_autorot + автоповорот 0/180/90/270 + добор бледных строк по regex + собственный CRNN (48x352, CTC), обученный на синтетике с 21 шрифтом SIL OFL 1.1.
- Test (60 листов, 437 строк): 9.13 (2/2 PASS) - lines read exactly=0.9748, wrong answers F1=0.9754.
- Время (2 потока x86_64, end-to-end): 8.77 с / 60 = 146.10 ms/sheet (0.029x лимита 5000 ms).

## 3. Лицензии / Licenses
- AVA-ActiveSpeaker: CC BY 4.0 (да, с указанием авторства).
- Silero VAD: MIT (да).
- FairFace: CC BY 4.0 (да, с указанием авторства).
- bukuroo/RTMO-ONNX: Apache-2.0 (да).
- 21 шрифт notebook: SIL OFL 1.1 (да).
- timm ImageNet веса (mobilenetv3_small/large_100, resnet18d, convnext_small): Apache-2.0 код timm (уточнить условия ImageNet-предобучения).
- Piro17/dataset-affecthqnet-fer2013 (mood): смешанная лицензия с ограничением AffectNet — НЕ использовать в коммерческом продукте без лицензии/замены данных.
- cj-mills/hagrid-sample-30k-384p (gestures): CC BY-SA 4.0 (условно, Share-Alike).
- testdummyvt/hagRIDv2_512px (gestures): HaGRID custom license (en_us.pdf) — проверить перед коммерческим использованием.

## 4. Что ещё важно знать / Anything else
- В образе отсутствуют torch, timm, sklearn, scipy.
- Задачи teach и lips возвращают exit 3 и ничего не пишут в /out.

---

## 4. Итоговый прогон check_submission.py (runs/20261226-203425)

Прогон выполнен на временном `linux/amd64` образе из того же `solution/Dockerfile` в изолированном режиме (`--network none --read-only --tmpfs /tmp:size=2g`). Сдаётся образ **`linux/arm64`** (`submission_bundle/solution.tar.gz`, 526 МБ).

- `ranked: true`, `gate_failed: []`
- `total`: **77.44** без отчёта (до **82.44** с отчётом)
- Проверка «только прошлое» (`seed 851133467`): `asd_av` **1.000 из 1563**, `asd_v` **1.000 из 1563**
- Разница с прогоном на сырых клипах (`asd_av`: 8.47 → 7.60, `mAP` 0.8506 → 0.8482; `asd_v`: 7.86 → 7.00, `stop delay p90` 0.60 → 0.80) вызвана перекодированием видео внутри `check_submission.py`. Пороги под `test` не подгонялись.

### speed.json

    {
     "asd": 0.17501140660758366,
     "age": 0.3398505238922878,
     "mood": 0.31709792866977704,
     "gestures": 0.19789737009223946,
     "pose": 0.3997241774360116,
     "notebook": 0.031854975093756364,
     "teach": null,
     "lips": null
    }

### Хвост log.txt

    image chatty-cv-solution:amd64-chk, architecture amd64, this machine x86_64
    ВНИМАНИЕ: образ не arm64 - на нашем Pi 5 он не запустится. Сдавать нужно linux/arm64.
    seed проверки «только прошлое»: 851133467
    [asd] перекодирую клипы (обычный прогон и проверка «только прошлое»)...
    [asd] asd_av.csv прогон 1: 507.5 с из 2900.0 (x0.18), баллы 7.60
    [asd] asd_av.csv проверка «только прошлое»: совпало 1.000 из 1563 строк - OK
    [asd] asd_v.csv прогон 1: 274.9 с из 2900.0 (x0.09), баллы 7.00
    [asd] asd_v.csv проверка «только прошлое»: совпало 1.000 из 1563 строк - OK
    [age] age.csv прогон 1: 44.0 с из 129.5 (x0.34), баллы 7.56
    [mood] mood.csv прогон 1: 13.3 с из 42.1 (x0.32), баллы 5.84
    [gestures] gestures.csv прогон 1: 12.9 с из 65.0 (x0.20), баллы 9.06
    [pose] pose.json прогон 1: 12.7 с из 31.8 (x0.40), баллы 9.33
    [notebook] notebook.csv прогон 1: 10.2 с из 320.0 (x0.03), баллы 9.13
    [teach] teach.csv: не сделано (код 3)
    [lips] lips.csv: не сделано (код 3)
    {
     "ranked": true,
     "gate_failed": [],
     "parts_points": {
      "asd": 7.238967161016371,
      "age": 7.563409064228861,
      "mood": 5.835663863350401,
      "speed": 11.44652976784318,
      "modules": 9.22759599297539,
      "report": 0.0
     },
     "task_points": {
      "asd_av": 7.595747827650085,
      "asd_v": 7.00111338326056,
      "age": 7.563409064228861,
      "mood": 5.835663863350401,
      "gestures": 9.05655644667872,
      "pose": 9.328527320009377,
      "notebook": 9.126664665941403,
      "teach": null,
      "lips": null
     },
     "speed_ratio": {
      "asd": 0.17501140660758366,
      "age": 0.3398505238922878,
      "mood": 0.31709792866977704,
      "gestures": 0.19789737009223946,
      "pose": 0.3997241774360116,
      "notebook": 0.031854975093756364,
      "teach": null,
      "lips": null
     },
     "total": 77.44
    }
    Итог без отчёта: 77.44 (отчёт добавляет до 5). Папка: runs/20261226-203425

## 5. Примеры ошибок (конкретные id из test)

### age (teen vs adult/child)
- `002d213a31`: `teen` -> `adult` (race=Southeast Asian)
- `003fd212c6`: `teen` -> `adult` (race=Southeast Asian)
- `00622eb132`: `adult` -> `teen` (race=Southeast Asian)
- `0076be89ca`: `adult` -> `teen` (race=East Asian)
- `00983ebb16`: `adult` -> `teen` (race=Southeast Asian)
- `00b99a7b93`: `teen` -> `adult` (race=Southeast Asian)

### mood (calm->sad/angry, Asian)
- `00466cf3ca`: `angry` -> `calm` (race=African American)
- `0079588cdc`: `sad` -> `angry` (race=African American)
- `0158cd10b6`: `sad` -> `angry` (race=Caucasian)
- `0239bd04f1`: `angry` -> `calm` (race=Asian)
- `0323861770`: `calm` -> `happy` (race=Caucasian)
- `033c66200d`: `angry` -> `calm` (race=Caucasian)

### gestures
- `101d15b4b5`: `peace` -> `one`
- `201adbf815`: `ok` -> `no_gesture`
- `281382ff6f`: `peace` -> `ok`
- `2d9b9bfd5c`: `no_gesture` -> `like`
- `2f896b9913`: `point` -> `no_gesture`
- `361a4cf265`: `one` -> `like`


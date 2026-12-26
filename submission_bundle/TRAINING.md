# TRAINING.md - все данные и веса решения / all data and weights

## Наборы данных / Datasets
| название / name | ссылка / link | версия, части (train/val/...) | для какой задачи | лицензия |
|---|---|---|---|---|
| AVA-ActiveSpeaker | https://research.google.com/ava/download.html | train split (12 фильмов из data/asd/test/manifest.tsv исключены) | asd | CC BY 4.0 |
| FairFace | https://huggingface.co/datasets/HuggingFaceM4/FairFace | config 1.25, train split only (86 744 фото, 0% val) | age, mood | CC BY 4.0 |
| AffectHQNet + FER2013 | https://huggingface.co/datasets/Piro17/dataset-affecthqnet-fer2013 | train | mood | mixed (AffectNet non-commercial caveat / FER2013) |
| HaGRID sample 30k 384p | https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p | sample (10 целевых классов + 18 для s1) | gestures | CC BY-SA 4.0 |
| HaGRID v2 512px | https://huggingface.co/datasets/testdummyvt/hagRIDv2_512px | data/train/ shards only (00603..00606 no_gesture, 00850..00853 point) | gestures | HaGRID custom (https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) |
| 21 шрифт (синтетика) | локальные шрифты SIL OFL 1.1 | synthetic generation | notebook | SIL OFL 1.1 |
| Данные задания (dev) | chatty-cv-test/data/*/dev/ | asd dev, mood dev, gestures dev (0% test везде) | asd Stage-1 v6, mood, gestures | данные задания |

## Готовые веса / Pretrained weights
| модель / model | ссылка / link | на каких данных учена | для какой задачи | лицензия |
|---|---|---|---|---|
| Silero VAD (silero_vad.onnx) | https://github.com/snakers4/silero-vad | speech/non-speech audio | asd (av) | MIT |
| rtmo-s-qdq.onnx, rtmo-t-qdq.onnx | https://github.com/bukuroo/RTMO-ONNX | COCO / pose (MMPose RTMO) | pose | Apache-2.0 |
| timm: mobilenetv3_small_100 | https://huggingface.co/timm | ImageNet-1k | asd (small), age (v2) | Apache-2.0 (timm) |
| timm: mobilenetv3_large_100 | https://huggingface.co/timm | ImageNet-1k | asd (large), age (v3), mood (v5l/v6l), gestures (v5) | Apache-2.0 (timm) |
| timm: resnet18d | https://huggingface.co/timm | ImageNet-1k | asd (res18) | Apache-2.0 (timm) |
| timm: convnext_small.fb_in22k_ft_in1k (только offline teacher, в образе нет) | https://huggingface.co/timm | ImageNet-22k -> ImageNet-1k | age (v3 KD teacher), mood (KD teacher) | Apache-2.0 (timm) |

## Данные задания / Task data
- Учили ли на dev: да (asd Stage-1 v6, mood, gestures). На test учить нельзя - 0% test во всех задачах (0% FairFace val, 0% HaGRID v2 val/test).
- Из AVA-ActiveSpeaker использовали только train: да.
- Фильмы test (data/asd/test/manifest.tsv) из обучения исключили: да.
  Films listed in data/asd/test/manifest.tsv were excluded from training: yes.

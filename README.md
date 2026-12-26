# Lung opacity localization with YOLO11n

Would local contrast enhancement help detect small opacities in chest X-rays?

For a computer vision course at IIT Delhi, I compared a fine-tuned baseline with a variant using contrast-limited adaptive histogram equalization (CLAHE). The RSNA dataset contained 26,684 images and 9,555 annotated boxes. A patient-level split assigned 18,678 images to training, 4,003 to validation and 4,003 to the held-out set.

## Held-out results

At confidence 0.25 and IoU 0.50, the trade-off was clear.

| Model | True positives | False positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Baseline | 311 | 222 | 58.35% | 21.10% | 0.3099 |
| CLAHE | 290 | 173 | 62.63% | 19.67% | 0.2994 |

CLAHE removed 49 false positives but missed 21 additional true detections. Small-object AP fell from 0.0513 to 0.0437. These results do not support an overall improvement. A useful follow-up would compare both models at matched recall.

## Check the calculations

Run `python report.py` with Python 3.10+ to reproduce the count-based metrics from [metrics.csv](metrics.csv). AP values come from the original evaluation and require full predictions to recompute. This research summary excludes training files, images and patient identifiers. It is unsuitable for clinical use.

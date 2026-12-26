# Lung opacity localization with YOLO11n

**Does contrast enhancement help a detector find small lung opacities in chest X-rays?** In this experiment, CLAHE augmentation reduced false positives by **22.1%**, but the detector also missed 21 additional opacities. The baseline had higher recall, F1 and small-object AP on the held-out set.

[Training and evaluation notebook](notebooks/rsna_yolo11n.ipynb) · [Held-out metrics](metrics.csv) · [Evaluation protocol](results/final_test_protocol.json) · [Run the checks](#verify-the-results)

## Held-out results

Both models were evaluated on the same **4,003 images** with 1,474 annotated boxes. Counts refer to detections, not patients. Precision, recall and F1 use a confidence threshold of 0.25 and one-to-one matching at IoU ≥ 0.50.

| Model | True positives | False positives | False negatives | Precision | Recall | F1 |
|:---|---:|---:|---:|---:|---:|---:|
| Baseline | 311 | 222 | 1,163 | 58.35% | **21.10%** | **0.3099** |
| CLAHE | 290 | 173 | 1,184 | **62.63%** | 19.67% | 0.2994 |

| Model | AP50 | AP50–95 | Small AP | Medium AP | Large AP |
|:---|---:|---:|---:|---:|---:|
| Baseline | 0.3571 | 0.1480 | 0.0513 | 0.1469 | 0.2371 |
| CLAHE | 0.3524 | 0.1458 | 0.0437 | 0.1388 | 0.2358 |

Precision rose **4.28 percentage points** while recall fell **1.43 points**. The apparent small-object improvement on [validation](results/lesion_size_comparison.csv) reversed on the held-out set. I retained the baseline. A follow-up experiment should compare false positives at matched recall across multiple training seeds.

## Experiment design

1. **Split by patient.** Group the 26,684 labeled RSNA training images by patient and stratify by opacity status with seed 42. The split contains 18,678 training, 4,003 validation and 4,003 held-out images. The official competition test set is excluded from scoring.
2. **Prepare images.** Audit 9,555 boxes, convert 1,024 × 1,024 DICOM images to 640 × 640 JPEGs, and write normalized YOLO labels. Negative images have empty label files.
3. **Train two models.** Both start from pretrained YOLO11n weights and use 15 epochs, batch size 16, AdamW, initial learning rate 0.001 and a cosine schedule. The second run adds contrast-limited adaptive histogram equalization (CLAHE) during training with probability 0.35, an 8 × 8 grid and clip limits of 1.5–3.0.
4. **Evaluate.** For AP, keep predictions down to confidence 0.001 with NMS IoU 0.70 and at most 100 detections per image. Small, medium and large refer to training-set box-area tertiles at 640 × 640. These boundaries differ from standard COCO size bins.

### Validation history

![Validation mAP across 15 epochs for the baseline and CLAHE runs](assets/validation.png)

[Baseline log](results/baseline_epochs.csv) · [CLAHE log](results/clahe_epochs.csv) · [Validation errors](results/validation_error_analysis.csv)

A separate [robustness check](results/robustness_comparison.csv) used 150 positive and 150 negative validation images. It compared unmodified images with reduced intensity (×0.75) and Gaussian blur (5 × 5, σ = 1.2). This balanced subset has a different class distribution from the held-out set.

## Verify the results

To recompute precision, recall, F1 and the relative reduction in false positives from aggregate counts, run the following from the repository root. Only Python 3.10+ is needed.

```sh
python report.py
```

For the notebook and metric checks, use a fresh Python environment.

```sh
python -m pip install nbformat numpy pycocotools
python -m unittest discover -s tests -v
```

The tests validate the notebook, check both training histories, recalculate the aggregate scores and exercise the notebook’s held-out scoring functions on synthetic boxes. Recomputing AP on the original images requires predictions and ground truth.

## Run the experiment on Kaggle

1. Obtain access to the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data) under its data terms. Import [rsna_yolo11n.ipynb](notebooks/rsna_yolo11n.ipynb) into a private Kaggle notebook and enable a CUDA GPU.
2. Attach the competition data at `/kaggle/input/competitions/rsna-pneumonia-detection-challenge`. The integrity check expects both stage 2 image folders and the training labels and class information CSVs.
3. Check [dependencies](requirements.txt). Use a CUDA-enabled PyTorch runtime and an Ultralytics release that accepts custom Albumentations transforms. Ensure the pretrained `yolo11n.pt` file and any missing packages are available before training. Some cells attempt downloads.
4. Start with a clean `/kaggle/working/CV_RSNA_Project` directory. Follow the notebook sections in order. Skip the optional private backup and export cells unless you need a local archive. Keep both runs’ checkpoints for evaluation. The baseline cell guards against overwriting existing runs.
5. Compare the generated `metrics/FINAL_HELDOUT_COMPARISON.csv` with [metrics.csv](metrics.csv). Library versions and GPU kernels may affect the results.

## Source and limitations

Computer vision coursework at IIT Delhi. The notebook preserves all 22 code cells from Kaggle version 7, with added navigation notes and cleared execution metadata. The reported results and chart come from archived experiment files. Version 7 itself was a cancelled quick save with no stored cell outputs. The full GPU experiment has not been rerun for this release.

The repository excludes patient identifiers, medical images, individual predictions, checkpoints and generated archives. Keep those artifacts private. This is a research exercise with low recall and no external clinical validation.

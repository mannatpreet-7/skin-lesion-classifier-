# Skin Cancer Classifier (HAM10000)

A 7-class classifier that looks at a dermatoscopic photo of a pigmented skin
lesion and predicts which lesion type it is — including **melanoma**. Built with
PyTorch transfer learning on the HAM10000 dataset.

> **Resume line:** Built a 7-class skin lesion classifier on the HAM10000
> dermatoscopy dataset, with lesion-level splits and a focus on melanoma recall.

## Highlights

- **Lesion-level splits.** Splits are made on `lesion_id`, never on the image, so
  multiple photos of the same mole can't leak between train and test.
- **Transfer learning.** A pretrained ImageNet CNN (ResNet-18 by default) is
  fine-tuned, with a short head-only warm-up before the whole network is opened
  up.
- **Class imbalance handled head-on.** `nv` (moles) is ~67% of the data. Training
  uses a class-balanced `WeightedRandomSampler` (and optionally inverse-frequency
  loss weights), and the rare classes are reported explicitly.
- **Melanoma recall first.** Because missing melanoma is the costly error, the
  test report leads with melanoma recall and includes a decision-threshold sweep
  that trades precision for a chosen recall target.
- **Confusion matrix + ROC curves** show exactly which lesion types get mixed up.

## Dataset

[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) —
10,015 dermatoscopic images of pigmented lesions, one of the standard skin-lesion
benchmarks (Tschandl et al., 2018).

| code | meaning | images |
|------|---------|-------:|
| `nv` | Melanocytic nevi (moles) | 6705 |
| `mel` | Melanoma | 1113 |
| `bkl` | Benign keratosis-like lesions | 1099 |
| `bcc` | Basal cell carcinoma | 514 |
| `akiec` | Actinic keratoses / intraepithelial carcinoma | 327 |
| `vasc` | Vascular lesions | 142 |
| `df` | Dermatofibroma | 115 |

The canonical release lives on Kaggle, which needs an account. This project
fetches the same images + metadata from a Hugging Face mirror instead, so the
pipeline runs without credentials.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```powershell
# 1. Download HAM10000 (~2.5 GB) into data/raw
python -m src.download

# 2. Quick look at class balance + example lesions
python -m src.explore

# 3. Train (ResNet-18, fine-tuned on the GPU)
python -m src.train

# 4. Re-evaluate the best checkpoint on the test split
python -m src.evaluate --checkpoint outputs/best.pt --split test

# 5. Predict a single image
python -m src.predict --image path\to\lesion.jpg

# No data yet? Verify the whole pipeline on tiny synthetic data:
python -m src.smoke_test
```

Useful training flags: `--arch {resnet18,resnet50,efficientnet_b0}`,
`--epochs`, `--batch-size`, `--img-size`, `--freeze-epochs`, `--balanced / --no-balanced`,
`--melanoma-recall-target`. Run `python -m src.train --help` for the full list.

## Web app (research dashboard)

```powershell
python app.py
# open http://127.0.0.1:7860
# or: python app.py --checkpoint outputs/runs/resnet18/best.pt --port 7860
```

It loads a checkpoint (default `outputs/runs/resnet18/best.pt`) through the
`src.predict` inference layer and presents three tabs:

**Analyze**
- image upload + three one-click samples (melanoma / nevus / **bkl**),
- melanoma-alert slider whose default is the **validation-selected** threshold,
- prominent red alert when `p(melanoma)` clears the threshold,
- **top-3 predictions** with full lesion names and probabilities,
- calibrated-probability bar chart (melanoma highlighted),
- **uncertainty** badge for low-confidence/high-entropy cases,
- **input-quality warnings** (blur, brightness, saturation, resolution, screenshots),
- **Grad-CAM** heatmap for the predicted class.

**Model performance**
- overall test metrics, per-class precision/recall/F1/ROC-AUC,
- confusion matrix, ROC curves, reliability diagram,
- baseline-vs-improved comparison table and chart.

**Limitations & methods** — explicit research-prototype disclaimer and caveats.

Every screen carries the **"research prototype — not a medical device"** banner.

## How the splits work

A patient can contribute several photos of the *same* lesion, and those photos
are nearly identical. Splitting randomly by image would put near-duplicates in
both train and test and inflate the score. Instead:

1. Collapse to one row per `lesion_id` (each lesion has a single diagnosis).
2. Stratified split of the **lesions** into train / val / test (70 / 15 / 15),
   stratified on `dx` so rare classes stay represented.
3. Map every image back to its lesion's split.

`assert_no_lesion_leakage()` re-checks this invariant and fails loudly if it is
ever violated. There are 7,470 unique lesions across the 10,015 images.

## Project structure

```
skin-cancer-classifier/
├── app.py             # research dashboard (Analyze / Performance / Limitations)
├── src/
│   ├── download.py    # fetch HAM10000 (HF mirror)
│   ├── data.py        # metadata, lesion-level splits, Dataset, augmentation
│   ├── models.py      # pretrained CNN factory + discriminative optimiser
│   ├── losses.py      # focal loss / weighted CE
│   ├── engine.py      # train/eval loops, AMP, TTA, logits, seeding
│   ├── calibration.py # temperature scaling, ECE, uncertainty
│   ├── gradcam.py     # Grad-CAM heatmaps
│   ├── quality.py     # input-quality heuristics
│   ├── metrics.py     # metrics, per-class AUC, melanoma recall, thresholds
│   ├── plots.py       # confusion matrix, ROC, reliability, comparison
│   ├── train.py       # training entry point
│   ├── evaluate.py    # evaluate a checkpoint
│   ├── predict.py     # inference: top-3, calibration, quality, Grad-CAM
│   ├── compare.py     # baseline vs improved on the same test set
│   ├── explore.py     # EDA figures
│   └── smoke_test.py  # end-to-end test on synthetic data
├── requirements.txt
└── README.md
```

Training writes to `outputs/`: `best.pt`, `config.json`, `splits.csv`,
`history.json`, `metrics.json`, `test_probs.npy`, `test_labels.npy`, and the
figures (`confusion_matrix.png`, `confusion_matrix_normalized.png`,
`per_class_recall.png`, `roc_curves.png`, `training_curves.png`).

## Results

Trained on a single GTX 1650 (4 GB) with ResNet-18 @ 224px, batch 32, AdamW +
cosine schedule, mixed precision, `WeightedRandomSampler`, label smoothing 0.05,
seed 42. The best checkpoint was epoch 17 (selected on validation macro-F1) and
is evaluated on **1,490 held-out images from 1,121 unseen lesions**.

### Overall (test split)

| metric | value |
|--------|------:|
| Accuracy | **0.817** |
| Balanced accuracy | 0.699 |
| Macro F1 | 0.694 |
| Weighted F1 | 0.820 |
| Macro ROC-AUC (one-vs-rest) | **0.951** |
| Top-3 accuracy | 0.966 |
| **Melanoma recall** (arg-max) | **0.560** |
| Melanoma precision (arg-max) | 0.486 |
| Melanoma ROC-AUC | 0.871 |

### Per class

| class | precision | recall | F1 | support |
|-------|----------:|-------:|---:|--------:|
| akiec | 0.476 | 0.667 | 0.556 | 45 |
| bcc   | 0.713 | 0.760 | 0.735 | 75 |
| bkl   | 0.705 | 0.628 | 0.665 | 164 |
| df    | 0.706 | 0.571 | 0.632 | 21 |
| **mel** | **0.486** | **0.560** | **0.520** | **159** |
| nv    | 0.926 | 0.905 | 0.916 | 1001 |
| vasc  | 0.870 | 0.800 | 0.833 | 25 |

![Confusion matrix](assets/confusion_matrix.png)

The errors land where dermatology says they should: the model's biggest misses
are **melanoma → nevus** (37/159) and **melanoma → benign keratosis** (15/159),
mirrored by nevi being over-called as melanoma (58/1001). BCC and vascular
lesions are cleanly separated. This is the classic hard boundary in dermoscopy —
the model is not making random mistakes.

### Melanoma recall vs precision

Because a missed melanoma is the dangerous error, the softmax score for `mel` can
be thresholded below 0.5 to buy recall. On this test split:

| decision rule | melanoma recall | melanoma precision |
|---------------|----------------:|-------------------:|
| arg-max | 0.560 | 0.486 |
| p(mel) ≥ 0.20 | 0.686 | 0.388 |
| p(mel) ≥ 0.10 | 0.774 | 0.337 |
| p(mel) ≥ 0.05 | 0.849 | 0.295 |
| p(mel) ≥ 0.02 | **0.893** | 0.246 |

So reaching ~90% melanoma recall costs roughly half the precision — a concrete,
honest illustration of the sensitivity/specificity trade-off rather than a
single cherry-picked number.

![Per-class recall](assets/per_class_recall.png)
![ROC curves](assets/roc_curves.png)
![Training curves](assets/training_curves.png)

### Reproducing

```powershell
python -m src.download
python -m src.train --epochs 20 --batch-size 32
python -m src.evaluate --checkpoint outputs/best.pt --split test
```

Numbers are from a single split and single seed; a proper write-up would report
mean ± std over several seeds (and ideally lesion-grouped cross-validation).

## Improvements (v2): calibration, explainability and a corrected pipeline

The original pipeline had a subtle evaluation bug and several gaps. This iteration
addresses them **without fabricating gains** — the comparison below is measured on
the identical held-out test set (1,490 images, same label vector).

### What changed

- **Fixed leakage:** the melanoma threshold was previously tuned on the *test*
  set. It is now selected on **validation** and only applied to test.
- **Imbalance handling:** balanced sampler + gentle focal loss (`γ=1`, no class
  weights) — a *single* correction, after an ablation showed that stacking
  sampler + class weights + focal loss over-corrects badly (see below).
- **Augmentation:** mild dermoscopy augmentation retained (the heavy recipe
  underfit).
- **Probability calibration:** temperature scaling fitted on validation logits.
- **Test-time augmentation:** 8-view flip/rotation TTA, logit-averaged.
- **Explainability:** Grad-CAM on the final conv block.
- **Input-quality checks:** blur (Laplacian variance, calibrated to `2e-4`),
  brightness, saturation, resolution, plain-white-area heuristics.
- **Uncertainty handling:** flags low-confidence / high-entropy predictions.
- **Top-3 predictions** with full lesion names.
- **Dashboard:** tabbed research UI (Analyze / Model performance / Limitations).

### Baseline vs improved — same test set

| metric | baseline | improved | Δ |
|--------|---------:|---------:|---:|
| Accuracy | 0.8168 | 0.8081 | **−0.0087** |
| Balanced accuracy | 0.6987 | 0.7234 | **+0.0247** |
| Macro F1 | 0.6938 | 0.7035 | +0.0097 |
| Macro ROC-AUC (OvR) | 0.9512 | 0.9614 | +0.0103 |
| Top-3 accuracy | 0.9664 | 0.9772 | +0.0107 |
| Melanoma recall (arg-max) | 0.5597 | 0.5597 | 0.0000 |
| Melanoma precision (arg-max) | 0.4863 | 0.4611 | −0.0252 |
| ECE (calibration error) | 0.0352 | 0.0241 | **−0.0111** |

**Honest read:** the improved model is slightly *worse* on raw accuracy, but
better on balanced accuracy, macro-F1, macro-AUC, top-3 and calibration. It is a
more even classifier across classes, not a uniformly better one.

### Per-class recall

| class | baseline | improved | Δ |
|-------|---------:|---------:|---:|
| akiec | 0.667 | 0.711 | +0.044 |
| bcc | 0.760 | 0.667 | **−0.093** |
| bkl | 0.628 | 0.707 | **+0.079** |
| df | 0.571 | 0.619 | +0.048 |
| mel | 0.560 | 0.560 | 0.000 |
| nv | 0.905 | 0.880 | −0.025 |
| vasc | 0.800 | 0.920 | +0.120 |

The motivating complaint was a **bkl misread as nv**. On the test set, bkl→nv
errors fall from **24 to 17 of 164** bkl images, and bkl recall rises 0.628 →
0.707. The worst baseline error (88.9% confident `nv`) is now correctly called
`bkl`; another 91%-confident `nv` collapses to 36% and is flagged as uncertain.
This is a real, localised improvement — not a global accuracy win.

### Melanoma alert (threshold chosen on validation)

| | threshold | recall | precision | specificity |
|---|---:|---:|---:|---:|
| validation (selection) | 0.100 | 0.904 | 0.322 | 0.763 |
| **test (applied)** | 0.100 | **0.843** | 0.298 | **0.763** |

The validation target was 90% recall; on unseen test data the same threshold
delivers **84.3% melanoma recall at 76.3% specificity**. That gap is a reminder
that validation-tuned thresholds do not transfer perfectly.

### Ablation — why we did *not* ship the aggressive recipe

An earlier attempt used sampler **and** class weights **and** focal loss (`γ=2`)
and heavy augmentation. It raised melanoma arg-max recall to 0.654 but collapsed
overall accuracy:

| metric | baseline | aggressive | corrected (shipped) |
|--------|---------:|-----------:|--------------------:|
| Accuracy | 0.8168 | 0.5262 | 0.8081 |
| Macro F1 | 0.6938 | 0.4969 | 0.7035 |
| Melanoma recall | 0.5597 | 0.6541 | 0.5597 |
| Melanoma precision | 0.4863 | 0.2237 | 0.4611 |

Stacking three imbalance corrections over-weights the minority classes and
destroys `nv` accuracy. The shipped model keeps the single most useful correction.

### Figures (improved model)

![Improved confusion matrix](assets/improved_confusion_matrix.png)
![Improved per-class recall](assets/improved_per_class_recall.png)
![Reliability diagram](assets/improved_reliability_diagram.png)
![Baseline vs improved](assets/comparison.png)

### Remaining limitations

- Accuracy is **0.9 pt lower** than baseline, and **bcc recall dropped 9.3 pt**;
  the gains are concentrated in bkl/vasc/akiec/df.
- Arg-max melanoma recall is unchanged (0.560); the recall gain appears only at
  the validation-tuned alert threshold, and it costs precision/specificity.
- Single split and single seed — no confidence intervals.
- **EfficientNet-B0 was not trained.** It was conditional on computational
  feasibility; the 4 GB GPU + ~7 GB RAM / tight paging file made a second
  ~90-minute run impractical. This is future work, not a claimed result.
- Training twice hit non-finite logits with `cudnn.benchmark=True` + fp16 focal
  loss; this is now fixed (benchmark off, loss in fp32) and documented.
- Input-quality checks are heuristics, not a validated rejection policy.

## Notes & caveats

- HAM10000 is a *dermatoscopy* dataset: images are taken with a specialised
  camera. Performance does not transfer to ordinary phone photos, and this is a
  research/portfolio model — **not a medical device**.
- Melanoma recall is prioritised over raw accuracy because a false negative is
  the dangerous error. The threshold sweep in `metrics.json` quantifies the
  precision/recall trade-off for a chosen recall target.
- Evaluate on the test split only after all model selection is done, so the test
  numbers stay honest.

## Acknowledgements

- Tschandl, Rosendahl & Kittler (2018), *The HAM10000 dataset*.
- PyTorch [transfer learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

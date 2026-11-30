# Alzheimer MRI Disease Classification — 98.7% PyTorch CNN

Repo 12 of the GitHub 200-notebooks project.

A reproduction of Chandler's Kaggle PyTorch CNN notebook, with a full
30-cell EDA and a documented CPU-only verified run. Full detail:
[`REPORT.md`](REPORT.md).

> **⚠️ THE 98.7% CLAIM IS NOT REPRODUCED HERE.** The source title claims
> **98.7%**, but its downloaded file has no stored outputs — the only
> numbers in the text are 97% (baseline CNN, test) and "practically
> perfect" (tuned CNN, no exact figure). This machine has **no GPU and no
> PyTorch**, so the CNN was **not** re-run. The verified run below uses
> handcrafted features (DCT + intensity + pixel histogram, 40 dims) with
> an SVM / Logistic Regression / Random Forest on the full dataset
> (train 5,120 / test 1,280, the source's own split). Best verified test
> accuracy: **0.7586 (Random Forest)** — the gap to 98.7% is the honest
> finding: handcrafted features cannot do what the GPU CNN does on this
> data.

## Results — claimed vs reproduced

| Model | Claimed (source title) | Train accuracy (n=5,120) | Test accuracy (n=1,280) | Test precision (macro) | Test recall (macro) | Test F1 (macro) |
|---|---|---|---|---|---|---|
| SVM (DCT+hist+PCA, C=10) | 98.7% | 0.8893 | 0.7227 | 0.7598 | 0.6800 | 0.6947 |
| Logistic Regression (16×16 pixels+PCA50) | 98.7% | 0.5459 | 0.5227 | 0.4083 | 0.5450 | 0.4199 |
| Random Forest (40 features) | 98.7% | 1.0000 | **0.7586** | 0.8273 | 0.5645 | 0.6154 |

5-fold CV (SVM, training set): accuracy **0.7213 ± 0.0155**, F1 macro
0.7010 ± 0.0267 — agrees with the hold-out test accuracy (0.7227), so
the SVM result is stable, just much lower than the CNN claim.
Majority-class baseline on test: 0.4953. Random Forest memorised the
training set (train 1.0000), so its test number is the honest one.

## Sample images (all 4 classes)

![Sample grid](outputs/figures/eda07_sample_grid.png)

## Class balance

![Class balance](outputs/figures/eda06_combined_balance.png)

Non Demented 3,200 (50.0%), Very Mild Demented 2,240 (35.0%), Mild
Demented 896 (14.0%), Moderate Demented 64 (1.0%). The Moderate class
has only 49 train / 15 test images — its per-class precision of 1.0000
rests on 8 (SVM) and 3 (RF) correct predictions and is not meaningful
evidence.

## Mean image per class

![Mean images](outputs/figures/eda12_mean_images.png)

## Confusion matrices (test, n=1,280)

![Confusion matrices](outputs/figures/confusion_matrices.png)

The dominant errors are Mild ↔ Non ↔ Very Mild in all three models;
Moderate is almost never predicted.

## Dataset

Alzheimer MRI Disease Classification Dataset — 6,400 brain MRI images,
128×128 grayscale, 4 classes, train 5,120 / test 1,280 (the source's own
parquet split). Kaggle `tofael088/alzheimer-mri-disease-dataset`,
**Apache 2.0**; originally Falah G. Salieh, `Falah/Alzheimer_MRI`
(Hugging Face, 2023). Local copy:
`data/Alzheimer MRI Disease Classification Dataset/Data/` (27 MB, 2
parquet files). No duplicate images (md5 check: 0 duplicates in train,
test, or across the split).

## How to run

```bash
cd 12-alzheimer-mri-98-7
# download the dataset first if data/ is empty (~27 MB):
~/workspace/venv_nb/bin/kaggle datasets download \
  -d tofael088/alzheimer-mri-disease-dataset -p data --unzip
# execute (about 18 minutes):
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  alzheimer-mri-98-7.ipynb \
  --output alzheimer-mri-98-7.ipynb \
  --ExecutePreprocessor.timeout=3600
```

Notebook: `alzheimer-mri-98-7.ipynb` — **48 code cells, 0 markdown
cells, 30 EDA code cells**, executed end-to-end with 0 errors. Running it
regenerates `outputs/figures/` (21 PNGs), `outputs/tables/` (19 CSVs) and
`outputs/models/` (SVM/scaler/PCA/RF/LogReg joblibs).

## Source

Original notebook by **Chandler** (chandlerkenworthy), Apache 2.0:
https://www.kaggle.com/code/chandlerkenworthy/alzheimer-mri-98-7-pytorch-cnn?scriptVersionId=185932621
— the source file is kept for audit in
`../_source-archive/12-alzheimer-mri-98-7/` (not in this folder).

**Limitations in one line:** no GPU / no PyTorch here, so no CNN was
re-run; handcrafted features top out at 0.76 test accuracy; Moderate
Demented has only 64 images; no patient IDs exist, so the split is by
image, not by patient. Not a medical device.

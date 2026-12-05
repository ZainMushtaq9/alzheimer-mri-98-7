# Alzheimer's MRI Classification: Hand-Crafted DCT, HOG and LBP Features with SVM

Classify Alzheimer's dementia stage from 6,400 brain MRI slices (Mild, Moderate, Non, Very Mild) with 411 hand-crafted features per image and a tuned RBF-SVM, ranked by macro-F1 — not by accuracy, which the 1% Moderate class would flatter.

## Results

| Model | Train accuracy | CV accuracy | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Recall Moderate |
|---|---|---|---|---|---|---|---|
| SVM (RBF, tuned) | 1.0000 | 0.8988 | 0.9164 | 0.9466 | 0.8878 | 0.9145 | 0.8667 |
| Logistic Regression | 0.6537 | 0.6113 | 0.5875 | 0.5162 | 0.6255 | 0.5479 | 0.8000 |
| XGBoost | 0.9691 | 0.6754 | 0.6672 | 0.7456 | 0.4519 | 0.4791 | 0.0667 |
| Random Forest | 1.0000 | 0.6020 | 0.5820 | 0.5516 | 0.3195 | 0.2933 | 0.0000 |

- Test set: **1,280 held-out images** (Mild 172, Moderate 15, Non 634, Very Mild 459).
- A model that never predicts Moderate still scores **0.9883** test accuracy — which is why macro-F1 (0.9145) is the number to quote.
- SVM tuning: C=50, gamma=scale, best 3-fold CV macro-F1 0.8172; PCA kept 151 components.
- Train–test gap for the SVM: **0.0836**; quality-gate verdict **ceiling-limited** — the limit is the features, not the training.
- No byte-duplicates across the split: 5,120 + 1,280 unique md5 hashes, 0 shared.
- Caveat, stated openly: the data carries no patient IDs, so slices from the same person may sit on both sides of the split — every number is slightly optimistic.
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test images.

## Data

Alzheimer MRI Disease Classification Dataset: 6,400 brain MRI slices, 128×128 grayscale. Mild Demented 896 (14.0%), Moderate Demented 64 (1.0%), Non Demented 3,200 (50.0%), Very Mild Demented 2,240 (35.0%). Mean pixel intensity per class: Mild 66.77, Moderate 68.90, Non 73.51, Very Mild 69.28 — brightness alone barely separates the classes (strongest single-feature correlation with the label: 0.1725). The image files are **not** shipped in the repository; the figures below are the notebook's own plots.

![Images per class (train + test, n=6,400)](figures/class-balance.png)

![Sample images, 4 per class](figures/sample-images.png)

![Confusion matrices for all four models](figures/confusion-matrices.png)

## Files

- `12-alzheimer-mri-github.ipynb` — the full analysis, 33 code cells, executed with stored outputs (0 errors). Decodes the parquet images, extracts 411 features per image, tunes the SVM, cross-validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: class balance, sample images, mean images per class, confusion matrices, and Random Forest feature importance.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, OpenCV, scikit-image, SciPy, scikit-learn and XGBoost. Place the image parquet files under `data/` next to the notebook (they are not shipped in the repo); the cached `features.csv` (6,400 rows) in the working folder is loaded directly when present. Run top to bottom — it regenerates `features.csv` and `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.

# Alzheimer's MRI Classification: Hand-Crafted DCT, HOG and LBP Features with SVM

## 1. Title

Alzheimer's MRI Classification: 411 Hand-Crafted DCT, HOG and LBP Features with a Tuned RBF-SVM

## 2. Abstract

This project classifies Alzheimer's dementia stage from 6,400 brain MRI slices (128×128 grayscale) into four classes — Mild Demented, Moderate Demented, Non Demented, Very Mild Demented. The classes are sharply imbalanced: Moderate Demented is 1.0% of the images (64 of 6,400), so accuracy alone is meaningless — a model that never predicts Moderate still scores 0.9883 test accuracy. Each image is therefore described by 411 hand-crafted features (DCT zigzag band energies, HOG gradients, LBP texture, intensity statistics, pixel histograms, a regional grid and centre/corner summaries), reduced by PCA (95% variance) inside the pipeline, and four models are compared on the dataset's own 5,120/1,280 train/test split.

The tuned RBF-SVM (C=50, gamma scale, 151 PCA components) reaches test accuracy **0.9164** and macro-F1 **0.9145**, with per-class recall 0.8314 (Mild), 0.8667 (Moderate, n=15), 0.9511 (Non) and 0.9020 (Very Mild). Five-fold CV accuracy is 0.8988 ± 0.0083. Logistic regression (0.5875), XGBoost (0.6672) and Random Forest (0.5820) all fall far behind on the same features. The quality-gate verdict is ceiling-limited: the SVM memorises the training set (train accuracy 1.0000) while CV and test agree near 0.90, so the limit is the features — brightness and texture summaries cannot see the anatomy (ventricle size, hippocampal atrophy) that a convolutional model learns. One caveat is stated, not hidden: the data carries no patient IDs, so slices from the same person may sit on both sides of the split and every number below is slightly optimistic.

## 3. Gap

Alzheimer's MRI notebooks usually report a single accuracy on this dataset and stop — and the accuracy is flattered twice over. First, the Moderate class is 1% of the data, so a model can ignore it entirely and still score 0.9883. Second, the data carries no patient or subject IDs, so an image-level split can put slices from the same person on both sides; a model that recognises a skull shape rather than a disease stage still scores well, and nothing in the usual notebook checks or states that.

What was missing was a notebook that ranks models by macro-F1 instead of accuracy, reports per-class recall including the 15-image Moderate test set, verifies there are no byte-duplicate images across the split (0 shared md5 hashes), and states the no-patient-ID limitation in the open.

## 4. Innovation

- **411 hand-crafted features per image.** DCT zigzag band energies (17), LBP histogram (10), intensity statistics and percentiles (9), 16-bin pixel histogram (16), HOG gradients (324), a 4×4 regional mean/std grid (32) and centre/corner summaries (3) — built from the 128×128 grayscale slice, with no pretrained network involved.
- **Macro-F1 as the ranking metric.** Models are compared on macro-F1 and per-class recall, not accuracy; the never-Moderate 0.9883 baseline is computed and printed so the reader can see what accuracy alone would hide.
- **Duplicate check by md5.** All 5,120 training and 1,280 test images are hashed: 5,120 and 1,280 unique hashes respectively, 0 shared across the split — no byte-duplicates leak.
- **Leakage-free preprocessing.** The split happens before any scaler or PCA is fitted, and the 5-fold cross-validation refits the whole pipeline (scaler + PCA + model) inside every fold.
- **A stated ceiling.** The quality gate reports train 1.0000, CV 0.8988, test 0.9164 and the verdict ceiling-limited, with the explicit reading that 95% is not honestly reachable from these features alone.

## 5. Methodology

1. **Load** the local parquet files (`train-00000-of-00001-c08a401c53fe5312.parquet`, `test-00000-of-00001-44110b9df98c5585.parquet`) from `data/` and decode the images to 128×128 grayscale arrays (6,400 images in 5 seconds).
2. **Explore:** class counts per split, mean pixel intensity per class, sample-image grid, mean image per class, md5 duplicate check across the split, train vs test class shares.
3. **Extract** 411 features per image (DCT, LBP, intensity, pixel histogram, HOG, regional grid, centre/corner). The feature matrix is cached to `features.csv` (6,400 rows × 413 columns: split + label + 411 features) and reloaded on later runs.
4. **Check** the feature table: 0 NaN, 0 infinite values, 0 duplicate feature rows; all 411 features float64.
5. **Split** on the dataset's own train/test division (train 5,120, test 1,280) — before any scaler or PCA is fitted.
6. **Build** one pipeline per model: StandardScaler → PCA (95% variance) → model. Tune the RBF-SVM by 3-fold grid search over C (1, 10, 50) × gamma (scale, 0.01), scoring macro-F1.
7. **Train** four models: tuned RBF-SVM, Random Forest (150 trees), XGBoost (150 trees, depth 4) and logistic regression.
8. **Validate** with 5-fold stratified cross-validation on the training images only, refitting the whole pipeline inside every fold, scoring accuracy and macro-F1.
9. **Evaluate** on the 1,280 held-out test images: accuracy, macro precision/recall/F1, per-class recall, classification report, confusion matrices and Random Forest feature importance. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are the Alzheimer MRI Disease Classification Dataset — brain MRI slices in four dementia stages — factual provenance only; no external notebook or author is referenced here. The image files are **not** shipped in the repository; the figures in this report are the notebook's own plots.

| Item | Value |
|---|---|
| Images total | 6,400 (128×128 grayscale, uint8) |
| Train images | 5,120 |
| Test images | 1,280 |
| Mild Demented | 896 total (724 train / 172 test, 14.0%) |
| Moderate Demented | 64 total (49 train / 15 test, 1.0%) |
| Non Demented | 3,200 total (2,566 train / 634 test, 50.0%) |
| Very Mild Demented | 2,240 total (1,781 train / 459 test, 35.0%) |
| Unique md5 hashes (train) | 5,120 of 5,120 |
| Unique md5 hashes (test) | 1,280 of 1,280 |
| md5 hashes shared across split | 0 |
| Never-Moderate baseline (test) | 0.9883 accuracy |
| Features per image | 411 |
| Feature table | `features.csv`, 6,400 rows × 413 columns |
| NaN / infinite values | 0 / 0 |
| Duplicate feature rows | 0 |

Mean pixel intensity per class (train): Mild Demented 66.77 ± 5.32, Moderate Demented 68.90 ± 4.97, Non Demented 73.51 ± 6.62, Very Mild Demented 69.28 ± 7.12. The classes overlap heavily on brightness alone — the strongest single-feature correlation with the label is only 0.1725 (pixel-histogram bin 2).

![Images per class (train + test, n=6,400)](figures/class-balance.png)

![Sample images, 4 per class](figures/sample-images.png)

![Mean image per class](figures/mean-images.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (5-fold, training images only)

| Model | CV accuracy | CV std | CV macro-F1 |
|---|---|---|---|
| SVM (RBF, tuned) | 0.8988 | 0.0083 | 0.8608 |
| Logistic Regression | 0.6113 | 0.0114 | 0.5714 |
| XGBoost | 0.6754 | 0.0092 | 0.4590 |
| Random Forest | 0.6020 | 0.0067 | 0.3018 |

SVM tuning: best params C=50, gamma=scale; best 3-fold CV macro-F1 0.8172; PCA kept 151 components.

### Test set (n = 1,280)

| Model | Features | Train accuracy | CV accuracy | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Recall Mild | Recall Moderate | Recall Non | Recall Very Mild |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SVM (RBF, tuned) | 411 | 1.0000 | 0.8988 | 0.9164 | 0.9466 | 0.8878 | 0.9145 | 0.8314 | 0.8667 | 0.9511 | 0.9020 |
| Logistic Regression | 411 | 0.6537 | 0.6113 | 0.5875 | 0.5162 | 0.6255 | 0.5479 | 0.5523 | 0.8000 | 0.6703 | 0.4793 |
| XGBoost | 411 | 0.9691 | 0.6754 | 0.6672 | 0.7456 | 0.4519 | 0.4791 | 0.3140 | 0.0667 | 0.8233 | 0.6035 |
| Random Forest | 411 | 1.0000 | 0.6020 | 0.5820 | 0.5516 | 0.3195 | 0.2933 | 0.0174 | 0.0000 | 0.9338 | 0.3268 |

Best model on macro-F1: **SVM (RBF, tuned)**. Random Forest's Moderate recall is 0.0000 and its Mild recall 0.0174 — it predicts almost everything Non Demented.

### Classification report — SVM (RBF, tuned), test set (n = 1,280)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Mild Demented | 0.9728 | 0.8314 | 0.8966 | 172 |
| Moderate Demented | 1.0000 | 0.8667 | 0.9286 | 15 |
| Non Demented | 0.9136 | 0.9511 | 0.9320 | 634 |
| Very Mild Demented | 0.9000 | 0.9020 | 0.9010 | 459 |
| **Accuracy** | | | **0.9164** | **1,280** |
| Macro avg | 0.9466 | 0.8878 | 0.9145 | 1,280 |
| Weighted avg | 0.9177 | 0.9164 | 0.9161 | 1,280 |

Majority-class baseline (always predict Non Demented): 0.4953.

![Confusion matrices for all four models](figures/confusion-matrices.png)

### Feature importance (Random Forest, top 15 principal components)

PC1 0.0333, PC4 0.0280, PC3 0.0245, PC6 0.0238, PC2 0.0191, PC10 0.0163, PC26 0.0138, PC133 0.0126, PC8 0.0112, PC93 0.0105, PC104 0.0103, PC31 0.0099, PC149 0.0092, PC38 0.0088, PC24 0.0088. The importance is spread thinly across components — no single component carries the classification.

![Random Forest feature importance (top 15 principal components)](figures/feature-importance-rf.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 5,120 training images, refitting scaler + PCA + model inside every fold. SVM CV accuracy 0.8988 ± 0.0083, CV macro-F1 0.8608; test accuracy 0.9164 and test macro-F1 0.9145 sit within 0.06 of CV, so the test result is not a lucky split.
- **Train/test gap:** SVM train accuracy 1.0000 vs test 0.9164 (gap 0.0836); Random Forest 1.0000 vs 0.5820 (gap 0.4180); XGBoost 0.9691 vs 0.6672 (gap 0.3019); logistic regression 0.6537 vs 0.5875 (gap 0.0662). The trees memorise the training images; the SVM's gap is modest by comparison.
- **Overfit / underfit verdict:** ceiling-limited for the SVM (train 1.0, CV 0.8988, test 0.9164 — a small train–test gap with CV close to test means the model generalises as well as it can; the limit is the features). Random Forest and XGBoost overfit badly (train 1.0/0.97, CV 0.60/0.68). Logistic regression underfits the same features (train 0.6537).
- **Honest reading of 0.9164:** the score is real under the stated protocol, and its limits are the protocol's limits. The data carries no patient IDs, so slices from the same person may sit on both sides of the split — every number here is therefore slightly optimistic, and a patient-level split is impossible on this data. The Moderate recall (0.8667) rests on 15 test images. A never-Moderate model still scores 0.9883 accuracy, which is why macro-F1, not accuracy, is the number to quote.
- **Data quality:** 0 missing and 0 infinite feature values, 0 duplicate feature rows, 0 byte-duplicate images across the split.

## 9. Final prediction demo

The last notebook cell runs the best model (SVM, RBF tuned) live on the first 3 held-out test images:

| Sample | Predicted | True | Verdict |
|---|---|---|---|
| 0 | Very Mild Demented | Very Mild Demented | CORRECT |
| 1 | Mild Demented | Mild Demented | CORRECT |
| 2 | Non Demented | Non Demented | CORRECT |

**Correct: 3 / 3.**

## 10. Future plan

1. **Patient-level split:** obtain or reconstruct subject IDs and re-split by patient — the single most important validation this dataset currently cannot support.
2. **Convolutional model:** compare the 411 hand-crafted features against a fine-tuned CNN on raw slices, keeping the same split so the comparison is fair; the quality gate predicts the CNN should beat 0.9164 if it can see ventricle size and hippocampal atrophy.
3. **More Moderate images:** 64 Moderate scans in total is the binding limit for that class — 15 test images cannot support a tight recall estimate.
4. **Feature pruning:** drop the low-importance HOG components and re-check CV and test accuracy.
5. **Augmentation:** test whether rotation/flip augmentation of the training slices (not the test set) lifts CV macro-F1.
6. **Calibration:** check predicted probabilities per class before any screening use.

## 11. References

- Alzheimer MRI Disease Classification Dataset — brain MRI slices, 128×128 grayscale, four dementia stages, 6,400 images. (Data provenance; the image files are not shipped in this repository.)
- Scikit-learn — SVC with grid search, StandardScaler, PCA, StratifiedKFold cross-validation, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- OpenCV, scikit-image, SciPy — image decoding, HOG, LBP and DCT feature extraction.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `12-alzheimer-mri-github.ipynb` — 33 code cells, all executed with stored outputs (execution counts 1–33, 0 errors). Run top to bottom; it regenerates `features.csv` (6,400 rows) and `results_summary.csv`.
- **Files needed:** the image parquet files under `data/` (train + test, 6,400 images) — **not shipped in the repository**; place them under `data/` next to the notebook to rerun the image-decoding cells. The cached feature table `features.csv` (6,400 rows × 413 columns) is in the working folder and is loaded directly when present.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, OpenCV, scikit-image, SciPy, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the PCA, the SVM, the forest and the CV folds, so a rerun gives the same numbers.
- **Split rule (exact):** the dataset's own train/test division — train 5,120 images, test 1,280 images — applied before any scaler or PCA is fitted. Train/test class shares match within 1.4 points per class.
- **Expected outputs:** SVM (RBF, tuned, C=50, gamma=scale, 151 PCA components) test accuracy 0.9164, macro-F1 0.9145, CV accuracy 0.8988; quality-gate verdict `ceiling-limited`; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.

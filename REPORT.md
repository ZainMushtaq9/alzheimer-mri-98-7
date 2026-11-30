# Alzheimer MRI Disease Classification — 98.7% PyTorch CNN (reproduction)

## Complete Report — Repo 12 of the GitHub 200-Notebooks Project

**Notebook:** `alzheimer-mri-98-7.ipynb` (48 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**No-markdown rebuild (29 November 2026, user rule):** the notebook contains
**0 markdown cells — code cells only**. All 30 EDA cells are code cells, each
starting with a short `print("EDA N")` line. All explanation, graphs and
tables live in this report and in `README.md`.

**What this rebuild is — and what it is not.** The source is a PyTorch CNN
trained on a Kaggle P100 GPU. This machine has **no GPU and no PyTorch
installed** (`torch` is not in the project Python environment), so the full
GPU CNN training was **not** run locally and is **not** claimed here. Instead
this repo runs a **documented small verified run**: handcrafted image
features (DCT + intensity + pixel histogram, 40 dims per image, the same
feature family as repo 07) with an RBF SVM, a downsampled-pixel Logistic
Regression baseline, and a Random Forest — all on the **full** dataset
(train 5,120 / test 1,280, the source's own parquet split, no re-split, no
augmentation). The verified test accuracy is **0.7586 (Random Forest)** and
**0.7227 (SVM)** — far below the source's claimed 98.7%. That gap is the
honest finding of this repo: the 98.7% comes from a learned CNN on a GPU,
and handcrafted features cannot reproduce it. Nothing in this report claims
a CNN result that was not run.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/chandlerkenworthy/alzheimer-mri-98-7-pytorch-cnn?scriptVersionId=185932621 |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/12-alzheimer-mri-98-7/alzheimer-mri-98-7-pytorch-cnn.ipynb` (32,407 bytes, as downloaded with `kaggle kernels pull`) |
| Author | Chandler (Kaggle username `chandlerkenworthy`) |
| Last run on Kaggle | 2024-06-28 (129 votes at download time) |
| License | Apache 2.0 (shown on the Kaggle notebook page) |
| Dataset used by the source | Alzheimer MRI Disease Classification Dataset (parquet train/test, dataset id 5152637) |
| Models in the source | Baseline PyTorch CNN (10 epochs), + augmentation (15 epochs), Tuned CNN with Mish + Dropout (20 epochs); transfer learning with ResNet34 / DenseNet / VGG16 tried and abandoned (~80%) |

**Attribution:** This repo is a reproduction of the Kaggle notebook above.
The original work is by Chandler, licensed under Apache 2.0. The new
notebook, the 30-cell EDA, the handcrafted-feature verified run, the
validation tables and this report are new work built on it. The source
notebook is kept unchanged in `_source-archive/12-alzheimer-mri-98-7/` for
audit only; it is not part of this repo folder.

**Important note on the source claim.** The downloaded source file has
**35 code cells, 18 markdown cells and 0 stored outputs** (all execution
counts are empty). The **98.7% in the title is the only place that number
appears** — there is no accuracy value stored in the file to copy. What the
source text does say: the baseline CNN reaches **97% on the test set**
(markdown, cell 29), augmentation adds **0.3%**, and the tuned model is
described only as "practically perfect" with no exact number. Section 5
therefore lists the source claim as "98.7% (title only, no stored output)"
and compares it with the numbers this project actually measured.

What the source code does (by cell number in the downloaded file):

- **Cells 1–2:** PyTorch imports; device `cuda` / `mps` / `cpu`; base dir
  `/kaggle/input/alzheimer-mri-disease-classification-dataset/.../Data/`;
  label map 0 Mild, 1 Moderate, 2 Non, 3 Very Mild Demented.
- **Cells 4–9:** reads the train/test parquet files with pandas/pyarrow;
  decodes each `image` dict (`bytes` key) with `cv2.imdecode` to a
  grayscale array.
- **Cells 12–16:** sample plots; class-count bar chart; notes the dataset
  has almost no Moderate cases (~5,000 train images).
- **Cells 18–26:** `BaselineCNN` — Conv2d(1→32) + MaxPool + BatchNorm +
  Conv2d(32→64) + MaxPool + Linear(64·32·32→128) + Linear(128→4);
  AdamW, lr 0.001, 10 epochs, batch 32; evaluated on the **training** set
  (the author notes this is "dreadful practice") and then on test (97%).
- **Cells 31–39:** augmentation — RandomHorizontalFlip p=0.3,
  RandomVerticalFlip p=0.3, GaussianBlur, RandomRotation ±45°, normalise
  mean 0.485 / std 0.229; same CNN, 15 epochs; +0.3% over baseline.
- **Cells 42–43:** transfer learning (ResNet34/DenseNet/VGG16, frozen
  except the last layer, grayscale duplicated to 3 channels) — kept only as
  a commented-out string; the author reports ~80% and that it "did not
  help".
- **Cells 46–50:** `TunedCNN` — same shape with Mish activations,
  LeakyReLU and Dropout p=0.2; AdamW, 20 epochs; weights saved to
  `tuned_model.pt`. LR scheduling was tried and made things worse.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Alzheimer MRI Disease Classification Dataset |
| Kaggle slug used | `tofael088/alzheimer-mri-disease-dataset` |
| License | Apache 2.0 (dataset README) |
| Origin | Falah G. Salieh, `Falah/Alzheimer_MRI` on Hugging Face, 2023 (cited in the dataset README) |
| Local copy in this repo | `data/Alzheimer MRI Disease Classification Dataset/Data/` — `train-00000-of-00001-c08a401c53fe5312.parquet` (22,643,887 bytes) + `test-00000-of-00001-44110b9df98c5585.parquet` (5,645,961 bytes) + `README.md` (27 MB total) |
| Images | **6,400** — train **5,120**, test **1,280** (the source's own split) |
| Classes (4) | Mild Demented, Moderate Demented, Non Demented, Very Mild Demented |
| Image size | **128×128 grayscale uint8, every image** (verified on all 6,400) |
| Aspect ratio | 1.0 (square) for every image |
| Duplicates | **0** — no duplicated md5 hash in train, in test, or across the split |

**Dataset identification.** The source kernel's attached dataset (id
5152637) resolves to the `tofael088` copy by an exact filename match: its
two parquet files have byte-for-byte the same names the source code loads
(`train-...-c08a401c53fe5312.parquet`, `test-...-44110b9df98c5585.parquet`),
and the class totals match the classic 6,400-image release exactly
(Non 3,200, Very Mild 2,240, Mild 896, Moderate 64).

**Class counts**

| Class | Train | Test | Total | Share |
|---|---|---|---|---|
| Mild Demented (0) | 724 | 172 | 896 | 14.0% |
| Moderate Demented (1) | 49 | 15 | 64 | 1.0% |
| Non Demented (2) | 2,566 | 634 | 3,200 | 50.0% |
| Very Mild Demented (3) | 1,781 | 459 | 2,240 | 35.0% |
| **Total** | **5,120** | **1,280** | **6,400** | 100% |

Train and test shares match closely (e.g. Non 50.1% vs 49.5%), so the split
is stratified in practice. The Moderate class is the whole story of this
dataset: **64 images total, 49 to learn from, 15 to be tested on**. A model
that never predicts Moderate still scores 98.8% accuracy on the test set
by ignoring it — the headline accuracy of any model on this data is
dominated by the two big classes.

**Splits used in this repo (seed 42):** the source's own parquet split —
train 5,120 / test 1,280. No re-split was made, so every number below is
directly comparable to the source's own test evaluation.

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line. Every cell produces a real output
(table or chart). EDA cells only read the decoded image arrays; they do not
change the training data or the results. Sample images are drawn with the
fixed seed 42.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Inventory shape, columns, dtypes | Shapes, columns, dtypes, nulls | Train (5,120, 2), test (1,280, 2); columns `image`, `label`; 0 nulls |
| 2 | First 5 train rows | Label, class, byte size, md5 | First rows are Mild/Non/Moderate; byte sizes ~3.3–4.9 KB |
| 3 | Last 5 train rows | Same for the tail | Nothing unusual at the end of the file |
| 4 | Train label counts | Counts + % | Non 2,566 (50.1%), Very Mild 1,781 (34.8%), Mild 724 (14.1%), Moderate 49 (1.0%) |
| 5 | Test label counts + bar chart | Counts + % | Non 634 (49.5%), Very Mild 459 (35.9%), Mild 172 (13.4%), Moderate 15 (1.2%) |
| 6 | Combined counts + bar chart | Counts + % (n=6,400) | Non 3,200 (50.0%), Very Mild 2,240 (35.0%), Mild 896 (14.0%), Moderate 64 (1.0%) |
| 7 | Sample image grid 4×4 | Random images, one row per class | Real axial brain MRIs; all four classes look alike at a glance |
| 8 | Image dimensions | Height × width counts | **All 6,400 images are 128×128**; aspect ratio 1.0 |
| 9 | Encoded image size + boxplot | JPEG bytes per image | Train mean 4,392 B (median 4,459; 3,343–4,947); test mean 4,395 B — near-identical |
| 10 | Mean intensity per class + bar chart | Mean ± std pixel value | Non 73.51, Very Mild 69.28, Moderate 68.90, Mild 66.77 — Non is brightest, gaps are small |
| 11 | Intensity histograms per class | 4 histograms (200 images/class) | Background peak at 0 dominates every class; tissue shoulder 50–200 |
| 12 | Mean image per class | 4 mean images | Same brain shape in every class; classes differ in brightness, not shape |
| 13 | Std image per class | 4 std images | Variation concentrates on the brain outline and ventricles |
| 14 | Pixel stats per class (100/class) | Mean/std/min/max/p5/p95 | Means 66.85–73.21; p5/p25 are 0.0 everywhere (background-dominated) |
| 15 | DCT band energies (20/class) | DC + 16 band means | DC: Non 4,629, Moderate 4,419, Very Mild 4,323, Mild 4,225; bands fall with frequency in every class |
| 16 | LBP histograms (10/class) | 18-bin uniform-LBP histograms | One LBP bin dominates every class, so texture differences are subtle |
| 17 | Duplicates (md5 of image bytes) | Dup counts train/test/cross | **0 duplicates anywhere** — no byte-identical image appears twice |
| 18 | Train vs test label shares + chart | % comparison | Shares match within ~1 point per class; the split is effectively stratified |
| 19 | Moderate scarcity | Counts, ratios | 64 total; Non is 50× more common; ignoring Moderate still gives 98.8% test accuracy |
| 20 | Intensity percentiles (100/class) | p5/p25/p50/p75/p95 | p50: 16–18; p75: 139–150; p95: 217–224 — nearly identical across classes |
| 21 | Non Demented sample grid | 8 images | Typical axial slices, ventricles visible |
| 22 | Very Mild Demented sample grid | 8 images | Indistinguishable from Non by eye |
| 23 | Mild Demented sample grid | 8 images | Same layout; slightly darker on average |
| 24 | Moderate Demented sample grid | 8 images | Only 49 exist in train; no visual pattern separates them |
| 25 | Centre vs corner brightness | Centre 32×32 vs corners, per class | Centre 114.6–138.0 vs corners 3.6–4.2 — brain in the middle, black border outside |
| 26 | Overall pixel histogram (16 bins) | Counts + % + chart | Bin 0 (pixels 0–15) holds the large majority of all pixels |
| 27 | Row bands (top/middle/bottom) | Mean per band, per class | Middle band 98.0–109.6 vs top 51.4–55.1 and bottom 49.8–54.4 — brain sits in the middle rows |
| 28 | Per-image mean intensity distribution | Histograms per class | Wide spread inside every class (means roughly 40–110); brightness alone cannot separate classes |
| 29 | Per-image mean intensity boxplot | Boxplot by class | Boxes overlap heavily — no class is separated by mean brightness |
| 30 | EDA summary table | Totals, classes, duplicates | 6,400 images, 4 classes, 0 duplicates, 40 features per image for modelling |

**Main EDA conclusions:** the four classes are the same kind of image —
same size, same layout, same brightness range — and differ only subtly
(Non Demented is a few grey levels brighter on average; its centre is
138.0 vs 114.6–122.9 for the others). The Moderate class is vanishingly
small (1% of the data). There are no duplicates and no corrupt images, and
the train/test split is balanced. Everything in the EDA says the same
thing: this is a hard fine-grained task for handcrafted features, and any
high accuracy must come from learned (CNN) features, not from brightness
or texture summaries.

---

## 4. Models

**What was NOT run:** the source's PyTorch CNNs (baseline, augmented,
tuned) and its transfer-learning attempts. This machine has no GPU and no
PyTorch, and the task forbids claiming a full CNN training result that was
not run. The verified run below is a CPU-only, scikit-learn pipeline on
handcrafted features — the same feature family repo 07 used for leukaemia
images (DCT + intensity + texture summaries).

**Features (40 per image)** — extracted from the decoded 128×128
grayscale image, identical code for train and test:

| Feature group | How it is built | Dims |
|---|---|---|
| DCT | `cv2.dct` on the image resized to 64×64; DC coefficient + 16 log10 band energies over the first 2,048 AC coefficients + DCT mean / std / energy | 20 |
| Intensity | Mean / std / max / min of the 128×128 image | 4 |
| Pixel histogram | 16-bin histogram over 0–255 (via `bincount`) | 16 |
| **Total** | | **40** |

Feature checks: **NaN count 0, inf count 0** on train and test. Full
table: `outputs/tables/feature_summary.csv`. One deliberate omission: no
LBP in the modelling features — `skimage` uniform LBP costs ~0.1 s/image
(≈11 min for 6,400 images); LBP is shown in EDA 16 only, on 10 images per
class.

| Model | Features | Preprocessing (fit on train only) | Settings |
|---|---|---|---|
| **SVM (main)** | 40 handcrafted | StandardScaler + PCA (0.99 → **28 components**, variance kept 0.9901) | RBF, `class_weight=balanced`, GridSearchCV 3-fold over C [0.5, 1, 10] × gamma [scale, 0.01] → best **C=10, gamma=scale** (CV 0.7006) |
| Logistic Regression (baseline) | 16×16 downsampled pixels (256 dims, scaled 0–1) | StandardScaler + PCA (50 comps, variance kept 0.7134) | `max_iter=1000`, `class_weight=balanced` |
| Random Forest | 40 handcrafted | StandardScaler (trees do not need it, kept for a shared pipeline) | `n_estimators=300`, `class_weight=balanced_subsample`, seed 42 |

No augmentation was used in the verified run (the source's augmentation
belongs to its CNN training loop and cannot be applied to precomputed
handcrafted features). The source's own train/test parquet split was used
as the split — no re-split, no validation carve-out from train.

---

## 5. Results — claimed vs reproduced

> **⚠️ READ FIRST — the headline claim is NOT reproduced.** The source
> title claims **98.7%** (no stored output in the file; the text mentions
> 97% for the baseline CNN and "practically perfect" for the tuned CNN).
> The verified run below reaches **0.7586 at best (Random Forest, test
> n=1,280)** and **0.7227 (SVM)**. The gap is real and expected: the
> source's number comes from a GPU-trained CNN that learns its own
> features; handcrafted DCT/histogram features on this dataset top out in
> the low-to-mid 0.70s. Do not quote 98.7% as a result of this repo.

| Model | Claimed accuracy (source) | Reproduced train accuracy (n=5,120) | Reproduced test accuracy (n=1,280) | Test precision (macro) | Test recall (macro) | Test F1 (macro) |
|---|---|---|---|---|---|---|
| SVM (DCT+hist+PCA, C=10) | 98.7% (title only) | **0.8893** | **0.7227** | 0.7598 | 0.6800 | 0.6947 |
| Logistic Regression (16×16 pixels+PCA50) | 98.7% (title only) | 0.5459 | 0.5227 | 0.4083 | 0.5450 | 0.4199 |
| Random Forest (40 features) | 98.7% (title only) | **1.0000** | **0.7586** | 0.8273 | 0.5645 | 0.6154 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** Random Forest has the best test accuracy (0.7586)
but memorised the training set (train 1.0000) — its test number is the
honest one, and the train/test gap of 0.24 is the overfitting warning. The
SVM is the most balanced model (train 0.8893 → test 0.7227; the smallest
train/test gap and the best macro F1, 0.6947). The pixel Logistic
Regression is barely above the majority-class baseline (0.5227 vs 0.4953
for always predicting Non Demented) — raw downsampled pixels carry almost
no staging signal for a linear model. For context, the majority-class
baseline on the test set is 634/1,280 = **0.4953**, and chance (1/4) is
0.25.

**Per-class test results**

SVM (test n=1,280):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Mild Demented | 0.4962 | 0.7558 | 0.5991 | 172 |
| Moderate Demented | 1.0000 | 0.5333 | 0.6957 | 15 |
| Non Demented | 0.8384 | 0.7445 | 0.7886 | 634 |
| Very Mild Demented | 0.7047 | 0.6863 | 0.6954 | 459 |

Random Forest (test n=1,280):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Mild Demented | 0.8211 | 0.4535 | 0.5843 | 172 |
| Moderate Demented | 1.0000 | 0.2000 | 0.3333 | 15 |
| Non Demented | 0.7909 | 0.8770 | 0.8317 | 634 |
| Very Mild Demented | 0.6973 | 0.7277 | 0.7122 | 459 |

Logistic Regression (test n=1,280):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Mild Demented | 0.2963 | 0.5116 | 0.3753 | 172 |
| Moderate Demented | 0.1250 | 0.6667 | 0.2105 | 15 |
| Non Demented | 0.7058 | 0.6356 | 0.6689 | 634 |
| Very Mild Demented | 0.5060 | 0.3660 | 0.4248 | 459 |

Full tables: `outputs/tables/classification_report_svm.csv`,
`classification_report_logreg.csv`, `classification_report_rf.csv`.

**Error pattern:** the dominant confusion in all three models is
**Mild ↔ Non ↔ Very Mild** — the three large classes bleed into each
other (SVM: 61 Non images called Mild, 101 Non called Very Mild, 76 Very
Mild called Non). Moderate is almost never predicted (SVM predicts it 8
times, RF 3 times, all correct when it does — precision 1.0000 in both —
but recall 0.53 / 0.20 on n=15, so those precisions rest on 8 and 3
correct predictions respectively and are not meaningful evidence).

---

## 6. Model validation

### 6.1 5-fold cross-validation (SVM, training set, n=5,120)

StratifiedKFold, 5 splits, shuffle, seed 42. The pipeline (scaler + PCA +
SVM with the grid's best params) is refit inside each fold, so this is
honest about preprocessing leakage. Full table: `outputs/tables/cv_table.csv`.

| Fold | CV accuracy | CV F1 (macro) |
|---|---|---|
| 1 | 0.7051 | 0.6910 |
| 2 | 0.7393 | 0.7319 |
| 3 | 0.7070 | 0.6990 |
| 4 | 0.7344 | 0.7200 |
| 5 | 0.7207 | 0.6632 |
| **Mean ± std** | **0.7213 ± 0.0155** | **0.7010 ± 0.0267** |

**Reading:** the cross-validated accuracy (0.7213) agrees with the
hold-out test accuracy (0.7227) to within 0.15 points, and the fold spread
is small (±0.0155). The SVM result is stable, not a lucky split — it is
just much lower than the source's CNN claim.

### 6.2 SVM tuning grid (3-fold CV on train)

| C | gamma | CV accuracy |
|---|---|---|
| **10** | **scale** | **0.7006** |
| 10 | 0.01 | 0.6084 |
| 1 | scale | 0.5820 |
| 0.5 | scale | 0.5568 |
| 1 | 0.01 | 0.5449 |
| 0.5 | 0.01 | 0.5316 |

Full table: `outputs/tables/svm_grid.csv`. C=10 dominates; gamma=scale
beats gamma=0.01 at every C.

### 6.3 Confusion matrices (test set, n=1,280; rows = true, columns = predicted)

SVM (925 correct, 355 errors):

|  | Mild | Moderate | Non | Very Mild |
|---|---|---|---|---|
| **Mild** | **130** | 0 | 15 | 27 |
| **Moderate** | 3 | **8** | 0 | 4 |
| **Non** | 61 | 0 | **472** | 101 |
| **Very Mild** | 68 | 0 | 76 | **315** |

Random Forest (971 correct, 309 errors):

|  | Mild | Moderate | Non | Very Mild |
|---|---|---|---|---|
| **Mild** | **78** | 0 | 29 | 65 |
| **Moderate** | 2 | **3** | 0 | 10 |
| **Non** | 8 | 0 | **556** | 70 |
| **Very Mild** | 7 | 0 | 118 | **334** |

Logistic Regression (669 correct, 611 errors):

|  | Mild | Moderate | Non | Very Mild |
|---|---|---|---|---|
| **Mild** | **88** | 11 | 25 | 48 |
| **Moderate** | 3 | **10** | 1 | 1 |
| **Non** | 87 | 29 | **403** | 115 |
| **Very Mild** | 119 | 30 | 142 | **168** |

Chart: `outputs/figures/confusion_matrices.png`.

### 6.4 Feature importance (Random Forest)

Full table: `outputs/tables/feature_importance.csv`. The top features are
pixel-histogram bins, not DCT bands: hist_08 0.0740, hist_02 0.0694,
hist_01 0.0492, int_mean 0.0417, hist_03 0.0380, dct_dc 0.0361,
hist_07 0.0357, hist_04 0.0348, hist_05 0.0311, dct_std 0.0279,
dct_mean 0.0276, dct_band_07 0.0252. In other words the forest leans on
the overall brightness distribution — consistent with the EDA finding
that Non Demented images are a few grey levels brighter. No single
feature dominates (top share 7.4%), so the signal is diffuse.

### 6.5 What was not validated

- No ROC-AUC: the source does not compute it and the comparison here is
  on hard predictions.
- No patient-level split: the dataset carries no patient/subject IDs, so
  the split is by image. Slices from the same subject could sit on both
  sides of the train/test split, which would make even these modest
  numbers optimistic.
- No external test set: all results are hold-outs from the same single
  6,400-image collection.
- No CNN comparison: the source's CNN was not re-run (no GPU, no torch).

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (21 files)

| File | Content |
|---|---|
| `eda05_test_balance.png` | Test class counts (634 / 459 / 172 / 15) |
| `eda06_combined_balance.png` | Combined class counts (3,200 / 2,240 / 896 / 64) |
| `eda07_sample_grid.png` | 4×4 random sample images, one row per class |
| `eda09_bytes_boxplot.png` | Encoded image size (bytes) by split |
| `eda10_intensity_by_class.png` | Mean pixel intensity per class |
| `eda11_intensity_histograms.png` | Intensity histograms per class |
| `eda12_mean_images.png` | Mean image per class |
| `eda13_std_images.png` | Std image per class |
| `eda15_dct_bands.png` | DCT band-energy curves per class |
| `eda16_lbp_histograms.png` | Uniform-LBP histograms per class |
| `eda18_train_test_compare.png` | Train vs test class shares |
| `eda21_non_grid.png` | 8 Non Demented sample images |
| `eda22_verymild_grid.png` | 8 Very Mild Demented sample images |
| `eda23_mild_grid.png` | 8 Mild Demented sample images |
| `eda24_moderate_grid.png` | 8 Moderate Demented sample images |
| `eda25_centre_corner.png` | Centre vs corner brightness per class |
| `eda26_pixel_hist.png` | Overall pixel histogram (train) |
| `eda28_image_mean_dist.png` | Per-image mean intensity distribution per class |
| `eda29_intensity_boxplot.png` | Per-image mean intensity boxplot by class |
| `confusion_matrices.png` | Test confusion matrices, all 3 models |
| `feature_importance.png` | Top 12 Random Forest features |

### Tables — `outputs/tables/` (19 files)

| File | Content |
|---|---|
| `eda06_combined_counts.csv` | Combined class counts and percentages |
| `eda10_intensity_by_class.csv` | Mean/std pixel value per class |
| `eda14_pixel_stats.csv` | Pixel mean/std/min/max/p5/p95 per class (100 images/class) |
| `eda15_dct_by_class.csv` | DCT DC + 16 band energies per class |
| `eda18_train_test_compare.csv` | Train vs test counts and shares per class |
| `eda20_intensity_percentiles.csv` | Intensity p5/p25/p50/p75/p95 per class |
| `eda25_centre_corner.csv` | Centre vs corner mean brightness per class |
| `eda26_pixel_hist.csv` | Overall pixel histogram (16 bins) |
| `eda27_row_bands.csv` | Top/middle/bottom row-band means per class |
| `eda30_summary.csv` | EDA summary (totals, classes, duplicates) |
| `feature_matrix.csv` | The 40-feature matrix (6,400 rows) used for training |
| `feature_summary.csv` | Per-feature mean/std/min/max over the training set |
| `svm_grid.csv` | SVM tuning grid results (3-fold CV accuracy) |
| `cv_table.csv` | 5-fold CV accuracy and F1 (macro), SVM pipeline |
| `model_comparison.csv` | Train vs test accuracy, precision, recall, F1 — 3 models |
| `classification_report_svm.csv` | Per-class precision/recall/F1, SVM test (n=1,280) |
| `classification_report_logreg.csv` | Per-class precision/recall/F1, Logistic Regression test |
| `classification_report_rf.csv` | Per-class precision/recall/F1, Random Forest test |
| `feature_importance.csv` | Random Forest feature importance (40 features) |

### Models — `outputs/models/` (5 files)

| File | Content |
|---|---|
| `svm.joblib` | SVM (C=10, gamma=scale, rbf, balanced) |
| `scaler.joblib` | StandardScaler (fit on train only) |
| `pca.joblib` | PCA, 28 components (fit on train only) |
| `rf.joblib` | Random Forest (300 trees) |
| `logreg_pixels.joblib` | Logistic Regression on 16×16-pixel PCA features |

### Other files in this folder

| File | Content |
|---|---|
| `alzheimer-mri-98-7.ipynb` | **The new notebook** — 48 code cells, 0 markdown cells, executed, no errors |
| `alzheimer-mri-98-7-pytorch-cnn.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/12-alzheimer-mri-98-7/` for audit only |
| `data/Alzheimer MRI Disease Classification Dataset/Data/` | The dataset (2 parquet files, 6,400 images, 27 MB) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **The source claim is not reproduced.** The 98.7% is a GPU CNN result;
   this repo's verified run tops out at 0.7586 (test). The two numbers
   describe different models on different hardware, and only the second
   was measured here.
2. **No GPU, no PyTorch on this machine.** The source's CNN training loop
   was not executed at all — not even a small CNN run, because `torch` is
   not installed in the project environment. A small CPU CNN was not
   substituted; the handcrafted-feature run is the verified result.
3. **Handcrafted features are weak for this task.** DCT bands, intensity
   stats and pixel histograms capture brightness and coarse texture, not
   the anatomical patterns (ventricle size, hippocampal atrophy) a CNN
   learns. That is why the SVM stalls at 0.72 while the source's CNN
   reports 0.97+.
4. **Moderate Demented is unlearnable at this size.** 49 train / 15 test
   images. Its precision of 1.0000 (SVM, RF) rests on 8 and 3 correct
   predictions; its recall (0.53 / 0.20) is the honest number, and any
   per-class claim about Moderate is noise.
5. **Random Forest memorised the training set** (train 1.0000, test
   0.7586). Its test accuracy is still the best measured, but the model
   itself is overfit and should not be quoted without the train number
   beside it.
6. **No patient-level split is possible.** The dataset has no subject IDs,
   so slices from the same person may appear in both train and test. All
   numbers here (and the source's) may be optimistic for that reason.
7. **No augmentation in the verified run.** The source's augmentation
   (flips, blur, ±45° rotation) is part of its CNN training loop; the
   handcrafted pipeline has no equivalent, and augmentation would most
   plausibly have helped the Moderate class it most needs.
8. **Single small dataset, no external test set.** All results are
   hold-outs from the same 6,400-image Kaggle/Hugging Face collection,
   derived from OASIS/ADNI-style scans. Results do not generalise to other
   scanners, populations or staging criteria without re-validation.
9. **Execution was interrupted twice by transient disk-quota errors**
   (Errno 122) while sibling jobs filled the shared disk; the final run
   below is a complete clean re-execution from the start (exit code 0, 48
   cells, 0 errors). The reported numbers were additionally cross-checked
   with an identical standalone rerun of the modelling cells from the
   saved `feature_matrix.csv` (same seed, same code path) and matched
   exactly.
10. **Not a medical device.** This is a learning / portfolio notebook. It
    must not be used to diagnose Alzheimer's disease or to make treatment
    decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 12-alzheimer-mri-98-7

# 2. Download the dataset (about 27 MB) if data/ is empty
~/workspace/venv_nb/bin/kaggle datasets download \
  -d tofael088/alzheimer-mri-disease-dataset -p data --unzip

# 3. Use the project Python environment
#    (scikit-learn, pandas, pyarrow, opencv, scikit-image, matplotlib, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  alzheimer-mri-98-7.ipynb \
  --output alzheimer-mri-98-7.ipynb \
  --ExecutePreprocessor.timeout=3600
```

The notebook expects
`data/Alzheimer MRI Disease Classification Dataset/Data/` with the two
parquet files named exactly as the source loads them
(`train-00000-of-00001-c08a401c53fe5312.parquet`,
`test-00000-of-00001-44110b9df98c5585.parquet`). Running it regenerates
all files under `outputs/figures/`, `outputs/tables/` and
`outputs/models/`. Runtime for the verified run was **about 18 minutes**
(29 Nov 2026, 18:22–18:41 PKT; most of it is the Logistic Regression fit
and the two GridSearchCV/CV passes under a heavily loaded VM — the
feature extraction itself takes about 2 minutes for all 6,400 images).

Environment used for the verified run: Python 3.12.3; numpy 2.5.5;
scikit-learn 1.9.1; pandas 3.1.1; pyarrow 26.0.1; opencv-python-headless
5.1.0; scikit-image 0.26.0; Pillow 13.0.0; matplotlib 3.11.2. No torch, no
GPU (CPU only).

**Run history (for reproducibility):** the first execution attempt failed
at EDA 5 with `OSError: [Errno 122] Disk quota exceeded` while writing
`eda05_test_balance.png`; a second attempt ran through EDA, feature
extraction, the SVM grid and 5-fold CV, then failed at
`model_comparison.csv` with the same transient quota error (sibling jobs
were filling the shared disk at the time). The final run is a complete
clean re-execution from the start.

---

## 10. License / attribution

- **Source notebook** (Chandler / chandlerkenworthy, Kaggle, last run
  2024-06-28): Apache License 2.0. Source:
  https://www.kaggle.com/code/chandlerkenworthy/alzheimer-mri-98-7-pytorch-cnn?scriptVersionId=185932621
- **Dataset:** Alzheimer MRI Disease Classification Dataset, Kaggle
  `tofael088/alzheimer-mri-disease-dataset`, **Apache 2.0**. Original:
  Falah G. Salieh, `Falah/Alzheimer_MRI`, Hugging Face, 2023.
- **This reproduction, EDA, verified run, validation and report:** new
  work for the GitHub 200-notebooks project, released under the same
  Apache 2.0 terms as the source notebook. If you reuse this notebook,
  please credit the original Kaggle author (Chandler) and link the source
  notebook above.

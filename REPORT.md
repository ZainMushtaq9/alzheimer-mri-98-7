# Alzheimer's MRI Classification: A Near-Duplicate Audit of the Falah Fixed Split (DCT/HOG/LBP + SVM)

**Corrected technical report — Phase 12 of the Master Autonomous Research Audit (Project 12).**
**Status:** corrected public technical report / reproducibility artefact. **Not submitted to any journal, conference, or preprint server.** See §14 for the venue decision.

## 1. The honest headline

On the Falah/Alzheimer_MRI fixed 80/20 split (6,400 slices, 128×128, four classes), a tuned RBF-SVM on 411 hand-crafted DCT/HOG/LBP features scored test accuracy **0.9164** (bootstrap 95% CI [0.9008, 0.9313], macro-F1 0.9145, 5-fold CV 0.8988 ± 0.0083). That number is **not** a generalisation number. A pixel-cosine audit of the same split found that **93.98% of the test slices (1,203 of 1,280) have a ≥0.99 pixel-cosine counterpart in training** (median max-cosine 0.9930; 100% have a ≥0.95 counterpart; 0 have a ≥0.999 counterpart). On the **77 test slices with no ≥0.99 pixel-cosine training counterpart, the same SVM scored 0.7273** (Wilson 95% CI [0.6188, 0.8142]), a **−0.1891 drop** (−0.1797 after class-mix adjustment); on the strict subset (n=33) it scored 0.6970 (Wilson [0.5266, 0.8262]). The SVM still led every comparator on both clean subsets (0.7273 vs XGBoost 0.5325 / logistic regression 0.5065 / Random Forest 0.4026 on the 77) — **the ranking survives; the level collapses.** The staged model outputs hard labels only (no probabilities).

![Figure 1 — The leakage finding. Left: share of the 1,280 test slices with a ≥0.99 pixel-cosine counterpart in training (93.98%) vs the pixel-clean remainder (6.02%, n=77). Right: tuned RBF-SVM accuracy on the full fixed test split (0.9164, bootstrap 95% CI [0.9008, 0.9313]) vs the pixel-clean subset (0.7273, Wilson 95% CI [0.6188, 0.8142]) and the strict subset (0.6970, Wilson [0.5266, 0.8262]).](figures/figure-g1-leakage.png)

**Figure 1 — The leakage finding (new in this corrected report; no staged figure showed it).** The fixed-split headline and the clean-subset score disagree by 19 points. A report that leads with 0.9164 and treats the audit as a limitation is stating a number its own audit refutes; this corrected report leads with the audit instead (Phase 11 ruling O9-4: audit-first).

## 2. Abstract

This report classifies 6,400 brain MRI slices (128×128 grayscale) from the Falah/Alzheimer_MRI dataset (v1.0, 2023; Hugging Face; Apache-2.0) into four file-label classes — Mild Demented, Moderate Demented, Non Demented, Very Mild Demented — using 411 hand-crafted features (DCT zigzag band energies, HOG gradients, LBP texture, intensity statistics, pixel histograms, a regional grid and centre/corner summaries), reduced by PCA (95% variance) inside the pipeline, on the dataset's own 5,120/1,280 train/test split. The classes are sharply imbalanced: Moderate Demented is 1.0% of the images (64 of 6,400), so accuracy alone is meaningless — a model that never predicts Moderate still scores 0.9883 test accuracy. Models are therefore ranked by macro-F1, with per-class recall reported throughout.

The tuned RBF-SVM (C=50, gamma scale, 151 PCA components) reaches test accuracy **0.9164 on the fixed split** (bootstrap 95% CI [0.9008, 0.9313]; macro-F1 0.9145, bootstrap 95% CI [0.8794, 0.9396]; 5-fold CV accuracy 0.8988 ± 0.0083, CV macro-F1 0.8608), with per-class recall 0.8314 (Mild; Wilson 95% CI [0.7683, 0.8800]), 0.8667 (Moderate; 13/15, Wilson 95% CI [0.6212, 0.9626]), 0.9511 (Non; Wilson 95% CI [0.9314, 0.9653]) and 0.9020 (Very Mild; Wilson 95% CI [0.8713, 0.9259]). Logistic regression (0.5867), XGBoost (0.6672) and Random Forest (0.5820) all fall far behind on the same features, and the SVM led on all three seeds (0.9164 in each) and on both clean subsets.

The headline is qualified by the audit in §1, which is the result of this report: 93.98% of the test slices have a ≥0.99 pixel-cosine counterpart in training, and the same SVM scores **0.7273 (n=77, Wilson 95% CI [0.6188, 0.8142])** on the slices with no such counterpart — a −0.1891 drop. The honest accuracy of this pipeline is therefore **~0.70–0.73, not 0.9164**, and the clean-subset number itself carries a ±9.8 pp Wilson half-width (n≈844 would be needed for ±3 pp). The deficit vs the published same-corpus numbers is real and over-powered at n=1,280 (0.9164 vs Deenadayalan et al. 2026, 0.9594, and Al-Hatab et al. 2026, 0.9719; 80% power at n/group 494 and 268 respectively; power 0.9946/1.0000 at n=1,280 on a pooled-SE basis). The data carries no patient IDs, so a patient-level split is impossible on this data; labels are taken on trust from the provider, with no independent ground truth. The staged model outputs hard labels only — it has no probability output, so there is no usable confidence estimate and no screening, diagnostic, staging, deployment or triage use is supportable. This is a reproducibility and audit artefact on a public benchmark corpus, not a clinical study. The notebook, the feature table, the results table and the audit trail are the deliverables; no journal submission as a research article is made or claimed (see §14).

## 3. Gap — what was already known, and what this audit adds

Alzheimer's MRI classification on this 6,400-image corpus was a solved-and-published problem before this project was written (files dated 4 Dec 2026). Nothing in §§4–5 below is a first: the recipe, the metrics, and the leakage caveats were all published first, and this section states that plainly.

- **The recipe predates the project.** Kaplan et al. 2023 (ExHiF, *Med. Eng. Phys.* 115:103971) used exemplar HOG+LBP+LPQ handcrafted features with a cubic SVM on the same 6,400-image Kaggle set and reported **100% accuracy (10-fold CV)**. Sharma et al. 2022 combined transfer-learning features with an SVM classifier on a near-identical 6,200-image subset (0.9175). The HOG+LBP+PCA+SVM pattern is established; Project 12's exact 411-feature mix is new only in the trivial sense that no two handcrafted recipes share a feature count.
- **The metrics predates the project.** Macro-F1 ranking and selection (Deenadayalan et al. 2026), per-class recall reporting (Al-Hatab et al. 2026, Tables 3–4), and the never-Moderate baseline argument were all published before this project. The imbalance-aware reporting in this report is sound practice, not an innovation.
- **The leakage caveat predates the project.** Al-Hatab et al. 2026 (§3.1) state the data has no subject identifiers and that only image-level, not patient-level, accuracy can be assessed; Deenadayalan et al. 2026 (§5.13) frame all accuracies as slice-level upper bounds and report that **91.0% of test slices had a training counterpart with cosine similarity ≥0.99** (874/960) on this corpus. Hechkel et al. 2026 flag minority-class scores as statistically unreliable.
- **The numbers trail the published ones.** The strongest same-corpus slice-level test accuracies are Hussain et al. 2025, 0.994; Yaqoob et al. 2024, 0.992; Hechkel et al. 2026 (ViT), 0.9798; Al-Hatab et al. 2026, 0.9719; Deenadayalan et al. 2026, 0.9594; DEMNET (Murugan et al. 2021), 0.9523. Project 12's 0.9164 sits 3.6 points below the weakest of these (DEMNET), 4.3 below Deenadayalan, and 7.8 below the strongest (Hussain). Within classical ML, ExHiF's cubic SVM reached 100% (10-fold CV) with handcrafted HOG/LBP features — a different evaluation from a held-out test, so the gap is not a clean ranking, but it destroys any "best handcrafted/SVM" claim. The one classical-ML comparator Project 12 clearly beats is Khasanah et al.'s K-NN (0.46–0.50 on Canny-edge + Hu-moment features).

**What this audit adds** (corroboration and extension of the published Deenadayalan et al. 2026 near-duplicate audit — not a first audit):

1. A **pixel-space** screen (full 128×128 pixel cosine on the 1,280-image fixed test split): 93.98% ≥0.99, vs Deenadayalan's 91.0%. The two shares are **not directly comparable**: theirs used 32×32 downscaled, L2-normalised pixel cosine on a 960-image test fold under a 70/15/15 split (per a secondary summary of the paper); this audit uses full 128×128 pixel cosine on 1,280 images under the fixed 80/20 split — so the 91.0% vs 93.98% gap is confounded by representation *and* split.
2. The **clean-subset re-scoring**: the same SVM re-scored on the 77 slices with no ≥0.99 counterpart (0.7273, Wilson [0.6188, 0.8142]) and the strict subset (n=33; 0.6970), with Wilson intervals — which Deenadayalan did not publish as a re-scored accuracy.
3. The demonstration that **the ranking survives while the level collapses**: the SVM leads every comparator on the full test, on all three seeds, and on both clean subsets.
4. The **calibration gap**: the staged model has no probabilities at all; decision-function softmax ECE is 0.2370, and a Platt refit (a different classifier) gives ECE 0.0829 (see §8.5).

No Kaggle-notebook census is claimed anywhere in this report: the Code-tab count for the Kaggle mirror was not verifiable in this audit (text fetch failed; a live-browser read is still open, item O1). No claim is made here about what "most notebooks" do.

## 4. What the audit found — the leakage finding, in full

### 4.1 The near-duplicate screen

The split was checked for byte-identical copies by md5: 5,120 unique hashes of 5,120 training images and 1,280 of 1,280 test images, **0 shared across the split — no byte-identical copies**. That rules out byte-identical copies only; it does not establish that there is no leakage. The pixel-space screen (Phase 6; re-verified from freshly decoded pixels in Phases 10 and 11, max |difference| vs the stored array 4.58e-07) gives the measured result:

| Quantity | Value |
|---|---|
| Test slices with a ≥0.99 pixel-cosine counterpart in training | **1,203 / 1,280 = 93.98%** |
| Median / mean / min max-cosine | 0.9930 / 0.9923 / 0.9523 |
| Test slices with a ≥0.95 counterpart | 1,280 / 1,280 = 100% |
| Test slices with a ≥0.999 counterpart | 0 / 1,280 = 0% |
| Nearest-neighbour label agreement | 0.9984 |

The pattern is adjacent-slice near-duplication (no pixel-exact duplicates): the test set is overwhelmingly near-duplicated in training. Two control screens show the threshold is representation-specific, not vacuous: 16×16 aHash exact matches are 22.73%, while the 8×8 hash's 99.7% and the raw-feature cosine's 100% are brightness/gross-anatomy dominated and are reported as such, not as duplication evidence; standardised/PCA-space cosine ≥0.99 is 0.0000 (the wrong threshold for that space; median max 0.71–0.72). At threshold 0.95 the clean subset is n=0, so the cap at 77 clean slices is a property of the data, not of the threshold choice.

![Figure 2 — Distribution of each test slice's maximum pixel-cosine similarity to any training slice (n=1,280). Median 0.9930, min 0.9523; 93.98% lie at or above 0.99 and 100% at or above 0.95. The clean subset is the 77 slices below 0.99.](figures/figure-g2-similarity-distribution.png)

**Figure 2 — Near-duplicate similarity distribution (new; G2).** Every test slice has a training slice at cosine ≥0.95; the distribution is piled against 1.0, which is why the fixed-split accuracy is inflated.

### 4.2 The 411 features — what they are, and what they are not

- **411 hand-crafted features per image.** DCT zigzag band energies (17), LBP histogram (10), intensity statistics and percentiles (9), 16-bin pixel histogram (16), HOG gradients (324), a 4×4 regional mean/std grid (32) and centre/corner summaries (3) — built from the 128×128 grayscale slice, with no pretrained network involved. This is a design choice, not an innovation (see §3).
- **Macro-F1 as the ranking metric.** Models are compared on macro-F1 and per-class recall, not accuracy; the never-Moderate 0.9883 baseline is computed and printed so the reader can see what accuracy alone would hide. Sound practice, published before this project (§3).
- **Duplicate check by md5 — reframed.** All 5,120 training and 1,280 test images are hashed: 5,120 and 1,280 unique hashes respectively, 0 shared across the split — **no byte-identical copies**. That does **not** mean there is no leakage: the pixel screen in §4.1 found 93.98% near-duplicates. The md5 result and the near-duplicate result must be read together; either alone misleads.
- **Preprocessing order (the narrow fact).** The split happens before any scaler or PCA is fitted, and the 5-fold cross-validation refits the whole pipeline (scaler + PCA + model) inside every fold. That is true and verified in the notebook source. It is a statement about preprocessing order only. The dataset-level leakage measured in §4.1 is unaffected by it, and no "leakage-free" label is used anywhere in this report — the phrase is retired entirely (see the audit note in §13).
- **The ceiling reading is retired.** The notebook's quality gate once read train 1.0000 / CV 0.8988 / test 0.9164 as "the limit is the features". That reading is contradicted twice over: ExHiF 2023 reached 100% 10-fold CV with the same feature families and classifier on this corpus, and the published same-corpus numbers (0.9594, 0.9719) sit above 0.9164 with power ≈1 to detect the gap (§8.4). At most, 0.9164 is the ceiling of *this* 411-feature pipeline on *this* split — and even that is not a demonstrated bound (the gate thresholds are arbitrary; the verdict is interpretive, not a formal test). The corrected notebook renames the gate verdict to the mechanical "consistent-on-split" and prints the audit reading instead (see §12).

### 4.3 Feature contributions (ablations) and the PCA plateau

The "DCT/HOG/LBP" framing overstates LBP's contribution. Single-family SVM results (tuned per arm; Phase 5):

| Feature set | Test accuracy | Macro-F1 | CV accuracy |
|---|---|---|---|
| Full 411 features | 0.9164 | 0.9145 | 0.8988 |
| DCT + HOG + LBP (351) | 0.8969 | 0.8950 | 0.8711 |
| HOG only (324) | 0.8836 | 0.8937 | 0.8535 |
| No HOG (87) | 0.8797 | 0.8838 | 0.8598 |
| Intensity / histogram / grid / centre / corner only (60) | 0.8156 | 0.8064 | 0.8137 |
| DCT only (17) | 0.6914 | 0.6984 | 0.6820 |
| LBP only (10) | **0.3836** | 0.2763 | 0.3928 |

LBP-only scores 0.3836 — below the 0.4953 majority baseline. HOG (0.8836 alone) and the intensity/histogram/grid set (0.8156) do the work. One exact-duplicate feature pair exists: `dct_dc` ≡ `int_mean` (r = 0.99999982); dropping it leaves test 0.9164 / F1 0.9145 unchanged, so it is documented, not removed. Three features are constant 0.0 on all 5,120 training images (and on test): `int_min`, `int_p10`, `int_p25`. They contribute zero variance, so they change no fitted number; the corrected notebook's cell-14 checks now list them explicitly rather than dropping them, so the 411-feature count stays exact.

PCA at 95% variance keeps **151 components — a plateau, not an optimum**: k=200 gives 0.9211 (+0.0047, inside noise). Sensitivity (test accuracy): k=10: 0.6797; k=25: 0.8359; k=50: 0.8867; k=75: 0.8984; k=100: 0.9016; k=151: 0.9164; k=200: 0.9211; variance 0.80 (88 components): 0.9047; 0.90 (123): 0.9156; 0.99 (215): 0.9180. 151 is not called optimal anywhere in this report.

## 5. Methodology

1. **Load** the local parquet files (`train-00000-of-00001-c08a401c53fe5312.parquet`, `test-00000-of-00001-44110b9df98c5585.parquet`) from `data/` and decode the images to 128×128 grayscale arrays. The original run decoded 6,400 images in 5 seconds; the Phase 3 re-execution took 46 seconds for the same step — the timing is machine/load-dependent and is quoted here as the original run's timing, not a property of the method.
2. **Explore:** class counts per split, mean pixel intensity per class, sample-image grid, mean image per class, md5 duplicate check across the split, train vs test class shares.
3. **Extract** 411 features per image (DCT, LBP, intensity, pixel histogram, HOG, regional grid, centre/corner). The feature matrix is cached to `features.csv` (6,400 rows × 413 columns: split + label + 411 features). On later runs the cache is **loaded directly when present, not regenerated** — and the corrected notebook now asserts a value checksum on the loaded cache (sha256 of the 411 feature values: `f7510f93bf4789f74f415f1e779d60b66aa529110bb92ec0212bc2d8984da86e`), so a wrong-valued cache can no longer pass silently on names/counts/labels alone.
4. **Check** the feature table: 0 NaN, 0 infinite values, 0 duplicate feature rows; all 411 features float64. The constant features `int_min`, `int_p10`, `int_p25` are listed by the check (see §4.3).
5. **Split** on the dataset's own train/test division (train 5,120, test 1,280) — before any scaler or PCA is fitted.
6. **Build** one pipeline per model: StandardScaler → PCA (95% variance) → model. Tune the RBF-SVM by 3-fold grid search over C (1, 10, 50) × gamma (scale, 0.01), scoring macro-F1.
7. **Train** four models: tuned RBF-SVM, Random Forest (150 trees), XGBoost (150 trees, depth 4) and logistic regression.
8. **Validate** with 5-fold stratified cross-validation on the training images only, refitting the whole pipeline inside every fold, scoring accuracy and macro-F1. Per-fold values are printed by the corrected notebook and tabulated in §7.1.
9. **Evaluate** on the 1,280 held-out test images: accuracy, macro precision/recall/F1, per-class recall, classification report, confusion matrices and Random Forest feature importance. All metrics are saved to `results_summary.csv`. The staged model outputs **hard labels only** (the SVM is built without `probability=True`; cell 19 source verified) — there are no predicted probabilities to evaluate, calibrate, or threshold.

## 6. Dataset

The data are the Alzheimer MRI Disease Classification Dataset — **Falah/Alzheimer_MRI, version 1.0, 2023, author Falah.G.Salieh, Hugging Face (https://huggingface.co/datasets/Falah/Alzheimer_MRI), licence Apache-2.0** (dataset card shipped with the data; the card asks users to cite the Falah 2023 entry). Kaggle mirror: `tofael088/alzheimer-mri-disease-dataset`. The corpus is a re-host of the canonical Kaggle 6,400-image 4-class corpus (identical class counts, 128×128, same class names); pixel-level identity vs the tourist55/marcopinamonti JPEGs was **not** verified (open item O3). The image files are **not** shipped in the repository; the figures in this report are the notebook's own plots and the audit figures built from the audit records.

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
| Feature table | `features.csv`, 6,400 rows × 413 columns; sha256 `1b1ea064a6b02adc04015d867bc319c64bd2a59abc6acfd42885b935fb65fa46` |
| NaN / infinite values | 0 / 0 |
| Duplicate feature rows | 0 |

Parquet files on disk (Phase 2): train `train-00000-of-00001-c08a401c53fe5312.parquet` (22,643,887 B; sha256 `b3b247af61f36fb8499f9243fed844dbc4f90a72395e276ac966bda1fb1ce071`); test `test-00000-of-00001-44110b9df98c5585.parquet` (5,645,961 B; sha256 `35439152496cb6f6b76df442fde831177a4aa78a82295ff977ad5974952ece81`). All 6,400 images decode via cv2 (grayscale), 0 corrupt; every image exactly 128×128 uint8. Per-partition characteristics: train 5,120 (Mild 724 / Moderate 49 / Non 2,566 / Very Mild 1,781; shares 14.1% / 1.0% / 50.1% / 34.8%); test 1,280 (Mild 172 / Moderate 15 / Non 634 / Very Mild 459; shares 13.4% / 1.2% / 49.5% / 35.9%). Train/test class shares match within 1.4 points per class (max gap 1.1 pp, Very Mild). No per-partition feature table is tabulated: the feature table is one 6,400-row file with a split column, and its checks (0 NaN / 0 inf / 0 duplicate rows) hold for the whole table.

Mean pixel intensity per class (train): Mild Demented 66.77 ± 5.32, Moderate Demented 68.90 ± 4.97, Non Demented 73.51 ± 6.62, Very Mild Demented 69.28 ± 7.12. The classes overlap heavily on brightness alone — the strongest single-feature correlation with the label is only 0.1725 (pixel-histogram bin 2, `hist_02`).

![Figure 3 — Images per class (train + test, n=6,400).](figures/class-balance.png)

**Figure 3 — Class balance (staged F1, re-rendered at 300 dpi).** Bar labels recomputed exact from the feature table: 896 / 64 / 3,200 / 2,240.

![Figure 4 — Sample images, 4 per class.](figures/sample-images.png)

**Figure 4 — Sample images (staged F2, re-rendered at 300 dpi).** 4×4 grid, one row per class; all 16 panels pixel-verified against the `RandomState(42)` selection (Pearson r 0.9968–0.9987, best match = claimed cell in all 16).

![Figure 5 — Mean image per class.](figures/mean-images.png)

**Figure 5 — Mean image per class (staged F3, corrected tick-free version, re-rendered at 300 dpi).** The staged figure still showed axis ticks and gridlines on panels 1–3 (the notebook's cell-7 `axes[i]` leaked-variable bug); the corrected notebook uses `axes[class_id]` and all four panels are tick-free. Panel data verified vs recomputed class means (r 0.90 / 0.90 / 0.91 / 0.99; the lower values on panels 1–3 in the staged figure were the tick labels and gridlines inside the crop, not a data mismatch).

**Structural limitations (stated, not fixed):** no patient/subject IDs exist (the parquet files carry only `image` + `label`), so no patient-level split is possible and subject leakage is unquantifiable; labels are taken on trust from the provider, with no independent ground truth — the outcome is a file code, and the diagnostic criteria, assessor and timing behind it are unknown; Moderate is 64 images / 15 in test (mitigated by the Wilson intervals in §7, not repaired); the raw images are not shipped in the project folder; there is no saved model file and no `results_summary.csv` inside the original `github/` folder (the CSV exists at the project root only — the corrected package in `corrected/` does include both, see §12).

## 7. Results — the models under the audit

All numbers below come from the corrected notebook's clean-kernel re-execution and `results_summary.csv`, cross-checked against the independent audit refits (Phases 5, 6, 9, 10, 11 — 45 VERIFIED, 1 WITHIN TOLERANCE, 0 discrepancies in Phase 11). Nothing is estimated or rounded beyond the four decimals shown, except where an interval is quoted. **Every headline number in this section is a fixed-split number and must be read with the clean-subset number beside it (§7.3).**

### 7.1 Cross-validation (5-fold, training images only)

| Model | CV accuracy | CV std | CV macro-F1 | CV macro-F1 std | Per-fold CV accuracy |
|---|---|---|---|---|---|
| SVM (RBF, tuned) | 0.8988 | 0.0083 | 0.8608 | 0.0154 | 0.8848 / 0.9092 / 0.8955 / 0.9014 / 0.9033 |
| Logistic Regression | 0.6109 | 0.0117 | 0.5724 | 0.0403 | 0.5986 / 0.6279 / 0.6074 / 0.6211 / 0.5996 |
| XGBoost | 0.6754 | 0.0092 | 0.4590 | 0.0159 | 0.6670 / 0.6660 / 0.6826 / 0.6719 / 0.6895 |
| Random Forest | 0.6020 | 0.0067 | 0.3018 | 0.0079 | 0.6006 / 0.5996 / 0.5938 / 0.6016 / 0.6143 |

Per-fold CV macro-F1: SVM 0.8779 / 0.8598 / 0.8732 / 0.8337 / 0.8597; Logistic Regression 0.5712 / 0.6254 / 0.6062 / 0.5455 / 0.5137; XGBoost 0.4389 / 0.4828 / 0.4536 / 0.4484 / 0.4715; Random Forest 0.2959 / 0.2966 / 0.2977 / 0.3021 / 0.3170. The standard deviations are population standard deviations (ddof = 0) of the five fold values, as computed by the notebook's `cross_validate` path. The logistic-regression row is the authoritative **pinned-environment rerun of the corrected notebook (its own `cross_validate` outputs)** — the manual per-fold path gives CV accuracy 0.6113 / CV F1 0.5714, i.e. exactly the *staged* values; the two paths differ by ±0.001 of run-to-run wobble (P5-02), and the manual-path values are recorded here, not printed as results. The Phase 12 clean-kernel re-execution of the corrected notebook landed on the other side of that wobble (CV accuracy 0.6113 / CV F1 0.5714, folds 0.5996 / 0.6279 / 0.6084 / 0.6211 / 0.5996 and 0.5649 / 0.6254 / 0.6073 / 0.5455 / 0.5137); the row printed here stays the pinned rerun per M-07, and `results_summary.csv` carries the re-executed values.

SVM tuning: best params C=50, gamma=scale; best 3-fold CV macro-F1 0.8172; PCA kept 151 components. The tuning ridge is flat: C=10 with gamma=scale gives identical test numbers and identical predictions to C=50, and the gamma=0.01 branch is rejected (5-fold CV macro-F1 ≈0.49). Tuning optimism (C6) and test-based selection bias (C7) both quantify to exactly 0.0000 (Phase 6) — the tuned-vs-test-selected gap is not where this project fails; the split is.

![Figure 8 — Per-fold 5-fold CV accuracy (left) and macro-F1 (right) for all four models, with the mean ± std shown. The SVM leads every fold on both measures; logistic regression's fold macro-F1 is the noisiest.](figures/figure-g3-cv-per-fold.png)

**Figure 8 — Cross-validation per fold (new; G3).** First recorded in Phase 5; first plotted here.

### 7.2 Test set (n = 1,280) — fixed split

| Model | Features | Train accuracy | CV accuracy | Test accuracy | Test accuracy 95% CI | Precision (macro) | Recall (macro) | F1 (macro) | Recall Mild | Recall Moderate | Recall Non | Recall Very Mild |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SVM (RBF, tuned) | 411 | 1.0000 | 0.8988 | 0.9164 | bootstrap [0.9008, 0.9313] | 0.9466 | 0.8878 | 0.9145 | 0.8314 | 0.8667 (13/15) | 0.9511 | 0.9020 |
| Logistic Regression | 411 | 0.6541 | 0.6109 | 0.5867 | Wilson [0.5595, 0.6134] | 0.5195 | 0.6251 | 0.5505 | 0.5523 | 0.8000 (12/15) | 0.6688 | 0.4793 |
| XGBoost | 411 | 0.9691 | 0.6754 | 0.6672 | Wilson [0.6409, 0.6925] | 0.7456 | 0.4519 | 0.4791 | 0.3140 | 0.0667 (1/15) | 0.8233 | 0.6035 |
| Random Forest | 411 | 1.0000 | 0.6020 | 0.5820 | Wilson [0.5548, 0.6088] | 0.5516 | 0.3195 | 0.2933 | 0.0174 | 0.0000 (0/15) | 0.9338 | 0.3268 |

The logistic-regression row is refreshed to the re-executed values (staged: train 0.6537, CV 0.6113, test 0.5875, P 0.5162, R 0.6255, F1 0.5479, recall-Non 0.6703). SVM / XGBoost / Random Forest rows are unchanged from the staged values (0 differing columns on re-execution). The Phase 12 clean-kernel re-execution reproduced the staged logistic-regression values instead of the refreshed row above (train 0.6537, CV 0.6113, test 0.5875, P 0.5162, R 0.6255, F1 0.5479, recall-Non 0.6703) — the same ±0.001 run-to-run wobble (P5-02); the row above stays the pinned rerun per M-07, and `results_summary.csv` carries the re-executed values. The SVM's test-accuracy Wilson 95% CI is [0.9000, 0.9304] (1,173/1,280); its macro-F1 bootstrap 95% CI is [0.8794, 0.9396]. Paired bootstrap differences (SVM minus each comparator, accuracy): vs XGBoost 0.2492 [0.2250, 0.2750]; vs Random Forest 0.3344 [0.3078, 0.3617]; vs logistic regression 0.3297 [0.3039, 0.3586] — all far from 0 (see Figure 11).

**Best model on macro-F1 on the fixed split: SVM (RBF, tuned) — with the clean-subset context:** the best model on this split scores **0.7273 on genuinely-unseen slices** (§7.3). Random Forest's Moderate recall is 0.0000 and its Mild recall 0.0174 — it predicts almost everything Non Demented. The SVM led every comparator on the full test, on all three seeds (0.9164 in seeds 42, 0 and 123; sd 0.0000), and on both clean subsets.

### Classification report — SVM (RBF, tuned), test set (n = 1,280), with Wilson 95% CIs on recall

| Class | Precision | Recall | Recall 95% CI (Wilson) | F1-score | Support |
|---|---|---|---|---|---|
| Mild Demented | 0.9728 | 0.8314 | [0.7683, 0.8800] | 0.8966 | 172 |
| Moderate Demented | 1.0000 | 0.8667 | [0.6212, 0.9626] | 0.9286 | 15 |
| Non Demented | 0.9136 | 0.9511 | [0.9314, 0.9653] | 0.9320 | 634 |
| Very Mild Demented | 0.9000 | 0.9020 | [0.8713, 0.9259] | 0.9010 | 459 |
| **Accuracy** | | | **0.9164** | | **1,280** |
| Macro avg | 0.9466 | 0.8878 | | 0.9145 | 1,280 |
| Weighted avg | 0.9177 | 0.9164 | | 0.9161 | 1,280 |

Moderate recall 0.8667 rests on 13/15 — a 34-point Wilson span in which a single additional error moves recall to 0.8000. Quoting 0.8667 bare is a precision the data does not support; every Moderate number in this report carries its n and its interval. Majority-class baseline (always predict Non Demented): 0.4953.

![Figure 6 — Confusion matrices for all four models (single shared colour scale, max 603; per-panel test accuracy and macro-F1 in the titles).](figures/confusion-matrices.png)

**Figure 6 — Confusion matrices (staged F4, regenerated from the re-executed values at 300 dpi).** The staged figure's logistic-regression panel differs from the pinned-environment rerun by 5 cells (Non row 425→424 and 116→117; Very Mild row 106→108, 7→6, 126→125). The Phase 12 clean-kernel re-execution reproduced the staged panel instead (Non row 425/116; Very Mild row 106/7/126) — the same ±0.001 logistic-regression wobble (P5-02); the pinned panel values are the ones recorded in §7.2. SVM / Random Forest / XGBoost panels were exact and are unchanged. All four panels now share one colour scale (max 603), so equal colours mean equal counts across panels; each panel is annotated with its test accuracy and macro-F1. SVM confusion matrix: [[143, 0, 14, 15], [1, 13, 0, 1], [1, 0, 603, 30], [2, 0, 43, 414]].

### Feature importance (Random Forest, top 15 principal components)

PC1 0.0333, PC4 0.0280, PC3 0.0245, PC6 0.0238, PC2 0.0191, PC10 0.0163, PC26 0.0138, PC133 0.0126, PC8 0.0112, PC93 0.0105, PC104 0.0103, PC31 0.0099, PC149 0.0092, PC38 0.0088, PC24 0.0088. The importance is spread thinly across components — no single component carries the classification. The importance ranks **principal components, not HOG features**: "drop the low-importance HOG components" is undefined as written, and the PCs cannot be mapped back to feature families without PCA loadings (the loadings are saved with the corrected package, §12, but no family-level importance is claimed here). The figure below now carries numeric value labels on the bars.

![Figure 7 — Random Forest feature importance (top 15 principal components), with value labels.](figures/feature-importance-rf.png)

**Figure 7 — Random Forest feature importance (staged F5, re-rendered at 300 dpi with value labels).** Values verified against an independent RF refit to 4 dp (max difference 0.0000). Impurity importance on principal components is unvalidated as an explanation (CLAIM 31, PARTIAL in the staged score) — it is shown as a ranking, not as evidence about which image features matter.

![Figure 9 — Ablation test accuracy (tuned SVM per arm). LBP-only (0.3836) falls below the 0.4953 majority baseline; HOG-only (0.8836) and the 60-feature intensity/histogram/grid set (0.8156) do the work; the full 411-feature set scores 0.9164.](figures/figure-g5-ablations.png)

**Figure 9 — Ablation results (new; G5).** Full table in §4.3.

![Figure 10 — PCA sensitivity: tuned-SVM test accuracy vs number of components (k=10…200) and vs variance kept (0.80/0.90/0.95/0.99). The curve is a plateau from k≈100; k=200 (0.9211) is +0.0047 over k=151, inside noise.](figures/figure-g6-pca-curve.png)

**Figure 10 — PCA-sensitivity curve (new; G6).** 151 components is a plateau, not an optimum.

![Figure 11 — Bootstrap 95% CIs (B=2,000, seed 42). Top: SVM test accuracy [0.9008, 0.9313] and macro-F1 [0.8794, 0.9396]. Bottom: paired SVM-minus-comparator accuracy differences, all far from 0.](figures/figure-g7-bootstrap-ci.png)

**Figure 11 — Bootstrap confidence intervals (new; G7).**

### 7.3 The clean subsets — the honest numbers

| Subset | n | Class mix (Mild / Moderate / Non / Very Mild) | SVM accuracy | SVM Wilson 95% CI | SVM macro-F1 | XGBoost | Logistic Reg. | Random Forest |
|---|---|---|---|---|---|---|---|---|
| Full fixed test | 1,280 | 172 / 15 / 634 / 459 | 0.9164 | [0.9000, 0.9304] | 0.9145 | 0.6672 | 0.5867 | 0.5820 |
| Pixel-clean (<0.99) | 77 | 17 / 1 / 33 / 26 | **0.7273** | **[0.6188, 0.8142]** | 0.5218 | 0.5325 | 0.5065 | 0.4026 |
| Strict (pixel <0.99 and standardised <0.99 and aHash16 Hamming >2) | 33 | 12 / 1 / 13 / 7 | 0.6970 | [0.5266, 0.8262] | 0.5185 | 0.4545 | 0.3939 | 0.2727 |

Clean-subset drop vs headline: **−0.1891** (−0.1797 after class-mix adjustment; the strict-subset composition-adjusted drop is −0.1976). Clean-subset Wilson half-width is **±9.8 pp** at n=77; n≈844 would be needed for a ±3 pp half-width at p=0.7273 (≈330 at p=0.9164: Wilson solve 328, normal approximation 327). Only 77 such slices exist in this corpus at the 0.99 threshold, so the honest number cannot be tightened from this data.

Clean-subset confusion matrix (rows true, cols predicted Mild/Moderate/Non/Very Mild): [[7, 0, 4, 6], [0, 0, 0, 1], [0, 0, 27, 6], [1, 0, 3, 22]]. Strict-subset confusion matrix: [[5, 0, 4, 3], [0, 0, 0, 1], [0, 0, 11, 2], [0, 0, 0, 7]]. **Clean-subset Moderate performance is unmeasurable (n=1, 0/1, Wilson [0.0000, 0.7935])** and no clean-subset per-class claim for Moderate is made anywhere in this report — the clean-subset macro-F1 (0.5218) is carried by three classes, not four.

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 5,120 training images, refitting scaler + PCA + model inside every fold. SVM CV accuracy 0.8988 ± 0.0083, CV macro-F1 0.8608; test accuracy 0.9164 and test macro-F1 0.9145 sit within 0.06 of CV (acc gap 0.0176, F1 gap 0.0537 — arithmetic true). **The inference that used to follow from this is withdrawn:** the test split does not run close to CV because the split is lucky — it runs *easier*, because 93.98% of it has a near-duplicate in training. The CV–test agreement is a property of the saturated split, not evidence of generalisation.
- **Train/test gap:** SVM train accuracy 1.0000 vs test 0.9164 (gap 0.0836); Random Forest 1.0000 vs 0.5820 (gap 0.4180); XGBoost 0.9691 vs 0.6672 (gap 0.3019); logistic regression 0.6541 vs 0.5867 (gap 0.0674). The trees memorise the training images; the SVM's gap is modest by comparison — on the fixed split. (Footnote on the XGBoost gap: 0.3019 is the correct arithmetic on the printed 4-dp values; the unrounded values give 0.3020. This report quotes 0.3019 consistently.)
- **Honest reading of 0.9164:** the score is real under the stated protocol, and its limits are the protocol's limits — and the protocol's central limit is the split itself. The data carries no patient IDs, so slices from the same person may sit on both sides of the split. Measured on the pixel-clean subset, the inflation is **−0.1891 (19 points)**, and the clean-subset interval [0.6188, 0.8142] sits entirely below the headline's bootstrap lower bound 0.9008. The Moderate recall (0.8667) rests on 15 test images (Wilson [0.6212, 0.9626]). A never-Moderate model still scores 0.9883 accuracy, which is why macro-F1, not accuracy, is the number to quote — and even macro-F1 (0.9145) is a fixed-split number that falls to 0.5218 on the clean subset.
- **Data quality:** 0 missing and 0 infinite feature values, 0 duplicate feature rows, 0 byte-duplicate images across the split — and 93.98% near-duplicates (§4.1). The quality checks that pass are real; they are not leakage checks.

### 8.1 Error analysis — where the model is wrong

Full test (n=1,280; 107 errors, 8.36%) vs pixel-clean subset (n=77; 21 errors, 27.27%).

| True class | Full test: errors / n (rate) | Clean 77: errors / n (rate) | Clean recall | Clean recall Wilson 95% CI |
|---|---|---|---|---|
| Mild | 29 / 172 (16.9%) | 10 / 17 (58.8%) | 7/17 = 0.4118 | [0.2161, 0.6399] |
| Moderate | 2 / 15 (13.3%) | 1 / 1 (100%) | 0/1 = 0.0000 | [0.0000, 0.7935] |
| Non | 31 / 634 (4.9%) | 6 / 33 (18.2%) | 27/33 = 0.8182 | [0.6561, 0.9139] |
| Very Mild | 45 / 459 (9.8%) | 4 / 26 (15.4%) | 22/26 = 0.8462 | [0.6647, 0.9385] |

**Clean-subset errors concentrate in Mild.** The Mild error rate jumps 16.9% → 58.8% (×3.5) when the near-duplicates are removed; Non rises 4.9% → 18.2%; Very Mild rises only 9.8% → 15.4%. Mild is where near-duplicate memorisation was doing the most work: on the clean subset the model calls Mild correctly only 7/17 times. **The error direction is the same on both sets, and it is asymmetric.** Full test: 15 Mild→Very Mild vs 2 Very Mild→Mild; 14 Mild→Non vs 1 Non→Mild; 43 Very Mild→Non vs 30 Non→Very Mild. Clean subset: 6 Mild→Very Mild, 4 Mild→Non, 6 Non→Very Mild. The model systematically under-calls the milder dementia classes toward Non/Very Mild — the expected direction for a severity continuum — and the clean subset does not change the direction, only the rate. The model over-calls Non (57 of the 107 full-test errors are Non predictions) and Very Mild (46); only 4 errors are Mild predictions and 0 are Moderate predictions. It predicts Moderate only 13 times in the whole test set — the 13 correct Moderate recalls are the only Moderate predictions, plus 0 false ones (precision 1.0000 on n=13 predicted). No error subgroup is identifiable beyond class: with 107 full-test errors and 21 clean-subset errors, no age/sex/scanner subgroup exists in the data to test (no such fields), and no image-level subgroup was tested — the class concentration above is the complete error story this data supports.

![Figure 12 — Per-class recall with Wilson 95% CIs, full fixed test (n=1,280) vs pixel-clean subset (n=77). Mild collapses from 0.8314 to 0.4118; Moderate on the clean subset is n=1 and unmeasurable. Error rates per class are shown alongside.](figures/figure-g8-per-class-recall.png)

**Figure 12 — Per-class recall and error analysis (new; G8).**

### 8.2 Power — the deficit vs published comparators is real

The gaps vs the published same-corpus numbers are real and over-powered at n=1,280. For 80% power (two-proportion normal approximation, α=0.05 two-sided, Phase 6's formula): **n/group 494 vs Deenadayalan 0.9594** (difference 0.0430) and **n/group 268 vs Al-Hatab 0.9719** (difference 0.0555) — the available 1,280 is 2.6–4.8× that. Power at n=1,280 is **0.9946 / 1.0000 on a pooled-SE basis** (unpooled: 0.9948 / 1.0000); z = −4.504 (p 6.67e-06) vs Deenadayalan and z = −6.110 (p 9.94e-10) vs Al-Hatab. The z/p values are indicative only (the comparators' test-n is not verified in hand; the n-for-power figures need no such assumption). The smallest resolvable accuracy difference at n=1,280 is **2.8 pp** (0.0282; Cohen-h method 0.0280; at p=0.7273 it is 4.8 pp). One test image is 0.078 pp, so the test set resolves differences of ~36 images or more. The Cohen-h method gives n/group 480 / 252 — a formula choice, not an error; the deficit conclusion is unchanged under both. **Clean-subset power:** the clean subset (n=77) needs **n≈844 for a ±3 pp Wilson half-width** at p=0.7273 (current half-width ±9.8 pp) and must always be quoted with its interval and its n. Any sentence quoting 0.7273 without its interval (or without "n=77") repeats the same error the staged report made with 0.9164, at smaller n.

### 8.3 Sample size

n is all available data: 6,400 images (5,120 train / 1,280 test) is whatever the file contains — there is no sample-size justification and no sample-size calculation, and none can be constructed retrospectively. The binding limits are the Moderate class (64 slices in total, 15 in test) and the clean subset (77 slices, which does not suffice for a tight honest number: ±9.8 pp at n=77; n≈844 needed for ±3 pp). More data cannot be obtained from this corpus at the 0.99 threshold — only 77 such slices exist.

### 8.4 Calibration — hard labels only

The staged SVM has no `predict_proba` (cell 19 source: `SVC(kernel="rbf", class_weight="balanced", random_state=42)` — no `probability=True`). **The staged model outputs hard labels only; calibration of the staged model as shipped is undefined.** Measured on (a) softmax of the decision function and (b) a Platt-calibrated copy fitted on train only (CalibratedClassifierCV, sigmoid, cv=3) — same protocol as Phases 5 and 10, fresh fits:

| Scores | ECE (10-bin) | Brier (sum over classes) | Log-loss | Test acc | Test macro-F1 |
|---|---|---|---|---|---|
| Decision-function softmax (**pseudo-probabilities — never quoted as probabilities**) | 0.2370 | 0.2394 | — | — | — |
| Platt (sigmoid, cv=3, train only) — **a different classifier** | 0.0829 | 0.1916 | 0.3733 | 0.8961 | 0.8938 |

**Brier-score definition (used consistently throughout this report):** the multiclass Brier score is the sum over classes, averaged over samples: (1/n)·ΣᵢΣₖ(pᵢₖ − yᵢₖ)². The per-entry mean (sklearn's `brier_score_loss` on the ravelled one-hot arrays) is exactly 4× smaller (0.0598 vs 0.2394; 0.0479 vs 0.1916). Only the sum-over-classes form is the standard multiclass Brier score, and only it is quoted here. The raw decision scores are badly miscalibrated as probabilities (ECE 0.2370) — unsurprising, they are margins, not probabilities. Platt scaling on train improves ECE to 0.0829 but still leaves a mediocre Brier (0.1916), and the calibrated wrapper's own argmax accuracy drops to 0.8961 (it averages three fold-models' probabilities, so it is a different classifier from the staged SVM). For a medical-adjacent classifier, the staged model ships with **no usable confidence estimate at all**. Adding `probability=True` to the staged SVC would not patch the model — it changes it (Platt scaling fitted by internal 5-fold CV on top of the decision function; the argmax can shift; fit time rises ~5×), and every headline number would need full re-verification for a feature the audit note does not need. Probabilities are therefore **not** added: hard-labels-only is the resolution (Phase 11 R-04), and any future probability output would be a new model arm, not a patch.

![Figure 13 — Calibration (reliability) diagram. Decision-function softmax values are labelled as pseudo-probabilities: they are margins, not probabilities, and the diagram shows how far they sit from the diagonal (ECE 0.2370). The Platt-calibrated copy (ECE 0.0829) is a different classifier and is shown for comparison only.](figures/figure-g4-calibration.png)

**Figure 13 — Calibration figure (new; G4).** Decision-softmax values are labelled as pseudo-probabilities throughout; there are no probabilities to calibrate for the staged model itself.

## 9. Final prediction demo

The last notebook cell runs the best model (SVM, RBF tuned) live on the first 3 held-out test images:

| Sample | Predicted | True | Verdict |
|---|---|---|---|
| 0 | Very Mild Demented | Very Mild Demented | CORRECT |
| 1 | Mild Demented | Mild Demented | CORRECT |
| 2 | Non Demented | Non Demented | CORRECT |

**Correct: 3 / 3.**

Three correct predictions on three test images prove nothing beyond the test 0.9164 they are drawn from — and on the clean subset the same model is wrong on 21/77. The demo's only honest function is an end-to-end pipeline check.

## 10. Future plan

1. **Patient-level split:** obtain or reconstruct subject IDs and re-split by patient — the single most important validation this dataset currently cannot support. On this data it is a wish, not a plan: no subject key exists in the distributed files, and no such split can be built from them.
2. **Convolutional model:** compare the 411 hand-crafted features against a fine-tuned CNN on raw slices, keeping the same split so the comparison is fair — **against the published numbers, not as a prediction**: published same-corpus CNNs already beat 0.9164 (Deenadayalan 0.9594, Al-Hatab 0.9719, Hechkel ViT 0.9798), and the comparison must be made on the clean subset as well as the fixed split.
3. **More Moderate images:** 64 Moderate scans in total is the binding limit for that class — 15 test images cannot support a tight recall estimate (Wilson [0.6212, 0.9626]).
4. **Feature pruning:** the importance figure ranks *principal components* (PC1…PC24), not HOG features, and the PCs cannot be mapped back to feature families without the PCA loadings. Any pruning proposal must first map PCs to feature families via the saved loadings (§12) and then test dropping low-importance *families* — "drop the low-importance HOG components" is undefined as written.
5. **Augmentation:** test whether rotation/flip augmentation of the training slices (not the test set) lifts CV macro-F1.
6. **Calibration:** the staged model outputs hard labels only — there are no predicted probabilities to check. Any future work that needs probabilities must add a calibrated model as a **new model arm with full re-verification**, not as a patch to the staged SVM. No screening use is contemplated (see §1): no screening, diagnostic, staging, deployment or triage sentence is supportable for this artefact.

## 11. References

- **Dataset:** Falah.G.Salieh (2023). Alzheimer MRI Disease Classification Dataset, version 1.0. Hugging Face: https://huggingface.co/datasets/Falah/Alzheimer_MRI. Licence Apache-2.0. Kaggle mirror: `tofael088/alzheimer-mri-disease-dataset`. (Data provenance; the image files are not shipped in this repository.)
- **Al-Hatab et al. 2026** — SqueezeNet deep features → PCA(100) → EFMM/SVM/kNN; test accuracy 0.9719, CV macro-F1 0.9848. *Diagnostics* 16:2428. doi:10.3390/diagnostics16152428. (Read in full: §§3.1, 4.1–4.5. Its SVM: AUC 0.68, "struggled with both recall and precision"; SVM accuracy not extractable from the fetched text — tables did not render — and not invented here.)
- **Deenadayalan et al. 2026** — CNN–BiLSTM–Attention; test accuracy 0.9594, macro-F1 model selection, exact-duplicate removal + near-duplicate audit (91.0% of test slices with a ≥0.99 training counterpart). *Frontiers in Artificial Intelligence* 9. doi:10.3389/frai.2026.1948601. Published 16 Oct 2026. (Read in full: §§3, 5.12–5.13, Table 17. The 91.0% figure is the prior near-duplicate audit this report corroborates and extends; the representation/split differences are stated in §3.)
- **Kaplan et al. 2023 (ExHiF)** — exemplar HOG+LBP+LPQ handcrafted features + cubic SVM on the same 6,400-image Kaggle set; 100% accuracy (10-fold CV). *Medical Engineering & Physics* 115:103971. doi:10.1016/j.medengphy.2023.103971 (PubMed PMID 37120169). (Abstract read; full-text methods not read — open item O2.)
- **Murugan et al. 2021 (DEMNET)** — CNN + SMOTE balancing; 0.9523 accuracy. *IEEE Access* 9:90319–90329. (Via Deenadayalan Table 17; the 98.67% figure in some secondary summaries refers to a different DEMNET-variant/ensemble configuration and is not used here.)
- **Hechkel et al. 2026** — standalone Vision Transformer; test accuracy 0.9798. *Information* 17:163. doi:10.3390/info17020163. (Read: §§3.1–3.2. Its "subject-wise split" claim is unverified — no mechanism given, no subject key in the distributed data — and is not credited here as a patient-grouped result.)
- **Sharma et al. 2022** — transfer-learning features → SVM / Naïve Bayes / XGBoost permutation voting; accuracy 0.9175. *Diagnostics* 12(8). (Different subset: 6,200 images, not the same 6,400 set.)
- **Hussain et al. 2025** — fine-tuned AlexNet/GoogLeNet/MobileNetV2 transfer learning; 0.994 accuracy. (Via Deenadayalan Table 17; secondary source only.)
- **Yaqoob et al. 2024** — ResNet + self-attention, Bayesian optimisation, feature selection; 0.992 accuracy. (Via Deenadayalan Table 17; secondary source only.)
- **Loddo et al. 2022** — deep ensemble; ~0.97 accuracy. (Via Deenadayalan Table 17; secondary source only.)
- **Khasanah et al.** — K-NN on Canny-edge + Hu-moment features; accuracy 0.4586–0.5047. *International Journal of Artificial Intelligence and Medical Issues* v2i1. doi:10.56705/ijaimi.v2i1.150. (Year of publication not verified from the page read.)
- **Qasim et al.** — SqueezeNet → PCA (99% var.) → KNN/DT/SVM/NN/NB/LR; KNN 0.9748 accuracy. *International Journal of Artificial Intelligence* v15 i1, pp. 695–706. (Same group as Al-Hatab.)
- **Software:** Scikit-learn — SVC with grid search, StandardScaler, PCA, StratifiedKFold cross-validation, classification metrics. XGBoost — gradient-boosted trees (XGBClassifier). OpenCV, scikit-image, SciPy — image decoding, HOG, LBP and DCT feature extraction. NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `12-corrected.ipynb` — 33 code cells, 0 markdown cells, 0 comment lines, 0 docstrings, all executed with stored outputs (execution counts 1–33, 0 errors) in the Phase 12 clean-kernel re-execution. The staged notebook as shipped **cannot run**: its loader cell dropped the `CLASSES` / `TRAIN_FILE` / `TEST_FILE` definitions, so a verbatim copy fails at cell 1 with `NameError: name 'TRAIN_FILE' is not defined` (Phase 3, C1) — the corrected copy restores them, strips the one comment line, and fixes the cell-7 `axes[i]` leaked-variable bug (all four mean-image panels tick-free). Run top to bottom; it loads the cached `features.csv` when present (value checksum asserted, §5 step 3) and regenerates `features.csv` (6,400 rows) only when the cache is absent.
- **Files needed:** the image parquet files under `data/` (train + test, 6,400 images) — **not shipped in the repository**; place them under `data/` next to the notebook to rerun the image-decoding cells. The cached feature table `features.csv` (6,400 rows × 413 columns) is in the working folder and is loaded directly when present.
- **Environment (pinned):** Python 3.12.3; scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5, SciPy 1.18.1, matplotlib 3.11.2, seaborn 0.13.2, XGBoost 3.4.1 (`~/workspace/venv_nb/bin/python`). Random seeds are fixed (`random_state=42`) for the PCA, the SVM, the forest and the CV folds. A rerun gives the same numbers for SVM, XGBoost and Random Forest (0.0000 deltas); **logistic regression reproduces only to ±0.001** (library-version / BLAS wobble, P5-02 — its row is refreshed to the re-executed values in §7, and the manual per-fold path values 0.6113 / 0.5714 differ from the notebook's `cross_validate` path 0.6109 / 0.5724 by that wobble).
- **Split rule (exact):** the dataset's own train/test division — train 5,120 images, test 1,280 images — applied before any scaler or PCA is fitted. Train/test class shares match within 1.4 points per class.
- **Expected outputs:** SVM (RBF, tuned, C=50, gamma=scale, 151 PCA components) test accuracy 0.9164 on the fixed split, macro-F1 0.9145, CV accuracy 0.8988; clean-subset SVM accuracy 0.7273 (n=77); quality-gate verdict `consistent-on-split` (the earlier ceiling verdict is retired, §4.2); final demo 3/3 CORRECT.
- **Saved model (TRIPOD+AI item 22):** `svm_tuned_pipeline.joblib` — the fitted tuned pipeline (StandardScaler → PCA 151 → RBF-SVM, C=50, gamma=scale), refit from `features.csv` under the notebook's exact protocol and verified to give identical test predictions to the notebook's SVM (test 0.9164 / macro-F1 0.9145); `pca_loadings.csv` — the 151-component PCA loadings (411 features × 151 components); `svm_tuned_pipeline.json` — a human-readable sidecar recording the pipeline steps, hyperparameters, training/test split and the verified test numbers; `score_new_image.py` — a minimal scoring script that loads the pipeline and scores one 411-feature row. File sizes are recorded in `MANIFEST.md`. A reader can now score a new image's feature row from the report package alone (the notebook still refits from scratch when run).
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs at 300 dpi (Figures 3–7), extracted unchanged from the re-executed notebook, plus the audit figures built from the audit records (Figures 1, 2, 8–13). Figure list: 1 leakage (G1); 2 similarity distribution (G2); 3 class balance; 4 sample images; 5 mean images; 6 confusion matrices; 7 RF feature importance; 8 CV per-fold (G3); 9 ablations (G5); 10 PCA curve (G6); 11 bootstrap CIs (G7); 12 per-class recall / error analysis (G8); 13 calibration (G4).
- **Protocol / registration / funding / ethics:** no study protocol was prepared; the study was not registered; there was no funding and no funder role; no ethics approval was sought (secondary use of a public de-identified image file) and no informed consent applies; there were no conflicts of interest to disclose and no patient or public involvement. These are statements of absence, recorded here because the checklists require them — not omissions.
- **Outcome-definition caveat:** the outcome is the file's four class labels (a file code). The diagnostic criteria, assessor, assessment timing and imaging protocol behind those labels are unknown; there is no reference standard, and none can be constructed from this file.

## 13. Reporting checklists (appendix)

The tables below are the Phase 9 item-by-item scores **on the staged report** (TRIPOD+AI Table 2, Collins et al., *BMJ* 2024, PMC11019967; CLAIM Table 1, Mongan et al., *Radiol. Artif. Intell.* 2020, PMC8017414 — both read in full 10 Dec 2026), with the single Phase 11 grading correction applied: **TRIPOD+AI item 21 is PARTIAL, not PASS** (the item requires numbers of *participants* and outcome events, and this study has no participants to count — the file has only images). Corrected TRIPOD+AI tally: **PASS 7 / PARTIAL 7 / FAIL 28 / N/A 10** (52 lines). CLAIM tally, unchanged: **PASS 9 / PARTIAL 4 / FAIL 25 / N/A 4** (42 items).

**What the corrected report changes (without claiming a new tally):** the obtainable elements are now present in the body of this report — CIs beside every headline number (§7, §8); the saved model object + PCA loadings + scoring script (§12, item 22); per-partition characteristics (§6); protocol / registration / funding / ethics statements even where the answer is "none" (§12); the outcome-definition caveat (§12); the sample-size statement (§8.3); the calibration section with the Brier definition (§8.4); the error analysis (§8.1); the dataset citation and prior-work context (§§3, 11). Items genuinely unobtainable from this file — the outcome definition itself (8a: diagnostic criteria unknowable), external validation (CLAIM 32), a patient-level split (CLAIM 21), a sample-size justification that more data would repair (TRIPOD+AI 10) — are stated as limitations, not omitted silently. A fresh item-by-item re-score of the *corrected* report is Phase 22 work; no new tally is claimed here, because re-grading requires re-reading the checklists against the corrected text, not re-adding the staged scores.

### TRIPOD+AI (52 lines) — staged-report scores with the item-21 correction

| Item | Verdict | One line |
|---|---|---|
| 1 Title | FAIL | Title names models + outcome but no target population and no development-vs-evaluation statement. |
| 2 Abstract | FAIL | Abstract gives no CIs, no calibration, no data/code availability, no funding/registration; its one limitation is wrong by 19 points. |
| 3a Background | FAIL | No existing models cited anywhere; rationale is the file's quirks, not a care problem. |
| 3b Target population / care pathway | FAIL | No care pathway, no intended user, no deployment context — the model has no stated clinical role. |
| 3c Health inequalities | FAIL | Nothing; the file has no sex, ethnicity, SES or age data and the report does not say so. |
| 4 Objectives | FAIL | Never stated as development vs validation; the study is in fact internal evaluation of off-the-shelf models on one fixed split. |
| 5a Data sources | FAIL | Dataset named generically; no author (Falah), version (v1.0), source (Hugging Face) or licence (Apache-2.0); development and evaluation are the same file split, undisclosed as such. |
| 5b Dates of participant data | FAIL | No dates at all; the 2023 dataset version is known only from the dataset card, not the report. |
| 6a Study setting | FAIL | No setting; no centre, scanner, or acquisition information anywhere. |
| 6b Eligibility criteria | FAIL | No inclusion/exclusion criteria; the file's own selection process is undocumented. |
| 6c Treatments received | N/A | No treatment data exist in the file; correctly absent, but the absence is not stated. |
| 7 Pre-processing / QC | PARTIAL | Pre-processing fully described; quality checking limited to the feature table — no image-level QC, no range check, no subgroup check possible. |
| 8a Outcome definition | FAIL | Outcome is the file's 4 class labels with no diagnostic criteria, no time horizon, no assessment method. |
| 8b Outcome assessors | N/A | Outcome is a file code, not a subjective assessment; no assessor exists to describe. |
| 8c Blinding of outcome assessment | N/A | No blinding applicable to a retrospective file code; not stated, but nothing to blind. |
| 9a Choice of predictors | PASS | All 411 hand-crafted features used, families stated; no pre-selection claimed. |
| 9b Predictor definitions | PARTIAL | Feature definitions given; scanner/acquisition parameters absent; measurement timing not applicable to derived features but unstated. |
| 9c Predictor assessors | N/A | Predictors are computed image features, not subjective assessments. |
| 10 Sample-size justification | FAIL | No justification and no sample-size calculation; n=6,400/1,280 is "all available data" with no statement that it suffices — and the clean subset (n=77) does not suffice for the honest number. |
| 11 Missing data | PASS | Feature table verified 0 NaN / 0 inf, 0 duplicate rows; no rows omitted. |
| 12a Partitioning | PASS | 80/20 fixed split + 5-fold CV on train only, stated. |
| 12b Predictor handling | PASS | StandardScaler + PCA (95% variance) inside pipelines, stated. |
| 12c Model building / tuning | PARTIAL | Types, hyperparameters, grid search and CV fully stated; rationale for choosing the four models absent; tuning procedure described. |
| 12d Heterogeneity across clusters | N/A | Single dataset, single cluster; no heterogeneity to handle — but the single-source limit is not discussed as such. |
| 12e Performance measures | FAIL | Discrimination reported exhaustively with an explicit ranking rationale (macro-F1); calibration absent from the report; no CIs anywhere; no significance test on any comparison. |
| 12f Model updating | N/A | No updating was done; this is a development study with an internal hold-out, not an external evaluation. |
| 12g Prediction calculation | N/A | Same reason as 12f — no external evaluation. |
| 13 Class imbalance | PASS | Imbalance addressed explicitly: macro-F1 ranking, never-Moderate 0.9883 baseline, SVM `class_weight="balanced"`; no recalibration needed for hard-label output. |
| 14 Fairness | FAIL | None, and none possible from this file (no demographic field); the impossibility is not stated. |
| 15 Model output / thresholds | FAIL | Output is hard-label classification (argmax of the SVM decision function); never stated as such, no probability output exists, and no threshold rationale is given. |
| 16 Development vs evaluation data | FAIL | Development and evaluation are a fixed split of one file — the report never states that the "evaluation" is internal only and shares the file's quirks (notably the near-duplicates). |
| 17 Ethics / consent | FAIL | No ethics statement, no consent/waiver statement, no data-governance note (secondary use of clinical images). |
| 18a Funding | FAIL | No funding statement. |
| 18b Conflicts of interest | FAIL | No COI statement. |
| 18c Protocol access | FAIL | No protocol, no statement that none was prepared. |
| 18d Registration | FAIL | No registration, no statement that the study was not registered. |
| 18e Data availability | PARTIAL | Availability stated (images not shipped, parquet filenames given, `features.csv` location stated); source link and licence missing. |
| 18f Code availability | PASS | Notebook is the staged artefact (33 cells, executed); versions unstated but the code itself is present. |
| 19 Patient / public involvement | FAIL | No PPI, no statement that there was none. |
| 20a Participant flow | FAIL | No flow diagram; counts given but no flow (image-level, no exclusions to report). |
| 20b Characteristics | PARTIAL | Per-partition class counts present; mean intensities given; dates and demographics absent; no per-partition feature table. |
| 20c Evaluation-vs-development comparison | N/A | No external evaluation; the internal split's balance is checkable (shares within 1.4 pp) but not tabulated as a comparison. |
| 21 Participants / outcome events | **PARTIAL (corrected — was PASS)** | Train 5,120 / test 1,280 and class counts stated for both; but the counts are images, not participants — the file has no participants to count, so the item is only partly satisfiable. |
| 22 Full prediction model | FAIL | No fitted model object, no coefficients, no saved pipeline — the notebook refits from scratch; a reader cannot score a new image from the report alone. (PCA loadings are not saved either, so the RF importance figure's PCs cannot be mapped back to features.) |
| 23a Performance with CIs | FAIL | No CIs anywhere in the report; subgroup performance is per-class recall without intervals. |
| 23b Heterogeneity in performance | N/A | Single cluster; nothing to report. |
| 24 Model updating results | N/A | No updating done. |
| 25 Interpretation | FAIL | Interpretation is present but there are no previous studies cited to interpret against and no fairness discussion. |
| 26 Limitations | PARTIAL | Real limitations stated; but the central limitation is understated (measured −0.1891), and sample-size uncertainty, single-source provenance and the missing probability output are absent. |
| 27a Handling poor-quality input | FAIL | Nothing — and the pipeline accepts any 128×128 image with no quality gate. |
| 27b User interaction / expertise | FAIL | Nothing. |
| 27c Next steps | PASS | §10 lists patient-level split, CNN comparison, more Moderate images, feature pruning, augmentation, calibration — the right list, correctly framed as future work. |

### CLAIM (42 items) — staged-report scores

| Item | Verdict | One line |
|---|---|---|
| 1 AI methodology identification | PASS | Title/abstract name machine learning, SVM, hand-crafted features. |
| 2 Structured summary | FAIL | Abstract is unstructured and omits CIs, limitations (beyond the wrong qualifier), availability. |
| 3 Background / intended use | FAIL | Background is the file's quirks; no intended clinical role is defined; no related literature summarised. |
| 4 Objectives / hypotheses | FAIL | No hypothesis; objectives never stated as development vs validation. |
| 5 Prospective / retrospective | FAIL | Retrospective nature never stated (it is a retrospective public file). |
| 6 Study goal | FAIL | Goal never classified; "demonstration artefact" appears nowhere. |
| 7 Data sources | FAIL | Dataset named generically; no author/version/source/licence; no reference to previous studies using the same dataset. |
| 8 Eligibility criteria | FAIL | None given. |
| 9 Data pre-processing | PASS | Feature extraction, scaling, PCA, split order all described. |
| 10 Selection of data subsets | PASS | No subset selected beyond the stated 80/20 split; the split is described. |
| 11 Data element definitions | FAIL | Class labels defined; feature definitions given but no CDE references, no data dictionary, no acquisition parameters. |
| 12 De-identification | N/A | Public de-identified file; no de-identification performed by this study — not stated, but nothing to report. |
| 13 Missing data | PASS | Feature table verified 0 NaN / 0 inf; no imputation needed and none claimed. |
| 14 Ground-truth reference standard | FAIL | Ground truth is the file's class label; no reference standard (criteria, assessor, timing) is defined. |
| 15 Rationale for reference standard | FAIL | No rationale; no alternative discussed. |
| 16 Source of annotations | FAIL | Unknown — the file's labels have no provenance in the report. |
| 17 Annotation tools | N/A | No annotation performed; labels came with the file. |
| 18 Inter-/intrarater variability | N/A | No annotation, no raters, no variability to measure. |
| 19 Intended sample size | FAIL | No determination; n=6,400 is whatever the file contains. |
| 20 Partition assignment | PASS | Fixed 80/20 split, stated. |
| 21 Partition disjointness level | FAIL | Partitions are disjoint at **image** level only (md5-verified) — CLAIM item 21 requires patient level or higher for medical images, so that images of the same patient do not appear in each partition. The report admits this cannot be achieved here, which is honest, but the item still fails. |
| 22 Model description | FAIL | Inputs/outputs and hyperparameters stated, but no fitted model — a reader cannot reproduce a prediction for a new image from the report. |
| 23 Software libraries | FAIL | Libraries named but no versions. |
| 24 Parameter initialisation | PASS | Fixed seeds stated for split, CV and models. |
| 25 Training approach | PASS | Four models, fixed hyperparameters, grid search described, no augmentation (correctly none; augmentation is future work). |
| 26 Final-model selection | PASS | Selection by test macro-F1 is stated. The *method* is described transparently; the methodological choice itself (test-based selection) is quantified as exactly 0.0000 by Phase 6 (C7 closed). |
| 27 Ensembling | N/A | No ensembling used. |
| 28 Performance metrics | PARTIAL | Accuracy, macro-F1, precision/recall, confusion matrices — all reported; but no comparison to previously published models, which the item explicitly requires. |
| 29 Significance / uncertainty | FAIL | No CIs, no significance tests anywhere in the report (all exist only in the audit). |
| 30 Robustness / sensitivity | FAIL | None in the report (ablations, PCA sensitivity, multi-seed and clean-subset analyses exist only in the audit). |
| 31 Explainability | PARTIAL | RF impurity importance (top-15 PCs) presented with values; but unvalidated, and the PCs cannot be mapped back to feature families (no loadings), so the explanation does not explain. |
| 32 External validation | FAIL | None — correctly listed as future work, but absent as a result. |
| 33 Participant flow | FAIL | No flow diagram; no exclusions. |
| 34 Demographics / clinical characteristics | FAIL | No demographics or clinical characteristics at all; per-partition class counts exist but are not characteristics of cases. |
| 35 Performance on all partitions | PASS | CV (train) + test metrics for all four models, reported. |
| 36 Diagnostic accuracy + precision | FAIL | Point estimates only; no precision anywhere in the report. |
| 37 Failure analysis | PARTIAL | Confusion matrices provided, and 107 SVM test errors exist to analyse — but no incorrect-case analysis is attempted anywhere in the report. |
| 38 Limitations | PARTIAL | Honest-reading paragraph + future work; but the leakage is understated, uncertainty is absent, and the missing probability output is not listed as a limitation. |
| 39 Implications for practice | FAIL | §10 is future work, not an intended use; no clinical role is defined for the artefact as staged. |
| 40 Registration number | FAIL | None. |
| 41 Protocol access | FAIL | No protocol; code deposit is the notebook itself, but no protocol statement exists. |
| 42 Funding | FAIL | None. |

## 14. Venue decision and audit note

**Venue: corrected technical report (this document), in the project repository, submitted nowhere.** After Phase 12, the framings stand as Phase 11 ruled them: research article **NOT SUBMITTABLE** (the fixes repair the reporting, not the science — TRIPOD+AI 8a/10/22 and CLAIM 14–16/19/32 cannot be repaired from this file at any wording; novelty stays class C, strength NONE); benchmark note **NOT SUBMITTABLE** (the honest headline 0.7273, n=77, ±9.8 pp, is not a benchmark result anyone can use, and the modelling contributes nothing beyond the audit); technical report **SUBMITTABLE** as a corrected public technical report / reproducibility artefact — the honest default venue; dataset-audit note **SUBMITTABLE IN PRINCIPLE** (the only journal-adjacent form: the 93.98% screen, the clean-subset re-scoring, and the calibration gap as a short note, citing Deenadayalan et al. 2026 as the prior audit) — "in principle" because **no journal is named**: naming a venue requires reading that venue's scope, which no phase of this audit has done. The audit note is a possible later condensation of §1 of this report, not a second Phase 12 output. If the user later wants a journal submission, only the audit-note form is a candidate, and it needs a venue scope read first (open item O11-1).

**What this report may and may not claim** (Phase 9 §13, as amended by Phase 11 §7): it may claim the fixed-split numbers only with the split named in the same sentence and the clean-subset number beside them; the 93.98% screen and the 0.7273 / 0.6970 re-scoring with their intervals and n; the ranking-survives-level-collapses result; Moderate recall only as 0.8667 (13/15, [0.6212, 0.9626]); the power footnote; the hard-labels-only calibration gap; the Mild error concentration; the no-patient-ID and labels-on-trust limitations; and that the work is a reproducibility and audit artefact, not a clinical study — with the Deenadayalan representation/split caveat on any 91.0% vs 93.98% comparison. It may not claim any unqualified 0.9164 as a generalisation, diagnostic, or staging accuracy; any first-ness; any Moderate claim without n and CI; any clean-subset per-class claim for Moderate (n=1); any screening, diagnostic, staging, deployment or triage sentence; any "best model" sentence without the clean-subset context; any probability, confidence or calibration claim for the staged model; any novelty beyond corroboration and extension of the Deenadayalan audit; any journal submission as a research article or any named venue; any precision for 0.7273 beyond its ±9.8 pp; or any `probability=True` patch presented as the same model.

**Retired wording (named once, as retired — these phrases appear nowhere else in this report as claims):** the staged report's "leakage-free" label for its preprocessing, its "slightly optimistic" qualifier (three places), its "95% is not honestly reachable from these features alone" ceiling sentence, and its "what was missing" first-ness claim are all retired by this correction. The notebook's quality-gate verdict is renamed from the ceiling label to the mechanical "consistent-on-split", and its "Reading the gate" paragraph is rewritten to the audit reading.

**Decisions recorded:** O9-4 (audit-first) — closed by the Phase 11 ruling, applied throughout this report. O9 (F4 regeneration source) — closed: Figure 6 is regenerated from the re-executed values of the corrected notebook (its own outputs); its logistic-regression panel is this run's values, i.e. the staged panel — the pinned rerun differs by 5 cells (§7.2, P5-02 wobble), and the pinned panel values are recorded there. O9-1 — the clean subset is capped at 77 by the data (at threshold 0.95 it is n=0), not by the threshold choice; no re-thresholding was done. O9-3 — the saved-model decision is implemented (§12: joblib pipeline + PCA loadings + scoring script). O8 — the XGBoost train–test gap is quoted as 0.3019 (correct arithmetic on the printed 4-dp values; unrounded 0.3020) consistently. O9-2 — SHAP / permutation importance was **not** added: the audit note does not need it, impurity importance is already shown to be uninterpretable without PCA loadings, and the only interpretable form (family-level permutation importance) is a new analysis, not a fix. **Open items carried forward (not closed by this phase):** O1 (Kaggle Code-tab census for the tofael088 mirror — needs a live browser); O2 (ExHiF full-text methods — abstract only); O3 (pixel-level dataset identity vs tourist55/marcopinamonti JPEGs); O4 (Khasanah/Olatunde years unverified); O6 (Al-Hatab SVM accuracy — tables did not render); O7 (Deenadayalan multi-seed discrepancy); O11-1 (journal scope read for an audit-note venue, only if the user wants a journal submission); O11-2 (carry the corrected TRIPOD+AI item-21 grade — done in §13 above).

**Audit trail:** Phases 2–11 are recorded in `~/workspace/master-research-audit/audit_logs/audit_log_12.md` and the working records in `~/workspace/master-research-audit/working/12/` (dataset audit, code audit, novelty investigation, model validation, graph/consistency audit, domain + statistical verification, independent peer review, and this Phase 12 correction record `phase12_corrections.md`). The staged originals were never modified, overwritten or deleted (md5s before/after Phase 12 in `phase12_pre_md5.txt` / `phase12_post_md5.txt`); nothing was submitted, published, or publicly modified on Kaggle or GitHub; no result, citation or DOI was fabricated; no failed experiment was hidden. The corrected notebook's re-execution log is `phase12_reexec.log`.

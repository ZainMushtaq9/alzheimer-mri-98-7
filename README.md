# Alzheimer's MRI Classification: A Near-Duplicate Audit of the Falah Fixed Split (DCT/HOG/LBP + SVM)

**Corrected technical report (Phase 12) — not submitted anywhere.** The headline of this project is not the model score but the audit of the split it was scored on: **93.98% of the test slices (1,203 of 1,280) have a ≥0.99 pixel-cosine counterpart in training**, and on the 77 test slices with no such counterpart the tuned RBF-SVM scores **0.7273 (Wilson 95% CI [0.6188, 0.8142])**, not 0.9164. The ranking survives; the level collapses. Full account in `REPORT.md`.

## The audit finding

![Figure 1 — The leakage finding. Left: share of the 1,280 test slices with a ≥0.99 pixel-cosine counterpart in training (93.98%) vs the pixel-clean remainder (6.02%, n=77). Right: tuned RBF-SVM accuracy on the full fixed test split (0.9164, bootstrap 95% CI [0.9008, 0.9313]) vs the pixel-clean subset (0.7273, Wilson 95% CI [0.6188, 0.8142]) and the strict subset (0.6970, Wilson [0.5266, 0.8262]).](figures/figure-g1-leakage.png)

- **Fixed split:** tuned RBF-SVM test accuracy **0.9164** (bootstrap 95% CI [0.9008, 0.9313], macro-F1 0.9145, 5-fold CV 0.8988 ± 0.0083) on the Falah/Alzheimer_MRI fixed 80/20 split (6,400 slices, 128×128, four classes).
- **Pixel-clean subset (n=77):** the same SVM scores **0.7273** (Wilson 95% CI [0.6188, 0.8142]), a **−0.1891** drop (−0.1797 after class-mix adjustment). Strict subset (n=33): 0.6970 (Wilson [0.5266, 0.8262]). The clean-subset number carries ±9.8 pp and rests on n=77 (n≈844 would be needed for ±3 pp).
- **Ranking survives:** the SVM led every comparator on the full test, on all three seeds (0.9164 in each), and on both clean subsets (0.7273 vs XGBoost 0.5325 / logistic regression 0.5065 / Random Forest 0.4026 on the 77).
- **No byte-duplicates, 93.98% near-duplicates:** 5,120 + 1,280 unique md5 hashes, 0 shared — that rules out byte-identical copies only. Median max pixel-cosine 0.9930; 100% of test slices have a ≥0.95 counterpart; 0 have a ≥0.999 counterpart.
- **Moderate is small-n everywhere:** recall 0.8667 rests on 13/15 (Wilson 95% CI [0.6212, 0.9626]); clean-subset Moderate is n=1 (0/1) and unmeasurable.
- **Hard labels only:** the staged SVM has no probability output, so there is no usable confidence estimate (decision-softmax ECE 0.2370 as pseudo-probabilities; a Platt refit gives ECE 0.0829 as a *different* classifier). No screening, diagnostic, staging, deployment or triage use is supportable.
- **Published context:** the honest 0.7273 trails the published same-corpus numbers by 23–24 points (Deenadayalan et al. 2026, 0.9594; Al-Hatab et al. 2026, 0.9719; ExHiF 2023, 100% 10-fold CV with the same feature families and classifier). This audit corroborates and extends Deenadayalan et al.'s published near-duplicate audit (91.0%) — it is not a first audit.

## Results (fixed split, n = 1,280 — read with the clean-subset numbers above)

| Model | Train accuracy | CV accuracy | Test accuracy | Test accuracy 95% CI | Precision (macro) | Recall (macro) | F1 (macro) | Recall Moderate |
|---|---|---|---|---|---|---|---|---|
| SVM (RBF, tuned) | 1.0000 | 0.8988 | 0.9164 | bootstrap [0.9008, 0.9313] | 0.9466 | 0.8878 | 0.9145 | 0.8667 (13/15, [0.6212, 0.9626]) |
| Logistic Regression | 0.6541 | 0.6109 | 0.5867 | Wilson [0.5595, 0.6134] | 0.5195 | 0.6251 | 0.5505 | 0.8000 (12/15) |
| XGBoost | 0.9691 | 0.6754 | 0.6672 | Wilson [0.6409, 0.6925] | 0.7456 | 0.4519 | 0.4791 | 0.0667 (1/15) |
| Random Forest | 1.0000 | 0.6020 | 0.5820 | Wilson [0.5548, 0.6088] | 0.5516 | 0.3195 | 0.2933 | 0.0000 (0/15) |

- Test set: **1,280 held-out images** (Mild 172, Moderate 15, Non 634, Very Mild 459).
- A model that never predicts Moderate still scores **0.9883** test accuracy — which is why macro-F1 (0.9145 on the fixed split; 0.5218 on the clean subset) is the number to quote.
- SVM tuning: C=50, gamma=scale, best 3-fold CV macro-F1 0.8172; PCA kept 151 components (a plateau, not an optimum — k=200 gives 0.9211, inside noise).
- Train–test gap for the SVM: **0.0836** on the fixed split; the notebook's quality-gate verdict is now the mechanical `consistent-on-split` — the earlier ceiling reading is retired (published same-corpus models score 0.9594 and 0.9719).
- No byte-duplicates across the split: 5,120 + 1,280 unique md5 hashes, 0 shared — and 93.98% near-duplicates (§4.1 of the report).
- Caveat, stated openly and measured: the data carries no patient IDs, so slices from the same person may sit on both sides of the split — a patient-level split is impossible on this data, labels are taken on trust, and the fixed-split numbers are inflated by about 19 points.
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test images — a pipeline check only; it proves nothing beyond the test set it is drawn from.

## Data

Alzheimer MRI Disease Classification Dataset — **Falah/Alzheimer_MRI, v1.0, 2023, Hugging Face, Apache-2.0** (Kaggle mirror `tofael088/alzheimer-mri-disease-dataset`): 6,400 brain MRI slices, 128×128 grayscale. Mild Demented 896 (14.0%), Moderate Demented 64 (1.0%), Non Demented 3,200 (50.0%), Very Mild Demented 2,240 (35.0%). Mean pixel intensity per class (train): Mild 66.77, Moderate 68.90, Non 73.51, Very Mild 69.28 — brightness alone barely separates the classes (strongest single-feature correlation with the label: 0.1725). The image files are **not** shipped in the repository; the figures below are the notebook's own plots and the audit figures.

![Images per class (train + test, n=6,400)](figures/class-balance.png)

![Sample images, 4 per class](figures/sample-images.png)

![Mean image per class (corrected, tick-free)](figures/mean-images.png)

![Confusion matrices for all four models (shared colour scale; per-panel accuracy and macro-F1)](figures/confusion-matrices.png)

![Random Forest feature importance (top 15 principal components)](figures/feature-importance-rf.png)

## Files

- `12-corrected.ipynb` — the full analysis, 33 code cells, 0 markdown cells, 0 comment lines, executed with stored outputs (0 errors). Decodes the parquet images, extracts 411 features per image, tunes the SVM, cross-validates and evaluates. The staged notebook as shipped could not run (its loader dropped the `CLASSES` / `TRAIN_FILE` / `TEST_FILE` definitions); the corrected copy restores them.
- `REPORT.md` — the complete corrected report: the leakage audit first, then the modelling under the audit, validation, error analysis, calibration, future plan, references, reproducibility, and the TRIPOD+AI / CLAIM checklist appendix.
- `results_summary.csv` — the re-executed results table (logistic-regression row refreshed to the re-executed values).
- `svm_tuned_pipeline.joblib` + `pca_loadings.csv` + `score_new_image.py` — the fitted tuned SVM pipeline, its PCA loadings, and a minimal scoring script (TRIPOD+AI item 22).
- `figures/` — the notebook's own plot outputs at 300 dpi (class balance, sample images, mean images, confusion matrices, Random Forest feature importance) plus the audit figures: leakage (Figure 1), similarity distribution, CV per-fold, calibration, ablations, PCA curve, bootstrap CIs, per-class recall / error analysis.

## Rerunning

Python 3.12.3 with NumPy 2.5.5, pandas 3.1.1, Matplotlib 3.11.2, Seaborn 0.13.2, OpenCV, scikit-image, SciPy 1.18.1, scikit-learn 1.9.1 and XGBoost 3.4.1. Place the image parquet files under `data/` next to the notebook (they are not shipped in the repo); the cached `features.csv` (6,400 rows) in the working folder is loaded directly when present (its value checksum is asserted by the notebook). Run top to bottom — it regenerates `features.csv` only when the cache is absent, and writes `results_summary.csv`. All random seeds are fixed (`random_state=42`). A rerun gives the same numbers for SVM, XGBoost and Random Forest; **logistic regression reproduces only to ±0.001** (its row in `results_summary.csv` is the re-executed value; the manual per-fold path gives CV accuracy 0.6113 / CV F1 0.5714 vs the notebook's `cross_validate` path 0.6109 / 0.5724).

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)

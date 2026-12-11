# MANIFEST — Project 12 delivery package (Phases 13/14/15)

Corrected package for Project 12 — Alzheimer's MRI Classification (DCT/HOG/LBP + SVM),
as delivered in `Project_12_Alzheimers_MRI/Alg/`. Built 10 Dec 2026 (Phase 12),
assembled and QC-checked 10 Dec 2026 (Phases 13/14/15).
Staged originals were never modified (see `working/12/phase12_pre_md5.txt` /
`phase12_post_md5.txt`).

## Files and md5 checksums

| File | Size (bytes) | md5 |
|---|---|---|
| `12-corrected.ipynb` | 2,021,570 | `f662307c88e5224873557dc883e8d588` |
| `REPORT-corrected.md` | 73,557 | `6faccb1bef21a647d5c5ae418fea1734` |
| `README-corrected.md` | 8,138 | `404f900d484a458048dcc84bc9338207` |
| `results_summary.csv` | 486 | `c0f9d0780e284b0c52bab2ae617abc27` |
| `figures/class-balance.png` | — | `50c334e96f94efc893e3b9b3021be71c` |
| `figures/sample-images.png` | — | `6fcafefa262fc18128e2badb224f2d83` |
| `figures/mean-images.png` | — | `f6e12c6c4f91a4b74122ea1ac46376f4` |
| `figures/confusion-matrices.png` | — | `1c12537a1f01db586806721c417581d0` |
| `figures/feature-importance-rf.png` | — | `07f3ad4ed85d6049c9d57db9f0b54f4f` |
| `figures/figure-g1-leakage.png` | — | `4620d0c1fa86501958a515856fa9c44f` |
| `figures/figure-g2-similarity-distribution.png` | — | `20543cca99ad5f64453b6dd947a7072e` |
| `figures/figure-g3-cv-per-fold.png` | — | `1be4162604dc3d4da6929ad2a74f6a35` |
| `figures/figure-g4-calibration.png` | — | `191c1c471564c0bb016309dd07413bf0` |
| `figures/figure-g5-ablations.png` | — | `1156498735301eacdec296e3cfa57453` |
| `figures/figure-g6-pca-curve.png` | — | `484b13c8e74a4390450cb88349dd02a9` |
| `figures/figure-g7-bootstrap-ci.png` | — | `c0e3607dac93be74c3a5de6ea7f73a72` |
| `figures/figure-g8-per-class-recall.png` | — | `a16075dd847b417becf641661c1d7955` |
| `svm_tuned_pipeline.joblib` | 6,000,433 | `1955683317f2e66bb83b3db5cc94322f` |
| `pca_loadings.csv` | 1,314,259 | `e984550a547853fa5e4d9e3269c3745e` |
| `svm_tuned_pipeline.json` | 677 | `4f94665b10729e428a539d3c7cb0613f` |
| `score_new_image.py` | 1,417 | `9f5261bc1a517243770fbb8dbb71c70b` |

## Errata note (Phases 13/14/15, ON-44)

The delivery `REPORT-corrected.md` differs from the working Phase 12
`working/12/corrected/REPORT.md` (73,532 B, md5
`e55f2617bac92474ffd42ff3fad52c9a`) in exactly one sentence (§3, line 29):
the DEMNET gap is corrected from 4.3 to 3.6 points (0.9523 − 0.9164 =
0.0359); the 4.3-point gap is against Deenadayalan (0.9594). The working
Phase 12 record is unchanged; the Phase 22 paper (`Project_Final_Report.docx`
/ `.pdf`) was not edited and its md5s are unchanged
(`2c325bfd87cefdd091361cc297a46b19` /
`6361b4c1d03048d2b85582f2589d3ccf`). All other rows above are identical to the
Phase 12 manifest.

## Notes

- Notebook: 33 cells, 0 markdown cells, 0 comments, 0 docstrings; executed
  clean-kernel 10 Dec 2026 12:06:45 UTC (Phase 12 attempt 7), execution counts 1–33
  sequential, 0 error outputs; final demo cell 3/3 CORRECT.
- All 13 figures are 300 dpi (verified from the PNG pHYs chunk).
- `results_summary.csv` carries the re-executed values (Phase 12 attempt 7). Its LR row
  is the staged LR row (CV 0.6113 / F1 0.5714, test 0.5875) — the Phase 12
  re-execution landed on the staged LR solution, within the documented
  ±0.001 P5-02 wobble of the authoritative pinned row (CV 0.6109 / F1 0.5724)
  carried in REPORT-corrected.md / README-corrected.md. See `phase12_corrections.md` (M-07)
  and the delivery README (ON-42).
- Saved model (M-33): refit tuned SVM pipeline (StandardScaler → PCA 151 →
  SVC C=50, gamma=scale, class_weight=balanced); test 0.91640625 /
  macro-F1 0.91452407; predictions identical to the stored Phase 5 SVM arm
  (0 differences over 1,280 test rows). `pca_loadings.csv` is 411 features ×
  151 components. `score_new_image.py` scores one row of a features CSV and
  prints the predicted class; hard labels only (no probabilities).
- `score_new_image.py` smoke test (row 5120 of `features.csv`, expected
  "Very Mild Demented") was NOT run: blocked by an execution-risk check in
  Phases 12, 22 and 13/14/15. The script's text was read and matches the
  intended template exactly; the underlying model is verified by the build
  asserts (0 prediction diffs vs the stored Phase 5 arm). The smoke test is
  left for the coordinator to run or waive.

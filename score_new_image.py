"""Minimal scoring script for the corrected Project 12 SVM (Phase 12, M-33).

Usage:
  python score_new_image.py <features_csv> <row_index>
where <features_csv> is a CSV with the 411 feature columns (split + label +
411 features, as in features.csv) and <row_index> is the row to score.
Prints the predicted class name for that row. The pipeline outputs hard
labels only (no probabilities).
"""
import sys

import joblib
import pandas as pd

CLASSES = ["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"]
NAMES = (["dct_dc"] + [f"dct_band_{i}" for i in range(16)]
         + [f"lbp_{i}" for i in range(10)]
         + ["int_mean", "int_std", "int_max", "int_min", "int_p10", "int_p25",
            "int_p50", "int_p75", "int_p90"]
         + [f"hist_{i:02d}" for i in range(16)]
         + [f"hog_{i}" for i in range(324)]
         + [f"grid_{r}_{c}_{s}" for r in range(4) for c in range(4) for s in ("mean", "std")]
         + ["centre_mean", "centre_std", "corner_mean"])

if __name__ == "__main__":
    csv_path, row_index = sys.argv[1], int(sys.argv[2])
    pipe = joblib.load("svm_tuned_pipeline.joblib")
    df = pd.read_csv(csv_path)
    row = df[NAMES].iloc[[row_index]]
    pred = int(pipe.predict(row)[0])
    print(f"row {row_index}: predicted {CLASSES[pred]}")
    if "label" in df.columns:
        print(f"row {row_index}: true label {CLASSES[int(df['label'].iloc[row_index])]}")

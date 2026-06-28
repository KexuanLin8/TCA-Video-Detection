import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

from train_temporal_adapter import FeatureNormalizer, build_features, metrics


def load_pair(demamba_csv, feature_csv):
    demamba = pd.read_csv(demamba_csv)
    features = pd.read_csv(feature_csv)
    df = demamba.merge(features, on=["video", "label"], how="inner")
    if len(df) != len(demamba):
        raise ValueError(f"Missing features for {len(demamba) - len(df)} rows")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--test-demamba", required=True)
    parser.add_argument("--test-features", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    metadata = json.loads((adapter_dir / "adapter_model.json").read_text())
    normalizer = joblib.load(adapter_dir / "adapter_normalizer.joblib")
    selected_model = metadata["selected_model"]

    df = load_pair(args.test_demamba, args.test_features)
    y = df["label"].to_numpy(dtype=int)
    demamba_score = df["demamba_score"].to_numpy(dtype=float)
    d3_score = normalizer.d3_fake(df)

    if selected_model == "demamba_passthrough":
        adapter_score = demamba_score
    elif selected_model.startswith("tcaf_alpha_"):
        alpha = float(metadata["alpha"])
        adapter_score = alpha * demamba_score + (1.0 - alpha) * d3_score
    else:
        model = joblib.load(adapter_dir / "adapter_model.joblib")
        x = build_features(df, normalizer)
        adapter_score = model.predict_proba(x)[:, 1]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = df.copy()
    pred["d3_fake_score"] = d3_score
    pred["adapter_score"] = adapter_score
    pred["adapter_pred"] = (adapter_score >= 0.5).astype(int)
    pred.to_csv(out_dir / "adapter_predictions.csv", index=False)

    report = {
        "selected_model": selected_model,
        "demamba": metrics(y, demamba_score),
        "d3": metrics(y, d3_score),
        "adapter": metrics(y, adapter_score),
    }
    with (out_dir / "adapter_eval_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


EPS = 1e-6


def logit(x):
    x = np.clip(x, EPS, 1 - EPS)
    return np.log(x / (1 - x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load_pair(demamba_csv, feature_csv):
    demamba = pd.read_csv(demamba_csv)
    features = pd.read_csv(feature_csv)
    df = demamba.merge(features, on=["video", "label"], how="inner")
    if len(df) != len(demamba):
        raise ValueError(f"Missing features for {len(demamba) - len(df)} rows")
    return df


class FeatureNormalizer:
    def __init__(self, d3_positive="real"):
        self.d3_positive = d3_positive
        self.params = {}

    def fit(self, df):
        numeric_cols = [
            c
            for c in df.columns
            if c not in {"video", "label", "demamba_pred"}
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        for col in numeric_cols:
            arr = df[col].to_numpy(dtype=float)
            mean = float(np.mean(arr))
            std = float(np.std(arr))
            if std < EPS:
                std = 1.0
            self.params[col] = {"mean": mean, "std": std}
        return self

    def z(self, df, col):
        arr = df[col].to_numpy(dtype=float)
        p = self.params[col]
        return (arr - p["mean"]) / p["std"]

    def d3_fake(self, df):
        score = sigmoid(self.z(df, "d3_score"))
        if self.d3_positive == "real":
            score = 1.0 - score
        return np.clip(score, EPS, 1 - EPS)


def build_features(df, norm):
    demamba = np.clip(df["demamba_score"].to_numpy(dtype=float), EPS, 1 - EPS)
    d3 = norm.d3_fake(df)
    temporal_cols = [
        "rep_first_mean",
        "rep_first_std",
        "rep_first_max",
        "rep_first_min",
        "rep_second_mean",
        "rep_second_std",
        "rep_second_abs_mean",
        "rep_second_abs_max",
    ]
    freq_cols = [
        "hf_mean",
        "hf_std",
        "hf_max",
        "lap_mean",
        "lap_std",
        "temporal_hf_residual_mean",
        "temporal_hf_residual_std",
        "temporal_hf_residual_max",
    ]
    engineered = [
        demamba,
        d3,
        logit(demamba),
        logit(d3),
        demamba - d3,
        np.abs(demamba - d3),
        demamba * d3,
        0.5 * (demamba + d3),
    ]
    z_feats = [norm.z(df, col) for col in temporal_cols + freq_cols]
    return np.column_stack(engineered + z_feats)


def metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores)
    pred = (scores >= threshold).astype(int)
    real = labels == 0
    fake = labels == 1
    return {
        "acc": accuracy_score(labels, pred),
        "ap": average_precision_score(labels, scores),
        "auc": roc_auc_score(labels, scores),
        "f1": f1_score(labels, pred),
        "r_acc": accuracy_score(labels[real], pred[real]),
        "f_acc": accuracy_score(labels[fake], pred[fake]),
    }


def candidate_models(seed):
    return {
        "adapter_logreg_l2_c0.1": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced", random_state=seed),
        ),
        "adapter_logreg_l2_c1": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed),
        ),
        "adapter_logreg_l1_c0.1": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                penalty="l1",
                solver="liblinear",
                max_iter=3000,
                class_weight="balanced",
                random_state=seed,
            ),
        ),
        "adapter_hgb_l2": HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=100,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "adapter_mlp_16": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(16,),
                alpha=1e-3,
                max_iter=1000,
                early_stopping=True,
                random_state=seed,
            ),
        ),
    }


def alpha_rows(labels, demamba, d3):
    rows = []
    for alpha in np.linspace(0, 1, 101):
        scores = alpha * demamba + (1 - alpha) * d3
        row = {"model": f"tcaf_alpha_{alpha:.2f}", "alpha": float(alpha)}
        row.update(metrics(labels, scores))
        rows.append(row)
    return rows


def bootstrap_delta(labels, base_scores, new_scores, n_boot=1000, seed=42):
    labels = np.asarray(labels).astype(int)
    base_scores = np.asarray(base_scores)
    new_scores = np.asarray(new_scores)
    rng = np.random.default_rng(seed)
    rows = []
    n = len(labels)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(labels[idx])) < 2:
            continue
        base = metrics(labels[idx], base_scores[idx])
        new = metrics(labels[idx], new_scores[idx])
        rows.append({k: new[k] - base[k] for k in base})
    df = pd.DataFrame(rows)
    return {
        col: {
            "mean_delta": float(df[col].mean()),
            "ci_low": float(df[col].quantile(0.025)),
            "ci_high": float(df[col].quantile(0.975)),
            "p_delta_le_0": float((df[col] <= 0).mean()),
        }
        for col in df.columns
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--train-demamba", required=True)
    parser.add_argument("--train-features", required=True)
    parser.add_argument("--val-demamba", required=True)
    parser.add_argument("--val-features", required=True)
    parser.add_argument("--test-demamba", required=True)
    parser.add_argument("--test-features", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--d3-positive", choices=["real", "fake"], default="real")
    parser.add_argument("--select-metric", choices=["ap", "auc", "acc"], default="ap")
    parser.add_argument("--constraint", choices=["none", "acc_facc"], default="acc_facc")
    parser.add_argument("--constraint-tol", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    train = load_pair(args.train_demamba, args.train_features)
    val = load_pair(args.val_demamba, args.val_features)
    test = load_pair(args.test_demamba, args.test_features)

    norm = FeatureNormalizer(args.d3_positive).fit(train)
    x_train = build_features(train, norm)
    x_val = build_features(val, norm)
    x_test = build_features(test, norm)
    y_train = train["label"].to_numpy(dtype=int)
    y_val = val["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)

    demamba_val = val["demamba_score"].to_numpy(dtype=float)
    demamba_test = test["demamba_score"].to_numpy(dtype=float)
    d3_val = norm.d3_fake(val)
    d3_test = norm.d3_fake(test)

    selection_rows = [{"model": "demamba_passthrough", "alpha": 1.0, **metrics(y_val, demamba_val)}]
    selection_rows.extend(alpha_rows(y_val, demamba_val, d3_val))

    fitted = {}
    for name, model in candidate_models(args.seed).items():
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_val)[:, 1]
        selection_rows.append({"model": name, **metrics(y_val, scores)})
        fitted[name] = model

    selection = pd.DataFrame(selection_rows)
    baseline = selection[selection["model"] == "demamba_passthrough"].iloc[0]
    if args.constraint == "acc_facc":
        candidates = selection[
            (selection["acc"] >= baseline["acc"] - args.constraint_tol)
            & (selection["f_acc"] >= baseline["f_acc"] - args.constraint_tol)
        ].copy()
        if len(candidates) == 0:
            candidates = selection[selection["model"] == "demamba_passthrough"].copy()
    else:
        candidates = selection
    candidates = candidates.sort_values([args.select_metric, "auc", "ap", "acc"], ascending=False)
    best = candidates.iloc[0].to_dict()
    name = best["model"]

    if name == "demamba_passthrough":
        test_scores = demamba_test
    elif name.startswith("tcaf_alpha_"):
        alpha = float(best["alpha"])
        test_scores = alpha * demamba_test + (1 - alpha) * d3_test
    else:
        test_scores = fitted[name].predict_proba(x_test)[:, 1]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection.sort_values([args.select_metric, "auc", "ap", "acc"], ascending=False).to_csv(
        out_dir / "adapter_selection.csv", index=False
    )
    pred = test.copy()
    pred["d3_fake_score"] = d3_test
    pred["adapter_score"] = test_scores
    pred["adapter_pred"] = (test_scores >= 0.5).astype(int)
    pred.to_csv(out_dir / "adapter_test_predictions.csv", index=False)

    joblib.dump(norm, out_dir / "adapter_normalizer.joblib")
    metadata = {
        "selected_model": name,
        "alpha": float(best["alpha"]) if name.startswith("tcaf_alpha_") else None,
        "d3_positive": args.d3_positive,
        "selection_metric": args.select_metric,
        "constraint": args.constraint,
        "constraint_tol": args.constraint_tol,
    }
    with (out_dir / "adapter_model.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if name not in {"demamba_passthrough"} and not name.startswith("tcaf_alpha_"):
        joblib.dump(fitted[name], out_dir / "adapter_model.joblib")

    report = {
        "heldout": args.heldout,
        "selected_model": name,
        "selection_metric": args.select_metric,
        "constraint": args.constraint,
        "constraint_tol": args.constraint_tol,
        "normalizer": {"d3_positive": args.d3_positive, "params": norm.params},
        "validation_selection": best,
        "test": {
            "demamba": metrics(y_test, demamba_test),
            "d3": metrics(y_test, d3_test),
            "adapter": metrics(y_test, test_scores),
        },
        "paired_delta_adapter_minus_demamba": bootstrap_delta(
            y_test, demamba_test, test_scores, args.bootstrap, args.seed
        ),
    }
    with (out_dir / "adapter_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["test"], indent=2))
    print("Selected model:", name)
    print("Saved report:", out_dir / "adapter_report.json")


if __name__ == "__main__":
    main()

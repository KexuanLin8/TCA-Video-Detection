import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_temporal_adapter import FeatureNormalizer, load_pair, logit, metrics


EPS = 1e-6


TEMPORAL_COLS = [
    "rep_first_mean",
    "rep_first_std",
    "rep_first_max",
    "rep_first_min",
    "rep_second_mean",
    "rep_second_std",
    "rep_second_abs_mean",
    "rep_second_abs_max",
]

FREQ_COLS = [
    "hf_mean",
    "hf_std",
    "hf_max",
    "lap_mean",
    "lap_std",
    "temporal_hf_residual_mean",
    "temporal_hf_residual_std",
    "temporal_hf_residual_max",
]


def score_terms(df, norm):
    demamba = np.clip(df["demamba_score"].to_numpy(dtype=float), EPS, 1 - EPS)
    d3 = norm.d3_fake(df)
    return {
        "demamba": demamba,
        "d3": d3,
        "score_pair": np.column_stack(
            [
                demamba,
                d3,
                logit(demamba),
                logit(d3),
                demamba - d3,
                np.abs(demamba - d3),
                demamba * d3,
                0.5 * (demamba + d3),
            ]
        ),
    }


def z_block(df, norm, cols):
    return np.column_stack([norm.z(df, col) for col in cols])


def build_variant_features(df, norm, variant):
    terms = score_terms(df, norm)
    score_pair = terms["score_pair"]
    temporal = z_block(df, norm, TEMPORAL_COLS)
    freq = z_block(df, norm, FREQ_COLS)

    if variant == "semantic_only":
        demamba = terms["demamba"]
        return np.column_stack([demamba, logit(demamba)])
    if variant == "demamba_d3_score":
        return score_pair
    if variant == "demamba_temporal":
        demamba = terms["demamba"]
        return np.column_stack([demamba, logit(demamba), temporal])
    if variant == "demamba_frequency":
        demamba = terms["demamba"]
        return np.column_stack([demamba, logit(demamba), freq])
    if variant == "demamba_d3_temporal":
        return np.column_stack([score_pair, temporal])
    if variant == "demamba_d3_frequency":
        return np.column_stack([score_pair, freq])
    if variant == "full_tca":
        return np.column_stack([score_pair, temporal, freq])
    raise ValueError(f"Unknown feature variant: {variant}")


def candidate_models(seed):
    return {
        "logreg_l2_c0.1": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced", random_state=seed),
        ),
        "logreg_l2_c1": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed),
        ),
        "logreg_l1_c0.1": make_pipeline(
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
        "hgb_l2": HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=100,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "mlp_16": make_pipeline(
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


def alpha_grid(labels, demamba, d3):
    rows = []
    for alpha in np.linspace(0, 1, 101):
        scores = alpha * demamba + (1.0 - alpha) * d3
        row = {"model": f"tcaf_alpha_{alpha:.2f}", "alpha": float(alpha)}
        row.update(metrics(labels, scores))
        rows.append(row)
    return pd.DataFrame(rows)


def select_rows(selection, baseline, select_metric, constraint, tol):
    if constraint == "none":
        candidates = selection.copy()
    elif constraint == "acc":
        candidates = selection[selection["val_acc"] >= baseline["val_acc"] - tol].copy()
    elif constraint == "facc":
        candidates = selection[selection["val_f_acc"] >= baseline["val_f_acc"] - tol].copy()
    elif constraint == "acc_facc":
        candidates = selection[
            (selection["val_acc"] >= baseline["val_acc"] - tol)
            & (selection["val_f_acc"] >= baseline["val_f_acc"] - tol)
        ].copy()
    else:
        raise ValueError(f"Unknown constraint: {constraint}")

    if len(candidates) == 0:
        candidates = selection[selection["model"] == "demamba_passthrough"].copy()
    if "complexity_rank" not in candidates.columns:
        candidates["complexity_rank"] = 100
    # Higher validation metrics are better. For exact or near-exact ties, prefer
    # simpler candidates to avoid selecting a high-capacity adapter solely because
    # the validation split is saturated.
    return candidates.sort_values(
        [f"val_{select_metric}", "val_auc", "val_ap", "val_acc", "complexity_rank"],
        ascending=[False, False, False, False, True],
        kind="mergesort",
    )


def prefixed(prefix, values):
    return {f"{prefix}_{k}": v for k, v in values.items()}


def fit_and_score(train, val, test, norm, variant, model_name, seed):
    x_train = build_variant_features(train, norm, variant)
    x_val = build_variant_features(val, norm, variant)
    x_test = build_variant_features(test, norm, variant)
    y_train = train["label"].to_numpy(dtype=int)

    model = candidate_models(seed)[model_name]
    model.fit(x_train, y_train)
    return model.predict_proba(x_val)[:, 1], model.predict_proba(x_test)[:, 1]


def complexity_rank(model_name):
    if model_name == "demamba_passthrough":
        return 0
    if model_name.startswith("tcaf_alpha_") or model_name == "tcaf_alpha":
        return 1
    if model_name == "logreg_l2_c0.1":
        return 2
    if model_name == "logreg_l2_c1":
        return 3
    if model_name == "logreg_l1_c0.1":
        return 4
    if model_name == "hgb_l2":
        return 5
    if model_name == "mlp_16":
        return 6
    if model_name == "d3_only":
        return 7
    return 100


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
    parser.add_argument("--select-metric", choices=["ap", "auc", "acc", "f1"], default="ap")
    parser.add_argument("--constraint", choices=["none", "acc", "facc", "acc_facc"], default="acc_facc")
    parser.add_argument("--constraint-tol", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_pair(args.train_demamba, args.train_features)
    val = load_pair(args.val_demamba, args.val_features)
    test = load_pair(args.test_demamba, args.test_features)
    norm = FeatureNormalizer(args.d3_positive).fit(train)

    y_val = val["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    val_terms = score_terms(val, norm)
    test_terms = score_terms(test, norm)
    demamba_val = val_terms["demamba"]
    demamba_test = test_terms["demamba"]
    d3_val = val_terms["d3"]
    d3_test = test_terms["d3"]

    rows = []

    for name, val_scores, test_scores in [
        ("demamba_passthrough", demamba_val, demamba_test),
        ("d3_only", d3_val, d3_test),
    ]:
        row = {
            "heldout": args.heldout,
            "experiment": name,
            "variant": name,
            "model": name,
            "complexity_rank": complexity_rank(name),
        }
        row.update(prefixed("val", metrics(y_val, val_scores)))
        row.update(prefixed("test", metrics(y_test, test_scores)))
        rows.append(row)

    alpha_selection = alpha_grid(y_val, demamba_val, d3_val)
    best_alpha = alpha_selection.sort_values(
        [args.select_metric, "auc", "ap", "acc"],
        ascending=False,
    ).iloc[0]
    alpha = float(best_alpha["alpha"])
    tcaf_val = alpha * demamba_val + (1 - alpha) * d3_val
    tcaf_test = alpha * demamba_test + (1 - alpha) * d3_test
    row = {
        "heldout": args.heldout,
        "experiment": "tcaf_val_selected",
        "variant": "demamba_d3_score",
        "model": "tcaf_alpha",
        "complexity_rank": complexity_rank("tcaf_alpha"),
        "alpha": alpha,
    }
    row.update(prefixed("val", metrics(y_val, tcaf_val)))
    row.update(prefixed("test", metrics(y_test, tcaf_test)))
    rows.append(row)

    feature_variants = [
        "semantic_only",
        "demamba_d3_score",
        "demamba_temporal",
        "demamba_frequency",
        "demamba_d3_temporal",
        "demamba_d3_frequency",
        "full_tca",
    ]
    model_names = list(candidate_models(args.seed).keys())
    selection_rows = []
    prediction_cache = {}

    for variant in feature_variants:
        for model_name in model_names:
            val_scores, test_scores = fit_and_score(train, val, test, norm, variant, model_name, args.seed)
            key = (variant, model_name)
            prediction_cache[key] = (val_scores, test_scores)
            item = {
                "heldout": args.heldout,
                "variant": variant,
                "model": model_name,
                "complexity_rank": complexity_rank(model_name),
            }
            item.update(prefixed("val", metrics(y_val, val_scores)))
            item.update(prefixed("test", metrics(y_test, test_scores)))
            selection_rows.append(item)

    selection = pd.DataFrame(selection_rows)
    rows.extend(selection_rows)

    # Feature ablation: for each feature set, select the best adapter with a
    # validation-only conservative rule. The score-only variants include TCAF
    # fallback, matching the main TCA selection pool. Other variants include the
    # DeMamba passthrough fallback plus trainable adapters.
    baseline_row = {
        "val_acc": metrics(y_val, demamba_val)["acc"],
        "val_f_acc": metrics(y_val, demamba_val)["f_acc"],
    }
    for variant in feature_variants:
        subset = selection[selection["variant"] == variant].copy()
        demamba_fallback = {
            "heldout": args.heldout,
            "variant": variant,
            "model": "demamba_passthrough",
            "complexity_rank": complexity_rank("demamba_passthrough"),
            **prefixed("val", metrics(y_val, demamba_val)),
            **prefixed("test", metrics(y_test, demamba_test)),
        }
        subset = pd.concat([pd.DataFrame([demamba_fallback]), subset], ignore_index=True)
        if variant in {"demamba_d3_score", "full_tca"}:
            tcaf_fallback = {
                "heldout": args.heldout,
                "variant": variant,
                "model": "tcaf_alpha",
                "complexity_rank": complexity_rank("tcaf_alpha"),
                "alpha": alpha,
                **prefixed("val", metrics(y_val, tcaf_val)),
                **prefixed("test", metrics(y_test, tcaf_test)),
            }
            subset = pd.concat([pd.DataFrame([tcaf_fallback]), subset], ignore_index=True)
        selected = select_rows(subset, baseline_row, args.select_metric, args.constraint, args.constraint_tol).iloc[0]
        rows.append(
            {
                **selected.to_dict(),
                "experiment": f"selected_{variant}",
                "constraint": args.constraint,
                "constraint_tol": args.constraint_tol,
            }
        )

    # Selection-rule ablation: use full TCA features and vary model-selection constraints.
    full_subset = selection[selection["variant"] == "full_tca"].copy()
    full_subset = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "heldout": args.heldout,
                        "variant": "full_tca",
                        "model": "demamba_passthrough",
                        "complexity_rank": complexity_rank("demamba_passthrough"),
                        **prefixed("val", metrics(y_val, demamba_val)),
                        **prefixed("test", metrics(y_test, demamba_test)),
                    },
                    {
                        "heldout": args.heldout,
                        "variant": "full_tca",
                        "model": "tcaf_alpha",
                        "complexity_rank": complexity_rank("tcaf_alpha"),
                        "alpha": alpha,
                        **prefixed("val", metrics(y_val, tcaf_val)),
                        **prefixed("test", metrics(y_test, tcaf_test)),
                    },
                ]
            ),
            full_subset,
        ],
        ignore_index=True,
    )
    for constraint in ["none", "acc", "facc", "acc_facc"]:
        selected = select_rows(full_subset, baseline_row, args.select_metric, constraint, args.constraint_tol).iloc[0]
        rows.append(
            {
                **selected.to_dict(),
                "experiment": f"selection_{constraint}",
                "constraint": constraint,
                "constraint_tol": args.constraint_tol,
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = pd.DataFrame(rows)
    all_results.to_csv(out_dir / "ablation_all_results.csv", index=False)

    selected_only = all_results[
        all_results["experiment"].fillna("").str.startswith("selected_")
        | all_results["experiment"].fillna("").str.startswith("selection_")
        | all_results["experiment"].isin(["demamba_passthrough", "d3_only", "tcaf_val_selected"])
    ].copy()
    selected_only.to_csv(out_dir / "ablation_selected_results.csv", index=False)

    report = {
        "heldout": args.heldout,
        "d3_positive": args.d3_positive,
        "select_metric": args.select_metric,
        "constraint": args.constraint,
        "constraint_tol": args.constraint_tol,
        "num_all_rows": int(len(all_results)),
        "num_selected_rows": int(len(selected_only)),
    }
    (out_dir / "ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(selected_only.sort_values(["test_ap", "test_auc"], ascending=False).to_markdown(index=False))
    print("Saved:", out_dir / "ablation_selected_results.csv")


if __name__ == "__main__":
    main()

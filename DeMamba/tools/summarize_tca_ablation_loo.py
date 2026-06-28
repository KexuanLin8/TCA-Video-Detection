import argparse
from pathlib import Path

import pandas as pd


KEEP_EXPERIMENTS = [
    "demamba_passthrough",
    "d3_only",
    "tcaf_val_selected",
    "selected_semantic_only",
    "selected_demamba_d3_score",
    "selected_demamba_temporal",
    "selected_demamba_frequency",
    "selected_demamba_d3_temporal",
    "selected_demamba_d3_frequency",
    "selected_full_tca",
    "selection_none",
    "selection_acc",
    "selection_facc",
    "selection_acc_facc",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    frames = []
    for path in sorted(root.glob("*/ablation_selected_results.csv")):
        df = pd.read_csv(path)
        if "heldout" not in df.columns:
            df["heldout"] = path.parent.name
        frames.append(df)

    if not frames:
        raise SystemExit(f"No ablation_selected_results.csv files found under {root}")

    df = pd.concat(frames, ignore_index=True)
    df = df[df["experiment"].isin(KEEP_EXPERIMENTS)].copy()
    df["experiment"] = pd.Categorical(df["experiment"], KEEP_EXPERIMENTS, ordered=True)
    df = df.sort_values(["experiment", "heldout"])

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    metric_cols = [
        "test_acc",
        "test_ap",
        "test_auc",
        "test_f1",
        "test_r_acc",
        "test_f_acc",
    ]
    summary = df.groupby("experiment", observed=True)[metric_cols].mean().reset_index()
    summary_out = out.with_name(out.stem + "_mean.csv")
    summary.to_csv(summary_out, index=False)

    display_cols = ["experiment"] + metric_cols
    print(summary[display_cols].to_markdown(index=False))
    print()
    print("Saved per-heldout:", out)
    print("Saved mean:", summary_out)


if __name__ == "__main__":
    main()

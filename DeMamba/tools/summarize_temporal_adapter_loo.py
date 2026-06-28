import argparse
import json
from pathlib import Path

import pandas as pd


def flatten(prefix, payload):
    return {f"{prefix}_{k}": float(v) for k, v in payload.items()}


def main():
    parser = argparse.ArgumentParser()
    default_root = Path(__file__).resolve().parents[2] / "outputs" / "temporal_adapter_loo"
    parser.add_argument("--root", default=str(default_root))
    parser.add_argument("--out", default=str(default_root / "summary.csv"))
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.root).glob("*/adapter_report.json")):
        report = json.loads(path.read_text())
        row = {
            "heldout": report["heldout"],
            "selected_model": report["selected_model"],
        }
        row.update(flatten("demamba", report["test"]["demamba"]))
        row.update(flatten("d3", report["test"]["d3"]))
        row.update(flatten("adapter", report["test"]["adapter"]))
        for metric, values in report["paired_delta_adapter_minus_demamba"].items():
            row[f"delta_{metric}"] = values["mean_delta"]
            row[f"delta_{metric}_ci_low"] = values["ci_low"]
            row[f"delta_{metric}_ci_high"] = values["ci_high"]
            row[f"delta_{metric}_p_le_0"] = values["p_delta_le_0"]
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("heldout")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    cols = [
        "heldout",
        "selected_model",
        "demamba_ap",
        "adapter_ap",
        "delta_ap",
        "demamba_auc",
        "adapter_auc",
        "delta_auc",
        "demamba_acc",
        "adapter_acc",
        "delta_acc",
        "demamba_f_acc",
        "adapter_f_acc",
        "delta_f_acc",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_markdown(index=False))
    if len(df):
        print("\nMean:")
        print(df[df.select_dtypes(include="number").columns].mean().to_string())
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    default_root = Path(__file__).resolve().parents[2] / "outputs" / "temporal_adapter_robustness"
    parser.add_argument("--root", default=str(default_root))
    parser.add_argument("--out", default=str(default_root / "summary.csv"))
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.root).glob("*/*/adapter_eval_report.json")):
        heldout = path.parent.parent.name
        tag = path.parent.name
        attack, severity = tag.rsplit("_", 1)
        report = json.loads(path.read_text())
        row = {
            "heldout": heldout,
            "attack": attack,
            "severity": severity,
            "selected_model": report["selected_model"],
        }
        for model_name in ["demamba", "d3", "adapter"]:
            for metric, value in report[model_name].items():
                row[f"{model_name}_{metric}"] = float(value)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["heldout", "attack", "severity"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    cols = [
        "heldout",
        "attack",
        "severity",
        "selected_model",
        "demamba_ap",
        "adapter_ap",
        "demamba_auc",
        "adapter_auc",
        "demamba_acc",
        "adapter_acc",
        "demamba_f_acc",
        "adapter_f_acc",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].to_markdown(index=False))
    if len(df):
        print("\nMean:")
        print(df[df.select_dtypes(include="number").columns].mean().to_string())
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()

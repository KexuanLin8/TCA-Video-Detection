import argparse
import json
from pathlib import Path

import pandas as pd


def flatten(prefix, values):
    return {f"{prefix}_{k}": v for k, v in values.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    rows = []
    for report_path in sorted(root.glob("*/*/adapter_eval_report.json")):
        adapter_heldout = report_path.parent.parent.name
        external_name = report_path.parent.name
        report = json.loads(report_path.read_text())
        row = {
            "adapter_heldout": adapter_heldout,
            "external_name": external_name,
            "selected_model": report.get("selected_model"),
        }
        row.update(flatten("demamba", report["demamba"]))
        row.update(flatten("d3", report["d3"]))
        row.update(flatten("adapter", report["adapter"]))
        rows.append(row)

    if not rows:
        raise SystemExit(f"No adapter_eval_report.json files found under {root}")

    df = pd.DataFrame(rows)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_markdown(index=False))
    print("Saved:", out)


if __name__ == "__main__":
    main()

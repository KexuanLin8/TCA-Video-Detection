import argparse
import re
from pathlib import Path

import pandas as pd


PATTERN = re.compile(
    r"acc:\s*([0-9.]+);\s*ap:\s*([0-9.]+);\s*auc:\s*([0-9.]+);\s*"
    r"r_acc:\s*([0-9.]+);\s*f_acc:\s*([0-9.]+);\s*loss:\s*([0-9.]+)"
)


def main():
    parser = argparse.ArgumentParser()
    default_root = Path(__file__).resolve().parents[2] / "outputs" / "demamba_loo"
    parser.add_argument("--log-dir", default=str(default_root))
    parser.add_argument("--out", default=str(default_root / "summary.csv"))
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.log_dir).glob("test_*.log")):
        text = path.read_text(errors="ignore")
        matches = PATTERN.findall(text)
        if not matches:
            continue
        acc, ap, auc, r_acc, f_acc, loss = matches[-1]
        heldout = path.stem.replace("test_", "")
        rows.append(
            {
                "heldout": heldout,
                "acc": float(acc),
                "ap": float(ap),
                "auc": float(auc),
                "r_acc": float(r_acc),
                "f_acc": float(f_acc),
                "loss": float(loss),
            }
        )

    df = pd.DataFrame(rows).sort_values("heldout")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_markdown(index=False))
    print(f"\nSaved: {out}")
    if len(df):
        print("\nMean:")
        print(df[["acc", "ap", "auc", "r_acc", "f_acc", "loss"]].mean().to_string())


if __name__ == "__main__":
    main()

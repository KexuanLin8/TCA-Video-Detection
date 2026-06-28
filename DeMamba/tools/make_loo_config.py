import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--max-epoch", type=int, default=5)
    parser.add_argument("--batches-per-epoch", type=int, default=500)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", default="0.000001")
    parser.add_argument("--out-dir", default="configs")
    args = parser.parse_args()

    heldout = args.heldout
    save_name = f"XCLIP_DeMamba_4090_LOO_{heldout}"
    config = f"""model: 'XCLIP_DeMamba'
tuning_mode: 'sft'
task: 'normal'

save_dir: './results/{save_name}'

max_epoch: {args.max_epoch}
bath_per_epoch: {args.batches_per_epoch}

train_batch_size: {args.train_batch_size}
val_batch_size: {args.val_batch_size}
num_workers: {args.num_workers}
lr: {args.lr}
"""

    out_path = Path(args.out_dir) / f"XCLIP_DeMamba_4090_loo_{heldout}.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(config, encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()

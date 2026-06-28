import argparse
import random
from pathlib import Path

import pandas as pd


ALL_FAKES = [
    "Crafter",
    "Gen2",
    "HotShot",
    "Lavie",
    "ModelScope",
    "MoonValley",
    "MorphStudio",
    "Show_1",
    "Sora",
    "WildScrape",
]


def frame_numbers(video_dir):
    numbers = []
    for path in video_dir.iterdir():
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.stem.isdigit():
            numbers.append(int(path.stem))
    numbers.sort()
    if not numbers:
        return []
    if len(numbers) >= 8:
        return numbers[:8]
    return numbers + [numbers[-1]] * (8 - len(numbers))


def list_dirs(root, name):
    folder = root / name
    return sorted([path for path in folder.iterdir() if path.is_dir()])


def split(items, train_ratio=0.8, val_ratio=0.1, seed=42):
    items = list(items)
    rng = random.Random(seed)
    rng.shuffle(items)
    n_items = len(items)
    n_train = int(n_items * train_ratio)
    n_val = int(n_items * val_ratio)
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


def row_for(video_dir, content_path, label, activity_id):
    nums = frame_numbers(video_dir)
    if not nums:
        return None
    return {
        "content_path": content_path,
        "image_path": f"{content_path}/{nums[0]}.jpg",
        "activity_id": activity_id,
        "type_id": "AI Video" if label == 1 else "Real Video",
        "label": label,
        "frame_len": len(nums),
        "frame_seq": str(nums),
    }


def add_rows(rows, dirs, prefix, label, activity_prefix):
    for index, directory in enumerate(dirs):
        row = row_for(directory, f"{prefix}/{directory.name}", label, f"{activity_prefix}_{index}")
        if row is not None:
            rows.append(row)


def main(args):
    src_root = Path(args.d3_frames)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    heldout = args.heldout
    if heldout not in ALL_FAKES:
        raise ValueError(f"Unknown heldout generator: {heldout}. Choices: {ALL_FAKES}")
    train_fakes = [name for name in ALL_FAKES if name != heldout]

    real_dirs = list_dirs(src_root, "real_MSRVTT")
    real_train, real_val, real_test = split(real_dirs, seed=args.seed)

    train_rows = []
    val_rows = []
    test_rows = []

    add_rows(train_rows, real_train, "real_MSRVTT", 0, "real_train")
    add_rows(val_rows, real_val, "real_MSRVTT", 0, "real_val")
    add_rows(test_rows, real_test, "real_MSRVTT", 0, "real_test")

    for generator in train_fakes:
        dirs = list_dirs(src_root, generator)
        train_dirs, val_dirs, _ = split(
            dirs, train_ratio=0.85, val_ratio=0.15, seed=args.seed
        )
        add_rows(train_rows, train_dirs, generator, 1, f"{generator}_train")
        add_rows(val_rows, val_dirs, generator, 1, f"{generator}_val")

    dirs = list_dirs(src_root, heldout)
    add_rows(test_rows, dirs, heldout, 1, f"{heldout}_test")

    for name, rows in [
        ("train.csv", train_rows),
        ("val_id.csv", val_rows),
        ("val_ood.csv", test_rows),
    ]:
        pd.DataFrame(rows).to_csv(out_dir / name, index=False)

    print(f"Heldout: {heldout}")
    print(f"Train fakes: {', '.join(train_fakes)}")
    print("Wrote:")
    for name in ["train.csv", "val_id.csv", "val_ood.csv"]:
        df = pd.read_csv(out_dir / name)
        print(name, len(df), df["label"].value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default_d3_frames = Path(__file__).resolve().parents[2] / "D3" / "GenVideo" / "frames"
    default_out = Path(__file__).resolve().parents[1] / "GenVideo" / "datasets"
    parser.add_argument("--d3-frames", default=str(default_d3_frames))
    parser.add_argument("--out", default=str(default_out))
    parser.add_argument("--heldout", default="WildScrape", choices=ALL_FAKES)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())

import argparse
from pathlib import Path

import pandas as pd


IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def numeric_frame_id(path):
    try:
        return int(path.stem)
    except ValueError:
        return path.stem


def collect_frame_ids(video_dir):
    frames = sorted(
        [p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=numeric_frame_id,
    )
    frame_ids = []
    for frame in frames:
        try:
            frame_ids.append(int(frame.stem))
        except ValueError:
            continue
    return frames, frame_ids


def normalize_path(path, base_dir, path_prefix):
    rel = path.relative_to(base_dir).as_posix()
    if path_prefix:
        return f"{path_prefix.rstrip('/')}/{rel}"
    return rel


def build_csv(frame_root, out_csv, label, type_id, path_prefix):
    frame_root = Path(frame_root).resolve()
    rows = []
    for video_dir in sorted([p for p in frame_root.rglob("*") if p.is_dir()]):
        frames, frame_ids = collect_frame_ids(video_dir)
        if not frames:
            continue
        content_path = normalize_path(video_dir, frame_root, path_prefix)
        first_frame = normalize_path(frames[0], frame_root, path_prefix)
        rows.append(
            {
                "content_path": content_path,
                "image_path": first_frame,
                "type_id": type_id,
                "activity_id": type_id,
                "label": int(label),
                "frame_len": len(frames),
                "frame_seq": frame_ids,
            }
        )
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, encoding="utf-8", index=False)
    print(f"Saved {len(rows)} rows to {out_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert a directory of extracted video frames to a GenVideo-style CSV."
    )
    parser.add_argument("--frame-root", required=True, help="Root directory containing one subdirectory per video.")
    parser.add_argument("--out", required=True, help="Output CSV path.")
    parser.add_argument("--label", type=int, choices=[0, 1], required=True, help="0 for real, 1 for generated.")
    parser.add_argument("--type-id", default="AIGC video", help="Human-readable type label.")
    parser.add_argument(
        "--path-prefix",
        default="",
        help="Optional prefix prepended to content_path/image_path in the CSV.",
    )
    args = parser.parse_args()
    build_csv(args.frame_root, args.out, args.label, args.type_id, args.path_prefix)


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import pandas as pd


IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def parse_frame_id(path):
    try:
        return int(path.stem)
    except ValueError:
        return path.stem


def collect_frames(video_dir):
    frames = sorted(
        [p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=parse_frame_id,
    )
    numeric_ids = []
    for frame in frames:
        try:
            numeric_ids.append(int(frame.stem))
        except ValueError:
            continue
    return frames, numeric_ids


def relative_or_prefixed(path, frame_root, path_prefix):
    rel = path.relative_to(frame_root).as_posix()
    if path_prefix:
        return f"{path_prefix.rstrip('/')}/{rel}"
    return rel


def build_csv(frame_root, out_csv, label, type_id, path_prefix):
    frame_root = Path(frame_root).resolve()
    rows = []
    for video_dir in sorted([p for p in frame_root.rglob("*") if p.is_dir()]):
        frames, frame_seq = collect_frames(video_dir)
        if not frames:
            continue
        rows.append(
            {
                "content_path": relative_or_prefixed(video_dir, frame_root, path_prefix),
                "image_path": relative_or_prefixed(frames[0], frame_root, path_prefix),
                "type_id": type_id,
                "activity_id": type_id,
                "label": int(label),
                "frame_len": len(frames),
                "frame_seq": frame_seq,
            }
        )

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, encoding="utf-8", index=False)
    print(f"Saved {len(rows)} rows to {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="Convert extracted frame folders to a GenVideo-style CSV.")
    parser.add_argument("--frame-root", required=True, help="Root directory containing one frame subdirectory per video.")
    parser.add_argument("--out", required=True, help="Output CSV path.")
    parser.add_argument("--label", type=int, choices=[0, 1], required=True, help="0 for real, 1 for generated.")
    parser.add_argument("--type-id", default="AIGC video", help="Value for type_id/activity_id fields.")
    parser.add_argument("--path-prefix", default="", help="Optional prefix for content_path and image_path.")
    args = parser.parse_args()
    build_csv(args.frame_root, args.out, args.label, args.type_id, args.path_prefix)


if __name__ == "__main__":
    main()

import argparse
import subprocess
from pathlib import Path


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".gif"}


def output_path_for(input_path, input_root, output_root, output_ext):
    rel = input_path.relative_to(input_root)
    ext = output_ext if output_ext.startswith(".") else f".{output_ext}"
    return (output_root / rel).with_suffix(ext)


def compress_one(input_path, input_root, output_root, crf, preset, output_ext, overwrite):
    out_path = output_path_for(input_path, input_root, output_root, output_ext)
    if out_path.exists() and not overwrite:
        return str(input_path), "exists"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        "copy",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True)
        return str(input_path), "ok"
    except subprocess.CalledProcessError as exc:
        return str(input_path), f"error: {exc}"


def collect_videos(input_root):
    return sorted(
        p for p in input_root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def main():
    parser = argparse.ArgumentParser(description="Compress or convert videos with ffmpeg/libx264.")
    parser.add_argument("--input-root", required=True, help="Root directory containing input videos.")
    parser.add_argument("--output-root", required=True, help="Root directory for compressed videos.")
    parser.add_argument("--crf", type=int, default=28, help="ffmpeg CRF value; lower means higher quality.")
    parser.add_argument("--preset", default="medium", help="ffmpeg x264 preset.")
    parser.add_argument("--output-ext", default=".mp4", help="Output extension, e.g. .mp4.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    args = parser.parse_args()

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    videos = collect_videos(input_root)
    print(f"Found {len(videos)} videos under {input_root}")
    for video in videos:
        src, status = compress_one(
            video, input_root, output_root, args.crf, args.preset, args.output_ext, args.overwrite
        )
        print(f"{status}\t{src}")


if __name__ == "__main__":
    main()

import argparse
import math
import random
import subprocess
from multiprocessing import Pool
from pathlib import Path

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".gif"}


def video_duration(video_path):
    from moviepy.editor import VideoFileClip

    with VideoFileClip(str(video_path)) as video:
        return float(video.duration)


def output_dir_for(video_path, video_root, frame_root):
    rel_parent = video_path.parent.relative_to(video_root)
    return frame_root / rel_parent / video_path.stem


def extract_one(args):
    video_path, video_root, frame_root, fps, clip_seconds, overwrite, seed = args
    out_dir = output_dir_for(video_path, video_root, frame_root)
    if list(out_dir.glob("*.jpg")) and not overwrite:
        return str(video_path), "exists"

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        duration = video_duration(video_path)
        rng = random.Random(f"{seed}:{video_path.as_posix()}")
        if duration <= clip_seconds:
            start_time = 0
            actual_duration = duration
        else:
            start_time = math.floor(rng.uniform(0, duration - clip_seconds))
            actual_duration = clip_seconds

        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(start_time),
            "-t",
            str(actual_duration),
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps}",
            str(out_dir / "%06d.jpg"),
        ]
        subprocess.run(cmd, check=True)
        return str(video_path), "ok"
    except Exception as exc:
        return str(video_path), f"error: {exc}"


def collect_videos(video_root):
    return sorted(
        p for p in video_root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def main():
    parser = argparse.ArgumentParser(description="Extract fixed-length clips into frames for D3-style features.")
    parser.add_argument("--video-root", required=True, help="Root directory containing raw videos.")
    parser.add_argument("--frame-root", required=True, help="Output root for extracted frames.")
    parser.add_argument("--fps", type=float, default=8.0, help="Frame sampling FPS.")
    parser.add_argument("--clip-seconds", type=float, default=3.0, help="Temporal crop length in seconds.")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic temporal crop starts.")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract videos even if frames exist.")
    args = parser.parse_args()

    video_root = Path(args.video_root).resolve()
    frame_root = Path(args.frame_root).resolve()
    videos = collect_videos(video_root)
    print(f"Found {len(videos)} videos under {video_root}")

    jobs = [
        (video, video_root, frame_root, args.fps, args.clip_seconds, args.overwrite, args.seed)
        for video in videos
    ]
    with Pool(processes=args.workers) as pool:
        for video, status in pool.imap_unordered(extract_one, jobs):
            print(f"{status}\t{video}")


if __name__ == "__main__":
    main()

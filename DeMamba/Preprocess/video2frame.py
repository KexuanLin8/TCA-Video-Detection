import argparse
import math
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
    video_path, video_root, frame_root, frames_per_second, min_frames, overwrite = args
    out_dir = output_dir_for(video_path, video_root, frame_root)
    existing = sorted(out_dir.glob("*.jpg"))
    if existing and not overwrite:
        return str(video_path), "exists"

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        duration = video_duration(video_path)
        fps = frames_per_second if duration * frames_per_second >= min_frames else math.ceil(min_frames / max(duration, 1e-6))
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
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
    parser = argparse.ArgumentParser(description="Extract video frames for DeMamba/GenVideo-style preprocessing.")
    parser.add_argument("--video-root", required=True, help="Root directory containing raw videos.")
    parser.add_argument("--frame-root", required=True, help="Output root for extracted frame folders.")
    parser.add_argument("--fps", type=float, default=2.0, help="Sampling FPS for normal videos.")
    parser.add_argument("--min-frames", type=int, default=8, help="Minimum target number of frames per video.")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes.")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract videos even if frames already exist.")
    args = parser.parse_args()

    video_root = Path(args.video_root).resolve()
    frame_root = Path(args.frame_root).resolve()
    videos = collect_videos(video_root)
    print(f"Found {len(videos)} videos under {video_root}")

    jobs = [
        (video, video_root, frame_root, args.fps, args.min_frames, args.overwrite)
        for video in videos
    ]
    with Pool(processes=args.workers) as pool:
        for video, status in pool.imap_unordered(extract_one, jobs):
            print(f"{status}\t{video}")


if __name__ == "__main__":
    main()

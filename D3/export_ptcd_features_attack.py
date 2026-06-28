import argparse
import os
from pathlib import Path

import albumentations
import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from models import D3_model


EPS = 1e-8


def default_frame_root():
    return Path(__file__).resolve().parent / "GenVideo" / "frames"


def numeric_key(path):
    stem = Path(path).stem
    return int(stem) if stem.isdigit() else 10**9


def crop_center_by_percentage(image, percentage):
    height, width = image.shape[:2]
    if width > height:
        trim = int(width * percentage)
        return image[:, trim : width - trim]
    trim = int(height * percentage)
    return image[trim : height - trim, :]


def apply_attack(image, attack, severity):
    if attack == "none":
        return image
    if attack == "jpeg":
        quality = int(severity)
        ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if not ok:
            return image
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if attack == "blur":
        sigma = float(severity)
        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if attack == "resize":
        scale = float(severity)
        height, width = image.shape[:2]
        small = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    raise ValueError(f"Unknown attack: {attack}")


def frame_paths(video):
    folder = Path(os.environ.get("GENVIDEO_FRAME_ROOT", default_frame_root())) / video
    paths = sorted(
        [path for path in folder.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=numeric_key,
    )
    if not paths:
        raise ValueError(f"No frames found: {folder}")
    max_frame = min(8 if len(paths) < 16 else 16, len(paths))
    paths = paths[:max_frame]
    while len(paths) < 8:
        paths.append(paths[-1])
    return paths


def read_rgb_frames(paths, attack, severity, size=224):
    frames = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Failed to read frame: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = crop_center_by_percentage(image, 0.1)
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        image = apply_attack(image, attack, severity)
        frames.append(image)
    return frames


def tensor_from_rgb_frames(frames, trans):
    tensors = []
    for image in frames:
        image = trans(image=image)["image"]
        tensors.append(image.transpose(2, 0, 1)[np.newaxis, :])
    return torch.tensor(np.concatenate(tensors, 0)[np.newaxis, :]).float()


def high_frequency_energy(gray):
    gray = gray.astype(np.float32) / 255.0
    low = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0, sigmaY=2.0)
    high = gray - low
    return float(np.mean(high * high) / (np.mean(gray * gray) + EPS))


def laplacian_energy(gray):
    gray = gray.astype(np.float32) / 255.0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(np.mean(lap * lap))


def frequency_stats(frames):
    hf, lap, residual_hf = [], [], []
    prev_gray = None
    for image in frames:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        hf.append(high_frequency_energy(gray))
        lap.append(laplacian_energy(gray))
        if prev_gray is not None:
            residual_hf.append(high_frequency_energy(cv2.absdiff(gray, prev_gray)))
        prev_gray = gray
    hf = np.asarray(hf, dtype=np.float64)
    lap = np.asarray(lap, dtype=np.float64)
    residual_hf = np.asarray(residual_hf if residual_hf else [0.0], dtype=np.float64)
    return {
        "hf_mean": float(hf.mean()),
        "hf_std": float(hf.std()),
        "hf_max": float(hf.max()),
        "lap_mean": float(lap.mean()),
        "lap_std": float(lap.std()),
        "temporal_hf_residual_mean": float(residual_hf.mean()),
        "temporal_hf_residual_std": float(residual_hf.std()),
        "temporal_hf_residual_max": float(residual_hf.max()),
    }


def representation_stats(embeddings, loss_type):
    emb = embeddings.detach().cpu()
    vec1, vec2 = emb[:-1], emb[1:]
    if loss_type == "cos":
        first = torch.nn.functional.cosine_similarity(vec1, vec2, dim=-1).numpy()
    else:
        first = torch.norm(vec1 - vec2, p=2, dim=-1).numpy()
    second = first[1:] - first[:-1]
    abs_second = np.abs(second)
    return {
        "rep_first_mean": float(first.mean()),
        "rep_first_std": float(first.std()),
        "rep_first_max": float(first.max()),
        "rep_first_min": float(first.min()),
        "rep_second_mean": float(second.mean()) if len(second) else 0.0,
        "rep_second_std": float(second.std()) if len(second) else 0.0,
        "rep_second_abs_mean": float(abs_second.mean()) if len(second) else 0.0,
        "rep_second_abs_max": float(abs_second.max()) if len(second) else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--loss", default="l2", choices=["l2", "cos"])
    parser.add_argument("--encoder", default="XCLIP-16")
    parser.add_argument("--attack", choices=["none", "jpeg", "blur", "resize"], default="none")
    parser.add_argument("--severity", default="0")
    args = parser.parse_args()

    torch.cuda.set_device(int(args.gpu_id))
    model = D3_model(encoder_type=args.encoder, loss_type=args.loss).cuda()
    model.eval()
    trans = albumentations.Compose(
        [
            albumentations.Resize(224, 224),
            albumentations.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_pixel_value=255.0,
                p=1.0,
            ),
        ]
    )

    df = pd.read_csv(args.input_csv)
    rows = []
    with torch.no_grad():
        for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"PTCD {args.attack}"):
            video = getattr(row, "video")
            label = int(getattr(row, "label"))
            frames = read_rgb_frames(frame_paths(video), args.attack, args.severity)
            tensor = tensor_from_rgb_frames(frames, trans).cuda()
            embeddings, _, d3_score = model(tensor)
            stats = {
                "video": video,
                "label": label,
                "d3_score": float(d3_score.detach().cpu().item()),
                "attack": args.attack,
                "severity": args.severity,
            }
            stats.update(representation_stats(embeddings.squeeze(0), args.loss))
            stats.update(frequency_stats(frames))
            rows.append(stats)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

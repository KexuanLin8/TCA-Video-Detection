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


def read_video(folder_path, trans):
    folder = Path(folder_path)
    image_paths = sorted(
        [
            path
            for path in folder.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ],
        key=numeric_key,
    )
    if not image_paths:
        raise ValueError(f"No frames found in {folder_path}")

    total = len(image_paths)
    max_frame = min(8 if total < 16 else 16, total)
    frames = []
    for path in image_paths[:max_frame]:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Failed to read frame: {path}")
        image = crop_center_by_percentage(image, 0.1)
        image = trans(image=image)["image"]
        frames.append(image.transpose(2, 0, 1)[np.newaxis, :])

    while len(frames) < 8:
        frames.append(frames[-1].copy())

    frames = np.concatenate(frames, 0)
    return torch.tensor(frames[np.newaxis, :]).float()


def demamba_path_to_d3_frames(video):
    return Path(os.environ.get("GENVIDEO_FRAME_ROOT", default_frame_root())) / video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu-id", default="0")
    parser.add_argument("--loss", default="l2", choices=["l2", "cos"])
    parser.add_argument(
        "--encoder",
        default="XCLIP-16",
        choices=[
            "CLIP-16",
            "CLIP-32",
            "XCLIP-16",
            "XCLIP-32",
            "DINO-base",
            "DINO-large",
            "ResNet-18",
            "VGG-16",
            "EfficientNet-b4",
            "MobileNet-v3",
        ],
    )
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
        for row in tqdm(df.itertuples(index=False), total=len(df), desc="D3 scores"):
            video = getattr(row, "video")
            label = int(getattr(row, "label"))
            frames = read_video(demamba_path_to_d3_frames(video), trans).cuda()
            _, _, score = model(frames)
            rows.append(
                {
                    "video": video,
                    "label": label,
                    "d3_score": float(score.detach().cpu().item()),
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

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


def apply_attack(image, attack, severity):
    if attack == "none":
        return image
    if attack == "jpeg":
        quality = int(severity)
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality]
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
        h, w = image.shape[:2]
        small = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(f"Unknown attack: {attack}")


def read_video(video, trans, attack, severity):
    folder = Path(os.environ.get("GENVIDEO_FRAME_ROOT", default_frame_root())) / video
    paths = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=numeric_key,
    )
    if not paths:
        raise ValueError(f"No frames found: {folder}")
    max_frame = min(8 if len(paths) < 16 else 16, len(paths))
    paths = paths[:max_frame]
    while len(paths) < 8:
        paths.append(paths[-1])

    frames = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Failed to read frame: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = crop_center_by_percentage(image, 0.1)
        image = apply_attack(image, attack, severity)
        image = trans(image=image)["image"]
        frames.append(image.transpose(2, 0, 1)[np.newaxis, :])
    return torch.tensor(np.concatenate(frames, 0)[np.newaxis, :]).float()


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
        for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"D3 {args.attack}"):
            video = getattr(row, "video")
            label = int(getattr(row, "label"))
            frames = read_video(video, trans, args.attack, args.severity).cuda()
            _, _, score = model(frames)
            rows.append(
                {
                    "video": video,
                    "label": label,
                    "d3_score": float(score.detach().cpu().item()),
                    "attack": args.attack,
                    "severity": args.severity,
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

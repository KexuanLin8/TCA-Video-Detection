import argparse
import sys
from pathlib import Path

import albumentations
import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import util
from dataloader import generate_dataset_loader


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint.get("epoch")


def patch_attack_loader(attack, severity):
    import dataloader

    base_reader = dataloader.download_oss_file

    def attacked_reader(path):
        image = base_reader(path)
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

    dataloader.download_oss_file = attacked_reader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "ood"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--attack", choices=["none", "jpeg", "blur", "resize"], default="none")
    parser.add_argument("--severity", default="0")
    args = parser.parse_args()

    patch_attack_loader(args.attack, args.severity)

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    cfg["task"] = "normal" if args.split == "val" else "many2many"

    model = util.build_model(cfg["model"]).cuda()
    model = torch.nn.DataParallel(model)
    epoch = load_checkpoint(model, args.checkpoint)
    model.eval()

    _, loader = generate_dataset_loader(cfg)

    rows = []
    with torch.no_grad():
        for _, frames, _, binary_label, video_id in tqdm(loader, desc=f"DeMamba {args.split} {args.attack}"):
            frames = frames[:, 0].float().cuda(non_blocking=True)
            logits = model(frames)
            scores = logits[:, 0].sigmoid().detach().cpu().numpy()
            labels = binary_label[:, 0].detach().cpu().numpy().astype(int)
            preds = (scores > 0.5).astype(int)
            for video, label, score, pred in zip(video_id, labels, scores, preds):
                rows.append(
                    {
                        "video": video,
                        "label": int(label),
                        "demamba_score": float(score),
                        "demamba_pred": int(pred),
                        "attack": args.attack,
                        "severity": args.severity,
                    }
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Checkpoint epoch: {epoch}")
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

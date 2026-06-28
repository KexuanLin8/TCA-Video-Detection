import argparse
import sys
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "ood"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    cfg["task"] = "normal" if args.split == "val" else "many2many"

    model = util.build_model(cfg["model"]).cuda()
    model = torch.nn.DataParallel(model)
    epoch = load_checkpoint(model, args.checkpoint)
    model.eval()

    _, loader = generate_dataset_loader(cfg)

    rows = []
    with torch.no_grad():
        for _, frames, _, binary_label, video_id in tqdm(loader, desc=f"DeMamba {args.split}"):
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
                    }
                )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Checkpoint epoch: {epoch}")
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

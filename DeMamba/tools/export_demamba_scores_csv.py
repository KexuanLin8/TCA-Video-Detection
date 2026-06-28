import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import util
from dataloader import Ours_Dataset_val


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint.get("epoch")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    df = pd.read_csv(args.csv).reset_index(drop=True)
    dataset = Ours_Dataset_val(cfg, df.index.tolist(), df)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg["val_batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=False,
    )

    model = util.build_model(cfg["model"]).cuda()
    model = torch.nn.DataParallel(model)
    epoch = load_checkpoint(model, args.checkpoint)
    model.eval()

    rows = []
    with torch.no_grad():
        for _, frames, _, binary_label, video_id in tqdm(loader, desc=f"DeMamba scores {Path(args.csv).name}"):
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

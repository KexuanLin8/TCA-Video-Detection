import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from tqdm import tqdm

import util
from dataloader import generate_dataset_loader


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(state_dict)
    return checkpoint.get("epoch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    cfg["task"] = "many2many"

    model = util.build_model(cfg["model"]).cuda()
    model = torch.nn.DataParallel(model)
    epoch = load_checkpoint(model, args.checkpoint)
    model.eval()

    _, val_loader = generate_dataset_loader(cfg)

    scores = []
    labels = []
    videos = []
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for _, frames, _, binary_label, video_id in tqdm(val_loader, desc="OOD test"):
            frames = frames[:, 0].float().cuda(non_blocking=True)
            binary_label = binary_label.float().cuda(non_blocking=True)
            logits = model(frames)
            loss = loss_fn(logits, binary_label)

            total_loss += loss.item()
            total_batches += 1
            scores.extend(logits[:, 0].sigmoid().detach().cpu().numpy().tolist())
            labels.extend(binary_label[:, 0].detach().cpu().numpy().astype(int).tolist())
            videos.extend(list(video_id))

    scores = np.asarray(scores)
    labels = np.asarray(labels)
    preds = (scores > 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    ap = average_precision_score(labels, scores)
    auc = roc_auc_score(labels, scores)
    r_acc = accuracy_score(labels[labels == 0], preds[labels == 0])
    f_acc = accuracy_score(labels[labels == 1], preds[labels == 1])
    avg_loss = total_loss / max(total_batches, 1)

    print("Checkpoint:", args.checkpoint)
    if epoch is not None:
        print("Checkpoint epoch:", epoch)
    print("Samples:", len(labels))
    print(
        f"acc: {acc:.6f}; ap: {ap:.6f}; auc: {auc:.6f}; "
        f"r_acc: {r_acc:.6f}; f_acc: {f_acc:.6f}; loss: {avg_loss:.6f}"
    )

    out_path = Path(cfg["save_dir"]) / "ood_predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("video,label,score,pred\n")
        for video, label, score, pred in zip(videos, labels, scores, preds):
            f.write(f"{video},{label},{score:.8f},{pred}\n")
    print("Predictions saved to:", out_path)


if __name__ == "__main__":
    main()

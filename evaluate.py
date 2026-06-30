"""Evaluate the best checkpoint on the held-out test set.

Run after training:  python evaluate.py
Writes per-case metrics to config.RESULTS_CSV and prints the aggregate.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from dataset import BUSIDataset
from model import UNet
from metrics import all_metrics


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # batch_size=1 so each prediction maps to one case for per-case metrics
    loader = DataLoader(BUSIDataset("test"), batch_size=1, shuffle=False,
                        num_workers=config.NUM_WORKERS)

    model = UNet(in_channels=config.IN_CHANNELS).to(device)
    model.load_state_dict(torch.load(config.CKPT_PATH, map_location=device))
    model.eval()

    records = []
    for img, mask in loader:
        prob = torch.sigmoid(model(img.to(device))).cpu().numpy()[0, 0]
        pred = (prob > config.THRESHOLD).astype(np.uint8)
        gt = mask.numpy()[0, 0].astype(np.uint8)
        records.append(all_metrics(pred, gt))

    df = pd.DataFrame(records)
    df.to_csv(config.RESULTS_CSV, index=False)
    print(f"Per-case metrics written to {config.RESULTS_CSV}")

    from summary import write_summary
    text = write_summary(df, config.SUMMARY_TXT)
    print(text)
    print(f"Summary written to {config.SUMMARY_TXT}")


if __name__ == "__main__":
    main()

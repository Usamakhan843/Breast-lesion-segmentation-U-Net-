"""BUSI segmentation dataset.

Key points:
- trains on the FULL cleaned images (not the GT-bbox crops).
- OR-combines all masks of an image (_mask, _mask_1, _mask_2, ...) into one
  binary lesion target, so multi-lesion images are handled correctly.
- the same albumentations transform is applied to image and mask jointly.
"""
import os
import glob

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A

import config


def build_transforms(img_size, train):
    if train:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05, scale_limit=0.10, rotate_limit=15,
                border_mode=cv2.BORDER_CONSTANT, p=0.5,
            ),
            A.RandomBrightnessContrast(p=0.3),
        ])
    return A.Compose([A.Resize(img_size, img_size)])


def combine_masks(folder, base, shape):
    """OR all *_mask* files of one base image into a single binary mask."""
    pattern = os.path.join(folder, f"{base}_mask*.*")
    out = np.zeros(shape, dtype=np.uint8)
    for p in sorted(glob.glob(pattern)):
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        out |= (m > 127).astype(np.uint8)
    return out


class BUSIDataset(Dataset):
    def __init__(self, split):
        meta = pd.read_csv(config.METADATA_CSV)
        sp = pd.read_csv(config.SPLITS_PATH)
        keep = set(sp.loc[sp["split"] == split, "CaseID"])
        self.rows = meta[meta["CaseID"].isin(keep)].reset_index(drop=True)
        self.tf = build_transforms(config.IMG_SIZE, train=(split == "train"))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        folder = os.path.join(str(config.DATA_ROOT), str(r["Class"]).lower())

        img_path = os.path.join(folder, r["Image_filename"])
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(img_path)

        base = os.path.splitext(r["Image_filename"])[0]
        mask = combine_masks(folder, base, img.shape)

        aug = self.tf(image=img, mask=mask)
        img, mask = aug["image"], aug["mask"]

        img_t = torch.from_numpy(img).float().unsqueeze(0) / 255.0      # [1,H,W]
        mask_t = (torch.from_numpy(mask).float().unsqueeze(0) > 0.5).float()
        return img_t, mask_t

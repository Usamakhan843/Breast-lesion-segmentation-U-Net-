"""Build a CaseID-level train/val/test split, stratified by class.

Run once before training:  python make_splits.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def main():
    meta = pd.read_csv(config.METADATA_CSV)

    # One row per CaseID (each image is its own case in BUSI).
    cases = meta[["CaseID", "Class"]].drop_duplicates().reset_index(drop=True)

    # First split off (val + test), then split that into val and test.
    train, temp = train_test_split(
        cases,
        test_size=config.VAL_FRAC + config.TEST_FRAC,
        stratify=cases["Class"],
        random_state=config.SEED,
    )
    rel_test = config.TEST_FRAC / (config.VAL_FRAC + config.TEST_FRAC)
    val, test = train_test_split(
        temp,
        test_size=rel_test,
        stratify=temp["Class"],
        random_state=config.SEED,
    )

    train = train.assign(split="train")
    val = val.assign(split="val")
    test = test.assign(split="test")

    out = pd.concat([train, val, test]).sort_values("CaseID").reset_index(drop=True)
    out.to_csv(config.SPLITS_PATH, index=False)

    print(f"Split written to {config.SPLITS_PATH}")
    print(out.groupby(["split", "Class"]).size())


if __name__ == "__main__":
    main()

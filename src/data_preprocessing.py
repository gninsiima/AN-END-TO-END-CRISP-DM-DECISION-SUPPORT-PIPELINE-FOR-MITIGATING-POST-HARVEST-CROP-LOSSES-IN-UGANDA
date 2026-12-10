"""
Data Collection Verification & Preprocessing Pipeline (CRISP-DM Phase 2-3)
Access Number: B35465 | Random Seed: 42
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RANDOM_SEED = 42
ACCESS_NOS = "B35465"

def preprocess_and_split(clean_path: str = f"{ACCESS_NOS}_clean.csv"):
    df = pd.read_csv(clean_path)
    assert df["loss_percentage"].between(0.0001, 100.0).all(), "Loss percentage out of valid bounds."
    assert df.duplicated().sum() == 0, "Duplicate rows detected."

    df["entity_group"] = df["country"] + "_" + df["commodity"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(df, df["loss_percentage"], groups=df["entity_group"]))

    np.save(f"{ACCESS_NOS}_train_idx.npy", train_idx)
    np.save(f"{ACCESS_NOS}_test_idx.npy", test_idx)
    print(f"Verified {len(df)} clean records | Train: {len(train_idx)} rows | Test: {len(test_idx)} rows (seed={RANDOM_SEED}).")

if __name__ == "__main__":
    preprocess_and_split()
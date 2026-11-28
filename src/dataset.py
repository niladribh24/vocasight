"""
PyTorch Dataset for preprocessed mouth clips + speaker-independent splits.

Every clip is a (T, 88, 88) uint8 .npy file listed in a CSV index with
columns: path, speaker, label, rep, source. MIRACL-VC1 and our own
recordings use exactly the same format, so this file handles both.
"""
import json
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ClipDataset(Dataset):
    """Returns (clip, label_index). clip is a float tensor (T, 1, H, W) in [0, 1]."""

    def __init__(self, df, processed_dir, class_names, augment=False):
        self.df = df.reset_index(drop=True)
        self.processed_dir = processed_dir
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        clip = np.load(self.processed_dir / row["path"]).astype(np.float32) / 255.0  # (T, H, W)
        if self.augment:
            clip = augment_clip(clip)
        clip = torch.from_numpy(np.ascontiguousarray(clip)).unsqueeze(1)  # (T, 1, H, W)
        return clip, self.class_to_idx[row["label"]]


def augment_clip(clip, max_shift=4):
    """
    Same random transform for every frame of the clip (so motion is preserved):
      - small random shift (pad + random crop back to the original size)
      - brightness / contrast jitter
      - horizontal flip (a mirrored mouth says the same thing)
    """
    T, H, W = clip.shape
    # Random shift
    padded = np.pad(clip, ((0, 0), (max_shift, max_shift), (max_shift, max_shift)), mode="edge")
    dy, dx = np.random.randint(0, 2 * max_shift + 1, size=2)
    clip = padded[:, dy:dy + H, dx:dx + W]
    # Brightness / contrast
    contrast = np.random.uniform(0.8, 1.2)
    brightness = np.random.uniform(-0.1, 0.1)
    clip = np.clip((clip - clip.mean()) * contrast + clip.mean() + brightness, 0.0, 1.0)
    # Horizontal flip
    if random.random() < 0.5:
        clip = clip[:, :, ::-1]
    return clip


def load_index(csv_path):
    return pd.read_csv(csv_path, dtype={"speaker": str})


def speaker_split(speakers, n_test, n_val, seed, split_file):
    """
    Speaker-independent split: no speaker appears in more than one of train/val/test.
    The split is fixed by `seed` and saved to `split_file`; if the file exists it is reused.
    """
    speakers = sorted(speakers)
    if split_file.exists():
        with open(split_file) as f:
            saved = json.load(f)
        # Reuse the saved split only if it covers exactly the same speakers.
        if sorted(saved["train"] + saved["val"] + saved["test"]) == speakers:
            return saved
    rng = random.Random(seed)
    rng.shuffle(speakers)
    split = {"test": sorted(speakers[:n_test]),
             "val": sorted(speakers[n_test:n_test + n_val]),
             "train": sorted(speakers[n_test + n_val:])}
    split_file.parent.mkdir(parents=True, exist_ok=True)
    with open(split_file, "w") as f:
        json.dump(split, f, indent=2)
    return split


def miracl_splits(cfg):
    """
    Returns a dict of DataFrames for MIRACL-VC1:
      train     - train speakers, all reps except the held-out ones
      val       - 2 validation speakers (early stopping)
      test      - 3 unseen test speakers
      seen_test - train speakers, held-out reps (for the seen vs unseen comparison)
    """
    processed = cfg["paths"]["processed"]
    df = load_index(processed / "miracl_index.csv")
    s = cfg["split"]
    split = speaker_split(df["speaker"].unique(), s["n_test_speakers"], s["n_val_speakers"],
                          s["seed"], processed / "split_miracl.json")
    held = df["rep"].isin(s["seen_holdout_reps"])
    in_train = df["speaker"].isin(split["train"])
    return {
        "train": df[in_train & ~held],
        "seen_test": df[in_train & held],
        "val": df[df["speaker"].isin(split["val"])],
        "test": df[df["speaker"].isin(split["test"])],
        "split": split,
    }


def own_splits(cfg):
    """
    Splits for our own recordings (usually only a few people).
    - 3+ speakers: one speaker is held out for validation/test (unseen).
    - otherwise:   a random fraction of clips (stratified by phrase) is used for validation.
    The validation set doubles as the test set; with so little data that is the honest option.
    """
    processed = cfg["paths"]["processed"]
    df = load_index(processed / "own_index.csv")
    df = df[df["label"].isin(cfg["own_phrases"])]
    speakers = sorted(df["speaker"].unique())
    rng = random.Random(cfg["split"]["seed"])

    if len(speakers) >= 3:
        val_speaker = rng.choice(speakers)
        val = df[df["speaker"] == val_speaker]
        train = df[df["speaker"] != val_speaker]
        split = {"type": "speaker", "val": [val_speaker],
                 "train": [s for s in speakers if s != val_speaker]}
    else:
        frac = cfg["finetune"]["val_fraction"]
        val_idx = []
        for _, group in df.groupby("label"):
            idx = list(group.index)
            rng.shuffle(idx)
            val_idx += idx[:max(1, int(round(len(idx) * frac)))]
        val = df.loc[val_idx]
        train = df.drop(index=val_idx)
        split = {"type": "random_clips", "speakers": speakers}

    with open(processed / "split_own.json", "w") as f:
        json.dump(split, f, indent=2)
    return {"train": train, "val": val, "test": val, "split": split}

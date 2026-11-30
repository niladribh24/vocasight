"""
Step 6 - Evaluation.

    python src/evaluate.py                    # Stage A model on MIRACL-VC1
    python src/evaluate.py --finetune         # Stage B model on our own data
    python src/evaluate.py --checkpoint checkpoints/stageA_best_quick.pt

Writes:
    results/metrics.json          (read by the frontend's Evaluation tab via GET /metrics)
    results/confusion_matrix.png
"""
import argparse
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")          # no window needed, just save the PNG
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from config import load_config
from dataset import ClipDataset, miracl_splits, own_splits
from model import build_model


@torch.no_grad()
def predict_all(model, df, cfg, class_names, device):
    """Return (true_labels, predicted_labels) as integer arrays."""
    if len(df) == 0:
        return np.array([], int), np.array([], int)
    loader = DataLoader(ClipDataset(df, cfg["paths"]["processed"], class_names),
                        batch_size=cfg["train"]["batch_size"])
    y_true, y_pred = [], []
    model.eval()
    for clips, labels in loader:
        y_pred += model(clips.to(device)).argmax(1).cpu().tolist()
        y_true += labels.tolist()
    return np.array(y_true), np.array(y_pred)


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean()) if len(y_true) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetune", action="store_true", help="evaluate the Stage B model on own data")
    parser.add_argument("--checkpoint", default=None, help="path to a checkpoint (overrides the default)")
    args = parser.parse_args()

    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir, results_dir = cfg["paths"]["checkpoints"], cfg["paths"]["results"]
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.checkpoint or ckpt_dir / ("stageB_best.pt" if args.finetune else "stageA_best.pt")
    state = torch.load(ckpt_path, map_location="cpu")
    class_names = state["class_names"]
    model = build_model(cfg, len(class_names), pretrained=False)
    model.load_state_dict(state["model"])
    model.center_features = state.get("center_features", False)
    model.to(device)
    print(f"Loaded {ckpt_path} (stage {state['stage']}, epoch {state['epoch']}, "
          f"val acc {state['val_acc']:.3f})")

    # Unseen = speakers never used in training. Seen = training speakers, held-out repetitions.
    if state["stage"] in ("A", "demo_miracl"):
        splits = miracl_splits(cfg)
        # A demo_miracl model may know only a subset of the phrases: keep just those clips.
        known = lambda df: df[df["label"].isin(class_names)]   # noqa: E731
        unseen_df, seen_df = known(splits["test"]), known(splits["seen_test"])
        dataset_name = "MIRACL-VC1 phrases" + (" (demo model)" if state["stage"] == "demo_miracl" else "")
    else:
        splits = own_splits(cfg)
        # With a speaker split the val speaker is unseen; with a random-clip split
        # the val clips come from speakers that were also in training (= seen).
        if splits["split"]["type"] == "speaker":
            unseen_df, seen_df = splits["val"], splits["val"].iloc[0:0]
        else:
            unseen_df, seen_df = splits["val"].iloc[0:0], splits["val"]
        dataset_name = "Own recordings"

    yt_u, yp_u = predict_all(model, unseen_df, cfg, class_names, device)
    yt_s, yp_s = predict_all(model, seen_df, cfg, class_names, device)

    # The headline numbers use the unseen-speaker test set (or seen, if that's all we have).
    yt, yp = (yt_u, yp_u) if len(yt_u) else (yt_s, yp_s)
    cm = confusion_matrix(yt, yp, labels=list(range(len(class_names))))
    per_class = {name: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
                 for i, name in enumerate(class_names)}

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"Confusion matrix - {dataset_name} ({'unseen' if len(yt_u) else 'seen'} speakers)")
    fig.tight_layout()
    cm_path = results_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=120)
    plt.close(fig)

    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(ckpt_path),
        "stage": state["stage"],
        "dataset": dataset_name,
        "class_names": class_names,
        "overall_accuracy": accuracy(yt, yp),
        "chance_accuracy": 1.0 / len(class_names),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_png": "confusion_matrix.png",
        "seen_speakers": {"accuracy": accuracy(yt_s, yp_s), "n_clips": int(len(yt_s))},
        "unseen_speakers": {"accuracy": accuracy(yt_u, yp_u), "n_clips": int(len(yt_u))},
        "split": splits["split"],
    }
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    def fmt(a):
        return "n/a" if a is None else f"{a:.3f}"
    print(f"\nOverall accuracy: {fmt(metrics['overall_accuracy'])} "
          f"(chance {metrics['chance_accuracy']:.3f}, {len(yt)} clips)")
    print(f"Seen speakers:    {fmt(metrics['seen_speakers']['accuracy'])} ({len(yt_s)} clips)")
    print(f"Unseen speakers:  {fmt(metrics['unseen_speakers']['accuracy'])} ({len(yt_u)} clips)")
    print("Per-class accuracy:")
    for name, a in per_class.items():
        print(f"  {name:22s} {fmt(a)}")
    print(f"\nSaved {results_dir / 'metrics.json'} and {cm_path}")


if __name__ == "__main__":
    main()

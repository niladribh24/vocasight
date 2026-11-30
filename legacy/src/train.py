"""
Step 4 - Training.

Stage A (default): pretrain on MIRACL-VC1 phrases (speaker-independent split).
    python src/train.py
    python src/train.py --quick          # tiny subset, 2 epochs: smoke test only

Stage B: fine-tune the Stage A model on our own recorded phrases.
    python src/train.py --finetune
    python src/train.py --finetune --quick

Demo model: fast, for a live demo before Stage A is trained (own clips of one speaker).
    python src/train.py --demo --classes "Call for help,Yes,I need water"
    -> checkpoints/demo_best.pt

Demo model on MIRACL-VC1 only (no recordings needed), same speaker split as Stage A:
    python src/train.py --demo-miracl
    python src/train.py --demo-miracl --classes "Thank you,How are you,I love this game,Stop navigation"
    -> checkpoints/demo_miracl.pt

Checkpoints:
    checkpoints/stageA_best.pt   checkpoints/stageB_best.pt   checkpoints/demo_best.pt
    (--quick writes *_quick.pt so it never overwrites a real model)
"""
import argparse
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import load_config
from dataset import ClipDataset, miracl_splits, own_splits
from model import build_model


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    if training and not next(model.cnn.parameters()).requires_grad:
        model.cnn.eval()      # frozen CNN: also keep its BatchNorm statistics fixed
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for clips, labels in loader:
            clips, labels = clips.to(device), labels.to(device)
            logits = model(clips)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / max(count, 1), correct / max(count, 1)


def set_cnn_trainable(model, trainable):
    for p in model.cnn.parameters():
        p.requires_grad = trainable


# ======================================================================
# Fast demo models: frozen ImageNet CNN + cached features + train only the BiLSTM/head.
#
#   --demo         own recordings of one speaker, random 80/20 split  -> demo_best.pt
#   --demo-miracl  MIRACL-VC1, the same speaker split as Stage A      -> demo_miracl.pt
#
# The ResNet-18 is never trained here, so its per-frame features are computed
# ONCE and cached (data/processed/demo_feature_cache.pt). Training the small
# BiLSTM + head on those cached features takes seconds per epoch on a CPU.
# The saved checkpoint is a normal full LipReader, so the backend loads it as usual.
# ======================================================================
DEMO_AUG_COPIES = 3          # extra augmented versions of each training clip (features cached too)
DEMO_CACHE_BUDGET_S = 600    # --demo-miracl: skip the augmented copies if caching would take longer


@torch.no_grad()
def cnn_features(model, clip):
    """clip: (T, H, W) float in [0, 1] -> (T, 512) features from the frozen CNN."""
    from model import GRAY_MEAN, GRAY_STD
    x = (torch.from_numpy(np.ascontiguousarray(clip)).unsqueeze(1) - GRAY_MEAN) / GRAY_STD
    return model.cnn(x).half()          # float16 keeps the cache small


def frozen_cnn_model(cfg, num_classes):
    """A full LipReader whose ImageNet CNN is frozen (and stays unchanged in the checkpoint)."""
    torch.manual_seed(cfg["split"]["seed"])
    model = build_model(cfg, num_classes, pretrained=True)
    model.eval()
    for p in model.cnn.parameters():
        p.requires_grad = False
    return model


class FeatureCache:
    """Per-clip CNN features on disk, keyed by clip path + file time + augmentation copy."""

    def __init__(self, model, processed):
        self.model, self.processed = model, processed
        self.path = processed / "demo_feature_cache.pt"
        self.data = torch.load(self.path) if self.path.exists() else {}
        self.n_new = 0

    def get(self, row, aug=0):
        import random
        from dataset import augment_clip
        # The file's modified time is part of the key, so a re-recorded clip is never stale.
        mtime = int((self.processed / row["path"]).stat().st_mtime)
        key = f"{row['path']}|{mtime}|{aug}"
        if key not in self.data:
            clip = np.load(self.processed / row["path"]).astype(np.float32) / 255.0
            if aug > 0:                                 # deterministic augmentation per copy
                seed = zlib.crc32(key.encode())
                np.random.seed(seed)
                random.seed(seed)
                clip = augment_clip(clip)
            self.data[key] = cnn_features(self.model, clip)
            self.n_new += 1
        return self.data[key].float()

    def build(self, rows, class_to_idx, aug_copies=0):
        """Stack features for `rows` (+ augmented copies) -> X (N, T, 512), y (N,)."""
        X, y = [], []
        for row in rows:
            for aug in range(aug_copies + 1):           # aug 0 = the original clip
                X.append(self.get(row, aug))
                y.append(class_to_idx[row["label"]])
        return torch.stack(X), torch.tensor(y)

    def save(self):
        if self.n_new:
            torch.save(self.data, self.path)


def train_head(model, Xtr, ytr, Xva, yva, cfg, epochs, batch, save_fn):
    """Train only the BiLSTM + classifier on cached features. Keeps the best epoch by
    val accuracy (ties broken by lower val loss) and calls save_fn(epoch, val_acc) for it."""
    params = list(model.lstm.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=cfg["train"]["weight_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])
    best = (-1.0, float("inf"))                         # (val acc, val loss)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.lstm.train(); model.dropout.train()
        perm = torch.randperm(len(Xtr))
        tr_loss, tr_correct = 0.0, 0
        for i in range(0, len(Xtr), batch):
            idx = perm[i:i + batch]
            logits = model.classify_features(Xtr[idx])
            loss = criterion(logits, ytr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(idx)
            tr_correct += (logits.argmax(1) == ytr[idx]).sum().item()

        model.eval()
        with torch.no_grad():
            va_logits = model.classify_features(Xva)
            va_loss = criterion(va_logits, yva).item()
            va_acc = (va_logits.argmax(1) == yva).float().mean().item()
        improved = (va_acc, -va_loss) > (best[0], -best[1])
        print(f"Epoch {epoch:2d}/{epochs} | train loss {tr_loss / len(Xtr):.3f} "
              f"acc {tr_correct / len(Xtr):.3f} | val loss {va_loss:.3f} acc {va_acc:.3f} | "
              f"{time.time() - t0:4.1f}s{' | * saved' if improved else ''}")
        if improved:
            best = (va_acc, va_loss)
            save_fn(epoch, va_acc)
    return best[0]


def parse_classes(text, default):
    return [c.strip() for c in text.split(",") if c.strip()] if text else list(default)


def train_demo(args, cfg):
    """--demo: own recordings of one speaker, random 80/20 split -> checkpoints/demo_best.pt"""
    import random
    from dataset import load_index

    processed = cfg["paths"]["processed"]
    index_csv = processed / "own_index.csv"
    if not index_csv.exists():
        raise SystemExit(f"No recordings found ({index_csv}). Record first: "
                         f"python src/record.py --speaker {args.speaker}")
    class_names = parse_classes(args.classes, ["Call for help", "Yes", "I need water"])
    df = load_index(index_csv)
    df = df[(df["speaker"] == args.speaker) & df["label"].isin(class_names)]
    counts = df["label"].value_counts()
    print(f"Demo model | speaker {args.speaker} | clips per class: "
          + ", ".join(f"{c}={counts.get(c, 0)}" for c in class_names))
    missing = [c for c in class_names if counts.get(c, 0) < 2]
    if missing:
        raise SystemExit(f"Need at least 2 clips (ideally 15+) for each class. Too few for: {missing}")

    # Random 80/20 split per class (stratified), fixed by the config seed.
    rng = random.Random(cfg["split"]["seed"])
    train_rows, val_rows = [], []
    for _, group in df.groupby("label"):
        rows = group.to_dict("records")
        rng.shuffle(rows)
        n_val = max(1, int(round(0.2 * len(rows))))
        val_rows += rows[:n_val]
        train_rows += rows[n_val:]
    print(f"Split: {len(train_rows)} train / {len(val_rows)} val clips (random 80/20)")

    model = frozen_cnn_model(cfg, len(class_names))
    cache = FeatureCache(model, processed)
    start = time.time()
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    Xtr, ytr = cache.build(train_rows, class_to_idx, DEMO_AUG_COPIES)
    Xva, yva = cache.build(val_rows, class_to_idx)
    cache.save()
    print(f"CNN features: {cache.n_new} computed, the rest loaded from cache "
          f"({time.time() - start:.1f}s)")

    best_path = cfg["paths"]["checkpoints"] / "demo_best.pt"

    def save(epoch, va_acc):
        torch.save({"model": model.state_dict(), "class_names": class_names, "stage": "demo",
                    "epoch": epoch, "val_acc": va_acc, "model_cfg": cfg["model"],
                    "speaker": args.speaker, "n_train": len(train_rows), "n_val": len(val_rows)},
                   best_path)

    best = train_head(model, Xtr, ytr, Xva, yva, cfg, args.epochs or 15,
                      cfg["train"]["batch_size"], save)
    print(f"Best val accuracy {best:.3f} on {len(val_rows)} val clips "
          f"(chance {1 / len(class_names):.3f}) -> {best_path}")


def train_demo_miracl(args, cfg):
    """--demo-miracl: MIRACL-VC1 phrases, same speaker split as Stage A -> checkpoints/demo_miracl.pt"""
    from dataset import miracl_splits

    class_names = parse_classes(args.classes, cfg["miracl_phrases"])
    unknown = [c for c in class_names if c not in cfg["miracl_phrases"]]
    if unknown:
        raise SystemExit(f"Not MIRACL-VC1 phrases: {unknown}. Choose from {cfg['miracl_phrases']}")
    splits = miracl_splits(cfg)
    print(f"Speaker split: {splits['split']}")

    def rows(name):
        df = splits[name]
        return df[df["label"].isin(class_names)].to_dict("records")
    train_rows, val_rows, test_rows = rows("train"), rows("val"), rows("test")
    print(f"Demo-MIRACL | {len(class_names)} classes | train={len(train_rows)} "
          f"val={len(val_rows)} test={len(test_rows)} clips")

    model = frozen_cnn_model(cfg, len(class_names))
    model.center_features = args.center_features
    print(f"Feature centering (remove per-clip appearance): {'on' if args.center_features else 'off'}")
    cache = FeatureCache(model, cfg["paths"]["processed"])
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    # 1) Original clips. Time the ones not cached yet to estimate the cost of augmentation.
    start = time.time()
    Xtr, ytr = cache.build(train_rows, class_to_idx)
    Xva, yva = cache.build(val_rows, class_to_idx)
    Xte, yte = cache.build(test_rows, class_to_idx)
    elapsed = time.time() - start
    per_clip = elapsed / cache.n_new if cache.n_new else 0.07     # ~0.07 s measured on this CPU
    print(f"CNN features (originals): {cache.n_new} computed in {elapsed:.0f}s "
          f"({per_clip * 1000:.0f} ms/clip), rest from cache")

    # 2) Augmented copies of the training clips, unless that would blow the time budget.
    missing_aug = sum(1 for r in train_rows for a in range(1, DEMO_AUG_COPIES + 1)
                      if f"{r['path']}|{int((cache.processed / r['path']).stat().st_mtime)}|{a}"
                      not in cache.data)
    estimate = elapsed + missing_aug * per_clip
    if estimate <= DEMO_CACHE_BUDGET_S:
        n0, t0 = cache.n_new, time.time()
        Xtr, ytr = cache.build(train_rows, class_to_idx, DEMO_AUG_COPIES)
        print(f"CNN features (augmented x{DEMO_AUG_COPIES}): {cache.n_new - n0} computed "
              f"in {time.time() - t0:.0f}s")
    else:
        print(f"Skipping augmented copies: caching would take ~{estimate / 60:.0f} min "
              f"(budget {DEMO_CACHE_BUDGET_S / 60:.0f} min).")
    cache.save()

    best_path = cfg["paths"]["checkpoints"] / "demo_miracl.pt"

    def save(epoch, va_acc):
        torch.save({"model": model.state_dict(), "class_names": class_names,
                    "stage": "demo_miracl", "epoch": epoch, "val_acc": va_acc,
                    "model_cfg": cfg["model"], "split": splits["split"],
                    "center_features": args.center_features}, best_path)

    best_val = train_head(model, Xtr, ytr, Xva, yva, cfg, args.epochs or 20, 32, save)

    # 3) Test on the 3 unseen speakers with the best checkpoint.
    state = torch.load(best_path)
    model.load_state_dict(state["model"])
    model.eval()
    with torch.no_grad():
        pred = model.classify_features(Xte).argmax(1)
    test_acc = (pred == yte).float().mean().item()
    state["test_acc"] = test_acc
    torch.save(state, best_path)

    print(f"\nBest val accuracy  {best_val:.3f}  ({len(val_rows)} clips, speakers {splits['split']['val']})")
    print(f"Test accuracy      {test_acc:.3f}  ({len(test_rows)} clips, unseen speakers "
          f"{splits['split']['test']})   chance {1 / len(class_names):.3f}")
    print("Per-class test accuracy:")
    per_class = []
    for i, name in enumerate(class_names):
        per_class.append((pred[yte == i] == i).float().mean().item())
        print(f"  {name:22s} {per_class[-1]:.3f}")
    # Balanced accuracy = mean of the per-class accuracies. Unlike plain accuracy, a model
    # that always answers the same phrase cannot score well on it.
    print(f"Balanced test accuracy {sum(per_class) / len(per_class):.3f}")
    print(f"Saved {best_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetune", action="store_true", help="Stage B: fine-tune on own data")
    parser.add_argument("--quick", action="store_true", help="small subset + 2 epochs (smoke test)")
    parser.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    parser.add_argument("--demo", action="store_true",
                        help="fast demo model: frozen ImageNet CNN + BiLSTM on own clips")
    parser.add_argument("--demo-miracl", action="store_true",
                        help="fast demo model: frozen ImageNet CNN + BiLSTM on MIRACL-VC1")
    parser.add_argument("--classes", default=None,
                        help="--demo/--demo-miracl: comma-separated phrases to train on "
                             "(default: 'Call for help,Yes,I need water' / all 10 MIRACL phrases)")
    parser.add_argument("--speaker", default="S01", help="--demo: whose recordings to use")
    parser.add_argument("--center-features", action="store_true",
                        help="--demo-miracl: subtract each clip's mean CNN feature (helps on new speakers)")
    args = parser.parse_args()

    cfg = load_config()
    if args.demo or args.demo_miracl:
        cfg["paths"]["checkpoints"].mkdir(parents=True, exist_ok=True)
        return train_demo_miracl(args, cfg) if args.demo_miracl else train_demo(args, cfg)
    torch.manual_seed(cfg["split"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = cfg["paths"]["checkpoints"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""

    # ---------- Data + model for the chosen stage ----------
    if not args.finetune:
        stage, tcfg = "A", cfg["train"]
        class_names = cfg["miracl_phrases"]
        splits = miracl_splits(cfg)
        print(f"Speaker split: {splits['split']}")
        model = build_model(cfg, len(class_names))
        lr, freeze_epochs = tcfg["lr"], 0
    else:
        stage, tcfg = "B", {**cfg["train"], **cfg["finetune"]}
        class_names = cfg["own_phrases"]
        splits = own_splits(cfg)
        print(f"Own-data split: {splits['split']}")
        # Load Stage A weights (CNN + BiLSTM), then swap the head for our phrase list.
        stage_a = ckpt_dir / f"stageA_best{suffix}.pt"
        if not stage_a.exists():
            stage_a = ckpt_dir / "stageA_best.pt"
        model = build_model(cfg, len(cfg["miracl_phrases"]), pretrained=False)
        if stage_a.exists():
            state = torch.load(stage_a, map_location="cpu")
            model.load_state_dict(state["model"])
            print(f"Loaded Stage A weights from {stage_a}")
        else:
            print("WARNING: no Stage A checkpoint found - fine-tuning from ImageNet weights only.")
            model = build_model(cfg, len(cfg["miracl_phrases"]))
        model.replace_head(len(class_names))
        lr, freeze_epochs = tcfg["lr"], tcfg["freeze_cnn_epochs"]

    train_df, val_df = splits["train"], splits["val"]
    epochs = args.epochs or tcfg["epochs"]
    if args.quick:
        # A small, label-balanced subset so the smoke test runs in a minute or two.
        train_df = train_df.groupby("label").head(4)
        val_df = val_df.groupby("label").head(2)
        epochs = args.epochs or 2
    print(f"Stage {stage} | device={device} | train={len(train_df)} val={len(val_df)} clips | "
          f"{len(class_names)} classes | epochs={epochs}")
    if len(train_df) == 0 or len(val_df) == 0:
        raise SystemExit("Not enough data for this stage. Did you run preprocess.py / record.py?")

    processed = cfg["paths"]["processed"]
    train_loader = DataLoader(ClipDataset(train_df, processed, class_names, augment=True),
                              batch_size=tcfg["batch_size"], shuffle=True,
                              num_workers=tcfg["num_workers"])
    val_loader = DataLoader(ClipDataset(val_df, processed, class_names, augment=False),
                            batch_size=tcfg["batch_size"], shuffle=False,
                            num_workers=tcfg["num_workers"])

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tcfg["weight_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=tcfg["label_smoothing"])

    # ---------- Training loop with early stopping on validation accuracy ----------
    best_acc, bad_epochs = -1.0, 0
    best_path = ckpt_dir / f"stage{stage}_best{suffix}.pt"
    for epoch in range(1, epochs + 1):
        frozen = epoch <= freeze_epochs
        set_cnn_trainable(model, not frozen)
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        improved = va_acc > best_acc
        print(f"Epoch {epoch:2d}/{epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} | {time.time() - start:5.1f}s"
              f"{' | CNN frozen' if frozen else ''}{' | * saved' if improved else ''}")

        if improved:
            best_acc, bad_epochs = va_acc, 0
            torch.save({"model": model.state_dict(), "class_names": class_names, "stage": stage,
                        "epoch": epoch, "val_acc": va_acc, "model_cfg": cfg["model"]}, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= tcfg["patience"]:
                print(f"Early stopping: no improvement for {bad_epochs} epochs.")
                break

    print(f"Best val accuracy {best_acc:.3f} -> {best_path}")


if __name__ == "__main__":
    main()

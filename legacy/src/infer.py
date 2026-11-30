"""
Single-clip prediction helper used by the backend.

    predictor = Predictor(cfg)
    result = predictor.predict(list_of_88x88_mouth_crops)
    # -> {"phrase", "confidence", "top3": [{"phrase", "confidence"}, ...]}

If no trained checkpoint exists, the Predictor runs in DEMO mode and returns
random predictions, so the UI can still be shown.
"""
import random

import numpy as np
import torch

from model import build_model
from preprocess import resample_clip


def trim_to_motion(crops, min_frames=8, margin=2, rel_threshold=0.35):
    """
    Cut away the still frames before and after the phrase.

    MIRACL-VC1 clips contain almost only speech, but a push-to-talk clip usually has
    a second of still mouth around it. We measure how much the mouth changes between
    frames and keep the part from the first to the last "moving" frame (+ a margin).
    """
    if len(crops) <= min_frames:
        return crops
    frames = np.stack(crops).astype(np.float32)
    motion = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))      # one value per frame step
    motion = np.convolve(motion, np.ones(3) / 3, mode="same")        # smooth out single spikes
    moving = np.where(motion > rel_threshold * motion.max())[0]
    if len(moving) == 0:
        return crops
    start = max(0, moving[0] - margin)
    end = min(len(crops), moving[-1] + 2 + margin)                  # +1 for diff offset, +1 exclusive
    # Never trim below min_frames: grow the window around its centre if needed.
    while end - start < min_frames:
        start, end = max(0, start - 1), min(len(crops), end + 1)
    return crops[start:end]


class Predictor:
    def __init__(self, cfg, checkpoint=None):
        self.cfg = cfg
        self.num_frames = cfg["preprocess"]["num_frames"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if checkpoint is None:
            # Prefer the fine-tuned (own phrases) model, then the MIRACL model,
            # then the quick demo models (train.py --demo-miracl, then --demo).
            ckpt_dir = cfg["paths"]["checkpoints"]
            for name in ["stageB_best.pt", "stageA_best.pt", "demo_miracl.pt", "demo_best.pt"]:
                if (ckpt_dir / name).exists():
                    checkpoint = ckpt_dir / name
                    break

        if checkpoint is None:
            self.demo = True
            self.class_names = cfg["own_phrases"]
            self.model = None
            self.checkpoint = None
            self.stage = None
        else:
            self.demo = False
            state = torch.load(checkpoint, map_location="cpu")
            self.class_names = state["class_names"]
            self.model = build_model(cfg, len(self.class_names), pretrained=False)
            self.model.load_state_dict(state["model"])
            self.model.center_features = state.get("center_features", False)
            self.model.to(self.device).eval()
            self.checkpoint = str(checkpoint)
            self.stage = state.get("stage")       # "A", "B" or "demo"

    @torch.no_grad()
    def predict(self, crops):
        """crops: list of (H, W) uint8 mouth crops, any length >= 1."""
        if self.demo:
            probs = np.random.dirichlet(np.ones(len(self.class_names)) * 0.3)
        else:
            clip = resample_clip(crops, self.num_frames).astype(np.float32) / 255.0  # (T, H, W)
            x = torch.from_numpy(clip)[None, :, None].to(self.device)                # (1, T, 1, H, W)
            probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()

        order = np.argsort(probs)[::-1][:3]
        top3 = [{"phrase": self.class_names[i], "confidence": float(probs[i])} for i in order]
        return {"phrase": top3[0]["phrase"], "confidence": top3[0]["confidence"], "top3": top3}


if __name__ == "__main__":
    from config import load_config
    p = Predictor(load_config())
    print("demo mode" if p.demo else f"loaded {p.checkpoint}")
    fake = [np.random.randint(0, 255, (88, 88), np.uint8) for _ in range(random.randint(10, 30))]
    print(p.predict(fake))

"""
Step 2 - Preprocessing.

Turns raw video frames into fixed-size mouth clips:
    frame -> MediaPipe Face Mesh -> lip landmarks -> square mouth crop
          -> grayscale 88x88 -> resample clip to T=24 frames -> .npy

The SAME MouthCropper / resample_clip are used by record.py and the live
backend, so training data and live webcam data are processed identically.

Usage:
    python src/preprocess.py              # all MIRACL-VC1 phrase clips
    python src/preprocess.py --limit 20   # only the first 20 clips (quick check)
"""
import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from config import load_config

# All landmark indices that MediaPipe uses to draw the lips (outer + inner contour).
LIP_IDX = sorted({i for pair in mp.solutions.face_mesh.FACEMESH_LIPS for i in pair})


class MouthCropper:
    """Finds the face in a BGR frame and returns a square grayscale mouth crop."""

    def __init__(self, crop_size=88, padding=0.6):
        self.crop_size = crop_size
        self.padding = padding
        # static_image_mode=False lets MediaPipe track the face between frames (faster).
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def crop(self, frame_bgr):
        """Return an (88, 88) uint8 mouth crop, or None if no face was found."""
        h, w = frame_bgr.shape[:2]
        result = self.face_mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return None

        # Lip landmarks in pixel coordinates.
        lm = result.multi_face_landmarks[0].landmark
        xs = np.array([lm[i].x * w for i in LIP_IDX])
        ys = np.array([lm[i].y * h for i in LIP_IDX])

        # Square box centred on the lips; side = lip width (or height) + padding.
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + self.padding)
        half = int(round(side / 2))
        if half < 4:
            return None

        # Pad the image so crops near the border still work, then cut the square.
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.copyMakeBorder(gray, half, half, half, half, cv2.BORDER_REPLICATE)
        cx, cy = int(round(cx)) + half, int(round(cy)) + half
        mouth = gray[cy - half: cy + half, cx - half: cx + half]
        return cv2.resize(mouth, (self.crop_size, self.crop_size), interpolation=cv2.INTER_AREA)

    def close(self):
        self.face_mesh.close()


def crop_frames(cropper, frames_bgr, max_fail_ratio=0.5):
    """Crop a list of BGR frames, then fill in the frames where no face was found."""
    return fill_missing([cropper.crop(f) for f in frames_bgr], max_fail_ratio)


def fill_missing(crops, max_fail_ratio=0.5):
    """
    `crops` may contain None (no face). Those frames reuse the last good crop
    (or the first good one, if the failure is at the very start).
    Returns a list of crops, or None if too many frames failed.
    """
    crops = list(crops)
    n_fail = sum(c is None for c in crops)
    if len(crops) == 0 or n_fail / len(crops) > max_fail_ratio:
        return None
    first_good = next(c for c in crops if c is not None)
    last_good = first_good
    for i, c in enumerate(crops):
        if c is None:
            crops[i] = last_good
        else:
            last_good = c
    return crops


def resample_clip(crops, num_frames=24):
    """
    Uniformly sample `num_frames` frames from a clip of any length.
    Long clips drop frames evenly; short clips repeat frames evenly.
    Returns a (T, H, W) uint8 array.
    """
    idx = np.linspace(0, len(crops) - 1, num_frames).round().astype(int)
    return np.stack([crops[i] for i in idx]).astype(np.uint8)


def find_miracl_clips(raw_dir, phrases):
    """
    Walk <speaker>/phrases/<item>/<rep>/color_XXX.jpg.
    Returns a list of dicts: frame paths + speaker + label + rep.
    """
    clips = []
    for speaker_dir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        phrase_root = speaker_dir / "phrases"
        if not phrase_root.is_dir():
            continue
        for item_dir in sorted(p for p in phrase_root.iterdir() if p.is_dir()):
            label = phrases[int(item_dir.name) - 1]        # folder 01 -> first phrase
            for rep_dir in sorted(p for p in item_dir.iterdir() if p.is_dir()):
                frames = sorted(rep_dir.glob("color_*.jpg"))  # depth_*.png is ignored
                if frames:
                    clips.append({"frames": frames, "speaker": speaker_dir.name,
                                  "label": label, "rep": int(rep_dir.name)})
    return clips


def append_index_rows(csv_path, rows):
    """Append rows (path, speaker, label, rep, source) to a CSV index, writing a header if new."""
    new_file = not Path(csv_path).exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "speaker", "label", "rep", "source"])
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Preprocess MIRACL-VC1 phrases into mouth clips")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N clips")
    args = parser.parse_args()

    cfg = load_config()
    pp = cfg["preprocess"]
    raw_dir = cfg["paths"]["miracl_raw"]
    out_root = cfg["paths"]["processed"]
    index_csv = out_root / "miracl_index.csv"

    clips = find_miracl_clips(raw_dir, cfg["miracl_phrases"])
    print(f"Found {len(clips)} phrase clips from "
          f"{len({c['speaker'] for c in clips})} speakers in {raw_dir}")
    if args.limit:
        clips = clips[:args.limit]

    if index_csv.exists():
        index_csv.unlink()       # rebuild the index from scratch every run

    cropper = MouthCropper(pp["crop_size"], pp["padding"])
    rows, skipped = [], 0
    for clip in tqdm(clips, desc="Cropping"):
        frames = [cv2.imread(str(p)) for p in clip["frames"]]
        crops = crop_frames(cropper, frames, pp["max_fail_ratio"])
        if crops is None:
            skipped += 1
            continue
        arr = resample_clip(crops, pp["num_frames"])

        rel = Path("miracl") / clip["speaker"] / f"{clip['label'].replace(' ', '_')}_{clip['rep']:02d}.npy"
        (out_root / rel).parent.mkdir(parents=True, exist_ok=True)
        np.save(out_root / rel, arr)
        rows.append({"path": rel.as_posix(), "speaker": clip["speaker"], "label": clip["label"],
                     "rep": clip["rep"], "source": "miracl"})
    cropper.close()

    append_index_rows(index_csv, rows)
    print(f"Saved {len(rows)} clips, skipped {skipped} (too many frames without a face).")
    print(f"Index: {index_csv}")

    # Save a preview strip of the first clip so you can eyeball the crops.
    if rows:
        first = np.load(out_root / rows[0]["path"])
        strip = np.concatenate(list(first[::3]), axis=1)
        cv2.imwrite(str(out_root / "preview_first_clip.png"), strip)
        print(f"Preview of first clip: {out_root / 'preview_first_clip.png'}")


if __name__ == "__main__":
    main()

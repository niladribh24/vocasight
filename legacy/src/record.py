"""
Step 5 - Record our own phrase clips from the webcam.

    python src/record.py --speaker S01

Controls (in the OpenCV window):
    SPACE        record one ~2 s clip of the current phrase
    n / p        next / previous phrase
    1-9, 0       jump to phrase 1-10
    q / ESC      quit

Clips are saved in the SAME format as MIRACL-VC1 after preprocessing:
    data/processed/own/<speaker>/<Phrase_name>_<rep>.npy   (24 x 88 x 88 uint8)
and listed in data/processed/own_index.csv, so dataset.py handles both.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import load_config
from preprocess import MouthCropper, append_index_rows, fill_missing, resample_clip


def safe_name(text):
    return "".join(ch if ch.isalnum() else "_" for ch in text)


def next_rep(index_csv, speaker, phrase):
    """Next repetition number for this speaker + phrase (1, 2, 3, ...)."""
    if not Path(index_csv).exists():
        return 1
    df = pd.read_csv(index_csv, dtype={"speaker": str})
    done = df[(df["speaker"] == speaker) & (df["label"] == phrase)]
    return int(done["rep"].max()) + 1 if len(done) else 1


def count_clips(index_csv, speaker, phrase):
    if not Path(index_csv).exists():
        return 0
    df = pd.read_csv(index_csv, dtype={"speaker": str})
    return int(((df["speaker"] == speaker) & (df["label"] == phrase)).sum())


def draw_overlay(frame, crop, phrase, idx, total, n_done, recording):
    """Draw the phrase name, controls and the live mouth-crop preview on the frame."""
    h, w = frame.shape[:2]
    color = (0, 0, 255) if recording else (255, 255, 255)
    if recording:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
        cv2.putText(frame, "RECORDING", (w - 230, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    cv2.putText(frame, f"[{idx + 1}/{total}] {phrase}", (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    cv2.putText(frame, f"clips recorded: {n_done}", (15, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 255, 200), 2)
    cv2.putText(frame, "SPACE record | n/p phrase | q quit", (15, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    # Mouth preview, enlarged to 176x176, in the bottom-right corner.
    if crop is not None:
        big = cv2.cvtColor(cv2.resize(crop, (176, 176)), cv2.COLOR_GRAY2BGR)
        frame[h - 176 - 50: h - 50, w - 176 - 15: w - 15] = big
    else:
        cv2.putText(frame, "no face found", (w - 230, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", required=True, help="speaker ID, e.g. S01")
    parser.add_argument("--camera", type=int, default=None, help="camera index (default from config)")
    args = parser.parse_args()

    cfg = load_config()
    pp, rec = cfg["preprocess"], cfg["record"]
    phrases = cfg["own_phrases"]
    processed = cfg["paths"]["processed"]
    index_csv = processed / "own_index.csv"
    out_dir = processed / "own" / args.speaker
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(rec["camera_index"] if args.camera is None else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cropper = MouthCropper(pp["crop_size"], pp["padding"])
    idx, recording, rec_frames, rec_start = 0, False, [], 0.0
    n_done = count_clips(index_csv, args.speaker, phrases[idx])
    print(f"Recording for speaker {args.speaker}. Saving to {out_dir}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                 # mirror view feels natural
        crop = cropper.crop(frame)

        if recording:
            rec_frames.append(crop)
            if time.time() - rec_start >= rec["seconds"]:
                recording = False
                # Same rules as preprocess.py: fill missing crops, skip if mostly missing.
                good = fill_missing(rec_frames, pp["max_fail_ratio"])
                if good is None:
                    print("  clip discarded: face not found in most frames, try again")
                else:
                    arr = resample_clip(good, pp["num_frames"])
                    rep = next_rep(index_csv, args.speaker, phrases[idx])
                    path = out_dir / f"{safe_name(phrases[idx])}_{rep:02d}.npy"
                    np.save(path, arr)
                    append_index_rows(index_csv, [{
                        "path": path.relative_to(processed).as_posix(), "speaker": args.speaker,
                        "label": phrases[idx], "rep": rep, "source": "own"}])
                    n_done += 1
                    print(f"  saved {path.name} ({len(rec_frames)} frames -> {pp['num_frames']})")

        cv2.imshow("VocaSight recorder", draw_overlay(frame.copy(), crop, phrases[idx], idx,
                                                      len(phrases), n_done, recording))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if recording:
            continue                               # ignore keys while recording
        new_idx = idx
        if key == ord(" "):
            recording, rec_frames, rec_start = True, [], time.time()
        elif key == ord("n"):
            new_idx = (idx + 1) % len(phrases)
        elif key == ord("p"):
            new_idx = (idx - 1) % len(phrases)
        elif ord("0") <= key <= ord("9"):
            new_idx = min((key - ord("1")) % 10, len(phrases) - 1)
        if new_idx != idx:
            idx = new_idx
            n_done = count_clips(index_csv, args.speaker, phrases[idx])

    cap.release()
    cropper.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

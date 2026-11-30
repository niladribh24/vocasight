"""Record one clip per sentence for a speaker (owner: Person B).

Usage:
    python eval/record.py --speaker alice
    python eval/record.py --speaker alice --start 12 --camera 1

Controls (in the preview window):
    SPACE  start recording / stop and save
    R      redo the current sentence (discard the take in progress)
    N      skip to the next sentence
    Q/ESC  quit

Saves data/clips/<speaker>/<idx>.mp4 (25 fps, frames NOT mirrored) and appends
"idx,file,text" to data/clips/<speaker>/transcripts.csv. Clips and transcripts
go to the shared Drive, never into git.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FPS = 25
SENTENCES = Path(__file__).resolve().parent / "sentences.txt"


def load_sentences(path: Path = SENTENCES) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def append_transcript(csv_path: Path, idx: int, clip: Path, text: str) -> None:
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["idx", "file", "text"])
        w.writerow([idx, clip.name, text])


def draw(frame, lines: list[str], recording: bool):
    import cv2

    shown = frame.copy()  # overlay only on the preview; saved frames stay clean
    for i, text in enumerate(lines):
        cv2.putText(shown, text, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(shown, text, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if recording:
        cv2.circle(shown, (shown.shape[1] - 25, 25), 10, (0, 0, 255), -1)
    return shown


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", required=True, help="speaker id, e.g. alice")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="sentence index to start from")
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "clips"))
    args = ap.parse_args()

    sentences = load_sentences()
    out_dir = Path(args.out) / args.speaker
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "transcripts.csv"

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FPS, FPS)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    frame_period = 1.0 / FPS

    idx = args.start
    writer = None
    clip_path = None
    next_t = 0.0
    try:
        while idx < len(sentences):
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Camera read failed")
            now = time.perf_counter()

            # Fixed 25 fps output regardless of the camera's real rate:
            # write the latest frame once per 40 ms tick (duplicating or dropping as needed).
            if writer is not None:
                while now >= next_t:
                    writer.write(frame)
                    next_t += frame_period

            status = "REC - SPACE to stop" if writer else "SPACE record | R redo | N skip | Q quit"
            lines = [f"[{idx + 1}/{len(sentences)}] {args.speaker}", sentences[idx], status]
            cv2.imshow("VocaSight recorder", draw(frame, lines, writer is not None))
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                if writer is None:
                    h, w = frame.shape[:2]
                    clip_path = out_dir / f"{idx}.mp4"
                    writer = cv2.VideoWriter(str(clip_path), fourcc, FPS, (w, h))
                    next_t = now
                else:
                    writer.release()
                    writer = None
                    append_transcript(csv_path, idx, clip_path, sentences[idx])
                    print(f"saved {clip_path}")
                    idx += 1
            elif key == ord("r") and writer is not None:
                writer.release()
                writer = None
                clip_path.unlink(missing_ok=True)
                print(f"discarded take for sentence {idx}")
            elif key == ord("n") and writer is None:
                idx += 1
    finally:
        if writer is not None:
            writer.release()
            if clip_path is not None:
                clip_path.unlink(missing_ok=True)  # unfinished take
        cap.release()
        cv2.destroyAllWindows()
    print(f"done: {csv_path}")


if __name__ == "__main__":
    main()

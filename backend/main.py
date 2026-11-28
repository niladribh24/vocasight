"""
Step 7 - FastAPI backend.

    cd vocasight
    python -m uvicorn backend.main:app --port 8000

WebSocket  /ws        browser sends webcam frames, server sends crops + predictions
GET        /metrics   results/metrics.json for the Evaluation tab
GET        /health    model status (demo mode or not, classes, TTS)
GET        /results/  static files (confusion_matrix.png)
GET        /test-clips                     held-out test-speaker MIRACL clips the model knows
GET        /test-clips/{clip_id}/{frame}   one raw JPEG frame of such a clip ("Play test clip")

Messages from the browser (JSON text):
    {"type": "frame", "image": "<base64 JPEG>"}   ~15 fps
    {"type": "start"}  /  {"type": "stop"}         push-to-talk around one phrase
    {"type": "mode", "mode": "ptt" | "sliding"}
    {"type": "speak", "text": "..."}               replay the last phrase

Messages to the browser:
    {"type": "preview", "mouth_crop_preview": "<base64 JPEG>|null", "face_found": bool, "buffered": n}
    {"type": "prediction", "phrase", "confidence", "top3", "mouth_crop_preview",
     "is_emergency", "low_confidence", "spoken", "mode", "demo"}
    {"type": "error", "message": "..."}
"""
import asyncio
import base64
import json
import logging
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Make the src/ modules importable (preprocess, infer, tts, config).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import load_config                       # noqa: E402
from infer import Predictor, trim_to_motion          # noqa: E402
from preprocess import MouthCropper, fill_missing    # noqa: E402
from tts import Speaker                              # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("vocasight")

cfg = load_config()
inf_cfg, pp_cfg = cfg["inference"], cfg["preprocess"]
results_dir = cfg["paths"]["results"]
results_dir.mkdir(parents=True, exist_ok=True)

predictor = Predictor(cfg)
if predictor.demo:
    log.warning("=" * 70)
    log.warning("NO TRAINED CHECKPOINT FOUND in %s", cfg["paths"]["checkpoints"])
    log.warning("Running in DEMO MODE: predictions are RANDOM. Train a model first.")
    log.warning("=" * 70)
else:
    log.info("Loaded model %s with classes: %s", predictor.checkpoint, predictor.class_names)
    if predictor.stage == "demo":
        log.warning("Using the quick DEMO MODEL (frozen CNN, one speaker, %d phrases). "
                    "Train Stage A for the real model.", len(predictor.class_names))
    if predictor.stage == "demo_miracl":
        log.warning("Using the quick MIRACL DEMO MODEL (frozen CNN, %d phrases). "
                    "Train Stage A for the real model.", len(predictor.class_names))
speaker = Speaker(rate=inf_cfg["tts_rate"])
EMERGENCY = set(cfg["emergency_phrases"])

app = FastAPI(title="VocaSight")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/results", StaticFiles(directory=results_dir), name="results")


@app.get("/health")
def health():
    return {"status": "ok", "demo": predictor.demo, "checkpoint": predictor.checkpoint,
            "stage": predictor.stage,
            "classes": predictor.class_names, "tts": speaker.available,
            "confidence_threshold": inf_cfg["confidence_threshold"],
            "emergency_phrases": sorted(EMERGENCY)}


@app.get("/metrics")
def metrics():
    path = results_dir / "metrics.json"
    if not path.exists():
        return JSONResponse({"error": "No metrics yet. Run: python src/evaluate.py"}, status_code=404)
    return FileResponse(path, media_type="application/json")


# ---------------- Test clips (held-out MIRACL-VC1 speakers) ----------------
# The browser downloads the raw frames of a test clip and streams them through
# the SAME WebSocket pipeline as the webcam, so it is a faithful end-to-end test.

def list_test_clips():
    """Clips of the unseen test speakers whose phrase the loaded model knows."""
    split_file = cfg["paths"]["processed"] / "split_miracl.json"
    raw = cfg["paths"]["miracl_raw"]
    if not split_file.exists() or not raw.exists():
        return {}
    test_speakers = json.loads(split_file.read_text())["test"]
    clips = {}
    for speaker in test_speakers:
        for item, phrase in enumerate(cfg["miracl_phrases"], start=1):
            for rep_dir in sorted((raw / speaker / "phrases" / f"{item:02d}").glob("*")):
                frames = sorted(rep_dir.glob("color_*.jpg"))
                # Push-to-talk rejects clips shorter than min_frames, so leave those out.
                if len(frames) >= inf_cfg["min_frames"]:
                    clip_id = f"{speaker}-{item:02d}-{rep_dir.name}"
                    clips[clip_id] = {"id": clip_id, "speaker": speaker, "label": phrase,
                                      "rep": int(rep_dir.name), "frames": frames}
    return clips


TEST_CLIPS = list_test_clips()


@app.get("/test-clips")
def test_clips():
    known = [c for c in TEST_CLIPS.values() if c["label"] in predictor.class_names]
    return {"in_vocabulary": bool(known),
            "clips": [{k: v for k, v in c.items() if k != "frames"} | {"n_frames": len(c["frames"])}
                      for c in (known or TEST_CLIPS.values())]}


@app.get("/test-clips/{clip_id}/{frame_idx}")
def test_clip_frame(clip_id: str, frame_idx: int):
    clip = TEST_CLIPS.get(clip_id)          # only ids from the list above: no arbitrary paths
    if clip is None or not 0 <= frame_idx < len(clip["frames"]):
        return JSONResponse({"error": "unknown clip or frame"}, status_code=404)
    return FileResponse(clip["frames"][frame_idx], media_type="image/jpeg")


def decode_jpeg(b64):
    """base64 JPEG (optionally a data: URL) -> BGR image, or None."""
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def encode_jpeg(gray):
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode("ascii") if ok else None


class Session:
    """State for one browser connection."""

    def __init__(self):
        self.cropper = MouthCropper(pp_cfg["crop_size"], pp_cfg["padding"])  # one per client
        self.mode = "ptt"
        self.recording = False
        self.clip = []                                                 # push-to-talk frames
        self.window = deque(maxlen=inf_cfg["sliding_window_frames"])   # sliding-window frames
        self.frames_since_pred = 0
        self.last_spoken = ("", 0.0)
        self.last_crop = None


async def make_prediction(sess, crops, mode):
    """Run the model on a list of crops (in a worker thread) and build the reply."""
    crops = fill_missing(crops, pp_cfg["max_fail_ratio"])
    if crops is None:
        return {"type": "error", "message": "No face found in most frames - face the camera and try again."}
    if mode == "ptt" and inf_cfg.get("trim_still_frames", True):
        crops = trim_to_motion(crops, inf_cfg["min_frames"])   # drop the still mouth before/after
    result = await asyncio.to_thread(predictor.predict, crops)

    low = result["confidence"] < inf_cfg["confidence_threshold"]
    is_emergency = (not low) and result["phrase"] in EMERGENCY
    spoken = False
    if not low:
        # In sliding mode, don't repeat the same phrase over and over.
        last_phrase, last_t = sess.last_spoken
        repeat = mode == "sliding" and result["phrase"] == last_phrase and \
            time.time() - last_t < inf_cfg["speak_cooldown_s"]
        if not repeat:
            speaker.say(result["phrase"])
            sess.last_spoken = (result["phrase"], time.time())
            spoken = speaker.available
    return {"type": "prediction", **result, "low_confidence": low, "is_emergency": is_emergency,
            "spoken": spoken, "mode": mode, "demo": predictor.demo, "n_frames": len(crops),
            "mouth_crop_preview": encode_jpeg(crops[len(crops) // 2])}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    sess = Session()
    log.info("Client connected")
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            kind = msg.get("type")

            if kind == "frame":
                frame = decode_jpeg(msg["image"])
                if frame is None:
                    continue
                crop = sess.cropper.crop(frame)
                if sess.mode == "ptt" and sess.recording:
                    sess.clip.append(crop)
                if sess.mode == "sliding":
                    sess.window.append(crop)
                    sess.frames_since_pred += 1
                await ws.send_json({"type": "preview", "face_found": crop is not None,
                                    "mouth_crop_preview": encode_jpeg(crop) if crop is not None else None,
                                    "buffered": len(sess.clip) if sess.mode == "ptt" else len(sess.window),
                                    "recording": sess.recording})
                # Sliding window: predict every `stride` frames once the window is full.
                if (sess.mode == "sliding" and len(sess.window) == sess.window.maxlen
                        and sess.frames_since_pred >= inf_cfg["sliding_stride_frames"]):
                    sess.frames_since_pred = 0
                    await ws.send_json(await make_prediction(sess, list(sess.window), "sliding"))

            elif kind == "start":
                sess.recording, sess.clip = True, []

            elif kind == "stop":
                sess.recording = False
                if len(sess.clip) < inf_cfg["min_frames"]:
                    await ws.send_json({"type": "error", "message":
                                        f"Clip too short ({len(sess.clip)} frames). Hold Start a bit longer."})
                else:
                    await ws.send_json(await make_prediction(sess, sess.clip, "ptt"))
                sess.clip = []

            elif kind == "mode":
                sess.mode = "sliding" if msg.get("mode") == "sliding" else "ptt"
                sess.recording, sess.clip = False, []
                sess.window.clear()
                sess.frames_since_pred = 0
                log.info("Mode -> %s", sess.mode)

            elif kind == "speak":
                speaker.say(str(msg.get("text", ""))[:200])

    except WebSocketDisconnect:
        log.info("Client disconnected")
    finally:
        sess.cropper.close()

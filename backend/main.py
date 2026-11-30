"""VocaSight API (real). Owner: Person A. Contract: docs/api.md

Run from the repo root:
    uvicorn backend.main:app --port 8000
or  python backend/main.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from engine.transcribe import transcribe  # noqa: E402
from eval.correct import correct  # noqa: E402

TARGET_FPS = 25

app = FastAPI(title="VocaSight API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def error(status: int, code: str, message: str) -> JSONResponse:
    """Error format from docs/api.md."""
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def to_25fps_mp4(src: Path, dst: Path) -> None:
    """Re-encode any uploaded video (webm, mov, ...) to a 25 fps H.264 mp4 without audio."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-r", str(TARGET_FPS), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mock": False}


@app.post("/transcribe")
async def transcribe_endpoint(video: UploadFile = File(...), history: str | None = Form(None)):
    try:
        past = json.loads(history) if history else []
        if not isinstance(past, list):
            raise ValueError
        past = [str(s) for s in past]
    except ValueError:
        return error(400, "bad_history", "'history' must be a JSON array of strings")

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"upload{Path(video.filename or '').suffix or '.webm'}"
        src.write_bytes(await video.read())
        if src.stat().st_size == 0:
            return error(400, "empty_video", "Uploaded video is empty")

        clip = Path(tmp) / "clip_25fps.mp4"
        try:
            to_25fps_mp4(src, clip)
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            detail = getattr(exc, "stderr", b"") or str(exc).encode()
            return error(422, "bad_video", f"Could not convert video: {detail.decode(errors='ignore')[:300]}")

        try:
            result = transcribe(clip)
        except NotImplementedError as exc:
            return error(503, "model_not_ready", str(exc))
        except Exception as exc:  # keep the API's error shape for anything the model throws
            return error(500, "transcribe_failed", str(exc))

    corrected = correct(result["raw"], past)
    return {"raw": result["raw"], "corrected": corrected, "time_taken": result["time_taken"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

"""VocaSight API (mock). Same route and response shape as backend/main.py, no ML.

Lets the frontend be built before the model works. Run:
    python backend/mock_main.py
or  uvicorn backend.mock_main:app --port 8000
"""

from __future__ import annotations

import asyncio
import itertools
import random

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(title="VocaSight API (mock)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_DUMMY = itertools.cycle(
    [
        ("how are you doing today", "How are you doing today?"),
        ("can i have some water", "Can I have some water?"),
        ("see you tomorrow morning", "See you tomorrow morning."),
        ("i am feeling tired", "I am feeling tired."),
    ]
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mock": True}


@app.post("/transcribe")
async def transcribe_endpoint(video: UploadFile = File(...), history: str | None = Form(None)):
    data = await video.read()
    if not data:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "empty_video", "message": "Uploaded video is empty"}},
        )
    delay = random.uniform(0.5, 1.0)
    await asyncio.sleep(delay)
    raw, corrected = next(_DUMMY)
    return {"raw": raw, "corrected": corrected, "time_taken": round(delay, 3)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

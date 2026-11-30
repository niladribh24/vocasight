"""Transcribe a silent video of a speaker's lips into text using Auto-AVSR.

Public API (see docs/api.md):
    transcribe(video_path) -> {"raw": str, "time_taken": float}

The model is loaded once, at import time, so the backend pays the cost only
once. Until the real model is wired in (feat/engine), loading is a placeholder
that never fails at import; calling transcribe() raises NotImplementedError.
"""

from __future__ import annotations

import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VSR_REPO = REPO_ROOT / "third_party" / "Visual_Speech_Recognition_for_Multiple_Languages"
MODEL_DIR = VSR_REPO / "benchmarks" / "LRS3" / "models" / "LRS3_V_WER19.1"
LM_DIR = VSR_REPO / "benchmarks" / "LRS3" / "language_models" / "lm_en_subword"


def _load_model():
    """Load the Auto-AVSR visual-only model + language model.

    Placeholder: returns None. Must stay safe to call when the weights are
    missing so that importing this module never fails.
    TODO(feat/engine): build the InferencePipeline from VSR_REPO using
    MODEL_DIR and LM_DIR (see engine/README.md).
    """
    return None


_MODEL = _load_model()


def transcribe(video_path: str | Path) -> dict:
    """Return {"raw": <predicted text>, "time_taken": <seconds>} for one clip.

    The clip should be a 25 fps mp4 showing one face (backend/main.py converts
    uploads before calling this).
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if _MODEL is None:
        raise NotImplementedError(
            "Auto-AVSR model not wired in yet (feat/engine). "
            "Use backend/mock_main.py in the meantime."
        )

    start = time.perf_counter()
    raw = _MODEL(str(video_path))  # TODO(feat/engine): real inference call
    return {"raw": str(raw).strip().lower(), "time_taken": round(time.perf_counter() - start, 3)}

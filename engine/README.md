# engine/ — Auto-AVSR wrapper (owner: Person A)

`engine.transcribe(video_path) -> {"raw": str, "time_taken": float}`

The model is loaded once at module import. Until it is wired in, `transcribe()` raises
`NotImplementedError`; use `backend/mock_main.py` meanwhile.

## Setup

1. **Python 3.10 environment** (MediaPipe and the VSR repo do not support 3.13+):
   ```bash
   py -3.10 -m venv .venv          # Windows (or: python3.10 -m venv .venv)
   .venv\Scripts\activate          # Windows (or: source .venv/bin/activate)
   ```
2. **Clone the VSR repo into `third_party/`** (it is gitignored):
   ```bash
   git clone https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages third_party/Visual_Speech_Recognition_for_Multiple_Languages
   ```
3. **Install dependencies**
   - PyTorch + torchvision + torchaudio for your platform/CUDA: see https://pytorch.org/get-started/locally/
   - `pip install mediapipe` (face/lip detection) and the VSR repo's own requirements
     (`pip install -r third_party/Visual_Speech_Recognition_for_Multiple_Languages/requirements.txt`)
   - **ffmpeg** on PATH (`ffmpeg -version` must work). Windows: `winget install Gyan.FFmpeg`.
4. **Download the models** linked in that repo's README (Model Zoo) and place them exactly where it says:
   - Visual-only LRS3 model **`LRS3_V_WER19.1`** → `benchmarks/LRS3/models/LRS3_V_WER19.1/`
   - English language model (**`lm_en_subword`**) → `benchmarks/LRS3/language_models/lm_en_subword/`

   (Paths are relative to `third_party/Visual_Speech_Recognition_for_Multiple_Languages/`.
   They are also set as `MODEL_DIR` / `LM_DIR` in `transcribe.py`.)
5. Sanity-check with the repo's own `infer.py` on a sample clip, then implement `_load_model()`
   and the inference call in `transcribe.py`.

## Notes
- Input to `transcribe()` is a 25 fps mp4; `backend/main.py` converts uploads with ffmpeg.
- Weights (`*.pth`, `*.pt`) and `models/` are gitignored — never commit them.

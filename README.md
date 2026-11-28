# VocaSight

Camera-only lip reading for a small, fixed set of phrases. A webcam sees the mouth,
a CNN + BiLSTM classifies the silently mouthed phrase, and the result is shown as
text and spoken aloud. It's a university deep-learning course prototype, built for a
live demo rather than state-of-the-art accuracy.

```
webcam frame -> MediaPipe Face Mesh -> lip landmarks -> 88x88 grayscale mouth crop
             -> 24-frame clip -> ResNet-18 per frame (what the mouth looks like)
             -> 2-layer BiLSTM (how it moves) -> mean over time -> phrase
```

## Project layout

```
vocasight/
  configs/config.yaml   all settings: phrase lists, emergency phrases, paths, hyper-parameters
  src/
    config.py           loads config.yaml, resolves paths
    preprocess.py       MediaPipe mouth crop -> fixed-length .npy clips (+ CSV index)
    dataset.py          PyTorch Dataset, augmentation, speaker-independent splits
    model.py            ResNet-18 front-end + BiLSTM classifier
    train.py            Stage A (MIRACL-VC1) and Stage B (--finetune on own data)
    evaluate.py         accuracy, per-class accuracy, confusion matrix, seen vs unseen
    record.py           webcam tool to record our own phrase clips
    infer.py            single-clip prediction (used by the backend)
    tts.py              pyttsx3 in a background thread
  backend/main.py       FastAPI + WebSocket server
  frontend/             React (Vite) app
  data/processed/       .npy clips, index CSVs, split files     (generated, gitignored)
  checkpoints/          stageA_best.pt, stageB_best.pt          (generated)
  results/              metrics.json, confusion_matrix.png       (generated)
  run_demo.bat / run_demo.sh
```

## Dataset

MIRACL-VC1 (Kaggle `apoorvwatsky/miraclvc1`). In this checkout it lives **next to**
the project, at `../dataset/dataset/`:

```
dataset/dataset/<speaker>/phrases/<item 01-10>/<rep 01-10>/color_001.jpg ... (+ depth_*.png, ignored)
```

- 15 speakers (F01, F02, F04-F11, M01, M02, M04, M07, M08), 10 phrases x 10 repetitions = 1500 clips
- 640x480 colour frames, 6-27 frames per clip (median 12, about 15 fps)
- The location is set by `paths.miracl_raw` in `configs/config.yaml`. Change it if you move the data
  (for example, to `data/raw/miracl`).

## Commands (run from the `vocasight/` folder, in this order)

### 1. Install

Use **Python 3.10-3.12**, because MediaPipe has no wheels for 3.13. On Windows with several Pythons installed:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

(macOS/Linux: `python3.11 -m venv .venv && source .venv/bin/activate`, then the same commands.)
For a GPU, install the CUDA build of torch from pytorch.org instead of the CPU index.
Every script picks up CUDA automatically when it is available.

### 2. Preprocess MIRACL-VC1 (runs MediaPipe once)

```bat
python src/preprocess.py --limit 20     :: quick check: 20 clips + data/processed/preview_first_clip.png
python src/preprocess.py                :: all 1500 clips
```

### 3. Train (Stage A, MIRACL-VC1 phrases)

```bat
python src/train.py --quick     :: smoke test: 40 clips, 2 epochs -> checkpoints/stageA_best_quick.pt
python src/train.py             :: full run -> checkpoints/stageA_best.pt
```

Measured timings on the development laptop (CPU only):
- preprocessing takes about 3.5 min for all 1500 clips
- `--quick` takes about 1.5 min
- a full epoch takes about 10 min (1000 train + 200 val clips)

A full run is therefore 1.5-4 hours, depending on when early stopping fires, so run it once and leave it
(or use a GPU). `--epochs N` caps the number of epochs.

The speaker split is saved to `data/processed/split_miracl.json` (seed 42): test = F09, F10, M07;
val = F08, M08; train = the other 10. Repetitions 9-10 of the training speakers are held
out as the "seen speaker" test set.

### 3a. Quick MIRACL demo model (no Stage A, no recordings needed)

```bat
python src/train.py --demo-miracl                                                               :: all 10 phrases
python src/train.py --demo-miracl --classes "Thank you,How are you,I love this game,Stop navigation"
python src/evaluate.py --checkpoint checkpoints/demo_miracl.pt                                  :: Evaluation tab
```

- This uses the same speaker split as Stage A: train on 10 speakers, validate on F08 and M08, and test
  on the unseen speakers F09, F10 and M07.
- The ResNet-18 is frozen and its features are cached. Only the BiLSTM and head are trained.
- The run prints the val and test (unseen-speaker) accuracy and saves `checkpoints/demo_miracl.pt`.
- The first run caches the features (about 5 min: 1300 clips plus 3 augmented copies of the 800
  training clips). Later runs, including other `--classes`, reuse the cache and take about 2 min.
- If caching would take more than 10 min, the augmented copies are skipped automatically.

`--center-features` subtracts each clip's mean CNN feature before the BiLSTM. This removes the
static "what this person's mouth looks like" part, which helps on new speakers. The flag is saved
in the checkpoint, so `evaluate.py` and the backend apply it automatically.

Results on this laptop (CPU), test = unseen speakers:

| model | classes | centered | val acc | test acc | chance |
|---|---|---|---|---|---|
| `--demo-miracl` | all 10 | no | 0.390 | 0.320 | 0.100 |
| `--demo-miracl --classes "Thank you,How are you,I love this game,Stop navigation"` | 4 | no | 0.587 | 0.458 | 0.250 |
| `--demo-miracl --classes "Stop navigation,How are you,I love this game" --center-features` | 3 | yes | 0.767 | 0.667 | 0.333 |
| `--demo-miracl --classes "Nice to meet you,I love this game"` | 2 | no | 0.725 | 0.550 | 0.500 |

The 3-phrase centered model reaches 0.983 on seen speakers and 0.667 on unseen ones. These are the
numbers in the current `results/metrics.json`.

The 4-phrase model reaches 0.887 on *seen* speakers (held-out repetitions) but 0.458 on unseen ones,
so generalising to new speakers is the hard part. Through the live WebSocket pipeline it scores
0.462 on the 119 test clips. It is right 52.7% of the time when its confidence is at least 0.6,
and 28 of the 119 predictions fall below that threshold and are not spoken.

**Play test clip** (Live tab): choose a clip of an unseen test speaker, or press **Random test clip**.
The browser downloads the clip's raw frames and streams them through the same WebSocket pipeline as
the webcam: MediaPipe crop, model, then speech. The UI shows the frames, the mouth crop, the prediction
and confidence, and whether it matches the true phrase. This works without a webcam. Clips shorter
than 8 frames (12 of 300) are left out, because push-to-talk rejects them.

### 3b. Quick demo model from own recordings (no Stage A needed, a few minutes)

For a live demo before Stage A has been trained, record a few phrases yourself and train a small
model on them:

```bat
python src/record.py --speaker S01         :: ~15 clips each of "Call for help", "Yes", "I need water"
python src/train.py --demo --classes "Call for help,Yes,I need water"
```

- The ImageNet ResNet-18 stays fully **frozen**. Its per-frame features are computed once and cached
  in `data/processed/demo_feature_cache.pt`, so re-runs only process new clips.
- Each training clip also gets 3 augmented copies, whose features are cached too.
- Only the BiLSTM and the head are trained, for 15 epochs (`--epochs N` to change), on a random 80/20
  split of that speaker's clips. The model is saved to `checkpoints/demo_best.pt` with its class list.
- The backend loads models in this order: `stageB_best.pt`, then `stageA_best.pt`, then `demo_miracl.pt`,
  then `demo_best.pt`, and falls back to random demo mode if none exist. The UI shows which phrases the demo model knows.
- The demo model has only seen one person, so it works best for that person, in similar lighting.

### 4. Evaluate

```bat
python src/evaluate.py          :: -> results/metrics.json + results/confusion_matrix.png
```

### 5. Record your own phrases

```bat
python src/record.py --speaker S01
```

SPACE records a 2-second clip, `n`/`p` (or 1-9, 0) change the phrase, and `q` quits. Aim for at least
10 clips per phrase per person. More people gives better results. Clips go to `data/processed/own/`
and `data/processed/own_index.csv`.

### 6. Fine-tune (Stage B) on your own phrases, then evaluate it

```bat
python src/train.py --finetune        :: -> checkpoints/stageB_best.pt
python src/evaluate.py --finetune
```

Stage B loads the Stage A weights, replaces the classifier head with `own_phrases`, uses a lower
learning rate, and keeps the CNN frozen for the first `freeze_cnn_epochs` epochs.

### 7. Run the backend

```bat
python -m uvicorn backend.main:app --port 8000
```

The backend loads `stageB_best.pt` if it exists, otherwise `stageA_best.pt`. If it finds neither, it
starts in **demo mode**: predictions are random, a warning is logged, and the UI shows a banner.

### 8. Run the frontend

```bat
cd frontend
npm run dev                      :: http://localhost:5173
```

### All-in-one

```bat
run_demo.bat                     :: Windows: opens backend + frontend windows and the browser
./run_demo.sh                    :: macOS / Linux
```

## Checkpoints in this checkout

The backend only auto-loads the file names listed in step 3b. The others are kept for comparison.
To demo one of them, copy it over `demo_miracl.pt`, or evaluate it with `--checkpoint`.

| file | phrases | centered | unseen test acc | notes |
|---|---|---|---|---|
| `demo_miracl.pt` | Nice to meet you, I love this game | no | 0.550 | **loaded by the backend right now** |
| `demo_miracl_3c_centered.pt` | Stop navigation, How are you, I love this game | yes | 0.667 | best so far; matches `results/metrics.json` |
| `demo_miracl_2c_centered.pt` | How are you, You are welcome | no (despite the name) | 0.467 | |
| `demo_miracl_4phrases.pt` | Thank you, How are you, I love this game, Stop navigation | no | 0.458 | |
| `demo_miracl_all10.pt` | all 10 MIRACL phrases | no | 0.320 | |
| `stageA_best_quick.pt` | all 10 MIRACL phrases | no | n/a | `--quick` smoke test, 2 epochs, not useful for demos |

`results/metrics.json` was generated from the 3-phrase model, not from the current `demo_miracl.pt`.
Re-run `python src/evaluate.py --checkpoint checkpoints/demo_miracl.pt` so the Evaluation tab
matches the model being demoed.

## Using the demo

- **Push-to-talk** (default): press **Start**, silently mouth one phrase, then press **Stop**.
- **Sliding window**: predicts continuously over the last ~1.6 s. It's less reliable.
- Predictions below `inference.confidence_threshold` (0.6) are greyed out with "not sure - try
  again" and are not spoken.
- Phrases listed in `emergency_phrases` show a flashing red banner and play an alarm.
- **Replay** speaks the last phrase through the server (pyttsx3), or falls back to the
  browser's speechSynthesis.
- The **Evaluation** tab shows `results/metrics.json` and the confusion matrix.

## Changing the vocabulary

Edit `own_phrases` (and `emergency_phrases`) in `configs/config.yaml`, record clips for the new
phrases, and run `train.py --finetune` again. Nothing else needs to change.

## Backend API

| endpoint | purpose |
|---|---|
| `WS /ws` | browser sends webcam frames, server replies with mouth crops and predictions |
| `GET /health` | model status: demo mode or not, checkpoint, classes, TTS available |
| `GET /metrics` | `results/metrics.json` for the Evaluation tab |
| `GET /results/...` | static files such as `confusion_matrix.png` |
| `GET /test-clips` | held-out test-speaker MIRACL clips for the phrases the model knows |
| `GET /test-clips/{clip_id}/{frame}` | one raw JPEG frame of such a clip |

WebSocket messages from the browser (JSON):

```json
{"type": "frame", "image": "<base64 JPEG>"}      // ~15 fps
{"type": "start"}  /  {"type": "stop"}           // push-to-talk around one phrase
{"type": "mode", "mode": "ptt" | "sliding"}
{"type": "speak", "text": "..."}                 // replay the last phrase
```

The server sends `preview` messages (mouth crop, `face_found`, number of frames buffered),
`prediction` messages (`phrase`, `confidence`, `top3`, `is_emergency`, `low_confidence`,
`spoken`, ...) and `error` messages. The docstring at the top of `backend/main.py` has the full format.

## Troubleshooting

- **`pip install mediapipe` fails**: you are on Python 3.13+. Create the venv with 3.10-3.12 (`py -3.11 -m venv .venv`).
- **`AttributeError: module 'mediapipe' has no attribute 'solutions'`**: a newer MediaPipe was installed.
  Run `pip install mediapipe==0.10.21`.
- **NumPy 2 errors on import**: run `pip install "numpy<2"`.
- **UI says "demo mode" and predictions are random**: no checkpoint named in step 3b exists in `checkpoints/`.
- **"No face" / empty mouth crop**: face the camera, improve the lighting, and keep the whole lower face in frame.
- **"Clip too short"**: push-to-talk needs at least `inference.min_frames` (8) frames. Hold Start a little longer.
- **No speech**: pyttsx3 could not start a voice engine. The UI falls back to the browser's speechSynthesis on Replay.
- **Frontend can't reach the backend**: the backend must be running on port 8000. To use another host or port, start
  the frontend with `VITE_API_URL=http://host:port` (see `frontend/src/api.js`).

## Design notes (for the write-up)

- **Same crop for training and live use.** `preprocess.MouthCropper` is used by `preprocess.py`,
  `record.py` and the backend, so the model sees identical crops in all three.
- **Fixed T = 24.** MIRACL clips are short (median 12 frames), so most are stretched by repeating
  frames evenly (`np.linspace` indices). Longer live clips are subsampled the same way.
- **Normalisation lives inside the model** (`model.forward`), so training and inference can't drift apart.
- **Speaker-independent evaluation.** Test speakers are never seen in training. "Seen" accuracy uses
  held-out repetitions of the training speakers, so the two numbers are directly comparable.
- **Augmentation** applies one random shift, brightness/contrast change and flip to all frames of a
  clip, so the motion stays consistent.

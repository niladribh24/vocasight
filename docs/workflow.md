# Team workflow

## Ownership

| Person | Owns | Branches |
|--------|------|----------|
| **A** | `engine/`, `backend/` | `feat/engine`, `feat/backend` |
| **B** | `eval/` | `feat/eval` |
| **C** | `frontend/` | `feat/frontend` |

The only long-lived team branches are these four: `feat/engine`, `feat/backend`, `feat/eval`, `feat/frontend`.

`docs/api.md` is shared: change it only after telling everyone.

## Phase 0 — agree on the API
- Read and agree on `docs/api.md`.
- Run `python backend/mock_main.py` so C can build the frontend against the mock immediately.

## Phase 1 — in parallel
- **A** on `feat/engine`: Auto-AVSR setup (`engine/README.md`), implement `engine.transcribe()`.
- **B** on `feat/eval`: **merge `record.py` first**, then `wer.py` and `correct.py`.
- **C** on `feat/frontend`: webcam, Start/Stop recording, chat view, speech output, Listen — against the mock.

### Handoff 1 — record data
After `record.py` is merged, **all 3** record the 30 sentences:
`python eval/record.py --speaker <name>`.
Clips + `transcripts.csv` go to the **shared Drive**, never git (`data/` and `*.mp4` are gitignored).

### Handoff 2 — first numbers
After `transcribe()` is merged, B runs `python eval/wer.py` for the **raw WER** (per speaker + overall).

## Phase 2 — real pipeline
- **A** on `feat/backend`: wire the real endpoint in `backend/main.py` (ffmpeg → `transcribe` → `correct`).
- **B**: measure raw vs corrected WER (`python eval/wer.py --corrected`).
- **C**: switch from the mock to the real backend (same URL, run `backend/main.py` instead of `mock_main.py`).

### Handoff 3 — end-to-end
Full end-to-end test together: webcam → backend → corrected text → speech, plus Listen.

## Phase 3 — experiments
Experiment branches are **created later, from `main`, when the work actually starts** (e.g. `exp/<name>`).
They don't exist yet. Planned ideas:
- Fine-tune Auto-AVSR on our clips.
- Detect speech start/stop automatically instead of a button.
- Approach 3: frozen Auto-AVSR front end + our BiLSTM + self-attention + CTC head, trained on GRID + our clips.
- Polish: UI, error handling, demo prep.

The old prototype is kept at tag `v1-prototype` (and in `legacy/`).

## Rules
1. `main` must always run (mock backend + frontend build).
2. Merge only via PR with **one review**.
3. `git pull` main (and merge it into your branch) before opening a PR.
4. Keep PRs small and focused.
5. Announce any change to `docs/api.md`.
6. Never commit data, clips, model weights, or `.env`.

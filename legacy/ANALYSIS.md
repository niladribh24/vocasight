# VocaSight Prototype: Technical Analysis

*How the current prototype works, how accurate it is, why it fails, and what it takes to scale to 15–20 phrases.*

Date: 2026-11-28 · Scope: commit `0bb2ab8` ("prototype")

> **Where the numbers come from.** This checkout has no `data/`, `checkpoints/` or `results/` folders, and this machine has no PyTorch or MediaPipe environment (the system Python is 3.14, which MediaPipe does not support). So no model was re-run for this analysis. All accuracy figures below are the ones recorded in `README.md`. I added the 95% confidence intervals (Wilson) and chance-corrected scores myself, from the clip counts the code implies. Every root-cause claim points to the specific line of code it comes from.

---

## 1. Executive summary

| Question | Short answer |
|---|---|
| **What is actually running?** | A **frozen ImageNet ResNet-18** with a small BiLSTM trained on top of it (`train.py --demo-miracl` / `--demo`). The real pipeline (Stage A: end-to-end training on MIRACL-VC1; Stage B: fine-tuning on our own phrases) has **never been trained**. Only a 2-epoch `--quick` smoke-test checkpoint exists. |
| **Accuracy on new speakers** | 2 phrases: **55%** (chance 50%; the 95% CI of 42–67% **includes chance**). 3 phrases: **66.7%** (CI 57–76%). 4 phrases: **45.8%**. 10 phrases: **32%**. |
| **Accuracy on speakers it trained on** | 3 phrases: **98.3%**. 4 phrases: **88.7%**. The gap between these numbers and the new-speaker numbers is the main symptom: the model **memorises faces, not lip movements**. |
| **Main reason it fails** | The visual features were never trained to read lips. ImageNet features describe *what the mouth region looks like* (skin, lighting, identity), not *how the lips move*. Everything else on this list makes that worse. |
| **Why bad conditions break it** | No illumination normalisation, very light augmentation, a crop that zooms with lip width and jitters from frame to frame, and three different frame rates across training, recording and live use. |
| **Scaling to 15–20 phrases with the current approach** | Expect roughly **20–25% on new speakers**. The trend from 2 to 10 classes already shows this, so it is not usable. |
| **Scaling with the recommended changes** | Feasible. The changes: a lip-reading-pretrained front end (LRW), a stable crop, consistent FPS, our own multi-speaker recordings, and a "silence / unknown" class. A realistic target is **60–80% on new speakers for about 15 well-chosen phrases**, and higher for the people who recorded training data. This is an estimate. It has to be measured. |

---

## 2. How the prototype works today

```
Browser (React)                         Backend (FastAPI, CPU)
───────────────                         ──────────────────────────────────────────────
webcam 640x480 ─► canvas ─► JPEG q=0.7 ─► decode ─► MediaPipe FaceMesh (40 lip landmarks)
 ~15 fps, throttled:                       └─► square box = 1.6 × max(lip width, lip height)
 next frame only after                         └─► grayscale 88×88 crop  (per frame, no smoothing)
 the server replies                     push-to-talk: collect frames between Start/Stop
                                           └─► fill missing crops ─► trim still frames (motion heuristic)
                                           └─► resample to T = 24 frames (np.linspace, repeats/drops)
                                           └─► ResNet-18 (ImageNet, frozen) per frame → 512-d
                                           └─► [optional] subtract the clip's mean feature ("centering")
                                           └─► 2-layer BiLSTM(256) → mean over time → Linear
                                           └─► softmax → top-3; speak if conf ≥ 0.6; alarm if emergency
```

**Model loading order** (`src/infer.py:190`): `stageB_best.pt` → `stageA_best.pt` → `demo_miracl.pt` → `demo_best.pt` → random "demo mode". In practice only the two demo checkpoints exist, so one of those is what runs.

**Training paths that exist in code:**

| Path | CNN | Data | Status |
|---|---|---|---|
| Stage A (`train.py`) | fine-tuned end to end | MIRACL-VC1, 10 phrases, 10 speakers | **Never run fully.** About 10 min per epoch on CPU, 1.5–4 h total. Only `stageA_best_quick.pt` (2 epochs) exists. |
| Stage B (`train.py --finetune`) | fine-tuned after Stage A | own recordings, 10 assistive phrases | **Never run** (it needs Stage A and multi-speaker recordings). |
| `--demo-miracl` | **frozen ImageNet** | MIRACL-VC1, a subset of phrases | **This is what gets demoed.** |
| `--demo` | **frozen ImageNet** | one person's recordings, random 80/20 split | Used for the "Call for help / Yes / I need water" demo. |

---

## 3. Accuracy: what the numbers really say

### 3.1 Reported results with uncertainty

The test set has 3 unseen speakers (F09, F10, M07) × 10 reps = 30 clips per phrase. The "seen" set uses reps 9–10 of the 10 training speakers, which gives 20 clips per phrase.

| Model | Classes | Test acc (unseen) | n | 95% CI | Chance | Chance-corrected¹ | Seen-speaker acc |
|---|---|---|---|---|---|---|---|
| `demo_miracl.pt` (**currently auto-loaded**) | 2 | **0.550** | 60 | 0.43 – 0.67 | 0.50 | 0.10 | – |
| `demo_miracl_3c_centered.pt` (best) | 3 | **0.667** | 90 | 0.57 – 0.76 | 0.33 | 0.50 | **0.983** |
| `demo_miracl_4phrases.pt` | 4 | 0.458 | 120 | 0.37 – 0.55 | 0.25 | 0.28 | 0.887 |
| same, through live WebSocket | 4 | 0.462 | 119 | 0.38 – 0.55 | 0.25 | 0.28 | – |
| `demo_miracl_all10.pt` | 10 | 0.320 | 300 | 0.27 – 0.38 | 0.10 | 0.24 | – |

¹ (acc − chance) / (1 − chance): the share of the distance from chance to perfect that the model actually covers.

### 3.2 What this means

1. **The model loaded by default is statistically indistinguishable from a coin flip.** With 2 phrases, 55% on 60 clips has a CI that contains 50%. The README says `demo_miracl.pt` is the 2-phrase model. If that file is still in place on demo day, the system is effectively guessing on new people.
2. **The Evaluation tab shows a different model from the one running.** `results/metrics.json` comes from the 3-phrase centered model, while the backend loads `demo_miracl.pt` (2 phrases). For the final submission this needs to match, because an examiner comparing the two tabs will notice.
3. **The overfitting to speakers is severe.** With 3 classes the model scores 98.3% on seen speakers and 66.7% on unseen ones, a gap of 32 points. With 4 classes the gap is 43 points. The model learns "speaker X's mouth looks like this when saying phrase Y", not the motion of phrase Y.
4. **The best number is optimistically biased.** At least 4 different class subsets were tried and the best one is reported. The test speakers were therefore used, indirectly, to choose the vocabulary. The honest headline is the **10-class number (32%)** or a pre-registered subset.
5. **Confidence is poorly calibrated.** With 4 classes, predictions with confidence ≥ 0.6 are right only 52.7% of the time. The 0.6 threshold does not separate right answers from wrong ones. It just silences about 24% of outputs.
6. **Validation is tiny.** Early stopping and the "best epoch" are chosen on 2 speakers, which is 40 clips per class at most. Picking the best of 20 epochs on such a small set adds more optimistic bias.
7. **The own-recordings demo (`--demo`) has no meaningful accuracy number.** Its validation set is a random 20% of *one person's* clips from *one session*, so the validation clips are near-duplicates of training clips. It says nothing about another person, another day, or other lighting.

---

## 4. Why it fails: root causes, by impact

### 4.1 Critical (these explain most of the failure)

**C1. The visual front end has never learned to read lips.**
`train.py:89–96` freezes an ImageNet ResNet-18, and its features are cached and never updated. ImageNet features are tuned to recognise objects and textures. On an 88×88 grayscale mouth crop they mostly encode skin tone, facial hair, teeth visibility, lighting and identity. The fine changes in lip shape between visemes are a small signal inside a 512-d vector dominated by appearance. Two pieces of evidence:
- `--center-features` (subtracting each clip's mean feature) is the single biggest improvement in the README, from about 0.46 to 0.67. It helps because it removes *who* the speaker is from the features.
- Seen-speaker accuracy is far higher than unseen-speaker accuracy (§3.2).

Every serious lip-reading system uses a front end trained on lip-reading data, normally a **3D convolution over time (e.g. 5×7×7) followed by a ResNet-18 trunk**, pretrained on LRW (500 words, about 1,000 speakers). This project has neither the temporal 3D conv nor the lip-reading pretraining. Per-frame 2D features have no notion of motion between frames, so the BiLSTM must infer motion from differences between appearance vectors, which is a much harder job.

**C2. Far too little speaker diversity.**
MIRACL-VC1 gives **10 training speakers** with 8 reps each, which is **80 training clips per phrase**. Lip reading across speakers needs dozens to hundreds of speakers, because mouth shape, speaking style, teeth, facial hair and skin vary so much. With 10 speakers the model can only interpolate between 10 faces. The 3 augmented copies per clip (`DEMO_AUG_COPIES = 3`) add no new speakers, only small shifts of the same speakers.

**C3. Training domain ≠ live domain.**
| Property | MIRACL-VC1 (training) | Live demo |
|---|---|---|
| Speech | spoken aloud, lab conditions | **silently mouthed**: smaller, faster, less articulated movements |
| Capture | controlled lighting, fixed distance, frontal, about 15 fps | arbitrary room lighting, variable distance and angle, webcam auto-exposure |
| Frame rate | about 15 fps, median 12 frames per clip | about 15 fps **at best**. The browser sends the next frame only after the server answers (`LiveView.jsx:92`), so any delay lowers the effective fps. |
| Image | clean frames from disk | 640×480 JPEG at quality 0.7, then re-encoded |

The model has never seen silent mouthing, a different camera, or a different room.

**C4. Closed-set classifier with no "silence / unknown" class.**
The softmax must pick one of the N phrases for *any* input: a still mouth, a yawn, talking to someone, or a phrase outside the vocabulary. In **sliding-window mode** (`backend/main.py:200–204`) this means predictions run continuously on idle mouths, and with 2–3 classes the softmax often goes above 0.6, so the system **speaks random phrases and can trigger the emergency alarm** while nobody is saying anything. For an assistive or emergency product this is the most dangerous failure.

### 4.2 Major (these explain "struggles in bad conditions")

**M1. The mouth crop rescales with lip width on every frame.**
`preprocess.py:69–70`: `side = max(lip_w, lip_h) × 1.6`, recomputed for every frame. Spreading ("ee", "cheese") versus rounding ("oo", "you", "who") is one of the strongest visual cues in lip reading, and it is mostly a change in **lip width**. Because the box grows and shrinks with lip width, the crop **zooms to cancel that change**, so a spread mouth and a rounded mouth come out at similar widths. The crop should be sized from a **stable face measure** (e.g. distance between the eyes, or nose-to-chin), fixed or smoothed over the clip.

**M2. No temporal smoothing and no rotation alignment.**
The box centre comes from raw per-frame landmarks. MediaPipe landmarks jitter by a few pixels from frame to frame, especially in low light, and every jitter looks like lip motion to the model. Head roll (tilt) is not corrected, so a slightly tilted head produces a rotated mouth the model has never seen. Standard practice is to fit a similarity transform to a reference face using stable landmarks (eyes, nose), smooth it over time, and then crop.

**M3. Three different frame rates across the pipeline.**
- MIRACL clips: about 12 frames at about 15 fps, stretched ×2 to 24 frames by **repeating frames** (`resample_clip`).
- `record.py`: records for 2 s at whatever rate the OpenCV loop reaches (often 20–30 fps, which varies with CPU load, MediaPipe and `imshow`). That gives about 40–60 frames, **subsampled** to 24, and **no still-frame trimming**, so the phrase may fill only 40–60% of the clip.
- Live push-to-talk: about 15 fps or less (throttled), **with** motion trimming, then resampled to 24.

So the same phrase spans a different number of model frames and moves at a different "speed per frame" in each path. The `--demo` model (trained on `record.py` clips) is tested live on clips processed differently from its training clips. Resampling to a fixed T also throws away **duration**, which is one of the cheapest cues for telling "No" from "I need the bathroom".

**M4. Illumination is not handled.**
- No histogram equalisation or CLAHE on the crops. Raw grayscale goes in.
- Augmentation (`dataset.py:239–258`) is only brightness ±0.1, contrast 0.8–1.2, a ±4 px shift and a horizontal flip. There is no gamma change, no side-lighting or shadow simulation, no blur, no noise, no JPEG artefacts, no scale or rotation changes, and no temporal augmentation (speed change, dropped frames, time masking).
- In the `--demo` models the augmentation is applied **once** and cached as 3 fixed copies, so the BiLSTM sees the same 4 versions of each clip in every epoch.

Dim or side-lit rooms, backlighting from a window, and webcam auto-exposure changes are therefore far outside what the model saw in training.

**M5. The still-frame trimmer is fragile.**
`infer.py:156–177` keeps the frames whose motion exceeds `0.35 × max(motion)`. A single spike sets the threshold too high: one landmark jump, a crop jump after the face is lost and found again (`fill_missing` repeats the last crop, and the next real frame then jumps), a head nod, or a light flicker. The trimmer then keeps only the frames around that spike and widens to 8, which cuts off most of the phrase. In bad conditions jitter is higher, so trimming gets worse exactly when it matters most.

**M6. The mouth may be too few pixels in live use.**
The crop is resized to 88×88 whatever its source size. If the user sits about 70–100 cm from a laptop webcam, the lip box may be only about 40–60 px wide, so the crop is **upscaled and blurry**. Nothing checks for or warns about this.

### 4.3 Moderate / correctness issues

| # | Issue | Where | Effect |
|---|---|---|---|
| m1 | **Mirror mismatch.** `record.py` flips every frame (`cv2.flip(frame, 1)`). The browser sends **unflipped** frames (CSS mirroring is only for display). | `record.py:332`, `LiveView.jsx:96` | Own recordings are mirrored relative to live input. Flip augmentation partly hides this, but the `--demo` model's clean training copy is always mirrored. |
| m2 | **Evaluation leaks for `--demo` models.** `evaluate.py` sends non-MIRACL stages to `own_splits()`, which draws a *different* random 80/20 split from the one `train_demo()` used. | `evaluate.py:76–83` vs `train.py:201–209` | Reported "accuracy" for `demo_best.pt` includes clips the model trained on. |
| m3 | **Stage B uses the validation speaker as the test speaker.** `own_splits` returns `test = val`, so the same speaker picks the best epoch and gives the final score. | `dataset.py:344` | Optimistic Stage B numbers. |
| m4 | **Mean pooling over time.** Many target phrases share prefixes ("Call for help" / "Call someone", "I need water" / "I need the bathroom", "I'm in pain" / "I'm cold"). Averaging all timesteps spreads the distinguishing part over the shared part. | `model.py:404` | More confusion between phrases with the same opening. Attention pooling or a final-state readout would help. |
| m5 | **Confidence is not calibrated.** Label smoothing 0.1 plus a tiny validation set, and no temperature scaling. | `train.py`, `infer.py` | The 0.6 threshold has no consistent meaning (52.7% precision at 4 classes). |
| m6 | **Sliding window is 1.6 s while training clips are about 0.8 s** of tightly cut speech. | `config.yaml: sliding_window_frames: 24` | Sliding-mode windows contain partial phrases and silence that never appeared in training. |
| m7 | **Environment fragility.** MediaPipe is pinned to `0.10.21` for the legacy `mp.solutions` API, the project needs Python 3.10–3.12, and this machine's default Python is 3.14 with no `.venv`. | `requirements.txt` | Risk that the submission cannot be run by an examiner. Add a pinned `requirements.lock` or a setup check. |

---

## 5. Vocabulary analysis: which phrases are hard to tell apart visually

Lip reading works on **visemes** (visible mouth shapes), not phonemes. Groups such as {p, b, m}, {f, v}, {t, d, n, s, z, k, g} and {sh, ch, j} look nearly identical. The current `own_phrases` have several visually confusable pairs:

| Pair | Why it's hard | Risk |
|---|---|---|
| Call for help ↔ Call someone | same opening "Call…", and both are **emergency** phrases | low (confusing two emergencies still raises the alarm) |
| I need water ↔ I need the bathroom | same "I need…" opening | medium |
| I'm in pain ↔ I'm cold | same "I'm…" opening, short endings | **high: an emergency phrase confused with a non-emergency one** |
| Yes ↔ No ↔ Stop | single syllables, about 4–8 frames of real motion, very little visual information | high |
| Stop (own) ↔ Stop navigation (MIRACL) | if the vocabularies are merged | medium |

**Implications for the 15–20 phrase set:**
- Prefer **multi-syllable phrases with distinct viseme sequences** and different lengths.
- Avoid single-syllable words, or give them a distinctive shape ("Yes please" rather than "Yes").
- Do not let an emergency phrase share a viseme-identical prefix with a non-emergency phrase.
- Report **emergency recall** (how many real emergencies were caught) and the **false-alarm rate** as separate headline metrics. For this application they matter more than plain accuracy.

---

## 6. Scaling to 15–20 phrases

### 6.1 With the current approach (frozen ImageNet + BiLSTM)

| Classes | Unseen-speaker acc | Chance |
|---|---|---|
| 2 | 0.55 | 0.50 |
| 3 | 0.67 (centered, best-of-several subsets) | 0.33 |
| 4 | 0.46 | 0.25 |
| 10 | 0.32 | 0.10 |
| **15–20 (extrapolated)** | **≈ 0.20 – 0.25** | 0.05 – 0.07 |

Chance-corrected skill stays around 0.25 from 4 to 10 classes. The model extracts a fixed, small amount of real signal, and adding classes divides that signal across more options. **No amount of training-loop tuning will fix this.** The limit is the front end and the data.

### 6.2 Data requirements

MIRACL-VC1 has only 10 phrases (plus 10 single words: *Begin, Choose, Connection, Navigation, Next, Previous, Start, Stop, Hello, Web*, which the preprocessor currently ignores). To reach 15–20 *assistive* phrases you **must record your own data**. Rough sizing:

| Goal | Speakers | Reps per phrase per speaker | Clips (20 phrases) | Recording time |
|---|---|---|---|---|
| Works for the people who recorded it | 3–5 | 15–20 | 900–2,000 | about 25–30 min per person |
| Reasonable on new people (with an LRW-pretrained front end) | **10–15** | 10 | 2,000–3,000 | about 20 min per person |
| Robust | 30+ | 10 | 6,000+ | (beyond a 1-week scope) |

Rules for the recording sessions:
- Record each person in **at least 2 lighting setups** (bright and front-lit; dim or side-lit) and at 2 distances.
- Record **silent mouthing**, not speech, because that is the live condition.
- Record a **"silence / idle / other"** class: still mouth, random talking, yawning, smiling. Aim for 2–3× the clips of a single phrase.
- Split **by speaker**: hold out 2–3 people who are never trained on. Use a separate validation speaker for early stopping.

### 6.3 Model changes, in order of payoff

1. **Replace the front end with a lip-reading-pretrained one.** The LRW-pretrained 3D-conv + ResNet-18 visual front end from the "Lipreading using Temporal Convolutional Networks" line of work (Martinez et al., public weights) is a good choice. It takes **88×88 grayscale mouth crops**, the same size this project already uses. Those models reach about 85–90% top-1 on LRW's 500 words, so their features already separate visemes across about 1,000 speakers. Fine-tune it on your data. *Their preprocessing differs (alignment to a mean face, 96×96 crop then 88×88 centre crop, their own mean/std, 25 fps), so match their pipeline rather than ours. Check their README and licence: research use only, which is fine for a course project.*
2. **Fix the crop** (M1, M2): size it from a stable face measure, align with a similarity transform, and smooth over time.
3. **Fix the frame rate** (M3): capture at a fixed rate everywhere (25 fps if you adopt the LRW model), timestamp the frames, and resample by **time**, not by frame count. Use the same trimming at record time and at inference time, or none at all.
4. **Add the "silence / unknown" class** and use it as a gate before any speech or alarm output.
5. **Stronger augmentation, sampled fresh every epoch:** gamma, CLAHE on/off, blur, noise, JPEG quality, small rotation and scale, speed change (0.8–1.2×), and time masking.
6. **Temporal head:** a TCN or keep the BiLSTM, but replace mean pooling with attention pooling. Optionally feed the true clip length or duration as an extra input.
7. **Calibration:** temperature-scale on the validation speakers, then choose the confidence threshold for a target precision, e.g. "when we speak, we are right ≥ 90% of the time".
8. **Optional quick win:** **per-user enrolment.** The user records 3–5 examples of each phrase and you fine-tune only the head (seconds on CPU). Seen-speaker accuracy is already 89–98% even with the weak front end, so personalising for the end user is the cheapest large gain, and it suits an assistive device used by a single person.

### 6.4 Compute

- Fine-tuning an LRW-pretrained ResNet-18 on 2–3k clips of 24–29 frames is fine on a **free Colab/Kaggle GPU**: minutes per epoch. On this laptop's CPU, a full Stage A epoch already takes about 10 min for 1,000 clips, so CPU-only end-to-end training will take too long for a 1-week deadline.
- Inference stays fine on CPU: one ResNet-18 pass over 24–29 frames takes well under a second.

---

## 7. Suggested plan for the 1-week deadline

| Day | Work | Output |
|---|---|---|
| 1 | Freeze the 15–20 phrase list using §5. Add the `silence/other` class. Fix the crop (stable scale, smoothing, alignment), the fixed-fps capture, and the mirroring. Make `record.py` and the live path share the same frame-sampling code. | Pipeline ready to record |
| 1–3 | Record 8–15 people, 2 lighting setups, 10 reps per phrase, plus idle clips. | about 2–3k clips |
| 2–3 | Integrate the LRW-pretrained front end. Verify on MIRACL-VC1 (all 10 phrases, unseen speakers) that it clearly beats 0.32. | Front-end baseline |
| 4–5 | Fine-tune on own data plus MIRACL (phrases + words) on a GPU. Use a speaker split with separate val and test speakers. Calibrate. | `stageB_best.pt` |
| 5 | Optional per-user enrolment mode (head-only fine-tune from the UI). | Personalised mode |
| 6 | Evaluate: unseen-speaker accuracy with CI, the confusion matrix, emergency recall, false alarms per minute of idle video, and accuracy by lighting condition. Regenerate `metrics.json` **from the deployed checkpoint**. | Honest results |
| 7 | Write-up, fix the environment (`requirements.lock`, Python version check), demo rehearsal. | Submission |

---

## 8. Metrics to report in the final submission

- **Unseen-speaker accuracy with 95% CI**, plus the **seen-speaker accuracy** next to it (the gap shows how well it generalises).
- **Confusion matrix**, with an emergency/non-emergency grouping.
- **Emergency recall** and **emergency false-alarm rate**.
- **False activations per minute** on idle video (sliding mode).
- **Selective accuracy**: accuracy at the speaking threshold, plus the fraction of utterances that get rejected.
- **Accuracy by condition**: good light / dim / side light, near / far.
- **Latency**: from Stop to spoken output.
- A **baseline row** comparing the current frozen-ImageNet model on the same test set, to show the improvement.

---

## Appendix A: File-by-file findings

| File | Notes |
|---|---|
| `src/preprocess.py` | Crop scale tied to lip width (M1). No smoothing or alignment (M2). No CLAHE (M4). `resample_clip` drops duration (M3). Ignores MIRACL's 10 *word* classes. |
| `src/dataset.py` | Light augmentation (M4). `own_splits` uses test = val (m3). The speaker split is sound. |
| `src/model.py` | Per-frame 2D CNN with no temporal front end (C1). Mean pooling (m4). Normalisation inside the model is good design. |
| `src/train.py` | Demo paths freeze ImageNet (C1). Augmentation cached as 3 fixed copies (M4). Model selection on 2 val speakers. Stage A/B logic looks right but was never run. |
| `src/evaluate.py` | Reports CI-less point estimates. Leakage for `--demo` checkpoints (m2). Does not report emergency metrics. |
| `src/infer.py` | Fragile motion trimming (M5). No silence/unknown gating (C4). Random "demo mode" fallback could hide a missing checkpoint during a demo, though the UI does show a banner. |
| `src/record.py` | Mirrors frames (m1). Frame rate not controlled (M3). No trimming. Fixed 2 s window. |
| `backend/main.py` | Sliding mode can speak and raise alarms on idle mouths (C4). One MediaPipe instance per client is good. |
| `frontend/src/LiveView.jsx` | Frame throttling makes the effective fps vary (M3/C3). JPEG quality 0.7. The test-clip replay through the live pipeline is a good end-to-end check and worth keeping. |
| `configs/config.yaml` | `own_phrases` contains confusable pairs (§5). 24-frame sliding window is too long (m6). |

## Appendix B: What is already good (keep it)

- The **same `MouthCropper`** is used for training, recording and live inference.
- **Speaker-independent splits** with a separate seen-speaker comparison. This is the right way to evaluate.
- **Normalisation inside `forward()`**, so training and inference cannot drift apart.
- The **test-clip replay through the real WebSocket path**, a true end-to-end check.
- A clean config-driven vocabulary, push-to-talk UX, an emergency banner, TTS with a browser fallback.

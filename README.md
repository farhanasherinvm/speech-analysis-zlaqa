# Speech Analysis: Pause & Repetition Detection

A Python pipeline that analyses a speech audio file and detects:
- **Pause Segments** — silent regions with start/end timestamps
- **Repetition Patterns** — stuttered speech like "ba-ba-ball" or "I-I-I want"

---

## Project Structure

```
speech_analysis/
├── analyzer.py              # Main entry point / CLI
├── generate_test_audio.py   # Synthetic test audio generator
├── requirements.txt
├── src/
│   ├── preprocessor.py      # Load, resample, normalise, denoise
│   ├── feature_extractor.py # RMS energy, MFCCs, Mel spectrogram
│   ├── pause_detector.py    # Silence / pause detection
│   ├── repetition_detector.py # Stutter / repetition detection
│   └── visualizer.py        # Analysis plot generator
├── tests/
│   └── test_pipeline.py     # 22 unit + integration tests
├── audio_samples/           # Test WAV files
└── outputs/                 # JSON results + PNG plots (auto-created)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate sample test audio (or use your own .wav)
python generate_test_audio.py

# 3. Run the full pipeline
python analyzer.py audio_samples/sample_stuttered.wav

# 4. Run with custom settings
python analyzer.py audio_samples/sample_stuttered.wav \
    --similarity-threshold 0.85 \
    --min-pause 0.20

# 5. Run tests
python -m pytest tests/test_pipeline.py -v
```

---

## Expected Output

```
══════════════════════════════════════════════════════
  Speech Analysis Pipeline
  File : audio_samples/sample_stuttered.wav
══════════════════════════════════════════════════════

── Stage 1/3 : Preprocessing ──
── Stage 2/3 : Pause Detection ──
── Stage 3/3 : Repetition Detection ──

==================================================
PAUSE DETECTION RESULTS
==================================================
Total audio duration : 7.10s
Number of pauses     : 4
Total pause duration : 1.700s
Speech ratio         : 76.1%

Pause Segments:
    1. [0.50s – 0.90s] (0.400s)
    2. [1.65s – 2.05s] (0.400s)
    3. [3.49s – 3.99s] (0.500s)
    4. [6.20s – 6.60s] (0.400s)
==================================================

==================================================
REPETITION DETECTION RESULTS
==================================================
Total repetition events detected: 2

    1. [2.05s – 2.79s] syllable-level repetition × 3 (sim=0.981)
    2. [3.99s – 4.97s] word-level repetition × 3 (sim=0.974)
==================================================
```

Outputs saved to `outputs/`:
- `<name>_results.json` — structured detection data
- `<name>_analysis.png` — 3-panel waveform / RMS / spectrogram plot

---

## Approach & Design

### Stage 1 — Audio Preprocessing

| Step | Purpose |
|------|---------|
| Load & resample | Standardises all audio to **16 000 Hz** mono using `librosa.load` |
| Peak normalisation | Scales amplitude to `[-1, 1]` — makes thresholds dataset-agnostic |
| Spectral noise reduction | Uses `noisereduce` with first 0.5 s as the noise profile to reduce stationary background noise by ~75 % |

### Stage 2 — Feature Extraction

**RMS Energy** — Root Mean Square energy per 10 ms frame captures the loudness of each moment. Low RMS = silence candidate.

**MFCCs** — 13 Mel-Frequency Cepstral Coefficients represent the *spectral shape* of speech the way the human auditory system perceives it. Delta (velocity) and delta-delta (acceleration) features are appended to capture temporal dynamics, giving a 39-dimensional descriptor per frame.

**Log-Mel Spectrogram** — Used for visualisation. Shows energy distribution across frequency bands over time.

### Stage 3 — Pause Detection

**Algorithm:**

1. Compute per-frame RMS energy (frame = 32 ms, hop = 10 ms).
2. Derive an **adaptive threshold** from the 15th percentile of all non-zero RMS values — this self-calibrates to the recording's noise floor instead of relying on a hand-tuned constant.
3. Label frames as `silent` (RMS < threshold) or `speech`.
4. Group consecutive silent frames into candidate pause segments.
5. **Filter** out pauses shorter than `min_pause_duration` (default 150 ms) to ignore breath noise and micro-gaps.
6. **Merge** adjacent pauses separated by very short speech bursts (< 50 ms) to avoid fragmenting one natural pause into many.

### Stage 4 — Repetition Detection

**Algorithm:**

1. Slide a window across the audio at two scales:
   - **Syllable level** — 120 ms window (typical syllable duration)
   - **Word level** — 350 ms window (short word duration)
   Both use 50 % overlap for temporal resolution.
2. For each window, compute a single **mean MFCC vector** (39-dim) — a compact "fingerprint" of that sound.
3. Compute **cosine similarity** between each window and its immediate predecessor.
4. Flag windows where similarity ≥ `similarity_threshold` (default 0.82).
5. Group consecutive flagged windows → one repetition event.
6. **Filter** events with fewer than `min_repetitions` consecutive similar windows.
7. Merge overlapping syllable- and word-level events, keeping the coarser (word-level) label.

**Why cosine similarity + MFCCs?**  
Cosine similarity is direction-sensitive (ignores amplitude), making it robust to loudness variation across repetitions. MFCCs capture the phonetic quality (vowel/consonant identity) better than raw waveform or simple energy.

---

## Configuration

All parameters are tunable via CLI flags or the `analyze()` function:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--energy-threshold` | adaptive | Manual RMS threshold for pause detection |
| `--min-pause` | 0.15 s | Ignore pauses shorter than this |
| `--similarity-threshold` | 0.82 | MFCC cosine similarity cutoff |
| `--min-repetitions` | 2 | Min consecutive similar windows |
| `--no-noise-reduction` | off | Skip spectral denoising |
| `--output-dir` | outputs/ | Directory for results |

---

## Suggested Datasets

- [UCLASS Stuttered Speech Clips](https://www.kaggle.com/datasets/vudominhgiang/uclass-stuttered-speech-clips-sep-28kformat) — real stuttered speech for repetition testing
- [LibriSpeech](https://www.kaggle.com/datasets/yasiashpot/librispeech) — clean speech for pause detection baseline

---

## Challenges & Limitations

**Threshold sensitivity** — The adaptive threshold works well for typical recordings but may over- or under-detect on very quiet recordings or those with strong background music. The `--energy-threshold` flag allows manual override.

**Synthetic vs. real speech** — Pure sine-wave test audio has highly regular MFCCs, making almost everything look "similar." Real stuttered speech from UCLASS yields more meaningful discrimination because formants vary naturally across repetitions.

**Segmentation without ASR** — Without a speech recogniser we cannot label *what* words are repeated — only *that* a repetition occurred and roughly *when*. Integrating a lightweight ASR (e.g. Whisper) would allow exact word-level labelling.

**Noise robustness** — The spectral denoising assumes the first 0.5 s contains a stable noise sample. In noisy field recordings this assumption may not hold. A VAD (Voice Activity Detector) pre-pass would improve robustness.

---

## Requirements

```
librosa>=0.10
scipy>=1.11
numpy>=1.24
soundfile>=0.12
noisereduce>=3.0
matplotlib>=3.7
pytest>=7.0
```

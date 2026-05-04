"""
Repetition Detection Module
Detects stuttered speech patterns (syllable & word-level repetitions)
by comparing consecutive audio segments using MFCC cosine similarity.
"""

from __future__ import annotations
import numpy as np
import librosa
from dataclasses import dataclass, field
from typing import List
from scipy.spatial.distance import cosine

from feature_extractor import (
    extract_mfcc,
    frames_to_time,
    HOP_LENGTH,
)


# ── Tunable parameters ──────────────────────────────────────────────────────────
# Window sizes for the two granularity levels
SYLLABLE_WINDOW_SEC  = 0.12   # ~120 ms — typical syllable duration
WORD_WINDOW_SEC      = 0.35   # ~350 ms — short word duration
OVERLAP_RATIO        = 0.5    # 50 % overlap between consecutive windows
SIMILARITY_THRESHOLD = 0.82   # Cosine similarity above this → repetition hit
MIN_REPETITIONS      = 2      # Need at least this many consecutive similar windows


@dataclass
class RepetitionSegment:
    start: float          # seconds — start of the repeated pattern
    end: float            # seconds — end of the repeated pattern
    repeat_count: int     # number of times the unit repeated
    level: str            # 'syllable' or 'word'
    similarity: float     # average cosine similarity across the repeating windows

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    def __repr__(self):
        return (f"[{self.start:.2f}s – {self.end:.2f}s] "
                f"{self.level}-level repetition × {self.repeat_count} "
                f"(sim={self.similarity:.3f})")


@dataclass
class RepetitionDetectionResult:
    segments: List[RepetitionSegment] = field(default_factory=list)

    @property
    def total_count(self) -> int:
        return len(self.segments)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "REPETITION DETECTION RESULTS",
            "=" * 50,
            f"Total repetition events detected: {self.total_count}",
            "",
        ]
        if self.segments:
            for i, seg in enumerate(self.segments, 1):
                lines.append(f"  {i:3d}. {seg}")
        else:
            lines.append("  (none detected)")
        lines.append("=" * 50)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "total_repetitions": self.total_count,
            "segments": [
                {
                    "start": s.start,
                    "end": s.end,
                    "duration": s.duration,
                    "repeat_count": s.repeat_count,
                    "level": s.level,
                    "similarity": round(s.similarity, 4),
                }
                for s in self.segments
            ],
        }


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _mfcc_vector(audio_segment: np.ndarray, sr: int) -> np.ndarray:
    """
    Compute a single mean MFCC vector for a short audio segment.

    Taking the mean across frames collapses the 2-D MFCC matrix into
    a compact 1-D descriptor that represents the spectral "shape" of
    the segment — similar to how our ear identifies phonemes.
    """
    if len(audio_segment) < 512:
        # Pad very short segments to avoid librosa errors
        audio_segment = np.pad(audio_segment, (0, 512 - len(audio_segment)))
    mfcc = extract_mfcc(audio_segment, sr)
    return np.mean(mfcc, axis=1)   # shape: (3*n_mfcc,)


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Return cosine similarity in [0, 1] between two vectors."""
    if np.all(vec_a == 0) or np.all(vec_b == 0):
        return 0.0
    return float(1.0 - cosine(vec_a, vec_b))


def _sliding_window_mfccs(audio: np.ndarray, sr: int,
                            window_sec: float,
                            overlap: float) -> list[tuple[float, float, np.ndarray]]:
    """
    Slide a window across the audio and compute an MFCC vector per window.

    Returns list of (start_sec, end_sec, mfcc_vector).
    """
    win_samples  = int(window_sec * sr)
    hop_samples  = int(win_samples * (1 - overlap))
    results      = []

    for start in range(0, len(audio) - win_samples + 1, hop_samples):
        end     = start + win_samples
        segment = audio[start:end]
        vec     = _mfcc_vector(segment, sr)
        results.append((start / sr, end / sr, vec))

    return results


def _group_consecutive_hits(hits: list[int],
                             windows: list[tuple[float, float, np.ndarray]],
                             similarities: list[float],
                             min_repeats: int) -> list[tuple[int, int, float]]:
    """
    Merge consecutive similar-window indices into repetition events.

    Returns list of (first_hit_idx, last_hit_idx, mean_similarity).
    """
    if not hits:
        return []

    groups: list[tuple[int, int, float]] = []
    group_start = hits[0]
    group_end   = hits[0]
    group_sims  = [similarities[hits[0]]]

    for idx in hits[1:]:
        if idx == group_end + 1:
            group_end = idx
            group_sims.append(similarities[idx])
        else:
            if (group_end - group_start + 1) >= min_repeats:
                groups.append((group_start, group_end, float(np.mean(group_sims))))
            group_start = idx
            group_end   = idx
            group_sims  = [similarities[idx]]

    if (group_end - group_start + 1) >= min_repeats:
        groups.append((group_start, group_end, float(np.mean(group_sims))))

    return groups


# ── Core detection ───────────────────────────────────────────────────────────────

def _detect_at_scale(audio: np.ndarray, sr: int,
                      window_sec: float, level: str,
                      similarity_threshold: float,
                      min_repetitions: int) -> list[RepetitionSegment]:
    """
    Detect repetitions at a given time scale (syllable or word).

    Algorithm
    ---------
    1. Slide a window across the audio and compute per-window MFCC vectors.
    2. Compare each window with its immediate predecessor using cosine similarity.
    3. Flag windows whose similarity exceeds `similarity_threshold`.
    4. Group consecutive flagged windows → one repetition event.
    5. Filter events that contain fewer than `min_repetitions` windows.
    """
    windows = _sliding_window_mfccs(audio, sr, window_sec, OVERLAP_RATIO)
    if len(windows) < 2:
        return []

    similarities: list[float] = [0.0]  # index 0 has no predecessor
    for i in range(1, len(windows)):
        sim = _cosine_similarity(windows[i - 1][2], windows[i][2])
        similarities.append(sim)

    # Windows whose similarity to the previous window exceeds threshold
    hit_indices = [i for i, s in enumerate(similarities)
                   if s >= similarity_threshold]

    groups = _group_consecutive_hits(hit_indices, windows, similarities, min_repetitions)

    segments: list[RepetitionSegment] = []
    for g_start, g_end, mean_sim in groups:
        start_t      = windows[g_start][0]
        end_t        = windows[g_end][1]
        repeat_count = g_end - g_start + 2   # +2 because N similar pairs = N+1 repeats
        segments.append(RepetitionSegment(
            start        = round(start_t, 3),
            end          = round(end_t, 3),
            repeat_count = repeat_count,
            level        = level,
            similarity   = round(mean_sim, 4),
        ))

    return segments


def _merge_overlapping(segments: list[RepetitionSegment]) -> list[RepetitionSegment]:
    """
    If a syllable-level and word-level event overlap substantially,
    keep only the word-level one (coarser is more interpretable).
    """
    if not segments:
        return segments

    segments = sorted(segments, key=lambda s: s.start)
    merged: list[RepetitionSegment] = []

    for seg in segments:
        if merged and seg.start < merged[-1].end - 0.05:
            # Overlap: prefer word-level over syllable-level
            if seg.level == 'word' or merged[-1].level == 'syllable':
                merged[-1] = seg
        else:
            merged.append(seg)

    return merged


def detect_repetitions(
    audio: np.ndarray,
    sr: int,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    min_repetitions: int        = MIN_REPETITIONS,
) -> RepetitionDetectionResult:
    """
    Detect stuttered / repeated speech patterns at both syllable and word level.

    Parameters
    ----------
    audio                : Preprocessed audio array.
    sr                   : Sample rate.
    similarity_threshold : Cosine similarity cutoff for flagging a repetition.
    min_repetitions      : Minimum consecutive similar windows to form an event.

    Returns
    -------
    RepetitionDetectionResult with all detected events.
    """
    print(f"[RepetitionDetector] Running syllable-level scan (window={SYLLABLE_WINDOW_SEC}s)…")
    syllable_segs = _detect_at_scale(
        audio, sr,
        window_sec          = SYLLABLE_WINDOW_SEC,
        level               = "syllable",
        similarity_threshold= similarity_threshold,
        min_repetitions     = min_repetitions,
    )

    print(f"[RepetitionDetector] Running word-level scan (window={WORD_WINDOW_SEC}s)…")
    word_segs = _detect_at_scale(
        audio, sr,
        window_sec          = WORD_WINDOW_SEC,
        level               = "word",
        similarity_threshold= similarity_threshold,
        min_repetitions     = min_repetitions,
    )

    all_segs = sorted(syllable_segs + word_segs, key=lambda s: s.start)
    final    = _merge_overlapping(all_segs)

    print(f"[RepetitionDetector] Syllable hits: {len(syllable_segs)} | "
          f"Word hits: {len(word_segs)} | After merge: {len(final)}")

    return RepetitionDetectionResult(segments=final)

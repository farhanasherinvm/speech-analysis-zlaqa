"""
Pause Detection Module
Identifies silent regions in speech using RMS energy thresholding.
"""

from __future__ import annotations
import numpy as np
import librosa
from dataclasses import dataclass, field
from typing import List

from feature_extractor import (
    extract_rms_energy,
    frames_to_time,
    HOP_LENGTH,
)


# ── Default tunable parameters ─────────────────────────────────────────────────
DEFAULT_ENERGY_THRESHOLD = 0.02   # RMS below this → silent frame
DEFAULT_MIN_PAUSE_DURATION = 0.15  # Ignore pauses shorter than 150 ms
DEFAULT_MIN_SPEECH_DURATION = 0.05 # Min gap between pauses (merge if shorter)


@dataclass
class PauseSegment:
    start: float   # seconds
    end: float     # seconds

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)

    def __repr__(self):
        return f"[{self.start:.2f}s – {self.end:.2f}s] ({self.duration:.3f}s)"


@dataclass
class PauseDetectionResult:
    pauses: List[PauseSegment] = field(default_factory=list)
    total_audio_duration: float = 0.0

    @property
    def total_pause_duration(self) -> float:
        return round(sum(p.duration for p in self.pauses), 3)

    @property
    def speech_ratio(self) -> float:
        if self.total_audio_duration == 0:
            return 0.0
        return round(1 - self.total_pause_duration / self.total_audio_duration, 3)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "PAUSE DETECTION RESULTS",
            "=" * 50,
            f"Total audio duration : {self.total_audio_duration:.2f}s",
            f"Number of pauses     : {len(self.pauses)}",
            f"Total pause duration : {self.total_pause_duration:.3f}s",
            f"Speech ratio         : {self.speech_ratio * 100:.1f}%",
            "",
            "Pause Segments:",
        ]
        if self.pauses:
            for i, p in enumerate(self.pauses, 1):
                lines.append(f"  {i:3d}. {p}")
        else:
            lines.append("  (none detected)")
        lines.append("=" * 50)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "total_audio_duration": self.total_audio_duration,
            "pause_count": len(self.pauses),
            "total_pause_duration": self.total_pause_duration,
            "speech_ratio": self.speech_ratio,
            "pauses": [
                {"start": p.start, "end": p.end, "duration": p.duration}
                for p in self.pauses
            ],
        }


# ── Core detection logic ────────────────────────────────────────────────────────

def _adaptive_threshold(rms: np.ndarray, percentile: float = 15) -> float:
    """
    Derive an adaptive energy threshold from the RMS distribution.

    Using a low percentile of the non-zero RMS values gives a threshold
    that naturally scales with the recording's noise floor, making the
    detector robust to different microphones and room conditions.
    """
    nonzero = rms[rms > 0]
    if len(nonzero) == 0:
        return DEFAULT_ENERGY_THRESHOLD
    return float(np.percentile(nonzero, percentile))


def detect_pauses(
    audio: np.ndarray,
    sr: int,
    energy_threshold: float | None = None,
    min_pause_duration: float = DEFAULT_MIN_PAUSE_DURATION,
    min_speech_duration: float = DEFAULT_MIN_SPEECH_DURATION,
    adaptive: bool = True,
) -> PauseDetectionResult:
    """
    Detect silent / pause regions in speech audio.

    Algorithm
    ---------
    1. Compute per-frame RMS energy.
    2. Label every frame as 'silent' (RMS < threshold) or 'speech'.
    3. Group consecutive silent frames into candidate pause segments.
    4. Filter: remove pauses shorter than `min_pause_duration`.
    5. Merge: collapse gaps between pauses that are shorter than
       `min_speech_duration` (avoids fragmenting one long pause into many).

    Parameters
    ----------
    audio               : Preprocessed, normalised audio array.
    sr                  : Sample rate.
    energy_threshold    : Manual RMS threshold; uses adaptive if None.
    min_pause_duration  : Minimum pause length to report (seconds).
    min_speech_duration : Minimum speech gap between reported pauses (seconds).
    adaptive            : If True, override `energy_threshold` with an
                          adaptive value derived from the signal.
    """
    rms = extract_rms_energy(audio)
    total_duration = len(audio) / sr

    # Determine threshold
    if adaptive:
        threshold = _adaptive_threshold(rms)
        print(f"[PauseDetector] Adaptive threshold: {threshold:.5f}")
    else:
        threshold = energy_threshold or DEFAULT_ENERGY_THRESHOLD
        print(f"[PauseDetector] Fixed threshold: {threshold:.5f}")

    # ── Step 1: Frame-level binary silence mask ──────────────────────────────
    silent_mask = rms < threshold   # True = silent frame

    # ── Step 2: Extract raw pause segments ───────────────────────────────────
    raw_pauses: list[PauseSegment] = []
    in_pause = False
    pause_start_frame = 0

    for i, is_silent in enumerate(silent_mask):
        if is_silent and not in_pause:
            in_pause = True
            pause_start_frame = i
        elif not is_silent and in_pause:
            in_pause = False
            start_t = frames_to_time(pause_start_frame, sr)
            end_t   = frames_to_time(i, sr)
            raw_pauses.append(PauseSegment(start=start_t, end=end_t))

    # Handle pause that runs to the end of the file
    if in_pause:
        start_t = frames_to_time(pause_start_frame, sr)
        raw_pauses.append(PauseSegment(start=start_t, end=total_duration))

    # ── Step 3: Filter by minimum pause duration ─────────────────────────────
    filtered = [p for p in raw_pauses if p.duration >= min_pause_duration]

    # ── Step 4: Merge pauses separated by very short speech bursts ───────────
    merged: list[PauseSegment] = []
    for p in filtered:
        if merged and (p.start - merged[-1].end) < min_speech_duration:
            # Extend the last pause instead of adding a new one
            merged[-1] = PauseSegment(start=merged[-1].start, end=p.end)
        else:
            merged.append(p)

    # Round timestamps to 3 decimal places for clean output
    final = [PauseSegment(start=round(p.start, 3), end=round(p.end, 3))
             for p in merged]

    print(f"[PauseDetector] Raw candidates: {len(raw_pauses)} | "
          f"After filtering: {len(filtered)} | After merging: {len(final)}")

    return PauseDetectionResult(pauses=final, total_audio_duration=round(total_duration, 3))

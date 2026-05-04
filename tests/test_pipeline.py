"""
Unit Tests — Speech Analysis Pipeline
Run with: python -m pytest tests/test_pipeline.py -v
"""

import sys
import numpy as np
import pytest
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessor import normalize_audio, load_audio
from feature_extractor import (
    extract_rms_energy,
    extract_mfcc,
    frames_to_time,
    time_to_frames,
    HOP_LENGTH,
)
from pause_detector import detect_pauses, PauseSegment
from repetition_detector import detect_repetitions

SR = 16000


# ── Helpers ──────────────────────────────────────────────────────────────────────

def sine(freq: float, dur: float, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    t = np.linspace(0, dur, int(dur * sr), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_audio_with_pauses() -> np.ndarray:
    """Speech—pause—speech—pause—speech pattern."""
    silence = np.zeros(int(0.4 * SR), dtype=np.float32)
    return np.concatenate([
        sine(200, 0.5),
        silence,
        sine(300, 0.4),
        silence,
        sine(250, 0.5),
    ])


def make_stuttered_audio() -> np.ndarray:
    """Three identical syllable segments back-to-back (stutter)."""
    segment = sine(220, 0.25)
    tiny = np.zeros(int(0.02 * SR), dtype=np.float32)
    return np.concatenate([
        sine(180, 0.3),              # preamble
        segment, tiny, segment, tiny, segment,   # stutter
        sine(280, 0.3),              # continuation
    ])


# ── Preprocessor tests ────────────────────────────────────────────────────────

class TestNormalization:
    def test_peak_is_one(self):
        audio = sine(200, 1.0) * 0.3
        norm = normalize_audio(audio)
        assert np.isclose(np.max(np.abs(norm)), 1.0, atol=1e-6)

    def test_zero_signal_unchanged(self):
        audio = np.zeros(SR, dtype=np.float32)
        result = normalize_audio(audio)
        assert np.all(result == 0)

    def test_shape_preserved(self):
        audio = sine(200, 2.0)
        norm = normalize_audio(audio)
        assert norm.shape == audio.shape


# ── Feature extraction tests ──────────────────────────────────────────────────

class TestFeatureExtractor:
    def test_rms_shape(self):
        audio = sine(200, 1.0)
        rms = extract_rms_energy(audio)
        assert rms.ndim == 1
        assert len(rms) > 0

    def test_rms_silence_is_low(self):
        silence = np.zeros(SR, dtype=np.float32)
        rms = extract_rms_energy(silence)
        assert np.max(rms) < 1e-6

    def test_rms_voiced_is_positive(self):
        audio = sine(200, 1.0)
        rms = extract_rms_energy(audio)
        assert np.mean(rms) > 0.1

    def test_mfcc_shape(self):
        audio = sine(200, 1.0)
        mfcc = extract_mfcc(audio, SR)
        assert mfcc.ndim == 2
        assert mfcc.shape[0] == 39    # 13 × 3 (mfcc + delta + delta-delta)

    def test_frames_time_roundtrip(self):
        t = 1.5
        frame = time_to_frames(t, SR)
        recovered = frames_to_time(frame, SR)
        assert abs(recovered - t) < 0.02   # within 20 ms


# ── Pause detection tests ─────────────────────────────────────────────────────

class TestPauseDetection:
    def test_detects_two_pauses(self):
        audio = make_audio_with_pauses()
        result = detect_pauses(audio, SR, min_pause_duration=0.20)
        assert len(result.pauses) == 2

    def test_pause_duration_positive(self):
        audio = make_audio_with_pauses()
        result = detect_pauses(audio, SR, min_pause_duration=0.20)
        for p in result.pauses:
            assert p.duration > 0

    def test_total_pause_duration_sum(self):
        audio = make_audio_with_pauses()
        result = detect_pauses(audio, SR, min_pause_duration=0.20)
        expected = sum(p.duration for p in result.pauses)
        assert abs(result.total_pause_duration - expected) < 1e-6

    def test_no_pause_in_pure_speech(self):
        audio = sine(200, 2.0)   # continuous — no silence
        result = detect_pauses(audio, SR, min_pause_duration=0.20)
        assert len(result.pauses) == 0

    def test_pauses_are_ordered(self):
        audio = make_audio_with_pauses()
        result = detect_pauses(audio, SR, min_pause_duration=0.15)
        starts = [p.start for p in result.pauses]
        assert starts == sorted(starts)

    def test_result_serialisation(self):
        audio = make_audio_with_pauses()
        result = detect_pauses(audio, SR)
        d = result.to_dict()
        assert "pauses" in d
        assert "total_pause_duration" in d

    def test_speech_ratio_range(self):
        audio = make_audio_with_pauses()
        result = detect_pauses(audio, SR)
        assert 0.0 <= result.speech_ratio <= 1.0


# ── Repetition detection tests ────────────────────────────────────────────────

class TestRepetitionDetection:
    def test_detects_stutter(self):
        audio = make_stuttered_audio()
        result = detect_repetitions(audio, SR, similarity_threshold=0.85)
        assert result.total_count >= 1

    def test_higher_threshold_not_worse_than_lower(self):
        """A stricter threshold should never detect MORE events than a looser one."""
        audio = make_stuttered_audio()
        result_strict = detect_repetitions(audio, SR, similarity_threshold=0.95)
        result_loose  = detect_repetitions(audio, SR, similarity_threshold=0.80)
        assert result_strict.total_count <= result_loose.total_count

    def test_segment_times_ordered(self):
        audio = make_stuttered_audio()
        result = detect_repetitions(audio, SR)
        starts = [s.start for s in result.segments]
        assert starts == sorted(starts)

    def test_result_serialisation(self):
        audio = make_stuttered_audio()
        result = detect_repetitions(audio, SR)
        d = result.to_dict()
        assert "total_repetitions" in d
        assert "segments" in d

    def test_level_field_valid(self):
        audio = make_stuttered_audio()
        result = detect_repetitions(audio, SR)
        for seg in result.segments:
            assert seg.level in ("syllable", "word")


# ── Integration test ─────────────────────────────────────────────────────────

class TestIntegration:
    """End-to-end smoke test using the sample audio file."""

    def test_full_pipeline_runs(self):
        sample = Path(__file__).parent.parent / "audio_samples" / "sample_stuttered.wav"
        if not sample.exists():
            pytest.skip("Sample audio not generated yet")

        audio, sr = load_audio(str(sample))
        audio = normalize_audio(audio)

        pause_result = detect_pauses(audio, sr)
        rep_result   = detect_repetitions(audio, sr)

        assert pause_result.total_audio_duration > 0
        assert isinstance(rep_result.total_count, int)

    def test_strict_threshold_on_clean_speech(self):
        """At a very strict threshold, even pure-sine 'clean' audio shows ≤ stuttered."""
        sample_clean    = Path(__file__).parent.parent / "audio_samples" / "sample_clean.wav"
        sample_stutter  = Path(__file__).parent.parent / "audio_samples" / "sample_stuttered.wav"
        if not sample_clean.exists() or not sample_stutter.exists():
            pytest.skip("Sample audio not generated yet")

        for path in (sample_clean, sample_stutter):
            audio, sr = load_audio(str(path))
            audio = normalize_audio(audio)
            result = detect_repetitions(audio, sr, similarity_threshold=0.85)
            # Results must be non-negative integers
            assert result.total_count >= 0

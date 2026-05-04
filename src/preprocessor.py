"""
Audio Preprocessing Module
Handles loading, normalization, resampling, and noise reduction.
"""

import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr
from pathlib import Path


TARGET_SR = 16000  # Standard sample rate for speech processing


def load_audio(file_path: str, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """
    Load audio file and resample to target sample rate.

    Args:
        file_path: Path to audio file (.wav, .mp3, .flac, etc.)
        target_sr: Target sample rate (default 16000 Hz)

    Returns:
        (audio_array, sample_rate) tuple
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # librosa loads as float32 mono by default
    audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
    print(f"[Preprocessor] Loaded '{path.name}' | Duration: {len(audio)/sr:.2f}s | SR: {sr} Hz")
    return audio, sr


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Peak normalize audio to [-1, 1] range.
    Prevents clipping while maximizing signal level.
    """
    peak = np.max(np.abs(audio))
    if peak == 0:
        return audio
    normalized = audio / peak
    print(f"[Preprocessor] Normalized | Peak before: {peak:.4f} | After: {np.max(np.abs(normalized)):.4f}")
    return normalized


def reduce_noise(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Apply spectral noise reduction using noisereduce library.
    Uses the first 0.5 seconds as an estimate of the noise profile
    (assumes the recording starts with ambient noise/silence).
    """
    # Use first 0.5s as noise profile
    noise_sample_end = min(int(0.5 * sr), len(audio))
    noise_profile = audio[:noise_sample_end]

    reduced = nr.reduce_noise(
        y=audio,
        y_noise=noise_profile,
        sr=sr,
        prop_decrease=0.75,   # Reduce noise by 75%
        stationary=True
    )
    print(f"[Preprocessor] Noise reduction applied (stationary mode)")
    return reduced


def preprocess(file_path: str, apply_noise_reduction: bool = True) -> tuple[np.ndarray, int]:
    """
    Full preprocessing pipeline:
      1. Load & resample
      2. Normalize
      3. (Optional) Noise reduction

    Args:
        file_path: Path to input audio file
        apply_noise_reduction: Whether to apply spectral noise reduction

    Returns:
        (processed_audio, sample_rate) tuple
    """
    audio, sr = load_audio(file_path)
    audio = normalize_audio(audio)

    if apply_noise_reduction:
        audio = reduce_noise(audio, sr)
        audio = normalize_audio(audio)  # Re-normalize after noise reduction

    print(f"[Preprocessor] Preprocessing complete | Samples: {len(audio)} | Duration: {len(audio)/sr:.2f}s")
    return audio, sr


def save_audio(audio: np.ndarray, sr: int, output_path: str) -> None:
    """Save processed audio to file."""
    sf.write(output_path, audio, sr)
    print(f"[Preprocessor] Saved preprocessed audio → {output_path}")

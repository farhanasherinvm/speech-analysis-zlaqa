"""
Feature Extraction Module
Extracts MFCCs, RMS energy, and spectrograms for downstream detection tasks.
"""

import numpy as np
import librosa


# ── Frame-level parameters ────────────────────────────────────────────────────
FRAME_LENGTH = 512     # ~32 ms at 16 kHz
HOP_LENGTH   = 160     # ~10 ms at 16 kHz  (controls temporal resolution)
N_MFCC       = 13      # Number of MFCC coefficients
N_MELS       = 40      # Mel filterbank bins


def extract_rms_energy(audio: np.ndarray,
                       frame_length: int = FRAME_LENGTH,
                       hop_length: int   = HOP_LENGTH) -> np.ndarray:
    """
    Compute Root Mean Square (RMS) energy per frame.

    RMS energy reflects the loudness of each short segment.
    Low RMS → silence / pause candidate.

    Returns:
        1-D array of RMS values, one per frame.
    """
    rms = librosa.feature.rms(y=audio,
                               frame_length=frame_length,
                               hop_length=hop_length)[0]
    return rms


def extract_mfcc(audio: np.ndarray,
                 sr: int,
                 n_mfcc: int   = N_MFCC,
                 hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    Extract Mel-Frequency Cepstral Coefficients (MFCCs).

    MFCCs capture the spectral shape of speech in a compact representation
    that mimics the human auditory system.  They are widely used to compare
    short speech segments for similarity.

    Returns:
        2-D array of shape (n_mfcc, n_frames).
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr,
                                  n_mfcc=n_mfcc,
                                  hop_length=hop_length,
                                  n_mels=N_MELS)
    # Delta (velocity) and delta-delta (acceleration) features improve
    # discrimination between similar-sounding phonemes.
    delta      = librosa.feature.delta(mfcc)
    delta_delta = librosa.feature.delta(mfcc, order=2)
    return np.vstack([mfcc, delta, delta_delta])   # shape: (3*n_mfcc, n_frames)


def extract_mel_spectrogram(audio: np.ndarray,
                             sr: int,
                             hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    Compute log-Mel spectrogram.

    Useful for visualising energy distribution across frequency bands
    and for pattern-matching over time.

    Returns:
        2-D log-power Mel spectrogram array.
    """
    mel = librosa.feature.melspectrogram(y=audio, sr=sr,
                                          n_mels=N_MELS,
                                          hop_length=hop_length)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel
   

def frames_to_time(frame_index: int, sr: int,
                   hop_length: int = HOP_LENGTH) -> float:
    """Convert a frame index to wall-clock time (seconds)."""
    return librosa.frames_to_time(frame_index, sr=sr, hop_length=hop_length)


def time_to_frames(time_sec: float, sr: int,
                   hop_length: int = HOP_LENGTH) -> int:
    """Convert wall-clock time (seconds) to the nearest frame index."""
    return librosa.time_to_frames(time_sec, sr=sr, hop_length=hop_length)


def extract_all(audio: np.ndarray, sr: int) -> dict:
    """
    Convenience wrapper: extract all features in one call.

    Returns dict with keys: 'rms', 'mfcc', 'log_mel'
    """
    print("[Features] Extracting RMS energy…")
    rms = extract_rms_energy(audio)

    print("[Features] Extracting MFCCs (+ delta, delta-delta)…")
    mfcc = extract_mfcc(audio, sr)

    print("[Features] Extracting log-Mel spectrogram…")
    log_mel = extract_mel_spectrogram(audio, sr)

    print(f"[Features] RMS frames: {rms.shape[0]} | "
          f"MFCC shape: {mfcc.shape} | Mel shape: {log_mel.shape}")

    return {"rms": rms, "mfcc": mfcc, "log_mel": log_mel}
       
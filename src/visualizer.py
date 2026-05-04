"""
Visualization Module
Generates waveform + RMS energy + detected pause/repetition overlay plots.
"""

import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

from feature_extractor import extract_rms_energy, HOP_LENGTH
from pause_detector import PauseDetectionResult
from repetition_detector import RepetitionDetectionResult


def plot_analysis(
    audio: np.ndarray,
    sr: int,
    pause_result: PauseDetectionResult,
    repetition_result: RepetitionDetectionResult,
    output_path: str = "analysis_plot.png",
    title: str = "Speech Analysis",
) -> None:
    """
    Create a 3-panel analysis figure:
      Panel 1 — Waveform with pause and repetition overlays
      Panel 2 — RMS energy curve with threshold line
      Panel 3 — Log-Mel spectrogram
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    duration = len(audio) / sr
    time_axis = np.linspace(0, duration, num=len(audio))

    # ── Panel 1: Waveform ─────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(time_axis, audio, color="#4C72B0", linewidth=0.4, alpha=0.8)
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Waveform with Detections")

    # Overlay pause segments (blue)
    for p in pause_result.pauses:
        ax1.axvspan(p.start, p.end, alpha=0.25, color="steelblue", label="_nolegend_")

    # Overlay repetition segments (red)
    for r in repetition_result.segments:
        ax1.axvspan(r.start, r.end, alpha=0.25, color="tomato", label="_nolegend_")

    # Legend
    pause_patch = mpatches.Patch(color="steelblue", alpha=0.5, label=f"Pause ({len(pause_result.pauses)})")
    rep_patch   = mpatches.Patch(color="tomato",    alpha=0.5, label=f"Repetition ({repetition_result.total_count})")
    ax1.legend(handles=[pause_patch, rep_patch], loc="upper right", fontsize=8)
    ax1.set_xlim(0, duration)

    # ── Panel 2: RMS Energy ───────────────────────────────────────────────────
    ax2 = axes[1]
    rms = extract_rms_energy(audio)
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP_LENGTH)
    ax2.plot(rms_times, rms, color="#DD8452", linewidth=0.8, label="RMS energy")

    # Draw adaptive threshold line
    nonzero_rms = rms[rms > 0]
    if len(nonzero_rms) > 0:
        threshold = float(np.percentile(nonzero_rms, 15))
        ax2.axhline(y=threshold, color="crimson", linestyle="--", linewidth=1,
                    label=f"Threshold ({threshold:.4f})")
    ax2.set_ylabel("RMS Energy")
    ax2.set_title("RMS Energy + Silence Threshold")
    ax2.legend(loc="upper right", fontsize=8)

    # ── Panel 3: Log-Mel Spectrogram ─────────────────────────────────────────
    ax3 = axes[2]
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, hop_length=HOP_LENGTH)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(log_mel, sr=sr, hop_length=HOP_LENGTH,
                                    x_axis="time", y_axis="mel",
                                    ax=ax3, cmap="magma")
    ax3.set_title("Log-Mel Spectrogram")
    ax3.set_xlabel("Time (s)")
    fig.colorbar(img, ax=ax3, format="%+2.0f dB", pad=0.01)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualizer] Saved plot → {output_path}")

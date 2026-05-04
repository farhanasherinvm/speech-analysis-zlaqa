"""
Speech Analysis Pipeline — Main Entry Point
Combines preprocessing, feature extraction, pause detection,
and repetition detection into a single cohesive workflow.

Usage:
    python analyzer.py <audio_file> [options]
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Add src to path when running from project root
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.preprocessor import preprocess
from src.pause_detector import detect_pauses
from src.repetition_detector import detect_repetitions
from src.visualizer import plot_analysis


# ── Pipeline ────────────────────────────────────────────────────────────────────

def analyze(
    audio_path: str,
    *,
    noise_reduction: bool   = True,
    energy_threshold: float = None,
    similarity_threshold: float = 0.82,
    min_pause_duration: float   = 0.15,
    min_repetitions: int        = 2,
    save_plot: bool             = True,
    save_json: bool             = True,
    output_dir: str             = "outputs",
) -> dict:
    """
    Run the full speech analysis pipeline on a single audio file.

    Parameters
    ----------
    audio_path           : Path to input audio (.wav / .mp3 / .flac …)
    noise_reduction      : Apply spectral noise reduction during preprocessing.
    energy_threshold     : Manual RMS threshold for pause detection (None = adaptive).
    similarity_threshold : MFCC cosine similarity cutoff for repetition detection.
    min_pause_duration   : Ignore pauses shorter than this (seconds).
    min_repetitions      : Minimum repeated windows to count as a repetition event.
    save_plot            : Save analysis visualisation to <output_dir>/.
    save_json            : Save structured results to <output_dir>/.
    output_dir           : Directory for all output files.

    Returns
    -------
    dict with pause and repetition results.
    """
    t_start = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(audio_path).stem

    print("\n" + "═" * 55)
    print(f"  Speech Analysis Pipeline")
    print(f"  File : {audio_path}")
    print("═" * 55 + "\n")

    # ── 1. Preprocessing ──────────────────────────────────────────────────────
    print("── Stage 1/3 : Preprocessing ──")
    audio, sr = preprocess(audio_path, apply_noise_reduction=noise_reduction)
    print()

    # ── 2. Pause Detection ────────────────────────────────────────────────────
    print("── Stage 2/3 : Pause Detection ──")
    pause_result = detect_pauses(
        audio, sr,
        energy_threshold    = energy_threshold,
        min_pause_duration  = min_pause_duration,
    )
    print()

    # ── 3. Repetition Detection ───────────────────────────────────────────────
    print("── Stage 3/3 : Repetition Detection ──")
    rep_result = detect_repetitions(
        audio, sr,
        similarity_threshold = similarity_threshold,
        min_repetitions      = min_repetitions,
    )
    print()

    # ── Print Results ─────────────────────────────────────────────────────────
    print(pause_result.summary())
    print()
    print(rep_result.summary())

    elapsed = time.perf_counter() - t_start
    print(f"\n[Pipeline] Completed in {elapsed:.2f}s\n")

    # ── Save outputs ──────────────────────────────────────────────────────────
    if save_plot:
        plot_path = str(out_dir / f"{stem}_analysis.png")
        plot_analysis(
            audio, sr,
            pause_result, rep_result,
            output_path = plot_path,
            title       = f"Speech Analysis — {stem}",
        )

    results = {
        "file": str(audio_path),
        "sample_rate": sr,
        "pauses": pause_result.to_dict(),
        "repetitions": rep_result.to_dict(),
        "processing_time_sec": round(elapsed, 3),
    }

    if save_json:
        json_path = out_dir / f"{stem}_results.json"
        json_path.write_text(json.dumps(results, indent=2))
        print(f"[Pipeline] Results saved → {json_path}")

    return results


# ── CLI ──────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Speech Analysis: Pause & Repetition Detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("audio", help="Path to input audio file")
    p.add_argument("--no-noise-reduction", action="store_true",
                   help="Skip spectral noise reduction")
    p.add_argument("--energy-threshold", type=float, default=None,
                   help="Manual RMS energy threshold (default: adaptive)")
    p.add_argument("--similarity-threshold", type=float, default=0.82,
                   help="MFCC cosine similarity threshold for repetition detection")
    p.add_argument("--min-pause", type=float, default=0.15,
                   help="Minimum pause duration in seconds")
    p.add_argument("--min-repetitions", type=int, default=2,
                   help="Minimum consecutive repeated windows")
    p.add_argument("--no-plot", action="store_true", help="Skip plot generation")
    p.add_argument("--no-json", action="store_true", help="Skip JSON output")
    p.add_argument("--output-dir", default="outputs",
                   help="Directory for output files")
    return p


if __name__ == "__main__":
    parser = _build_parser()
    args   = parser.parse_args()

    analyze(
        audio_path           = args.audio,
        noise_reduction      = not args.no_noise_reduction,
        energy_threshold     = args.energy_threshold,
        similarity_threshold = args.similarity_threshold,
        min_pause_duration   = args.min_pause,
        min_repetitions      = args.min_repetitions,
        save_plot            = not args.no_plot,
        save_json            = not args.no_json,
        output_dir           = args.output_dir,
    )

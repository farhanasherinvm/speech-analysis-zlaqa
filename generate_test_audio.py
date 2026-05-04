"""
Generate realistic synthetic speech-like test audio.
Uses varied frequency content so consecutive segments are distinguishable,
with deliberate repeated bursts for stutter simulation.
"""

import numpy as np
import soundfile as sf
from pathlib import Path

SR = 16000

def voiced(freqs, dur, amp=0.35):
    t = np.linspace(0, dur, int(dur * SR), endpoint=False)
    sig = sum(amp / len(freqs) * np.sin(2 * np.pi * f * t) for f in freqs)
    sig += 0.15 * np.random.randn(len(t)) * amp
    env_len = min(int(0.015 * SR), len(sig) // 4)
    env = np.ones(len(sig))
    env[:env_len] = np.linspace(0, 1, env_len)
    env[-env_len:] = np.linspace(1, 0, env_len)
    return (sig * env).astype(np.float32)

def silence(dur):
    rng = np.random.default_rng(99)
    return (rng.standard_normal(int(dur * SR)) * 0.003).astype(np.float32)

def make_sample():
    s1 = voiced([200, 400, 800], 0.50)
    s2 = voiced([220, 520, 960], 0.35)
    s3 = voiced([240, 480, 860], 0.40)
    ba = voiced([260, 520, 780], 0.22)
    tiny_gap = silence(0.04)
    word_I = voiced([180, 360, 720], 0.30)
    s4 = voiced([300, 600, 900], 0.45)
    s5 = voiced([210, 630, 840], 0.38)
    s6 = voiced([250, 500, 750], 0.55)

    audio = np.concatenate([
        s1, silence(0.40), s2, s3, silence(0.40),
        ba, tiny_gap, ba, tiny_gap, ba, silence(0.25),
        s4, silence(0.50),
        word_I, tiny_gap, word_I, tiny_gap, word_I, silence(0.30),
        s5, s6, silence(0.40), s1,
    ])
    peak = np.max(np.abs(audio))
    return (audio / peak).astype(np.float32)

if __name__ == "__main__":
    np.random.seed(42)
    out_dir = Path("audio_samples")
    out_dir.mkdir(exist_ok=True)

    audio = make_sample()
    sf.write(str(out_dir / "sample_stuttered.wav"), audio, SR)
    print(f"Generated sample_stuttered.wav — {len(audio)/SR:.2f}s")

    clean = np.concatenate([
        voiced([200, 400, 800], 0.40), silence(0.35),
        voiced([230, 460, 920], 0.45), silence(0.50),
        voiced([260, 520, 780], 0.40), silence(0.30),
        voiced([210, 420, 840], 0.55),
    ])
    clean /= np.max(np.abs(clean))
    sf.write(str(out_dir / "sample_clean.wav"), clean.astype(np.float32), SR)
    print(f"Generated sample_clean.wav   — {len(clean)/SR:.2f}s")

"""Synthetic acoustic waveform generators for deterministic TDD tests."""
from __future__ import annotations

import wave
from pathlib import Path
import numpy as np


SR = 48000


def write_wav_stereo(path: Path, stereo: np.ndarray, sr: int = SR) -> Path:
    """Write float32 stereo array shape (2, N) to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo, -1.0, 1.0)
    interleaved = np.empty((clipped.shape[1] * 2,), dtype=np.int16)
    interleaved[0::2] = (clipped[0] * 32767.0).astype(np.int16)
    interleaved[1::2] = (clipped[1] * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return path


def make_sub_boom(duration_sec: float = 1.5, onset_sec: float = 0.2, sr: int = SR) -> np.ndarray:
    """Deep war drum / sub boom sweeping from 78 Hz down to 44 Hz."""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)
    mask = t >= onset_sec
    dt = t[mask] - onset_sec
    # Exponential pitch drop + sharp 6ms attack + 0.55s decay
    freq = 44.0 + 34.0 * np.exp(-dt / 0.08)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.35)
    y[mask] = 0.85 * env * np.sin(phase)
    return np.vstack([y, y]).astype(np.float32)


def make_anvil_clang(duration_sec: float = 1.5, onset_sec: float = 0.2, sr: int = SR) -> np.ndarray:
    """Metallic anvil clang with sharp attack and inharmonic high partials (2.4-5.8 kHz)."""
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)
    mask = t >= onset_sec
    dt = t[mask] - onset_sec
    partials = [
        (2420.0, 0.38, 0.45),
        (3390.0, 0.32, 0.52),
        (4510.0, 0.22, 0.38),
        (5680.0, 0.14, 0.28),
        (1180.0, 0.10, 0.14),
    ]
    sig = np.zeros_like(dt)
    for freq, amp, tau in partials:
        sig += amp * np.exp(-dt / tau) * np.sin(2.0 * np.pi * freq * dt)
    attack = 1.0 - np.exp(-dt / 0.002)
    y[mask] = 0.85 * attack * sig
    return np.vstack([y, y * 0.96]).astype(np.float32)


def make_whoosh_l_to_r(duration_sec: float = 1.6, onset_sec: float = 0.2, sweep_sec: float = 0.9, sr: int = SR) -> np.ndarray:
    """Filtered noise air whoosh sweeping L -> R with rising-then-falling centroid and smooth swell."""
    rng = np.random.default_rng(42)
    n = int(duration_sec * sr)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    i0 = int(onset_sec * sr)
    m = int(sweep_sec * sr)
    u = np.linspace(0.0, 1.0, m)
    # Smooth bell swell envelope (slow attack ~350ms)
    env = np.sin(np.pi * u) ** 1.6

    # Time-varying bandpass noise via overlapping STFT-style chirp modulation
    noise = rng.standard_normal(m)
    # Modulate noise with sweeping carrier from 600 Hz -> 4200 Hz -> 1400 Hz
    f_center = 600.0 + 3600.0 * (np.sin(np.pi * u) ** 1.2)
    phase = 2.0 * np.pi * np.cumsum(f_center) / sr
    # Low-pass smooth noise slightly so carrier shifts spectral centroid cleanly
    kernel = np.hanning(31)
    kernel /= kernel.sum()
    smooth_noise = np.convolve(noise, kernel, mode="same")
    whoosh = 0.75 * env * (0.65 * smooth_noise * np.cos(phase) + 0.35 * smooth_noise)

    # Pan from L (-0.9) to R (+0.9)
    pan_l = np.cos(0.5 * np.pi * u)
    pan_r = np.sin(0.5 * np.pi * u)
    left[i0 : i0 + m] = whoosh * pan_l
    right[i0 : i0 + m] = whoosh * pan_r
    return np.vstack([left, right]).astype(np.float32)


def make_vacuum_drop_clip(duration_sec: float = 3.0, sr: int = SR) -> np.ndarray:
    """Loud active sound from 0.1s to 1.2s, sudden >20 dB vacuum drop 1.2s..1.9s, impact return at 1.9s."""
    rng = np.random.default_rng(7)
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n, dtype=np.float64)
    # Bed + tonal rumble 0.1..1.2s
    seg1 = (t >= 0.1) & (t < 1.2)
    y[seg1] = 0.35 * np.sin(2.0 * np.pi * 120.0 * t[seg1]) + 0.18 * rng.standard_normal(seg1.sum())
    # Near silence 1.2..1.9s (vacuum drop of >35 dB)
    seg_vac = (t >= 1.2) & (t < 1.9)
    y[seg_vac] = 0.0015 * rng.standard_normal(seg_vac.sum())
    # Return hit at 1.9s
    seg2 = t >= 1.9
    dt = t[seg2] - 1.9
    y[seg2] = 0.75 * np.exp(-dt / 0.3) * np.sin(2.0 * np.pi * 60.0 * dt)
    return np.vstack([y, y]).astype(np.float32)


def make_fire_crackle_bed(duration_sec: float = 3.0, sr: int = SR) -> np.ndarray:
    """Warm low-mid furnace rumble + sharp high-frequency ember crackles."""
    rng = np.random.default_rng(123)
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Low rumble bed
    raw = rng.standard_normal(n)
    k = np.hanning(181)
    k /= k.sum()
    rumble = 0.25 * np.convolve(raw, k, mode="same")
    # High crackle pops
    crackles = np.zeros(n, dtype=np.float64)
    pop_times = np.linspace(0.15, duration_sec - 0.15, 28)
    for pt in pop_times:
        idx = int(pt * sr)
        L = int(0.012 * sr)
        if idx + L < n:
            dt = np.arange(L) / sr
            burst = rng.standard_normal(L) * np.exp(-dt / 0.0025)
            # High-pass via first difference
            burst = np.diff(burst, prepend=0.0)
            crackles[idx : idx + L] += 0.45 * burst
    left = rumble + crackles
    right = rumble * 0.95 + np.roll(crackles, 40)
    return np.clip(np.vstack([left, right]), -0.98, 0.98).astype(np.float32)


def make_multilayer_scene(duration_sec: float = 4.0, sr: int = SR) -> np.ndarray:
    """Simultaneous overlapping layers: steady fire/air bed + sub boom at 0.5s + anvil clang at 0.52s + whoosh at 2.0s."""
    bed = make_fire_crackle_bed(duration_sec, sr) * 0.35
    boom = make_sub_boom(duration_sec, onset_sec=0.5, sr=sr) * 0.8
    clang = make_anvil_clang(duration_sec, onset_sec=0.52, sr=sr) * 0.8
    whoosh = make_whoosh_l_to_r(duration_sec, onset_sec=2.0, sweep_sec=0.85, sr=sr) * 0.75
    mix = bed + boom + clang + whoosh
    peak = np.max(np.abs(mix)) + 1e-9
    return (mix / max(1.0, peak / 0.92)).astype(np.float32)

"""TDD tests for HPSS and 5-band physical acoustic layer separation."""
from __future__ import annotations

import numpy as np
from reverse_acapella.separator import BAND_DEFINITIONS, separate_layers


def test_hpss_separates_sine_and_impulses() -> None:
    sr = 48000
    duration = 2.0
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr

    # Pure sustained harmonic tone at 440 Hz
    harmonic_src = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    # Sharp broadband percussive clicks every 0.4s
    perc_src = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(99)
    for click_t in [0.3, 0.7, 1.1, 1.5]:
        i0 = int(click_t * sr)
        L = int(0.008 * sr)
        perc_src[i0 : i0 + L] = 0.85 * rng.standard_normal(L) * np.exp(-np.arange(L) / (0.002 * sr))

    mix = (harmonic_src + perc_src).astype(np.float32)
    stereo = np.vstack([mix, mix])
    layers = separate_layers(stereo, sr=sr)

    assert layers.harmonic.shape == mix.shape
    assert layers.percussive.shape == mix.shape
    assert set(layers.bands.keys()) == set(BAND_DEFINITIONS.keys())

    # Check correlation: harmonic track correlates much more with sine than percussive track
    h_corr_sine = abs(np.corrcoef(layers.harmonic, harmonic_src)[0, 1])
    p_corr_sine = abs(np.corrcoef(layers.percussive, harmonic_src)[0, 1])
    assert h_corr_sine > 0.75
    assert h_corr_sine > p_corr_sine + 0.35

    # Check percussive impulses are concentrated in percussive track around click times
    click_idx = int(0.7 * sr)
    win = slice(click_idx - 256, click_idx + 512)
    p_click_energy = float(np.mean(layers.percussive[win] ** 2))
    h_click_energy = float(np.mean((layers.harmonic[win] - harmonic_src[win]) ** 2))
    assert p_click_energy > h_click_energy * 2.0


def test_five_band_frequency_isolation() -> None:
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr

    test_tones = {
        "sub_impact": 55.0,
        "drum_body": 180.0,
        "mid_voice_wood": 900.0,
        "metal_presence": 3800.0,
        "air_friction": 10500.0,
    }
    for expected_band, freq in test_tones.items():
        sig = (0.6 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        stereo = np.vstack([sig, sig])
        layers = separate_layers(stereo, sr=sr)
        shares = {k: v["energy_share"] for k, v in layers.band_stats.items()}
        dominant = max(shares, key=shares.get)
        assert dominant == expected_band, f"Expected {expected_band} for {freq}Hz, got {shares}"
        assert shares[expected_band] > 0.85


def test_demucs_optional_hook_graceful_fallback() -> None:
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    stereo = np.vstack([sig, sig])
    layers = separate_layers(stereo, sr=sr, use_demucs=True)
    # Should never crash even when demucs is not installed
    assert layers.harmonic.shape == sig.shape

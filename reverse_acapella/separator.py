"""Multi-layer acoustic decomposition: STFT median-filter HPSS + 5-band physical layers + optional Demucs hook."""
from __future__ import annotations

import importlib.util
import logging
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from reverse_acapella.logging_utils import get_logger, trace_stage
from reverse_acapella.models import SeparatedLayers

EPS = 1e-10

# Physical acoustic frequency bands (Hz)
BAND_DEFINITIONS: Dict[str, Tuple[float, float]] = {
    "sub_impact": (20.0, 90.0),
    "drum_body": (90.0, 300.0),
    "mid_voice_wood": (300.0, 2000.0),
    "metal_presence": (2000.0, 6500.0),
    "air_friction": (6500.0, 22000.0),
}


def compute_stft(
    y: np.ndarray,
    n_fft: int = 4096,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute centered STFT with periodic Hann window -> complex64 shape (F, T)."""
    y = np.asarray(y, dtype=np.float32)
    pad = n_fft // 2
    y_pad = np.pad(y, (pad, pad), mode="reflect" if y.size > pad else "constant")
    n_frames = 1 + max(0, (y_pad.size - n_fft) // hop_length)
    # Build strided frame view
    stride = y_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        y_pad,
        shape=(n_frames, n_fft),
        strides=(hop_length * stride, stride),
    )
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    windowed = frames * window[None, :]
    spec = np.fft.rfft(windowed, axis=1)
    return spec.T.astype(np.complex64, copy=False)


def compute_istft(
    spec: np.ndarray,
    length: int,
    n_fft: int = 4096,
    hop_length: int = 512,
) -> np.ndarray:
    """Inverse STFT with COLA window-squared overlap-add normalization."""
    n_frames = spec.shape[1]
    window = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    win_sq = window * window
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1)

    pad = n_fft // 2
    out_len = (n_frames - 1) * hop_length + n_fft
    out = np.zeros(out_len, dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)

    for i in range(n_frames):
        s = i * hop_length
        out[s : s + n_fft] += frames[i] * window
        norm[s : s + n_fft] += win_sq

    valid = norm > 1e-8
    out[valid] /= norm[valid]
    trimmed = out[pad : pad + length]
    if trimmed.size < length:
        trimmed = np.pad(trimmed, (0, length - trimmed.size))
    return trimmed.astype(np.float32)


def _median_filter_1d_axis(arr: np.ndarray, kernel_size: int, axis: int, chunk: int = 128) -> np.ndarray:
    """Memory-efficient pure-numpy 1D median filter along axis 0 or 1."""
    k = max(3, int(kernel_size) | 1)
    pad = k // 2
    out = np.empty_like(arr, dtype=np.float32)

    if axis == 1:
        n_rows = arr.shape[0]
        for r0 in range(0, n_rows, chunk):
            r1 = min(n_rows, r0 + chunk)
            block = np.pad(arr[r0:r1], ((0, 0), (pad, pad)), mode="edge")
            win = sliding_window_view(block, k, axis=1)
            out[r0:r1] = np.median(win, axis=-1)
    else:
        n_cols = arr.shape[1]
        for c0 in range(0, n_cols, chunk):
            c1 = min(n_cols, c0 + chunk)
            block = np.pad(arr[:, c0:c1], ((pad, pad), (0, 0)), mode="edge")
            win = sliding_window_view(block, k, axis=0)
            out[:, c0:c1] = np.median(win, axis=-1)
    return out


def hpss_masks(
    mag: np.ndarray,
    kernel_harmonic: int = 17,
    kernel_percussive: int = 17,
    power: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Fitzgerald STFT median-filter soft Wiener HPSS masks (harmonic, percussive)."""
    # Use scipy.ndimage if available for extra speed; otherwise chunked numpy median
    if importlib.util.find_spec("scipy") is not None:
        from scipy.ndimage import median_filter  # type: ignore

        h_med = median_filter(mag, size=(1, kernel_harmonic), mode="nearest").astype(np.float32)
        p_med = median_filter(mag, size=(kernel_percussive, 1), mode="nearest").astype(np.float32)
    else:
        h_med = _median_filter_1d_axis(mag, kernel_harmonic, axis=1)
        p_med = _median_filter_1d_axis(mag, kernel_percussive, axis=0)

    h_pow = np.power(np.maximum(h_med, 0.0), power)
    p_pow = np.power(np.maximum(p_med, 0.0), power)
    denom = h_pow + p_pow + EPS
    mask_h = (h_pow / denom).astype(np.float32)
    mask_p = (p_pow / denom).astype(np.float32)
    return mask_h, mask_p


def _build_band_masks(freqs: np.ndarray) -> Dict[str, np.ndarray]:
    """Smooth zero-phase raised-cosine crossover masks across the 5 physical acoustic bands."""
    masks: Dict[str, np.ndarray] = {}
    nyquist = float(freqs[-1])
    for name, (f_lo, f_hi) in BAND_DEFINITIONS.items():
        hi = min(f_hi, nyquist)
        m = np.zeros_like(freqs, dtype=np.float32)
        if f_lo >= nyquist:
            masks[name] = m
            continue
        # Soft transition width proportional to boundary frequency (about 6%)
        w_lo = max(4.0, f_lo * 0.06)
        w_hi = max(8.0, hi * 0.05)

        inside = (freqs >= f_lo) & (freqs <= hi)
        m[inside] = 1.0

        # Smooth lower skirt
        lo_skirt = (freqs >= f_lo - w_lo) & (freqs < f_lo)
        if np.any(lo_skirt):
            m[lo_skirt] = 0.5 * (1.0 + np.cos(np.pi * (f_lo - freqs[lo_skirt]) / w_lo))

        # Smooth upper skirt (except at Nyquist ceiling)
        if hi < nyquist - 1.0:
            hi_skirt = (freqs > hi) & (freqs <= hi + w_hi)
            if np.any(hi_skirt):
                m[hi_skirt] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi_skirt] - hi) / w_hi))

        masks[name] = m

    # Normalize overlapping crossover skirts so total power sums cleanly
    total = np.zeros_like(freqs, dtype=np.float32)
    for m in masks.values():
        total += m
    overlap = total > 1.0
    if np.any(overlap):
        for name in masks:
            masks[name][overlap] /= total[overlap]
    return masks


def _try_demucs_separation(
    stereo: np.ndarray,
    sr: int,
    logger: logging.Logger,
) -> Optional[Dict[str, np.ndarray]]:
    """Optional Demucs neural stem separator hook (cleanly skipped if not installed)."""
    if importlib.util.find_spec("demucs") is None or importlib.util.find_spec("torch") is None:
        logger.info("stage=demucs status=skipped reason=demucs_or_torch_not_installed")
        return None
    try:
        import torch  # type: ignore
        from demucs.apply import apply_model  # type: ignore
        from demucs.pretrained import get_model  # type: ignore

        with trace_stage(logger, "demucs_separate", sr=sr):
            model = get_model("htdemucs")
            model.eval()
            wav = torch.from_numpy(stereo).unsqueeze(0).float()
            with torch.no_grad():
                sources = apply_model(model, wav)[0].cpu().numpy()
            return {name: sources[i] for i, name in enumerate(model.sources)}
    except Exception as exc:
        logger.warning(f"stage=demucs status=fallback error={type(exc).__name__}:{exc}")
        return None


def _frame_energy_db(mag: np.ndarray, mask: np.ndarray, n_fft: int) -> np.ndarray:
    """Compute per-frame RMS dBFS for a frequency-masked STFT magnitude."""
    masked = mag * mask[:, None]
    # Parseval scaling for rfft with Hann window (window RMS ~ sqrt(0.375))
    # One-sided power -> double interior bins
    power = masked.astype(np.float64) ** 2
    power[1:-1, :] *= 2.0
    frame_ms = np.sum(power, axis=0) / (float(n_fft) * float(n_fft) * 0.375)
    return (10.0 * np.log10(np.maximum(frame_ms, 1e-12))).astype(np.float32)


def separate_layers(
    stereo: np.ndarray,
    sr: int = 48000,
    use_demucs: bool = False,
    logger: Optional[logging.Logger] = None,
) -> SeparatedLayers:
    """Decompose audio into HPSS harmonic/percussive tracks and 5 physical frequency layers."""
    log = logger or get_logger("reverse_acapella.separator")
    stereo = np.asarray(stereo, dtype=np.float32)
    if stereo.ndim == 1:
        mono = stereo
        stereo_2ch = np.vstack([stereo, stereo])
    else:
        mono = 0.5 * (stereo[0] + stereo[1])
        stereo_2ch = stereo

    n_fft = 4096 if sr >= 32000 else 2048
    hop_length = 512 if sr >= 32000 else 256
    # Adapt if clip is ultra-short
    if mono.size < n_fft:
        n_fft = max(256, 1 << (int(np.log2(max(256, mono.size))) - 1))
        hop_length = max(64, n_fft // 8)

    with trace_stage(log, "separate_layers", sr=sr, n_fft=n_fft, hop_length=hop_length, samples=mono.size) as meta:
        spec = compute_stft(mono, n_fft=n_fft, hop_length=hop_length)
        mag = np.abs(spec).astype(np.float32)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
        times = (np.arange(spec.shape[1], dtype=np.float64) * hop_length / float(sr)).astype(np.float32)

        # Kernel sizes scaled to ~180ms temporal median and ~180Hz spectral median
        k_t = max(7, int(round(0.18 * sr / hop_length)) | 1)
        k_f = max(9, int(round(200.0 / (sr / n_fft))) | 1)
        k_t = min(k_t, max(3, (spec.shape[1] // 2) | 1))
        mask_h, mask_p = hpss_masks(mag, kernel_harmonic=k_t, kernel_percussive=k_f, power=2.0)

        harm_spec = spec * mask_h
        perc_spec = spec * mask_p
        harmonic_mag = mag * mask_h
        percussive_mag = mag * mask_p

        harmonic = compute_istft(harm_spec, length=mono.size, n_fft=n_fft, hop_length=hop_length)
        percussive = compute_istft(perc_spec, length=mono.size, n_fft=n_fft, hop_length=hop_length)

        band_masks = _build_band_masks(freqs)
        bands: Dict[str, np.ndarray] = {}
        band_envelopes_db: Dict[str, np.ndarray] = {}
        band_perc_envelopes_db: Dict[str, np.ndarray] = {}
        band_harm_envelopes_db: Dict[str, np.ndarray] = {}
        raw_energies: Dict[str, float] = {}

        for name, bmask in band_masks.items():
            b_spec = spec * bmask[:, None]
            b_wav = compute_istft(b_spec, length=mono.size, n_fft=n_fft, hop_length=hop_length)
            bands[name] = b_wav
            band_envelopes_db[name] = _frame_energy_db(mag, bmask, n_fft)
            band_perc_envelopes_db[name] = _frame_energy_db(percussive_mag, bmask, n_fft)
            band_harm_envelopes_db[name] = _frame_energy_db(harmonic_mag, bmask, n_fft)
            raw_energies[name] = float(np.mean(b_wav.astype(np.float64) ** 2))

        total_band_e = sum(raw_energies.values()) + EPS
        band_stats: Dict[str, Dict[str, float]] = {}
        for name, b_wav in bands.items():
            rms = float(np.sqrt(raw_energies[name]))
            pk = float(np.max(np.abs(b_wav)))
            band_stats[name] = {
                "rms_db": float(20.0 * np.log10(max(rms, 1e-12))),
                "peak_db": float(20.0 * np.log10(max(pk, 1e-12))),
                "energy_share": float(raw_energies[name] / total_band_e),
            }

        demucs_stems = _try_demucs_separation(stereo_2ch, sr, log) if use_demucs else None

        meta["frames"] = spec.shape[1]
        meta["sub_share"] = band_stats["sub_impact"]["energy_share"]
        meta["steel_share"] = band_stats["metal_presence"]["energy_share"]
        meta["air_share"] = band_stats["air_friction"]["energy_share"]

    return SeparatedLayers(
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        freqs=freqs,
        times=times,
        mono=mono,
        percussive=percussive,
        harmonic=harmonic,
        full_mag=mag,
        percussive_mag=percussive_mag,
        harmonic_mag=harmonic_mag,
        bands=bands,
        band_envelopes_db=band_envelopes_db,
        band_perc_envelopes_db=band_perc_envelopes_db,
        band_harm_envelopes_db=band_harm_envelopes_db,
        band_stats=band_stats,
        demucs_stems=demucs_stems,
    )

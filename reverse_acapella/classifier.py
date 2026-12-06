"""Acoustic/timbral sound-to-text & onomatopoeia classifier + optional Neural/Gemini enricher."""
from __future__ import annotations

import importlib.util
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from reverse_acapella.logging_utils import get_logger, trace_stage
from reverse_acapella.models import AcousticFeatures, ClassifiedEvent, RawEvent, SeparatedLayers

EPS = 1e-10


def _stereo_descriptor(pan: float, pan_motion: str, width: float) -> str:
    if pan_motion != "static":
        pos = f"panning {pan_motion}"
    elif pan < -0.28:
        pos = "left"
    elif pan > 0.28:
        pos = "right"
    else:
        pos = "center"
    w_txt = "wide stereo" if width >= 0.45 else ("moderate stereo" if width >= 0.18 else "focused mono")
    return f"{pos}, {w_txt}"


def _estimate_pitch_and_hnr(seg: np.ndarray, sr: int) -> Tuple[Optional[float], float]:
    """Autocorrelation pitch (50-2400 Hz) and harmonic-to-noise ratio (dB)."""
    if seg.size < 256:
        return None, -10.0
    # Analyze central energetic chunk up to 4096 samples for speed
    max_n = min(seg.size, 4096)
    start = max(0, (seg.size - max_n) // 2)
    x = seg[start : start + max_n].astype(np.float64)
    x = x - np.mean(x)
    energy = float(np.dot(x, x))
    if energy < 1e-10:
        return None, -20.0

    # FFT autocorrelation
    n_fft = 1 << int(np.ceil(np.log2(2 * x.size)))
    spec = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: x.size]
    ac = ac / (ac[0] + EPS)

    lag_min = max(1, int(sr / 2400.0))
    lag_max = min(x.size - 1, int(sr / 50.0))
    if lag_max <= lag_min:
        return None, -10.0

    search = ac[lag_min:lag_max]
    pk_rel = int(np.argmax(search))
    r_max = float(np.clip(search[pk_rel], -0.99, 0.999))
    pitch_hz = float(sr / float(lag_min + pk_rel)) if r_max >= 0.30 else None
    hnr_db = float(10.0 * np.log10(max(r_max, 0.01) / max(1.0 - r_max, 0.001)))
    return pitch_hz, hnr_db


def extract_acoustic_features(
    raw: RawEvent,
    layers: SeparatedLayers,
    stereo: np.ndarray,
) -> AcousticFeatures:
    """Compute rich acoustic, spectral, temporal, and stereo profile for one event."""
    sr = layers.sr
    n_samples = stereo.shape[1]
    s0 = max(0, int(round(raw.start_sec * sr)))
    s1 = min(n_samples, max(s0 + 64, int(round(raw.end_sec * sr))))

    seg_l = stereo[0, s0:s1].astype(np.float64)
    seg_r = stereo[1, s0:s1].astype(np.float64)
    seg_mono = 0.5 * (seg_l + seg_r)

    # For focused layer analysis (when overlapping sounds coexist), inspect the layer's band signal
    # alongside the full mix so simultaneous boom + clang retain their distinct spectral signatures!
    use_band_focus = raw.layer_tag in ("SUB", "IMPACT", "STEEL", "TONAL") and raw.source_band in layers.bands
    seg_layer = layers.bands[raw.source_band][s0:s1].astype(np.float64) if use_band_focus else seg_mono

    duration_sec = max(0.01, (s1 - s0) / float(sr))

    # Frame slice in STFT
    f0 = max(0, int(round(raw.start_sec * sr / layers.hop_length)))
    f1 = min(layers.full_mag.shape[1], max(f0 + 1, int(round(raw.end_sec * sr / layers.hop_length)) + 1))

    # Temporal envelope on layer-focused signal
    abs_sig = np.abs(seg_layer)
    peak_lin = float(np.max(abs_sig))
    rms_lin = float(np.sqrt(np.mean(seg_layer ** 2)))
    peak_db = float(20.0 * np.log10(max(peak_lin, 1e-12)))
    rms_db = float(20.0 * np.log10(max(rms_lin, 1e-12)))
    crest_factor_db = float(peak_db - rms_db)

    # Smoothed amplitude envelope (~4ms) for accurate transient attack & decay time
    env_win = max(16, int(0.004 * sr))
    k = np.ones(env_win, dtype=np.float64) / float(env_win)
    amp_env = np.convolve(abs_sig, k, mode="same")
    pk_idx = int(np.argmax(amp_env))
    pk_val = float(amp_env[pk_idx]) + EPS
    # Attack: last crossing of 10% before peak -> first crossing of 90% after that
    pre = amp_env[: pk_idx + 1]
    below10 = np.where(pre < 0.10 * pk_val)[0]
    a10 = int(below10[-1]) if below10.size > 0 else 0
    post_a10 = pre[a10:]
    a90_rel = int(np.argmax(post_a10 >= 0.90 * pk_val)) if np.any(post_a10 >= 0.90 * pk_val) else (post_a10.size - 1)
    a90 = a10 + a90_rel
    attack_ms = max(1.0, (a90 - a10) * 1000.0 / float(sr))
    decay_ms = max(5.0, (amp_env.size - 1 - pk_idx) * 1000.0 / float(sr))

    # Spectral features: use full mix for SWOOSH/TEXTURE/VACUUM, and band-isolated spectrum for targeted layers
    if use_band_focus:
        from reverse_acapella.separator import BAND_DEFINITIONS

        spec_mag = np.abs(np.fft.rfft(seg_layer * np.hanning(seg_layer.size)))
        freqs = np.fft.rfftfreq(seg_layer.size, d=1.0 / sr)
        spec_sum = float(np.sum(spec_mag)) + EPS
        centroid_hz = float(np.sum(freqs * spec_mag) / spec_sum)
        bandwidth_hz = float(np.sqrt(np.sum(((freqs - centroid_hz) ** 2) * spec_mag) / spec_sum))
        cdf = np.cumsum(spec_mag) / spec_sum
        roll_idx = int(np.argmax(cdf >= 0.85))
        rolloff_hz = float(freqs[min(roll_idx, freqs.size - 1)])
        # True in-band spectral flatness across the band's full frequency range (no amplitude thresholding!)
        f_lo, f_hi = BAND_DEFINITIONS.get(raw.source_band, (20.0, sr / 2.0))
        in_band = spec_mag[(freqs >= f_lo) & (freqs <= min(f_hi, sr / 2.0))]
        if in_band.size >= 4:
            flatness = float(np.exp(np.mean(np.log(in_band + EPS))) / (np.mean(in_band) + EPS))
        else:
            flatness = 0.05
    else:
        sub_mag = layers.full_mag[:, f0:f1].astype(np.float64)
        mean_mag = np.mean(sub_mag, axis=1)
        freqs = layers.freqs.astype(np.float64)
        spec_sum = float(np.sum(mean_mag)) + EPS
        centroid_hz = float(np.sum(freqs * mean_mag) / spec_sum)
        bandwidth_hz = float(np.sqrt(np.sum(((freqs - centroid_hz) ** 2) * mean_mag) / spec_sum))
        cdf = np.cumsum(mean_mag) / spec_sum
        roll_idx = int(np.argmax(cdf >= 0.85))
        rolloff_hz = float(freqs[min(roll_idx, freqs.size - 1)])
        flatness = float(np.exp(np.mean(np.log(mean_mag + EPS))) / (np.mean(mean_mag) + EPS))

    # Band energy vector inside this event window (from separated bands)
    band_e: Dict[str, float] = {}
    for bname, bwav in layers.bands.items():
        bseg = bwav[s0:s1].astype(np.float64)
        band_e[bname] = float(np.mean(bseg ** 2))
    tot_be = sum(band_e.values()) + EPS
    band_energy = {k: v / tot_be for k, v in band_e.items()}

    # Percussive ratio in event window
    p_e = float(np.mean(layers.percussive[s0:s1].astype(np.float64) ** 2))
    h_e = float(np.mean(layers.harmonic[s0:s1].astype(np.float64) ** 2))
    percussive_ratio = float(p_e / (p_e + h_e + EPS))

    # Zero-crossing rate
    zcr = float(np.mean(np.abs(np.diff(np.signbit(seg_layer).astype(np.int8)))))

    # Pitch & HNR
    pitch_hz, hnr_db = _estimate_pitch_and_hnr(seg_layer, sr)

    # Centroid / pitch trajectory across first, middle, last thirds
    if f1 - f0 >= 4:
        sub_mag_full = layers.full_mag[:, f0:f1].astype(np.float64)
        f_col = layers.freqs.astype(np.float64)[:, None]
        c_frames = np.sum(sub_mag_full * f_col, axis=0) / (np.sum(sub_mag_full, axis=0) + EPS)
        m = c_frames.size
        c1 = float(np.mean(c_frames[: max(1, m // 3)]))
        c2 = float(np.mean(c_frames[max(1, m // 3) : max(2, 2 * m // 3)]))
        c3 = float(np.mean(c_frames[max(2, 2 * m // 3) :]))
        if c2 > c1 * 1.15 and c2 > c3 * 1.15:
            pitch_trajectory = "arch"
        elif c3 > c1 * 1.18:
            pitch_trajectory = "rising"
        elif c1 > c3 * 1.18:
            pitch_trajectory = "falling"
        elif flatness > 0.35:
            pitch_trajectory = "aperiodic"
        else:
            pitch_trajectory = "steady"
    else:
        pitch_trajectory = "steady"

    # Crackle index: high-frequency (>4 kHz) impulsive spike density / crest factor
    hi_seg = layers.bands["air_friction"][s0:s1].astype(np.float64) + 0.5 * layers.bands["metal_presence"][s0:s1].astype(np.float64)
    hi_rms = float(np.sqrt(np.mean(hi_seg ** 2))) + EPS
    hi_pk = float(np.max(np.abs(hi_seg)))
    hi_crest_db = 20.0 * np.log10(max(hi_pk / hi_rms, 1.0))
    # Count distinct high-band micro-pops > 4.5x RMS
    above_pop = np.abs(hi_seg) > (4.5 * hi_rms)
    pop_edges = int(np.sum(np.diff(above_pop.astype(np.int8)) == 1))
    pop_rate = pop_edges / duration_sec
    crackle_index = float(min(1.0, max(0.0, (hi_crest_db - 12.0) / 16.0) * min(1.0, pop_rate / 4.0)))

    # Envelope modulation periodicity (detects rhythmic filing, drum rolls, grinding)
    env_ds = amp_env[:: max(1, int(0.005 * sr))]  # 200 Hz envelope rate
    periodicity = 0.0
    if env_ds.size >= 24:
        e_norm = env_ds - np.mean(env_ds)
        e_en = float(np.dot(e_norm, e_norm))
        if e_en > 1e-10:
            ac_e = np.correlate(e_norm, e_norm, mode="full")[e_norm.size - 1 :] / e_en
            # Look for modulation peaks between 1.5 Hz and 25 Hz (lags 8..133 at 200 Hz)
            l_lo = min(ac_e.size - 1, 8)
            l_hi = min(ac_e.size, 133)
            if l_hi > l_lo:
                periodicity = float(np.clip(np.max(ac_e[l_lo:l_hi]), 0.0, 1.0))

    # Envelope shape refinement
    if raw.layer_tag == "VACUUM":
        envelope_shape = "drop"
    elif raw.envelope_hint == "riser":
        envelope_shape = "riser"
    elif raw.envelope_hint == "swell":
        envelope_shape = "swell"
    elif crackle_index >= 0.35 and duration_sec >= 0.4:
        envelope_shape = "crackle_burst"
    elif attack_ms <= 35.0 and crest_factor_db >= 10.0:
        envelope_shape = "impulsive"
    else:
        envelope_shape = "sustained"

    # Stereo pan, pan motion, and stereo width
    l_rms = float(np.sqrt(np.mean(seg_l ** 2)))
    r_rms = float(np.sqrt(np.mean(seg_r ** 2)))
    stereo_pan = float((r_rms - l_rms) / (r_rms + l_rms + EPS))

    q = max(16, seg_l.size // 4)
    pan_start = float(
        (np.sqrt(np.mean(seg_r[:q] ** 2)) - np.sqrt(np.mean(seg_l[:q] ** 2)))
        / (np.sqrt(np.mean(seg_r[:q] ** 2)) + np.sqrt(np.mean(seg_l[:q] ** 2)) + EPS)
    )
    pan_end = float(
        (np.sqrt(np.mean(seg_r[-q:] ** 2)) - np.sqrt(np.mean(seg_l[-q:] ** 2)))
        / (np.sqrt(np.mean(seg_r[-q:] ** 2)) + np.sqrt(np.mean(seg_l[-q:] ** 2)) + EPS)
    )
    if pan_end - pan_start >= 0.25:
        pan_motion = "L->R"
    elif pan_start - pan_end >= 0.25:
        pan_motion = "R->L"
    else:
        pan_motion = "static"

    mid_s = 0.5 * (seg_l + seg_r)
    side_s = 0.5 * (seg_l - seg_r)
    m_e = float(np.mean(mid_s ** 2))
    s_e = float(np.mean(side_s ** 2))
    stereo_width = float(np.clip(np.sqrt(s_e / (m_e + s_e + EPS)) * 1.4142, 0.0, 1.0))

    return AcousticFeatures(
        duration_sec=duration_sec,
        attack_ms=attack_ms,
        decay_ms=decay_ms,
        peak_db=peak_db,
        rms_db=rms_db,
        crest_factor_db=crest_factor_db,
        spectral_centroid_hz=centroid_hz,
        spectral_rolloff_hz=rolloff_hz,
        spectral_bandwidth_hz=bandwidth_hz,
        spectral_flatness=flatness,
        hnr_db=hnr_db,
        percussive_ratio=percussive_ratio,
        zcr=zcr,
        band_energy=band_energy,
        pitch_hz=pitch_hz,
        pitch_trajectory=pitch_trajectory,
        envelope_shape=envelope_shape,
        periodicity=periodicity,
        stereo_pan=stereo_pan,
        pan_motion=pan_motion,
        stereo_width=stereo_width,
        crackle_index=crackle_index,
        vacuum_drop_db=raw.vacuum_drop_db,
    )


def _classify_single_local(raw: RawEvent, f: AcousticFeatures) -> Tuple[str, str, str, str, float, str]:
    """Local deterministic acoustic/timbral classifier -> (sound_class, label, onomatopoeia, description, conf, explanation)."""
    stereo_txt = _stereo_descriptor(f.stereo_pan, f.pan_motion, f.stereo_width)
    be = f.band_energy
    sub_e = be["sub_impact"]
    body_e = be["drum_body"]
    mid_e = be["mid_voice_wood"]
    metal_e = be["metal_presence"]
    air_e = be["air_friction"]

    # 1. VACUUM SILENCE DROP
    if raw.layer_tag == "VACUUM":
        conf = min(0.98, 0.78 + f.vacuum_drop_db / 80.0)
        desc = (
            f"Abrupt -{f.vacuum_drop_db:.1f} dB loudness vacuum dropping to {f.rms_db:.1f} dBFS "
            f"for {f.duration_sec:.2f}s ({stereo_txt})"
        )
        expl = f"Sudden envelope drop of {f.vacuum_drop_db:.1f} dB within <=250ms into quiet pocket"
        return (
            "vacuum_silence",
            "Silence / Vacuum Drop",
            "... [vacuum silence]",
            desc,
            conf,
            expl,
        )

    # 2. SWOOSH / WHOOSH / RISER
    if raw.layer_tag == "SWOOSH":
        if raw.envelope_hint == "riser" or (f.pitch_trajectory == "rising" and f.attack_ms > 250.0):
            conf = min(0.93, 0.72 + (0.12 if f.pitch_trajectory == "rising" else 0.0))
            desc = (
                f"Rising tension swell sweeping up toward {f.spectral_centroid_hz:.0f} Hz "
                f"over {f.duration_sec:.2f}s ({stereo_txt}, peak {f.peak_db:.1f} dBFS)"
            )
            expl = f"Gradual {f.attack_ms:.0f}ms rise with {f.pitch_trajectory} centroid trajectory"
            return (
                "riser_swell",
                "Cinematic Riser / Tension Swell",
                "whuuu-SHHHH!",
                desc,
                conf,
                expl,
            )
        if f.spectral_centroid_hz < 550.0 and (sub_e + body_e) > 0.55:
            ono = "WHOOOOM-shhh"
            label = "Deep Cinema Bass Whoosh"
        elif f.duration_sec <= 0.55:
            ono = "SHWOOOSH!"
            label = "Air Whoosh / Blade Swoosh"
        else:
            ono = "FWWOOOOSH"
            label = "Air Whoosh / Blade Swoosh"
        conf = min(0.95, 0.74 + (0.12 if f.pan_motion != "static" else 0.0) + (0.06 if f.pitch_trajectory in ("arch", "rising") else 0.0))
        pan_note = f" sweeping {f.pan_motion}" if f.pan_motion != "static" else ""
        desc = (
            f"Aerodynamic rush{pan_note} peaking at {f.spectral_centroid_hz:.0f} Hz "
            f"({f.attack_ms:.0f}ms swell, {f.duration_sec:.2f}s, {stereo_txt}, {f.peak_db:.1f} dBFS)"
        )
        expl = f"Swell attack {f.attack_ms:.0f}ms, centroid {f.spectral_centroid_hz:.0f}Hz ({f.pitch_trajectory}), pan={f.pan_motion}"
        return ("air_whoosh_swoosh", label, ono, desc, conf, expl)

    # 3. SUB-IMPACT LAYER (<90 Hz)
    if raw.layer_tag == "SUB":
        if f.attack_ms > 120.0 and f.duration_sec > 1.2:
            conf = 0.80
            desc = (
                f"Deep rolling sub-bass rumble centered at {f.spectral_centroid_hz:.0f} Hz "
                f"lasting {f.duration_sec:.2f}s ({stereo_txt}, {f.peak_db:.1f} dBFS)"
            )
            expl = f"Sub-90Hz energy with slow {f.attack_ms:.0f}ms swell and {f.decay_ms:.0f}ms tail"
            return ("distant_thunder_rumble", "Distant Thunder / Sub Rumble", "GRRRUMBLE...", desc, conf, expl)
        ono = "BOOOOM" if f.decay_ms >= 220.0 else "THOOOM!"
        conf = min(0.95, 0.78 + min(0.15, (100.0 - min(f.spectral_centroid_hz, 100.0)) / 400.0))
        desc = (
            f"Heavy sub-bass impact centered at {f.spectral_centroid_hz:.0f} Hz with {f.attack_ms:.0f}ms attack "
            f"and {f.decay_ms / 1000.0:.2f}s boom tail ({stereo_txt}, {f.peak_db:.1f} dBFS)"
        )
        expl = f"Sub-band dominant ({f.spectral_centroid_hz:.0f}Hz), fast {f.attack_ms:.0f}ms attack, crest {f.crest_factor_db:.1f}dB"
        return ("deep_war_drum_boom", "Deep War Drum / Sub Boom", ono, desc, conf, expl)

    # 4. IMPACT LAYER (90-300 Hz)
    if raw.layer_tag == "IMPACT":
        if f.spectral_centroid_hz < 120.0 and f.decay_ms > 280.0:
            ono = "DOOOM"
            label = "Deep War Drum / Sub Boom"
            cls = "deep_war_drum_boom"
        elif f.decay_ms < 120.0 and f.attack_ms < 20.0:
            ono = "BAM!"
            label = "Punchy Drum / Heavy Thud"
            cls = "punchy_drum_impact"
        else:
            ono = "THUMP!"
            label = "Punchy Drum / Heavy Thud"
            cls = "punchy_drum_impact"
        conf = min(0.92, 0.74 + min(0.14, f.percussive_ratio * 0.18))
        desc = (
            f"Percussive low-mid chest impact at {f.spectral_centroid_hz:.0f} Hz "
            f"({f.attack_ms:.0f}ms attack, {f.decay_ms:.0f}ms decay, {stereo_txt}, {f.peak_db:.1f} dBFS)"
        )
        expl = f"Drum-body transient ({f.spectral_centroid_hz:.0f}Hz), percussive={f.percussive_ratio:.2f}, crest={f.crest_factor_db:.1f}dB"
        return (cls, label, ono, desc, conf, expl)

    # 5. STEEL / METALLIC / PRESENCE LAYER (2000-6500 Hz)
    if raw.layer_tag == "STEEL":
        # Metallic clang with ringing decay vs crisp chisel/brass tap vs abrasive scrape/crackle
        is_scrape = f.attack_ms > 60.0 and f.spectral_flatness >= 0.38 and f.crest_factor_db < 13.0
        is_ringing = (f.decay_ms >= 200.0 and f.spectral_flatness < 0.35) or (f.hnr_db > 1.0 and f.decay_ms >= 160.0)
        if is_scrape:
            conf = 0.76
            desc = (
                f"Gritty metallic/abrasive friction burst around {f.spectral_centroid_hz / 1000.0:.2f} kHz "
                f"({f.duration_sec:.2f}s, {stereo_txt}, {f.peak_db:.1f} dBFS)"
            )
            expl = f"High-presence friction (centroid {f.spectral_centroid_hz:.0f}Hz, flatness {f.spectral_flatness:.2f}, attack {f.attack_ms:.0f}ms)"
            return ("metal_scrape_rasp", "Wood / Metal Rasp / Filing", "shhhk-shhhk", desc, conf, expl)
        if is_ringing:
            conf = min(0.95, 0.78 + min(0.14, f.decay_ms / 2000.0))
            desc = (
                f"Sharp metallic strike ringing at {f.spectral_centroid_hz / 1000.0:.2f} kHz "
                f"with {f.decay_ms / 1000.0:.2f}s resonant tail ({stereo_txt}, {f.peak_db:.1f} dBFS)"
            )
            expl = f"Sharp {f.attack_ms:.0f}ms metallic transient with ringing partials at {f.spectral_centroid_hz:.0f}Hz (flatness {f.spectral_flatness:.2f})"
            return ("metallic_anvil_clang", "Metallic Anvil / Sword Clang", "CLANG-riiiing", desc, conf, expl)
        if f.spectral_flatness > 0.48 and air_e > metal_e * 0.6:
            conf = 0.76
            desc = (
                f"Crisp high-frequency ember crackle/snap around {f.spectral_centroid_hz / 1000.0:.2f} kHz "
                f"({f.duration_sec:.2f}s, {stereo_txt}, {f.peak_db:.1f} dBFS)"
            )
            expl = f"Noisy high transient (flatness {f.spectral_flatness:.2f}, centroid {f.spectral_centroid_hz:.0f}Hz)"
            return ("crackling_fire_embers", "Crackling Fire / Embers", "crackle-pop!", desc, conf, expl)
        conf = 0.82
        desc = (
            f"Crisp metallic tap/clink centered at {f.spectral_centroid_hz / 1000.0:.2f} kHz "
            f"({f.attack_ms:.0f}ms attack, {f.decay_ms:.0f}ms decay, {stereo_txt}, {f.peak_db:.1f} dBFS)"
        )
        expl = f"Short presence transient at {f.spectral_centroid_hz:.0f}Hz, crest {f.crest_factor_db:.1f}dB"
        return ("sharp_metal_tap", "Sharp Brass / Chisel Tap", "tink!", desc, conf, expl)

    # 6. TONAL / MID / VOICE / WOOD LAYER (300-2000 Hz)
    if raw.layer_tag == "TONAL":
        if f.hnr_db >= 4.0 and 250.0 <= f.spectral_centroid_hz <= 1600.0 and f.spectral_flatness < 0.30:
            if f.pitch_hz and 85.0 <= f.pitch_hz <= 420.0:
                conf = min(0.90, 0.70 + min(0.18, f.hnr_db / 35.0))
                desc = (
                    f"Harmonic vocal/chant phrase (F0 ~{f.pitch_hz:.0f} Hz, centroid {f.spectral_centroid_hz:.0f} Hz, "
                    f"HNR {f.hnr_db:.1f} dB, {f.duration_sec:.2f}s, {stereo_txt})"
                )
                expl = f"Strong mid-band harmonicity (HNR {f.hnr_db:.1f}dB, F0 {f.pitch_hz:.0f}Hz)"
                return ("vocal_chant_speech", "Vocal / Chant / Speech", "ahhh / voice", desc, conf, expl)
            conf = 0.78
            desc = (
                f"Sustained tonal resonance at {f.spectral_centroid_hz:.0f} Hz "
                f"({f.duration_sec:.2f}s, HNR {f.hnr_db:.1f} dB, {stereo_txt})"
            )
            expl = f"Tonal mid resonance (centroid {f.spectral_centroid_hz:.0f}Hz, flatness {f.spectral_flatness:.2f})"
            return ("tonal_resonance_bell", "Tonal Ring / Bowed Resonance", "hummm-riiiing", desc, conf, expl)
        if f.spectral_flatness >= 0.25 or f.periodicity >= 0.22:
            conf = 0.76
            desc = (
                f"Textured mid-range rasp/filing friction around {f.spectral_centroid_hz:.0f} Hz "
                f"({f.duration_sec:.2f}s, {stereo_txt}, {f.peak_db:.1f} dBFS)"
            )
            expl = f"Mid-band textured friction (centroid {f.spectral_centroid_hz:.0f}Hz, flatness {f.spectral_flatness:.2f})"
            return ("metal_scrape_rasp", "Wood / Metal Rasp / Filing", "shhhk-shhhk", desc, conf, expl)
        conf = 0.72
        desc = (
            f"Mid-frequency wood/body tone at {f.spectral_centroid_hz:.0f} Hz "
            f"({f.duration_sec:.2f}s, {stereo_txt}, {f.peak_db:.1f} dBFS)"
        )
        expl = f"Mid-band resonant burst ({f.spectral_centroid_hz:.0f}Hz)"
        return ("percussive_click_snap", "Crisp Click / Snap / Wood Tap", "clack!", desc, conf, expl)

    # 7. TEXTURE / SUSTAINED BED LAYER
    # Distinguish crackling fire, steam quench hiss, rain downpour, grinding wheel, wind drone, sub furnace hum
    if f.crackle_index >= 0.28 and (sub_e + body_e + mid_e) >= 0.25:
        conf = min(0.92, 0.74 + f.crackle_index * 0.20)
        desc = (
            f"Warm hearth/fire bed with crisp high-band ember crackles (centroid {f.spectral_centroid_hz:.0f} Hz, "
            f"crackle index {f.crackle_index:.2f}, {f.duration_sec:.2f}s, {stereo_txt}, {f.rms_db:.1f} dBFS)"
        )
        expl = f"Sustained low-mid warmth + impulsive high crackles (crackle_index={f.crackle_index:.2f})"
        return ("crackling_fire_embers", "Crackling Fire / Embers", "crackle-pop", desc, conf, expl)

    if (air_e + metal_e) >= 0.55:
        if air_e < 0.08 and f.spectral_flatness < 0.18:
            conf = 0.80
            desc = (
                f"Sustained metallic/tonal ring centered at {f.spectral_centroid_hz / 1000.0:.2f} kHz "
                f"({f.duration_sec:.2f}s, {stereo_txt}, {f.rms_db:.1f} dBFS)"
            )
            expl = f"Presence-band tonal resonance (metal={metal_e*100:.0f}%, air={air_e*100:.0f}%, flatness {f.spectral_flatness:.2f})"
            return ("tonal_resonance_bell", "Tonal Ring / Bowed Resonance", "hummm-riiiing", desc, conf, expl)
        if air_e >= 0.12 and f.attack_ms < 250.0 and f.decay_ms > f.attack_ms * 2.0 and f.rms_db > -28.0:
            conf = 0.84
            desc = (
                f"Intense high-frequency steam/sizzle hiss centered at {f.spectral_centroid_hz / 1000.0:.2f} kHz "
                f"({f.duration_sec:.2f}s, {stereo_txt}, {f.rms_db:.1f} dBFS)"
            )
            expl = f"Air+presence dominated ({(air_e + metal_e)*100:.0f}%), decaying broadband hiss"
            return ("steam_quench_hiss", "Steam Quench / Sizzling Hiss", "TSSSSSHHHHH", desc, conf, expl)
        if f.periodicity >= 0.30 or f.hnr_db >= 2.5:
            conf = 0.80
            desc = (
                f"Continuous abrasive grinding/honing whir at {f.spectral_centroid_hz / 1000.0:.2f} kHz "
                f"({f.duration_sec:.2f}s, {stereo_txt}, {f.rms_db:.1f} dBFS)"
            )
            expl = f"High-band continuous noise with mechanical periodicity={f.periodicity:.2f}"
            return ("grinding_wheel_whir", "Grinding Wheel / Abrasive Whir", "zzzzh-shhhhh", desc, conf, expl)
        conf = 0.83
        desc = (
            f"Steady broadband rain/water wash centered at {f.spectral_centroid_hz / 1000.0:.2f} kHz "
            f"({f.duration_sec:.2f}s, {stereo_txt}, {f.rms_db:.1f} dBFS)"
        )
        expl = f"Steady broadband air+presence noise (flatness {f.spectral_flatness:.2f}, share {(air_e+metal_e)*100:.0f}%)"
        return ("rain_downpour", "Rain / Water Patter", "shhhh-pitter-patter", desc, conf, expl)

    if (sub_e + body_e) >= 0.65 and f.spectral_centroid_hz < 320.0:
        conf = 0.82
        desc = (
            f"Deep sustained sub-bass drone / furnace rumble at {f.spectral_centroid_hz:.0f} Hz "
            f"({f.duration_sec:.2f}s, {stereo_txt}, {f.rms_db:.1f} dBFS)"
        )
        expl = f"Sustained low-frequency bed (sub+body={(sub_e+body_e)*100:.0f}%, centroid {f.spectral_centroid_hz:.0f}Hz)"
        return ("sub_ambient_drone", "Low Sub Drone / Furnace Hum", "hummmm-mmmm", desc, conf, expl)

    if f.hnr_db >= 5.0 and mid_e >= 0.45 and f.spectral_flatness < 0.20:
        conf = 0.78
        desc = (
            f"Sustained harmonic vocal/ambient tone around {f.spectral_centroid_hz:.0f} Hz "
            f"({f.duration_sec:.2f}s, HNR {f.hnr_db:.1f} dB, {stereo_txt})"
        )
        expl = f"Harmonic mid-band sustain (HNR {f.hnr_db:.1f}dB, mid={mid_e*100:.0f}%)"
        return ("vocal_chant_speech", "Vocal / Chant / Speech", "ahhh / voice", desc, conf, expl)

    # Default atmospheric wind / airflow drone
    conf = 0.79
    desc = (
        f"Sweeping atmospheric wind / airflow bed around {f.spectral_centroid_hz:.0f} Hz "
        f"({f.duration_sec:.2f}s, {stereo_txt}, {f.rms_db:.1f} dBFS)"
    )
    expl = f"Sustained mid-low atmospheric airflow (centroid {f.spectral_centroid_hz:.0f}Hz, flatness {f.spectral_flatness:.2f})"
    return ("wind_atmospheric_drone", "Wind / Atmospheric Drone", "whoooosh-hummm", desc, conf, expl)


def _try_neural_enrichment(
    events: List[ClassifiedEvent],
    mono_16k: Optional[np.ndarray],
    logger: logging.Logger,
) -> None:
    """Optional HuggingFace AudioSet AST enrichment (gracefully skipped if unavailable)."""
    if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
        logger.info("stage=neural_enrich status=skipped reason=transformers_or_torch_not_installed")
        return
    if mono_16k is None or mono_16k.size == 0:
        logger.info("stage=neural_enrich status=skipped reason=no_16k_audio")
        return
    try:
        from transformers import pipeline  # type: ignore

        with trace_stage(logger, "neural_enrich", events=len(events)):
            clf = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593")
            for ev in events[:40]:
                if ev.layer_tag == "VACUUM":
                    continue
                i0 = max(0, int(ev.start_sec * 16000))
                i1 = min(mono_16k.size, max(i0 + 1600, int(ev.end_sec * 16000)))
                preds = clf({"array": mono_16k[i0:i1], "sampling_rate": 16000}, top_k=1)
                if preds:
                    ev.neural_label = str(preds[0]["label"])
                    ev.neural_confidence = float(preds[0]["score"])
    except Exception as exc:
        logger.warning(f"stage=neural_enrich status=fallback error={type(exc).__name__}:{exc}")


def _try_gemini_enrichment(
    events: List[ClassifiedEvent],
    logger: logging.Logger,
) -> None:
    """Optional Gemini semantic polish (gracefully skipped if GEMINI_API_KEY is unset)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.info("stage=gemini_enrich status=skipped reason=GEMINI_API_KEY_not_set")
        return
    try:
        import urllib.request

        with trace_stage(logger, "gemini_enrich", events=len(events)):
            compact = [
                {
                    "id": e.event_id,
                    "t": f"{e.start_sec:.2f}-{e.end_sec:.2f}s",
                    "layer": e.layer_tag,
                    "label": e.label,
                    "ono": e.onomatopoeia,
                    "centroid_hz": round(e.features.spectral_centroid_hz),
                    "db": round(e.features.peak_db, 1),
                }
                for e in events[:30]
            ]
            prompt = (
                "Given these acoustic sound events detected from a film audio track, return a JSON array of "
                'objects {"id": int, "refined_label": str} giving ultra-vivid foley names. Input:\n'
                + json.dumps(compact)
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
            body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            start = text.find("[")
            end = text.rfind("]") + 1
            if start != -1 and end > start:
                updates = {int(item["id"]): str(item["refined_label"]) for item in json.loads(text[start:end])}
                for ev in events:
                    if ev.event_id in updates:
                        ev.neural_label = updates[ev.event_id]
                        ev.neural_confidence = 0.85
    except Exception as exc:
        logger.warning(f"stage=gemini_enrich status=fallback error={type(exc).__name__}:{exc}")


def classify_events(
    raw_events: List[RawEvent],
    layers: SeparatedLayers,
    stereo: np.ndarray,
    mono_16k: Optional[np.ndarray] = None,
    use_neural: bool = False,
    use_gemini: bool = False,
    logger: Optional[logging.Logger] = None,
) -> List[ClassifiedEvent]:
    """Extract full acoustic profiles and classify every detected sound event into text + onomatopoeia."""
    log = logger or get_logger("reverse_acapella.classifier")
    classified: List[ClassifiedEvent] = []

    with trace_stage(log, "classify_events", count=len(raw_events), use_neural=use_neural, use_gemini=use_gemini) as meta:
        for idx, raw in enumerate(raw_events, start=1):
            feats = extract_acoustic_features(raw, layers, stereo)
            sound_class, label, ono, desc, conf, expl = _classify_single_local(raw, feats)
            classified.append(
                ClassifiedEvent(
                    event_id=idx,
                    start_sec=raw.start_sec,
                    end_sec=raw.end_sec,
                    duration_sec=max(0.01, raw.end_sec - raw.start_sec),
                    layer_tag=raw.layer_tag,
                    sound_class=sound_class,
                    label=label,
                    onomatopoeia=ono,
                    description=desc,
                    confidence=float(conf),
                    acoustic_explanation=expl,
                    features=feats,
                )
            )

        if use_neural:
            _try_neural_enrichment(classified, mono_16k, log)
        if use_gemini:
            _try_gemini_enrichment(classified, log)

        avg_conf = float(np.mean([e.confidence for e in classified])) if classified else 0.0
        meta["classified"] = len(classified)
        meta["avg_confidence"] = avg_conf

    return classified

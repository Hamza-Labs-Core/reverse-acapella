"""Multi-layer simultaneous sound event detector, vacuum silence drop detector, and swell/whoosh detector."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from reverse_acapella.logging_utils import get_logger, trace_stage
from reverse_acapella.models import RawEvent, SeparatedLayers

EPS = 1e-10

SENSITIVITY_PRESETS: Dict[str, Dict[str, float]] = {
    "low": {
        "onset_sigma": 2.1,
        "min_peak_db": -34.0,
        "prominence_db": 7.5,
        "bed_margin_db": -22.0,
        "swoosh_rise_db": 8.0,
    },
    "medium": {
        "onset_sigma": 1.35,
        "min_peak_db": -40.0,
        "prominence_db": 5.0,
        "bed_margin_db": -28.0,
        "swoosh_rise_db": 5.5,
    },
    "high": {
        "onset_sigma": 0.85,
        "min_peak_db": -46.0,
        "prominence_db": 3.5,
        "bed_margin_db": -34.0,
        "swoosh_rise_db": 4.0,
    },
}

LAYER_PRIORITY = {
    "VACUUM": 0,
    "SUB": 1,
    "IMPACT": 2,
    "STEEL": 3,
    "SWOOSH": 4,
    "TONAL": 5,
    "TEXTURE": 6,
}


def _moving_avg(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or x.size == 0:
        return x.copy()
    k = np.ones(win, dtype=np.float64) / float(win)
    return np.convolve(x.astype(np.float64), k, mode="same").astype(np.float32)


def _db_to_lin(db: np.ndarray) -> np.ndarray:
    return np.power(10.0, db.astype(np.float64) / 20.0)


def _total_env_db(layers: SeparatedLayers) -> np.ndarray:
    power = layers.full_mag.astype(np.float64) ** 2
    power[1:-1, :] *= 2.0
    ms = np.sum(power, axis=0) / (float(layers.n_fft) ** 2 * 0.375)
    return (10.0 * np.log10(np.maximum(ms, 1e-12))).astype(np.float32)


def _band_spectral_flux(mag: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    sel = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(sel):
        return np.zeros(mag.shape[1], dtype=np.float32)
    sub = np.log1p(100.0 * mag[sel, :].astype(np.float64))
    diff = np.diff(sub, axis=1, prepend=sub[:, :1])
    pos = np.maximum(diff, 0.0)
    return np.mean(pos, axis=0).astype(np.float32)


def _frame_spectral_centroid(mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    w = mag.astype(np.float64)
    denom = np.sum(w, axis=0) + EPS
    return (np.sum(w * freqs[:, None], axis=0) / denom).astype(np.float32)


def _frame_stereo_pan(stereo: np.ndarray, hop_length: int, n_frames: int) -> np.ndarray:
    """Compute per-frame stereo pan in [-1, +1]."""
    win = max(hop_length * 2, 1024)
    pan = np.zeros(n_frames, dtype=np.float32)
    n_samples = stereo.shape[1]
    for i in range(n_frames):
        c = i * hop_length
        a = max(0, c - win // 2)
        b = min(n_samples, c + win // 2)
        if b <= a:
            continue
        l_rms = float(np.sqrt(np.mean(stereo[0, a:b].astype(np.float64) ** 2)))
        r_rms = float(np.sqrt(np.mean(stereo[1, a:b].astype(np.float64) ** 2)))
        pan[i] = (r_rms - l_rms) / (r_rms + l_rms + EPS)
    return pan


def _pick_onset_peaks(
    flux: np.ndarray,
    env_db: np.ndarray,
    hop_sec: float,
    min_gap_sec: float,
    sigma_mult: float,
    min_peak_db: float,
    prominence_db: float,
) -> List[int]:
    """Adaptive spectral-flux peak picker gated by band loudness and local prominence."""
    n = flux.size
    if n < 3:
        return []
    win = max(5, int(round(0.35 / hop_sec)) | 1)
    local_mean = _moving_avg(flux, win)
    local_std = np.sqrt(np.maximum(_moving_avg((flux - local_mean) ** 2, win), 1e-10))
    thresh = local_mean + sigma_mult * local_std
    global_floor = float(np.median(flux) + 0.5 * np.std(flux))
    thresh = np.maximum(thresh, global_floor)

    min_gap_frames = max(1, int(round(min_gap_sec / hop_sec)))
    lookback = max(2, int(round(0.18 / hop_sec)))
    lookahead = max(2, int(round(0.08 / hop_sec)))

    candidates: List[Tuple[float, int]] = []
    for i in range(1, n - 1):
        if flux[i] > thresh[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            # Check peak dB in immediate neighborhood of onset
            pk_win_end = min(n, i + lookahead + 1)
            local_pk_db = float(np.max(env_db[i:pk_win_end]))
            if local_pk_db < min_peak_db:
                continue
            pre_start = max(0, i - lookback)
            pre_min_db = float(np.min(env_db[pre_start : i + 1]))
            # Allow onset at very beginning of file (frame < 5) even if pre_min is near peak
            if i >= 5 and (local_pk_db - pre_min_db) < prominence_db:
                continue
            candidates.append((float(flux[i]), i))

    # Non-maximum suppression within min_gap_frames (prefer stronger flux peaks)
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: List[int] = []
    for _, idx in candidates:
        if all(abs(idx - s) >= min_gap_frames for s in selected):
            selected.append(idx)
    selected.sort()
    return selected


def _trace_event_bounds(
    onset_idx: int,
    next_onset_idx: Optional[int],
    env_db: np.ndarray,
    hop_sec: float,
    min_dur_sec: float,
    max_dur_sec: float,
    decay_drop_db: float = 18.0,
) -> Tuple[int, int, int, float]:
    """Trace attack start, peak index, and decay end for a transient/resonant event."""
    n = env_db.size
    # Walk slightly backward to find true attack foot (up to 60 ms)
    back_limit = max(0, onset_idx - int(round(0.06 / hop_sec)))
    start_idx = onset_idx
    for j in range(onset_idx, back_limit, -1):
        if env_db[j - 1] <= env_db[j] - 0.5:
            start_idx = j - 1
        else:
            break

    # Find peak within 160 ms after onset
    pk_end = min(n, onset_idx + max(2, int(round(0.16 / hop_sec))))
    if next_onset_idx is not None:
        pk_end = min(pk_end, max(onset_idx + 1, next_onset_idx))
    peak_idx = onset_idx + int(np.argmax(env_db[onset_idx:pk_end]))
    peak_db = float(env_db[peak_idx])

    # Walk forward until decay drops by decay_drop_db or next onset begins
    max_end = min(n - 1, start_idx + int(round(max_dur_sec / hop_sec)))
    if next_onset_idx is not None:
        max_end = min(max_end, max(peak_idx + 1, next_onset_idx - 1))

    stop_db = max(peak_db - decay_drop_db, -58.0)
    end_idx = peak_idx + 1
    below_run = 0
    for j in range(peak_idx + 1, max_end + 1):
        end_idx = j
        if env_db[j] < stop_db:
            below_run += 1
            if below_run >= 3:
                break
        else:
            below_run = 0

    min_frames = max(2, int(round(min_dur_sec / hop_sec)))
    if end_idx - start_idx < min_frames:
        end_idx = min(n - 1, start_idx + min_frames)
    return start_idx, peak_idx, end_idx, peak_db


def _detect_vacuum_drops(
    total_env_db: np.ndarray,
    times: np.ndarray,
    hop_sec: float,
    min_event_sec: float,
) -> List[RawEvent]:
    """Detect abrupt Vacuum Silence Drops (>= 9 dB rapid drop into quiet pocket)."""
    n = total_env_db.size
    if n < 10:
        return []
    smooth_db = _moving_avg(total_env_db, max(2, int(round(0.032 / hop_sec))))
    lookback = max(3, int(round(0.25 / hop_sec)))
    min_pocket_frames = max(3, int(round(max(min_event_sec, 0.08) / hop_sec)))

    events: List[RawEvent] = []
    i = lookback
    while i < n - min_pocket_frames:
        prev_peak = float(np.max(smooth_db[max(0, i - lookback) : i]))
        drop = prev_peak - float(smooth_db[i])
        if prev_peak >= -38.0 and drop >= 9.0:
            # Verify drop happened rapidly (within <= 250ms from prev_peak)
            pk_rel = int(np.argmax(smooth_db[max(0, i - lookback) : i]))
            pk_idx = max(0, i - lookback) + pk_rel
            if (i - pk_idx) * hop_sec > 0.26:
                i += 1
                continue

            # Measure quiet pocket duration where level stays >= 9 dB below prev_peak
            j = i
            while j < n and (prev_peak - float(smooth_db[j])) >= 9.0:
                j += 1

            pocket_len = j - i
            if pocket_len >= min_pocket_frames:
                trough_slice = smooth_db[i:j]
                trough_db = float(np.min(trough_slice))
                max_drop_db = prev_peak - trough_db

                # Distinguish true dramatic silence drop from tail fadeout at end of file:
                # Accept if sound recovers after pocket OR drop is ultra-steep (>= 15 dB) and pocket isn't trailing silence
                recovers = j < n - 2 and (float(np.max(smooth_db[j : min(n, j + lookback)])) - trough_db >= 6.0)
                sharp_cutoff = max_drop_db >= 15.0 and ((i - pk_idx) * hop_sec <= 0.14) and (j < n - 1)
                if recovers or sharp_cutoff:
                    t0 = float(times[i])
                    t1 = float(times[min(n - 1, j)])
                    pk_t = float(times[i + int(np.argmin(trough_slice))])
                    events.append(
                        RawEvent(
                            layer_tag="VACUUM",
                            start_sec=t0,
                            end_sec=t1,
                            peak_sec=pk_t,
                            peak_db=trough_db,
                            salience=min(1.0, 0.72 + max_drop_db / 60.0),
                            source_band="full_band",
                            vacuum_drop_db=float(max_drop_db),
                            envelope_hint="drop",
                        )
                    )
                    i = j + 2
                    continue
        i += 1
    return events


def _detect_swooshes_and_risers(
    layers: SeparatedLayers,
    stereo: np.ndarray,
    total_env_db: np.ndarray,
    centroid_hz: np.ndarray,
    pan_curve: np.ndarray,
    preset: Dict[str, float],
    min_event_sec: float,
) -> List[RawEvent]:
    """Detect air whooshes, blade swooshes, and tension risers via smooth envelope + centroid/pan sweeps."""
    hop_sec = layers.hop_length / float(layers.sr)
    n = total_env_db.size
    if n < 12:
        return []

    # Broadband non-sub envelope (mid + metal + air)
    lin_mid = _db_to_lin(layers.band_envelopes_db["mid_voice_wood"]) ** 2
    lin_met = _db_to_lin(layers.band_envelopes_db["metal_presence"]) ** 2
    lin_air = _db_to_lin(layers.band_envelopes_db["air_friction"]) ** 2
    upper_db = 10.0 * np.log10(np.maximum(lin_mid + lin_met + lin_air, 1e-12))

    # Smooth ~80ms to trace swell shape
    smooth_win = max(3, int(round(0.08 / hop_sec)) | 1)
    env_smooth = _moving_avg(upper_db, smooth_win)
    global_peak = float(np.max(env_smooth))
    if global_peak < preset["min_peak_db"]:
        return []

    # Find local swell maxima
    min_gap = max(4, int(round(0.35 / hop_sec)))
    peaks: List[Tuple[float, int]] = []
    for i in range(2, n - 2):
        if (
            env_smooth[i] >= preset["min_peak_db"]
            and env_smooth[i] >= env_smooth[i - 1]
            and env_smooth[i] >= env_smooth[i + 1]
            and env_smooth[i] >= env_smooth[i - 2]
            and env_smooth[i] >= env_smooth[i + 2]
        ):
            peaks.append((float(env_smooth[i]), i))

    peaks.sort(key=lambda x: x[0], reverse=True)
    chosen: List[int] = []
    for _, idx in peaks:
        if all(abs(idx - c) >= min_gap for c in chosen):
            chosen.append(idx)
    chosen.sort()

    events: List[RawEvent] = []
    rise_req = preset["swoosh_rise_db"]
    for pk in chosen:
        pk_db = float(env_smooth[pk])
        # Trace left to swell foot (up to 2.5s back)
        max_back = max(0, pk - int(round(2.5 / hop_sec)))
        left = pk
        while left > max_back and env_smooth[left - 1] <= env_smooth[left] + 0.35:
            left -= 1
            if pk_db - env_smooth[left] >= 18.0:
                break

        # Trace right to swell end (up to 2.0s forward)
        max_fwd = min(n - 1, pk + int(round(2.0 / hop_sec)))
        right = pk
        while right < max_fwd and env_smooth[right + 1] <= env_smooth[right] + 0.35:
            right += 1
            if pk_db - env_smooth[right] >= 18.0:
                break

        dur_sec = (right - left) * hop_sec
        attack_sec = (pk - left) * hop_sec
        decay_sec = (right - pk) * hop_sec
        if dur_sec < max(min_event_sec, 0.18):
            continue

        rise_db = pk_db - float(env_smooth[left])
        fall_db = pk_db - float(env_smooth[right])
        if rise_db < rise_req:
            continue

        # Must have genuine swell attack (not an instantaneous drum/anvil impulse)
        # Fast sword slash can have ~45ms attack; impacts have <35ms attack & huge percussive spike
        if attack_sec < 0.045:
            continue

        # Measure centroid sweep & stereo pan sweep across [left, right]
        c_seg = centroid_hz[left : right + 1]
        c_span = float(np.percentile(c_seg, 90) - np.percentile(c_seg, 10)) if c_seg.size >= 4 else 0.0
        p_seg = pan_curve[left : right + 1]
        pan_delta = float(abs(np.mean(p_seg[-max(1, p_seg.size // 4) :]) - np.mean(p_seg[: max(1, p_seg.size // 4)])))

        # Check spectral flatness in event region (whooshes are airy/broadband or sweeping, not pure ringing anvil)
        seg_mag = layers.full_mag[:, left : right + 1].astype(np.float64) + EPS
        geo = np.exp(np.mean(np.log(seg_mag), axis=0))
        arith = np.mean(seg_mag, axis=0)
        flatness = float(np.median(geo / arith))

        # Check sub vs upper balance: pure sub boom shouldn't be labeled swoosh unless upper sweeps strongly
        sub_pk = float(np.max(layers.band_envelopes_db["sub_impact"][left : right + 1]))
        if sub_pk > pk_db + 6.0 and pan_delta < 0.25 and c_span < 700.0:
            continue

        is_riser = (attack_sec >= 0.25) and (fall_db < rise_db * 0.45 or decay_sec < attack_sec * 0.45)
        is_whoosh = (
            (c_span >= 420.0 and attack_sec >= 0.045)
            or (pan_delta >= 0.28 and attack_sec >= 0.045)
            or (flatness >= 0.06 and attack_sec >= 0.075 and rise_db >= rise_req + 2.0)
        )
        if not (is_riser or is_whoosh):
            continue

        hint = "riser" if is_riser else "swell"
        salience = min(1.0, 0.55 + rise_db / 40.0 + pan_delta * 0.25 + min(0.2, c_span / 5000.0))
        events.append(
            RawEvent(
                layer_tag="SWOOSH",
                start_sec=float(layers.times[left]),
                end_sec=float(layers.times[right]),
                peak_sec=float(layers.times[pk]),
                peak_db=pk_db,
                salience=float(salience),
                source_band="air_friction",
                envelope_hint=hint,
            )
        )
    # Deduplicate overlapping SWOOSH events (e.g. multiple local ripples tracing to same swell foot)
    if len(events) > 1:
        events.sort(key=lambda e: e.salience, reverse=True)
        deduped: List[RawEvent] = []
        for ev in events:
            overlaps = False
            for kept in deduped:
                inter = max(0.0, min(ev.end_sec, kept.end_sec) - max(ev.start_sec, kept.start_sec))
                shorter = max(1e-6, min(ev.end_sec - ev.start_sec, kept.end_sec - kept.start_sec))
                if inter / shorter >= 0.45:
                    overlaps = True
                    break
            if not overlaps:
                deduped.append(ev)
        deduped.sort(key=lambda e: e.start_sec)
        events = deduped
    return events


def _detect_sustained_textures(
    layers: SeparatedLayers,
    total_env_db: np.ndarray,
    vacuum_events: List[RawEvent],
    preset: Dict[str, float],
    min_bed_sec: float = 0.45,
    max_chunk_sec: float = 6.5,
) -> List[RawEvent]:
    """Detect sustained continuous beds (fire, rain, wind, steam hiss, furnace hum, sub drone)."""
    hop_sec = layers.hop_length / float(layers.sr)
    n = total_env_db.size
    if n < 10:
        return []

    global_peak = float(np.max(total_env_db))
    bed_thresh = max(-52.0, global_peak + preset["bed_margin_db"])

    # Sustained energy = harmonic + steady broadband floor (using smoothed full envelope)
    smooth_win = max(5, int(round(0.16 / hop_sec)) | 1)
    # Build sustained envelope from harmonic + smoothed air/mid
    h_power = layers.harmonic_mag.astype(np.float64) ** 2
    h_power[1:-1, :] *= 2.0
    h_ms = np.sum(h_power, axis=0) / (float(layers.n_fft) ** 2 * 0.375)
    h_db = 10.0 * np.log10(np.maximum(h_ms, 1e-12))

    air_smooth = _moving_avg(layers.band_envelopes_db["air_friction"], smooth_win)
    mid_smooth = _moving_avg(layers.band_envelopes_db["mid_voice_wood"], smooth_win)
    sub_smooth = _moving_avg(layers.band_envelopes_db["sub_impact"], smooth_win)
    bed_env = np.maximum(np.maximum(_moving_avg(h_db, smooth_win), air_smooth), np.maximum(mid_smooth - 3.0, sub_smooth - 3.0))

    active = bed_env >= bed_thresh
    # Carve out vacuum drop pockets so beds cleanly pause during vacuum silence
    for v in vacuum_events:
        i0 = int(round(v.start_sec / hop_sec))
        i1 = int(round(v.end_sec / hop_sec))
        active[max(0, i0) : min(n, i1 + 1)] = False

    # Close tiny gaps (< 150ms) inside continuous beds
    gap_frames = max(1, int(round(0.15 / hop_sec)))
    idx = 0
    while idx < n:
        if not active[idx]:
            j = idx
            while j < n and not active[j]:
                j += 1
            if idx > 0 and j < n and (j - idx) <= gap_frames:
                active[idx:j] = True
            idx = j
        else:
            idx += 1

    # Extract contiguous runs
    events: List[RawEvent] = []
    min_frames = max(4, int(round(min_bed_sec / hop_sec)))
    max_frames = max(min_frames + 1, int(round(max_chunk_sec / hop_sec)))

    i = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            if (j - i) >= min_frames:
                # Split very long continuous beds into readable chunks
                c0 = i
                while c0 < j:
                    c1 = min(j, c0 + max_frames)
                    if j - c1 < min_frames:
                        c1 = j
                    seg = bed_env[c0:c1]
                    # Check that it's actually sustained (median close to p90, or air/mid/sub present across >=60% of segment)
                    # Check if segment is purely a monotonically decaying reverb/ring tail of an impulse
                    q1_med = float(np.median(seg[: max(2, seg.size // 4)]))
                    q4_med = float(np.median(seg[-max(2, seg.size // 4) :]))
                    is_monotone_decay_tail = (q1_med - q4_med) > 12.0 and float(np.max(seg)) == float(
                        np.max(seg[: max(3, seg.size // 4)])
                    )
                    if is_monotone_decay_tail:
                        c0 = c1
                        continue
                    p50 = float(np.median(seg))
                    p90 = float(np.percentile(seg, 90))
                    if p50 >= bed_thresh - 4.0 and (p90 - p50) <= 18.0:
                        pk_rel = int(np.argmax(seg))
                        # Identify dominant band in this bed
                        band_meds = {
                            b: float(np.median(layers.band_envelopes_db[b][c0:c1]))
                            for b in layers.band_envelopes_db
                        }
                        dom_band = max(band_meds, key=band_meds.get)
                        events.append(
                            RawEvent(
                                layer_tag="TEXTURE",
                                start_sec=float(layers.times[c0]),
                                end_sec=float(layers.times[min(n - 1, c1 - 1)]),
                                peak_sec=float(layers.times[c0 + pk_rel]),
                                peak_db=float(np.max(total_env_db[c0:c1])),
                                salience=min(0.92, 0.50 + max(0.0, (p50 + 50.0) / 80.0)),
                                source_band=dom_band,
                                envelope_hint="sustained",
                            )
                        )
                    c0 = c1
            i = j
        else:
            i += 1
    return events


def detect_events(
    layers: SeparatedLayers,
    stereo: np.ndarray,
    min_event_ms: int = 80,
    sensitivity: str = "medium",
    max_events: int = 250,
    logger: Optional[logging.Logger] = None,
) -> List[RawEvent]:
    """Detect individual sound events across all physical & temporal layers simultaneously."""
    log = logger or get_logger("reverse_acapella.detector")
    preset = SENSITIVITY_PRESETS.get(sensitivity.lower(), SENSITIVITY_PRESETS["medium"])
    min_event_sec = max(0.04, min_event_ms / 1000.0)
    hop_sec = layers.hop_length / float(layers.sr)
    n_frames = layers.times.size

    with trace_stage(
        log,
        "detect_events",
        sensitivity=sensitivity,
        min_event_ms=min_event_ms,
        max_events=max_events,
        frames=n_frames,
    ) as meta:
        total_env_db = _total_env_db(layers)
        centroid_hz = _frame_spectral_centroid(layers.full_mag, layers.freqs)
        pan_curve = _frame_stereo_pan(stereo, layers.hop_length, n_frames)

        # 1. Vacuum Silence Drops
        vacuum_events = _detect_vacuum_drops(total_env_db, layers.times, hop_sec, min_event_sec)

        # 2. Swooshes / Whooshes / Risers
        swoosh_events = _detect_swooshes_and_risers(
            layers, stereo, total_env_db, centroid_hz, pan_curve, preset, min_event_sec
        )

        # 3. Sub-Impact Transients (<90 Hz)
        global_peak_db = float(np.max(total_env_db)) if total_env_db.size > 0 else -60.0
        sub_flux = _band_spectral_flux(layers.full_mag, layers.freqs, 20.0, 95.0)
        sub_env = layers.band_envelopes_db["sub_impact"]
        sub_min_pk = max(preset["min_peak_db"], global_peak_db - 22.0)
        sub_peaks = _pick_onset_peaks(
            sub_flux,
            sub_env,
            hop_sec=hop_sec,
            min_gap_sec=max(0.16, min_event_sec),
            sigma_mult=preset["onset_sigma"] + 0.15,
            min_peak_db=sub_min_pk,
            prominence_db=preset["prominence_db"] + 1.0,
        )
        sub_events: List[RawEvent] = []
        for idx_pos, onset in enumerate(sub_peaks):
            nxt = sub_peaks[idx_pos + 1] if idx_pos + 1 < len(sub_peaks) else None
            s_i, pk_i, e_i, pk_db = _trace_event_bounds(
                onset, nxt, sub_env, hop_sec, min_event_sec, max_dur_sec=2.5, decay_drop_db=18.0
            )
            # Gate out weak sub leakage from loud higher-frequency sounds
            tot_pk = float(np.max(total_env_db[s_i : min(n_frames, e_i + 1)]))
            if pk_db < tot_pk - 14.0:
                continue
            sal = min(1.0, 0.55 + max(0.0, (pk_db + 45.0) / 50.0))
            sub_events.append(
                RawEvent(
                    layer_tag="SUB",
                    start_sec=float(layers.times[s_i]),
                    end_sec=float(layers.times[e_i]),
                    peak_sec=float(layers.times[pk_i]),
                    peak_db=pk_db,
                    salience=float(sal),
                    source_band="sub_impact",
                    envelope_hint="impulsive",
                )
            )

        # 4. Drum / Body Percussive Layer (90-300 Hz)
        body_flux = _band_spectral_flux(layers.percussive_mag, layers.freqs, 90.0, 320.0)
        body_env = layers.band_envelopes_db["drum_body"]
        body_peaks = _pick_onset_peaks(
            body_flux,
            body_env,
            hop_sec=hop_sec,
            min_gap_sec=max(0.11, min_event_sec),
            sigma_mult=preset["onset_sigma"],
            min_peak_db=preset["min_peak_db"],
            prominence_db=preset["prominence_db"],
        )
        impact_events: List[RawEvent] = []
        for idx_pos, onset in enumerate(body_peaks):
            nxt = body_peaks[idx_pos + 1] if idx_pos + 1 < len(body_peaks) else None
            s_i, pk_i, e_i, pk_db = _trace_event_bounds(
                onset, nxt, body_env, hop_sec, min_event_sec, max_dur_sec=1.8, decay_drop_db=18.0
            )
            t0 = float(layers.times[s_i])
            # Skip redundant duplicate if a much stronger SUB boom started at the exact same instant
            sub_at_pk = float(sub_env[pk_i])
            if any(abs(se.start_sec - t0) < 0.06 for se in sub_events) and sub_at_pk > pk_db + 4.5:
                continue
            # Also skip if it's purely the attack of a slow swoosh
            if any(sw.start_sec <= t0 <= sw.end_sec and (sw.peak_sec - sw.start_sec) > 0.12 for sw in swoosh_events):
                if pk_db < float(np.max(layers.band_envelopes_db["mid_voice_wood"][s_i : e_i + 1])) - 4.0:
                    continue
            sal = min(1.0, 0.50 + max(0.0, (pk_db + 45.0) / 50.0))
            impact_events.append(
                RawEvent(
                    layer_tag="IMPACT",
                    start_sec=t0,
                    end_sec=float(layers.times[e_i]),
                    peak_sec=float(layers.times[pk_i]),
                    peak_db=pk_db,
                    salience=float(sal),
                    source_band="drum_body",
                    envelope_hint="impulsive",
                )
            )

        # 5. Metallic / Clash / Presence Layer (2000-6500 Hz)
        steel_flux = _band_spectral_flux(layers.full_mag, layers.freqs, 1800.0, 6800.0)
        steel_env = layers.band_envelopes_db["metal_presence"]
        steel_peaks = _pick_onset_peaks(
            steel_flux,
            steel_env,
            hop_sec=hop_sec,
            min_gap_sec=max(0.11, min_event_sec),
            sigma_mult=preset["onset_sigma"],
            min_peak_db=preset["min_peak_db"] - 2.0,
            prominence_db=preset["prominence_db"],
        )
        steel_events: List[RawEvent] = []
        for idx_pos, onset in enumerate(steel_peaks):
            nxt = steel_peaks[idx_pos + 1] if idx_pos + 1 < len(steel_peaks) else None
            s_i, pk_i, e_i, pk_db = _trace_event_bounds(
                onset, nxt, steel_env, hop_sec, min_event_sec, max_dur_sec=2.4, decay_drop_db=20.0
            )
            t0 = float(layers.times[s_i])
            # Ensure metallic band has genuine presence (not muffled low drum bleed)
            tot_pk = float(np.max(total_env_db[s_i : min(n_frames, e_i + 1)]))
            if pk_db < tot_pk - 16.0:
                continue
            # Avoid duplicating a pure swoosh swell as steel transient
            if any(abs(sw.peak_sec - float(layers.times[pk_i])) < 0.15 and (float(layers.times[pk_i]) - t0) > 0.08 for sw in swoosh_events):
                continue
            sal = min(1.0, 0.56 + max(0.0, (pk_db + 45.0) / 50.0))
            steel_events.append(
                RawEvent(
                    layer_tag="STEEL",
                    start_sec=t0,
                    end_sec=float(layers.times[e_i]),
                    peak_sec=float(layers.times[pk_i]),
                    peak_db=pk_db,
                    salience=float(sal),
                    source_band="metal_presence",
                    envelope_hint="impulsive",
                )
            )

        # 6. Mid / Tonal / Vocal / Wood / Rasp Layer (300-2000 Hz)
        mid_flux = _band_spectral_flux(layers.harmonic_mag, layers.freqs, 300.0, 2000.0)
        mid_env = layers.band_harm_envelopes_db["mid_voice_wood"]
        mid_peaks = _pick_onset_peaks(
            mid_flux,
            mid_env,
            hop_sec=hop_sec,
            min_gap_sec=max(0.20, min_event_sec),
            sigma_mult=preset["onset_sigma"] + 0.15,
            min_peak_db=preset["min_peak_db"],
            prominence_db=preset["prominence_db"],
        )
        tonal_events: List[RawEvent] = []
        for idx_pos, onset in enumerate(mid_peaks):
            nxt = mid_peaks[idx_pos + 1] if idx_pos + 1 < len(mid_peaks) else None
            s_i, pk_i, e_i, pk_db = _trace_event_bounds(
                onset, nxt, mid_env, hop_sec, max(min_event_sec, 0.12), max_dur_sec=3.0, decay_drop_db=16.0
            )
            t0 = float(layers.times[s_i])
            # Only emit TONAL if mid harmonic band is genuinely prominent relative to sub/steel
            sub_l = float(sub_env[pk_i])
            steel_l = float(steel_env[pk_i])
            if pk_db < max(sub_l, steel_l) - 6.0:
                continue
            sal = min(1.0, 0.48 + max(0.0, (pk_db + 45.0) / 55.0))
            tonal_events.append(
                RawEvent(
                    layer_tag="TONAL",
                    start_sec=t0,
                    end_sec=float(layers.times[e_i]),
                    peak_sec=float(layers.times[pk_i]),
                    peak_db=pk_db,
                    salience=float(sal),
                    source_band="mid_voice_wood",
                    envelope_hint="sustained",
                )
            )

        # 7. Sustained Texture / Bed / Ambience Layer
        texture_events = _detect_sustained_textures(
            layers, total_env_db, vacuum_events, preset, min_bed_sec=max(0.42, min_event_sec * 3.0)
        )

        # Combine all layers (preserving simultaneous multi-layer events!)
        all_events = (
            vacuum_events
            + sub_events
            + impact_events
            + steel_events
            + swoosh_events
            + tonal_events
            + texture_events
        )

        # Fallback: if clip has audible energy but yielded zero events, create a single global texture/impact event
        if not all_events and float(np.max(total_env_db)) > -65.0:
            pk_i = int(np.argmax(total_env_db))
            dom_band = max(layers.band_stats, key=lambda b: layers.band_stats[b]["energy_share"])
            fallback_tag = {
                "sub_impact": "SUB",
                "drum_body": "IMPACT",
                "metal_presence": "STEEL",
                "mid_voice_wood": "TONAL",
                "air_friction": "TEXTURE",
            }.get(dom_band, "TEXTURE")
            all_events.append(
                RawEvent(
                    layer_tag=fallback_tag,
                    start_sec=0.0,
                    end_sec=float(layers.times[-1]) if n_frames > 0 else 0.1,
                    peak_sec=float(layers.times[pk_i]),
                    peak_db=float(total_env_db[pk_i]),
                    salience=0.6,
                    source_band=dom_band,
                    envelope_hint="sustained",
                )
            )

        # Enforce min_event_ms strictly (except vacuum drops already >= 80ms)
        filtered = [e for e in all_events if (e.end_sec - e.start_sec) >= min_event_sec * 0.85]
        if not filtered and all_events:
            filtered = all_events

        # Cap to max_events using round-robin stratified selection across active layers
        # so no single loud layer (e.g., SUB clamped at salience=1.0) can starve other layers!
        if len(filtered) > max_events:
            by_layer: Dict[str, List[RawEvent]] = {}
            for ev in filtered:
                by_layer.setdefault(ev.layer_tag, []).append(ev)
            layer_queues: List[List[RawEvent]] = []
            for tag in sorted(by_layer.keys(), key=lambda t: LAYER_PRIORITY.get(t, 9)):
                evs_sorted = sorted(
                    by_layer[tag],
                    key=lambda x: (x.salience, x.peak_db, x.end_sec - x.start_sec),
                    reverse=True,
                )
                layer_queues.append(evs_sorted)
            kept: List[RawEvent] = []
            pos = 0
            while len(kept) < max_events:
                added_any = False
                for q in layer_queues:
                    if pos < len(q):
                        kept.append(q[pos])
                        added_any = True
                        if len(kept) >= max_events:
                            break
                if not added_any:
                    break
                pos += 1
            filtered = kept

        filtered.sort(key=lambda e: (round(e.start_sec, 4), LAYER_PRIORITY.get(e.layer_tag, 9)))

        counts = {}
        for e in filtered:
            counts[e.layer_tag] = counts.get(e.layer_tag, 0) + 1
        meta["total_events"] = len(filtered)
        meta["layer_counts"] = counts

    return filtered

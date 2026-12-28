"""High-level Reverse Acapella analysis pipeline combining ingest -> separate -> detect -> classify -> export."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from reverse_acapella.classifier import classify_events
from reverse_acapella.detector import detect_events
from reverse_acapella.formatters import export_all_formats
from reverse_acapella.ingest import load_media
from reverse_acapella.logging_utils import get_logger, trace_stage
from reverse_acapella.models import AnalysisResult, ClassifiedEvent, LoadedAudio, SeparatedLayers
from reverse_acapella.separator import separate_layers
from reverse_acapella.speech import audit_speech


def _build_global_summary(
    loaded: LoadedAudio,
    layers: SeparatedLayers,
    events: List[ClassifiedEvent],
) -> Dict[str, Any]:
    layer_counts: Dict[str, int] = {}
    class_counts: Dict[str, int] = {}
    for ev in events:
        layer_counts[ev.layer_tag] = layer_counts.get(ev.layer_tag, 0) + 1
        class_counts[ev.sound_class] = class_counts.get(ev.sound_class, 0) + 1

    band_shares = {k: round(float(v["energy_share"]), 4) for k, v in layers.band_stats.items()}
    dominant_band = max(band_shares, key=band_shares.get) if band_shares else "unknown"

    # Global stereo width
    l_ch = loaded.stereo_48k[0].astype(np.float64)
    r_ch = loaded.stereo_48k[1].astype(np.float64)
    mid_e = float(np.mean((0.5 * (l_ch + r_ch)) ** 2))
    side_e = float(np.mean((0.5 * (l_ch - r_ch)) ** 2))
    stereo_width = float(np.clip(np.sqrt(side_e / (mid_e + side_e + 1e-12)) * 1.4142, 0.0, 1.0))

    # Global percussive vs harmonic energy share
    p_e = float(np.mean(layers.percussive.astype(np.float64) ** 2))
    h_e = float(np.mean(layers.harmonic.astype(np.float64) ** 2))
    perc_share = float(p_e / (p_e + h_e + 1e-12))

    # Mean spectral centroid
    mean_mag = np.mean(layers.full_mag.astype(np.float64), axis=1)
    global_centroid_hz = float(np.sum(mean_mag * layers.freqs) / (np.sum(mean_mag) + 1e-12))

    avg_conf = float(np.mean([e.confidence for e in events])) if events else 0.0

    return {
        "duration_sec": round(float(loaded.metadata.duration_sec), 4),
        "peak_db": round(float(loaded.peak_db), 2),
        "rms_db": round(float(loaded.rms_db), 2),
        "dynamic_crest_db": round(float(loaded.peak_db - loaded.rms_db), 2),
        "global_spectral_centroid_hz": round(global_centroid_hz, 1),
        "global_stereo_width": round(stereo_width, 4),
        "percussive_energy_share": round(perc_share, 4),
        "harmonic_energy_share": round(1.0 - perc_share, 4),
        "dominant_band": dominant_band,
        "band_energy_shares": band_shares,
        "band_stats": {
            k: {sk: round(float(sv), 4) for sk, sv in v.items()} for k, v in layers.band_stats.items()
        },
        "total_events": len(events),
        "layer_counts": layer_counts,
        "sound_class_counts": class_counts,
        "average_confidence": round(avg_conf, 4),
    }


def analyze_audio(
    loaded: LoadedAudio,
    min_event_ms: int = 80,
    sensitivity: str = "medium",
    max_events: int = 250,
    use_neural: bool = False,
    use_gemini: bool = False,
    use_demucs: bool = False,
    logger: Optional[logging.Logger] = None,
) -> AnalysisResult:
    """Run full Reverse Acapella decomposition on an in-memory LoadedAudio object."""
    log = logger or get_logger("reverse_acapella.pipeline")
    with trace_stage(log, "analyze_audio", file=loaded.metadata.filename) as meta:
        layers = separate_layers(
            loaded.stereo_48k,
            sr=loaded.sr_stereo,
            use_demucs=use_demucs,
            logger=log,
        )
        raw_events = detect_events(
            layers,
            loaded.stereo_48k,
            min_event_ms=min_event_ms,
            sensitivity=sensitivity,
            max_events=max_events,
            logger=log,
        )
        classified = classify_events(
            raw_events,
            layers,
            loaded.stereo_48k,
            mono_16k=loaded.mono_16k,
            use_neural=use_neural,
            use_gemini=use_gemini,
            logger=log,
        )
        summary = _build_global_summary(loaded, layers, classified)
        meta["events"] = len(classified)
        meta["dominant_band"] = summary["dominant_band"]

    return AnalysisResult(
        loaded=loaded,
        layers=layers,
        events=classified,
        summary=summary,
    )


def apply_speech_spans(result: AnalysisResult, spans: List[tuple], share: float = 0.6) -> None:
    """Set aside sound events that lie mostly (>= `share` of their length) inside speech.

    The heuristic classifier reads a voice as drums, whooshes or fire; those events go to
    `result.events_in_speech`. Long beds that only overlap the speech in part stay in the timeline.
    """
    def overlap(a0: float, a1: float) -> float:
        return sum(max(0.0, min(a1, b) - max(a0, a)) for a, b in spans)
    kept: List[ClassifiedEvent] = []
    for ev in result.events:
        length = max(1e-6, ev.end_sec - ev.start_sec)
        (result.events_in_speech if overlap(ev.start_sec, ev.end_sec) / length >= share else kept).append(ev)
    result.events = kept
    counts: Dict[str, int] = {}
    for ev in kept:
        counts[ev.layer_tag] = counts.get(ev.layer_tag, 0) + 1
    result.summary["layer_counts"] = counts
    result.summary["total_events"] = len(kept)
    result.summary["events_in_speech"] = len(result.events_in_speech)


def analyze_file(
    input_path: str | Path,
    out_dir: Optional[str | Path] = None,
    min_event_ms: int = 80,
    sensitivity: str = "medium",
    max_events: int = 250,
    use_neural: bool = False,
    use_gemini: bool = False,
    use_demucs: bool = False,
    fps: int = 30,
    write_outputs: bool = True,
    verbose: bool = False,
    speech: Optional[Dict[str, Any]] = None,
) -> AnalysisResult:
    """End-to-end Reverse Acapella file analyzer with tracing and 4-format export.

    `speech`: keyword arguments for `reverse_acapella.speech.audit_speech` (language, expected, pause_targets,
    pause_tolerance, min_pause, low_confidence, model, whisper_bin, keep_events). When given, the spoken words
    are audited, and sound events inside speech are set aside (in `result.events_in_speech`) so a voice is not
    labelled as a drum or a whoosh, unless keep_events is true.
    """
    in_path = Path(input_path)
    resolved_out = Path(out_dir) if out_dir is not None else in_path.parent / f"{in_path.stem}_reverse_acapella"
    per_run_log = resolved_out / f"{in_path.stem}_trace.log" if write_outputs else None
    log = get_logger("reverse_acapella", per_run_log_path=per_run_log, verbose=verbose)

    with trace_stage(
        log,
        "analyze_file",
        input=str(in_path),
        out_dir=str(resolved_out),
        sensitivity=sensitivity,
        min_event_ms=min_event_ms,
        max_events=max_events,
    ) as meta:
        loaded = load_media(in_path, logger=log)
        result = analyze_audio(
            loaded,
            min_event_ms=min_event_ms,
            sensitivity=sensitivity,
            max_events=max_events,
            use_neural=use_neural,
            use_gemini=use_gemini,
            use_demucs=use_demucs,
            logger=log,
        )
        if speech is not None:
            opts = dict(speech)
            keep = bool(opts.pop("keep_events", False))
            with trace_stage(log, "audit_speech", language=opts.get("language", "ar")) as smeta:
                audit = audit_speech(loaded.mono_16k, loaded.sr_mono, **opts)
                result.speech = audit
                if not keep:
                    apply_speech_spans(result, audit.speech_spans)
                smeta["words"] = len(audit.words)
                smeta["issues"] = len(audit.issues)
        if write_outputs:
            result.output_paths = export_all_formats(result, out_dir=resolved_out, fps=fps, logger=log)
        meta["total_events"] = len(result.events)
        meta["avg_conf"] = result.summary.get("average_confidence", 0.0)

    return result

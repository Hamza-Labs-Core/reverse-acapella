"""Export formatters for Reverse Acapella (.txt script, .json, .srt, Premiere Pro _premiere_markers.csv)."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from reverse_acapella.logging_utils import get_logger, trace_stage
from reverse_acapella.models import AnalysisResult, ClassifiedEvent


def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _fmt_srt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    ms_total = int(round(sec * 1000.0))
    hours, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _fmt_premiere_tc(sec: float, fps: int = 30) -> str:
    sec = max(0.0, float(sec))
    total_frames = int(round(sec * fps))
    frames = total_frames % fps
    total_secs = total_frames // fps
    secs = total_secs % 60
    total_mins = total_secs // 60
    mins = total_mins % 60
    hours = total_mins // 60
    return f"{hours:02d}:{mins:02d}:{secs:02d}:{frames:02d}"


def _short_stereo_tag(ev: ClassifiedEvent) -> str:
    f = ev.features
    if f.pan_motion != "static":
        pos = f.pan_motion
    elif f.stereo_pan < -0.28:
        pos = "L"
    elif f.stereo_pan > 0.28:
        pos = "R"
    else:
        pos = "C"
    w = "wide" if f.stereo_width >= 0.45 else ("stereo" if f.stereo_width >= 0.18 else "mono")
    return f"{pos} ({w})"


def format_reverse_acapella_txt(result: AnalysisResult) -> str:
    """Render cinematic beat-by-beat Reverse Acapella script."""
    meta = result.loaded.metadata
    summary = result.summary
    lines: List[str] = []
    lines.append("=" * 94)
    lines.append("REVERSE ACAPELLA — SOUND-BY-SOUND TEXT TRANSCRIPTION")
    lines.append("=" * 94)
    lines.append(f"Source      : {meta.filename} ({'VIDEO+AUDIO' if meta.has_video else 'AUDIO'})")
    lines.append(f"Path        : {meta.path}")
    lines.append(
        f"Duration    : {meta.duration_sec:.2f}s  |  Input SR: {meta.sample_rate} Hz ({meta.channels}ch, {meta.codec})"
    )
    lines.append(
        f"Loudness    : Peak {result.loaded.peak_db:.1f} dBFS  |  RMS {result.loaded.rms_db:.1f} dBFS  |  "
        f"Events: {len(result.events)}"
    )
    band_shares = summary.get("band_energy_shares", {})
    if band_shares:
        bs_txt = "  ".join(f"{k}={v * 100:.1f}%" for k, v in band_shares.items())
        lines.append(f"Band Energy : {bs_txt}")
    lines.append("-" * 94)
    lines.append("TIMELINE (overlapping layers are listed separately at their exact onset times)")
    lines.append("-" * 94)

    for ev in result.events:
        t_range = f"[{_fmt_mmss(ev.start_sec)} - {_fmt_mmss(ev.end_sec)}]"
        tag = f"[{ev.layer_tag:<7}]"
        stereo = _short_stereo_tag(ev)
        extra_neural = f" | AI: {ev.neural_label}" if ev.neural_label else ""
        lines.append(
            f'{t_range} {tag} "{ev.onomatopoeia}" | {ev.label}{extra_neural} | '
            f"{ev.features.peak_db:.1f} dBFS | {stereo} | conf {ev.confidence:.2f}"
        )
        lines.append(f"                  -> {ev.description}")
        lines.append(f"                     [{ev.acoustic_explanation}]")

    if result.speech is not None:
        lines.extend(_speech_txt(result))
    lines.append("-" * 94)
    lines.append("LAYER BREAKDOWN SUMMARY")
    lines.append("-" * 94)
    layer_counts: Dict[str, int] = summary.get("layer_counts", {})
    for tag in ("SUB", "IMPACT", "STEEL", "SWOOSH", "TONAL", "TEXTURE", "VACUUM"):
        cnt = layer_counts.get(tag, 0)
        if cnt > 0:
            lines.append(f"  [{tag:<7}] : {cnt:3d} event(s)")
    lines.append("=" * 94)
    return "\n".join(lines) + "\n"


def _speech_txt(result: AnalysisResult) -> List[str]:
    sp = result.speech
    out: List[str] = ["-" * 94, f"SPEECH AUDIT ({sp.language}, whisper {sp.model}) : {'OK' if sp.ok else 'ISSUES FOUND'}", "-" * 94]
    if sp.expected:
        out.append(f"  Script : {sp.expected}")
    out.append(f"  Heard  : {sp.transcript}")
    out.append("  Words  : " + "  ".join(f"{w.text}[{w.start_sec:.2f}-{w.end_sec:.2f} p{w.confidence:.2f}]" for w in sp.words))
    pauses = "  ".join(
        f"{p.length_sec:.2f}s at {p.start_sec:.2f}s" + (f" (target {p.target_sec:.2f}s{'' if p.ok else ' ✗'})" if p.target_sec is not None else "")
        for p in sp.pauses
    )
    out.append(f"  Pauses : {pauses or 'none'}")
    for issue in sp.issues:
        out.append(f"  ! {issue}")
    if result.events_in_speech:
        out.append(f"  ({len(result.events_in_speech)} sound event(s) inside speech set aside: the voice, not effects)")
    return out


def format_events_json(result: AnalysisResult) -> str:
    """Serialize complete machine-readable event list + global spectral/dynamic summary."""
    payload = {
        "schema_version": "1.0",
        "tool": "reverse_acapella",
        "source": result.loaded.metadata.to_dict(),
        "summary": result.summary,
        "events": [ev.to_dict() for ev in result.events],
    }
    if result.speech is not None:
        payload["speech"] = result.speech.to_dict()
        payload["events_in_speech"] = [ev.to_dict() for ev in result.events_in_speech]
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def format_sounds_srt(result: AnalysisResult) -> str:
    """Generate SubRip (.srt) subtitle track showing every individual sound as text on screen."""
    blocks: List[str] = []
    for idx, ev in enumerate(result.events, start=1):
        t0 = _fmt_srt_time(ev.start_sec)
        t1 = _fmt_srt_time(max(ev.start_sec + 0.12, ev.end_sec))
        line1 = f'[{ev.layer_tag}] "{ev.onomatopoeia}" — {ev.label}'
        line2 = f"({_short_stereo_tag(ev)}, {ev.features.peak_db:.1f} dBFS)"
        blocks.append(f"{idx}\n{t0} --> {t1}\n{line1}\n{line2}\n")
    if result.speech is not None:
        idx = len(blocks)
        for w in result.speech.words:
            idx += 1
            flag = " ⚠" if w.confidence < 0.55 else ""
            blocks.append(f"{idx}\n{_fmt_srt_time(w.start_sec)} --> {_fmt_srt_time(max(w.start_sec + 0.12, w.end_sec))}\n"
                          f"[SPEECH] {w.text}{flag}\n(p {w.confidence:.2f})\n")
        for p in result.speech.pauses:
            idx += 1
            tgt = f", target {p.target_sec:.2f}s" if p.target_sec is not None else ""
            blocks.append(f"{idx}\n{_fmt_srt_time(p.start_sec)} --> {_fmt_srt_time(p.start_sec + p.length_sec)}\n"
                          f"[PAUSE] {p.length_sec:.2f}s{tgt}{'' if p.ok else ' ✗'}\n")
    return "\n".join(blocks)


def write_premiere_markers_csv(result: AnalysisResult, csv_path: Path, fps: int = 30) -> Path:
    """Write Adobe Premiere Pro importable markers CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Marker Name", "Description", "In", "Out", "Duration", "Marker Type", "Comment"])
        for ev in result.events:
            name = f'[{ev.layer_tag}] {ev.onomatopoeia}'
            in_tc = _fmt_premiere_tc(ev.start_sec, fps=fps)
            out_tc = _fmt_premiere_tc(ev.end_sec, fps=fps)
            dur_tc = _fmt_premiere_tc(ev.duration_sec, fps=fps)
            comment = f"{ev.label} | {ev.acoustic_explanation} | conf={ev.confidence:.2f}"
            writer.writerow([name, ev.description, in_tc, out_tc, dur_tc, "Comment", comment])
        if result.speech is not None:
            for p in result.speech.pauses:
                tgt = f" (target {p.target_sec:.2f}s)" if p.target_sec is not None else ""
                writer.writerow([f"[PAUSE] {p.length_sec:.2f}s{tgt}", "Pause inside speech",
                                 _fmt_premiere_tc(p.start_sec, fps=fps), _fmt_premiere_tc(p.start_sec + p.length_sec, fps=fps),
                                 _fmt_premiere_tc(p.length_sec, fps=fps), "Comment", "ok" if p.ok else "off target"])
            for w in result.speech.low_confidence:
                writer.writerow([f"[SPEECH?] {w.text}", "Low-confidence word: check pronunciation",
                                 _fmt_premiere_tc(w.start_sec, fps=fps), _fmt_premiere_tc(w.end_sec, fps=fps),
                                 _fmt_premiere_tc(w.end_sec - w.start_sec, fps=fps), "Comment", f"p={w.confidence:.2f}"])
    return csv_path


def export_all_formats(
    result: AnalysisResult,
    out_dir: str | Path,
    fps: int = 30,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Path]:
    """Write all 4 output formats (.txt, .json, .srt, _premiere_markers.csv) to out_dir."""
    log = logger or get_logger("reverse_acapella.formatters")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = Path(result.loaded.metadata.filename).stem

    with trace_stage(log, "export_all_formats", out_dir=str(out_path), stem=stem, events=len(result.events)) as meta:
        txt_path = out_path / f"{stem}_reverse_acapella.txt"
        json_path = out_path / f"{stem}_events.json"
        srt_path = out_path / f"{stem}_sounds.srt"
        csv_path = out_path / f"{stem}_premiere_markers.csv"

        txt_path.write_text(format_reverse_acapella_txt(result), encoding="utf-8")
        json_path.write_text(format_events_json(result), encoding="utf-8")
        srt_path.write_text(format_sounds_srt(result), encoding="utf-8")
        write_premiere_markers_csv(result, csv_path, fps=fps)

        paths = {"txt": txt_path, "json": json_path, "srt": srt_path, "csv": csv_path}
        meta["files_written"] = len(paths)

    return paths

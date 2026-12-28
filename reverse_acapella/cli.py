"""Command-line interface for Reverse Acapella."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from reverse_acapella.pipeline import analyze_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reverse_acapella",
        description=(
            "Reverse Acapella: convert any audio or video file into timestamped individual sounds "
            "as rich text, onomatopoeia, acoustic profiles, SRT subtitles, and Premiere Pro markers."
        ),
    )
    parser.add_argument(
        "input_path",
        help="Path to any audio or video file (.wav, .mp3, .mp4, .mov, .m4a, .flac, .ogg, etc.)",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        default=None,
        help="Output directory for generated files (default: <input_dir>/<stem>_reverse_acapella)",
    )
    parser.add_argument(
        "--min-event-ms",
        type=int,
        default=80,
        help="Minimum event duration in milliseconds (default: 80)",
    )
    parser.add_argument(
        "--sensitivity",
        choices=["low", "medium", "high"],
        default="medium",
        help="Onset and bed detection sensitivity (default: medium)",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=250,
        help="Maximum number of sound events to keep (default: 250)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Timecode FPS for Premiere Pro markers CSV (default: 30)",
    )
    parser.add_argument(
        "--neural",
        action="store_true",
        help="Optionally enrich labels using local HuggingFace AudioSet AST if installed",
    )
    parser.add_argument(
        "--gemini",
        action="store_true",
        help="Optionally enrich labels using Gemini API if GEMINI_API_KEY is set",
    )
    parser.add_argument(
        "--demucs",
        action="store_true",
        help="Optionally run Demucs neural stem separation if installed",
    )
    sp = parser.add_argument_group("speech audit (local whisper.cpp)")
    sp.add_argument("--speech", action="store_true",
                    help="Transcribe the spoken words and audit them (words, confidence, pauses, cut-off ending)")
    sp.add_argument("--lang", default="ar", help="Spoken language for the transcription (default: ar)")
    sp.add_argument("--expect", default=None, help="The line as scripted; differences are reported word by word")
    sp.add_argument("--expect-file", default=None, help="Read the expected line from a UTF-8 text file")
    sp.add_argument("--pauses", default=None,
                    help="Target pause lengths in seconds, in order, comma-separated (e.g. 0.2,0.5)")
    sp.add_argument("--pause-tolerance", type=float, default=0.15, help="Allowed pause error in seconds (default 0.15)")
    sp.add_argument("--min-pause", type=float, default=0.18,
                    help="Shortest silence counted as a pause, in seconds (default 0.18; shorter gaps are consonants)")
    sp.add_argument("--low-confidence", type=float, default=0.55, help="Flag words heard below this confidence")
    sp.add_argument("--whisper-model", default=None, help="whisper.cpp ggml model (or $REVERSE_ACAPELLA_WHISPER_MODEL)")
    sp.add_argument("--whisper-bin", default="whisper-cli", help="whisper.cpp CLI binary (default: whisper-cli)")
    sp.add_argument("--keep-speech-events", action="store_true",
                    help="Keep sound events inside speech in the timeline (they are set aside by default)")
    sp.add_argument("--strict", action="store_true", help="Exit with code 1 when the speech audit finds issues")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed trace logs in stderr as well as log files",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.input_path)
    if not in_path.exists():
        print(f"Error: input file not found: {in_path}", file=sys.stderr)
        return 2

    speech = None
    if args.speech or args.expect or args.expect_file or args.pauses:
        expected = args.expect
        if args.expect_file:
            expected = Path(args.expect_file).read_text(encoding="utf-8").strip()
        speech = {
            "language": args.lang,
            "expected": expected,
            "pause_targets": [float(x) for x in args.pauses.split(",")] if args.pauses else None,
            "pause_tolerance": args.pause_tolerance,
            "min_pause": args.min_pause,
            "low_confidence": args.low_confidence,
            "model": args.whisper_model,
            "whisper_bin": args.whisper_bin,
            "keep_events": args.keep_speech_events,
        }

    result = analyze_file(
        input_path=in_path,
        out_dir=args.out_dir,
        min_event_ms=args.min_event_ms,
        sensitivity=args.sensitivity,
        max_events=args.max_events,
        use_neural=args.neural,
        use_gemini=args.gemini,
        use_demucs=args.demucs,
        fps=args.fps,
        write_outputs=True,
        verbose=args.verbose,
        speech=speech,
    )

    print(f"Reverse Acapella complete: {result.loaded.metadata.filename}")
    print(
        f"  Duration: {result.loaded.metadata.duration_sec:.2f}s | "
        f"Events: {len(result.events)}"
        + (f" (+{len(result.events_in_speech)} inside speech, set aside)" if result.events_in_speech else "")
        + " | "
        f"Dominant band: {result.summary.get('dominant_band')}"
    )
    layer_counts = result.summary.get("layer_counts", {})
    if layer_counts:
        lc_str = ", ".join(f"{k}={v}" for k, v in layer_counts.items())
        print(f"  Layers  : {lc_str}")
    if result.speech is not None:
        sp_res = result.speech
        print(f"  Speech  : {'OK' if sp_res.ok else 'ISSUES'} | heard: {sp_res.transcript}")
        print("  Pauses  : " + (", ".join(f"{p.length_sec:.2f}s at {p.start_sec:.2f}s" for p in sp_res.pauses) or "none"))
        for issue in sp_res.issues:
            print(f"    ! {issue}")
    for fmt, p in result.output_paths.items():
        print(f"  [{fmt.upper():<4}] {p}")
    if args.strict and result.speech is not None and not result.speech.ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

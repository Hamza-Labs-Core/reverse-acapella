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
    )

    print(f"Reverse Acapella complete: {result.loaded.metadata.filename}")
    print(
        f"  Duration: {result.loaded.metadata.duration_sec:.2f}s | "
        f"Events: {len(result.events)} | "
        f"Dominant band: {result.summary.get('dominant_band')}"
    )
    layer_counts = result.summary.get("layer_counts", {})
    if layer_counts:
        lc_str = ", ".join(f"{k}={v}" for k, v in layer_counts.items())
        print(f"  Layers  : {lc_str}")
    for fmt, p in result.output_paths.items():
        print(f"  [{fmt.upper():<4}] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

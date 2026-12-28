"""Reverse Acapella — universal audio/video to individual sounds as text."""
from __future__ import annotations

from reverse_acapella.classifier import classify_events, extract_acoustic_features
from reverse_acapella.detector import detect_events
from reverse_acapella.formatters import export_all_formats
from reverse_acapella.ingest import load_media, probe_media
from reverse_acapella.models import (
    AcousticFeatures,
    AnalysisResult,
    ClassifiedEvent,
    LoadedAudio,
    MediaMetadata,
    RawEvent,
    SeparatedLayers,
)
from reverse_acapella.pipeline import analyze_audio, analyze_file
from reverse_acapella.separator import BAND_DEFINITIONS, separate_layers
from reverse_acapella.arabic_lint import lint_line, lint_lines
from reverse_acapella.speech import SpeechAudit, audit_speech, measure_pauses

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "BAND_DEFINITIONS",
    "MediaMetadata",
    "LoadedAudio",
    "SeparatedLayers",
    "RawEvent",
    "AcousticFeatures",
    "ClassifiedEvent",
    "AnalysisResult",
    "probe_media",
    "load_media",
    "separate_layers",
    "detect_events",
    "extract_acoustic_features",
    "classify_events",
    "export_all_formats",
    "analyze_audio",
    "analyze_file",
    "SpeechAudit",
    "audit_speech",
    "measure_pauses",
    "lint_line",
    "lint_lines",
]

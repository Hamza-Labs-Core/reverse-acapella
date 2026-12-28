"""Data models for Reverse Acapella audio-to-sound-text decomposition."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class MediaMetadata:
    path: str
    filename: str
    duration_sec: float
    sample_rate: int
    channels: int
    codec: str
    has_video: bool
    format_name: str
    bit_rate: int
    file_size_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LoadedAudio:
    stereo_48k: np.ndarray  # shape (2, N), float32
    mono_16k: np.ndarray    # shape (M,), float32
    sr_stereo: int
    sr_mono: int
    metadata: MediaMetadata
    peak_db: float
    rms_db: float


@dataclass
class SeparatedLayers:
    sr: int
    n_fft: int
    hop_length: int
    freqs: np.ndarray
    times: np.ndarray
    mono: np.ndarray
    percussive: np.ndarray
    harmonic: np.ndarray
    full_mag: np.ndarray
    percussive_mag: np.ndarray
    harmonic_mag: np.ndarray
    bands: Dict[str, np.ndarray]
    band_envelopes_db: Dict[str, np.ndarray]
    band_perc_envelopes_db: Dict[str, np.ndarray]
    band_harm_envelopes_db: Dict[str, np.ndarray]
    band_stats: Dict[str, Dict[str, float]]
    demucs_stems: Optional[Dict[str, np.ndarray]] = None


@dataclass
class RawEvent:
    layer_tag: str  # SUB | IMPACT | STEEL | SWOOSH | TEXTURE | TONAL | VACUUM
    start_sec: float
    end_sec: float
    peak_sec: float
    peak_db: float
    salience: float
    source_band: str
    vacuum_drop_db: float = 0.0
    envelope_hint: str = "impulsive"  # impulsive | swell | riser | sustained | drop


@dataclass
class AcousticFeatures:
    duration_sec: float
    attack_ms: float
    decay_ms: float
    peak_db: float
    rms_db: float
    crest_factor_db: float
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    spectral_bandwidth_hz: float
    spectral_flatness: float
    hnr_db: float
    percussive_ratio: float
    zcr: float
    band_energy: Dict[str, float]
    pitch_hz: Optional[float]
    pitch_trajectory: str  # rising | falling | arch | steady | aperiodic
    envelope_shape: str    # impulsive | swell | riser | sustained | crackle_burst | drop
    periodicity: float
    stereo_pan: float      # -1.0 (L) .. +1.0 (R)
    pan_motion: str        # L->R | R->L | static
    stereo_width: float    # 0.0 (mono) .. 1.0 (wide)
    crackle_index: float = 0.0
    vacuum_drop_db: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Round floats cleanly for compact readable JSON
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 4)
            elif isinstance(v, dict):
                d[k] = {bk: round(float(bv), 4) for bk, bv in v.items()}
        return d


@dataclass
class ClassifiedEvent:
    event_id: int
    start_sec: float
    end_sec: float
    duration_sec: float
    layer_tag: str
    sound_class: str
    label: str
    onomatopoeia: str
    description: str
    confidence: float
    acoustic_explanation: str
    features: AcousticFeatures
    neural_label: Optional[str] = None
    neural_confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "start_sec": round(self.start_sec, 4),
            "end_sec": round(self.end_sec, 4),
            "duration_sec": round(self.duration_sec, 4),
            "layer_tag": self.layer_tag,
            "sound_class": self.sound_class,
            "label": self.label,
            "onomatopoeia": self.onomatopoeia,
            "description": self.description,
            "confidence": round(self.confidence, 4),
            "acoustic_explanation": self.acoustic_explanation,
            "neural_label": self.neural_label,
            "neural_confidence": round(self.neural_confidence, 4) if self.neural_confidence is not None else None,
            "features": self.features.to_dict(),
        }


@dataclass
class AnalysisResult:
    loaded: LoadedAudio
    layers: SeparatedLayers
    events: List[ClassifiedEvent]
    summary: Dict[str, Any] = field(default_factory=dict)
    output_paths: Dict[str, Path] = field(default_factory=dict)
    speech: Optional[Any] = None  # reverse_acapella.speech.SpeechAudit when the speech audit ran
    events_in_speech: List[ClassifiedEvent] = field(default_factory=list)  # set aside: inside speech

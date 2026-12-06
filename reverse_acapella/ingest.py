"""Universal FFmpeg/FFprobe media ingestion returning 48kHz stereo + 16kHz mono float32."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from reverse_acapella.logging_utils import get_logger, trace_stage
from reverse_acapella.models import LoadedAudio, MediaMetadata

SR_STEREO = 48000
SR_MONO = 16000
EPS = 1e-12


def _ensure_binary(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(f"Required binary '{name}' not found on PATH.")
    return exe


def probe_media(input_path: str | Path, logger: Optional[logging.Logger] = None) -> MediaMetadata:
    """Inspect any audio or video file using ffprobe."""
    log = logger or get_logger("reverse_acapella.ingest")
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input media file not found: {path}")

    ffprobe = _ensure_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    with trace_stage(log, "probe_media", file=path.name) as meta:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
        info = json.loads(proc.stdout or "{}")
        streams = info.get("streams", [])
        fmt = info.get("format", {})

        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        has_video = any(s.get("codec_type") == "video" for s in streams)
        if audio_stream is None:
            raise ValueError(f"No audio stream found in media file: {path}")

        duration_str = fmt.get("duration") or audio_stream.get("duration") or "0"
        duration_sec = float(duration_str)
        sample_rate = int(audio_stream.get("sample_rate") or SR_STEREO)
        channels = int(audio_stream.get("channels") or 2)
        codec = str(audio_stream.get("codec_name") or "unknown")
        format_name = str(fmt.get("format_name") or path.suffix.lstrip("."))
        bit_rate = int(fmt.get("bit_rate") or audio_stream.get("bit_rate") or 0)
        file_size = path.stat().st_size

        meta["duration_sec"] = duration_sec
        meta["sr"] = sample_rate
        meta["channels"] = channels
        meta["codec"] = codec
        meta["has_video"] = has_video

    return MediaMetadata(
        path=str(path.resolve()),
        filename=path.name,
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        channels=channels,
        codec=codec,
        has_video=has_video,
        format_name=format_name,
        bit_rate=bit_rate,
        file_size_bytes=file_size,
    )


def _decode_pcm_f32(path: Path, sr: int, channels: int) -> np.ndarray:
    ffmpeg = _ensure_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-acodec",
        "pcm_f32le",
        "-f",
        "f32le",
        "-ac",
        str(channels),
        "-ar",
        str(sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed for {path}: {err}")
    raw = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if channels == 2:
        n_frames = raw.size // 2
        raw = raw[: n_frames * 2].reshape(n_frames, 2).T  # shape (2, N)
    return raw.astype(np.float32, copy=False)


def _downsample_48k_to_16k_mono(stereo_48k: np.ndarray) -> np.ndarray:
    """Anti-aliased 3:1 brickwall FFT decimation from 48kHz stereo to 16kHz mono float32."""
    mono_48 = 0.5 * (stereo_48k[0] + stereo_48k[1])
    n = mono_48.size
    if n < 6:
        return mono_48[::3].astype(np.float32)
    # Process in clean FFT domain for zero-phase brickwall anti-aliasing below 7.6 kHz
    spec = np.fft.rfft(mono_48.astype(np.float64))
    freqs = np.fft.rfftfreq(n, d=1.0 / SR_STEREO)
    cutoff = 7600.0
    transition = 400.0
    mask = np.ones_like(freqs)
    roll = (freqs >= cutoff - transition) & (freqs <= cutoff)
    mask[roll] = 0.5 * (1.0 + np.cos(np.pi * (freqs[roll] - (cutoff - transition)) / transition))
    mask[freqs > cutoff] = 0.0
    filtered = np.fft.irfft(spec * mask, n=n)
    return filtered[::3].astype(np.float32)


def load_media(input_path: str | Path, logger: Optional[logging.Logger] = None) -> LoadedAudio:
    """Load any audio or video file into 48kHz stereo float32 and 16kHz mono float32."""
    log = logger or get_logger("reverse_acapella.ingest")
    path = Path(input_path)
    metadata = probe_media(path, logger=log)

    with trace_stage(log, "decode_audio", file=path.name) as meta:
        stereo_48k = _decode_pcm_f32(path, sr=SR_STEREO, channels=2)
        if stereo_48k.shape[1] == 0:
            raise ValueError(f"Decoded audio is empty (0 samples) for {path}")
        mono_16k = _downsample_48k_to_16k_mono(stereo_48k)

        actual_dur = stereo_48k.shape[1] / float(SR_STEREO)
        if metadata.duration_sec <= 0.0:
            metadata.duration_sec = actual_dur

        mono_mix = 0.5 * (stereo_48k[0] + stereo_48k[1])
        peak = float(np.max(np.abs(stereo_48k)))
        rms = float(np.sqrt(np.mean(mono_mix.astype(np.float64) ** 2)))
        peak_db = 20.0 * np.log10(max(peak, EPS))
        rms_db = 20.0 * np.log10(max(rms, EPS))

        meta["samples_48k"] = stereo_48k.shape[1]
        meta["samples_16k"] = mono_16k.shape[0]
        meta["peak_db"] = peak_db
        meta["rms_db"] = rms_db

    return LoadedAudio(
        stereo_48k=stereo_48k,
        mono_16k=mono_16k,
        sr_stereo=SR_STEREO,
        sr_mono=SR_MONO,
        metadata=metadata,
        peak_db=float(peak_db),
        rms_db=float(rms_db),
    )

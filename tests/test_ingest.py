"""TDD tests for ffmpeg-powered audio/video ingestion."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from reverse_acapella.ingest import load_media, probe_media
from tests.synth_fixtures import make_sub_boom, write_wav_stereo


def test_ingest_synthetic_wav(tmp_path: Path) -> None:
    wav_path = write_wav_stereo(tmp_path / "boom.wav", make_sub_boom(1.2))
    loaded = load_media(wav_path)

    assert loaded.sr_stereo == 48000
    assert loaded.sr_mono == 16000
    assert loaded.stereo_48k.dtype == np.float32
    assert loaded.mono_16k.dtype == np.float32
    assert loaded.stereo_48k.ndim == 2
    assert loaded.stereo_48k.shape[0] == 2
    assert loaded.mono_16k.ndim == 1
    assert abs(loaded.metadata.duration_sec - 1.2) < 0.08
    assert loaded.metadata.has_video is False
    assert loaded.peak_db > -6.0


def test_ingest_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_media(tmp_path / "does_not_exist.wav")


def test_ingest_real_mp3_and_mp4() -> None:
    mp3_path = Path(r"F:\Code\HamzaLabs\Movie\02_Audio_Assets\01_War_Drums\war_drums_collection_sampler.mp3")
    if mp3_path.exists():
        meta = probe_media(mp3_path)
        assert meta.duration_sec > 2.0
        assert meta.has_video is False
        loaded = load_media(mp3_path)
        assert loaded.stereo_48k.shape[0] == 2
        assert loaded.mono_16k.shape[0] > 16000

    mp4_path = Path(r"F:\Code\HamzaLabs\Movie\01_Video_Scenes\02_Forge_B_Roll_Variations\B15b_damascus_stacked_billet_weld.mp4")
    if mp4_path.exists():
        meta = probe_media(mp4_path)
        assert meta.has_video is True
        assert meta.duration_sec > 1.0
        loaded = load_media(mp4_path)
        assert loaded.stereo_48k.shape[0] == 2
        assert loaded.stereo_48k.shape[1] > 48000

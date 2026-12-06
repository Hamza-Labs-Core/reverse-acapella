"""End-to-end integration tests on synthetic reference audio AND real workspace audio/video assets."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import pytest

from reverse_acapella.logging_utils import DEFAULT_LOG_FILE
from reverse_acapella.pipeline import analyze_file
from tests.synth_fixtures import make_multilayer_scene, write_wav_stereo


REAL_WAR_DRUM = Path(r"F:\Code\HamzaLabs\Movie\02_Audio_Assets\01_War_Drums\02_hits_and_slams\07_single_war_drum_boom_deep.wav")
REAL_ANVIL = Path(r"F:\Code\HamzaLabs\Movie\02_Audio_Assets\06_Blacksmithing_SFX\01_anvil_single_hammer_strike.wav")
REAL_FIRE = Path(r"F:\Code\HamzaLabs\Movie\02_Audio_Assets\06_Blacksmithing_SFX\09_forge_furnace_fire_and_embers_16s.wav")
REAL_SWOOSH = Path(r"F:\Code\HamzaLabs\Movie\02_Audio_Assets\07_Whooshes_and_Swooshes\01_swoosh_sword_slash_fast_L_to_R.wav")
REAL_WIND = Path(r"F:\Code\HamzaLabs\Movie\02_Audio_Assets\05_Wind_and_Rain\02_wind_howling_storm_gusts_16s.wav")
REAL_RAIN = Path(r"F:\Code\HamzaLabs\Movie\02_Audio_Assets\05_Wind_and_Rain\05_rain_light_courtyard_stone_16s.wav")
REAL_VIDEO = Path(r"F:\Code\HamzaLabs\Movie\01_Video_Scenes\02_Forge_B_Roll_Variations\B15b_damascus_stacked_billet_weld.mp4")


def test_cli_end_to_end_synthetic(tmp_path: Path) -> None:
    wav = write_wav_stereo(tmp_path / "cli_synth.wav", make_multilayer_scene(3.0))
    out_dir = tmp_path / "cli_out"
    pkg_root = Path(__file__).resolve().parents[1]

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "reverse_acapella",
            str(wav),
            "-o",
            str(out_dir),
            "--min-event-ms",
            "80",
            "--sensitivity",
            "medium",
            "--max-events",
            "100",
        ],
        cwd=str(pkg_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "cli_synth_reverse_acapella.txt").exists()
    assert (out_dir / "cli_synth_events.json").exists()
    assert (out_dir / "cli_synth_sounds.srt").exists()
    assert (out_dir / "cli_synth_premiere_markers.csv").exists()
    assert DEFAULT_LOG_FILE.exists()


@pytest.mark.skipif(not REAL_WAR_DRUM.exists(), reason="Real war drum asset missing")
def test_real_war_drum_boom(tmp_path: Path) -> None:
    res = analyze_file(REAL_WAR_DRUM, out_dir=tmp_path, write_outputs=True)
    classes = {e.sound_class for e in res.events}
    tags = {e.layer_tag for e in res.events}
    assert "SUB" in tags or "IMPACT" in tags
    assert classes & {"deep_war_drum_boom", "punchy_drum_impact", "distant_thunder_rumble", "sub_ambient_drone"}


@pytest.mark.skipif(not REAL_ANVIL.exists(), reason="Real anvil asset missing")
def test_real_anvil_strike(tmp_path: Path) -> None:
    res = analyze_file(REAL_ANVIL, out_dir=tmp_path, write_outputs=True)
    classes = {e.sound_class for e in res.events}
    tags = {e.layer_tag for e in res.events}
    assert "STEEL" in tags or "IMPACT" in tags
    assert classes & {"metallic_anvil_clang", "sharp_metal_tap", "tonal_resonance_bell", "percussive_click_snap"}


@pytest.mark.skipif(not REAL_SWOOSH.exists(), reason="Real swoosh asset missing")
def test_real_sword_swoosh(tmp_path: Path) -> None:
    res = analyze_file(REAL_SWOOSH, out_dir=tmp_path, write_outputs=True)
    classes = {e.sound_class for e in res.events}
    assert classes & {"air_whoosh_swoosh", "riser_swell", "wind_atmospheric_drone", "steam_quench_hiss"}, f"Got {classes}"


@pytest.mark.skipif(not REAL_FIRE.exists(), reason="Real fire asset missing")
def test_real_forge_fire(tmp_path: Path) -> None:
    res = analyze_file(REAL_FIRE, out_dir=tmp_path, write_outputs=True)
    assert len(res.events) >= 2
    tags = {e.layer_tag for e in res.events}
    assert "TEXTURE" in tags or "STEEL" in tags or "SUB" in tags


@pytest.mark.skipif(not REAL_WIND.exists(), reason="Real wind asset missing")
def test_real_wind_storm(tmp_path: Path) -> None:
    res = analyze_file(REAL_WIND, out_dir=tmp_path, write_outputs=True)
    assert len(res.events) >= 1
    classes = {e.sound_class for e in res.events}
    assert classes & {"wind_atmospheric_drone", "air_whoosh_swoosh", "riser_swell", "rain_downpour", "sub_ambient_drone"}


@pytest.mark.skipif(not REAL_RAIN.exists(), reason="Real rain asset missing")
def test_real_rain_courtyard(tmp_path: Path) -> None:
    res = analyze_file(REAL_RAIN, out_dir=tmp_path, write_outputs=True)
    assert len(res.events) >= 1
    classes = {e.sound_class for e in res.events}
    assert classes & {"rain_downpour", "steam_quench_hiss", "crackling_fire_embers", "wind_atmospheric_drone"}


@pytest.mark.skipif(not REAL_VIDEO.exists(), reason="Real MP4 video asset missing")
def test_real_video_mp4_end_to_end(tmp_path: Path) -> None:
    res = analyze_file(REAL_VIDEO, out_dir=tmp_path, write_outputs=True)
    assert res.loaded.metadata.has_video is True
    assert len(res.events) >= 1
    json_path = tmp_path / f"{REAL_VIDEO.stem}_events.json"
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["source"]["has_video"] is True

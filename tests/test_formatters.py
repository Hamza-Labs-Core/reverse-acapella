"""TDD tests for all 4 export formatters (.txt, .json, .srt, _premiere_markers.csv)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from reverse_acapella.formatters import export_all_formats
from reverse_acapella.pipeline import analyze_file
from tests.synth_fixtures import make_multilayer_scene, write_wav_stereo


def test_export_all_four_formats(tmp_path: Path) -> None:
    wav_path = write_wav_stereo(tmp_path / "scene_test.wav", make_multilayer_scene(3.5))
    out_dir = tmp_path / "out"
    result = analyze_file(wav_path, out_dir=out_dir, write_outputs=False)
    paths = export_all_formats(result, out_dir=out_dir)

    assert set(paths.keys()) == {"txt", "json", "srt", "csv"}
    for key, p in paths.items():
        assert p.exists(), f"Missing output for {key}: {p}"
        assert p.stat().st_size > 50

    # 1. TXT script checks
    txt = paths["txt"].read_text(encoding="utf-8")
    assert "REVERSE ACAPELLA" in txt.upper()
    assert "scene_test.wav" in txt
    assert "[" in txt and "]" in txt

    # 2. JSON schema checks
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["source"]["filename"] == "scene_test.wav"
    assert "summary" in data
    assert isinstance(data["events"], list) and len(data["events"]) >= 2
    ev0 = data["events"][0]
    for field in ("start_sec", "end_sec", "layer_tag", "sound_class", "label", "onomatopoeia", "description", "confidence", "features"):
        assert field in ev0

    # 3. SRT checks
    srt = paths["srt"].read_text(encoding="utf-8")
    assert " --> " in srt
    assert "1\n" in srt

    # 4. Premiere Pro Markers CSV checks
    with paths["csv"].open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["Marker Name", "Description", "In", "Out", "Duration", "Marker Type", "Comment"]
    assert len(rows) == len(data["events"]) + 1
    assert rows[1][5] == "Comment"

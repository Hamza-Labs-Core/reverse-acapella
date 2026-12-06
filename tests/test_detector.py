"""TDD tests for multi-layer event segmentation, vacuum drops, and swells/whooshes."""
from __future__ import annotations

import numpy as np

from reverse_acapella.detector import detect_events
from reverse_acapella.separator import separate_layers
from tests.synth_fixtures import (
    SR,
    make_multilayer_scene,
    make_vacuum_drop_clip,
    make_whoosh_l_to_r,
)


def test_detects_simultaneous_overlapping_layers() -> None:
    stereo = make_multilayer_scene(duration_sec=4.0, sr=SR)
    layers = separate_layers(stereo, sr=SR)
    events = detect_events(layers, stereo, min_event_ms=80, sensitivity="medium", max_events=100)

    layer_tags = {e.layer_tag for e in events}
    # Must decompose overlapping boom (0.5s), anvil clang (0.52s), whoosh (2.0s), and background bed!
    assert "SUB" in layer_tags, f"Expected SUB event, got {layer_tags}"
    assert "STEEL" in layer_tags, f"Expected STEEL event, got {layer_tags}"
    assert "SWOOSH" in layer_tags or "TEXTURE" in layer_tags, f"Expected SWOOSH/TEXTURE, got {layer_tags}"

    # Verify SUB and STEEL both exist near t=0.5s (overlapping, NOT collapsed into one event)
    sub_near_05 = [e for e in events if e.layer_tag == "SUB" and abs(e.start_sec - 0.5) < 0.2]
    steel_near_05 = [e for e in events if e.layer_tag == "STEEL" and abs(e.start_sec - 0.52) < 0.2]
    assert len(sub_near_05) >= 1
    assert len(steel_near_05) >= 1


def test_detects_vacuum_silence_drop() -> None:
    stereo = make_vacuum_drop_clip(duration_sec=3.0, sr=SR)
    layers = separate_layers(stereo, sr=SR)
    events = detect_events(layers, stereo, min_event_ms=80, sensitivity="medium", max_events=100)

    vac_events = [e for e in events if e.layer_tag == "VACUUM"]
    assert len(vac_events) >= 1, f"Expected VACUUM silence drop around 1.2s, got {[e.layer_tag for e in events]}"
    v = vac_events[0]
    assert 1.05 <= v.start_sec <= 1.35
    assert v.vacuum_drop_db >= 9.0


def test_detects_whoosh_swell_and_pan_motion() -> None:
    stereo = make_whoosh_l_to_r(duration_sec=1.6, onset_sec=0.2, sweep_sec=0.9, sr=SR)
    layers = separate_layers(stereo, sr=SR)
    events = detect_events(layers, stereo, min_event_ms=80, sensitivity="medium", max_events=100)

    swoosh_events = [e for e in events if e.layer_tag == "SWOOSH"]
    assert len(swoosh_events) >= 1, f"Expected SWOOSH event, got {[(e.layer_tag, e.start_sec, e.end_sec) for e in events]}"


def test_respects_max_events_and_sensitivity() -> None:
    stereo = make_multilayer_scene(duration_sec=4.0, sr=SR)
    layers = separate_layers(stereo, sr=SR)
    ev_capped = detect_events(layers, stereo, min_event_ms=80, sensitivity="high", max_events=3)
    assert len(ev_capped) <= 3
    # Chronological order preserved
    starts = [e.start_sec for e in ev_capped]
    assert starts == sorted(starts)


def test_max_events_preserves_multi_layer_diversity() -> None:
    # Tile multi-layer scene so raw event count exceeds cap; no single loud layer (e.g. SUB) may starve others
    base = make_multilayer_scene(duration_sec=4.0, sr=SR)
    stereo = np.concatenate([base, base, base], axis=0)
    layers = separate_layers(stereo, sr=SR)
    ev_capped = detect_events(layers, stereo, min_event_ms=80, sensitivity="high", max_events=12)
    assert len(ev_capped) == 12
    counts: dict[str, int] = {}
    for e in ev_capped:
        counts[e.layer_tag] = counts.get(e.layer_tag, 0) + 1
    assert len(counts) >= 3, f"Expected >=3 distinct layers under cap, got {counts}"
    assert max(counts.values()) <= 6, f"Single layer starved others: {counts}"

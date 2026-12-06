"""TDD tests for acoustic feature extraction and sound-to-text classification."""
from __future__ import annotations

from reverse_acapella.classifier import classify_events
from reverse_acapella.detector import detect_events
from reverse_acapella.separator import separate_layers
from tests.synth_fixtures import (
    SR,
    make_anvil_clang,
    make_fire_crackle_bed,
    make_sub_boom,
    make_vacuum_drop_clip,
    make_whoosh_l_to_r,
)


def _run_classify(stereo):
    layers = separate_layers(stereo, sr=SR)
    raw = detect_events(layers, stereo, min_event_ms=80, sensitivity="medium", max_events=50)
    return classify_events(raw, layers, stereo)


def test_classifies_deep_war_drum_boom() -> None:
    classified = _run_classify(make_sub_boom(1.5, onset_sec=0.2))
    classes = [e.sound_class for e in classified]
    assert "deep_war_drum_boom" in classes, f"Got classes: {classes}"
    boom = next(e for e in classified if e.sound_class == "deep_war_drum_boom")
    assert "BOOOOM" in boom.onomatopoeia or "THOOOM" in boom.onomatopoeia or "DOOOM" in boom.onomatopoeia
    assert boom.confidence >= 0.55
    assert boom.acoustic_explanation


def test_classifies_metallic_anvil_clang() -> None:
    classified = _run_classify(make_anvil_clang(1.5, onset_sec=0.2))
    classes = [e.sound_class for e in classified]
    assert any(c in ("metallic_anvil_clang", "sharp_metal_tap") for c in classes), f"Got classes: {classes}"
    clang = next(e for e in classified if e.sound_class in ("metallic_anvil_clang", "sharp_metal_tap"))
    assert any(tok in clang.onomatopoeia.upper() for tok in ("CLANG", "CLINK", "TINK", "RING"))
    assert clang.features.spectral_centroid_hz > 1800.0


def test_classifies_whoosh_with_l_to_r_pan() -> None:
    classified = _run_classify(make_whoosh_l_to_r(1.6, onset_sec=0.2, sweep_sec=0.9))
    classes = [e.sound_class for e in classified]
    assert any(c in ("air_whoosh_swoosh", "riser_swell") for c in classes), f"Got classes: {classes}"
    w = next(e for e in classified if e.sound_class in ("air_whoosh_swoosh", "riser_swell"))
    assert w.features.pan_motion == "L->R"
    assert "WOO" in w.onomatopoeia.upper() or "SHW" in w.onomatopoeia.upper() or "WHOO" in w.onomatopoeia.upper()


def test_classifies_vacuum_drop() -> None:
    classified = _run_classify(make_vacuum_drop_clip(3.0))
    vac = [e for e in classified if e.sound_class == "vacuum_silence"]
    assert len(vac) >= 1
    assert "vacuum" in vac[0].onomatopoeia.lower() or "silence" in vac[0].label.lower()


def test_classifies_fire_crackle_bed() -> None:
    classified = _run_classify(make_fire_crackle_bed(3.0))
    classes = [e.sound_class for e in classified]
    assert any(
        c in ("crackling_fire_embers", "steam_quench_hiss", "wind_atmospheric_drone", "rain_downpour")
        for c in classes
    ), f"Got classes: {classes}"


def test_optional_neural_and_gemini_gracefully_skip() -> None:
    stereo = make_sub_boom(1.2, onset_sec=0.2)
    layers = separate_layers(stereo, sr=SR)
    raw = detect_events(layers, stereo)
    classified = classify_events(raw, layers, stereo, use_neural=True, use_gemini=True)
    assert len(classified) >= 1

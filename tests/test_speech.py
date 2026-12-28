"""Tests for the speech audit: word comparison, pause measurement against targets, cut-off endings, and
setting aside sound events inside speech. Transcription is supplied as words, so whisper.cpp is not needed."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from reverse_acapella.pipeline import analyze_file
from reverse_acapella.speech import (
    Word,
    audit_speech,
    compare_words,
    measure_pauses,
    normalize_words,
    parse_whisper_json,
)
from tests.synth_fixtures import write_wav_stereo

SR = 16000


def _voice(dur: float, f0: float = 180.0, sr: int = SR) -> np.ndarray:
    """A harmonic, voice-like burst (speech-band energy), with short fades."""
    t = np.arange(int(dur * sr)) / sr
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
    env = np.minimum(1.0, np.minimum(t, dur - t) / 0.01)
    return (0.25 * y * env).astype(np.float32)


def _line(parts, sr: int = SR, noise: float = 0.003) -> np.ndarray:
    """parts: sequence of ('v', seconds) or ('s', seconds); a little room noise everywhere."""
    chunks = [_voice(d) if kind == "v" else np.zeros(int(d * sr), dtype=np.float32) for kind, d in parts]
    y = np.concatenate(chunks)
    rng = np.random.default_rng(0)
    return (y + noise * rng.standard_normal(y.size)).astype(np.float32)


def test_normalize_words_ignores_harakat_and_spelling_variants() -> None:
    assert normalize_words("الزَّرَافَةُ أَكَلَتْ") == normalize_words("الزرافه اكلت")
    assert normalize_words("سنة ١٣٢٥") == ["سنه", "1325"]


def test_compare_words_reports_wrong_and_missing_words() -> None:
    issues = compare_words("حاضر يا ماما بس الفيديو كبير وما بينبعت", "حاضر يا ماما بس الفيديو كبير وما بين بعد")
    assert any("wrong" in i and "بينبعت" in i for i in issues)
    issues = compare_words("رحلتك تستحق أن تروى صورها وشاركنا", "رحلتك تستحق أن تروى")
    assert issues == ["missing: «صورها وشاركنا» (not heard)"]


def test_measure_pauses_finds_lengths_and_ignores_short_gaps() -> None:
    y = _line([("s", 0.3), ("v", 0.6), ("s", 0.9), ("v", 0.5), ("s", 0.08), ("v", 0.4), ("s", 0.3)])
    pauses = measure_pauses(y, SR)
    assert len(pauses) == 1  # the 0.08 s gap is a consonant closure, not a pause
    assert abs(pauses[0].length_sec - 0.9) <= 0.06
    assert abs(pauses[0].start_sec - 0.9) <= 0.06


def test_audit_flags_a_pause_that_is_too_long() -> None:
    y = _line([("s", 0.2), ("v", 0.7), ("s", 0.9), ("v", 0.8), ("s", 0.6)])
    words = [Word("عاجل", 0.2, 0.9, 0.95), Word("بدأ", 1.8, 2.6, 0.9)]
    audit = audit_speech(y, SR, expected="عاجل بدأ", pause_targets=[0.3], words=words)
    assert not audit.ok
    assert any("too long" in i for i in audit.issues)
    ok = audit_speech(y, SR, expected="عاجل بدأ", pause_targets=[0.9], words=words)
    assert ok.ok, ok.issues


def test_audit_flags_low_confidence_and_a_cut_off_ending() -> None:
    y = _line([("s", 0.3), ("v", 1.2)])  # speech runs to the very last sample
    words = [Word("زبطت", 0.3, 0.9, 0.11), Word("معي", 0.9, 1.5, 0.9)]
    audit = audit_speech(y, SR, words=words)
    assert audit.cut_off
    assert [w.text for w in audit.low_confidence] == ["زبطت"]


def test_audit_lints_a_marked_expected_line() -> None:
    y = _line([("s", 0.3), ("v", 0.8), ("s", 0.5)])
    audit = audit_speech(y, SR, expected="اِسْمُهُ، ابْنُ بَطُّوطَةْ.", words=[Word("اسمه", 0.3, 1.1, 0.9)])
    assert any("script:" in i and "waqf" in i for i in audit.issues)


def test_parse_whisper_json_word_segments() -> None:
    data = {"transcription": [
        {"text": "", "offsets": {"from": 0, "to": 90}, "tokens": [{"text": "[_BEG_]", "p": 1.0}]},
        {"text": " حاضر", "offsets": {"from": 90, "to": 780}, "tokens": [{"text": " حا", "p": 0.9}, {"text": "ضر", "p": 0.6}]},
        {"text": " يا", "offsets": {"from": 780, "to": 1180}, "tokens": [{"text": " يا", "p": 0.95}]},
    ]}
    words = parse_whisper_json(data)
    assert [w.text for w in words] == ["حاضر", "يا"]
    assert words[0].start_sec == 0.09 and words[0].confidence == 0.6


def test_pipeline_sets_aside_events_inside_speech(tmp_path: Path, monkeypatch) -> None:
    mono48 = np.repeat(_line([("s", 0.5), ("v", 1.5), ("s", 1.0)]), 3)  # 16 kHz -> 48 kHz by repetition
    wav = write_wav_stereo(tmp_path / "line.wav", np.vstack([mono48, mono48]))
    import reverse_acapella.speech as speech_mod

    monkeypatch.setattr(speech_mod, "find_model", lambda model=None: Path("fake.bin"))
    monkeypatch.setattr(speech_mod, "transcribe", lambda *a, **k: [Word("كلمة", 0.5, 2.0, 0.9)])
    result = analyze_file(wav, out_dir=tmp_path / "out", speech={"language": "ar", "expected": "كلمة"})
    assert result.speech is not None and result.speech.ok, result.speech.issues
    for ev in result.events:
        inside = max(0.0, min(ev.end_sec, 2.0) - max(ev.start_sec, 0.5)) / max(1e-6, ev.end_sec - ev.start_sec)
        assert inside < 0.6
    txt = result.output_paths["txt"].read_text(encoding="utf-8")
    assert "SPEECH AUDIT" in txt
    import json

    payload = json.loads(result.output_paths["json"].read_text(encoding="utf-8"))
    assert payload["speech"]["ok"] is True

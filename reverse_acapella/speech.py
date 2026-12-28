"""Speech audit: transcribe the spoken words locally and check them against the script.

Generated voices (text-to-speech, or speech made inside an AI video clip) make real mistakes: a word swallowed,
a wrong consonant, an ending cut off when the clip ends, a pause far longer or shorter than a person would leave.
This module finds them, fully offline, with whisper.cpp (`whisper-cli`):

  - words: every word with its start/end time and the model's confidence;
  - mismatches: word-by-word differences from the expected line (after spelling normalisation);
  - low_confidence: words heard with low confidence, a sign of mumbling or mispronunciation even when the
    model guessed the right word (it tends to "correct" a wrong sound to the expected word);
  - pauses: every silence of `min_pause` seconds or more inside the speech, with its length, compared with
    target lengths when given (a pause that is too long sounds staged, one too short sounds rushed);
  - cut_off: speech still at full level in the last quarter second, so the last word was probably cut.

The audit also marks speech regions so that the sound-effect classifier does not label a voice as a drum,
a whoosh or a crackling fire.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from reverse_acapella.arabic_lint import lint_line

MODEL_ENV = "REVERSE_ACAPELLA_WHISPER_MODEL"
DEFAULT_MODEL_NAMES = ("ggml-large-v3-turbo.bin", "ggml-large-v3.bin", "ggml-medium.bin", "ggml-small.bin")


@dataclass
class Word:
    text: str
    start_sec: float
    end_sec: float
    confidence: float


@dataclass
class Pause:
    start_sec: float
    length_sec: float
    target_sec: Optional[float] = None
    ok: bool = True


@dataclass
class SpeechAudit:
    language: str
    model: str
    transcript: str
    words: List[Word] = field(default_factory=list)
    expected: Optional[str] = None
    mismatches: List[str] = field(default_factory=list)
    low_confidence: List[Word] = field(default_factory=list)
    pauses: List[Pause] = field(default_factory=list)
    pause_issues: List[str] = field(default_factory=list)
    cut_off: bool = False
    tail_ratio: float = 0.0
    lint_problems: List[str] = field(default_factory=list)
    speech_spans: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def issues(self) -> List[str]:
        out = list(self.mismatches)
        out += [f"low confidence: «{w.text}» ({w.confidence:.2f}) at {w.start_sec:.2f}s" for w in self.low_confidence]
        out += self.pause_issues
        if self.cut_off:
            out.append(f"still at speech level at the very end ({self.tail_ratio:.0%}): last word may be cut")
        out += [f"script: {p}" for p in self.lint_problems]
        return out

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["issues"] = self.issues
        d["ok"] = self.ok
        return d


# ---------------------------------------------------------------------------------------------------------------
# Text normalisation and comparison

_AR_MARKS = re.compile("[\u064B-\u0652\u0670\u0640]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_words(text: str) -> List[str]:
    """Spelling-insensitive word list: no harakat or tatweel, one alif, ة→ه, ى→ي, digits to ASCII, no punctuation."""
    t = _AR_MARKS.sub("", text).translate(_AR_DIGITS).lower()
    t = re.sub("[إأآٱ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[^\w\s]", " ", t)
    return t.split()


def compare_words(expected: str, heard: str) -> List[str]:
    exp, got = normalize_words(expected), normalize_words(heard)
    out: List[str] = []
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, exp, got, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        e, h = " ".join(exp[a1:a2]), " ".join(got[b1:b2])
        if op == "delete":
            out.append(f"missing: «{e}» (not heard)")
        elif op == "insert":
            out.append(f"extra: «{h}» (not in the script)")
        else:
            out.append(f"wrong: expected «{e}», heard «{h}»")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Energy measurements on 16 kHz mono

def voice_band_db(mono: np.ndarray, sr: int, win_sec: float = 0.02, lo: float = 250.0, hi: float = 3800.0) -> np.ndarray:
    """Per-window energy in the voice band, in dB, lightly smoothed (3-window median)."""
    w = max(16, int(sr * win_sec))
    n = len(mono) // w
    if n == 0:
        return np.zeros(0)
    frames = mono[: n * w].astype(np.float64).reshape(n, w) * np.hanning(w)
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(w, 1.0 / sr)
    band = spec[:, (freqs >= lo) & (freqs <= hi)].sum(axis=1)
    db = 10.0 * np.log10(band + 1e-12)
    if db.size >= 3:
        padded = np.concatenate([db[:1], db, db[-1:]])
        db = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    return db


def measure_pauses(
    mono: np.ndarray,
    sr: int,
    min_pause: float = 0.18,
    win_sec: float = 0.02,
    depth: float = 0.35,
    span: Optional[Tuple[float, float]] = None,
) -> List[Pause]:
    """Silences inside the speech, judged against the clip's own noise floor.

    Voice-band energy per window; the noise floor is its 10th percentile and the speech level its 95th.
    A window is silent when it is below floor + `depth` x (speech - floor), so room tone and ambience
    (a zoo, a kitchen) do not read as speech and soft consonants do not read as pauses.
    Gaps shorter than `min_pause` are consonant closures, not pauses. With `span` (the transcribed
    speech), only that range is searched.
    """
    db = voice_band_db(mono, sr, win_sec)
    if db.size == 0:
        return []
    floor, top = float(np.percentile(db, 10)), float(np.percentile(db, 95))
    if top - floor < 6.0:  # no clear speech above the floor
        return []
    on = db > floor + depth * (top - floor)
    idx = np.flatnonzero(on)
    if idx.size == 0:
        return []
    first, last = int(idx[0]), int(idx[-1])
    if span is not None:
        first = max(first, int(span[0] / win_sec))
        last = min(last, int(span[1] / win_sec))
        while first < last and not on[first]:
            first += 1
        while last > first and not on[last]:
            last -= 1
    pauses: List[Pause] = []
    start = None
    for i in range(first, last + 1):
        if not on[i] and start is None:
            start = i
        elif on[i] and start is not None:
            length = (i - start) * win_sec
            if length >= min_pause:
                pauses.append(Pause(round(start * win_sec, 2), round(length, 2)))
            start = None
    return pauses


def tail_ratio(mono: np.ndarray, sr: int, tail_sec: float = 0.25) -> float:
    """Where the last `tail_sec` sits between the noise floor (0) and the speech level (1), in voice-band dB."""
    db = voice_band_db(mono, sr, 0.02)
    if db.size == 0:
        return 0.0
    floor, top = float(np.percentile(db, 10)), float(np.percentile(db, 95))
    if top - floor < 1e-6:
        return 0.0
    k = max(1, int(tail_sec / 0.02))
    return float(np.clip((np.mean(db[-k:]) - floor) / (top - floor), 0.0, 1.0))


def check_pauses(pauses: List[Pause], targets: Sequence[float], tolerance: float) -> List[str]:
    if len(targets) != len(pauses):
        measured = ", ".join(f"{p.length_sec:.2f}s at {p.start_sec:.2f}s" for p in pauses) or "none"
        return [f"pauses: the script has {len(targets)}, the take has {len(pauses)} ({measured})"]
    out: List[str] = []
    for p, want in zip(pauses, targets):
        p.target_sec = float(want)
        if abs(p.length_sec - want) > tolerance:
            p.ok = False
            kind = "too long" if p.length_sec > want else "too short"
            out.append(f"pause at {p.start_sec:.2f}s is {p.length_sec:.2f}s, the script wants {want:.2f}s ({kind})")
    return out


# ---------------------------------------------------------------------------------------------------------------
# whisper.cpp

def find_model(model: Optional[str] = None) -> Path:
    """The whisper.cpp ggml model: explicit path, then $REVERSE_ACAPELLA_WHISPER_MODEL, then common folders."""
    for cand in (model, os.environ.get(MODEL_ENV)):
        if cand:
            p = Path(cand).expanduser()
            if p.is_file():
                return p
            raise FileNotFoundError(f"whisper model not found: {p}")
    dirs = [Path.home() / ".cache" / "whisper", Path.home() / "models", Path("models"),
            Path("/opt/homebrew/share/whisper-cpp"), Path("/usr/local/share/whisper-cpp")]
    for d in dirs:
        for name in DEFAULT_MODEL_NAMES:
            if (d / name).is_file():
                return d / name
    raise FileNotFoundError(
        f"No whisper.cpp model found. Pass --whisper-model <ggml-*.bin> or set {MODEL_ENV}."
    )


def _write_wav_mono16(path: Path, mono: np.ndarray, sr: int) -> None:
    pcm = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def parse_whisper_json(data: Dict) -> List[Word]:
    """Words from whisper.cpp full JSON. Run with `-ml 1 -sow`, each segment is one word with its own times;
    otherwise tokens are grouped into words (a token starting with a space starts a new word)."""
    words: List[Word] = []
    segs = data.get("transcription", [])
    if segs and all(len(s.get("text", "").split()) <= 1 for s in segs):
        for seg in segs:
            text = seg.get("text", "").strip()
            toks = [t for t in seg.get("tokens", []) if not t.get("text", "").startswith(("[_", "<|")) and t.get("text", "").strip()]
            if not text or not re.search(r"\w", text):
                continue
            off = seg.get("offsets", {})
            words.append(Word(text, off.get("from", 0) / 1000.0, off.get("to", 0) / 1000.0,
                              min((float(t.get("p", 1.0)) for t in toks), default=1.0)))
        return words
    for seg in segs:
        cur, probs, t0, t1 = "", [], None, None
        for tok in seg.get("tokens", []):
            tx = tok.get("text", "")
            if tx.startswith("[_") or tx.startswith("<|"):
                continue
            off = tok.get("offsets", {})
            if tx.startswith(" ") and cur:
                words.append(Word(cur, t0, t1, min(probs)))
                cur, probs, t0 = "", [], None
            if not tx.strip():
                continue
            cur += tx.strip()
            probs.append(float(tok.get("p", 1.0)))
            t0 = off.get("from", 0) / 1000.0 if t0 is None else t0
            t1 = off.get("to", 0) / 1000.0
        if cur:
            words.append(Word(cur, t0, t1, min(probs)))
    # Drop punctuation-only "words"
    return [w for w in words if re.search(r"\w", w.text)]


def transcribe(mono: np.ndarray, sr: int, language: str, model: Path, whisper_bin: str = "whisper-cli") -> List[Word]:
    exe = shutil.which(whisper_bin)
    if not exe:
        raise RuntimeError(f"'{whisper_bin}' not found on PATH (install whisper.cpp, e.g. `brew install whisper-cpp`).")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "speech.wav"
        _write_wav_mono16(wav, mono, sr)
        out = Path(tmp) / "out"
        # No prompt on purpose: the model must not be nudged toward the script it is checking.
        subprocess.run([exe, "-m", str(model), "-l", language, "-np", "-ojf", "-ml", "1", "-sow",
                        "-of", str(out), "-f", str(wav)],
                       check=True, capture_output=True)
        data = json.loads((Path(tmp) / "out.json").read_text(encoding="utf-8"))
    return parse_whisper_json(data)


def speech_spans(words: List[Word], join_gap: float = 0.35) -> List[Tuple[float, float]]:
    spans: List[Tuple[float, float]] = []
    for w in words:
        if spans and w.start_sec - spans[-1][1] <= join_gap:
            spans[-1] = (spans[-1][0], max(spans[-1][1], w.end_sec))
        else:
            spans.append((w.start_sec, w.end_sec))
    return spans


def audit_speech(
    mono: np.ndarray,
    sr: int,
    language: str = "ar",
    expected: Optional[str] = None,
    pause_targets: Optional[Sequence[float]] = None,
    pause_tolerance: float = 0.15,
    min_pause: float = 0.18,
    low_confidence: float = 0.55,
    model: Optional[str] = None,
    whisper_bin: str = "whisper-cli",
    words: Optional[List[Word]] = None,
) -> SpeechAudit:
    """Run the full speech audit. Pass `words` to skip transcription (tests, or a transcript made elsewhere)."""
    model_path = Path("(given words)") if words is not None else find_model(model)
    if words is None:
        words = transcribe(mono, sr, language, model_path, whisper_bin)
    transcript = " ".join(w.text for w in words)
    audit = SpeechAudit(language=language, model=model_path.name, transcript=transcript, words=words,
                        expected=expected)
    audit.speech_spans = speech_spans(words)
    if expected:
        audit.mismatches = compare_words(expected, transcript)
        if language == "ar" and re.search("[\u064B-\u0652]", expected):
            audit.lint_problems = lint_line(expected).problems
    audit.low_confidence = [w for w in words if w.confidence < low_confidence]
    span = (audit.speech_spans[0][0], audit.speech_spans[-1][1]) if audit.speech_spans else None
    audit.pauses = measure_pauses(mono, sr, min_pause=min_pause, span=span)
    if pause_targets is not None:
        audit.pause_issues = check_pauses(audit.pauses, pause_targets, pause_tolerance)
    audit.tail_ratio = round(tail_ratio(mono, sr), 3)
    audit.cut_off = bool(words) and audit.tail_ratio > 0.6
    return audit

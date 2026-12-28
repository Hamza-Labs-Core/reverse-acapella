"""Lint Arabic voice lines before they go to a voice or video generator.

Generated Arabic voices mispronounce text that is not fully marked. A line passes only when:
  - every letter carries a haraka (fatha, damma, kasra, sukun or tanween), with shadda where it is doubled.
    Exempt: the long-vowel letters ا ى آ, the «ال» before a sun letter (the shadda sits on the next letter),
    and و/ي used as a long vowel right after a matching damma/kasra;
  - a line of more than four words has a pause mark (، … . ! ؟ ? :) inside it;
  - waqf: the last letter before every pause, and at the end of the line, takes sukun. Exempt: words ending in a
    long vowel, and dialect words whose final vowel belongs to the word (see WAQF_OK). Tanween fath at a stop is
    said as a long a, so it must be written ـَا, not ـًا.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List

FATHATAN, DAMMATAN, KASRATAN = "\u064B", "\u064C", "\u064D"
FATHA, DAMMA, KASRA, SHADDA, SUKUN = "\u064E", "\u064F", "\u0650", "\u0651", "\u0652"
DAGGER_ALIF = "\u0670"
HARAKAT = {FATHATAN, DAMMATAN, KASRATAN, FATHA, DAMMA, KASRA, SUKUN}
LETTER = re.compile("[\u0621-\u064A]")
WORD = re.compile("[\u0621-\u064A\u064B-\u0652\u0670]+")
PAUSE = "،…\\.!؟?:"
SUN_LETTERS = set("تثدذرزسشصضطظلن")
LONG_VOWELS = set("اىآ")
# Dialect words whose final vowel is part of the word, so they keep it at a stop.
WAQF_OK = {"إِنْتَ", "وِإِنْتَ", "إِنْتِ", "هُوَّ", "هِيَّ"}


@dataclass
class LintResult:
    line: str
    problems: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _letters(word: str):
    """Yield (letter, marks) for each letter of a word."""
    chars = list(word)
    for i, c in enumerate(chars):
        if not LETTER.match(c):
            continue
        marks = ""
        j = i + 1
        while j < len(chars) and not LETTER.match(chars[j]):
            marks += chars[j]
            j += 1
        yield c, marks


def _word_problems(word: str) -> List[str]:
    out: List[str] = []
    pairs = list(_letters(word))
    prev_vowel = None
    for n, (c, marks) in enumerate(pairs):
        has = any(m in HARAKAT for m in marks) or DAGGER_ALIF in marks
        nxt = pairs[n + 1][0] if n + 1 < len(pairs) else ""
        ok = has
        if c in LONG_VOWELS:
            ok = True
        elif c == "ل" and n >= 1 and pairs[n - 1][0] == "ا" and n <= 2 and nxt in SUN_LETTERS and not has:
            ok = True  # «ال» before a sun letter
        elif c == "و" and prev_vowel == DAMMA and not has:
            ok = True
        elif c == "ي" and prev_vowel == KASRA and not has:
            ok = True
        elif SHADDA in marks and not has:
            out.append(f"{word}: «{c}» has a shadda but no haraka")
            ok = True
        if not ok:
            out.append(f"{word}: «{c}» unmarked")
        prev_vowel = next((m for m in marks if m in HARAKAT), None)
    return out


def _waqf_problems(line: str) -> List[str]:
    out: List[str] = []
    for m in re.finditer(rf"({WORD.pattern})\s*(?=[{PAUSE}]|$)", line.strip()):
        w = m.group(1)
        if w in WAQF_OK:
            continue
        pairs = list(_letters(w))
        if not pairs:
            continue
        c, marks = pairs[-1]
        prev_marks = pairs[-2][1] if len(pairs) > 1 else ""
        if SUKUN in marks:
            continue
        if FATHATAN in prev_marks + marks:
            out.append(f"{w}: tanween at a stop is said as a long a; write ـَا, not ـًا")
            continue
        if c in LONG_VOWELS:
            continue
        if (c == "و" and DAMMA in prev_marks and not marks) or (c == "ي" and KASRA in prev_marks and not marks):
            continue
        out.append(f"{w}: stops here, so its last letter takes sukun (waqf)")
    return out


def lint_line(line: str) -> LintResult:
    """Check one Arabic voice line. Non-Arabic lines pass untouched."""
    problems: List[str] = []
    if not LETTER.search(line):
        return LintResult(line)
    problems += _waqf_problems(line)
    for w in WORD.findall(line):
        problems += _word_problems(w)
    inner = line.strip()[:-1]
    if len(line.split()) > 4 and not re.search(f"[{PAUSE}]", inner):
        problems.append("no pause mark inside a line of more than 4 words")
    return LintResult(line, problems)


def lint_lines(lines: Iterable[str]) -> List[LintResult]:
    return [lint_line(x) for x in lines if x.strip()]

"""Tests for the Arabic voice-line lint (full harakat, shadda with haraka, pause marks, waqf)."""
from __future__ import annotations

from reverse_acapella.arabic_lint import lint_line
from reverse_acapella.lint_cli import main as lint_main


def test_fully_marked_line_passes() -> None:
    assert lint_line("إِلَى هُنَا، تَنْتَهِي نَشْرَتُنَا… وَتَبْدَأُ نَشْرَتُكْ.").ok


def test_bare_text_fails_on_every_letter() -> None:
    r = lint_line("الكبسة جاهزة")
    assert not r.ok
    assert any("«ك» unmarked" in p for p in r.problems)


def test_shadda_needs_a_haraka() -> None:
    r = lint_line("عِنْدِي سِرّ ثَانِي.")
    assert any("shadda but no haraka" in p for p in r.problems)
    assert lint_line("عِنْدِي سِرّْ ثَانِي.").ok


def test_waqf_requires_sukun_before_a_pause() -> None:
    r = lint_line("اِسْمُهُ، ابْنُ بَطُّوطَةْ.")
    assert any("اِسْمُهُ" in p and "waqf" in p for p in r.problems)
    assert lint_line("اِسْمُهْ، ابْنُ بَطُّوطَةْ.").ok


def test_tanween_fath_at_a_stop_is_written_as_long_a() -> None:
    assert not lint_line("لَا تَبْقَى سِرًّا.").ok
    assert lint_line("لَا تَبْقَى سِرَّا.").ok


def test_long_vowel_and_dialect_endings_are_exempt() -> None:
    assert lint_line("يَا مَامَا.").ok
    assert lint_line("وِإِنْتَ، شُو أَكَلْتْ؟").ok


def test_sun_letter_article_is_exempt() -> None:
    assert lint_line("الشَّمْسْ.").ok
    assert not lint_line("البَحْرْ.").ok  # moon letter: the ل needs its sukun
    assert lint_line("الْبَحْرْ.").ok


def test_long_line_needs_a_pause_mark() -> None:
    r = lint_line("وَأَهَمُّ أَخْبَارِ الْيَوْمْ مِنْ عِنْدِنَا هُنَا.")
    assert any("no pause mark" in p for p in r.problems)


def test_non_arabic_lines_pass() -> None:
    assert lint_line("Hello there.").ok


def test_lint_cli_exit_codes(capsys) -> None:
    assert lint_main(["يَا مَامَا."]) == 0
    assert lint_main(["الكبسة جاهزة"]) == 1
    assert "1 of 1 lines fail" in capsys.readouterr().out

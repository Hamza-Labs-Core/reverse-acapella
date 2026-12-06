"""TDD tests for structured logging & stage tracing."""
from __future__ import annotations

from pathlib import Path
from reverse_acapella.logging_utils import DEFAULT_LOG_FILE, get_logger, trace_stage


def test_default_log_file_and_stage_trace(tmp_path: Path) -> None:
    per_run = tmp_path / "run_trace.log"
    logger = get_logger("reverse_acapella.test_trace", per_run_log_path=per_run)

    with trace_stage(logger, "unit_stage", sample_rate=48000, events=3):
        logger.info("inside_stage_marker")

    # Flush handlers
    for h in logger.handlers:
        h.flush()

    assert DEFAULT_LOG_FILE.exists()
    assert per_run.exists()
    content = per_run.read_text(encoding="utf-8")
    assert "stage=unit_stage" in content
    assert "status=start" in content
    assert "status=done" in content
    assert "duration_ms=" in content
    assert "inside_stage_marker" in content


def test_no_duplicate_handlers(tmp_path: Path) -> None:
    per_run = tmp_path / "dup.log"
    l1 = get_logger("reverse_acapella.dup_check", per_run_log_path=per_run)
    count1 = len(l1.handlers)
    l2 = get_logger("reverse_acapella.dup_check", per_run_log_path=per_run)
    assert len(l2.handlers) == count1

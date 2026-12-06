"""Structured tracing and file logging utilities for Reverse Acapella."""
from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = PACKAGE_ROOT / "logs"
DEFAULT_LOG_FILE = DEFAULT_LOG_DIR / "reverse_acapella.log"


def _fmt_fields(fields: dict[str, Any]) -> str:
    parts = []
    for k, v in fields.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.3f}")
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def get_logger(
    name: str = "reverse_acapella",
    per_run_log_path: Optional[Path] = None,
    verbose: bool = False,
) -> logging.Logger:
    """Return a structured logger writing traces to DEFAULT_LOG_FILE (and optional per-run log)."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    target_files = [DEFAULT_LOG_FILE.resolve()]
    if per_run_log_path is not None:
        per_run = Path(per_run_log_path)
        per_run.parent.mkdir(parents=True, exist_ok=True)
        target_files.append(per_run.resolve())

    existing_file_paths = {
        Path(getattr(h, "baseFilename", "")).resolve()
        for h in logger.handlers
        if isinstance(h, logging.FileHandler)
    }

    for fpath in target_files:
        if fpath not in existing_file_paths:
            fh = logging.FileHandler(fpath, mode="a", encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
            existing_file_paths.add(fpath)

    has_console = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )
    if not has_console:
        ch = logging.StreamHandler(sys.stderr)
        ch.setLevel(logging.INFO if verbose else logging.WARNING)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        for h in logger.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setLevel(logging.INFO if verbose else logging.WARNING)

    return logger


@contextmanager
def trace_stage(logger: logging.Logger, stage: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Context manager emitting structured start/done/error trace logs with millisecond duration."""
    extra_meta: dict[str, Any] = dict(fields)
    start_msg = f"stage={stage} status=start"
    if extra_meta:
        start_msg += " " + _fmt_fields(extra_meta)
    logger.info(start_msg)

    t0 = time.perf_counter()
    try:
        yield extra_meta
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.exception(
            f"stage={stage} status=error duration_ms={elapsed_ms:.2f} error={type(exc).__name__}:{exc}"
        )
        raise
    else:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        done_msg = f"stage={stage} status=done duration_ms={elapsed_ms:.2f}"
        if extra_meta:
            done_msg += " " + _fmt_fields(extra_meta)
        logger.info(done_msg)

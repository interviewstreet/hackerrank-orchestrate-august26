"""Provider-neutral application logging configuration for the CLI.

This module configures a single, dedicated application logger for
`code/main.py`: always to stderr, and optionally also to a caller-supplied
log file. It never configures the Python root logger (so importing/using
this module cannot cause duplicate handlers or interfere with any other
library's own logging setup), and it never writes to stdout -- stdout is
reserved for `--help` and is otherwise unused by this CLI.

Safety contract: this module never logs raw message text/body, raw media
content or media IDs, credentials/tokens/secrets, or organizer-only labels.
Callers are responsible for passing only already-safe, already-typed,
already-redacted diagnostic strings (e.g. counts, ids in the public
`msg_###`/`message_####` namespaces, check names, exception summaries) --
this module itself performs no content inspection of what it is asked to
log; it only controls *where* (stderr / optional file) and *how much*
(level, via `verbose`) logging is emitted.

Deterministic and stdlib-only: only Python's built-in `logging` module is
used. Log record timestamps are inherently non-deterministic wall-clock
values, which is expected and fine for diagnostics -- this module is never
used for submission output (`output.csv`/handoff JSONL), which must stay
deterministic and is written exclusively by `router.output`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Dedicated logger name for this application. Never the root logger name
# (""), so configuring this logger can never implicitly reconfigure or
# duplicate handlers on the root logger or any other library's logger.
LOGGER_NAME = "router.cli"

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(log_file: str | Path | None = None, verbose: bool = False) -> logging.Logger:
    """Configure and return the dedicated application logger.

    - Always attaches a stderr handler; stdout is never used.
    - When `log_file` is given, also attaches a file handler writing to
      that path (parent directories are created if needed).
    - `verbose=False` (default) sets level `INFO`; `verbose=True` sets
      level `DEBUG`.
    - Idempotent: calling this more than once (e.g. across tests within
      the same process) replaces this logger's own handlers rather than
      accumulating duplicates. The root logger is never touched, so this
      never causes root-logger duplication.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    # Never propagate to the root logger: this logger's own handlers are
    # the sole destination for its records, so root-logger configuration
    # (or lack thereof) can never cause duplicate output.
    logger.propagate = False

    # Idempotent reconfiguration: drop any handlers from a prior call in
    # this process (e.g. repeated CLI invocations within one test run)
    # before attaching fresh ones for this call's requested destinations.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_LOG_FORMAT)

    stderr_handler = logging.StreamHandler(stream=sys.stderr)
    stderr_handler.setFormatter(formatter)
    logger.addHandler(stderr_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger() -> logging.Logger:
    """Return the dedicated application logger without altering its
    existing configuration. Safe to call before `configure_logging` (the
    logger simply has no handlers yet, matching Python logging defaults)."""
    return logging.getLogger(LOGGER_NAME)

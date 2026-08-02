"""
Structured Logging Module

Provides consistent, structured logging across all components
with support for context tracking and performance metrics.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from typing import Any, Callable, Generator

from code.config import get_config


@dataclass
class LogContext:
    """Context information for structured logging."""

    component: str
    operation: str
    message_id: str | None = None
    user_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert context to dictionary for logging."""
        result = {
            "component": self.component,
            "operation": self.operation,
        }
        if self.message_id:
            result["message_id"] = self.message_id
        if self.user_id:
            result["user_id"] = self.user_id
        result.update(self.extra)
        return result


class StructuredFormatter(logging.Formatter):
    """Custom formatter that includes structured context."""

    def format(self, record: logging.LogRecord) -> str:
        # Add timestamp in ISO format
        record.iso_timestamp = datetime.now().isoformat()

        # Extract context if available
        context = getattr(record, "context", None)
        if context:
            record.context_str = " | ".join(
                f"{k}={v}" for k, v in context.items() if v is not None
            )
        else:
            record.context_str = ""

        return super().format(record)


class ContextLogger:
    """
    Logger wrapper that supports structured context.

    Usage:
        logger = get_logger("data_loader")
        logger.info("Loading CSV", context=LogContext("loader", "load_csv"))
    """

    def __init__(self, name: str):
        self._logger = logging.getLogger(name)
        self._context_stack: list[LogContext] = []

    @property
    def current_context(self) -> LogContext | None:
        """Get the current context from the stack."""
        return self._context_stack[-1] if self._context_stack else None

    def push_context(self, context: LogContext) -> None:
        """Push a new context onto the stack."""
        self._context_stack.append(context)

    def pop_context(self) -> LogContext | None:
        """Pop the current context from the stack."""
        return self._context_stack.pop() if self._context_stack else None

    def _log(
        self,
        level: int,
        msg: str,
        context: LogContext | None = None,
        **kwargs: Any,
    ) -> None:
        """Internal logging method with context support."""
        ctx = context or self.current_context
        extra = {"context": ctx.to_dict() if ctx else None}
        self._logger.log(level, msg, extra=extra, **kwargs)

    def debug(self, msg: str, context: LogContext | None = None, **kwargs: Any) -> None:
        self._log(logging.DEBUG, msg, context, **kwargs)

    def info(self, msg: str, context: LogContext | None = None, **kwargs: Any) -> None:
        self._log(logging.INFO, msg, context, **kwargs)

    def warning(self, msg: str, context: LogContext | None = None, **kwargs: Any) -> None:
        self._log(logging.WARNING, msg, context, **kwargs)

    def error(self, msg: str, context: LogContext | None = None, **kwargs: Any) -> None:
        self._log(logging.ERROR, msg, context, **kwargs)

    def critical(self, msg: str, context: LogContext | None = None, **kwargs: Any) -> None:
        self._log(logging.CRITICAL, msg, context, **kwargs)

    def exception(self, msg: str, context: LogContext | None = None, **kwargs: Any) -> None:
        self._log(logging.ERROR, msg, context, exc_info=True, **kwargs)


# Module-level logger cache
_loggers: dict[str, ContextLogger] = {}
_initialized = False


def setup_logging() -> None:
    """
    Initialize the logging system with configured settings.

    Should be called once at application startup.
    """
    global _initialized
    if _initialized:
        return

    config = get_config()
    log_config = config.logging

    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_config.level.upper()))

    # Clear existing handlers
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_config.level.upper()))

    # Use structured format
    formatter = StructuredFormatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s | %(context_str)s",
        datefmt=log_config.date_format,
    )
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (optional)
    if log_config.log_to_file:
        log_config.log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_config.log_file_path)
        file_handler.setLevel(getattr(logging, log_config.level.upper()))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    _initialized = True


def get_logger(name: str) -> ContextLogger:
    """
    Get or create a named logger.

    Args:
        name: Logger name (typically module name)

    Returns:
        ContextLogger instance
    """
    if not _initialized:
        setup_logging()

    if name not in _loggers:
        _loggers[name] = ContextLogger(name)

    return _loggers[name]


@contextmanager
def log_context(
    logger: ContextLogger,
    context: LogContext,
) -> Generator[LogContext, None, None]:
    """
    Context manager for scoped logging context.

    Usage:
        with log_context(logger, LogContext("loader", "process")):
            logger.info("Processing...")
    """
    logger.push_context(context)
    try:
        yield context
    finally:
        logger.pop_context()


@contextmanager
def log_operation(
    logger: ContextLogger,
    component: str,
    operation: str,
    message_id: str | None = None,
    user_id: str | None = None,
    log_start: bool = True,
    log_end: bool = True,
) -> Generator[LogContext, None, None]:
    """
    Context manager for logging an operation with timing.

    Usage:
        with log_operation(logger, "loader", "load_csv") as ctx:
            # Do work
            ctx.extra["rows_loaded"] = 100
    """
    context = LogContext(
        component=component,
        operation=operation,
        message_id=message_id,
        user_id=user_id,
    )
    start_time = time.perf_counter()

    if log_start:
        logger.info(f"Starting {operation}", context=context)

    logger.push_context(context)
    try:
        yield context
        elapsed = time.perf_counter() - start_time
        context.extra["elapsed_ms"] = round(elapsed * 1000, 2)
        if log_end:
            logger.info(f"Completed {operation}", context=context)
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        context.extra["elapsed_ms"] = round(elapsed * 1000, 2)
        context.extra["error"] = str(e)
        logger.error(f"Failed {operation}: {e}", context=context)
        raise
    finally:
        logger.pop_context()


def log_function(
    component: str,
    operation: str | None = None,
) -> Callable:
    """
    Decorator for logging function calls with timing.

    Usage:
        @log_function("loader", "load_messages")
        def load_messages():
            ...
    """

    def decorator(func: Callable) -> Callable:
        op_name = operation or func.__name__
        logger = get_logger(component)

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with log_operation(logger, component, op_name):
                return func(*args, **kwargs)

        return wrapper

    return decorator


@dataclass
class PerformanceMetrics:
    """Tracks performance metrics for a component."""

    component: str
    operation_times: dict[str, list[float]] = field(default_factory=dict)
    operation_counts: dict[str, int] = field(default_factory=dict)
    error_counts: dict[str, int] = field(default_factory=dict)

    def record_operation(self, operation: str, elapsed_ms: float) -> None:
        """Record a completed operation."""
        if operation not in self.operation_times:
            self.operation_times[operation] = []
            self.operation_counts[operation] = 0
        self.operation_times[operation].append(elapsed_ms)
        self.operation_counts[operation] += 1

    def record_error(self, operation: str) -> None:
        """Record an error for an operation."""
        if operation not in self.error_counts:
            self.error_counts[operation] = 0
        self.error_counts[operation] += 1

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of all metrics."""
        summary = {"component": self.component, "operations": {}}
        for op, times in self.operation_times.items():
            summary["operations"][op] = {
                "count": self.operation_counts.get(op, 0),
                "errors": self.error_counts.get(op, 0),
                "avg_ms": round(sum(times) / len(times), 2) if times else 0,
                "min_ms": round(min(times), 2) if times else 0,
                "max_ms": round(max(times), 2) if times else 0,
            }
        return summary


# Module-level metrics registry
_metrics: dict[str, PerformanceMetrics] = {}


def get_metrics(component: str) -> PerformanceMetrics:
    """Get or create metrics tracker for a component."""
    if component not in _metrics:
        _metrics[component] = PerformanceMetrics(component)
    return _metrics[component]


def get_all_metrics() -> dict[str, Any]:
    """Get summary of all component metrics."""
    return {name: metrics.get_summary() for name, metrics in _metrics.items()}

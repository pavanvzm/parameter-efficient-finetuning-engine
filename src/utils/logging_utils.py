"""Logging utilities for the PEFT Engine.

Provides structured logging with Rich console output, file rotation,
and structured log records suitable for production monitoring.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

import yaml


def _load_logging_config() -> dict:
    """Load logging configuration from package defaults."""
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": (
                    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | "
                    "%(message)s"
                ),
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
            "rich": {
                "format": "%(message)s",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": "INFO",
                "formatter": "standard",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "DEBUG",
                "formatter": "standard",
                "filename": "logs/peft_engine.log",
                "maxBytes": 10_485_760,  # 10 MB
                "backupCount": 5,
                "encoding": "utf-8",
            },
        },
        "loggers": {
            "peft_engine": {
                "handlers": ["console", "file"],
                "level": "INFO",
                "propagate": False,
            },
            "transformers": {
                "handlers": ["console"],
                "level": "WARNING",
                "propagate": False,
            },
            "datasets": {
                "handlers": ["console"],
                "level": "WARNING",
                "propagate": False,
            },
            "bitsandbytes": {
                "handlers": ["console"],
                "level": "WARNING",
                "propagate": False,
            },
            "unsloth": {
                "handlers": ["console"],
                "level": "WARNING",
                "propagate": False,
            },
        },
        "root": {
            "handlers": ["console"],
            "level": "INFO",
        },
    }


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Get a configured logger instance.

    Args:
        name: Logger name, typically ``__name__``.
        level: Optional override log level (e.g. ``"DEBUG"``, ``"INFO"``).

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    if level:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Ensure handlers are attached for the root peft_engine namespace
    if not logger.handlers:
        config = _load_logging_config()
        log_file = Path(config["handlers"]["file"]["filename"])
        log_file.parent.mkdir(parents=True, exist_ok=True)

        logger.setLevel(logging.DEBUG)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level or "INFO"))
        console_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        console_handler.setFormatter(console_fmt)
        logger.addHandler(console_handler)

        # File handler (only for peft_engine namespace)
        if name.startswith("peft_engine") or name == "__main__":
            file_handler = RotatingFileHandler(
                filename=str(log_file),
                maxBytes=10_485_760,
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            file_fmt = logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"  # noqa: E501
            )
            file_handler.setFormatter(file_fmt)
            logger.addHandler(file_handler)

    return logger


def set_log_level(level: str) -> None:
    """Globally set the log level for the peft_engine logger tree.

    Args:
        level: One of ``"DEBUG"``, ``"INFO"``, ``"WARNING"``, ``"ERROR"``, ``"CRITICAL"``.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.getLogger("peft_engine").setLevel(numeric_level)


class LoggerMixin:
    """Mixin class that provides a ``self.logger`` attribute.

    Usage:
        >>> class MyClass(LoggerMixin):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.logger.info("MyClass initialized")
    """

    @property
    def logger(self) -> logging.Logger:
        """Logger instance for the containing class."""
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__module__)
        return self._logger

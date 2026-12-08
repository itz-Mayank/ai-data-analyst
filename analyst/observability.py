"""Structured (JSON-lines) logging plus a small per-turn trace used by the UI and the eval runner.

Every log record is one JSON object so it can be shipped to any log backend as-is.
API keys never reach the logger: only model names, token counts, timings and tool names are logged.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(log_dir: str = "logs", level: str = "INFO") -> None:
    """Configure the 'analyst' logger once: JSON lines to stderr and to logs/analyst.jsonl."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    logger = logging.getLogger("analyst")
    logger.setLevel(level.upper())
    logger.propagate = False
    formatter = JsonFormatter()

    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    try:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(log_dir) / "analyst.jsonl", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:  # read-only filesystem (e.g. some containers): stderr only
        logger.warning("file logging disabled", extra={"fields": {"log_dir": log_dir}})
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"analyst.{name}")


def log_event(logger: logging.Logger, msg: str, **fields: Any) -> None:
    logger.info(msg, extra={"fields": fields})


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass
class Span:
    kind: str  # "llm" | "tool"
    name: str
    duration_ms: float
    ok: bool = True
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    """Everything that happened while answering one question."""

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.time)
    spans: list[Span] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    duration_ms: float = 0.0

    @contextmanager
    def span(self, kind: str, name: str, **detail: Any):
        start = time.perf_counter()
        record = Span(kind=kind, name=name, duration_ms=0.0, detail=dict(detail))
        try:
            yield record
        except Exception as exc:
            record.ok = False
            record.detail["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.duration_ms = round((time.perf_counter() - start) * 1000, 1)
            self.spans.append(record)

    def finish(self) -> None:
        self.duration_ms = round((time.time() - self.started) * 1000, 1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

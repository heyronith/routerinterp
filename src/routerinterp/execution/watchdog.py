"""Aggregate wall-clock watchdog for Modal application lifecycle stages."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


class WatchdogTimeoutError(TimeoutError):
    """Raised when the aggregate wall-clock limit is exceeded."""


class WatchdogCancellationError(RuntimeError):
    """Raised when remote cancellation fails after a watchdog timeout."""


StopFn = Callable[[], Any]


@dataclass
class AggregateWatchdog:
    """Cover startup, image construction, compilation, and cancellation.

    ``stop_fn`` must attempt remote termination (e.g. Modal app stop). When
    ``stop_fn`` raises or returns a falsy ``ok``/``success`` payload, the
    watchdog raises :class:`WatchdogCancellationError` after recording the
    failure so operators can verify remote state manually.
    """

    limit_seconds: float
    stop_fn: StopFn
    clock: Callable[[], float] = time.monotonic
    started_at: float | None = None
    stopped: bool = False
    stop_result: Any = None
    stop_error: BaseException | None = None
    stages: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def start(self) -> None:
        with self._lock:
            if self.started_at is None:
                self.started_at = self.clock()
                logger.info(
                    "aggregate_watchdog_start limit_seconds=%.3f",
                    self.limit_seconds,
                )

    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, self.clock() - self.started_at)

    def remaining(self) -> float:
        return max(0.0, self.limit_seconds - self.elapsed())

    def mark_stage(self, name: str, *, detail: str | None = None) -> None:
        self.start()
        entry = {
            "stage": name,
            "elapsed_seconds": self.elapsed(),
            "remaining_seconds": self.remaining(),
            "detail": detail,
        }
        self.stages.append(entry)
        logger.info(
            "aggregate_watchdog_stage stage=%s elapsed=%.3f remaining=%.3f detail=%s",
            name,
            entry["elapsed_seconds"],
            entry["remaining_seconds"],
            detail,
        )
        self.check(stage=name)

    def check(self, *, stage: str | None = None) -> None:
        self.start()
        if self.elapsed() <= self.limit_seconds:
            return
        self._trigger_stop(stage=stage or "check")

    def start_background_poller(
        self, *, interval_seconds: float = 5.0
    ) -> threading.Thread:
        """Poll the aggregate limit while a blocking remote operation runs."""
        self.start()
        stop_event = threading.Event()

        def _loop() -> None:
            while not stop_event.wait(interval_seconds):
                if self.stopped:
                    return
                try:
                    self.check(stage="background_poll")
                except (WatchdogTimeoutError, WatchdogCancellationError):
                    return

        thread = threading.Thread(
            target=_loop,
            name="aggregate-watchdog",
            daemon=True,
        )
        thread.stop_event = stop_event  # type: ignore[attr-defined]
        thread.start()
        return thread

    def stop_background_poller(self, thread: threading.Thread | None) -> None:
        if thread is None:
            return
        stop_event = getattr(thread, "stop_event", None)
        if stop_event is not None:
            stop_event.set()
        thread.join(timeout=1.0)

    def _trigger_stop(self, *, stage: str) -> None:
        with self._lock:
            if not self.stopped:
                logger.error(
                    "aggregate_watchdog_timeout stage=%s elapsed=%.3f limit=%.3f",
                    stage,
                    self.elapsed(),
                    self.limit_seconds,
                )
                try:
                    self.stop_result = self.stop_fn()
                except BaseException as exc:  # noqa: BLE001 — surface cancel failure
                    self.stop_error = exc
                    self.stopped = True
                    raise WatchdogCancellationError(
                        f"watchdog timeout at stage={stage!r}; "
                        f"remote stop failed: {exc}"
                    ) from exc
                self.stopped = True
                if self._stop_failed(self.stop_result):
                    raise WatchdogCancellationError(
                        f"watchdog timeout at stage={stage!r}; "
                        f"remote stop reported failure: {self.stop_result!r}"
                    )
        raise WatchdogTimeoutError(
            f"aggregate wall-clock limit {self.limit_seconds}s exceeded "
            f"at stage={stage!r} (elapsed={self.elapsed():.3f}s); "
            "remote stop invoked"
        )

    @staticmethod
    def _stop_failed(result: Any) -> bool:
        if result is None:
            return False
        if result is False:
            return True
        if isinstance(result, dict):
            if result.get("ok") is False or result.get("success") is False:
                return True
            if str(result.get("status", "")).lower() in {"failed", "error"}:
                return True
            return False
        getter = getattr(result, "get", None)
        if callable(getter):
            if getter("ok") is False or getter("success") is False:
                return True
            if str(getter("status", "") or "").lower() in {"failed", "error"}:
                return True
        return False

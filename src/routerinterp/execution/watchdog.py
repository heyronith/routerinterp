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

    ``stop_fn`` must attempt remote termination and return verified evidence.
    Background poller failures are stored on ``background_error`` and re-raised
    in the controlling process via :meth:`raise_if_failed`.
    """

    limit_seconds: float
    stop_fn: StopFn
    clock: Callable[[], float] = time.monotonic
    started_at: float | None = None
    stopped: bool = False
    stop_result: Any = None
    stop_error: BaseException | None = None
    background_error: BaseException | None = None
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
        self.raise_if_failed()
        self.check(stage=name)

    def check(self, *, stage: str | None = None) -> None:
        self.start()
        self.raise_if_failed()
        if self.elapsed() <= self.limit_seconds:
            return
        self._trigger_stop(stage=stage or "check")

    def raise_if_failed(self) -> None:
        """Propagate a background watchdog failure into the controlling process."""
        err = self.background_error
        if err is not None:
            raise err

    def start_background_poller(
        self, *, interval_seconds: float = 5.0
    ) -> threading.Thread:
        """Poll the aggregate limit while a blocking remote operation runs.

        Must be started before any potentially blocking Modal lifecycle call
        (including ``app.run()`` entry). Failures are recorded on
        ``background_error`` for the controlling process to re-raise.
        """
        self.start()
        stop_event = threading.Event()

        def _loop() -> None:
            while not stop_event.wait(interval_seconds):
                if self.stopped:
                    return
                try:
                    if self.elapsed() > self.limit_seconds:
                        self._trigger_stop(stage="background_poll")
                except (WatchdogTimeoutError, WatchdogCancellationError) as exc:
                    with self._lock:
                        if self.background_error is None:
                            self.background_error = exc
                    return
                except BaseException as exc:  # noqa: BLE001 — surface unexpected
                    with self._lock:
                        if self.background_error is None:
                            self.background_error = exc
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
                    err = WatchdogCancellationError(
                        f"watchdog timeout at stage={stage!r}; "
                        f"remote stop failed: {exc}"
                    )
                    self.background_error = err
                    raise err from exc
                self.stopped = True
                if self._stop_failed(self.stop_result):
                    err = WatchdogCancellationError(
                        f"watchdog timeout at stage={stage!r}; "
                        f"remote stop reported failure: {self.stop_result!r}"
                    )
                    self.background_error = err
                    raise err
                if not self._stop_verified(self.stop_result):
                    err = WatchdogCancellationError(
                        f"watchdog timeout at stage={stage!r}; "
                        f"remote stop lacked verification evidence: "
                        f"{self.stop_result!r}"
                    )
                    self.background_error = err
                    raise err
        timeout = WatchdogTimeoutError(
            f"aggregate wall-clock limit {self.limit_seconds}s exceeded "
            f"at stage={stage!r} (elapsed={self.elapsed():.3f}s); "
            "remote stop verified"
        )
        self.background_error = timeout
        raise timeout

    @staticmethod
    def _stop_failed(result: Any) -> bool:
        if result is None:
            return True
        if result is False:
            return True
        if isinstance(result, dict):
            if result.get("ok") is False or result.get("success") is False:
                return True
            if result.get("verified") is False:
                return True
            if str(result.get("status", "")).lower() in {"failed", "error"}:
                return True
            return False
        getter = getattr(result, "get", None)
        if callable(getter):
            if getter("ok") is False or getter("success") is False:
                return True
            if getter("verified") is False:
                return True
            if str(getter("status", "") or "").lower() in {"failed", "error"}:
                return True
        return False

    @staticmethod
    def _stop_verified(result: Any) -> bool:
        """Require explicit verification evidence; never infer success."""
        if not isinstance(result, dict):
            return False
        if result.get("ok") is not True:
            return False
        if result.get("verified") is not True:
            return False
        if not result.get("app_id"):
            return False
        state = str(result.get("state", "")).upper()
        if state not in {"STOPPED", "DISABLED"}:
            return False
        return True

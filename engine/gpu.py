"""Single-thread priority executor owning all Apple Silicon MLX Metal evaluations.

MLX Metal command buffers can contend or crash if multiple threads evaluate graphs
concurrently. A single dedicated worker thread executes jobs strictly by priority:
  ASR (0) > TTS (1) > TRANSLATE (2)
Translation calls yield back to this queue every ~4 tokens so streaming ASR is never starved.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from enum import IntEnum
from typing import Any, TypeVar

T = TypeVar("T")


class Priority(IntEnum):
    ASR = 0
    TTS = 1
    TRANSLATE = 2


class MLXExecutor:
    """Dedicated single-thread priority executor tracking active GPU busy share."""

    def __init__(self, name: str = "mlx-gpu-worker") -> None:
        self._pq: queue.PriorityQueue[tuple[int, int, Callable[[], Any] | None, Future[Any] | None]] = (
            queue.PriorityQueue()
        )
        self._counter = itertools.count()
        self._stop_event = threading.Event()
        self._busy_time_s = 0.0
        self._busy_by_priority: dict[Priority, float] = {
            Priority.ASR: 0.0,
            Priority.TTS: 0.0,
            Priority.TRANSLATE: 0.0,
        }
        self._started_at = time.perf_counter()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, priority: Priority, fn: Callable[[], T]) -> Future[T]:
        fut: Future[T] = Future()
        seq = next(self._counter)
        self._pq.put((int(priority), seq, fn, fut))
        return fut

    def run_sync(self, priority: Priority, fn: Callable[[], T]) -> T:
        return self.submit(priority, fn).result()

    @property
    def busy_ratio(self) -> float:
        with self._lock:
            elapsed = max(1e-6, time.perf_counter() - self._started_at)
            return min(1.0, self._busy_time_s / elapsed)

    def busy_breakdown(self) -> dict[str, float]:
        with self._lock:
            elapsed = max(1e-6, time.perf_counter() - self._started_at)
            return {
                p.name: min(1.0, secs / elapsed)
                for p, secs in self._busy_by_priority.items()
            }

    def reset_metrics(self) -> None:
        with self._lock:
            self._busy_time_s = 0.0
            for p in self._busy_by_priority:
                self._busy_by_priority[p] = 0.0
            self._started_at = time.perf_counter()

    def shutdown(self, wait: bool = True) -> None:
        self._stop_event.set()
        self._pq.put((999, next(self._counter), None, None))
        if wait and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            prio_val, _, fn, fut = self._pq.get()
            if fn is None or fut is None:
                break
            if fut.set_running_or_notify_cancel():
                t0 = time.perf_counter()
                try:
                    res = fn()
                    fut.set_result(res)
                except BaseException as exc:  # noqa: BLE001
                    fut.set_exception(exc)
                finally:
                    dt = time.perf_counter() - t0
                    with self._lock:
                        self._busy_time_s += dt
                        if prio_val in (int(Priority.ASR), int(Priority.TTS), int(Priority.TRANSLATE)):
                            self._busy_by_priority[Priority(prio_val)] += dt

"""Run analyses outside the interface: progress, cancellation and errors, without Qt.

:class:`ComputeJob` starts the worker (:mod:`.worker`) as a separate process in its own
process group, so that cancelling also ends what the worker started (fTetWild runs in a
process of its own). The worker writes into a temporary folder; only when it finishes
are the results moved to the destination, in one rename. A cancelled or failed job
therefore leaves nothing behind: no temporary folder, no partial results.

Usage::

    job = ComputeJob(request, destination)
    job.start()
    for event in job.events():      # progress, then done or error
        ...
    job.cancel()                    # at any time, from any thread

The interface (pedido 17 onward) polls :meth:`ComputeJob.poll` from a timer.
"""

import contextlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from fea3d.compute.pipeline import AnalysisRequest

#: Seconds to wait after SIGTERM before SIGKILL.
TERMINATE_GRACE = 3.0


class JobState(StrEnum):
    READY = "ready"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Event:
    kind: str  # "progress", "done", "error", "cancelled"
    data: dict = field(default_factory=dict)

    @property
    def fraction(self) -> float:
        return float(self.data.get("fraction", 1.0 if self.kind == "done" else 0.0))


class ComputeJob:
    def __init__(self, request: AnalysisRequest, destination: str | Path):
        self.request = request
        self.destination = Path(destination)
        self.state = JobState.READY
        self.error: str | None = None
        self.result: dict | None = None
        self._process: subprocess.Popen | None = None
        self._folder: Path | None = None
        self._events: queue.Queue[Event] = queue.Queue()
        self._lock = threading.Lock()

    @property
    def work_folder(self) -> Path | None:
        """The temporary folder while the job runs (gone afterwards)."""
        return self._folder

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def start(self) -> None:
        if self.state is not JobState.READY:
            raise RuntimeError(f"the job is already {self.state}")
        if self.destination.exists() and any(self.destination.iterdir()):
            raise FileExistsError(f"{self.destination} is not empty")
        self._folder = Path(tempfile.mkdtemp(prefix="fea3d-job-"))
        request_file = self._folder / "request.json"
        request_file.write_text(self.request.model_dump_json(), encoding="utf-8")
        scratch = self._folder / "tmp"
        scratch.mkdir()
        self._process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "fea3d.compute.worker",
                str(request_file),
                str(self._folder / "out"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self._folder,
            start_new_session=True,  # its own process group: cancel ends its children too
            # Temporary files of the worker and its children go inside the job's folder,
            # so that cancelling removes them too.
            env={**os.environ, "TMPDIR": str(scratch)},
        )
        self.state = JobState.RUNNING
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain_stderr, daemon=True).start()

    def _drain_stderr(self) -> None:
        assert self._process is not None
        self._stderr = self._process.stderr.read() if self._process.stderr else ""

    def _read(self) -> None:
        assert self._process is not None
        assert self._process.stdout is not None
        final: Event | None = None
        for line in self._process.stdout:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = data.pop("event", "progress")
            event = Event(kind, data)
            if kind in ("done", "error"):
                final = event
            else:
                self._events.put(event)
        self._process.wait()
        with self._lock:
            if self.state is JobState.CANCELLED:
                return
            if final is not None and final.kind == "done" and self._process.returncode == 0:
                self._finish(final)
            else:
                message = final.data.get("message") if final else None
                self._fail(
                    message or f"the compute process ended with code {self._process.returncode}"
                )

    def _finish(self, event: Event) -> None:
        assert self._folder is not None
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        if self.destination.exists():
            self.destination.rmdir()  # checked empty at start
        os.replace(self._folder / "out", self.destination)
        self._cleanup()
        self.result = event.data
        self.state = JobState.DONE
        self._events.put(event)

    def _fail(self, message: str) -> None:
        self._cleanup()
        self.error = message
        self.state = JobState.FAILED
        self._events.put(Event("error", {"message": message}))

    def _cleanup(self) -> None:
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)

    def cancel(self) -> None:
        """Stop the job and everything it started, and remove its files."""
        with self._lock:
            if self.state is not JobState.RUNNING or self._process is None:
                return
            self.state = JobState.CANCELLED
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self._process.pid, signal.SIGTERM)
        try:
            self._process.wait(TERMINATE_GRACE)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._process.pid, signal.SIGKILL)
            self._process.wait()
        # Children of the worker (fTetWild) may outlive it for a moment. (macOS answers
        # PermissionError for a group left with only exited processes: nothing to stop.)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self._process.pid, signal.SIGKILL)
        self._cleanup()
        self._events.put(Event("cancelled"))

    def poll(self) -> list[Event]:
        """Events since the last call, without waiting."""
        events = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    def events(self, timeout: float | None = None) -> Iterator[Event]:
        """Events as they come, until done, error or cancelled."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                event = self._events.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError("the job did not finish in time") from None
            yield event
            if event.kind in ("done", "error", "cancelled"):
                return

    def wait(self, timeout: float | None = None) -> JobState:
        for _ in self.events(timeout):
            pass
        return self.state

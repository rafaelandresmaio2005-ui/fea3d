"""Talk to the test bench (pedido 32 firmware) and record a test (pedido 33).

The bench sends one line per sample, ``D,<ms>,<raw>,<force N>,<displacement mm>``, and
answers commands with ``OK,...`` or ``ERR,...`` (see ``firmware/bancada/src/main.cpp``).
:func:`parse_line` reads a line; :class:`Bench` drives the serial port (pyserial);
:func:`record` streams samples into a CSV until stopped, the time in seconds from the
first sample.
"""

import csv
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

CSV_HEADER = ("time_s", "force_n", "displacement_mm")


@dataclass(frozen=True)
class Sample:
    ms: int
    raw: int
    force: float  # N
    displacement: float  # mm


@dataclass(frozen=True)
class Info:
    version: str
    newtons_per_count: float
    offset: int
    mm_per_count: float


class BenchError(RuntimeError):
    pass


def parse_line(line: str) -> Sample | Info | str | None:
    """A sample, the bench's info, an ``OK`` reply (its text), or None for anything else
    (comments, noise). An ``ERR`` line raises BenchError."""
    fields = line.strip().split(",")
    kind = fields[0]
    try:
        if kind == "D" and len(fields) == 5:
            return Sample(int(fields[1]), int(fields[2]), float(fields[3]), float(fields[4]))
        if kind == "I" and len(fields) == 6:
            return Info(fields[2], float(fields[3]), int(fields[4]), float(fields[5]))
    except ValueError:
        return None
    if kind == "OK":
        return ",".join(fields[1:])
    if kind == "ERR":
        raise BenchError(",".join(fields[1:]))
    return None


def write_csv(samples: Iterable[Sample], path: str | Path) -> int:
    """The samples as time (s from the first), force (N), displacement (mm)."""
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        start = None
        for sample in samples:
            start = sample.ms if start is None else start
            seconds = (sample.ms - start) / 1000
            writer.writerow([f"{seconds:.3f}", f"{sample.force:.5f}", f"{sample.displacement:.5f}"])
            count += 1
    return count


class Bench:
    """The bench on a serial port (``/dev/cu.usbserial-...`` on a Mac)."""

    def __init__(self, port: str, baud: int = 115200, timeout: float = 2.0):
        try:
            import serial
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise BenchError("pyserial is needed: pip install pyserial") from error
        self.port = serial.Serial(port, baud, timeout=timeout)
        time.sleep(0.5)  # the ESP32 resets when the port opens
        self.port.reset_input_buffer()

    def lines(self):
        while True:
            raw = self.port.readline()
            if raw:
                yield raw.decode("ascii", errors="replace")

    def send(self, command: str, wait: str | None = None, timeout: float = 10.0):
        """Send ``command``; with ``wait``, the reply starting with it (or Info for I)."""
        self.port.write((command + "\n").encode("ascii"))
        if wait is None:
            return None
        deadline = time.monotonic() + timeout
        for line in self.lines():
            reply = parse_line(line)
            if wait == "I" and isinstance(reply, Info):
                return reply
            if isinstance(reply, str) and reply.startswith(wait):
                return reply
            if time.monotonic() > deadline:
                raise BenchError(f"no reply to {command}")
        return None

    def info(self) -> Info:
        return self.send("I", "I")

    def tare(self) -> str:
        return self.send("T", "T")

    def calibrate(self, grams: float) -> str:
        return self.send(f"C {grams:g}", "C")

    def close(self) -> None:
        self.send("P")
        self.port.close()


def record(
    lines: Iterable[str], path: str | Path, stop: Callable[[Sample], bool] | None = None
) -> int:
    """Samples from ``lines`` into the CSV ``path`` until ``stop(sample)`` or the end."""

    def samples():
        for line in lines:
            sample = parse_line(line)
            if isinstance(sample, Sample):
                yield sample
                if stop is not None and stop(sample):
                    return

    return write_csv(samples(), path)


def break_detector(drop: float = 0.5, minimum: float = 5.0) -> Callable[[Sample], bool]:
    """Stop when the force falls below ``drop`` times its peak (the specimen broke),
    once the peak passed ``minimum`` N."""
    peak = [0.0]

    def stop(sample: Sample) -> bool:
        peak[0] = max(peak[0], sample.force)
        return peak[0] >= minimum and sample.force < drop * peak[0]

    return stop

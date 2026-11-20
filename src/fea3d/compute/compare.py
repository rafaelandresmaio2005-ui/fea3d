"""The same analysis in the six orientations a part can lie on the bed (pedido 20).

Each orientation turns the part (and its loads, which belong to the part) about its
centre and puts it back on the bed; the slicer settings stay the same, so the layers,
walls and infill change with the part. Supports the slicer would add for overhangs are
not part of the analysis.

:class:`ComparisonJob` runs the six analyses one after the other in the compute process
(pedido 16), with one progress for all, and can be cancelled. The results go to one
folder per orientation and ``comparison.yaml`` lists them side by side.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from fea3d.compute.executor import ComputeJob, Event, JobState
from fea3d.compute.pipeline import AnalysisRequest
from fea3d.core.schemas.printing import Orientation

#: Folder name -> rotation about X, Y, Z (degrees): which face of the part goes down.
ORIENTATIONS: dict[str, tuple[float, float, float]] = {
    "as_printed": (0.0, 0.0, 0.0),
    "upside_down": (180.0, 0.0, 0.0),
    "front_down": (90.0, 0.0, 0.0),
    "back_down": (-90.0, 0.0, 0.0),
    "left_down": (0.0, 90.0, 0.0),
    "right_down": (0.0, -90.0, 0.0),
}


@dataclass(frozen=True)
class ComparisonRow:
    orientation: str
    angles: tuple[float, float, float]
    folder: Path | None
    safety_factor: tuple[float, float, float] | None
    max_displacement: float | None
    mode: str | None
    error: str | None = None

    @property
    def nominal(self) -> float:
        if self.safety_factor is None:
            return -math.inf
        return self.safety_factor[1]


def read_row(name: str, folder: Path) -> ComparisonRow:
    summary = yaml.safe_load((folder / "results.yaml").read_text("utf-8"))
    sf = summary.get("safety_factor")
    points = summary.get("critical_points") or []
    return ComparisonRow(
        orientation=name,
        angles=ORIENTATIONS[name],
        folder=folder,
        safety_factor=None if sf is None else (sf["low"], sf["nominal"], sf["high"]),
        max_displacement=summary["max_displacement_mm"],
        mode=points[0]["mode"] if points else None,
    )


def write_comparison(destination: Path, rows: list[ComparisonRow]) -> Path:
    best = max(rows, key=lambda r: r.nominal)
    data = {
        "best": best.orientation,
        "orientations": [
            {
                "orientation": r.orientation,
                "rotation_deg": list(r.angles),
                "folder": None if r.folder is None else r.folder.name,
                "safety_factor": None if r.safety_factor is None else list(r.safety_factor),
                "max_displacement_mm": r.max_displacement,
                "critical_mode": r.mode,
                "error": r.error,
            }
            for r in rows
        ],
    }
    path = destination / "comparison.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def read_comparison(destination: str | Path) -> list[ComparisonRow]:
    destination = Path(destination)
    data = yaml.safe_load((destination / "comparison.yaml").read_text("utf-8"))
    rows = []
    for entry in data["orientations"]:
        folder = None if entry["folder"] is None else destination / entry["folder"]
        sf = entry["safety_factor"]
        rows.append(
            ComparisonRow(
                orientation=entry["orientation"],
                angles=tuple(entry["rotation_deg"]),
                folder=folder,
                safety_factor=None if sf is None else tuple(sf),
                max_displacement=entry["max_displacement_mm"],
                mode=entry["critical_mode"],
                error=entry["error"],
            )
        )
    return rows


class ComparisonJob:
    """Six analyses in a row; ``poll`` gives overall progress, like a ComputeJob."""

    def __init__(self, request: AnalysisRequest, destination: str | Path):
        self.request = request
        self.destination = Path(destination)
        self.names = list(ORIENTATIONS)
        self.rows: list[ComparisonRow] = []
        self.state = JobState.READY
        self._index = -1
        self._job: ComputeJob | None = None

    def start(self) -> None:
        if self.destination.exists() and any(self.destination.iterdir()):
            raise FileExistsError(f"{self.destination} is not empty")
        self.destination.mkdir(parents=True, exist_ok=True)
        self.state = JobState.RUNNING
        self._next()

    def _next(self) -> None:
        self._index += 1
        name = self.names[self._index]
        rx, ry, rz = ORIENTATIONS[name]
        request = self.request.model_copy(update={"orientation": Orientation(rx=rx, ry=ry, rz=rz)})
        self._job = ComputeJob(request, self.destination / name)
        self._job.start()

    def poll(self) -> list[Event]:
        if self.state is not JobState.RUNNING or self._job is None:
            return []
        out = []
        n = len(self.names)
        for event in self._job.poll():
            name = self.names[self._index]
            if event.kind == "progress":
                fraction = (self._index + event.fraction) / n
                out.append(
                    Event("progress", {**event.data, "fraction": fraction, "orientation": name})
                )
            elif event.kind in ("done", "error"):
                if event.kind == "done":
                    self.rows.append(read_row(name, self.destination / name))
                else:
                    self.rows.append(
                        ComparisonRow(
                            name,
                            ORIENTATIONS[name],
                            None,
                            None,
                            None,
                            None,
                            error=event.data.get("message"),
                        )
                    )
                if self._index + 1 < n:
                    self._next()
                else:
                    write_comparison(self.destination, self.rows)
                    self.state = JobState.DONE
                    out.append(
                        Event("done", {"best": max(self.rows, key=lambda r: r.nominal).orientation})
                    )
        return out

    def cancel(self) -> None:
        if self.state is not JobState.RUNNING:
            return
        self.state = JobState.CANCELLED
        if self._job is not None:
            self._job.cancel()
        import shutil

        shutil.rmtree(self.destination, ignore_errors=True)

    def wait(self, timeout: float | None = None, interval: float = 0.1) -> JobState:
        import time

        deadline = None if timeout is None else time.monotonic() + timeout
        while self.state is JobState.RUNNING:
            self.poll()
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("the comparison did not finish in time")
            time.sleep(interval)
        return self.state

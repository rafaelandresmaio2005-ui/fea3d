"""The recommendation engine (pedido 27): which print settings make the part strong and
stiff enough with the least plastic.

1. **Space:** the settings to vary and their ranges (walls, infill density, top and
   bottom layers by default), around what the 3MF has.
2. **Sampling:** a Latin hypercube of ``samples`` settings, each analysed in N1 (the
   whole pipeline, with the settings changed).
3. **Response surface:** quadratic fits, in the settings scaled to [0, 1], of log SF,
   log deflection and mass (log: they are positive and vary by factors).
4. **Optimisation:** every combination of the settings on a fine grid (whole walls and
   layers, 1 % infill) is predicted; those with SF >= the target and deflection <= the
   allowed one are kept, least mass first, and the best ``confirm`` (2-3), different
   from each other, are analysed again to confirm them.

The confirmation runs N1 again with the chosen settings (the surface only predicts).
Confirming in N2, as the plan says, needs the G-code of each setting, which the slicer
makes: export the recommended 3MF (pedido 28), slice it and run N2 on its G-code.

:class:`RecommendationJob` runs it all in the compute process, like the comparison of
orientations, and writes ``recommendation.yaml``.
"""

import itertools
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from fea3d.compute.executor import ComputeJob, Event, JobState
from fea3d.compute.pipeline import AnalysisRequest


@dataclass(frozen=True)
class Parameter:
    """A setting to vary: its slicer keys (all set to the same value), range and kind."""

    name: str
    keys: tuple[str, ...]
    low: float
    high: float
    integer: bool = True
    percent: bool = False
    step: float = 1.0  # grid of the optimisation

    def value(self, unit: float) -> float:
        x = self.low + unit * (self.high - self.low)
        return float(round(x)) if self.integer else float(x)

    def unit(self, value: float) -> float:
        return (value - self.low) / (self.high - self.low)

    def text(self, value: float) -> str:
        """As the slicer writes it."""
        if self.integer:
            return str(round(value))
        return f"{value:g}%" if self.percent else f"{value:g}"

    def grid(self) -> np.ndarray:
        return np.arange(self.low, self.high + self.step / 2, self.step)


DEFAULT_SPACE = (
    Parameter("walls", ("wall_loops",), 1, 6),
    Parameter("infill", ("sparse_infill_density",), 5, 60, integer=False, percent=True),
    Parameter("shells", ("top_shell_layers", "bottom_shell_layers"), 2, 8),
)


def latin_hypercube(n: int, d: int, seed: int = 0) -> np.ndarray:
    """(n, d) points in [0, 1]: each column has one point in each of n equal slices."""
    rng = np.random.default_rng(seed)
    cut = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        cut[:, j] = rng.permutation(cut[:, j])
    return cut


def settings_of(space, units) -> dict[str, str]:
    values = {}
    for parameter, unit in zip(space, units, strict=True):
        text = parameter.text(parameter.value(unit))
        for key in parameter.keys:
            values[key] = text
    return values


def _features(X: np.ndarray) -> np.ndarray:
    """1, x_i, x_i x_j (i <= j): a full quadratic."""
    columns = [np.ones(len(X))]
    columns += [X[:, i] for i in range(X.shape[1])]
    pairs = itertools.combinations_with_replacement(range(X.shape[1]), 2)
    columns += [X[:, i] * X[:, j] for i, j in pairs]
    return np.column_stack(columns)


def terms(d: int) -> int:
    return 1 + d + d * (d + 1) // 2


@dataclass
class ResponseSurface:
    """A quadratic least-squares fit (a little ridge to stay sane with few samples)."""

    coefficients: np.ndarray
    log: bool
    r2: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, log: bool = False, ridge: float = 1e-6):
        target = np.log(y) if log else np.asarray(y, float)
        A = _features(X)
        coefficients = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ target)
        residual = target - A @ coefficients
        spread = float(((target - target.mean()) ** 2).sum())
        r2 = 1.0 - float((residual**2).sum()) / spread if spread > 0 else 1.0
        return cls(coefficients, log, r2)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        value = _features(np.atleast_2d(X)) @ self.coefficients
        return np.exp(value) if self.log else value


@dataclass
class Sample:
    settings: dict[str, str]
    units: list[float]
    safety_factor: float | None = None  # nominal, the worst load case
    deflection: float | None = None  # mm
    mass: float | None = None  # g
    folder: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.safety_factor is not None


@dataclass
class Goal:
    safety_factor: float = 2.0
    max_deflection: float | None = None  # mm; None: no limit


def optimise(space, samples: list[Sample], goal: Goal, count: int = 3) -> tuple[list[dict], dict]:
    """The ``count`` predicted lightest settings meeting ``goal``, and the fits' quality."""
    good = [s for s in samples if s.ok and math.isfinite(s.safety_factor)]
    if len(good) < terms(len(space)):
        raise ValueError(f"only {len(good)} samples worked: too few for the response surface")
    X = np.array([s.units for s in good])
    sf = ResponseSurface.fit(X, [s.safety_factor for s in good], log=True)
    deflection = ResponseSurface.fit(X, [s.deflection for s in good], log=True)
    mass = ResponseSurface.fit(X, [s.mass for s in good])
    grids = [p.grid() for p in space]
    values = np.array(list(itertools.product(*grids)), dtype=float)
    units = np.column_stack([p.unit(values[:, k]) for k, p in enumerate(space)])
    predicted_sf = sf(units)
    predicted_deflection = deflection(units)
    predicted_mass = mass(units)
    feasible = predicted_sf >= goal.safety_factor
    if goal.max_deflection is not None:
        feasible &= predicted_deflection <= goal.max_deflection
    order = np.flatnonzero(feasible)[np.argsort(predicted_mass[feasible], kind="stable")]
    chosen: list[int] = []
    for k in order:
        # Different enough from those already chosen (a step in some whole setting, or
        # 5 points of infill): three near copies would confirm nothing new.
        if all(np.abs(units[k] - units[c]).max() >= 0.1 for c in chosen):
            chosen.append(int(k))
        if len(chosen) == count:
            break
    picks = [
        {
            "settings": settings_of(space, units[k]),
            "values": {p.name: float(values[k, i]) for i, p in enumerate(space)},
            "units": units[k].tolist(),
            "predicted": {
                "safety_factor": float(predicted_sf[k]),
                "max_displacement_mm": float(predicted_deflection[k]),
                "mass_g": float(predicted_mass[k]),
            },
        }
        for k in chosen
    ]
    quality = {"safety_factor_r2": sf.r2, "deflection_r2": deflection.r2, "mass_r2": mass.r2}
    return picks, quality


def read_sample(folder: Path) -> tuple[float | None, float, float]:
    summary = yaml.safe_load((folder / "results.yaml").read_text("utf-8"))
    sf = summary.get("safety_factor")
    cases = summary.get("cases") or []
    deflection = max([summary["max_displacement_mm"], *(c["max_displacement_mm"] for c in cases)])
    return (None if sf is None else sf["nominal"]), deflection, summary.get("mass_g")


class RecommendationJob:
    """Samples, fit, confirmation; ``poll`` gives overall progress, like a ComputeJob."""

    def __init__(
        self,
        request: AnalysisRequest,
        destination: str | Path,
        goal: Goal,
        samples: int | None = None,
        confirm: int = 3,
        space=DEFAULT_SPACE,
        seed: int = 0,
    ):
        self.request = request
        self.destination = Path(destination)
        self.goal = goal
        self.space = tuple(space)
        count = samples or 2 * terms(len(self.space))
        units = latin_hypercube(count, len(self.space), seed)
        # The fits use the settings as made (whole walls), not the raw sample points.
        units = np.array(
            [[p.unit(p.value(x)) for p, x in zip(self.space, u, strict=True)] for u in units]
        )
        self.samples = [Sample(settings_of(self.space, u), u.tolist()) for u in units]
        self.confirm = confirm
        self.picks: list[dict] = []
        self.quality: dict = {}
        self.state = JobState.READY
        self.error: str | None = None
        self._queue: list[tuple[str, int]] = []
        self._current: tuple[str, int] | None = None
        self._job: ComputeJob | None = None
        self._done = 0
        self.started = 0.0

    @property
    def total(self) -> int:
        return len(self.samples) + self.confirm

    def start(self) -> None:
        if self.destination.exists() and any(self.destination.iterdir()):
            raise FileExistsError(f"{self.destination} is not empty")
        self.destination.mkdir(parents=True, exist_ok=True)
        self.state = JobState.RUNNING
        self.started = time.monotonic()
        self._queue = [("sample", k) for k in range(len(self.samples))]
        self._next()

    def _next(self) -> None:
        self._current = self._queue.pop(0)
        phase, k = self._current
        if phase == "sample":
            settings, folder = self.samples[k].settings, f"samples/{k + 1:02d}"
        else:
            settings, folder = self.picks[k]["settings"], f"confirm/{k + 1}"
        request = self.request.model_copy(
            update={"settings": {**self.request.settings, **settings}}
        )
        self._folder = folder
        self._job = ComputeJob(request, self.destination / folder)
        self._job.start()

    def poll(self) -> list[Event]:
        if self.state is not JobState.RUNNING or self._job is None:
            return []
        out = []
        for event in self._job.poll():
            phase, k = self._current
            if event.kind == "progress":
                fraction = (self._done + event.fraction) / self.total
                label = f"{'sample' if phase == 'sample' else 'confirm'} {k + 1}"
                out.append(Event("progress", {**event.data, "fraction": fraction, "run": label}))
                continue
            if event.kind not in ("done", "error"):
                continue
            self._done += 1
            self._finished(phase, k, event)
            if self.state is JobState.FAILED:
                out.append(Event("error", {"message": self.error}))
                return out
            if self.state is JobState.DONE:
                out.append(Event("done", {"recommendation": len(self.picks)}))
                return out
            if self._queue:
                self._next()
            else:
                self.state = JobState.DONE
                write_recommendation(self)
                out.append(Event("done", {"recommendation": len(self.picks)}))
        return out

    def _finished(self, phase: str, k: int, event: Event) -> None:
        folder = self.destination / self._folder
        if phase == "sample":
            sample = self.samples[k]
            sample.folder = self._folder
            if event.kind == "done":
                sample.safety_factor, sample.deflection, sample.mass = read_sample(folder)
            else:
                sample.error = event.data.get("message", "failed")
            if k == len(self.samples) - 1:
                try:
                    self.picks, self.quality = optimise(
                        self.space, self.samples, self.goal, self.confirm
                    )
                except ValueError as error:
                    self.error = str(error)
                    self.state = JobState.FAILED
                    write_recommendation(self)
                    return
                self.confirm = len(self.picks)
                self._queue = [("confirm", j) for j in range(len(self.picks))]
                if not self.picks:
                    self.state = JobState.DONE
                    write_recommendation(self)
        else:
            pick = self.picks[k]
            pick["folder"] = self._folder
            if event.kind == "done":
                sf, deflection, mass = read_sample(folder)
                pick["confirmed"] = {
                    "safety_factor": sf,
                    "max_displacement_mm": deflection,
                    "mass_g": mass,
                }
                pick["meets_goal"] = bool(
                    sf is not None
                    and sf >= self.goal.safety_factor
                    and (self.goal.max_deflection is None or deflection <= self.goal.max_deflection)
                )
            else:
                pick["error"] = event.data.get("message", "failed")

    def cancel(self) -> None:
        if self.state is not JobState.RUNNING:
            return
        self.state = JobState.CANCELLED
        if self._job is not None:
            self._job.cancel()
        shutil.rmtree(self.destination, ignore_errors=True)

    def wait(self, timeout: float | None = None, interval: float = 0.1) -> JobState:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.state is JobState.RUNNING:
            self.poll()
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("the recommendation did not finish in time")
            time.sleep(interval)
        return self.state


def write_recommendation(job: RecommendationJob) -> Path:
    data = {
        "goal": asdict(job.goal),
        "space": [asdict(p) for p in job.space],
        "samples": [asdict(s) for s in job.samples],
        "fit_quality": job.quality,
        "recommended": job.picks,
        "error": job.error,
        "minutes": round((time.monotonic() - job.started) / 60, 2),
    }
    path = job.destination / "recommendation.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def read_recommendation(destination: str | Path) -> dict:
    return yaml.safe_load((Path(destination) / "recommendation.yaml").read_text("utf-8"))

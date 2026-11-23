"""Streaming G-code reader (pedido 21): every extruding segment with its line type, line
width, layer height, layer, filament, speed, temperatures and part fan, in numpy arrays.

The file is read one line at a time, from a plain .gcode, from one plate of a sliced
.gcode.3mf (straight out of the zip) or from any iterable of lines. Each column grows in
an ``array.array`` (4 bytes a value, no Python object per segment) and is handed over to
numpy without a copy, so memory stays near 70 bytes a segment whatever the file size.

What is understood, in both dialects (Bambu Studio and Orca Slicer, see
:mod:`fea3d.core.slicer.gcode_markers`):

- moves ``G0``/``G1`` and arcs ``G2``/``G3`` (I/J centre in the XY plane, split into
  chords; Z and E spread along the chords), absolute or relative positions (``G90``/
  ``G91``), absolute or relative E (``M82``/``M83``) and ``G92`` resets;
- the feed rate ``F`` (kept, as mm/s);
- temperatures: nozzle ``M104``/``M109`` (per tool, ``T`` word), bed ``M140``/``M190``,
  chamber ``M141``/``M191``; flags without a value (``M104 M S270`` on the P2S) are
  skipped;
- part cooling fan ``M106``/``M107`` without ``P`` or with ``P0``/``P1`` (others, like
  the P2S aux fan ``P2`` and chamber fan ``P3``, are not the part fan), as a fraction of
  255;
- tool changes ``T<n>`` (``T65535``, Bambu's "no tool", and the like are ignored);
- markers: line type, line width, layer height, layer change; the header totals and the
  config block.

Only segments that extrude and move in XY are kept. Filament pushed without moving
(unretracting, priming) and pulled back (retractions) is added up apart: the filament
laid along the paths is what the slicer reports as used (equal to 0.01 mm on a P2S
file).
"""

import argparse
import io
import math
import re
import sys
import time
import zipfile
from array import array
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fea3d.core.slicer.gcode_markers import MARKER_NAMES, Marker
from fea3d.core.slicer.gcode_paths import ExtrusionPaths, _arc_points

_MARKERS = {name: marker for names in MARKER_NAMES.values() for marker, name in names.items()}
_MARKER = re.compile(r"^;\s*([A-Z][A-Z_]*)\s*(?::\s*(.*?))?\s*$")
_CONFIG_LINE = re.compile(r"^;\s*([a-z0-9_]+)\s*=\s?(.*?)\s*$")
#: Header totals: Bambu Studio writes "; total filament length [mm] : 9672.80" at the top,
#: Orca Slicer "; filament used [mm] = 1234.5, 0.0" near the end.
_DECLARED = {
    "filament_mm": re.compile(
        r"^;\s*(?:total filament length \[mm\]\s*:|filament used \[mm\]\s*=)\s*(.+)$", re.I
    ),
    "filament_g": re.compile(
        r"^;\s*(?:total filament weight \[g\]\s*:|filament used \[g\]\s*=)\s*(.+)$", re.I
    ),
    "layers": re.compile(r"^;\s*total layers? (?:number|count)\s*[:=]\s*(.+)$", re.I),
}
#: A tool number above this is not a real tool (Bambu writes T65535, T1000...).
_MAX_TOOL = 63
NO_FEATURE = "(none)"


@dataclass(frozen=True)
class Toolpath:
    """The extruding segments of a G-code file, one row per segment.

    Positions in mm, ``extrusion`` in mm of filament, ``speed`` in mm/s, temperatures in
    °C (NaN until the file sets them), ``fan`` from 0 to 1. ``layer`` counts the layer
    change markers from 0 (-1 before the first one, e.g. the purge line).
    """

    starts: np.ndarray  # (N, 3) float32
    ends: np.ndarray  # (N, 3) float32
    feature: np.ndarray  # (N,) uint16, index into feature_names
    width: np.ndarray  # (N,) float32, mm (NaN when no marker yet)
    height: np.ndarray  # (N,) float32, mm (NaN when no marker yet)
    layer: np.ndarray  # (N,) int32
    tool: np.ndarray  # (N,) int16
    extrusion: np.ndarray  # (N,) float32, mm of filament
    speed: np.ndarray  # (N,) float32, mm/s
    nozzle_temperature: np.ndarray  # (N,) float32, °C
    bed_temperature: np.ndarray  # (N,) float32, °C
    chamber_temperature: np.ndarray  # (N,) float32, °C
    fan: np.ndarray  # (N,) float32, 0-1
    feature_names: tuple[str, ...]
    #: Z of each layer, from the layer Z markers (or the first extrusion of the layer).
    layer_z: np.ndarray
    #: Filament (mm) pushed without moving in XY (unretracting, priming, purging in place).
    stationary_extrusion: float = 0.0
    #: Filament (mm) pulled back by retractions (positive).
    retraction: float = 0.0
    #: Totals declared by the slicer in the file ("filament_mm", "filament_g", "layers").
    declared: dict[str, float] = field(default_factory=dict)
    #: The "; key = value" settings between CONFIG_BLOCK_START and CONFIG_BLOCK_END.
    config: dict[str, str] = field(default_factory=dict)
    lines: int = 0

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def nbytes(self) -> int:
        return sum(
            getattr(self, name).nbytes
            for name in (
                "starts",
                "ends",
                "feature",
                "width",
                "height",
                "layer",
                "tool",
                "extrusion",
                "speed",
                "nozzle_temperature",
                "bed_temperature",
                "chamber_temperature",
                "fan",
            )
        )

    @property
    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.ends.astype(np.float64) - self.starts.astype(np.float64), axis=1)

    @property
    def layers(self) -> int:
        return len(self.layer_z)

    def feature_mask(self, *names: str) -> np.ndarray:
        wanted = [i for i, name in enumerate(self.feature_names) if name in names]
        return np.isin(self.feature, wanted)

    def deposited_length(self) -> float:
        """Filament (mm) laid down along the paths: what the slicer reports as used."""
        return float(np.sum(self.extrusion, dtype=np.float64))

    def net_filament(self) -> float:
        """Filament (mm) that left the nozzle: pushed minus pulled back."""
        return self.deposited_length() + self.stationary_extrusion - self.retraction

    def filament_diameters(self) -> list[float]:
        text = self.config.get("filament_diameter", "")
        try:
            return [float(v) for v in text.split(",") if v.strip()] or [1.75]
        except ValueError:
            return [1.75]

    def volumes(self) -> np.ndarray:
        """Volume of plastic of each segment (mm³), from the filament diameter of its tool."""
        diameters = np.array(self.filament_diameters())
        tools = np.clip(self.tool, 0, len(diameters) - 1)
        return self.extrusion * (np.pi / 4) * diameters[tools] ** 2

    def by_feature(self) -> dict[str, tuple[int, float, float]]:
        """For each line type: segments, extruded length (mm) and filament (mm)."""
        n = len(self.feature_names)
        count = np.bincount(self.feature, minlength=n)
        length = np.bincount(self.feature, weights=self.lengths, minlength=n)
        filament = np.bincount(self.feature, weights=self.extrusion, minlength=n)
        return {
            name: (int(count[i]), float(length[i]), float(filament[i]))
            for i, name in enumerate(self.feature_names)
        }

    def extrusion_paths(self) -> ExtrusionPaths:
        """The segments in the simpler form of :mod:`gcode_paths` (pedido 09)."""
        return ExtrusionPaths(
            self.starts.astype(np.float64),
            self.ends.astype(np.float64),
            self.feature.astype(np.int64),
            self.feature_names,
        )

    def save(self, path: str | Path) -> None:
        """Columns in a compressed .npz (names, config and totals as text arrays)."""
        np.savez_compressed(
            path,
            starts=self.starts,
            ends=self.ends,
            feature=self.feature,
            width=self.width,
            height=self.height,
            layer=self.layer,
            tool=self.tool,
            extrusion=self.extrusion,
            speed=self.speed,
            nozzle_temperature=self.nozzle_temperature,
            bed_temperature=self.bed_temperature,
            chamber_temperature=self.chamber_temperature,
            fan=self.fan,
            layer_z=self.layer_z,
            feature_names=np.array(self.feature_names),
        )


class _Columns:
    """One growing ``array.array`` per column."""

    def __init__(self) -> None:
        self.starts = array("f")
        self.ends = array("f")
        self.feature = array("H")
        self.width = array("f")
        self.height = array("f")
        self.layer = array("i")
        self.tool = array("h")
        self.extrusion = array("f")
        self.speed = array("f")
        self.nozzle = array("f")
        self.bed = array("f")
        self.chamber = array("f")
        self.fan = array("f")

    @staticmethod
    def _numpy(column: array, dtype, shape=(-1,)) -> np.ndarray:
        if not len(column):
            return np.zeros(0, dtype=dtype).reshape(shape)
        return np.frombuffer(column, dtype=dtype).reshape(shape)


class _State:
    """Everything a segment takes from the lines before it."""

    def __init__(self) -> None:
        self.x = self.y = self.z = 0.0
        self.relative_xyz = False
        # Slicers always say M82 or M83; without either, E is taken as relative, as in
        # gcode_paths (pedido 09).
        self.relative_e = True
        self.e = 0.0
        self.feed = math.nan  # mm/s
        self.feature = 0
        self.width = math.nan
        self.height = math.nan
        self.layer = -1
        self.tool = 0
        self.nozzle: dict[int, float] = {}
        self.bed = math.nan
        self.chamber = math.nan
        self.fan = 0.0


def _words(text: str) -> dict[str, float]:
    """Letter -> number of a command's words; flags without a number are left out."""
    words = {}
    for token in text.split():
        if len(token) > 1 and token[0].isalpha():
            try:
                words[token[0].upper()] = float(token[1:])
            except ValueError:
                continue
    return words


def read_toolpath(lines: Iterable[str]) -> Toolpath:
    """The extruding segments of G-code ``lines`` (any iterable, read once)."""
    c = _Columns()
    s = _State()
    names: dict[str, int] = {NO_FEATURE: 0}
    layer_z: list[float] = []
    declared: dict[str, float] = {}
    config: dict[str, str] = {}
    in_config = False
    stationary = 0.0
    retracted = 0.0
    count = 0

    def add(x0, y0, z0, x1, y1, z1, filament) -> None:
        c.starts.extend((x0, y0, z0))
        c.ends.extend((x1, y1, z1))
        c.feature.append(s.feature)
        c.width.append(s.width)
        c.height.append(s.height)
        c.layer.append(s.layer)
        c.tool.append(s.tool)
        c.extrusion.append(filament)
        c.speed.append(s.feed)
        c.nozzle.append(s.nozzle.get(s.tool, math.nan))
        c.bed.append(s.bed)
        c.chamber.append(s.chamber)
        c.fan.append(s.fan)

    for raw in lines:
        count += 1
        line = raw.strip()
        if not line:
            continue
        if line[0] == ";":
            if in_config:
                if "CONFIG_BLOCK_END" in line:
                    in_config = False
                elif match := _CONFIG_LINE.match(line):
                    config[match[1]] = match[2]
                continue
            match = _MARKER.match(line)
            if match is not None:
                name, value = match[1], match[2]
                if name == "CONFIG_BLOCK_START":
                    in_config = True
                    continue
                marker = _MARKERS.get(name)
                if marker is Marker.FEATURE and value:
                    s.feature = names.setdefault(value, len(names))
                elif marker is Marker.LAYER_CHANGE:
                    s.layer += 1
                    if len(layer_z) < s.layer + 1:
                        layer_z.append(math.nan)
                elif value and marker in (Marker.WIDTH, Marker.HEIGHT, Marker.Z):
                    try:
                        number = float(value)
                    except ValueError:
                        continue
                    if marker is Marker.WIDTH:
                        s.width = number
                    elif marker is Marker.HEIGHT:
                        s.height = number
                    elif s.layer >= 0:
                        layer_z[s.layer] = number
                continue
            for key, pattern in _DECLARED.items():
                if key not in declared and (match := pattern.match(line)):
                    with suppress(ValueError):
                        declared[key] = sum(float(v) for v in match[1].split(",") if v.strip())
            continue

        semicolon = line.find(";")
        if semicolon >= 0:
            line = line[:semicolon]
        command, _, rest = line.partition(" ")
        command = command.upper()

        if command in ("G1", "G0", "G2", "G3"):
            w = _words(rest)
            if "F" in w:
                s.feed = w["F"] / 60.0
            if s.relative_xyz:
                nx, ny, nz = s.x + w.get("X", 0.0), s.y + w.get("Y", 0.0), s.z + w.get("Z", 0.0)
            else:
                nx, ny, nz = w.get("X", s.x), w.get("Y", s.y), w.get("Z", s.z)
            filament = 0.0
            if "E" in w:
                if s.relative_e:
                    filament = w["E"]
                else:
                    filament = w["E"] - s.e
                    s.e = w["E"]
            arc = command in ("G2", "G3")
            moved = arc or nx != s.x or ny != s.y
            if filament > 0 and moved:
                if arc:
                    centre = (s.x + w.get("I", 0.0), s.y + w.get("J", 0.0))
                    points = _arc_points((s.x, s.y), (nx, ny), centre, command == "G2")
                    chords = len(points)
                    px, py, pz = s.x, s.y, s.z
                    previous = (s.x, s.y)
                    lengths = []
                    for q in points:
                        lengths.append(math.hypot(q[0] - previous[0], q[1] - previous[1]))
                        previous = q
                    total = sum(lengths) or 1.0
                    for k, (qx, qy) in enumerate(points, start=1):
                        qz = s.z + (nz - s.z) * k / chords
                        add(px, py, pz, qx, qy, qz, filament * lengths[k - 1] / total)
                        px, py, pz = qx, qy, qz
                else:
                    add(s.x, s.y, s.z, nx, ny, nz, filament)
                if s.layer >= 0 and math.isnan(layer_z[s.layer]):
                    layer_z[s.layer] = nz
            elif filament > 0:
                stationary += filament
            elif filament < 0:
                retracted -= filament
            s.x, s.y, s.z = nx, ny, nz
        elif command == "G90":
            s.relative_xyz = False
        elif command == "G91":
            s.relative_xyz = True
        elif command == "M82":
            s.relative_e = False
        elif command == "M83":
            s.relative_e = True
        elif command == "G92":
            w = _words(rest)
            if "E" in w:
                s.e = w["E"]
            s.x, s.y, s.z = w.get("X", s.x), w.get("Y", s.y), w.get("Z", s.z)
        elif command in ("M104", "M109"):
            w = _words(rest)
            if "S" in w:
                s.nozzle[int(w.get("T", s.tool))] = w["S"]
        elif command in ("M140", "M190"):
            w = _words(rest)
            if "S" in w:
                s.bed = w["S"]
        elif command in ("M141", "M191"):
            w = _words(rest)
            if "S" in w:
                s.chamber = w["S"]
        elif command in ("M106", "M107"):
            w = _words(rest)
            if int(w.get("P", 0)) in (0, 1):
                s.fan = 0.0 if command == "M107" else min(max(w.get("S", 255.0) / 255.0, 0.0), 1.0)
        elif len(command) > 1 and command[0] == "T" and command[1:].isdigit():
            tool = int(command[1:])
            if tool <= _MAX_TOOL:
                s.tool = tool

    return Toolpath(
        starts=c._numpy(c.starts, np.float32, (-1, 3)),
        ends=c._numpy(c.ends, np.float32, (-1, 3)),
        feature=c._numpy(c.feature, np.uint16),
        width=c._numpy(c.width, np.float32),
        height=c._numpy(c.height, np.float32),
        layer=c._numpy(c.layer, np.int32),
        tool=c._numpy(c.tool, np.int16),
        extrusion=c._numpy(c.extrusion, np.float32),
        speed=c._numpy(c.speed, np.float32),
        nozzle_temperature=c._numpy(c.nozzle, np.float32),
        bed_temperature=c._numpy(c.bed, np.float32),
        chamber_temperature=c._numpy(c.chamber, np.float32),
        fan=c._numpy(c.fan, np.float32),
        feature_names=tuple(sorted(names, key=names.__getitem__)),
        layer_z=np.array(layer_z, dtype=np.float64),
        stationary_extrusion=stationary,
        retraction=retracted,
        declared=declared,
        config=config,
        lines=count,
    )


@contextmanager
def open_gcode(path: str | Path, plate: int | None = None) -> Iterator[io.TextIOBase]:
    """The lines of a .gcode file, or of one plate of a sliced .gcode.3mf, as a stream."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".gcode"))
            if plate is not None:
                names = [n for n in names if n.endswith(f"plate_{plate}.gcode")]
            if not names:
                raise ValueError(
                    f"{path.name} has no G-code" + (f" for plate {plate}" if plate else "")
                )
            with (
                archive.open(names[0]) as raw,
                io.TextIOWrapper(raw, encoding="utf-8", errors="replace") as text,
            ):
                yield text
    else:
        with path.open(encoding="utf-8", errors="replace") as text:
            yield text


def read_toolpath_file(path: str | Path, plate: int | None = None) -> Toolpath:
    with open_gcode(path, plate) as lines:
        return read_toolpath(lines)


# ----- command line -----


def format_toolpath(name: str, toolpath: Toolpath, seconds: float | None = None) -> str:
    lines = [f"{name}: {toolpath.lines} lines, {len(toolpath)} extruding segments"]
    if seconds is not None:
        lines[0] += f", read in {seconds:.1f} s"
    lines.append(f"  memory of the arrays: {toolpath.nbytes / 1e6:.1f} MB")
    z = toolpath.layer_z
    if len(z):
        lines.append(f"  layers: {toolpath.layers} (Z {np.nanmin(z):.2f} to {np.nanmax(z):.2f} mm)")
    filament = toolpath.deposited_length()
    text = f"  filament along the paths: {filament:.1f} mm"
    if "filament_mm" in toolpath.declared:
        declared = toolpath.declared["filament_mm"]
        text += f" (slicer: {declared:.1f} mm, {100 * (filament / declared - 1):+.2f} %)"
    lines.append(text)
    lines.append(
        f"  without moving: {toolpath.stationary_extrusion:.1f} mm pushed, "
        f"{toolpath.retraction:.1f} mm retracted (net {toolpath.net_filament():.1f} mm in all)"
    )
    lines.append("  line type                     segments  length (mm)  filament (mm)")
    for feature, (count, length, used) in sorted(
        toolpath.by_feature().items(), key=lambda item: -item[1][2]
    ):
        if count:
            lines.append(f"  {feature:<28} {count:>9} {length:>12.1f} {used:>14.1f}")

    def span(values: np.ndarray, unit: str, scale: float = 1.0) -> str:
        values = values[np.isfinite(values)]
        if not len(values):
            return "not set"
        return f"{scale * values.min():.4g} to {scale * values.max():.4g} {unit}"

    lines.append(f"  line width: {span(toolpath.width, 'mm')}")
    lines.append(f"  layer height: {span(toolpath.height, 'mm')}")
    lines.append(f"  speed: {span(toolpath.speed, 'mm/s')}")
    lines.append(f"  nozzle: {span(toolpath.nozzle_temperature, '°C')}")
    lines.append(f"  bed: {span(toolpath.bed_temperature, '°C')}")
    lines.append(f"  chamber: {span(toolpath.chamber_temperature, '°C')}")
    lines.append(f"  part fan: {span(toolpath.fan, '%', 100)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-gcode",
        description="Read the extrusion paths of a G-code file (or a sliced .gcode.3mf).",
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--plate", type=int, help="plate of a .gcode.3mf (default: the first)")
    parser.add_argument("--npz", type=Path, help="save the arrays to this .npz file")
    args = parser.parse_args(argv)
    try:
        start = time.perf_counter()
        toolpath = read_toolpath_file(args.file, args.plate)
        seconds = time.perf_counter() - start
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"fea3d-gcode: {error}", file=sys.stderr)
        return 1
    print(format_toolpath(args.file.name, toolpath, seconds))
    if args.npz:
        toolpath.save(args.npz)
        print(f"saved {args.npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

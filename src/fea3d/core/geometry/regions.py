"""Split a printed solid into walls, top/bottom solid layers and sparse infill.

The split follows the slicer, layer by layer:

1. **Layers.** The first layer is ``first_layer_height`` thick, the others
   ``layer_height``; each layer is the cross section of the solid at its middle.
2. **Walls.** A band along the outline of each layer, as thick as the wall loops:
   the outer wall plus ``wall_loops - 1`` inner walls, each counted by its extrusion
   spacing, width - height (1 - pi/4), as in PrusaSlicer, Orca and Bambu Studio. With
   "one wall on top", the part of a layer that is a top surface keeps only the outer
   wall.
3. **Top and bottom.** Inside the walls, the area of a layer that is not covered by
   all of the next ``top_layers`` layers above is solid (a top shell); the same with the
   ``bottom_layers`` below (a bottom shell).
4. **Infill.** The rest. Islands of infill smaller than ``min_sparse_infill_area``
   are printed solid, as the slicer does.

Top and bottom surfaces also spread ``solid_margin`` into the infill around them, as
slicers do when they expand external surfaces. :data:`SOLID_MARGIN` (1 mm) was fitted on
a real Bambu Studio 02.08 / P2S file (travel_case, plate 1), where the regions then match
98.7 % of the extruded length of the G-code (walls 99.0 %, solid 98.4 %, infill 98.9 %;
without a margin the solid layers match 93.3 %). It still needs a second part to confirm.

What it does not do yet: variable layer height, height-range modifiers, per-part
settings (modifiers), the extra solid of "ensure vertical shell thickness" and the
varying line widths of Arachne walls (the band uses the nominal widths).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import manifold3d as mf
import numpy as np
import trimesh

from fea3d.core.schemas.printing import PrintSettings

#: How far top and bottom surfaces spread into the infill (mm); see the module docstring.
SOLID_MARGIN = 1.0


class Region(IntEnum):
    OUTSIDE = 0
    WALL = 1
    SOLID = 2  # top and bottom shells
    INFILL = 3


class RegionError(ValueError):
    """The solid or the settings do not allow a segmentation."""


def _number(values: Mapping[str, Any], key: str, default: float | None = None) -> float:
    value = values.get(key)
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else None
    if value in (None, ""):
        if default is None:
            raise RegionError(f"the settings have no '{key}'")
        return default
    return float(str(value).strip().rstrip("%"))


def _width(values: Mapping[str, Any], key: str, nozzle: float) -> float:
    """A line width in mm; 0 means the default line width, "x%" a share of the nozzle."""
    value = values.get(key)
    if isinstance(value, list):
        value = value[0]
    text = str(value if value not in (None, "") else "0").strip()
    if text.endswith("%"):
        return float(text[:-1]) / 100 * nozzle
    width = float(text)
    if width == 0 and key != "line_width":
        return _width(values, "line_width", nozzle)
    return width


@dataclass(frozen=True)
class RegionSettings:
    """The print settings the regions depend on (mm, counts)."""

    layer_height: float
    first_layer_height: float
    wall_loops: int
    outer_wall_width: float
    inner_wall_width: float
    top_layers: int
    bottom_layers: int
    one_wall_on_top: bool = False
    min_sparse_infill_area: float = 0.0
    #: How far top and bottom surfaces spread into the infill next to them (mm).
    solid_margin: float = 0.0
    #: Line direction (degrees from +X) of the sparse infill pattern.
    infill_direction: float = 45.0
    #: Line direction of solid layers on even layers; odd layers turn 90 degrees.
    solid_infill_direction: float = 45.0

    def __post_init__(self):
        if self.layer_height <= 0 or self.first_layer_height <= 0:
            raise RegionError("layer heights must be positive")
        if self.wall_loops < 0 or self.top_layers < 0 or self.bottom_layers < 0:
            raise RegionError("wall loops and shell layers cannot be negative")

    @classmethod
    def from_slicer(cls, values: Mapping[str, Any]) -> "RegionSettings":
        """From effective slicer settings (``Model3MF.settings_for``), Bambu or Orca names.

        Shell thicknesses (``top_shell_thickness``) raise the layer counts as the slicer
        does; ``top_one_wall_type`` / ``only_one_wall_top`` turn on one wall on top.
        """
        height = _number(values, "layer_height")
        nozzle = _number(values, "nozzle_diameter", 0.4)
        top = int(_number(values, "top_shell_layers"))
        bottom = int(_number(values, "bottom_shell_layers"))
        top_thickness = _number(values, "top_shell_thickness", 0.0)
        bottom_thickness = _number(values, "bottom_shell_thickness", 0.0)
        # Only when there is a shell at all (0 layers stays 0, as in the slicer).
        if top:
            top = max(top, math.ceil(top_thickness / height - 1e-9))
        if bottom:
            bottom = max(bottom, math.ceil(bottom_thickness / height - 1e-9))
        one_wall = str(values.get("top_one_wall_type", "")).strip() in ("all top", "topmost")
        one_wall = one_wall or str(values.get("only_one_wall_top", "0")).strip() == "1"
        return cls(
            layer_height=height,
            first_layer_height=_number(values, "initial_layer_print_height", height),
            wall_loops=int(_number(values, "wall_loops")),
            outer_wall_width=_width(values, "outer_wall_line_width", nozzle),
            inner_wall_width=_width(values, "inner_wall_line_width", nozzle),
            top_layers=top,
            bottom_layers=bottom,
            one_wall_on_top=one_wall,
            min_sparse_infill_area=_number(values, "minimum_sparse_infill_area", 0.0),
            solid_margin=SOLID_MARGIN,
            infill_direction=_number(values, "infill_direction", 45.0),
            solid_infill_direction=_number(
                values, "solid_infill_direction", _number(values, "infill_direction", 45.0)
            ),
        )

    @classmethod
    def from_print_settings(cls, settings: PrintSettings) -> "RegionSettings":
        """From a project's print settings (one line width for every wall)."""
        return cls(
            layer_height=settings.layer_height,
            first_layer_height=settings.layer_height,
            wall_loops=settings.wall_loops,
            outer_wall_width=settings.line_width,
            inner_wall_width=settings.line_width,
            top_layers=settings.top_layers,
            bottom_layers=settings.bottom_layers,
            solid_margin=SOLID_MARGIN,
        )

    def solid_direction(self, layer: int) -> float:
        """Line direction (degrees) of solid layer ``layer`` (0 = first layer).

        Checked on a Bambu Studio P2S file: 45 degrees on even layers, 135 on odd ones.
        """
        return self.solid_infill_direction + 90.0 * (layer % 2)

    def spacing(self, width: float, height: float) -> float:
        """Distance between neighbouring lines of ``width`` in a layer of ``height``."""
        return width - height * (1 - math.pi / 4)

    def wall_thickness(self, loops: int, height: float) -> float:
        """Thickness of ``loops`` walls in a layer of ``height`` (mm)."""
        if loops <= 0:
            return 0.0
        return self.spacing(self.outer_wall_width, height) + (loops - 1) * self.spacing(
            self.inner_wall_width, height
        )


@dataclass(frozen=True)
class Layer:
    index: int
    bottom: float
    top: float
    outline: mf.CrossSection
    wall: mf.CrossSection
    solid: mf.CrossSection
    infill: mf.CrossSection

    @property
    def height(self) -> float:
        return self.top - self.bottom

    def area(self, region: Region) -> float:
        section = {Region.WALL: self.wall, Region.SOLID: self.solid, Region.INFILL: self.infill}
        return float(section[region].area())


def _edges(section: mf.CrossSection) -> np.ndarray:
    """(E, 4) edges x0, y0, x1, y1 of every contour."""
    parts = [np.asarray(p, dtype=float) for p in section.to_polygons() if len(p) >= 3]
    if not parts:
        return np.zeros((0, 4))
    return np.concatenate([np.hstack([p, np.roll(p, -1, axis=0)]) for p in parts])


def _inside(points: np.ndarray, edges: np.ndarray, chunk: int = 4_000_000) -> np.ndarray:
    """Even-odd point-in-polygon test of 2D ``points`` against contour ``edges``."""
    inside = np.zeros(len(points), dtype=bool)
    if len(edges) == 0 or len(points) == 0:
        return inside
    x0, y0, x1, y1 = edges.T
    step = max(1, chunk // len(edges))
    for start in range(0, len(points), step):
        px = points[start : start + step, 0:1]
        py = points[start : start + step, 1:2]
        straddles = (y0 > py) != (y1 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            cross_x = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        inside[start : start + step] = (
            np.count_nonzero(straddles & (px < cross_x), axis=1) % 2
        ) == 1
    return inside


class Segmentation:
    """The regions of every layer, and the region of any point of the solid."""

    def __init__(self, layers: list[Layer], settings: RegionSettings, warnings: list[str]):
        self.layers = layers
        self.settings = settings
        self.warnings = warnings
        self._tops = np.array([layer.top for layer in layers])
        self._edges: dict[tuple[int, Region], np.ndarray] = {}

    def layer_of(self, z: np.ndarray) -> np.ndarray:
        """Index of the layer holding each height (bottom excluded, top included); -1 outside."""
        z = np.asarray(z, dtype=float)
        index = np.searchsorted(self._tops, z - 1e-9)
        bottoms = np.array([layer.bottom for layer in self.layers])
        valid = (index < len(self.layers)) & (
            z > bottoms[np.minimum(index, len(self.layers) - 1)] - 1e-9
        )
        return np.where(valid, index, -1)

    def _region_edges(self, layer: int, region: Region) -> np.ndarray:
        key = (layer, region)
        if key not in self._edges:
            section = {
                Region.OUTSIDE: self.layers[layer].outline,
                Region.SOLID: self.layers[layer].solid,
                Region.INFILL: self.layers[layer].infill,
            }[region]
            self._edges[key] = _edges(section)
        return self._edges[key]

    def classify(self, points: np.ndarray) -> np.ndarray:
        """Region of each point (N, 3); points between layers' outlines are OUTSIDE."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        result = np.full(len(points), Region.OUTSIDE, dtype=np.int64)
        layer_index = self.layer_of(points[:, 2])
        for layer in np.unique(layer_index[layer_index >= 0]):
            members = np.flatnonzero(layer_index == layer)
            xy = points[members, :2]
            # Region.OUTSIDE's edges are the layer outline.
            inside = _inside(xy, self._region_edges(layer, Region.OUTSIDE))
            region = np.where(inside, Region.WALL, Region.OUTSIDE)
            for kind in (Region.SOLID, Region.INFILL):
                hit = inside & _inside(xy, self._region_edges(layer, kind))
                region[hit] = kind
            result[members] = region
        return result

    def volumes(self) -> dict[Region, float]:
        """Volume (mm^3) of each region."""
        return {
            region: float(sum(layer.area(region) * layer.height for layer in self.layers))
            for region in (Region.WALL, Region.SOLID, Region.INFILL)
        }


def _manifold(mesh: trimesh.Trimesh) -> mf.Manifold:
    manifold = mf.Manifold(
        mf.Mesh64(
            vert_properties=np.ascontiguousarray(mesh.vertices, dtype=float),
            tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint64),
        )
    )
    if manifold.status() != mf.Error.NoError:
        raise RegionError(
            f"the mesh is not a valid solid ({manifold.status().name}); repair it first "
            "(fea3d-mesh --repair)"
        )
    return manifold


def _layer_bounds(
    settings: RegionSettings, z_min: float, z_max: float
) -> list[tuple[float, float]]:
    bounds = []
    bottom, top = z_min, z_min + settings.first_layer_height
    while bottom < z_max - 1e-6:
        bounds.append((bottom, top))
        bottom, top = top, top + settings.layer_height
    return bounds


def _union(sections: list[mf.CrossSection]) -> mf.CrossSection:
    return mf.CrossSection.batch_boolean(sections, mf.OpType.Add) if sections else mf.CrossSection()


def _intersection(sections: list[mf.CrossSection]) -> mf.CrossSection:
    if not sections:
        return mf.CrossSection()
    return mf.CrossSection.batch_boolean(sections, mf.OpType.Intersect)


def segment(mesh: trimesh.Trimesh, settings: RegionSettings) -> Segmentation:
    """Regions of a closed, oriented solid ``mesh`` (mm, Z up, as placed on the bed)."""
    solid = _manifold(mesh)
    z_min, z_max = float(mesh.bounds[0, 2]), float(mesh.bounds[1, 2])
    bounds = _layer_bounds(settings, z_min, z_max)
    outlines = [solid.slice((b + t) / 2) for b, t in bounds]
    n = len(bounds)
    layers = []
    for i, ((bottom, top), outline) in enumerate(zip(bounds, outlines, strict=True)):
        height = top - bottom
        core = outline.offset(
            -settings.wall_thickness(settings.wall_loops, height), mf.JoinType.Miter
        )
        above = outlines[i + 1 : i + 1 + settings.top_layers]
        below = outlines[max(0, i - settings.bottom_layers) : i]
        # Covered on all of the next layers; beyond the solid nothing covers.
        covered_above = (
            _intersection(above) if len(above) == settings.top_layers else mf.CrossSection()
        )
        covered_below = (
            _intersection(below) if len(below) == settings.bottom_layers else mf.CrossSection()
        )
        if settings.top_layers == 0:
            covered_above = outline
        if settings.bottom_layers == 0:
            covered_below = outline
        if settings.one_wall_on_top and settings.wall_loops > 1:
            # Where this layer is a top surface (nothing right above), one wall only.
            exposed = outline - (outlines[i + 1] if i + 1 < n else mf.CrossSection())
            one_wall = outline.offset(-settings.wall_thickness(1, height), mf.JoinType.Miter)
            core = core + (one_wall ^ exposed)
        exposed_up, exposed_down = core - covered_above, core - covered_below
        if settings.solid_margin > 0:
            margin = settings.solid_margin
            exposed_up = exposed_up.offset(margin, mf.JoinType.Round) ^ core
            exposed_down = exposed_down.offset(margin, mf.JoinType.Round) ^ core
        solid_area = exposed_up + exposed_down
        infill = core - solid_area
        if settings.min_sparse_infill_area > 0 and not infill.is_empty():
            small = [p for p in infill.decompose() if p.area() < settings.min_sparse_infill_area]
            if small:
                solid_area = solid_area + _union(small)
                infill = infill - _union(small)
        layers.append(Layer(i, bottom, top, outline, outline - core, solid_area ^ core, infill))
    warnings = []
    if not layers:
        warnings.append("the solid is thinner than one layer")
    return Segmentation(layers, settings, warnings)

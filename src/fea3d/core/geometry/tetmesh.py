"""Tetrahedral mesh of a part, with the region and the bead axes of every element.

The mesh comes from fTetWild (pytetwild), run in its own process (see tetwild_worker).
Each element gets:

- **region fractions**: the share of WALL, SOLID and INFILL in the element, counted on
  20 points of a lattice inside it (see :mod:`.regions`); elements larger than the
  shells mix regions, and their stiffness mixes them too (:mod:`fea3d.core.solver.model`).
  The element's **region** (for the maps and the axes) is the one with most points (the
  centroid breaks ties). Points just outside the layer outlines (fTetWild keeps the surface within a
  small envelope) belong to the outermost region, the walls.
- **local axes** 1-2-3 as the columns of a rotation R (global coordinates), the
  convention of :mod:`fea3d.core.materials.elasticity`:

  - 3 is always +Z, the stacking direction of the layers;
  - 1 is the bead direction: in walls, along the nearest edge of the layer outline (walls
    follow the outline); in the sparse infill, the infill pattern direction; in solid
    layers, the solid infill direction, turned 90 degrees every other layer.

  An element of the solid region at least :data:`CROSS_PLY_LAYERS` layers tall holds
  layers in both directions in equal parts: it is marked **cross-ply** and its axis 1 is
  the direction of the even layers. Its stiffness must be the average of the layer turned
  0 and 90 degrees about axis 3 (applied in the homogenization). Thinner elements keep
  the direction of their own layer.
  - 2 = 3 x 1, across the bead in the layer plane.

``fea3d-tetmesh project.3mf --object NAME --size 2 -o part.vtu`` writes a VTK file with
the region, layer and axes of every element (in ParaView: Cell Centers, then Glyph on
``axis_1``), and ``--picture cut.png`` a horizontal cut with the bead directions (in
solid elements, the direction of the layer at the height of the cut).
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from fea3d.core.geometry import tetwild_worker
from fea3d.core.geometry.regions import Region, Segmentation, _edges

#: Height, in layers, from which a solid element counts as cross-ply.
CROSS_PLY_LAYERS = 2

#: Default target edge length of the elements (mm).
DEFAULT_EDGE_LENGTH = 2.0

# Element quality (mean ratio, 1 for a regular tetrahedron) below which an element is bad.
_BAD_QUALITY = 0.01

# Relative difference between the mesh volume and the solid's volume that is accepted.
_VOLUME_TOLERANCE = 0.01


@dataclass(frozen=True)
class TetMesh:
    nodes: np.ndarray  # (N, 3) mm
    tets: np.ndarray  # (M, 4), positive volume
    regions: np.ndarray  # (M,) Region
    layers: np.ndarray  # (M,) layer index of the centroid
    axes: np.ndarray  # (M, 3, 3) columns: local axes 1, 2, 3 in global coordinates
    #: (M, 3) share of each element in WALL, SOLID and INFILL (5 sample points).
    fractions: np.ndarray
    #: (M,) solid elements tall enough to hold layers in both directions (see above).
    cross_ply: np.ndarray
    #: (M, 3, 3, 3) local axes each region would have in the element (WALL, SOLID,
    #: INFILL): an element that mixes regions gets the stiffness of each, turned to its
    #: own axes and weighted by its fraction. None: every element is its region alone.
    region_axes: np.ndarray | None = None
    #: (M,) elements at least CROSS_PLY_LAYERS layers tall: their solid share is cross-ply.
    tall: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.tets)

    @property
    def centroids(self) -> np.ndarray:
        return self.nodes[self.tets].mean(axis=1)

    def volumes(self) -> np.ndarray:
        a, b, c, d = (self.nodes[self.tets[:, k]] for k in range(4))
        return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6

    def quality(self) -> np.ndarray:
        """Mean-ratio quality of each element: 1 regular, 0 flat."""
        p = self.nodes[self.tets]
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        squares = sum(np.sum((p[:, i] - p[:, j]) ** 2, axis=1) for i, j in pairs)
        return 12 * (3 * np.abs(self.volumes())) ** (2 / 3) / squares

    def region_volumes(self) -> dict[Region, float]:
        """Volume of each region: each element by its share of the region."""
        volumes = self.volumes()
        return {
            region: float((volumes * self.fractions[:, k]).sum())
            for k, region in enumerate((Region.WALL, Region.SOLID, Region.INFILL))
        }

    def boundary_faces(self) -> np.ndarray:
        return tetwild_worker.tet_boundary(self.nodes, self.tets)

    def save_vtu(self, path: str | Path) -> None:
        """VTK unstructured grid with region, layer, axes, volume and quality per element."""
        import meshio

        cell_data = {
            "region": [self.regions.astype(np.int32)],
            "layer": [self.layers.astype(np.int32)],
            "axis_1": [self.axes[:, :, 0]],
            "axis_2": [self.axes[:, :, 1]],
            "axis_3": [self.axes[:, :, 2]],
            "fraction_wall": [self.fractions[:, 0]],
            "fraction_solid": [self.fractions[:, 1]],
            "fraction_infill": [self.fractions[:, 2]],
            "cross_ply": [self.cross_ply.astype(np.int32)],
            "volume": [self.volumes()],
            "quality": [self.quality()],
        }
        meshio.write(path, meshio.Mesh(self.nodes, [("tetra", self.tets)], cell_data=cell_data))


def tetrahedralize(
    mesh: trimesh.Trimesh, edge_length: float = DEFAULT_EDGE_LENGTH, epsilon: float = 1e-3
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Nodes and tetrahedra of a closed solid, plus notes on how they were made.

    fTetWild's optimization makes better elements but is where it crashed once: a crash
    is retried, and then the mesh is made without optimization.
    """
    notes = []
    attempts = [True, True, False]
    for attempt, optimize in enumerate(attempts):
        try:
            result = tetwild_worker.run(
                mesh.vertices,
                mesh.faces,
                mode="tets",
                epsilon=epsilon,
                edge_length=edge_length,
                optimize=optimize,
            )
        except tetwild_worker.TetWildError as error:
            notes.append(f"fTetWild failed ({error})")
            if attempt == len(attempts) - 1:
                raise
            continue
        if not optimize:
            notes.append("the mesh was made without fTetWild's optimization")
        return result["nodes"], result["tets"].astype(np.int64), notes
    raise AssertionError("unreachable")


def _segment_directions(points: np.ndarray, edges: np.ndarray, chunk: int = 2_000_000):
    """Unit direction of the nearest edge to each 2D point."""
    directions = np.zeros((len(points), 2))
    if len(edges) == 0:
        directions[:, 0] = 1
        return directions
    start, end = edges[:, :2], edges[:, 2:]
    delta = end - start
    length2 = np.maximum(np.sum(delta**2, axis=1), 1e-30)
    step = max(1, chunk // len(edges))
    for first in range(0, len(points), step):
        p = points[first : first + step, None, :]
        t = np.clip(np.sum((p - start) * delta, axis=2) / length2, 0, 1)
        nearest = start + t[..., None] * delta
        distance = np.sum((p - nearest) ** 2, axis=2)
        best = np.argmin(distance, axis=1)
        d = delta[best]
        directions[first : first + step] = d / np.linalg.norm(d, axis=1, keepdims=True)
    return directions


def _rotation(direction_xy: np.ndarray) -> np.ndarray:
    """(M, 3, 3) with axis 1 along the (M, 2) directions, axis 3 = +Z, axis 2 = 3 x 1."""
    n = len(direction_xy)
    axes = np.zeros((n, 3, 3))
    axes[:, 0, 0], axes[:, 1, 0] = direction_xy[:, 0], direction_xy[:, 1]
    axes[:, 0, 1], axes[:, 1, 1] = -direction_xy[:, 1], direction_xy[:, 0]
    axes[:, 2, 2] = 1
    return axes


def _angle(degrees: np.ndarray | float) -> np.ndarray:
    radians = np.radians(degrees)
    return np.column_stack([np.cos(radians), np.sin(radians)])


def _lattice_points(n: int = 7) -> np.ndarray:
    """Barycentric points (i, j, k, l) / n with all of them positive: a uniform interior
    lattice of the tetrahedron (n = 7: 20 points)."""
    points = [
        (i, j, k, n - i - j - k)
        for i in range(1, n)
        for j in range(1, n)
        for k in range(1, n)
        if n - i - j - k >= 1
    ]
    return np.array(points, dtype=float) / n


#: Points where the share of each region in an element is counted (20 of them, so that a
#: wall band thinner than the element still gets its share, in steps of 5 %).
FRACTION_POINTS = _lattice_points()


def _regions_at(points: np.ndarray, segmentation: Segmentation) -> np.ndarray:
    regions = segmentation.classify(points)
    # Points outside the outlines sit in the fTetWild envelope, at the surface.
    regions[regions == Region.OUTSIDE] = Region.WALL
    return regions


def element_regions(
    nodes: np.ndarray, tets: np.ndarray, segmentation: Segmentation
) -> tuple[np.ndarray, np.ndarray]:
    """Region of each element and the (M, 3) fractions: the share of
    :data:`FRACTION_POINTS` in each region. The region is the one with the largest share;
    on a tie, the centroid's."""
    corners = nodes[tets]  # (M, 4, 3)
    centroid = _regions_at(corners.mean(axis=1), segmentation)
    lattice = np.einsum("sk,mkd->msd", FRACTION_POINTS, corners).reshape(-1, 3)
    shares = _regions_at(lattice, segmentation).reshape(len(tets), len(FRACTION_POINTS))
    counts = np.stack([(shares == r).sum(axis=1) for r in (1, 2, 3)], axis=1)
    fractions = counts / len(FRACTION_POINTS)
    best = counts.max(axis=1, keepdims=True)
    tied = counts == best
    regions = np.where(
        tied[np.arange(len(tets)), centroid - 1], centroid, np.argmax(counts, axis=1) + 1
    )
    return regions, fractions


def element_axes(
    centroids: np.ndarray,
    regions: np.ndarray,
    segmentation: Segmentation,
    heights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Layer, local axes and cross-ply flag (see the module docstring) of each element.

    ``heights`` is the Z extent of each element (mm); None treats them all as thinner
    than a layer.
    """
    n_layers = len(segmentation.layers)
    layers = segmentation.layer_of(centroids[:, 2])
    # Centroids a hair above or below the solid belong to the nearest layer.
    tops = np.array([layer.top for layer in segmentation.layers])
    layers = np.where(layers >= 0, layers, np.where(centroids[:, 2] > tops[-1], n_layers - 1, 0))
    directions = np.zeros((len(centroids), 2))
    settings = segmentation.settings
    infill = regions == Region.INFILL
    directions[infill] = _angle(settings.infill_direction)
    solid = regions == Region.SOLID
    if heights is None:
        heights = np.zeros(len(centroids))
    cross_ply = solid & (heights >= CROSS_PLY_LAYERS * settings.layer_height - 1e-9)
    thin = solid & ~cross_ply
    directions[thin] = _angle([settings.solid_direction(int(k)) for k in layers[thin]])
    directions[cross_ply] = _angle(settings.solid_direction(0))
    for layer in np.unique(layers[regions == Region.WALL]):
        members = np.flatnonzero((regions == Region.WALL) & (layers == layer))
        edges = _edges(segmentation.layers[layer].outline)
        directions[members] = _segment_directions(centroids[members, :2], edges)
    return layers, _rotation(directions), cross_ply


def region_axes(
    centroids: np.ndarray,
    layers: np.ndarray,
    cross_ply: np.ndarray,
    fractions: np.ndarray,
    segmentation: Segmentation,
) -> np.ndarray:
    """(M, 3, 3, 3): the axes of each region (WALL, SOLID, INFILL) in each element, as
    :func:`element_axes` gives them to an element of that region. Wall axes are only
    worked out where the element holds some wall (elsewhere: x)."""
    settings = segmentation.settings
    n = len(centroids)
    wall = np.tile(_angle(0.0), (n, 1))
    for layer in np.unique(layers[fractions[:, 0] > 0]):
        members = np.flatnonzero((fractions[:, 0] > 0) & (layers == layer))
        edges = _edges(segmentation.layers[layer].outline)
        wall[members] = _segment_directions(centroids[members, :2], edges)
    solid = _angle([settings.solid_direction(int(k)) for k in layers])
    solid[cross_ply] = _angle(settings.solid_direction(0))
    infill = np.tile(_angle(settings.infill_direction), (n, 1))
    return np.stack([_rotation(wall), _rotation(solid), _rotation(infill)], axis=1)


def build_tetmesh(
    mesh: trimesh.Trimesh,
    segmentation: Segmentation,
    edge_length: float = DEFAULT_EDGE_LENGTH,
) -> tuple[TetMesh, list[str]]:
    """Tetrahedral mesh of ``mesh`` with regions and axes from ``segmentation``."""
    nodes, tets, notes = tetrahedralize(mesh, edge_length)
    tets = tetwild_worker.orient_tets(nodes, tets)
    regions, fractions = element_regions(nodes, tets, segmentation)
    corners = nodes[tets]
    heights = np.ptp(corners[:, :, 2], axis=1)
    centroids = corners.mean(axis=1)
    layers, axes, cross_ply = element_axes(centroids, regions, segmentation, heights)
    # Cross-ply is a property of the element's height: the solid share of any element
    # spanning two layers holds both directions.
    tall = heights >= CROSS_PLY_LAYERS * segmentation.settings.layer_height - 1e-9
    own = region_axes(centroids, layers, tall, fractions, segmentation)
    return TetMesh(nodes, tets, regions, layers, axes, fractions, cross_ply, own, tall), notes


def check_tetmesh(tetmesh: TetMesh, solid_volume: float) -> list[str]:
    """Why the mesh cannot be used for the analysis; empty when it can."""
    problems = []
    if len(tetmesh) == 0:
        return ["the mesh has no elements"]
    volumes = tetmesh.volumes()
    if (volumes <= 0).any():
        problems.append(f"{int((volumes <= 0).sum())} elements with no or negative volume")
    quality = tetmesh.quality()
    if (quality < _BAD_QUALITY).any():
        problems.append(f"{int((quality < _BAD_QUALITY).sum())} flat elements (quality < 0.01)")
    total = float(volumes.sum())
    if abs(total - solid_volume) > _VOLUME_TOLERANCE * abs(solid_volume):
        problems.append(
            f"the mesh volume {total:.6g} mm³ differs from the solid's {solid_volume:.6g} mm³ "
            f"by more than {_VOLUME_TOLERANCE:.0%}"
        )
    faces = tetmesh.boundary_faces()
    surface = trimesh.Trimesh(tetmesh.nodes, faces, process=False, validate=False)
    if not surface.is_watertight:
        problems.append("the boundary of the mesh is not closed")
    used = np.zeros(len(tetmesh.nodes), dtype=bool)
    used[tetmesh.tets.ravel()] = True
    if not used.all():
        problems.append(f"{int((~used).sum())} nodes belong to no element")
    determinants = np.linalg.det(tetmesh.axes)
    orthogonal = np.einsum("mki,mkj->mij", tetmesh.axes, tetmesh.axes)
    if not (np.allclose(determinants, 1) and np.allclose(orthogonal, np.eye(3))):
        problems.append("some local axes are not a proper rotation")
    return problems


def format_tetmesh(name: str, tetmesh: TetMesh, solid_volume: float, notes: list[str]) -> str:
    volumes = tetmesh.volumes()
    quality = tetmesh.quality()
    region_volumes = tetmesh.region_volumes()
    total = float(volumes.sum())
    lines = [
        name,
        f"  {len(tetmesh)} tetrahedra, {len(tetmesh.nodes)} nodes",
        f"  volume {total:.6g} mm³ (solid {solid_volume:.6g} mm³, "
        f"{(total - solid_volume) / solid_volume:+.2%})",
        f"  quality: min {quality.min():.3f}, mean {quality.mean():.3f}",
    ]
    for region, volume in region_volumes.items():
        count = int((tetmesh.regions == region).sum())
        lines.append(
            f"  {region.name.lower():6s} {count:7d} elements {volume:10.1f} mm³ "
            f"{volume / total:6.1%}"
        )
    cross = int(tetmesh.cross_ply.sum())
    solid = int((tetmesh.regions == Region.SOLID).sum())
    if solid:
        lines.append(f"  {cross} of {solid} solid elements are cross-ply (layers at 0 and 90°)")
    mixed = int((tetmesh.fractions.max(axis=1) < 1).sum())
    lines.append(f"  {mixed} elements ({mixed / len(tetmesh):.0%}) mix two or more regions")
    problems = check_tetmesh(tetmesh, solid_volume)
    lines.append("  valid mesh" if not problems else "  problems:")
    lines.extend(f"    - {p}" for p in problems)
    lines.extend(f"  note: {n}" for n in notes)
    return "\n".join(lines)


def layer_directions(
    regions: np.ndarray, axis_1: np.ndarray, z: float, segmentation: Segmentation | None
) -> tuple[np.ndarray, str]:
    """Axis 1 of elements cut at height ``z``, with solid ones turned to the line direction
    of the layer printed there; and a note naming that layer ("" without one)."""
    axis_1 = np.array(axis_1, dtype=float)
    if segmentation is None:
        return axis_1, ""
    layer = int(segmentation.layer_of(np.array([z]))[0])
    if layer < 0:
        return axis_1, ""
    angle = segmentation.settings.solid_direction(layer)
    solid = np.asarray(regions) == Region.SOLID
    axis_1[solid, :2] = _angle(angle)
    axis_1[solid, 2] = 0
    return axis_1, f"layer {layer}: solid lines at {angle % 180:g}°"


def save_axes_picture(
    tetmesh: TetMesh,
    path: str | Path,
    z: float | None = None,
    segmentation: Segmentation | None = None,
) -> None:
    """PNG of a horizontal cut through the mesh at height ``z`` (default: mid-height),
    coloured by region, with an arrow along axis 1 (the bead) on each cut element.

    With ``segmentation``, the arrows of solid elements show the line direction of the
    layer printed at ``z``, as the slicer's preview does, instead of the element's own
    axis (cross-ply elements span layers in both directions; see the module docstring).
    """
    import pyvista as pv

    if z is None:
        z = float(tetmesh.nodes[:, 2].min() + np.ptp(tetmesh.nodes[:, 2]) / 2)
    cells = np.hstack([np.full((len(tetmesh), 1), 4), tetmesh.tets]).ravel()
    grid = pv.UnstructuredGrid(cells, np.full(len(tetmesh), pv.CellType.TETRA), tetmesh.nodes)
    grid.cell_data["region"] = tetmesh.regions
    grid.cell_data["axis_1"] = tetmesh.axes[:, :, 0]
    cut = grid.slice(normal="z", origin=(0, 0, z))
    if cut.n_cells == 0:
        raise ValueError(f"the mesh has no elements at z = {z:g} mm")
    colours = {Region.WALL: "#e6550d", Region.SOLID: "#31a354", Region.INFILL: "#9e9ac8"}
    centres = cut.cell_centers()
    axis_1, note = layer_directions(
        cut.cell_data["region"], cut.cell_data["axis_1"], z, segmentation
    )
    title = f"cut at z = {z:.2f} mm" + (f" ({note})" if note else "")
    centres["axis_1"] = axis_1
    # Arrow length: about the typical element edge.
    size = float(np.median(np.cbrt(6 * np.sqrt(2) * np.abs(tetmesh.volumes()))))
    # Zoom on a 30 mm window at the corner of the cut nearest its top-left.
    x0, x1, y0, y1 = cut.bounds[:4]
    corner = np.array([x0, y1])
    window = min(30.0, max(x1 - x0, y1 - y0))
    zoom = (corner[0] - 2, corner[0] + window, corner[1] - window, corner[1] + 2, z, z)
    plotter = pv.Plotter(off_screen=True, window_size=(2000, 1000), shape=(1, 2))
    for column, zoomed in ((0, False), (1, True)):
        plotter.subplot(0, column)
        for region, colour in colours.items():
            part = cut.extract_cells(np.flatnonzero(cut.cell_data["region"] == region))
            if part.n_cells:
                plotter.add_mesh(
                    part,
                    color=colour,
                    show_edges=zoomed,
                    edge_color="white",
                    line_width=1,
                    label=region.name.lower(),
                )
        if zoomed:
            glyphs = centres.glyph(
                orient="axis_1",
                scale=False,
                factor=size * 0.8,
                geom=pv.Arrow(
                    start=(-0.5, 0, 0), tip_length=0.35, tip_radius=0.12, shaft_radius=0.04
                ),
            )
            plotter.add_mesh(glyphs, color="black")
            plotter.add_text("zoom: arrows along axis 1 (bead)", font_size=11)
        else:
            plotter.add_legend(bcolor="white", face="rectangle", size=(0.18, 0.18))
            plotter.add_text(title, font_size=11)
            frame = pv.Box(bounds=zoom).outline()
            plotter.add_mesh(frame, color="black", line_width=2)
        plotter.view_xy()
        if zoomed:
            plotter.reset_camera(bounds=zoom)
    plotter.screenshot(str(path))
    plotter.close()


def main(argv: Sequence[str] | None = None) -> int:
    from fea3d.core.geometry.regions import RegionError, RegionSettings, segment
    from fea3d.core.slicer.model3mf import read_3mf

    parser = argparse.ArgumentParser(
        prog="fea3d-tetmesh",
        description="Tetrahedral mesh of an object of a project 3MF, with regions and axes.",
    )
    parser.add_argument("project", type=Path)
    parser.add_argument("--object", help="object name or id (needed if there are several)")
    parser.add_argument("--size", type=float, default=DEFAULT_EDGE_LENGTH, help="edge length, mm")
    parser.add_argument("-o", "--output", type=Path, help="VTK file to write (.vtu)")
    parser.add_argument("--picture", type=Path, help="PNG of one layer with the bead axes")
    parser.add_argument("--z", type=float, help="height of the cut for --picture (mm)")
    args = parser.parse_args(argv)
    try:
        if args.size <= 0:
            raise ValueError("--size must be positive")
        model = read_3mf(args.project)
        if args.object is not None:
            key = int(args.object) if args.object.isdigit() else args.object
            obj = model.object(key)
        elif len(model.objects) == 1:
            obj = model.objects[0]
        else:
            raise ValueError("the 3MF has several objects: choose one with --object")
        mesh = obj.mesh()
        segmentation = segment(mesh, RegionSettings.from_slicer(model.settings_for(obj)))
        tetmesh, notes = build_tetmesh(mesh, segmentation, args.size)
    except (ValueError, KeyError, OSError, RegionError, tetwild_worker.TetWildError) as error:
        message = error.args[0] if isinstance(error, KeyError) else error
        print(f"fea3d-tetmesh: {message}", file=sys.stderr)
        return 1
    print(format_tetmesh(f"{obj.name} (object {obj.id})", tetmesh, mesh.volume, notes))
    if args.output:
        tetmesh.save_vtu(args.output)
        print(f"written to {args.output}")
    if args.picture:
        save_axes_picture(tetmesh, args.picture, args.z, segmentation)
        print(f"picture written to {args.picture}")
    return 0 if not check_tetmesh(tetmesh, mesh.volume) else 1


if __name__ == "__main__":
    sys.exit(main())

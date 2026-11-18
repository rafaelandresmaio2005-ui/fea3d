"""Repair a triangle mesh into a valid solid, and say when that moves the surface.

:func:`repair_mesh` runs these steps, each only when it is needed:

1. **Merge** coincident vertices (STL repeats them in every triangle; not reported).
2. **Clean:** drop triangles with a repeated vertex, extra copies of a triangle, and pairs
   of identical triangles with opposite orientation (a wall of zero thickness).
3. **Separate** sheets of surface that touch along an edge or at a corner, by giving each
   one its own copy of the shared vertices.
4. **Orient** the triangles of each body consistently, keeping the orientation most of
   them already had, and turn outermost bodies that are inside out.
5. **Fill holes** with flat patches (this moves the surface).
6. **Join bodies** that overlap or touch (manifold3d boolean union); cavities stay cavities.
7. **Rebuild** the surface with fTetWild when it is still not a valid solid, for example
   when a body crosses itself (this moves the surface, within ``remesh_epsilon``).

Steps 1-4 and 6 do not move the surface. When 5 or 7 run, the largest distance between the
original and the repaired surface is measured and reported (:attr:`RepairResult.deviation`),
so the user is warned whenever the geometry changed.
"""

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from fea3d.core.geometry.mesh_check import (
    DEGENERATE_HEIGHT,
    MERGE_TOLERANCE,
    MeshReport,
    Topology,
    body_containment,
    check_mesh,
    face_heights,
    intersecting_pairs,
    merge_vertices,
    repeated_faces,
    signed_volumes,
)

#: Surfaces closer than this (mm) count as unchanged.
SURFACE_TOLERANCE = 1e-3

#: Largest distance of the rebuilt surface from the original, relative to the diagonal of
#: the bounding box (fTetWild's envelope).
REMESH_EPSILON = 1e-3

#: Points sampled on each surface to measure how far it moved.
DEVIATION_SAMPLES = 20_000

# Holes with more edges than this are left to the rebuild step.
_MAX_HOLE_EDGES = 2_000


@dataclass(frozen=True)
class RepairStep:
    """One change made to the mesh."""

    action: str
    detail: str
    moves_surface: bool = False


@dataclass(frozen=True)
class RepairResult:
    mesh: trimesh.Trimesh
    before: MeshReport
    after: MeshReport
    steps: tuple[RepairStep, ...]
    #: Largest distance (mm) between the original and the repaired surface, measured when a
    #: step that may move the surface ran; None otherwise.
    deviation: float | None = None
    notes: tuple[str, ...] = field(default=())

    @property
    def geometry_changed(self) -> bool:
        return self.deviation is not None and self.deviation > SURFACE_TOLERANCE

    @property
    def warnings(self) -> list[str]:
        warnings = []
        if self.geometry_changed:
            moved = ", ".join(s.action for s in self.steps if s.moves_surface)
            warnings.append(
                f"the geometry changed ({moved}): the repaired surface is up to "
                f"{self.deviation:.3g} mm from the original; check the part before trusting "
                "the results"
            )
        if not self.after.is_solid:
            warnings.append(
                "the mesh is still not a valid solid: " + "; ".join(self.after.problems())
            )
        if self.after.bodies > 1:
            warnings.append(
                f"the part has {self.after.bodies} separate bodies: each one needs its own "
                "supports, or it moves freely"
            )
        warnings.extend(self.notes)
        return warnings


def _compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop vertices no triangle uses."""
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces], len(vertices) - len(used)


def _flip(faces: np.ndarray, mask: np.ndarray) -> np.ndarray:
    faces = faces.copy()
    faces[mask] = faces[mask][:, ::-1]
    return faces


class _Repair:
    def __init__(self, mesh: trimesh.Trimesh):
        self.vertices = np.asarray(mesh.vertices, dtype=float)
        self.faces = np.asarray(mesh.faces, dtype=np.int64)
        self.steps: list[RepairStep] = []
        self.notes: list[str] = []

    def step(self, action: str, detail: str, moves_surface: bool = False) -> None:
        self.steps.append(RepairStep(action, detail, moves_surface))

    # 1-2
    def merge_and_clean(self, tolerance: float) -> None:
        # Merging is not reported as a repair: STL files repeat every vertex.
        self.vertices, self.faces, _ = merge_vertices(self.vertices, self.faces, tolerance)
        f = self.faces
        repeated_vertex = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
        f = f[~repeated_vertex]
        keep, duplicates, cancelling = repeated_faces(f)
        self.faces = f[keep]
        self.vertices, self.faces, unused = _compact(self.vertices, self.faces)
        removed = []
        if repeated_vertex.any():
            removed.append(f"{int(repeated_vertex.sum())} triangles with a repeated vertex")
        if duplicates:
            removed.append(f"{duplicates} repeated triangles")
        if cancelling:
            removed.append(f"{cancelling} triangles cancelling out in pairs")
        if unused:
            removed.append(f"{unused} unused vertices")
        if removed:
            self.step("clean", "removed " + ", ".join(removed))

    # 3
    def separate_sheets(self) -> None:
        topo = Topology(self.faces)
        fans = topo.corner_fans(topo.radial_pairs(self.vertices)).ravel()
        pairs, index = np.unique(
            np.column_stack([fans, self.faces.ravel()]), axis=0, return_inverse=True
        )
        if len(pairs) == len(self.vertices):
            return
        edges = int((topo.edge_counts > 2).sum())
        self.vertices = self.vertices[pairs[:, 1]]
        self.faces = index.ravel().reshape(-1, 3)
        added = len(pairs) - len(np.unique(pairs[:, 1]))
        where = f"along {edges} edges" if edges else "at single vertices"
        self.step(
            "separate",
            f"separated surfaces that touch {where} ({added} vertices duplicated)",
        )

    # 4
    def orient_winding(self) -> np.ndarray:
        """Make neighbouring triangles agree; returns the labels of bodies that cannot."""
        topo = Topology(self.faces)
        n = len(self.faces)
        p = topo.manifold_pairs
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        # Graph of triangles through edges with two triangles; weight 2 where the two run
        # the same way along the edge (one of them must turn).
        a, b = p[:, 0], p[:, 2]
        weight = np.where(topo.inconsistent, 2, 1)
        key = np.minimum(a, b) * n + np.maximum(a, b)
        _, first = np.unique(key, return_index=True)
        a, b, weight = a[first], b[first], weight[first]
        root = n  # virtual node linked to one triangle of each body
        _, labels = connected_components(
            coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False
        )
        _, starts = np.unique(labels, return_index=True)
        rows = np.concatenate([a, b, np.full(len(starts), root)])
        cols = np.concatenate([b, a, starts])
        data = np.concatenate([weight, weight, np.ones(len(starts))])
        graph = coo_matrix((data, (rows, cols)), shape=(n + 1, n + 1)).tocsr()
        order, pred = breadth_first_order(graph, root, directed=True, return_predecessors=True)
        turns = np.asarray(graph[pred[order[1:]], order[1:]]).ravel() == 2
        flip = np.zeros(n + 1, dtype=bool)
        for node, parent, turn in zip(order[1:], pred[order[1:]], turns, strict=True):
            flip[node] = flip[parent] ^ turn
        flip = flip[:n]
        # Keep the orientation most triangles of each body already had.
        flipped = np.bincount(labels, weights=flip)
        size = np.bincount(labels)
        flip ^= (flipped > size / 2)[labels]
        if flip.any():
            self.faces = _flip(self.faces, flip)
            self.step("orient", f"turned {int(flip.sum())} triangles to match their neighbours")
        topo = Topology(self.faces)
        return np.unique(topo.bodies[topo.manifold_pairs[topo.inconsistent, 0]])

    def orient_outward(self, crossing: np.ndarray | None = None) -> None:
        """Turn closed, outermost bodies whose normals point inwards."""
        topo = Topology(self.faces)
        bodies = topo.bodies
        n_bodies = int(bodies.max(initial=-1)) + 1
        closed = self._closed_bodies(topo)
        volumes = signed_volumes(self.vertices, self.faces, bodies)
        inside = body_containment(self.vertices, self.faces, bodies, closed)
        if crossing is not None:
            inside &= ~crossing
        outermost = ~inside.any(axis=1)
        inverted = np.flatnonzero(closed & outermost & (volumes < 0))
        if len(inverted):
            self.faces = _flip(self.faces, np.isin(bodies, inverted))
            self.step("orient", f"turned {len(inverted)} of {n_bodies} bodies that were inside out")

    def _closed_bodies(self, topo: Topology) -> np.ndarray:
        bodies = topo.bodies
        n_bodies = int(bodies.max(initial=-1)) + 1
        edge_body = np.zeros(len(topo.edges), dtype=np.int64)
        edge_body[topo.face_edges.ravel()] = np.repeat(bodies, 3)
        closed = np.ones(n_bodies, dtype=bool)
        closed[edge_body[topo.edge_counts != 2]] = False
        closed[bodies[topo.manifold_pairs[topo.inconsistent, 0]]] = False
        return closed

    # 5
    def fill_holes(self) -> None:
        topo = Topology(self.faces)
        slot = np.flatnonzero(topo.edge_counts[topo.face_edges.ravel()] == 1)
        if len(slot) == 0:
            return
        face, k = slot // 3, slot % 3
        start = self.faces[face, k]
        end = self.faces[face, (k + 1) % 3]
        # A hole runs against the boundary edges of the triangles around it.
        following = dict(zip(end.tolist(), start.tolist(), strict=True))
        new_faces, filled, left = [], 0, 0
        seen: set[int] = set()
        for first in following:
            if first in seen:
                continue
            loop = [first]
            seen.add(first)
            while (nxt := following.get(loop[-1])) is not None and nxt != first:
                if nxt in seen or len(loop) > _MAX_HOLE_EDGES:
                    loop = []
                    break
                loop.append(nxt)
                seen.add(nxt)
            patch = self._patch(np.array(loop)) if nxt == first else None
            if patch is None:
                left += 1
            else:
                new_faces.append(patch)
                filled += 1
        if new_faces:
            patch_faces = np.concatenate(new_faces)
            tri = self.vertices[patch_faces]
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            self.faces = np.concatenate([self.faces, patch_faces])
            self.step(
                "fill holes",
                f"filled {filled} holes with {len(patch_faces)} triangles "
                f"({area.sum() / 2:.3g} mm² of new surface)",
                moves_surface=True,
            )
        if left:
            self.notes.append(f"{left} holes could not be filled with a flat patch")

    def _patch(self, loop: np.ndarray) -> np.ndarray | None:
        """Triangles closing the hole ``loop`` (vertex indices in hole order), or None."""
        if len(loop) < 3:
            return None
        if len(loop) == 3:
            return loop[None, :]
        import manifold3d

        points = self.vertices[loop]
        centred = points - points.mean(axis=0)
        _, _, axes = np.linalg.svd(centred, full_matrices=False)
        flat = centred @ axes[:2].T
        x, y = flat[:, 0], flat[:, 1]
        if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
            flat[:, 1] = -flat[:, 1]
        if not _is_simple(flat):
            return None
        triangles = np.asarray(manifold3d.triangulate([flat]))
        if len(triangles) != len(loop) - 2:
            return None
        return loop[triangles]

    # 6
    def join_bodies(self) -> bool:
        """Boolean union of the bodies (cavities subtracted). False when not possible."""
        import manifold3d as mf

        topo = Topology(self.faces)
        bodies = topo.bodies
        n_bodies = int(bodies.max(initial=-1)) + 1
        volumes = signed_volumes(self.vertices, self.faces, bodies)
        solids, cavities = [], []
        for body in range(n_bodies):
            faces = self.faces[bodies == body]
            if volumes[body] < 0:
                faces = faces[:, ::-1]
            used, local = np.unique(faces, return_inverse=True)
            manifold = mf.Manifold(
                mf.Mesh64(
                    vert_properties=np.ascontiguousarray(self.vertices[used]),
                    tri_verts=np.ascontiguousarray(local.reshape(-1, 3), dtype=np.uint64),
                )
            )
            if manifold.status() != mf.Error.NoError:
                return False
            (solids if volumes[body] >= 0 else cavities).append(manifold)
        if not solids:
            return False
        result = mf.Manifold.batch_boolean(solids, mf.OpType.Add)
        if cavities:
            result = result - mf.Manifold.batch_boolean(cavities, mf.OpType.Add)
        # manifold3d's own tolerance (~1e-12 of the size) keeps slivers that check_mesh
        # calls degenerate; with this one it collapses them, moving the surface < 1e-6 mm.
        out = result.set_tolerance(DEGENERATE_HEIGHT).to_mesh64()
        vertices = np.asarray(out.vert_properties)[:, :3]
        faces = np.asarray(out.tri_verts, dtype=np.int64)
        if len(faces) == 0:
            return False
        joined = int(Topology(faces).bodies.max()) + 1
        degenerate = int((face_heights(self.vertices, self.faces) < DEGENERATE_HEIGHT).sum())
        if joined == n_bodies and not degenerate:
            # Separate bodies that do not touch: nothing to join.
            return True
        self.vertices, self.faces = vertices, faces
        detail = f"joined {n_bodies} bodies into {joined}" if joined != n_bodies else ""
        if degenerate:
            detail = ", ".join(
                filter(None, [detail, f"collapsed {degenerate} degenerate triangles"])
            )
        self.step("join", detail)
        return True

    # 7
    def rebuild(self, epsilon: float) -> bool:
        """Surface of fTetWild's tetrahedra; ``epsilon`` is relative to the diagonal.

        fTetWild runs in a separate process (see tetwild_worker): it is native code that
        can crash, and a crash there must not take the app down with it. It is also not
        deterministic: the triangles differ from run to run, always within the envelope.
        """
        try:
            nodes, faces = _run_tetwild(self.vertices, self.faces, epsilon)
        except RuntimeError as error:
            self.notes.append(f"the surface could not be rebuilt: {error}")
            return False
        if len(faces) == 0:
            self.notes.append("the surface could not be rebuilt: fTetWild found no solid inside")
            return False
        before = len(self.faces)
        self.vertices, self.faces, _ = _compact(nodes, faces)
        self.step(
            "rebuild",
            f"rebuilt the surface with fTetWild ({before} -> {len(self.faces)} triangles)",
            moves_surface=True,
        )
        return True

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(self.vertices, self.faces, process=False, validate=False)


def _is_simple(polygon: np.ndarray) -> bool:
    """Whether a closed 2D polygon has no crossing edges (non-neighbouring edges)."""
    n = len(polygon)
    p, q = polygon, np.roll(polygon, -1, axis=0)
    i, j = np.triu_indices(n, k=2)
    keep = ~((i == 0) & (j == n - 1))
    i, j = i[keep], j[keep]

    def orient(a, b, c):
        return np.sign(
            (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        )

    o1 = orient(p[i], q[i], p[j])
    o2 = orient(p[i], q[i], q[j])
    o3 = orient(p[j], q[j], p[i])
    o4 = orient(p[j], q[j], q[i])
    return not np.any((o1 * o2 < 0) & (o3 * o4 < 0))


def _run_tetwild(
    vertices: np.ndarray, faces: np.ndarray, epsilon: float
) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="fea3d-tetwild-") as folder:
        source, target = Path(folder, "in.npz"), Path(folder, "out.npz")
        np.savez(source, vertices=vertices, faces=faces, epsilon=epsilon)
        done = subprocess.run(
            [sys.executable, "-m", "fea3d.core.geometry.tetwild_worker", source, target],
            capture_output=True,
            text=True,
            check=False,
            # fTetWild writes a debug file (__tracked_surface.stl) in the working folder.
            cwd=folder,
        )
        if done.returncode != 0 or not target.exists():
            detail = done.stderr.strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
            if done.returncode < 0:
                detail = [f"fTetWild crashed (signal {-done.returncode})"]
            raise RuntimeError(detail[0])
        with np.load(target) as data:
            return data["nodes"], data["faces"].astype(np.int64)


def surface_deviation(original: trimesh.Trimesh, repaired: trimesh.Trimesh, solid: bool) -> float:
    """Largest distance (mm) the surface moved between ``original`` and ``repaired``.

    Counts points of the repaired surface away from the original one, and points of the
    original surface left outside the repaired solid (lost material). Original surface
    that ends up inside the repaired solid, such as the walls between two joined bodies,
    does not count. Measured at the vertices and at sampled points.
    """
    import pyvista as pv

    def polydata(mesh: trimesh.Trimesh) -> pv.PolyData:
        return pv.PolyData.from_regular_faces(np.asarray(mesh.vertices), np.asarray(mesh.faces))

    def points(mesh: trimesh.Trimesh) -> np.ndarray:
        samples, _ = trimesh.sample.sample_surface(mesh, DEVIATION_SAMPLES, seed=0)
        return np.concatenate([np.asarray(mesh.vertices), samples])

    old, new = polydata(original), polydata(repaired)
    new_points = points(repaired)
    _, closest = old.find_closest_cell(new_points, return_closest_point=True)
    deviation = float(np.linalg.norm(new_points - closest, axis=1).max())
    old_points = pv.PolyData(points(original))
    if solid:
        distance = old_points.compute_implicit_distance(new)["implicit_distance"]
        deviation = max(deviation, float(np.max(distance, initial=0.0)))
    return deviation


def repair_mesh(
    mesh: trimesh.Trimesh,
    *,
    rebuild: bool = True,
    remesh_epsilon: float = REMESH_EPSILON,
    tolerance: float = MERGE_TOLERANCE,
) -> RepairResult:
    """Repair ``mesh`` (mm) into a valid solid; the input is not changed.

    ``rebuild=False`` skips the fTetWild step, so the surface only moves where holes are
    filled; the result may then still not be a valid solid.
    """
    before = check_mesh(mesh, tolerance)
    work = _Repair(mesh)
    work.merge_and_clean(tolerance)
    if len(work.faces):
        work.separate_sheets()
        work.orient_winding()
        work.fill_holes()
        non_orientable = work.orient_winding()
        topo = Topology(work.faces)
        pairs = intersecting_pairs(work.vertices, work.faces)
        pair_bodies = topo.bodies[pairs]
        n_bodies = int(topo.bodies.max()) + 1
        crossing = np.zeros((n_bodies, n_bodies), dtype=bool)
        crossing[pair_bodies[:, 0], pair_bodies[:, 1]] = True
        crossing |= crossing.T
        work.orient_outward(crossing)
        self_crossing = (pair_bodies[:, 0] == pair_bodies[:, 1]).any()
        all_closed = work._closed_bodies(Topology(work.faces)).all()
        if all_closed and not self_crossing and not len(non_orientable):
            work.join_bodies()
        if (
            rebuild
            and not check_mesh(work.mesh(), merge=False).is_solid
            and work.rebuild(remesh_epsilon)
        ):
            work.separate_sheets()
            work.orient_winding()
            work.orient_outward()
            # fTetWild leaves a few sliver triangles on the surface: collapse them.
            if work._closed_bodies(Topology(work.faces)).all():
                work.join_bodies()
    repaired = work.mesh()
    after = check_mesh(repaired, merge=False)
    deviation = None
    if any(s.moves_surface or s.action == "join" for s in work.steps):
        deviation = surface_deviation(mesh, repaired, after.is_solid)
    return RepairResult(repaired, before, after, tuple(work.steps), deviation, tuple(work.notes))


def _describe(report: MeshReport) -> list[str]:
    lines = [
        f"  {report.faces} triangles, {report.vertices} vertices, "
        + (f"{report.bodies} bodies" if report.bodies != 1 else "1 body"),
        f"  area {report.area:.6g} mm²"
        + (f", volume {report.volume:.6g} mm³" if report.volume is not None else ", open"),
    ]
    problems = report.problems()
    lines.append("  valid solid" if report.is_solid else "  problems:")
    lines.extend(f"    - {p}" for p in problems)
    return lines


def format_check(name: str, report: MeshReport) -> str:
    lines = [name, *_describe(report)]
    if report.bodies > 1:
        lines.append(f"note: {report.bodies} separate bodies; each one needs its own supports")
    return "\n".join(lines)


def format_repair(name: str, result: RepairResult) -> str:
    lines = [name, "before:", *_describe(result.before)]
    if not result.steps:
        lines.append("nothing to repair")
        return "\n".join(lines)
    lines.append("repairs:")
    lines.extend(f"  - {s.detail}" for s in result.steps)
    lines += ["after:", *_describe(result.after)]
    if result.deviation is not None:
        lines.append(f"largest distance from the original surface: {result.deviation:.3g} mm")
    lines.extend(f"warning: {w}" for w in result.warnings)
    return "\n".join(lines)


def _load(path: Path, object_name: str | None) -> list[tuple[str, trimesh.Trimesh]]:
    if path.suffix.lower() == ".3mf":
        from fea3d.core.slicer.model3mf import read_3mf

        model = read_3mf(path)
        if object_name is None:
            objects = model.objects
        else:
            key = int(object_name) if object_name.isdigit() else object_name
            objects = [model.object(key)]
        return [(f"{obj.name} (object {obj.id})", obj.mesh()) for obj in objects]
    if object_name:
        raise ValueError("--object only applies to 3MF files")
    mesh = trimesh.load(path, force="mesh", process=False)
    return [(path.name, mesh)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-mesh",
        description="Check a part's mesh (STL, OBJ, PLY or 3MF) and optionally repair it.",
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--object", help="in a 3MF, only this object (name or id)")
    parser.add_argument("--repair", type=Path, metavar="OUT", help="write the repaired mesh here")
    parser.add_argument("--no-rebuild", action="store_true", help="never rebuild with fTetWild")
    args = parser.parse_args(argv)
    try:
        if not args.file.is_file():
            raise ValueError(f"{args.file} does not exist")
        parts = _load(args.file, args.object)
        if args.repair and len(parts) != 1:
            raise ValueError("the 3MF has several objects: choose one with --object")
    except (ValueError, KeyError, OSError) as error:
        message = error.args[0] if isinstance(error, KeyError) else error
        print(f"fea3d-mesh: {message}", file=sys.stderr)
        return 1
    for name, mesh in parts:
        if args.repair:
            result = repair_mesh(mesh, rebuild=not args.no_rebuild)
            print(format_repair(name, result))
            result.mesh.export(args.repair)
            print(f"written to {args.repair}")
        else:
            print(format_check(name, check_mesh(mesh)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

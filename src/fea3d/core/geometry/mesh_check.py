"""Check that a triangle mesh describes a solid the analysis can fill with tetrahedra.

A part is a valid solid when its surface is

- **closed:** every edge is shared by exactly two triangles, and every vertex has a single
  fan of triangles around it (no edges or corners where two sheets touch);
- **oriented:** neighbouring triangles agree on the direction of their shared edge, and the
  normals point out of the material (a cavity's surface points into the cavity);
- **free of self-intersections:** no two triangles cross;
- **clean:** no degenerate (zero-area) or repeated triangles.

STL files store every triangle with its own copies of the vertices, so vertices closer
than :data:`MERGE_TOLERANCE` are merged before anything else; that is not a defect.
:func:`check_mesh` reports what is wrong; :mod:`fea3d.core.geometry.mesh_repair` fixes it.

Known limits: two triangles that share a vertex, or that lie in the same plane, are not
tested for crossing each other.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

#: Vertices closer than this (mm) are the same point. STL stores coordinates as float32,
#: which is about 1e-5 mm at 200 mm from the origin.
MERGE_TOLERANCE = 1e-5

#: A triangle thinner than this (mm, its smallest height) is degenerate.
DEGENERATE_HEIGHT = 1e-6

# Margin in the crossing test, relative to the size of the part, so that triangles which
# only touch along an edge or at a corner do not count as crossing.
_CROSS_EPS = 1e-9

# Points per body tested for being inside another body.
_CONTAINMENT_POINTS = 5

# Candidate triangle pairs tested at once in the self-intersection search.
_PAIR_CHUNK = 1_000_000


def merge_vertices(
    vertices: np.ndarray, faces: np.ndarray, tolerance: float = MERGE_TOLERANCE
) -> tuple[np.ndarray, np.ndarray, int]:
    """Merge vertices closer than ``tolerance``; returns vertices, faces, number removed."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    unique, first, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    # Keep the original order of the vertices.
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    unique, inverse = unique[order], rank[inverse]
    if tolerance > 0 and len(unique) > 1:
        pairs = cKDTree(unique).query_pairs(tolerance, output_type="ndarray")
        if len(pairs):
            n = len(unique)
            graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _, labels = connected_components(graph, directed=False)
            _, keep, groups = np.unique(labels, return_index=True, return_inverse=True)
            order = np.argsort(keep)
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            unique, inverse = unique[keep[order]], rank[groups.ravel()][inverse]
    return unique, inverse[faces], len(vertices) - len(unique)


@dataclass(frozen=True)
class Topology:
    """Edges of a mesh and how the triangles use them.

    Edge ``k`` of triangle ``f`` runs from ``faces[f, k]`` to ``faces[f, (k + 1) % 3]``.
    """

    faces: np.ndarray

    @cached_property
    def _table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        directed = self.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        low, high = directed.min(axis=1), directed.max(axis=1)
        key = low * (int(self.faces.max(initial=0)) + 1) + high
        _, first, inverse, counts = np.unique(
            key, return_index=True, return_inverse=True, return_counts=True
        )
        edges = np.column_stack([low[first], high[first]])
        return edges, inverse.ravel().reshape(-1, 3), counts

    @property
    def edges(self) -> np.ndarray:
        """Unique edges as (low, high) vertex pairs."""
        return self._table[0]

    @property
    def face_edges(self) -> np.ndarray:
        """(F, 3) index into :attr:`edges` of each edge of each triangle."""
        return self._table[1]

    @property
    def edge_counts(self) -> np.ndarray:
        """Number of triangles on each edge."""
        return self._table[2]

    @cached_property
    def forward(self) -> np.ndarray:
        """(F, 3) True where the triangle runs along its edge from low to high vertex."""
        return self.faces < np.roll(self.faces, -1, axis=1)

    @cached_property
    def manifold_pairs(self) -> np.ndarray:
        """(P, 4) rows (face_a, slot_a, face_b, slot_b) for each edge with two triangles."""
        flat = self.face_edges.ravel()
        order = np.argsort(flat, kind="stable")
        starts = np.concatenate([[0], np.cumsum(self.edge_counts)[:-1]])
        two = np.flatnonzero(self.edge_counts == 2)
        a, b = order[starts[two]], order[starts[two] + 1]
        return np.column_stack([a // 3, a % 3, b // 3, b % 3])

    @cached_property
    def inconsistent(self) -> np.ndarray:
        """Boolean per manifold pair: both triangles run along the edge the same way."""
        p = self.manifold_pairs
        return self.forward[p[:, 0], p[:, 1]] == self.forward[p[:, 2], p[:, 3]]

    @cached_property
    def bodies(self) -> np.ndarray:
        """Label of the connected body (through any shared edge) of each triangle."""
        n = len(self.faces)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        edge = self.face_edges.ravel()
        face = np.repeat(np.arange(n), 3)
        # Bipartite graph faces <-> edges; the faces' components are the bodies.
        m = len(self.edges)
        graph = coo_matrix((np.ones(3 * n), (face, n + edge)), shape=(n + m, n + m))
        _, labels = connected_components(graph, directed=False)
        _, labels = np.unique(labels[:n], return_inverse=True)
        return labels.ravel()

    def radial_pairs(self, vertices: np.ndarray) -> np.ndarray:
        """Pairs, in the format of :attr:`manifold_pairs`, for edges with more than two triangles.

        Around such an edge the triangles are sorted by angle; each triangle is paired with
        the next one when the material lies between them, so two solids touching along an
        edge become two separate closed surfaces. Edges whose triangles do not alternate in
        orientation get no pairs.
        """
        flat = self.face_edges.ravel()
        order = np.argsort(flat, kind="stable")
        starts = np.concatenate([[0], np.cumsum(self.edge_counts)[:-1]])
        rows = []
        for edge in np.flatnonzero(self.edge_counts > 2):
            slots = order[starts[edge] : starts[edge] + self.edge_counts[edge]]
            face, slot = slots // 3, slots % 3
            low, high = vertices[self.edges[edge]]
            axis = (high - low) / np.linalg.norm(high - low)
            opposite = vertices[self.faces[face, (slot + 2) % 3]] - low
            wing = opposite - np.outer(opposite @ axis, axis)
            u = np.cross(axis, [1.0, 0, 0])
            if np.linalg.norm(u) < 0.5:
                u = np.cross(axis, [0, 1.0, 0])
            u /= np.linalg.norm(u)
            angle = np.arctan2(wing @ np.cross(axis, u), wing @ u)
            # A triangle running low -> high has its normal towards increasing angle.
            forward = self.forward[face, slot]
            ring = np.lexsort([~forward, angle])
            signs = forward[ring]
            if len(ring) % 2 or signs.sum() * 2 != len(ring):
                continue
            # Material lies after each backward triangle, up to the next forward one.
            start = int(np.argmax(~signs))
            ring = np.roll(ring, -start)
            if np.any(forward[ring][0::2]) or not np.all(forward[ring][1::2]):
                continue
            for i in range(0, len(ring), 2):
                a, b = ring[i], ring[i + 1]
                rows.append([face[a], slot[a], face[b], slot[b]])
        return np.array(rows, dtype=np.int64).reshape(-1, 4)

    def corner_fans(self, extra_pairs: np.ndarray | None = None) -> np.ndarray:
        """(F, 3) label of the fan each triangle corner belongs to.

        Corners of one vertex are in the same fan when their triangles are linked through
        edges with exactly two triangles (plus ``extra_pairs``). A vertex with more than one
        fan is where separate sheets of surface touch (non-manifold).
        """
        p = self.manifold_pairs
        if extra_pairs is not None and len(extra_pairs):
            p = np.concatenate([p, extra_pairs])
        fa, sa, fb = p[:, 0], p[:, 1], p[:, 2]
        # Slot s of face fa joins its corners s and s+1 with the corners of fb that hold
        # the same vertices.
        rows, cols = [], []
        for offset in (0, 1):
            corner_a = (sa + offset) % 3
            vertex = self.faces[fa, corner_a]
            corner_b = np.argmax(self.faces[fb] == vertex[:, None], axis=1)
            rows.append(fa * 3 + corner_a)
            cols.append(fb * 3 + corner_b)
        n = 3 * len(self.faces)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        _, labels = connected_components(graph, directed=False)
        return labels.reshape(-1, 3)


def signed_volumes(vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Signed volume (mm^3) enclosed by the triangles of each label."""
    tri = vertices[faces]
    six = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
    return np.bincount(labels, weights=six, minlength=int(labels.max(initial=-1)) + 1) / 6


def winding_numbers(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """(P, B) winding number of each point around the triangles of each label.

    About 1 inside a closed body with outward normals, -1 with inward normals, 0 outside.
    """
    points = np.atleast_2d(points)
    n_labels = int(labels.max(initial=-1)) + 1
    result = np.zeros((len(points), n_labels))
    tri = vertices[faces]
    step = max(1, _PAIR_CHUNK // max(len(points), 1))
    for start in range(0, len(tri), step):
        t = tri[start : start + step]
        lab = labels[start : start + step]
        a, b, c = (t[None, :, k] - points[:, None] for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        det = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
        dot = (
            la * lb * lc
            + np.einsum("pfi,pfi->pf", a, b) * lc
            + np.einsum("pfi,pfi->pf", b, c) * la
            + np.einsum("pfi,pfi->pf", c, a) * lb
        )
        omega = 2 * np.arctan2(det, dot)
        for i in range(len(points)):
            result[i] += np.bincount(lab, weights=omega[i], minlength=n_labels)
    return result / (4 * np.pi)


def _cut_interval(
    tri: np.ndarray, dist: np.ndarray, direction: np.ndarray, eps: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Interval, along ``direction``, where each triangle meets the other triangle's plane.

    ``dist`` holds the signed distances of the triangle's corners to that plane.
    """
    projections = []
    for i in range(3):
        j = (i + 1) % 3
        di, dj = dist[:, i], dist[:, j]
        crosses = ((di > eps) & (dj < -eps)) | ((di < -eps) & (dj > eps))
        t = np.divide(di, di - dj, out=np.zeros_like(di), where=crosses)
        point = tri[:, i] + (tri[:, j] - tri[:, i]) * t[:, None]
        projections.append(np.where(crosses, np.einsum("ij,ij->i", point, direction), np.nan))
        on_plane = np.abs(di) <= eps
        corner = np.einsum("ij,ij->i", tri[:, i], direction)
        projections.append(np.where(on_plane, corner, np.nan))
    stacked = np.column_stack(projections)
    return np.nanmin(stacked, axis=1), np.nanmax(stacked, axis=1)


def _triangles_cross(t1: np.ndarray, t2: np.ndarray, eps: float) -> np.ndarray:
    """Whether each pair of triangles crosses (interval test on the line of the two planes).

    Triangles that only touch (a corner or an edge on the other one's plane, with nothing
    beyond it) and triangles in the same plane do not count.
    """
    n1 = np.cross(t1[:, 1] - t1[:, 0], t1[:, 2] - t1[:, 0])
    n2 = np.cross(t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0])
    len1 = np.linalg.norm(n1, axis=1, keepdims=True)
    len2 = np.linalg.norm(n2, axis=1, keepdims=True)
    n1 = np.divide(n1, len1, out=np.zeros_like(n1), where=len1 > 0)
    n2 = np.divide(n2, len2, out=np.zeros_like(n2), where=len2 > 0)
    d2 = np.einsum("pi,pki->pk", n1, t2 - t1[:, None, 0])  # t2's corners to t1's plane
    d1 = np.einsum("pi,pki->pk", n2, t1 - t2[:, None, 0])
    tol = np.full(len(t1), eps)
    both_sides = (
        (d2.max(axis=1) > eps)
        & (d2.min(axis=1) < -eps)
        & (d1.max(axis=1) > eps)
        & (d1.min(axis=1) < -eps)
    )
    hit = np.zeros(len(t1), dtype=bool)
    if not both_sides.any():
        return hit
    k = np.flatnonzero(both_sides)
    line = np.cross(n1[k], n2[k])
    lo1, hi1 = _cut_interval(t1[k], d1[k], line, tol[k])
    lo2, hi2 = _cut_interval(t2[k], d2[k], line, tol[k])
    hit[k] = np.minimum(hi1, hi2) - np.maximum(lo1, lo2) > eps
    return hit


def _candidate_pairs(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Pairs of triangles whose bounding boxes share a cell of a uniform grid."""
    n = len(lo)
    size = np.median((hi - lo).max(axis=1))
    span = float(np.ptp(np.concatenate([lo, hi]), axis=0).max())
    cell = max(2 * size, span / 1000, 1e-9)
    first = np.floor((lo - lo.min(axis=0)) / cell).astype(np.int64)
    last = np.floor((hi - lo.min(axis=0)) / cell).astype(np.int64)
    extent = last - first + 1
    # Very long triangles are rare: cap the cells each one is put in, and let the box test
    # below drop the extra pairs.
    extent = np.minimum(extent, 64)
    count = extent.prod(axis=1)
    owner = np.repeat(np.arange(n), count)
    local = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    ex = extent[owner]
    ix = first[owner, 0] + local % ex[:, 0]
    iy = first[owner, 1] + (local // ex[:, 0]) % ex[:, 1]
    iz = first[owner, 2] + local // (ex[:, 0] * ex[:, 1])
    dims = last.max(axis=0) + 2
    key = (ix * dims[1] + iy) * dims[2] + iz
    order = np.argsort(key, kind="stable")
    key, owner = key[order], owner[order]
    _, starts, sizes = np.unique(key, return_index=True, return_counts=True)
    found = []
    for k in np.unique(sizes[sizes > 1]):
        groups = starts[sizes == k]
        i, j = np.triu_indices(int(k), k=1)
        a = owner[groups[:, None] + i[None, :]].ravel()
        b = owner[groups[:, None] + j[None, :]].ravel()
        found.append(np.column_stack([np.minimum(a, b), np.maximum(a, b)]))
    if not found:
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.concatenate(found)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    keys = np.sort(pairs[:, 0] * n + pairs[:, 1])
    return keys[np.concatenate([[True], np.diff(keys) != 0])]


def intersecting_pairs(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(P, 2) pairs of triangles that cross each other (sharing no vertex)."""
    faces = np.asarray(faces, dtype=np.int64)
    n = len(faces)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    tri = vertices[faces]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    eps = _CROSS_EPS * max(float(np.ptp(vertices, axis=0).max()), 1.0)
    keys = _candidate_pairs(lo, hi)
    found = []
    for start in range(0, len(keys), _PAIR_CHUNK):
        chunk = keys[start : start + _PAIR_CHUNK]
        a, b = chunk // n, chunk % n
        keep = np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
        a, b = a[keep], b[keep]
        shared = (faces[a][:, :, None] == faces[b][:, None, :]).any(axis=(1, 2))
        a, b = a[~shared], b[~shared]
        hit = _triangles_cross(tri[a], tri[b], eps)
        found.append(np.column_stack([a[hit], b[hit]]))
    return np.concatenate(found) if found else np.zeros((0, 2), dtype=np.int64)


def face_heights(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Smallest height of each triangle (mm): twice the area over the longest edge."""
    tri = vertices[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    longest = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    return np.divide(area2, longest, out=np.zeros_like(area2), where=longest > 0)


def repeated_faces(faces: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Triangles that repeat another one with the same three vertices.

    Returns a mask of the triangles to keep, the number of extra copies with the same
    orientation, and the number of triangles that cancel out in pairs with an identical
    triangle of opposite orientation (a zero-thickness membrane).
    """
    n = len(faces)
    keep = np.ones(n, dtype=bool)
    if n == 0:
        return keep, 0, 0
    ordered = np.sort(faces, axis=1)
    # Orientation relative to the sorted order (even or odd permutation).
    rolls = [np.roll(faces, -k, axis=1) for k in range(3)]
    even = np.any([np.all(r == ordered, axis=1) for r in rolls], axis=0)
    _, groups, counts = np.unique(ordered, axis=0, return_inverse=True, return_counts=True)
    groups = groups.ravel()
    duplicates = cancelled = 0
    for group in np.flatnonzero(counts > 1):
        members = np.flatnonzero(groups == group)
        plus, minus = members[even[members]], members[~even[members]]
        keep[members] = False
        if len(plus) > len(minus):
            keep[plus[0]] = True
        elif len(minus) > len(plus):
            keep[minus[0]] = True
        cancelled += 2 * min(len(plus), len(minus))
        duplicates += abs(len(plus) - len(minus)) - (len(plus) != len(minus))
    return keep, duplicates, cancelled


@dataclass(frozen=True)
class MeshReport:
    """What is wrong with a mesh. Counts refer to the mesh after merging coincident vertices."""

    vertices: int
    faces: int
    #: Coincident copies merged into one vertex (normal in STL files, not a defect).
    merged_vertices: int
    #: Triangles with a repeated vertex or thinner than DEGENERATE_HEIGHT.
    degenerate_faces: int
    #: Extra copies of a triangle with the same orientation.
    duplicate_faces: int
    #: Triangles that cancel out with an identical one of opposite orientation.
    cancelling_faces: int
    unused_vertices: int
    #: Edges with a single triangle: the surface is open (holes).
    boundary_edges: int
    #: Edges with more than two triangles: sheets of surface meeting along an edge.
    non_manifold_edges: int
    #: Vertices where separate sheets of surface touch at a point only.
    non_manifold_vertices: int
    #: Edges whose two triangles disagree on orientation.
    inconsistent_edges: int
    bodies: int
    open_bodies: int
    #: Closed, outermost bodies whose normals point inwards (inside out).
    inverted_bodies: int
    #: Pairs of crossing triangles in the same body.
    self_intersections: int
    #: Pairs of bodies that cross each other.
    overlapping_bodies: int
    area: float
    #: Enclosed volume (mm^3); None when the surface is not closed.
    volume: float | None

    @property
    def closed(self) -> bool:
        return (
            self.boundary_edges == 0
            and self.non_manifold_edges == 0
            and self.non_manifold_vertices == 0
            and self.faces > 0
        )

    @property
    def is_solid(self) -> bool:
        """Closed, oriented, clean and without crossings: ready for tetrahedra."""
        return self.closed and not any(
            (
                self.degenerate_faces,
                self.duplicate_faces,
                self.cancelling_faces,
                self.inconsistent_edges,
                self.inverted_bodies,
                self.self_intersections,
                self.overlapping_bodies,
            )
        )

    def problems(self) -> list[str]:
        """One line per defect, empty for a valid solid."""
        if self.faces == 0:
            return ["the mesh has no triangles"]
        checks = [
            (self.boundary_edges, "edges with a single triangle (the surface is open)"),
            (self.non_manifold_edges, "edges shared by more than two triangles"),
            (self.non_manifold_vertices, "vertices where separate surfaces touch"),
            (self.inconsistent_edges, "edges whose triangles disagree on orientation"),
            (self.inverted_bodies, "bodies inside out (normals pointing inwards)"),
            (self.self_intersections, "pairs of crossing triangles"),
            (self.overlapping_bodies, "pairs of bodies crossing each other"),
            (self.degenerate_faces, "degenerate triangles (no area)"),
            (self.duplicate_faces, "repeated triangles"),
            (self.cancelling_faces, "triangles cancelling out in pairs (zero-thickness walls)"),
        ]
        return [f"{count} {text}" for count, text in checks if count]


def body_containment(
    vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray, closed: np.ndarray
) -> np.ndarray:
    """(B, B) True where body i lies inside closed body j (i != j)."""
    n = len(closed)
    inside = np.zeros((n, n), dtype=bool)
    if n < 2 or not closed.any():
        return inside
    # A few points per body: the centroids of its largest triangles. A body is inside
    # another only if all of them are, so bodies that merely touch do not count.
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    points, owner = [], []
    for body in range(n):
        members = np.flatnonzero(labels == body)
        largest = members[np.argsort(area[members])[::-1][:_CONTAINMENT_POINTS]]
        points.append(tri[largest].mean(axis=1))
        owner.append(np.full(len(largest), body))
    owner = np.concatenate(owner)
    winding = np.abs(winding_numbers(np.concatenate(points), vertices, faces, labels)) > 0.5
    for body in range(n):
        inside[body] = winding[owner == body].all(axis=0) & closed
    np.fill_diagonal(inside, False)
    return inside


def check_mesh(
    mesh: trimesh.Trimesh, tolerance: float = MERGE_TOLERANCE, *, merge: bool = True
) -> MeshReport:
    """Diagnose ``mesh`` without changing it.

    ``merge=False`` trusts the mesh's own vertex sharing instead of merging coincident
    vertices: two bodies that touch along an edge then count as separate closed surfaces.
    """
    if merge:
        vertices, faces, merged = merge_vertices(mesh.vertices, mesh.faces, tolerance)
    else:
        vertices = np.asarray(mesh.vertices, dtype=float)
        faces, merged = np.asarray(mesh.faces, dtype=np.int64), 0
    if len(faces) == 0:
        return MeshReport(len(vertices), 0, merged, *([0] * 13), area=0.0, volume=None)
    index_degenerate = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    )
    degenerate = index_degenerate | (face_heights(vertices, faces) < DEGENERATE_HEIGHT)
    _, duplicates, cancelling = repeated_faces(faces)
    unused = len(vertices) - len(np.unique(faces))

    topo = Topology(faces)
    counts = topo.edge_counts
    boundary_edge = counts == 1
    non_manifold_edge = counts > 2
    # Vertices with more than one fan, not counting those on a non-manifold edge.
    fans = topo.corner_fans().ravel()
    corner_vertex = faces.ravel()
    fan_vertex = np.unique(np.column_stack([fans, corner_vertex]), axis=0)[:, 1]
    multi_fan = np.flatnonzero(np.bincount(fan_vertex, minlength=len(vertices)) > 1)
    on_bad_edge = np.unique(topo.edges[non_manifold_edge])
    pinched = np.setdiff1d(multi_fan, on_bad_edge)

    bodies = topo.bodies
    n_bodies = int(bodies.max()) + 1
    edge_body = np.zeros(len(topo.edges), dtype=np.int64)
    edge_body[topo.face_edges.ravel()] = np.repeat(bodies, 3)
    open_body = np.zeros(n_bodies, dtype=bool)
    open_body[edge_body[boundary_edge | non_manifold_edge]] = True
    open_body[bodies[np.isin(faces, pinched).any(axis=1)]] = True
    inconsistent_body = np.zeros(n_bodies, dtype=bool)
    inconsistent_body[bodies[topo.manifold_pairs[topo.inconsistent, 0]]] = True

    pairs = intersecting_pairs(vertices, faces[~index_degenerate])
    pairs = np.flatnonzero(~index_degenerate)[pairs]
    pair_bodies = bodies[pairs]
    same = pair_bodies[:, 0] == pair_bodies[:, 1]
    crossing_bodies = np.unique(np.sort(pair_bodies[~same], axis=1), axis=0)

    volumes = signed_volumes(vertices, faces, bodies)
    closed = ~open_body
    inside = body_containment(vertices, faces, bodies, closed & ~inconsistent_body)
    crossing = np.zeros((n_bodies, n_bodies), dtype=bool)
    crossing[crossing_bodies[:, 0], crossing_bodies[:, 1]] = True
    crossing |= crossing.T
    outermost = ~(inside & ~crossing).any(axis=1)
    inverted = closed & ~inconsistent_body & outermost & (volumes < 0)

    is_closed = not (boundary_edge.any() or non_manifold_edge.any() or len(pinched))
    tri = vertices[faces]
    area = float(
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    )
    return MeshReport(
        vertices=len(vertices),
        faces=len(faces),
        merged_vertices=merged,
        degenerate_faces=int(degenerate.sum()),
        duplicate_faces=duplicates,
        cancelling_faces=cancelling,
        unused_vertices=unused,
        boundary_edges=int(boundary_edge.sum()),
        non_manifold_edges=int(non_manifold_edge.sum()),
        non_manifold_vertices=len(pinched),
        inconsistent_edges=int(topo.inconsistent.sum()),
        bodies=n_bodies,
        open_bodies=int(open_body.sum()),
        inverted_bodies=int(inverted.sum()),
        self_intersections=int(same.sum()),
        overlapping_bodies=len(crossing_bodies),
        area=area / 2,
        volume=float(volumes.sum()) if is_closed else None,
    )

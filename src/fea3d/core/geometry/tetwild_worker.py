"""Run fTetWild in its own process.

fTetWild is native code that can crash (a segmentation fault was seen in its edge
swapping, 18 Nov 2026). :func:`run` starts ``python -m fea3d.core.geometry.tetwild_worker
IN OUT`` so that such a crash only ends that process: the caller gets a
:class:`TetWildError` and the app keeps running. fTetWild is also not deterministic: the
result differs slightly from run to run.

IN is an .npz with ``vertices``, ``faces``, ``epsilon`` (relative to the bounding-box
diagonal), ``edge_length`` (mm; 0 for fTetWild's default), ``optimize`` and ``mode``
("tets" or "surface"); OUT gets ``nodes`` and either ``tets`` or the boundary ``faces``.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


class TetWildError(RuntimeError):
    """fTetWild failed or crashed."""


def orient_tets(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Tetrahedra reordered so that every one has a positive volume."""
    a, b, c, d = (nodes[tets[:, k]] for k in range(4))
    negative = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets = np.array(tets, dtype=np.int64)
    tets[negative] = tets[negative][:, [0, 2, 1, 3]]
    return tets


def tet_boundary(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Outward triangles on the boundary of a tetrahedral mesh."""
    tets = orient_tets(nodes, tets)
    faces = np.concatenate(
        [tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]]
    )
    _, index, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    return faces[np.sort(index[counts == 1])]


def _tetrahedralize(data) -> dict[str, np.ndarray]:
    import pytetwild

    edge_length = float(data["edge_length"])
    nodes, tets = pytetwild.tetrahedralize(
        data["vertices"],
        data["faces"].astype(np.int32),
        epsilon=float(data["epsilon"]),
        edge_length_abs=edge_length if edge_length > 0 else None,
        optimize=bool(data["optimize"]),
        quiet=True,
    )
    nodes = np.asarray(nodes, dtype=float)
    tets = orient_tets(nodes, np.asarray(tets, dtype=np.int64).reshape(-1, 4))
    if str(data["mode"]) == "surface":
        faces = tet_boundary(nodes, tets) if len(tets) else np.zeros((0, 3), dtype=np.int64)
        return {"nodes": nodes, "faces": faces}
    return {"nodes": nodes, "tets": tets}


def run(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    mode: str = "tets",
    epsilon: float = 1e-3,
    edge_length: float | None = None,
    optimize: bool = True,
) -> dict[str, np.ndarray]:
    """fTetWild in a separate process; raises :class:`TetWildError` if it fails."""
    if mode not in ("tets", "surface"):
        raise ValueError(f"unknown mode {mode!r}")
    with tempfile.TemporaryDirectory(prefix="fea3d-tetwild-") as folder:
        source, target = Path(folder, "in.npz"), Path(folder, "out.npz")
        np.savez(
            source,
            vertices=np.asarray(vertices, dtype=float),
            faces=np.asarray(faces, dtype=np.int64),
            epsilon=epsilon,
            edge_length=edge_length or 0.0,
            optimize=optimize,
            mode=mode,
        )
        done = subprocess.run(
            [sys.executable, "-m", "fea3d.core.geometry.tetwild_worker", source, target],
            capture_output=True,
            text=True,
            check=False,
            # fTetWild writes a debug file (__tracked_surface.stl) in the working folder.
            cwd=folder,
        )
        if done.returncode < 0:
            raise TetWildError(f"fTetWild crashed (signal {-done.returncode})")
        if done.returncode != 0 or not target.exists():
            last = done.stderr.strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
            raise TetWildError(last[0])
        with np.load(target) as data:
            return {key: data[key] for key in data.files}


def main(argv: list[str]) -> int:
    source, target = argv
    with np.load(source) as data:
        result = _tetrahedralize(data)
    np.savez(target, **result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

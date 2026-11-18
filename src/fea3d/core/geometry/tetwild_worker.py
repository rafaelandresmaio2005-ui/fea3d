"""Run fTetWild in its own process: ``python -m fea3d.core.geometry.tetwild_worker IN OUT``.

fTetWild is native code that can crash (a segmentation fault was seen once, in its edge
swapping). Running it here keeps such a crash from taking the app down: the caller only
sees a failed process. IN is an .npz with ``vertices``, ``faces`` and ``epsilon``; OUT
gets ``nodes`` and the boundary ``faces`` of the tetrahedra.
"""

import sys

import numpy as np


def tet_boundary(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Outward triangles on the boundary of a tetrahedral mesh."""
    a, b, c, d = (nodes[tets[:, k]] for k in range(4))
    negative = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets = tets.copy()
    tets[negative] = tets[negative][:, [0, 2, 1, 3]]
    faces = np.concatenate(
        [tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]]
    )
    _, index, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    return faces[np.sort(index[counts == 1])]


def surface(vertices: np.ndarray, faces: np.ndarray, epsilon: float):
    import pytetwild

    nodes, tets = pytetwild.tetrahedralize(
        vertices, faces.astype(np.int32), epsilon=epsilon, optimize=False, quiet=True
    )
    nodes = np.asarray(nodes, dtype=float)
    if len(tets) == 0:
        return nodes, np.zeros((0, 3), dtype=np.int64)
    return nodes, tet_boundary(nodes, np.asarray(tets, dtype=np.int64))


def main(argv: list[str]) -> int:
    source, target = argv
    with np.load(source) as data:
        nodes, faces = surface(data["vertices"], data["faces"], float(data["epsilon"]))
    np.savez(target, nodes=nodes, faces=faces)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

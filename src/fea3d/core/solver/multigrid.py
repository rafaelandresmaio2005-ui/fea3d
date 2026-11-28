"""A multigrid V-cycle that runs on every core, on a hierarchy built by pyamg (pedido 25).

pyamg builds a good smoothed-aggregation hierarchy for elasticity, but its cycle runs on
one core, and in the N2 solver it was ~90 % of the time. Here the same levels (matrices
A, prolongations P and their transposes, in single precision and 3 x 3 or 3 x 6 blocks)
are applied by parallel block kernels, with a Chebyshev smoother on the block-Jacobi
scaled matrix: it needs only products by A, which parallelise, unlike Gauss-Seidel.
The coarsest level is solved directly.
"""

from dataclasses import dataclass

import numba
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

#: Chebyshev smoothing: polynomial degree, and the part of the spectrum it damps (the
#: upper ``1 - CHEBYSHEV_LOWER`` of [0, lambda_max] of D^-1 A).
CHEBYSHEV_DEGREE = 2
CHEBYSHEV_LOWER = 1 / 30


@numba.njit(parallel=True, cache=True)
def bsr_matvec(indptr, indices, data, x, y):  # pragma: no cover - compiled
    """y = A x for a BSR matrix with blocks of any shape (r, c)."""
    r, c = data.shape[1], data.shape[2]
    for row in numba.prange(indptr.shape[0] - 1):
        for i in range(r):
            y[r * row + i] = 0.0
        for p in range(indptr[row], indptr[row + 1]):
            col = c * indices[p]
            for i in range(r):
                s = 0.0
                for j in range(c):
                    s += data[p, i, j] * x[col + j]
                y[r * row + i] += s


@numba.njit(parallel=True, cache=True)
def _block_scale(inverse, x, y):  # pragma: no cover - compiled
    """y = D^-1 x, D the 3 x 3 diagonal blocks (``inverse`` holds their inverses)."""
    for row in numba.prange(inverse.shape[0]):
        for i in range(3):
            s = 0.0
            for j in range(3):
                s += inverse[row, i, j] * x[3 * row + j]
            y[3 * row + i] = s


def _diagonal_inverse(A: sp.bsr_matrix) -> np.ndarray:
    n = A.shape[0] // 3
    blocks = np.zeros((n, 3, 3), dtype=np.float64)
    rows = np.repeat(np.arange(n), np.diff(A.indptr))
    diagonal = rows == A.indices
    blocks[rows[diagonal]] = A.data[diagonal]
    missing = np.abs(blocks).sum(axis=(1, 2)) == 0
    blocks[missing] = np.eye(3)
    return np.linalg.inv(blocks).astype(A.dtype)


@dataclass
class _Level:
    A: sp.bsr_matrix
    P: sp.bsr_matrix | None
    R: sp.bsr_matrix | None
    inverse: np.ndarray  # (n, 3, 3) inverse diagonal blocks of A
    lambda_max: float


def _as_bsr(M, blocksize) -> sp.bsr_matrix:
    M = M.tobsr(blocksize=blocksize) if not sp.isspmatrix_bsr(M) or M.blocksize != blocksize else M
    M.sort_indices()
    return M


def _matvec(M: sp.bsr_matrix, x: np.ndarray) -> np.ndarray:
    y = np.empty(M.shape[0], dtype=x.dtype)
    bsr_matvec(M.indptr, M.indices, M.data, x, y)
    return y


class ParallelVCycle:
    """One V-cycle of a pyamg hierarchy as a preconditioner, on all cores."""

    def __init__(self, hierarchy, dtype=np.float32):
        self.dtype = dtype
        self.levels: list[_Level] = []
        for k, level in enumerate(hierarchy.levels):
            last = k == len(hierarchy.levels) - 1
            A = level.A
            if last:
                self.coarse = la.cho_factor(A.toarray().astype(np.float64))
                self.coarse_n = A.shape[0]
                break
            A = _as_bsr(A.astype(dtype), (3, 3))
            P = level.P.astype(dtype)
            if not sp.isspmatrix_bsr(P):
                P = P.tobsr()
            P.sort_indices()
            R = P.T.tobsr(blocksize=(P.blocksize[1], P.blocksize[0]))
            R.sort_indices()
            inverse = _diagonal_inverse(A)
            self.levels.append(_Level(A, P, R, inverse, self._lambda_max(A, inverse)))

    def _lambda_max(self, A, inverse, steps: int = 15) -> float:
        """Largest eigenvalue of D^-1 A by power iteration (with a safety margin)."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal(A.shape[0]).astype(self.dtype)
        y = np.empty_like(x)
        estimate = 1.0
        for _ in range(steps):
            _block_scale(inverse, _matvec(A, x), y)
            estimate = float(np.linalg.norm(y) / max(np.linalg.norm(x), 1e-30))
            x = y / max(np.linalg.norm(y), 1e-30)
        return 1.1 * estimate

    def _smooth(self, level: _Level, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Chebyshev iteration on D^-1 A x = D^-1 b, starting from x."""
        upper = level.lambda_max
        lower = CHEBYSHEV_LOWER * upper
        theta, delta = (upper + lower) / 2, (upper - lower) / 2
        sigma = theta / delta
        rho = 1 / sigma
        z = np.empty_like(b)
        r = b - _matvec(level.A, x)
        _block_scale(level.inverse, r, z)
        d = z / theta
        for _ in range(CHEBYSHEV_DEGREE):
            x = x + d
            r = r - _matvec(level.A, d)
            _block_scale(level.inverse, r, z)
            rho_new = 1 / (2 * sigma - rho)
            d = rho_new * rho * d + (2 * rho_new / delta) * z
            rho = rho_new
        return x

    def _cycle(self, k: int, b: np.ndarray) -> np.ndarray:
        if k == len(self.levels):
            return la.cho_solve(self.coarse, b.astype(np.float64)).astype(self.dtype)
        level = self.levels[k]
        x = self._smooth(level, np.zeros_like(b), b)
        residual = b - _matvec(level.A, x)
        x = x + _matvec(level.P, self._cycle(k + 1, _matvec(level.R, residual)))
        return self._smooth(level, x, b)

    def __call__(self, r: np.ndarray) -> np.ndarray:
        return self._cycle(0, r.astype(self.dtype)).astype(np.float64)

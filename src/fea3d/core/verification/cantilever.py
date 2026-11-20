"""Prototype 1: orthotropic cantilever beam in scikit-fem against the analytical solution.

A straight beam along X, clamped at x = 0, carries a tip force P in -Z spread
uniformly over its free end. The material axes are aligned with the beam, as for
a part printed flat with the beads along it: 1 = X (along the bead), 2 = Y, 3 = Z
(layer stacking). Bending in the X-Z plane then depends on E1 and G13.

Analytical reference (Timoshenko beam, rectangular section, shear factor 5/6)::

    tip deflection = P L^3 / (3 E1 I) + P L / (k G13 A),   I = b h^3 / 12,  A = b h

The finite element model is a 3D solid of tetrahedra. Its clamp also stops the
Poisson contraction at the wall, which the beam theory ignores, so even very
fine meshes stay a little stiffer than the formula; that difference shrinks as
the beam gets more slender.

Run ``python -m fea3d.core.verification.cantilever`` to print a convergence table.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
from skfem import (
    Basis,
    BilinearForm,
    ElementTetP1,
    ElementTetP2,
    ElementVector,
    FacetBasis,
    Functional,
    LinearForm,
    MeshTet,
    condense,
    solve,
)
from skfem.helpers import sym_grad

from fea3d.core.materials.elasticity import stiffness_matrix
from fea3d.core.schemas import OrthotropicElasticity

SHEAR_FACTOR = 5 / 6  # rectangular section
_ELEMENTS = {1: ElementTetP1, 2: ElementTetP2}


@dataclass(frozen=True)
class CantileverCase:
    """Beam geometry (mm), tip force (N) and elastic constants (MPa)."""

    elasticity: OrthotropicElasticity
    length: float = 100.0
    width: float = 10.0
    height: float = 10.0
    tip_force: float = 100.0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def second_moment(self) -> float:
        return self.width * self.height**3 / 12


@dataclass(frozen=True)
class ConvergencePoint:
    divisions: int  # elements across the height
    order: int  # 1 = linear, 2 = quadratic tetrahedra
    dofs: int
    tip_deflection: float  # mm, positive downwards
    relative_error: float  # against the analytical tip deflection


def analytical_tip_deflection(case: CantileverCase) -> float:
    """Timoshenko tip deflection (mm, positive in the direction of the force)."""
    el = case.elasticity
    bending = case.tip_force * case.length**3 / (3 * el.E1 * case.second_moment)
    shear = case.tip_force * case.length / (SHEAR_FACTOR * el.G13 * case.area)
    return bending + shear


def _voigt(strain):
    return (
        strain[0, 0],
        strain[1, 1],
        strain[2, 2],
        2 * strain[1, 2],
        2 * strain[0, 2],
        2 * strain[0, 1],
    )


def _stiffness_form(stiffness: np.ndarray) -> BilinearForm:
    pairs = [(i, j, stiffness[i, j]) for i in range(6) for j in range(6) if stiffness[i, j]]

    @BilinearForm
    def form(u, v, _):
        eu, ev = _voigt(sym_grad(u)), _voigt(sym_grad(v))
        return sum(c * eu[j] * ev[i] for i, j, c in pairs)

    return form


def _mesh(case: CantileverCase, divisions: int) -> MeshTet:
    size = case.height / divisions
    counts = [max(1, ceil(d / size - 1e-9)) for d in (case.length, case.width, case.height)]
    axes = [
        np.linspace(0, d, n + 1)
        for d, n in zip((case.length, case.width, case.height), counts, strict=True)
    ]
    return MeshTet.init_tensor(*axes)


def fe_tip_deflection(case: CantileverCase, divisions: int, order: int = 2) -> ConvergencePoint:
    """Solve the 3D beam; the tip deflection is the mean vertical displacement of the end."""
    if order not in _ELEMENTS:
        raise ValueError(f"order must be 1 or 2, got {order}")
    if divisions < 1:
        raise ValueError(f"divisions must be at least 1, got {divisions}")

    mesh = _mesh(case, divisions)
    element = ElementVector(_ELEMENTS[order]())
    basis = Basis(mesh, element)
    tol = 1e-6 * case.length
    end = FacetBasis(
        mesh, element, facets=mesh.facets_satisfying(lambda x: x[0] > case.length - tol)
    )

    traction = case.tip_force / case.area

    @LinearForm
    def load(v, _):
        return -traction * v[2]

    @Functional
    def vertical_displacement(w):
        return w.u[2]

    stiffness = _stiffness_form(stiffness_matrix(case.elasticity)).assemble(basis)
    force = load.assemble(end)
    clamped = basis.get_dofs(lambda x: x[0] < tol)
    displacement = solve(*condense(stiffness, force, D=clamped))

    mean_uz = vertical_displacement.assemble(end, u=end.interpolate(displacement)) / case.area
    deflection = -mean_uz
    exact = analytical_tip_deflection(case)
    return ConvergencePoint(
        divisions=divisions,
        order=order,
        dofs=basis.N,
        tip_deflection=deflection,
        relative_error=abs(deflection - exact) / exact,
    )


def static_solver_tip_deflection(case: CantileverCase, divisions: int, order: int = 2) -> float:
    """The same beam solved by the general static solver (pedido 13), with one stiffness
    per element, a fixed support and a force spread over the free end."""
    from fea3d.core.solver.static import Boundary, solve_static

    mesh = _mesh(case, divisions)
    facets = mesh.boundary_facets()
    x = mesh.p[0, mesh.facets[:, facets]].mean(axis=0)
    tol = 1e-6 * case.length
    clamped, end = facets[x < tol], facets[x > case.length - tol]
    stiffness = np.broadcast_to(stiffness_matrix(case.elasticity), (mesh.nelements, 6, 6))
    result = solve_static(
        mesh,
        stiffness,
        [Boundary("fixed", clamped), Boundary("force", end, np.array([0, 0, -case.tip_force]))],
        order,
    )
    element = ElementVector(_ELEMENTS[order]())
    end_basis = FacetBasis(mesh, element, facets=end)

    @Functional
    def vertical_displacement(w):
        return w.u[2]

    uz = vertical_displacement.assemble(end_basis, u=end_basis.interpolate(result.displacement))
    return -uz / case.area


def convergence_study(
    case: CantileverCase, divisions: tuple[int, ...] = (1, 2, 3, 4), order: int = 2
) -> list[ConvergencePoint]:
    return [fe_tip_deflection(case, n, order) for n in divisions]


# Illustrative PLA constants (MPa), not calibrated; the same as the example project.
EXAMPLE_PLA = OrthotropicElasticity(
    E1=3200, E2=2900, E3=2600, G12=1100, G13=1000, G23=950, nu12=0.33, nu13=0.32, nu23=0.35
)


def main() -> None:
    case = CantileverCase(EXAMPLE_PLA)
    exact = analytical_tip_deflection(case)
    size = f"{case.length:g} x {case.width:g} x {case.height:g} mm"
    print(f"Cantilever {size}, P = {case.tip_force:g} N")
    print(f"Analytical (Timoshenko) tip deflection: {exact:.5f} mm\n")
    header = f"{'order':>5} {'div.':>5} {'dofs':>8} {'deflection mm':>14} {'error %':>9}"
    print(header + f" {'solver 13 mm':>13} {'difference':>11}")
    for order, divisions in ((1, (1, 2, 4, 8)), (2, (1, 2, 3, 4))):
        for p in convergence_study(case, divisions, order):
            general = static_solver_tip_deflection(case, p.divisions, order)
            difference = abs(general - p.tip_deflection) / p.tip_deflection
            print(
                f"{p.order:>5} {p.divisions:>5} {p.dofs:>8} "
                f"{p.tip_deflection:>14.5f} {100 * p.relative_error:>9.3f} "
                f"{general:>13.5f} {difference:>11.1e}"
            )


if __name__ == "__main__":
    main()

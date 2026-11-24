"""``python -m fea3d.core.verification``: every verification case against its solution."""

from fea3d.core.verification.calculix import calculix_program
from fea3d.core.verification.cantilever import (
    EXAMPLE_PLA,
    CantileverCase,
    analytical_tip_deflection,
    static_solver_tip_deflection,
)
from fea3d.core.verification.cases import Comparison, plate_with_hole, thick_cylinder
from fea3d.core.verification.n2_beam import compare as n2_against_n1


def main() -> None:
    case = CantileverCase(EXAMPLE_PLA)
    comparisons = [
        Comparison(
            "orthotropic cantilever",
            "tip deflection (mm)",
            static_solver_tip_deflection(case, 4),
            analytical_tip_deflection(case),
        ),
        plate_with_hole(),
        *thick_cylinder(),
        *(
            Comparison("N2 bar against N1", f"tip, {row.load} (mm)", row.n2, row.n1)
            for row in n2_against_n1()
        ),
    ]
    print(f"{'case':24s} {'quantity':34s} {'computed':>11s} {'expected':>11s} {'error':>7s}")
    for c in comparisons:
        print(f"{c.case:24s} {c.quantity:34s} {c.computed:11.5g} {c.expected:11.5g} {c.error:7.2%}")
    print(
        "\nThe cantilever's 0.9 % is the 3D clamp, not the solver (pedido 03); the plate is "
        "compared with Heywood's fit (about 1 %)."
    )
    program = calculix_program()
    print(f"CalculiX: {program or 'not installed (put ccx on the PATH or set FEA3D_CCX to it)'}")


if __name__ == "__main__":
    main()

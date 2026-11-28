"""The report of an analysis (pedido 29): a PDF, the maps as PNG and the fields as VTK.

:func:`render_maps` draws the result maps off screen (pyvista) as PNG: safety factor,
displacement and sigma33 (the stress that opens layers), from an isometric view.
:func:`write_report` fills the HTML template (jinja2) with the inputs, the results, the
critical points, the maps and the hypotheses, and prints it to PDF with WeasyPrint.
:func:`export_vtk` writes the fields for ParaView, as .vtu or legacy .vtk.

``fea3d-report results-folder [-o report.pdf]`` does it from the command line.
"""

import argparse
import datetime as dt
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

TEMPLATES = Path(__file__).parent / "templates"
#: Map name -> (field in fields.vtu, colour map, on points, unit).
MAPS = {
    "safety_factor": ("safety_factor", "RdYlGn", False, ""),
    "displacement": ("displacement_magnitude", "turbo", True, "mm"),
    "s33": ("s33", "coolwarm", False, "MPa"),
}
SAFETY_SCALE_MAX = 5.0

TEXTS = {
    "en": {
        "title": "Analysis report",
        "inputs": "Inputs",
        "project": "Project",
        "part": "Part",
        "material": "Material",
        "calibrated": "calibrated",
        "not_calibrated": "not calibrated: indicative values",
        "slicer": "Print settings",
        "mesh": "Mesh",
        "elements": "elements",
        "order": "order",
        "load_cases": "Load cases",
        "item": "Item",
        "kind": "Kind",
        "value": "Value",
        "faces": "Faces",
        "results": "Results",
        "governing": "Governing load case",
        "safety_factor": "Safety factor",
        "range": "range",
        "displacement": "Largest displacement",
        "von_mises": "Largest von Mises stress",
        "mass": "Mass",
        "all_cases": "All load cases",
        "critical": "Critical points",
        "position": "Position (mm)",
        "region": "Region",
        "mode": "Mode",
        "maps": "Maps",
        "notes": "Notes",
        "hypotheses": "Hypotheses",
        "map_titles": {
            "safety_factor": "Safety factor (Tsai-Wu)",
            "displacement": "Displacement",
            "s33": "σ33 between layers",
        },
        "hypothesis_list": (
            "Linear elastic, small displacements; static loads.",
            "Orthotropic bead material (along the bead, across it, Z); walls and solid "
            "top/bottom follow the beads, the infill is homogenised from a periodic cell (RVE).",
            "Regions (walls, top/bottom, infill) rebuilt from the slicer settings (N1), not "
            "from the G-code.",
            "Failure by the Tsai-Wu criterion in the bead axes; the bond between layers scales "
            "the strength in Z.",
            "Materials not calibrated give the safety factor as a range of ±30 %.",
            "Bolts: the hole wall moves as a rigid body (RBE2); the preload presses on the "
            "faces around the hole ends out to the washer diameter.",
        ),
    },
    "pt": {
        "title": "Relatório de análise",
        "inputs": "Entradas",
        "project": "Projeto",
        "part": "Peça",
        "material": "Material",
        "calibrated": "calibrado",
        "not_calibrated": "não calibrado: valores indicativos",
        "slicer": "Definições de impressão",
        "mesh": "Malha",
        "elements": "elementos",
        "order": "ordem",
        "load_cases": "Casos de carga",
        "item": "Item",
        "kind": "Tipo",
        "value": "Valor",
        "faces": "Faces",
        "results": "Resultados",
        "governing": "Caso de carga que governa",
        "safety_factor": "Coeficiente de segurança",
        "range": "intervalo",
        "displacement": "Maior deslocamento",
        "von_mises": "Maior tensão de von Mises",
        "mass": "Massa",
        "all_cases": "Todos os casos de carga",
        "critical": "Pontos críticos",
        "position": "Posição (mm)",
        "region": "Região",
        "mode": "Modo",
        "maps": "Mapas",
        "notes": "Notas",
        "hypotheses": "Hipóteses",
        "map_titles": {
            "safety_factor": "Coeficiente de segurança (Tsai-Wu)",
            "displacement": "Deslocamento",
            "s33": "σ33 entre camadas",
        },
        "hypothesis_list": (
            "Elástico linear, pequenos deslocamentos; cargas estáticas.",
            "Material do cordão ortotrópico (ao longo do cordão, transversal, Z); paredes e "
            "topo/base maciços seguem os cordões, o enchimento é homogeneizado a partir de uma "
            "célula periódica (RVE).",
            "Regiões (paredes, topo/base, enchimento) reconstruídas a partir das definições do "
            "slicer (N1), não do G-code.",
            "Rotura pelo critério de Tsai-Wu nos eixos do cordão; a ligação entre camadas "
            "reduz a resistência em Z.",
            "Com materiais não calibrados, o coeficiente de segurança é dado num intervalo "
            "de ±30 %.",
            "Parafusos: a parede do furo move-se como corpo rígido (RBE2); a pré-carga aperta "
            "as faces à volta das pontas do furo até ao diâmetro da anilha.",
        ),
    },
}


def read_summary(folder: str | Path) -> dict:
    return yaml.safe_load((Path(folder) / "results.yaml").read_text("utf-8")) or {}


def render_maps(
    folder: str | Path, out: str | Path, size=(900, 700), language: str = "en"
) -> dict[str, Path]:
    """PNG of each map in ``MAPS`` that the fields have, into the folder ``out``."""
    import pyvista as pv

    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = read_summary(folder)
    grid = pv.read(folder / summary.get("fields_file", "fields.vtu"))
    written = {}
    titles = TEXTS.get(language, TEXTS["en"])["map_titles"]
    for name, (field, cmap, on_points, unit) in MAPS.items():
        title = titles[name] + (f" ({unit})" if unit else "")
        data = grid.point_data if on_points else grid.cell_data
        if field not in data:
            continue
        values = np.asarray(data[field])
        if name == "safety_factor":
            limits = (0.0, SAFETY_SCALE_MAX)
        elif name == "s33":
            top = float(np.abs(values).max()) or 1.0
            limits = (-top, top)
        else:
            limits = (float(values.min()), float(values.max()) or 1.0)
        plotter = pv.Plotter(off_screen=True, window_size=list(size))
        plotter.set_background("white")
        plotter.add_mesh(
            grid,
            scalars=field,
            preference="point" if on_points else "cell",
            cmap=cmap,
            clim=limits,
            scalar_bar_args={"title": title, "color": "black", "vertical": False},
        )
        plotter.view_isometric()
        plotter.add_axes(color="black")
        path = out / f"{name}.png"
        plotter.screenshot(str(path))
        plotter.close()
        written[name] = path
    return written


def export_vtk(folder: str | Path, destination: str | Path) -> Path:
    """The fields of the results as .vtu (XML) or .vtk (legacy), by the extension."""
    import pyvista as pv

    folder, destination = Path(folder), Path(destination)
    grid = pv.read(folder / read_summary(folder).get("fields_file", "fields.vtu"))
    grid.save(destination, binary=destination.suffix != ".vtk")
    return destination


def context(folder: str | Path, maps: dict[str, Path], language: str = "en") -> dict:
    """Everything the template shows, with its texts in ``language`` ("en" or "pt")."""
    texts = TEXTS.get(language, TEXTS["en"])
    summary = read_summary(folder)
    sf = summary.get("safety_factor")
    return {
        "date": dt.date.today().isoformat(),
        "summary": summary,
        "inputs": summary.get("inputs") or {},
        "safety_factor": sf,
        "cases": summary.get("cases") or [],
        "points": summary.get("critical_points") or [],
        "notes": summary.get("notes") or [],
        "maps": [
            {"name": name, "title": texts["map_titles"][name], "uri": path.resolve().as_uri()}
            for name, path in maps.items()
        ],
        "t": texts,
        "language": language,
    }


def write_report(
    folder: str | Path, pdf: str | Path, work: str | Path | None = None, language: str = "en"
) -> Path:
    """The PDF report of the results in ``folder``, in ``language`` ("en" or "pt")."""
    import tempfile

    import jinja2
    from weasyprint import HTML

    folder, pdf = Path(folder), Path(pdf)
    with tempfile.TemporaryDirectory() as temporary:
        images = Path(work) if work is not None else Path(temporary)
        maps = render_maps(folder, images, language=language)
        environment = jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES), autoescape=True)
        html = environment.get_template("report.html").render(**context(folder, maps, language))
        HTML(string=html, base_url=str(TEMPLATES)).write_pdf(pdf)
    return pdf


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-report", description="PDF report, PNG maps and VTK of an analysis."
    )
    parser.add_argument("folder", type=Path, help="results folder (with results.yaml)")
    parser.add_argument("-o", "--output", type=Path, help="PDF file (default: report.pdf there)")
    parser.add_argument("--png", type=Path, help="also save the maps as PNG in this folder")
    parser.add_argument("--vtk", type=Path, help="also save the fields (.vtu or .vtk)")
    parser.add_argument("--language", choices=sorted(TEXTS), default="pt")
    args = parser.parse_args(argv)
    if not (args.folder / "results.yaml").is_file():
        print(f"{args.folder} has no results.yaml", file=sys.stderr)
        return 2
    pdf = write_report(
        args.folder, args.output or args.folder / "report.pdf", args.png, args.language
    )
    print(pdf)
    if args.vtk:
        print(export_vtk(args.folder, args.vtk))
    return 0


if __name__ == "__main__":
    sys.exit(main())

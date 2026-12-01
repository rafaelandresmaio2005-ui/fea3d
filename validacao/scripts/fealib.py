"""Validation harness: parts -> Bambu Studio CLI -> FEA3D (N1/N2) -> probes.

Everything is in mm, N, MPa.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
BAMBU = "/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"
os.environ.setdefault("FEA3D_CACHE", str(ROOT / "cache"))

ISO_E, ISO_NU = 3000.0, 0.30
ISO_G = ISO_E / (2 * (1 + ISO_NU))
MATERIALS = ROOT / "perfis" / "materiais.yaml"


def write_materials() -> None:
    """An isotropic 'material' (to isolate the solver from the print anisotropy)."""
    iso = {
        "id": "iso",
        "name": "Isotropic reference (validation only)",
        "model_type": "linear_orthotropic",
        "density": "1.24 g/cm^3",
        "elasticity": {
            "E1": f"{ISO_E} MPa", "E2": f"{ISO_E} MPa", "E3": f"{ISO_E} MPa",
            "G12": f"{ISO_G} MPa", "G13": f"{ISO_G} MPa", "G23": f"{ISO_G} MPa",
            "nu12": ISO_NU, "nu13": ISO_NU, "nu23": ISO_NU,
        },
        "strength": {k: "50 MPa" for k in ("Xt", "Xc", "Yt", "Yc", "Zt", "Zc", "R", "S", "T")},
        "interlayer_bond_factor": 1.0,
    }
    MATERIALS.write_text(yaml.safe_dump({"materials": [iso]}, sort_keys=False))


# ---------------------------------------------------------------- geometry helpers


def save(mesh: trimesh.Trimesh, name: str) -> Path:
    path = ROOT / "pecas" / f"{name}.stl"
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh = mesh.copy()
    mesh.vertices[:, 2] -= mesh.bounds[0, 2]
    assert mesh.is_watertight, name
    mesh.export(path)
    return path


def box(x, y, z, center=(0, 0, 0)):
    m = trimesh.creation.box((x, y, z))
    m.apply_translation(np.array(center) + [0, 0, 0])
    return m


def boolean(op: str, *meshes):
    return getattr(trimesh.boolean, op)(list(meshes), engine="manifold")


def refine(mesh: trimesh.Trimesh, max_edge: float) -> trimesh.Trimesh:
    v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge)
    m = trimesh.Trimesh(v, f, process=True)
    return m


# ---------------------------------------------------------------- slicing

BASE_PROCESS = ROOT / "perfis" / "process.json"
NO_ARRANGE = {"P25_gancho"}


def slice_part(stl: Path, variant: str, overrides: dict | None = None) -> dict:
    """Slice ``stl`` with the P2S / 0.20 Standard / Generic PLA presets (+ overrides)."""
    name = f"{stl.stem}__{variant}"
    folder = ROOT / "fatiado" / name
    project = folder / f"{name}.gcode.3mf"
    info_file = folder / "slice.json"
    if project.exists() and info_file.exists():
        return json.loads(info_file.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    process = json.loads(BASE_PROCESS.read_text())
    process.update({k: str(v) for k, v in (overrides or {}).items()})
    process["name"] = process["print_settings_id"] = "0.20mm Standard @BBL P2S"
    (folder / "process.json").write_text(json.dumps(process, indent=1))
    t0 = time.time()
    arrange = "1"
    if stl.stem in NO_ARRANGE:  # Bambu's arrange turned this one: place it ourselves
        moved = folder / stl.name
        m = trimesh.load(stl)
        m.apply_translation([128 - m.bounds[:, 0].mean(), 128 - m.bounds[:, 1].mean(), 0])
        m.export(moved)
        stl, arrange = moved, "0"
    cmd = [
        BAMBU, "--slice", "0", "--arrange", arrange, "--orient", "0",
        "--load-settings", f"{ROOT / 'perfis/machine.json'};{folder / 'process.json'}",
        "--load-filaments", str(ROOT / "perfis/filament.json"),
        "--export-3mf", project.name, "--outputdir", str(folder), str(stl),
    ]  # fmt: skip
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    result = json.loads((folder / "result.json").read_text())
    if result.get("return_code") != 0 or not project.exists():
        raise RuntimeError(f"slice {name}: {result.get('error_string')} {run.stderr[-500:]}")
    plate = result["sliced_plates"][0]
    info = {
        "name": name,
        "project": str(project),
        "gcode": str(folder / "plate_1.gcode"),
        "overrides": overrides or {},
        "slicer_grams": sum(f["total_used_g"] for f in plate["filaments"]),
        "print_time_s": plate.get("main_predication"),
        "slice_seconds": time.time() - t0,
    }
    info_file.write_text(json.dumps(info, indent=1))
    return info


# ---------------------------------------------------------------- loads on the 3MF surface


def surface_of(project: str):
    from fea3d.core.slicer.model3mf import read_3mf

    model = read_3mf(project)
    return model.objects[0].mesh()


def faces_where(surface, normal=None, predicate=None, cos=0.99) -> list[int]:
    keep = np.ones(len(surface.faces), bool)
    if normal is not None:
        n = np.asarray(normal, float)
        n /= np.linalg.norm(n)
        keep &= surface.face_normals @ n > cos
    if predicate is not None:
        keep &= predicate(surface.triangles_center)
    ids = np.flatnonzero(keep)
    assert len(ids), "no faces selected"
    return ids.tolist()


# ---------------------------------------------------------------- analysis


def analyse(
    info: dict,
    case,
    tag: str,
    material: str = "pla",
    level: str = "n1",
    edge: float = 2.0,
    order: int = 2,
    orientation=(0, 0, 0),
    settings: dict | None = None,
    rve: float = 4.0,
    healing: bool = False,
    temperature: float = 23.0,
    humidity: float = 0.0,
) -> dict:
    """Run FEA3D in this process; return the summary, the fields file and timing."""
    from fea3d.compute.pipeline import AnalysisRequest, run_analysis
    from fea3d.core.schemas.printing import Orientation

    if os.environ.get("FEA3D_V2") == "1" and level == "n1" and material != "iso":
        tag = f"{tag}_v2"  # after the fix: the mixed-region stiffness
    out = ROOT / "resultados" / info["name"] / tag
    summary_file = out / "results.yaml"
    if summary_file.exists() and (out / "time.json").exists():
        summary = yaml.safe_load(summary_file.read_text())
        summary["_seconds"] = json.loads((out / "time.json").read_text())["seconds"]
        summary["_fields"] = str(out / "fields.vtu")
        return summary
    cases = case if isinstance(case, (list, tuple)) else [case]
    request = AnalysisRequest(
        project_3mf=info["project"],
        object="1" if False else _object_id(info["project"]),
        material=material,
        material_files=(str(MATERIALS),),
        load_cases=tuple(cases),
        orientation=Orientation(rx=orientation[0], ry=orientation[1], rz=orientation[2]),
        level=level,
        gcode=info["project"] if level == "n2" else None,
        plate=1 if level == "n2" else None,
        healing=healing,
        service_temperature=temperature,
        humidity=humidity,
        settings=settings or {},
        edge_length=edge,
        order=order,
        rve_voxels_per_line=rve,
    )
    t0 = time.time()
    run_analysis(request, out)
    seconds = time.time() - t0
    (out / "time.json").write_text(json.dumps({"seconds": seconds}))
    summary = yaml.safe_load(summary_file.read_text())
    summary["_seconds"] = seconds
    summary["_fields"] = str(out / "fields.vtu")
    return summary


def _object_id(project: str) -> str:
    from fea3d.core.slicer.model3mf import read_3mf

    return str(read_3mf(project).objects[0].id)


# ---------------------------------------------------------------- probes on fields.vtu


class Fields:
    def __init__(self, path: str):
        import meshio

        m = meshio.read(path)
        self.points = m.points
        self.u = m.point_data["displacement"]
        block = m.cells[0]
        self.cells = block.data
        self.kind = block.type
        self.cell = {k: v[0] for k, v in m.cell_data.items()}
        self.centres = self.points[self.cells[:, :4] if self.kind == "tetra" else self.cells].mean(
            axis=1
        )

    def nodes_in(self, low, high):
        low, high = np.asarray(low, float), np.asarray(high, float)
        return np.flatnonzero(np.all((self.points >= low) & (self.points <= high), axis=1))

    def cells_in(self, low, high):
        low, high = np.asarray(low, float), np.asarray(high, float)
        return np.flatnonzero(np.all((self.centres >= low) & (self.centres <= high), axis=1))

    def mean_u(self, low, high) -> np.ndarray:
        ids = self.nodes_in(low, high)
        assert len(ids), (low, high)
        return self.u[ids].mean(axis=0)

    def stress(self, low, high, component: int) -> float:
        """Volume-unweighted mean of a global stress component (xx yy zz yz xz xy?)."""
        ids = self.cells_in(low, high)
        assert len(ids), (low, high)
        return float(self.cell["stress_global"][ids, component].mean())

    def rotation_about(self, axis: int, low, high, centre) -> float:
        """Least-squares rigid rotation (rad) about ``axis`` of the nodes in a box."""
        ids = self.nodes_in(low, high)
        a, b = [k for k in range(3) if k != axis]
        p = self.points[ids] - np.asarray(centre, float)
        u = self.u[ids]
        # u_a = -th * p_b, u_b = th * p_a
        num = (-p[:, b] * u[:, a] + p[:, a] * u[:, b]).sum()
        den = (p[:, a] ** 2 + p[:, b] ** 2).sum()
        return float(num / den)


def rel(computed: float, reference: float) -> float:
    return (computed - reference) / reference * 100 if reference else math.nan


# ---------------------------------------------------------------- result rows

ROWS: list[dict] = []


def row(peca, cenario, grandeza, ref, fea, ref_tipo, summary=None, **extra):
    r = {
        "peca": peca, "cenario": cenario, "grandeza": grandeza,
        "ref": float(ref), "fea": float(fea), "desvio_pct": rel(float(fea), float(ref)),
        "ref_tipo": ref_tipo,
    }  # fmt: skip
    if summary is not None:
        r["segundos"] = round(summary.get("_seconds", 0), 1)
        r["elementos"] = summary.get("inputs", {}).get("mesh", {}).get("elements")
        r["nivel"] = summary.get("inputs", {}).get("level", "N1")
    r.update(extra)
    ROWS.append(r)
    print(f"  {peca:28s} {cenario:28s} {grandeza:34s} ref={r['ref']:.5g} fea={r['fea']:.5g} "
          f"desvio={r['desvio_pct']:+.1f}%", flush=True)  # fmt: skip
    return r


def dump(group: str) -> None:
    if os.environ.get("FEA3D_V2") == "1":
        group += "_v2"
    path = ROOT / "resultados" / f"linhas_{group}.json"
    path.write_text(json.dumps(ROWS, indent=1, default=float))


def lc(name, supports=(), loads=(), bolts=()):
    from fea3d.core.schemas.loads import LoadCase

    return LoadCase(name=name, supports=tuple(supports), loads=tuple(loads), bolts=tuple(bolts))


def fixed(name, faces, axes=(True, True, True)):
    from fea3d.core.schemas.loads import FixedSupport

    return FixedSupport(name=name, faces=tuple(faces), axes=axes)


def sliding(name, faces):
    from fea3d.core.schemas.loads import SlidingSupport

    return SlidingSupport(name=name, faces=tuple(faces))


def force(name, faces, f):
    from fea3d.core.schemas.loads import ForceLoad

    return ForceLoad(name=name, faces=tuple(faces), force=tuple(float(v) for v in f))


def pressure(name, faces, p):
    from fea3d.core.schemas.loads import PressureLoad

    return PressureLoad(name=name, faces=tuple(faces), pressure=float(p))


def bolt(name, faces, f=(0, 0, 0), holds=False):
    from fea3d.core.schemas.loads import Bolt

    return Bolt(name=name, faces=tuple(faces), force=tuple(float(v) for v in f), holds=holds)


def end_faces(s, axis, side):
    b = s.bounds
    n = np.zeros(3)
    n[axis] = 1 if side > 0 else -1
    v = b[1, axis] if side > 0 else b[0, axis]
    return faces_where(s, n, lambda c: np.abs(c[:, axis] - v) < 1e-3)


MACICO = {"wall_loops": 60, "top_shell_layers": 100, "bottom_shell_layers": 100,
          "top_shell_thickness": 0, "sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag"}  # fmt: skip


def torque_loads(s, faces, axis, centre, T, groups=12, bands=1):
    """Tangential tractions (linear in r) on ``faces`` giving torque T about ``axis``."""
    faces = np.asarray(faces)
    c = s.triangles_center[faces] - np.asarray(centre, float)
    a, b = [k for k in range(3) if k != axis]
    r = np.hypot(c[:, a], c[:, b])
    area = s.area_faces[faces]
    J = float((r**2 * area).sum())
    et = np.zeros((len(faces), 3))
    et[:, a], et[:, b] = -c[:, b] / r, c[:, a] / r
    f = (T / J) * (r * area)[:, None] * et
    theta = np.arctan2(c[:, b], c[:, a])
    rbin = np.digitize(r, np.quantile(r, np.linspace(0, 1, bands + 1)[1:-1]))
    key = (np.floor((theta + np.pi) / (2 * np.pi) * groups).astype(int) % groups) * bands + rbin
    loads = []
    torque = 0.0
    for k in np.unique(key):
        sel = key == k
        F = f[sel].sum(axis=0)
        g = (c[sel] * area[sel, None]).sum(axis=0) / area[sel].sum()
        torque += float(g[a] * F[b] - g[b] * F[a])
        loads.append(force(f"t{k}", faces[sel].tolist(), F))
    return loads, torque


def extrude(points, height) -> trimesh.Trimesh:
    """A 2D outline (counter-clockwise, mm) extruded along z."""
    import manifold3d as mf

    cs = mf.CrossSection([np.asarray(points, float)])
    m = cs.extrude(height).to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))


def dogbone_outline(total=170.0, gauge=80.0, w=10.0, wend=20.0, R=24.0, n=24):
    """ISO 527-2 type 1A outline (half-widths w/2 and wend/2, fillet R)."""
    dy = (wend - w) / 2
    dx = math.sqrt(R**2 - (R - dy) ** 2)  # length of each transition
    pts = []
    xs = gauge / 2
    # upper edge, left to right
    pts.append((-total / 2, wend / 2))
    pts.append((-(xs + dx), wend / 2))
    for k in range(1, n):
        t = k / n
        x = -(xs + dx) + t * dx
        # circle centred at (-xs, w/2 + R): y = w/2 + R - sqrt(R^2 - (x+xs)^2)
        y = w / 2 + R - math.sqrt(max(R**2 - (x + xs) ** 2, 0))
        pts.append((x, y))
    pts.append((-xs, w / 2))
    pts.append((xs, w / 2))
    for k in range(1, n):
        t = k / n
        x = xs + t * dx
        y = w / 2 + R - math.sqrt(max(R**2 - (x - xs) ** 2, 0))
        pts.append((x, y))
    pts.append((xs + dx, wend / 2))
    pts.append((total / 2, wend / 2))
    upper = pts
    lower = [(x, -y) for x, y in reversed(upper)]
    outline = [(x, y) for x, y in reversed(upper)] + list(reversed(lower))  # placeholder
    # counter-clockwise: lower edge left->right, then upper edge right->left
    ccw = [(x, -y) for x, y in upper] + [(x, y) for x, y in reversed(upper)]
    return ccw


def cell_volumes(F: "Fields") -> np.ndarray:
    P = F.points
    if F.kind == "tetra":
        a, b, c, d = (P[F.cells[:, k]] for k in range(4))
        return np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6
    ext = P[F.cells].max(axis=1) - P[F.cells].min(axis=1)
    return ext.prod(axis=1)


def section_force(F: "Fields", axis: int, at: float, comp: int, half=0.5, where=None, area=1.0) -> float:
    """Volume-weighted mean of one stress component in a slab normal to ``axis``, times
    the cut's (known) ``area``: the resultant across the cut."""
    c = F.centres
    sel = np.abs(c[:, axis] - at) < half
    if where is not None:
        sel &= where(c)
    V = cell_volumes(F)
    return float((F.cell["stress_global"][sel, comp] * V[sel]).sum() / V[sel].sum() * area)


def sfn(summary) -> float:
    """Nominal safety factor; nan when the analysis gave none (no stress)."""
    sf = summary.get("safety_factor") if summary else None
    return float("nan") if not sf else float(sf["nominal"])

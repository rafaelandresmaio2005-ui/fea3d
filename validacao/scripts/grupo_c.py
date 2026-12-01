"""Group C: realistic parts. Literature references where they exist (Winkler-Bach curved
beam, tapered cantilever, statics of net sections, bolt bearing), and otherwise coherence:
mesh convergence (Richardson), N1 vs N2, orientation, infill and walls.
"""

import math
import sys

import numpy as np
import trimesh
from scipy.integrate import quad

from fealib import *  # noqa: F403

ONLY = set(sys.argv[1:])
GROUP = "c" + ("_" + "_".join(sorted(ONLY)) if ONLY else "")
E, NU, G = ISO_E, ISO_NU, ISO_G
write_materials()


def want(name):
    return not ONLY or any(name.startswith(o) for o in ONLY)


def cyl(r, h, center=(0, 0, 0), axis="z", sections=96):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    if axis == "y":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    elif axis == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    m.apply_translation(center)
    return m


def hole_wall(s, centre_xy, r, tol=0.3):
    c = s.triangles_center
    rr = np.hypot(c[:, 0] - centre_xy[0], c[:, 1] - centre_xy[1])
    radial = np.abs(s.face_normals[:, 2]) < 0.2
    return np.flatnonzero((np.abs(rr - r) < tol) & radial).tolist()


def richardson(h, v):
    """Extrapolated value and observed order from the three finest meshes."""
    (h1, h2, h3), (v1, v2, v3) = h[-3:], v[-3:]
    try:
        p = math.log(abs((v1 - v2) / (v2 - v3))) / math.log(h1 / h2)
        p = min(max(p, 0.5), 4.0)
        r = h2 / h3
        return v3 + (v3 - v2) / (r**p - 1), p
    except (ValueError, ZeroDivisionError):
        return v3, float("nan")


def study(peca, stl, build_case, measure, label, iso_ref=None, iso_ref_tipo="",
          edges=(2.0, 1.4, 1.0, 0.7), pla_variants=(("padrao", {}), ("enchimento40", {"sparse_infill_density": "40%"}),
                                                     ("paredes4", {"wall_loops": 4})),
          orientations=(), n2=True):  # fmt: skip
    """Isotropic convergence (+ reference), then PLA: N1 convergence, N2, variants."""
    info = slice_part(stl, "macico", MACICO)
    case = build_case(surface_of(info["project"]))
    vals = []
    for e in edges:
        r = analyse(info, case, f"iso_e{e}", material="iso", edge=e)
        vals.append(measure(Fields(r["_fields"]), surface_of(info["project"]), r))
        if iso_ref is not None:
            row(peca, f"iso h={e}", label, iso_ref, vals[-1], iso_ref_tipo, r, edge=e)
    ext, p = richardson(list(edges), vals)
    row(peca, "iso, Richardson", label, ext, vals[-1], f"convergência (ordem obs. {p:.2f})", None,
        edge=edges[-1])  # fmt: skip
    if iso_ref is not None:
        row(peca, "iso extrapolado", label, iso_ref, ext, iso_ref_tipo, None)
    # PLA
    out = {}
    for vname, over in pla_variants:
        inf = slice_part(stl, vname, over)
        s = surface_of(inf["project"])
        c = build_case(s)
        pv = []
        pe = edges if vname == "padrao" else (0.7,)
        for e in pe:
            r = analyse(inf, c, f"pla_e{e}", edge=e)
            pv.append((measure(Fields(r["_fields"]), s, r), r))
        ext_p = pv[-1][0]
        for e, (v, r) in zip(pe, pv):
            row(peca, f"PLA {vname} N1 h={e}", label, pv[-1][0], v, "vs malha mais fina", r,
                cs=sfn(r), edge=e)  # fmt: skip
        if n2 and c.bolts:
            print('  N2 não suporta parafusos: saltado', peca)
        if n2 and not c.bolts:
            r2 = analyse(inf, c, "pla_n2", level="n2")
            v2 = measure(Fields(r2["_fields"]), s, r2)
            row(peca, f"PLA {vname} N2", label, ext_p, v2, "N1 extrapolado/mais fino", r2,
                cs=sfn(r2), cs_n1=sfn(pv[-1][1]))
            row(peca, f"PLA {vname}", "massa (g)", inf["slicer_grams"], r2["mass_g"],
                "estimativa do Bambu Studio (N2)", r2)  # fmt: skip
            row(peca, f"PLA {vname}", "massa (g)", inf["slicer_grams"], pv[-1][1]["mass_g"],
                "estimativa do Bambu Studio (N1)", pv[-1][1])  # fmt: skip
        out[vname] = pv
    for oname, rot in orientations:
        inf = slice_part(stl, "padrao")
        c = build_case(surface_of(inf["project"]))
        r = analyse(inf, c, f"pla_orient_{oname}_e1.0", edge=1.0, orientation=rot)
        row(peca, f"PLA rodada na app: {oname}", "CS nominal (vs deitada)",
            sfn(out["padrao"][-2][1]), sfn(r),
            "coerência (orientação)", r, desloc=r["max_displacement_mm"],
            desloc_deitada=out["padrao"][-2][1]["max_displacement_mm"])  # fmt: skip
    dump(GROUP)
    return info


# ======================================================================== P24 L bracket
if want("P24"):
    base = box(40, 30, 4, center=(20, 15, 2))
    leg = box(4, 30, 40, center=(2, 15, 20))
    fil = boolean("difference", box(4, 30, 4, center=(6, 15, 6)), cyl(4, 40, (8, 15, 8), "y"))
    holes = [cyl(2.5, 20, (28, 8, 0)), cyl(2.5, 20, (28, 22, 0))]
    part = boolean("difference", boolean("union", base, leg, fil), *holes)
    stl = save(part, "P24_suporte_L")

    def case(s):
        b = s.bounds
        x0, y0 = b[0, 0], b[0, 1]
        return lc("carga", [], [force("F", end_faces(s, 2, +1), (-20, 0, 0))],
                  [bolt("A", hole_wall(s, (x0 + 28, y0 + 8), 2.5), holds=True),
                   bolt("B", hole_wall(s, (x0 + 28, y0 + 22), 2.5), holds=True)])  # fmt: skip

    def tip(F, s, r):
        b = s.bounds
        return -F.mean_u([b[0, 0], b[0, 1], b[1, 2] - 0.01], [b[0, 0] + 4, b[1, 1], b[1, 2] + 1])[0]

    L, t, w = 36.0, 4.0, 30.0
    lower = 20 * L**3 / (3 * E * w * t**3 / 12)
    study("P24 suporte em L", stl, case, tip, "desloc. do topo da aba (mm)", lower,
          "limite inferior: aba encastrada (EB)", orientations=(("de_lado", (90, 0, 0)),))

# ======================================================================== P25 hook (Winkler)
if want("P25"):
    ri, ro, bz = 15.0, 25.0, 8.0
    ring = boolean("difference", cyl(ro, bz, sections=180), cyl(ri, bz * 3, sections=180))
    hook = boolean("difference", ring, box(30, 30, bz * 3, center=(15, 15, 0)))
    stl = save(hook, "P25_gancho")
    Fh = 50.0

    def item_rotation(project):
        import re
        import zipfile

        text = zipfile.ZipFile(project).read("3D/3dmodel.model").decode()
        m = [float(v) for v in re.search(r'<item [^>]*transform="([^"]+)"', text).group(1).split()]
        return np.array(m[:9]).reshape(3, 3).T  # 3MF: row vectors, v' = v M

    ROT = {}

    def frame(s):
        """Centre of the hook's circle and the rotation the slicer gave it."""
        key = id(s)
        if key not in ROT:
            info = slice_part(stl, "macico", MACICO)
            R = item_rotation(info["project"])
            c = s.vertices
            # centre: the middle of the outer circle's points
            rr = np.linalg.norm(c[:, :2] - c[:, :2].mean(axis=0), axis=1)
            ctr = s.bounds[:, :2].mean(axis=0)
            from scipy.optimize import least_squares

            pts = c[:, :2]
            far = pts[np.argsort(-np.linalg.norm(pts - ctr, axis=1))[: len(pts) // 3]]
            fit = least_squares(lambda q: np.linalg.norm(far - q[:2], axis=1) - q[2], [*ctr, ro])
            ROT[key] = (R, fit.x[:2])
        return ROT[key]

    def case(s):
        R, ctr = frame(s)
        local = (s.triangles_center[:, :2] - ctr) @ R[:2, :2]  # back to the STL's axes
        n_local = s.face_normals[:, :2] @ R[:2, :2]
        rr = np.hypot(local[:, 0], local[:, 1])
        ang = np.degrees(np.arctan2(local[:, 1], local[:, 0]))
        inner = np.flatnonzero((rr < ri + 0.3) & (np.abs(ang + 90) < 8)).tolist()
        end = np.flatnonzero((n_local[:, 0] > 0.99) & (np.abs(local[:, 0]) < 0.05) & (local[:, 1] > 0)).tolist()
        assert end and inner
        down = R @ np.array([0, -Fh, 0])
        return lc("puxar", [fixed("topo", end)], [force("F", inner, down)])

    A = bz * (ro - ri)
    rc = (ri + ro) / 2
    rn = (ro - ri) / math.log(ro / ri)
    e = rc - rn
    M = Fh * rc
    s_in = Fh / A + M * (rn - ri) / (A * e * ri)
    s_out = Fh / A - M * (ro - rn) / (A * e * ro)

    def inner_fibre(F, s, r, which="in"):
        R, ctr = frame(s)
        c = (F.centres[:, :2] - ctr) @ R[:2, :2]
        sg = F.cell["stress_global"]
        # hoop stress at the theta = 180 section: along the STL's y
        e = R[:, 1]
        syy = (np.einsum("i,mi->m", e[:2] ** 2, sg[:, :2]) + 2 * e[0] * e[1] * sg[:, 5])
        sel = (np.abs(c[:, 1]) < 0.8) & (c[:, 0] < 0)
        rad = -c[sel, 0]
        coef = np.polyfit(rad, syy[sel], 2)
        return float(np.polyval(coef, ri if which == "in" else ro))

    study("P25 gancho (Winkler-Bach)", stl, case, inner_fibre, "sigma na fibra interior (MPa)",
          s_in, f"Winkler-Bach (viga recta daria {Fh / A + 6 * M / (bz * (ro - ri) ** 2):.2f})")
    info = slice_part(stl, "macico", MACICO)
    r = analyse(info, case(surface_of(info["project"])), "iso_e0.7", material="iso", edge=0.7)
    row("P25 gancho (Winkler-Bach)", "iso h=0.7", "sigma na fibra exterior (MPa)", s_out,
        inner_fibre(Fields(r["_fields"]), surface_of(info["project"]), r, "out"), "Winkler-Bach", r)
    dump(GROUP)

# ======================================================================== P26 tapered snap-fit
if want("P26"):
    L, bw, h0, h1 = 30.0, 8.0, 3.0, 1.5
    pts = np.array([[0, 0], [L, 0], [L, h1], [0, h0]])
    prof = extrude([(x, z) for x, z in pts], bw)  # x-z profile extruded along "z" = width
    prof.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    stl = save(prof, "P26_clip_afunilado")
    Fz = 1.0

    def case(s):
        b = s.bounds
        return lc("flexao", [fixed("raiz", end_faces(s, 0, -1))], [force("F", end_faces(s, 0, +1), (0, 0, -Fz))])

    def hx(x):
        return h0 + (h1 - h0) * x / L

    eb = quad(lambda x: Fz * (L - x) ** 2 / (E * bw * hx(x) ** 3 / 12), 0, L)[0]
    sh = quad(lambda x: Fz / ((5 / 6) * G * bw * hx(x)), 0, L)[0]

    def tipd(F, s, r):
        b = s.bounds
        return -F.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])[2]

    study("P26 clip afunilado (snap-fit)", stl, case, tipd, "flecha na ponta (mm)", eb + sh,
          "viga de secção variável (EB integrado + corte)", orientations=(("de_cutelo", (90, 0, 0)),))

# ======================================================================== P27 lever with bolts
if want("P27"):
    bar = box(80, 15, 5, center=(40, 7.5, 2.5))
    part = boolean("difference", bar, cyl(3, 20, (10, 7.5, 0)), cyl(3, 20, (70, 7.5, 0)))
    stl = save(part, "P27_alavanca_parafusos")
    Fy = 50.0

    def case(s):
        b = s.bounds
        x0, y0 = b[0, 0], b[0, 1]
        return lc("alavanca", [], [], [bolt("A", hole_wall(s, (x0 + 10, y0 + 7.5), 3), holds=True),
                                       bolt("B", hole_wall(s, (x0 + 70, y0 + 7.5), 3), (0, Fy, 0))])

    def sig40(F, s, r):
        b = s.bounds
        x0 = b[0, 0]
        return F.stress([x0 + 37, b[1, 1] - 1.0, b[0, 2]], [x0 + 43, b[1, 1], b[1, 2]], 0)

    I = 5 * 15**3 / 12
    ref = Fy * 30 * 7.0 / I  # fibre at 0.5 mm from the edge (mean of the sampled band)
    study("P27 alavanca com parafusos", stl, case, sig40, "sxx a x=40, bordo (MPa)", -ref,
          "estática (M=F·30 mm) + EB, independente do encastramento")
    info = slice_part(stl, "macico", MACICO)
    s = surface_of(info["project"])
    c = case(s)
    r = analyse(info, c, "iso_e1.0", material="iso", edge=1.0)
    F = Fields(r["_fields"])
    b = s.bounds
    hole_b = F.nodes_in([b[0, 0] + 66.9, b[0, 1] + 4.4, b[0, 2]], [b[0, 0] + 73.1, b[0, 1] + 10.6, b[1, 2]])
    pts = F.points[hole_b]
    rr = np.hypot(pts[:, 0] - (b[0, 0] + 70), pts[:, 1] - (b[0, 1] + 7.5))
    wall = hole_b[np.abs(rr - 3) < 0.05]
    dB = F.u[wall, 1].mean()
    for Leff, tag in ((60.0, "L=60 (entre centros)"), (57.0, "L=57 (do bordo do furo A)")):
        row("P27 alavanca com parafusos", f"iso h=1.0, {tag}", "desloc. do parafuso B (mm)",
            Fy * Leff**3 / (3 * E * I) + Fy * Leff / ((5 / 6) * G * 75), dB, "EB+corte, aranha rígida", r)
    # Preload bearing pressure (the app's own note) vs the washer annulus.
    pre = c.model_copy(update={"bolts": (c.bolts[0].model_copy(update={"preload": 500.0}), c.bolts[1])})
    r = analyse(info, pre, "iso_e1.0_pre", material="iso", edge=1.0)
    note = [n for n in r["notes"] if "preload" in n]
    import re

    got = [float(re.search(r"([\d.]+) MPa", n).group(1)) for n in note]
    area = math.pi / 4 * (12**2 - 6**2)
    for k, g in enumerate(got):
        row("P27 alavanca com parafusos", f"pré-esforço 500 N, lado {k}", "pressão sob a anilha (MPa)",
            500 / area, g, "anel 2d (12 mm) - furo (6 mm)", r)  # fmt: skip
    dump(GROUP)

# ======================================================================== P28 ribbed plate
if want("P28"):
    L, W, t, rw, rh = 100.0, 40.0, 3.0, 3.0, 8.0
    plate = box(L, W, t, center=(L / 2, 0, t / 2))
    r1 = box(L, rw, rh, center=(L / 2, -12, t + rh / 2))
    r2 = box(L, rw, rh, center=(L / 2, 12, t + rh / 2))
    stl = save(boolean("union", plate, r1, r2), "P28_placa_nervurada")
    Fz = 20.0

    def case(s):
        return lc("flexao", [fixed("enc", end_faces(s, 0, -1))], [force("F", end_faces(s, 0, +1), (0, 0, -Fz))])

    A1, z1 = W * t, t / 2
    A2, z2 = 2 * rw * rh, t + rh / 2
    zb = (A1 * z1 + A2 * z2) / (A1 + A2)
    I = W * t**3 / 12 + A1 * (z1 - zb) ** 2 + 2 * rw * rh**3 / 12 + A2 * (z2 - zb) ** 2
    ref = Fz * L**3 / (3 * E * I) + Fz * L / (G * (2 * rw * (rh + t)))

    def tipd(F, s, r):
        b = s.bounds
        return -F.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])[2]

    study("P28 placa nervurada", stl, case, tipd, "flecha na ponta (mm)", ref,
          "Timoshenko (secção em pi, corte nas nervuras)", orientations=(("de_pernas_ao_ar", (180, 0, 0)),))

# ======================================================================== P29 open box
if want("P29"):
    outer = box(40, 40, 20, center=(0, 0, 10))
    inner = box(36, 36, 20, center=(0, 0, 12))
    stl = save(boolean("difference", outer, inner), "P29_caixa_aberta")
    Fz = 500.0

    def case(s):
        return lc("compressao", [fixed("fundo", end_faces(s, 2, -1))], [force("F", end_faces(s, 2, +1), (0, 0, -Fz))])

    Aw = 40**2 - 36**2
    ref = Fz * 18 / (E * Aw)

    def rim(F, s, r):
        b = s.bounds
        return -F.mean_u([b[0, 0], b[0, 1], b[1, 2] - 0.01], [b[1, 0], b[1, 1], b[1, 2] + 1])[2]

    study("P29 caixa aberta à compressão", stl, case, rim, "encurtamento do rebordo (mm)", ref,
          "coluna de paredes (F·H/EA), fundo rígido")

# ======================================================================== P30 lug (net section, statics)
if want("P30"):
    Wl, H, t, d = 30.0, 60.0, 6.0, 12.0
    part = boolean("difference", box(Wl, H, t, center=(Wl / 2, H / 2, t / 2)), cyl(d / 2, 20, (Wl / 2, 45, 0)))
    stl = save(part, "P30_olhal")
    Fy = 600.0

    def case(s):
        b = s.bounds
        return lc("olhal", [fixed("base", end_faces(s, 1, -1))], [],
                  [bolt("pino", hole_wall(s, (b[0, 0] + Wl / 2, b[0, 1] + 45), d / 2), (0, Fy, 0))])

    def net(F, s, r):
        b = s.bounds
        return section_force(F, 1, b[0, 1] + 45, 1, half=0.6, area=(Wl - d) * t)

    def gross(F, s, r):
        b = s.bounds
        return section_force(F, 1, b[0, 1] + 20, 1, half=0.6, area=Wl * t)

    study("P30 olhal (secção útil)", stl, case, net, "resultante syy na secção do furo (N)", Fy,
          "equilíbrio (= F aplicada)")
    info = slice_part(stl, "macico", MACICO)
    for e in (1.0, 0.7):
        r = analyse(info, case(surface_of(info["project"])), f"iso_e{e}", material="iso", edge=e)
        row("P30 olhal (secção útil)", f"iso h={e}", "resultante syy a y=20 (N)", Fy,
            gross(Fields(r["_fields"]), surface_of(info["project"]), r), "equilíbrio", r)
    dump(GROUP)

# ======================================================================== P31 shelf gusset
if want("P31"):
    back = box(4, 30, 50, center=(2, 15, 25))
    shelf = box(50, 30, 4, center=(25, 15, 48))
    tri = extrude([(4, 0), (44, 44), (4, 44)], 4)  # x-z triangle, thickness along "z"
    tri.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    tri.apply_translation((0, 17, 0))
    part = boolean("difference", boolean("union", back, shelf, tri),
                   cyl(2.5, 20, (0, 8, 10), "x"), cyl(2.5, 20, (0, 22, 10), "x"))
    stl = save(part, "P31_esquadro_prateleira")

    def case(s):
        b = s.bounds
        x0, y0, z0 = b[0]
        c = s.triangles_center
        holes = []
        for yy in (8, 22):
            rr = np.hypot(c[:, 1] - (y0 + yy), c[:, 2] - (z0 + 10))
            sel = (np.abs(rr - 2.5) < 0.3) & (np.abs(s.face_normals[:, 0]) < 0.2) & (c[:, 0] < x0 + 4.1)
            holes.append(np.flatnonzero(sel).tolist())
        top = faces_where(s, (0, 0, 1), lambda p: (p[:, 2] > b[1, 2] - 1e-3) & (p[:, 0] > x0 + 30))
        return lc("peso", [], [force("peso", top, (0, 0, -100))],
                  [bolt("A", holes[0], holds=True), bolt("B", holes[1], holds=True)])

    def shelf_tip(F, s, r):
        b = s.bounds
        return -F.mean_u([b[1, 0] - 0.5, b[0, 1], b[1, 2] - 4], [b[1, 0] + 1, b[1, 1], b[1, 2] + 1])[2]

    study("P31 esquadro de prateleira", stl, case, shelf_tip, "flecha na ponta da prateleira (mm)",
          orientations=(("de_lado", (90, 0, 0)),))

print("feito", len(ROWS))

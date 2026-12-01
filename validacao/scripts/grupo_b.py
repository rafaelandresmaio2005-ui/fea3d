"""Group B: real PLA (generic, not calibrated) and real print settings.

References: composite-section beam theory (walls, top/bottom shells and infill each with
its own modulus, from the slicer rules) -- independent except for the infill RVE
stiffness, which is FEA3D's own (no closed form exists).
Coherence: mesh convergence, N1 vs N2 (G-code), orientations, infill, walls, patterns,
service conditions, mass vs the slicer's filament estimate.
"""

import math
import sys

import numpy as np

from composite import (Print, flat_rect_section, moduli, section_props,
                       standing_rect_section, timoshenko_cantilever, tsai_wu_uniaxial,
                       wall_thickness)  # fmt: skip
from fealib import *  # noqa: F403

ONLY = set(sys.argv[1:])
GROUP = "b" + ("_" + "_".join(sorted(ONLY)) if ONLY else "")
pla = None


def want(name):
    return not ONLY or any(name.startswith(o) for o in ONLY)


def settings_of(info):
    from fea3d.core.slicer.model3mf import read_3mf

    m = read_3mf(info["project"])
    return m.settings_for(m.objects[0])


def printed(info) -> Print:
    v = settings_of(info)
    dens = float(str(v.get("sparse_infill_density", "15%")).rstrip("%")) / 100
    return Print("pla", pattern=str(v.get("sparse_infill_pattern", "grid")), density=dens,
                 infill_direction=float(v.get("infill_direction", 45)))  # fmt: skip


def mass_row(peca, info, r):
    row(peca, info["name"].split("__")[1], "massa (g)", info["slicer_grams"], r["mass_g"],
        "estimativa do Bambu Studio", r)  # fmt: skip


def tip_x(F, b):
    return F.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])


# ======================================================================== P15 PLA beam
if want("P15"):
    stl = ROOT / "pecas" / "P01_viga_quadrada.stl"

    def beam_case(info, fz=-10.0, fy=0.0):
        s = surface_of(info["project"])
        return s.bounds, lc("flexao", [fixed("enc", end_faces(s, 0, -1))],
                            [force("F", end_faces(s, 0, +1), (0, fy, fz))])  # fmt: skip

    def beam_ref(info, loops=2, axis="z"):
        rects, _ = flat_rect_section(printed(info), 10, 10, loops=loops)
        p = section_props(rects)
        EI = p["EIy"] if axis == "z" else p["EIz"]
        return timoshenko_cantilever(10, 100, EI, p["GA"])

    info = slice_part(stl, "padrao")
    b, case = beam_case(info)
    ref = beam_ref(info)
    # --- convergence, N1 (P2) and N2
    for edge in (3.0, 2.0, 1.5, 1.0, 0.7):
        r = analyse(info, case, f"n1_e{edge}", edge=edge)
        F = Fields(r["_fields"])
        reg = F.cell["region"]
        row("P15 viga PLA (2 paredes, grid 15%)", f"N1 h={edge}", "flecha na ponta (mm)", ref,
            -tip_x(F, b)[2], "secção composta (Timoshenko)", r, edge=edge,
            frac_paredes=float((reg == 1).mean()))  # fmt: skip
        row("P15 viga PLA (2 paredes, grid 15%)", f"N1 h={edge}", "CS nominal", sfn(r), sfn(r), "registo", r, edge=edge)  # fmt: skip
    r = analyse(info, case, "n2", level="n2")
    F = Fields(r["_fields"])
    row("P15 viga PLA (2 paredes, grid 15%)", "N2 (G-code)", "flecha na ponta (mm)", ref,
        -tip_x(F, b)[2], "secção composta (Timoshenko)", r)  # fmt: skip
    row("P15 viga PLA (2 paredes, grid 15%)", "N2 (G-code)", "CS nominal", sfn(r), sfn(r), "registo", r)  # fmt: skip
    mass_row("P15 viga PLA", info, r)
    # Analytical safety factor at the root, outer wall fibre (Euler-Bernoulli, composite):
    rects, meta = flat_rect_section(printed(info), 10, 10)
    p = section_props(rects)
    kappa = 10 * 100 / p["EIy"]
    sig_top = meta["E_wall"] * kappa * (10 - p["zb"])
    sig_bot = -meta["E_wall"] * kappa * p["zb"]
    mat = printed(info).material.strength
    sf_ref = min(tsai_wu_uniaxial(sig_top, mat.Xt, mat.Xc), tsai_wu_uniaxial(sig_bot, mat.Xt, mat.Xc))
    for tag in ("n1_e1.0", "n1_e0.7", "n2"):
        rr = analyse(info, case, tag, level="n2" if tag == "n2" else "n1",
                     edge=float(tag.split("e")[-1]) if "_e" in tag else 2.0)  # fmt: skip
        row("P15 viga PLA (2 paredes, grid 15%)", tag, "CS mínimo (encastramento)", sf_ref,
            rsfn(r), "viga composta, fibra extrema da parede", rr)  # fmt: skip
    # --- lateral load (Fy)
    b, case_y = beam_case(info, fz=0.0, fy=10.0)
    ref_y = beam_ref(info, axis="y")
    for tag, lvl, edge in (("n1y_e1.0", "n1", 1.0), ("n1y_e0.7", "n1", 0.7), ("n2y", "n2", 2)):
        r = analyse(info, case_y, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        row("P15 viga PLA (2 paredes, grid 15%)", f"Fy {tag}", "flecha lateral (mm)", ref_y,
            tip_x(F, b)[1], "secção composta (Timoshenko)", r)  # fmt: skip
    # --- infill density sweep
    for d in (5, 10, 15, 25, 40, 60, 80, 100):
        pat = "grid" if d < 100 else "zig-zag"
        inf = slice_part(stl, f"grid{d}", {"sparse_infill_density": f"{d}%", "sparse_infill_pattern": pat})
        b, c = beam_case(inf)
        rf = beam_ref(inf)
        for lvl, edge in (("n1", 1.0), ("n1", 0.7), ("n2", 2.0)):
            r = analyse(inf, c, f"{lvl}_e{edge}" if lvl == "n1" else "n2", level=lvl, edge=edge)
            F = Fields(r["_fields"])
            row("P15 viga PLA, varrimento enchimento", f"{pat} {d}% {lvl.upper()}" + (f" h={edge}" if lvl == "n1" else ""),
                "flecha na ponta (mm)", rf, -tip_x(F, b)[2], "secção composta", r, densidade=d,
                cs=sfn(r), massa=r["mass_g"], nivel_=lvl, edge=edge)  # fmt: skip
            if lvl == "n2" or edge == 1.0:
                mass_row(f"P15 enchimento {d}% {lvl.upper()}", inf, r)
    # --- wall loops sweep
    for w in (1, 2, 3, 4, 6):
        inf = slice_part(stl, f"paredes{w}", {"wall_loops": w})
        b, c = beam_case(inf)
        rf = beam_ref(inf, loops=w)
        for lvl, edge in (("n1", 1.0), ("n1", 0.7), ("n2", 2.0)):
            r = analyse(inf, c, f"{lvl}_e{edge}" if lvl == "n1" else "n2", level=lvl, edge=edge)
            F = Fields(r["_fields"])
            row("P15 viga PLA, varrimento paredes", f"{w} paredes {lvl.upper()}" + (f" h={edge}" if lvl == "n1" else ""),
                "flecha na ponta (mm)", rf, -tip_x(F, b)[2], "secção composta", r, paredes=w,
                cs=sfn(r), nivel_=lvl, edge=edge)  # fmt: skip
    # --- infill patterns at 15 %
    for pat in ("grid", "gyroid", "cubic", "triangles", "zig-zag", "crosshatch", "honeycomb",
                "adaptivecubic", "lightning"):
        try:
            inf = slice_part(stl, f"padrao_{pat}", {"sparse_infill_pattern": pat})
        except RuntimeError as e:
            print("  slice falhou", pat, e)
            continue
        b, c = beam_case(inf)
        rf = beam_ref(inf)
        for lvl, edge in (("n1", 0.7), ("n2", 2.0)):
            r = analyse(inf, c, f"{lvl}_e{edge}" if lvl == "n1" else "n2", level=lvl, edge=edge)
            F = Fields(r["_fields"])
            row("P15 viga PLA, padrões 15%", f"{pat} {lvl.upper()}", "flecha na ponta (mm)", rf,
                -tip_x(F, b)[2], "secção composta (RVE do FEA3D)", r, padrao=pat,
                cs=sfn(r), notas="; ".join(r["notes"]), nivel_=lvl)  # fmt: skip
    # --- service conditions: stiffness x0.92 at 40 C, x0.97 at 85 % RH
    b, c = beam_case(info)
    base = analyse(info, c, "n1_e1.0", edge=1.0)
    for T, H, k_st, k_sf in ((40, 0, 0.92, 0.88), (23, 85, 0.97, 0.95), (55, 0, 0.5, 0.45)):
        r = analyse(info, c, f"n1_e1.0_T{T}_H{H}", edge=1.0, temperature=T, humidity=H)
        row("P15 viga PLA, condições de serviço", f"{T} °C, {H} % HR", "flecha / flecha a 23 °C",
            1 / k_st, r["max_displacement_mm"] / base["max_displacement_mm"],
            "tabela do material (provisória)", r)  # fmt: skip
        row("P15 viga PLA, condições de serviço", f"{T} °C, {H} % HR", "CS / CS a 23 °C", k_sf,
            sfn(r) / sfn(base),
            "tabela do material (provisória)", r)  # fmt: skip
    dump(GROUP)

# ======================================================================== P16 PLA tension bar
if want("P16"):
    stl = ROOT / "pecas" / "P03_barra_tracao.stl"
    info = slice_part(stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    Fx = 500.0
    case = lc("tracao", [sliding("x0", end_faces(s, 0, -1)), sliding("y0", end_faces(s, 1, -1)),
                         sliding("z0", end_faces(s, 2, -1))],
              [force("F", end_faces(s, 0, +1), (Fx, 0, 0))])  # fmt: skip
    pr = printed(info)
    rects, meta = flat_rect_section(pr, 10, 10)
    EA = section_props(rects)["EA"]
    eps = Fx / EA
    mat = pr.material.strength
    sf_wall = tsai_wu_uniaxial(meta["E_wall"] * eps, mat.Xt, mat.Xc)
    for tag, lvl, edge in (("n1_e2.0", "n1", 2.0), ("n1_e1.0", "n1", 1.0), ("n1_e0.7", "n1", 0.7), ("n2", "n2", 2.0)):
        r = analyse(info, case, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        ux = tip_x(F, b)[0]
        row("P16 barra tração PLA", tag, "alongamento (mm)", eps * 80, ux, "secção composta (EA)", r)
        row("P16 barra tração PLA", tag, "CS mínimo", sf_wall, sfn(r),
            "Tsai-Wu uniaxial na parede (sigma1=E1 eps)", r,
            regiao_critica=r["critical_points"][0]["region"] if r["critical_points"] else "")  # fmt: skip
        if tag == "n2":
            mass_row("P16 barra tração PLA", info, r)
    dump(GROUP)

# ======================================================================== P17 standing beam
if want("P17"):
    stl = save(box(10, 10, 100), "P17_viga_em_pe")
    info = slice_part(stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    Fx = 5.0
    case = lc("flexao", [fixed("base", end_faces(s, 2, -1))], [force("F", end_faces(s, 2, +1), (Fx, 0, 0))])
    pr = printed(info)
    rects, meta = standing_rect_section(pr, 10, 10)
    p = section_props(rects)
    EI = p["EIz"]  # bending with the load along x: the "y" coordinate of Rect is x
    E3 = pr.material.elasticity
    GA = sum(r.A for r in rects[:4]) * E3.G13
    ref = timoshenko_cantilever(Fx, 100, EI, GA)
    M_mid = Fx * 50
    sig_mid = meta["E_wall"] * M_mid / EI * 5
    mat = pr.material.strength
    bond = pr.material.interlayer_bond_factor
    sig_base = meta["E_wall"] * Fx * 100 / EI * 5
    sf_base = tsai_wu_uniaxial(sig_base, mat.Zt * bond, mat.Zc)
    for tag, lvl, edge in (("n1_e2.0", "n1", 2.0), ("n1_e1.0", "n1", 1.0), ("n1_e0.7", "n1", 0.7), ("n2", "n2", 2.0)):
        r = analyse(info, case, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        tip = F.mean_u([b[0, 0], b[0, 1], b[1, 2] - 0.01], [b[1, 0], b[1, 1], b[1, 2] + 1])
        row("P17 viga em pé PLA (camadas ⟂ eixo)", tag, "flecha no topo (mm)", ref, tip[0],
            "secção composta (E3 nas paredes)", r)  # fmt: skip
        zc = b[:, 2].mean()
        reg = F.cell["region"]
        cc = F.centres
        sel = (np.abs(cc[:, 2] - zc) < 5) & (reg == 1) & (cc[:, 0] > b[1, 0] - 0.8)
        if sel.any():
            row("P17 viga em pé PLA (camadas ⟂ eixo)", tag, "szz na parede tracionada a L/2 (MPa)",
                -sig_mid, F.cell["stress_global"][sel, 2].mean(), "viga composta", r)  # fmt: skip
        row("P17 viga em pé PLA (camadas ⟂ eixo)", tag, "CS mínimo", sf_base,
            sfn(r), "Tsai-Wu (Zt x ligação) na base, sem singularidade", r)
        if tag == "n2":
            mass_row("P17 viga em pé PLA", info, r)
    dump(GROUP)

# ======================================================================== P18 orientations
if want("P18"):
    import trimesh

    base_stl = ROOT / "pecas" / "P02_viga_retangular.stl"  # 100 x 10 x 5, flat
    m = trimesh.load(base_stl)
    edge_m = m.copy()
    edge_m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    stand_m = m.copy()
    stand_m.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [0, 1, 0]))
    variants = {"deitada": base_stl, "de_cutelo": save(edge_m, "P18_viga_de_cutelo"),
                "em_pe": save(stand_m, "P18_viga_em_pe")}  # fmt: skip
    Fload = 5.0
    results = {}
    for name, stl in variants.items():
        info = slice_part(stl, "padrao")
        s = surface_of(info["project"])
        b = s.bounds
        L_axis = int(np.argmax(b[1] - b[0]))
        thin = int(np.argmin(b[1] - b[0]))  # the 5 mm direction: load along it (flatwise)
        f = np.zeros(3)
        f[thin] = -Fload
        case = lc("flexao", [fixed("enc", end_faces(s, L_axis, -1))],
                  [force("F", end_faces(s, L_axis, +1), f)])  # fmt: skip
        pr = printed(info)
        if name == "deitada":
            rects, _ = flat_rect_section(pr, 10, 5)
            EI = section_props(rects)["EIy"]
        elif name == "de_cutelo":
            rects, _ = flat_rect_section(pr, 5, 10)
            EI = section_props(rects)["EIz"]
        else:
            rects, _ = standing_rect_section(pr, 5, 10)
            EI = section_props(rects)["EIz"]
        ref = timoshenko_cantilever(Fload, 100, EI)
        for tag, lvl, edge in (("n1_e1.0", "n1", 1.0), ("n1_e0.7", "n1", 0.7), ("n2", "n2", 2.0)):
            r = analyse(info, case, tag, level=lvl, edge=edge)
            F = Fields(r["_fields"])
            lo, hi = b[0].copy(), b[1].copy()
            lo[L_axis] = b[1, L_axis] - 0.01
            hi[L_axis] = b[1, L_axis] + 1
            d = -F.mean_u(lo, hi)[thin]
            results[(name, tag)] = d
            row("P18 orientação (viga 100x10x5)", f"{name} {tag}", "flecha de chapa (mm)", ref, d,
                "secção composta (Euler-Bernoulli)", r, cs=sfn(r))  # fmt: skip
    # The app's own orientation (pedido 20) on the flat slice vs the re-sliced parts.
    info = slice_part(base_stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    case = lc("flexao", [fixed("enc", end_faces(s, 0, -1))], [force("F", end_faces(s, 0, +1), (0, 0, -Fload))])
    for name, rot in (("de_cutelo", (90, 0, 0)), ("em_pe", (0, -90, 0))):
        for edge in (1.0, 0.7):
            r = analyse(info, case, f"orient_{name}_e{edge}", edge=edge, orientation=rot)
            other = analyse(slice_part(variants[name], "padrao"), None, f"n1_e{edge}")
            row("P18 orientação (viga 100x10x5)", f"rodar na app → {name} h={edge}",
                "desloc. máx: app vs fatiado rodado", other["max_displacement_mm"],
                r["max_displacement_mm"], "coerência", r,
                cs_app=sfn(r), cs_fatiado=othesfn(r))  # fmt: skip
    dump(GROUP)

# ======================================================================== P19 ISO 527 dogbone
if want("P19"):
    stl = save(extrude(dogbone_outline(), 4.0), "P19_provete_ISO527_1A")
    info = slice_part(stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    Fx = 300.0
    case = lc("tracao", [fixed("garra", end_faces(s, 0, -1))], [force("F", end_faces(s, 0, +1), (Fx, 0, 0))])
    pr = printed(info)
    rects, meta = flat_rect_section(pr, 10, 4)
    EA = section_props(rects)["EA"]
    E_eff = EA / 40
    mat = pr.material.strength
    sf_ref = tsai_wu_uniaxial(meta["E_wall"] * Fx / EA, mat.Xt, mat.Xc)
    xc = b[:, 0].mean()
    for tag, lvl, edge in (("n1_e2.0", "n1", 2.0), ("n1_e1.0", "n1", 1.0), ("n1_e0.7", "n1", 0.7), ("n2", "n2", 2.0)):
        r = analyse(info, case, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        u1 = F.mean_u([xc - 25.5, b[0, 1], b[0, 2]], [xc - 24.5, b[1, 1], b[1, 2]])[0]
        u2 = F.mean_u([xc + 24.5, b[0, 1], b[0, 2]], [xc + 25.5, b[1, 1], b[1, 2]])[0]
        E_fe = (Fx / 40) / ((u2 - u1) / 50)
        row("P19 provete ISO 527-1A PLA", tag, "módulo aparente no extensómetro (MPa)", E_eff, E_fe,
            "secção composta (EA/A)", r)  # fmt: skip
        row("P19 provete ISO 527-1A PLA", tag, "CS mínimo", sf_ref, sfn(r),
            "Tsai-Wu na parede da zona útil", r,
            onde=r["critical_points"][0]["position_mm"] if r["critical_points"] else "")  # fmt: skip
        if tag == "n2":
            mass_row("P19 provete ISO 527", info, r)
    dump(GROUP)

# ======================================================================== P20 ISO 178 flexure
if want("P20"):
    # ISO 178 section (10 x 4), span 64: the bar is 64 long and rests on its end faces
    # (uz = 0 over each end face, rotation free); ux, uy held on a mid-span bottom strip.
    stl = save(refine(box(64, 10, 4), 1.0), "P20_provete_ISO178")
    info = slice_part(stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    x0, span, Fz = b[0, 0], 64.0, 10.0
    strip = lambda xc: (lambda p: np.abs(p[:, 0] - xc) < 1.01)  # noqa: E731
    xm = x0 + 32
    T = faces_where(s, (0, 0, 1), lambda p: strip(xm)(p) & (p[:, 2] > b[1, 2] - 1e-3))
    Bm = faces_where(s, (0, 0, -1), lambda p: strip(xm)(p) & (p[:, 2] < b[0, 2] + 1e-3))
    case = lc("3pontos", [fixed("A", end_faces(s, 0, -1), (False, False, True)),
                          fixed("B", end_faces(s, 0, +1), (False, False, True)),
                          fixed("meio", Bm, (True, True, False))], [force("F", T, (0, 0, -Fz))])
    pr = printed(info)
    rects, meta = flat_rect_section(pr, 10, 4)
    p = section_props(rects)
    ref = Fz * span**3 / (48 * p["EIy"]) + Fz * span / (4 * (5 / 6) * p["GA"])
    for tag, lvl, edge in (("n1_e1.0", "n1", 1.0), ("n1_e0.7", "n1", 0.7), ("n1_e0.5", "n1", 0.5), ("n2", "n2", 2.0)):
        r = analyse(info, case, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        zc = b[:, 2].mean()
        mid = F.mean_u([xm - 0.5, b[0, 1], zc - 0.5], [xm + 0.5, b[1, 1], zc + 0.5])[2]
        row("P20 provete ISO 178 PLA", tag, "flecha a meio vão (mm)", ref, -mid,
            "secção composta (Timoshenko)", r)  # fmt: skip
    dump(GROUP)

# ======================================================================== P21 cube compression
if want("P21"):
    stl = save(box(20, 20, 20), "P21_cubo_compressao")
    info = slice_part(stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    q = 2.0
    case = lc("compressao", [sliding("z0", end_faces(s, 2, -1)), sliding("x0", end_faces(s, 0, -1)),
                             sliding("y0", end_faces(s, 1, -1))],
              [pressure("p", end_faces(s, 2, +1), q)])  # fmt: skip
    pr = printed(info)
    el = pr.material.elasticity
    tw = wall_thickness(2)
    a_wall = (20 * 20 - (20 - 2 * tw) ** 2) / 400
    Ez_inf = moduli(pr.infill())["Ez"]
    Ez_sol = moduli(pr.solid())["Ez"]
    t_sol = (5 + 3) * 0.2
    E_mid = a_wall * el.E3 + (1 - a_wall) * Ez_inf
    # Upper/lower bounds: middle in parallel; the shells: inside the walls in series.
    shell = a_wall * el.E3 + (1 - a_wall) * Ez_sol
    d_ref = q * (t_sol / shell + (20 - t_sol) / E_mid)
    for tag, lvl, edge in (("n1_e2.0", "n1", 2.0), ("n1_e1.0", "n1", 1.0), ("n1_e0.7", "n1", 0.7), ("n2", "n2", 2.0)):
        r = analyse(info, case, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        uz = F.mean_u([b[0, 0], b[0, 1], b[1, 2] - 0.01], [b[1, 0], b[1, 1], b[1, 2] + 1])[2]
        row("P21 cubo compressão PLA", tag, "encurtamento (mm)", d_ref, -uz,
            "paredes ∥ enchimento, em série com as cascas", r)  # fmt: skip
        if tag == "n2":
            mass_row("P21 cubo PLA", info, r)
    dump(GROUP)

# ======================================================================== P22 PLA thick tube, pressure
if want("P22"):
    stl = ROOT / "pecas" / "P07_tubo_espesso_quarto.stl"
    info = slice_part(stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    ox, oy = b[0, 0], b[0, 1]
    cc = s.triangles_center
    rr = np.hypot(cc[:, 0] - ox, cc[:, 1] - oy)
    radial = np.column_stack([cc[:, 0] - ox, cc[:, 1] - oy]) / rr[:, None]
    inside = np.flatnonzero((np.abs(rr - 10) < 0.3) & ((s.face_normals[:, :2] * radial).sum(1) < -0.9))
    case = lc("pressao", [sliding("x", end_faces(s, 0, -1)), sliding("y", end_faces(s, 1, -1)),
                          sliding("z", end_faces(s, 2, -1))], [pressure("p", inside.tolist(), 2.0)])
    vals = {}
    for tag, lvl, edge in (("n1_e1.5", "n1", 1.5), ("n1_e1.0", "n1", 1.0), ("n1_e0.7", "n1", 0.7), ("n2", "n2", 2.0)):
        r = analyse(info, case, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        pts = F.points
        rp = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
        ids = np.flatnonzero(np.abs(rp - 10) < (0.05 if lvl == "n1" else 0.3))
        ur = ((F.u[ids, 0] * (pts[ids, 0] - ox) + F.u[ids, 1] * (pts[ids, 1] - oy)) / rp[ids]).mean()
        vals[tag] = (ur, r)
    ref = vals["n2"][0]
    for tag, (ur, r) in vals.items():
        row("P22 tubo espesso PLA (pressão)", tag, "u_r interior (mm), ref = N2", ref, ur,
            "coerência N1/N2 (sem fecho analítico)", r, cs=sfn(r))  # fmt: skip
    dump(GROUP)

# ======================================================================== P23 PLA tube torsion
if want("P23"):
    stl = ROOT / "pecas" / "P08_tubo_torcao.stl"
    info = slice_part(stl, "padrao")
    s = surface_of(info["project"])
    b = s.bounds
    ctr = b.mean(axis=0)
    loads, Treal = torque_loads(s, end_faces(s, 2, +1), 2, ctr, 2000.0)
    case = lc("torcao", [fixed("base", end_faces(s, 2, -1))], loads)
    pr = printed(info)
    el = pr.material.elasticity
    tw = wall_thickness(2)
    ro, ri = 10.0, 7.0
    Jp = lambda a, c: math.pi * (a**4 - c**4) / 2  # noqa: E731
    inf = moduli(pr.infill())
    G_inf = 0.5 * (inf["Gxz"] + inf["Gyz"])
    if ro - ri > 2 * tw:
        GJ = el.G13 * (Jp(ro, ro - tw) + Jp(ri + tw, ri)) + G_inf * Jp(ro - tw, ri + tw)
    else:
        GJ = el.G13 * Jp(ro, ri)
    for tag, lvl, edge in (("n1_e1.2", "n1", 1.2), ("n1_e0.8", "n1", 0.8), ("n2", "n2", 2.0)):
        r = analyse(info, case, tag, level=lvl, edge=edge)
        F = Fields(r["_fields"])
        z0 = b[0, 2]
        th1 = F.rotation_about(2, [b[0, 0], b[0, 1], z0 + 30], [b[1, 0], b[1, 1], z0 + 31.5], ctr)
        th2 = F.rotation_about(2, [b[0, 0], b[0, 1], z0 + 70], [b[1, 0], b[1, 1], z0 + 71.5], ctr)
        row("P23 tubo à torção PLA (em pé)", tag, "taxa de torção (rad/m)", Treal / GJ * 1e3,
            (th2 - th1) / 40 * 1e3, "secção composta (G13 nas paredes)", r,
            cs=sfn(r))  # fmt: skip
    dump(GROUP)

print("feito", len(ROWS))

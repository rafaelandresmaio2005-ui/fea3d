"""Group A: isotropic reference material, solid print -> closed-form solutions.

Isolates the FEA3D chain (3MF -> regions -> fTetWild -> P2 solve -> stresses) from the
print anisotropy: E = 3000 MPa, nu = 0.3 everywhere.
"""

import math
import sys

import numpy as np
import trimesh

from fealib import *  # noqa: F403

E, NU, G = ISO_E, ISO_NU, ISO_G
K = 5 / 6
write_materials()
ONLY = set(sys.argv[1:])
GROUP = "a" + ("_" + "_".join(sorted(ONLY)) if ONLY else "")


def want(name):
    return not ONLY or any(name.startswith(o) for o in ONLY)


def solid(stl, variant="macico", extra=None):
    return slice_part(stl, variant, {**MACICO, **(extra or {})})


# ----------------------------------------------------------------- P01 cantilever, convergence
if want("P01"):
    stl = save(box(100, 10, 10), "P01_viga_quadrada")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    case = lc("flexao_z", [fixed("enc", end_faces(s, 0, -1))],
              [force("F", end_faces(s, 0, +1), (0, 0, -10))])  # fmt: skip
    I = 10 * 10**3 / 12
    ref = 10 * 100**3 / (3 * E * I) + 10 * 100 / (K * G * 100)
    xm = b[:, 0].mean()
    sig_ref = 10 * 50 * 4.0 / I  # at x = L/2, z = +4 from the axis (top fibre zone)
    for order in (1, 2):
        for edge in ((5, 3, 2, 1.5, 1.0, 0.7) if order == 2 else (3, 2, 1.5, 1.0, 0.7)):
            r = analyse(info, case, f"o{order}_e{edge}", material="iso", edge=edge, order=order)
            F = Fields(r["_fields"])
            tip = F.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])
            row("P01 viga quadrada", f"P{order} h={edge}", "flecha na ponta (mm)", ref, -tip[2],
                "Timoshenko", r, edge=edge, order=order)  # fmt: skip
            zc = b[:, 2].mean()
            sx = F.stress([xm - 3, b[0, 1], zc + 3], [xm + 3, b[1, 1], zc + 5], 0)
            row("P01 viga quadrada", f"P{order} h={edge}", "sxx a L/2, fibra sup. (MPa)",
                sig_ref, sx, "Euler-Bernoulli (M c/I)", r, edge=edge, order=order)  # fmt: skip
    # 100 % sparse infill instead of walls/shells: the extrapolated RVE table.
    info100 = slice_part(stl, "infill100", {"sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag"})
    s1 = surface_of(info100["project"])
    case1 = lc("flexao_z", [fixed("enc", end_faces(s1, 0, -1))],
               [force("F", end_faces(s1, 0, +1), (0, 0, -10))])  # fmt: skip
    r = analyse(info100, case1, "o2_e1.0", material="iso", edge=1.0)
    b1 = s1.bounds
    F = Fields(r["_fields"])
    tip = F.mean_u([b1[1, 0] - 0.01, b1[0, 1], b1[0, 2]], [b1[1, 0] + 1, b1[1, 1], b1[1, 2]])
    row("P01 viga quadrada", "infill 100% (2 paredes)", "flecha na ponta (mm)", ref, -tip[2],
        "Timoshenko", r, notas="; ".join(r["notes"]))  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P02 rectangular, 2 cases
if want("P02"):
    stl = save(box(100, 10, 5), "P02_viga_retangular")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    sup = [fixed("enc", end_faces(s, 0, -1))]
    tipf = end_faces(s, 0, +1)
    cases = [lc("Fz", sup, [force("F", tipf, (0, 0, -5))]),
             lc("Fy", sup, [force("F", tipf, (0, 10, 0))])]  # fmt: skip
    Iy, Iz = 10 * 5**3 / 12, 5 * 10**3 / 12
    refs = {"Fz": 5 * 100**3 / (3 * E * Iy) + 5 * 100 / (K * G * 50),
            "Fy": 10 * 100**3 / (3 * E * Iz) + 10 * 100 / (K * G * 50)}  # fmt: skip
    r = analyse(info, cases, "o2_e1.0", material="iso", edge=1.0)
    for k, name in enumerate(("Fz", "Fy")):
        F = Fields(str(Path(r["_fields"]).parent / "cases" / f"{k + 1:02d}" / "fields.vtu"))
        tip = F.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])
        comp = 2 if name == "Fz" else 1
        row("P02 viga retangular", f"caso {name} (2 casos num pedido)", "flecha na ponta (mm)",
            refs[name], abs(tip[comp]), "Timoshenko", r)  # fmt: skip
    # Same cases as separate requests: must give the same numbers.
    for k, case in enumerate(cases):
        r1 = analyse(info, case, f"o2_e1.0_so_{case.name}", material="iso", edge=1.0)
        both = yaml.safe_load((Path(r["_fields"]).parent / "cases" / f"{k + 1:02d}" /
                               "results.yaml").read_text())  # fmt: skip
        row("P02 viga retangular", f"{case.name}: sozinho vs 2 casos", "desloc. máx. (mm)",
            both["max_displacement_mm"], r1["max_displacement_mm"], "coerência", r1)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P03 tension bar, exact
if want("P03"):
    stl = save(box(80, 10, 10), "P03_barra_tracao")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    case = lc("tracao",
              [sliding("x0", end_faces(s, 0, -1)), sliding("y0", end_faces(s, 1, -1)),
               sliding("z0", end_faces(s, 2, -1))],
              [force("F", end_faces(s, 0, +1), (1000, 0, 0))])  # fmt: skip
    for edge in (3.0, 2.0):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        F = Fields(r["_fields"])
        ux = F.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])[0]
        uy = F.mean_u([b[0, 0], b[1, 1] - 0.01, b[0, 2]], [b[1, 0], b[1, 1] + 1, b[1, 2]])[1]
        row("P03 barra tração", f"h={edge}", "alongamento (mm)", 1000 * 80 / (E * 100), ux,
            "exata (FL/EA)", r)  # fmt: skip
        row("P03 barra tração", f"h={edge}", "contração lateral (mm)",
            -NU * 1000 / (E * 100) * 10,
            uy, "exata (nu)", r)  # fmt: skip
        row("P03 barra tração", f"h={edge}", "sxx máx (MPa)", 10.0, r["max_von_mises_mpa"],
            "exata (F/A) — von Mises máx", r)  # fmt: skip
        row("P03 barra tração", f"h={edge}", "CS Tsai-Wu nominal", 5.0,
            sfn(r), "exata (50/10)", r)  # fmt: skip
    # Linearity: twice the force, half the safety factor.
    case2 = case.model_copy(update={"loads": (force("F", end_faces(s, 0, +1), (2000, 0, 0)),)})
    r2 = analyse(info, case2, "o2_e3.0_2x", material="iso", edge=3.0)
    row("P03 barra tração", "força x2", "CS Tsai-Wu nominal", 2.5,
        sfn(r2), "linearidade", r2)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P04 three-point bending
if want("P04"):
    # Simply supported by the end faces (uz = 0 on the whole end face: rotation free, a
    # shear diaphragm); ux, uy held on a bottom strip at mid-span (symmetry plane).
    stl = save(refine(box(120, 12, 8), 1.0), "P04_viga_3pontos")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    x0 = b[0, 0]
    strip = lambda xc: (lambda p: np.abs(p[:, 0] - xc) < 1.01)  # noqa: E731
    top = faces_where(s, (0, 0, 1), lambda p: strip(x0 + 60)(p) & (p[:, 2] > b[1, 2] - 1e-3))
    bot = faces_where(s, (0, 0, -1), lambda p: strip(x0 + 60)(p) & (p[:, 2] < b[0, 2] + 1e-3))
    case = lc("3pontos", [fixed("A", end_faces(s, 0, -1), (False, False, True)),
                          fixed("B", end_faces(s, 0, +1), (False, False, True)),
                          fixed("meio", bot, (True, True, False))],
              [force("F", top, (0, 0, -50))])  # fmt: skip
    I = 12 * 8**3 / 12
    L = 120.0
    ref = 50 * L**3 / (48 * E * I) + 50 * L / (4 * K * G * 96)
    for edge in (2.0, 1.0):
        r = analyse(info, case, f"o2_e{edge}_diafragma", material="iso", edge=edge)
        F = Fields(r["_fields"])
        zc = b[:, 2].mean()
        mid = F.mean_u([x0 + 59.5, b[0, 1], zc - 0.6], [x0 + 60.5, b[1, 1], zc + 0.6])[2]
        row("P04 flexão 3 pontos", f"h={edge}", "flecha a meio vão (mm)", ref, -mid,
            "Timoshenko (apoios de diafragma nas topos)", r)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P05/P06 plates with a hole


def hole_plate(name, d, W=40.0, L=100.0, t=3.0, F=1200.0, edges=(1.0, 0.7)):
    plate = box(L, W, t)
    hole = trimesh.creation.cylinder(radius=d / 2, height=t * 3, sections=96)
    stl = save(boolean("difference", plate, hole), name)
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    case = lc("tracao", [fixed("x0", end_faces(s, 0, -1), (True, True, False)),
                         sliding("z0", end_faces(s, 2, -1))],
              [force("F", end_faces(s, 0, +1), (F, 0, 0))])  # fmt: skip
    beta = d / W
    kt = 3.00 - 3.13 * beta + 3.66 * beta**2 - 1.53 * beta**3  # Pilkey/Peterson, net section
    snet = F / ((W - d) * t)
    ref_peak = kt * snet
    for edge in edges:
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        xc, yc = b[:, 0].mean(), b[:, 1].mean()
        cc = Fi.centres
        rho = np.hypot(cc[:, 0] - xc, cc[:, 1] - yc)
        near = (np.abs(cc[:, 0] - xc) < max(0.8 * edge, 0.5)) & (rho < d / 2 + 4)
        sx = Fi.cell["stress_global"][near, 0]
        dist = rho[near] - d / 2
        coef = np.polyfit(dist, sx, 2)
        peak_fit = float(np.polyval(coef, 0.0))
        peak_el = float(sx.max())
        row(name, f"h={edge}", "sxx pico no furo, extrapolado (MPa)", ref_peak, peak_fit,
            f"Peterson/Pilkey Kt={kt:.3f}", r, edge=edge)  # fmt: skip
        row(name, f"h={edge}", "sxx do elemento mais carregado (MPa)", ref_peak, peak_el,
            f"Peterson/Pilkey Kt={kt:.3f}", r, edge=edge)  # fmt: skip
        far = Fi.stress([b[0, 0] + 15, b[0, 1], b[0, 2]], [b[0, 0] + 25, b[1, 1], b[1, 2]], 0)
        row(name, f"h={edge}", "sxx longe do furo (MPa)", F / (W * t), far, "exata (F/A)", r)


if want("P05"):
    hole_plate("P05_placa_furo_d10", 10.0)
    dump(GROUP)
if want("P06"):
    hole_plate("P06_placa_furo_d20", 20.0)
    dump(GROUP)

# ----------------------------------------------------------------- P07 thick cylinder (quarter)
if want("P07"):
    ri, ro, hgt, p = 10.0, 20.0, 10.0, 10.0
    outer = trimesh.creation.cylinder(radius=ro, height=hgt, sections=128)
    inner = trimesh.creation.cylinder(radius=ri, height=hgt * 2, sections=128)
    quad = box(ro + 2, ro + 2, hgt * 2, center=((ro + 2) / 2, (ro + 2) / 2, 0))
    q = boolean("intersection", boolean("difference", outer, inner), quad)
    stl = save(q, "P07_tubo_espesso_quarto")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    ox, oy = b[0, 0], b[0, 1]  # the axis is at the box corner
    cc = s.triangles_center
    rr = np.hypot(cc[:, 0] - ox, cc[:, 1] - oy)
    nrm = s.face_normals
    radial = np.column_stack([cc[:, 0] - ox, cc[:, 1] - oy]) / rr[:, None]
    inside = np.flatnonzero((np.abs(rr - ri) < 0.3) & ((nrm[:, :2] * radial).sum(1) < -0.9))
    case = lc("pressao", [sliding("x", end_faces(s, 0, -1)), sliding("y", end_faces(s, 1, -1)),
                          sliding("z", end_faces(s, 2, -1))],
              [pressure("p", inside.tolist(), p)])  # fmt: skip
    A = p * ri**2 / (ro**2 - ri**2)
    for edge in (1.5, 1.0, 0.7):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        pts = Fi.points
        rp = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy)
        ids = np.flatnonzero(np.abs(rp - ri) < 0.05)
        ur = ((Fi.u[ids, 0] * (pts[ids, 0] - ox) + Fi.u[ids, 1] * (pts[ids, 1] - oy)) / rp[ids])
        st_i = A * (1 + ro**2 / ri**2)
        row("P07 tubo espesso (Lamé)", f"h={edge}", "u_r no raio interior (mm)",
            ri / E * (st_i + NU * p), ur.mean(), "Lamé (pontas livres, exata)", r)  # fmt: skip
        c3 = Fi.centres
        rc = np.hypot(c3[:, 0] - ox, c3[:, 1] - oy)
        th = np.arctan2(c3[:, 1] - oy, c3[:, 0] - ox)
        sg = Fi.cell["stress_global"]
        c2, s2 = np.cos(th), np.sin(th)
        s_tt = sg[:, 0] * s2**2 + sg[:, 1] * c2**2 - 2 * sg[:, 5] * s2 * c2
        band = np.abs(rc - 15) < 0.75
        row("P07 tubo espesso (Lamé)", f"h={edge}", "sigma_theta a r=15 (MPa)",
            A * (1 + ro**2 / 15**2), s_tt[band].mean(), "Lamé", r)  # fmt: skip
        nearin = rc < ri + 3
        coef = np.polyfit(rc[nearin] - ri, s_tt[nearin], 2)
        row("P07 tubo espesso (Lamé)", f"h={edge}", "sigma_theta no raio int., extrap. (MPa)",
            st_i, float(np.polyval(coef, 0)), "Lamé", r)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P08 tube torsion
if want("P08"):
    ro, ri, L, T = 10.0, 7.0, 100.0, 5000.0
    tube = boolean("difference", trimesh.creation.cylinder(radius=ro, height=L, sections=96),
                   trimesh.creation.cylinder(radius=ri, height=L * 2, sections=96))  # fmt: skip
    stl = save(tube, "P08_tubo_torcao")  # standing: axis z
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    ctr = b.mean(axis=0)
    topf = end_faces(s, 2, +1)
    loads, Treal = torque_loads(s, topf, 2, ctr, T)
    case = lc("torcao", [fixed("base", end_faces(s, 2, -1))], loads)
    J = math.pi * (ro**4 - ri**4) / 2
    for edge in (2.0, 1.2):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        z0 = b[0, 2]
        th1 = Fi.rotation_about(2, [b[0, 0], b[0, 1], z0 + 30], [b[1, 0], b[1, 1], z0 + 31], ctr)
        th2 = Fi.rotation_about(2, [b[0, 0], b[0, 1], z0 + 70], [b[1, 0], b[1, 1], z0 + 71], ctr)
        rate = (th2 - th1) / 40
        row("P08 tubo à torção", f"h={edge}", "taxa de torção (rad/m)", Treal / (G * J) * 1e3,
            rate * 1e3, "Saint-Venant (T/GJ)", r, torque_aplicado=Treal)  # fmt: skip
        c3 = Fi.centres
        mid = (c3[:, 2] > z0 + 40) & (c3[:, 2] < z0 + 60)
        rc = np.hypot(c3[:, 0] - ctr[0], c3[:, 1] - ctr[1])
        outer_band = mid & (rc > ro - 1.0)
        th = np.arctan2(c3[:, 1] - ctr[1], c3[:, 0] - ctr[0])
        sg = Fi.cell["stress_global"]
        tau = -sg[:, 4] * np.sin(th) + sg[:, 3] * np.cos(th)  # tau_theta_z
        rmean = rc[outer_band].mean()
        row("P08 tubo à torção", f"h={edge}", f"tau na casca ext. (r={rmean:.2f}) (MPa)",
            Treal * rmean / J, abs(tau[outer_band].mean()), "Saint-Venant (T r/J)", r)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P09 square bar torsion
if want("P09"):
    a, L, T = 12.0, 120.0, 5000.0
    stl = save(refine(box(a, a, L), 1.5), "P09_barra_quadrada_torcao")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    ctr = b.mean(axis=0)
    loads, Treal = torque_loads(s, end_faces(s, 2, +1), 2, ctr, T)
    case = lc("torcao", [fixed("base", end_faces(s, 2, -1))], loads)
    k1, k2 = 0.1406, 0.208  # Roark / Timoshenko & Goodier, a/b = 1
    for edge in (2.0, 1.2):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        z0 = b[0, 2]
        th1 = Fi.rotation_about(2, [b[0, 0], b[0, 1], z0 + 40], [b[1, 0], b[1, 1], z0 + 41], ctr)
        th2 = Fi.rotation_about(2, [b[0, 0], b[0, 1], z0 + 80], [b[1, 0], b[1, 1], z0 + 81], ctr)
        row("P09 barra quadrada à torção", f"h={edge}", "taxa de torção (rad/m)",
            Treal / (k1 * G * a**4) * 1e3, (th2 - th1) / 40 * 1e3,
            "Saint-Venant, k1=0,1406", r)  # fmt: skip
        c3 = Fi.centres
        mid = (c3[:, 2] > z0 + 50) & (c3[:, 2] < z0 + 70)
        face_mid = mid & (np.abs(c3[:, 1] - ctr[1]) < 1.0) & (c3[:, 0] > b[1, 0] - 3)
        sg = Fi.cell["stress_global"]
        coef = np.polyfit(b[1, 0] - c3[face_mid, 0], np.abs(sg[face_mid, 3]), 2)
        row("P09 barra quadrada à torção", f"h={edge}", "tau máx a meio da face, extrap. (MPa)",
            Treal / (k2 * a**3), float(np.polyval(coef, 0)), "Saint-Venant, k2=0,208", r)
    dump(GROUP)

# ----------------------------------------------------------------- P10 clamped circular plate
if want("P10"):
    a, t, q = 40.0, 4.0, 0.1
    disc = trimesh.creation.cylinder(radius=a, height=t, sections=160)
    stl = save(disc, "P10_placa_circular")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    ctr = b.mean(axis=0)
    nrm = s.face_normals
    side = np.flatnonzero(np.abs(nrm[:, 2]) < 0.1).tolist()
    case = lc("pressao", [fixed("borda", side)], [pressure("q", end_faces(s, 2, +1), q)])
    D = E * t**3 / (12 * (1 - NU**2))
    w_k = q * a**4 / (64 * D)
    w_m = w_k + q * a**2 / (4 * K * G * t)
    for edge in (2.0, 1.4, 1.0):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        w = Fi.mean_u([ctr[0] - 1, ctr[1] - 1, b[0, 2]], [ctr[0] + 1, ctr[1] + 1, b[1, 2]])[2]
        row("P10 placa circular encastrada", f"h={edge}", "flecha central (mm)", w_m, -w,
            "Mindlin (Kirchhoff + corte)", r, kirchhoff=w_k)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P11 ring, diametral load
if want("P11"):
    Rm, tr, wz, P = 30.0, 4.0, 8.0, 20.0
    ring = boolean("difference",
                   trimesh.creation.cylinder(radius=Rm + tr / 2, height=wz, sections=180),
                   trimesh.creation.cylinder(radius=Rm - tr / 2, height=wz * 2, sections=180))
    stl = save(ring, "P11_anel_compressao")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    ctr = b.mean(axis=0)
    cc = s.triangles_center - ctr
    ang = np.degrees(np.arctan2(cc[:, 1], cc[:, 0]))
    rr = np.hypot(cc[:, 0], cc[:, 1])
    outer_f = rr > Rm + tr / 2 - 0.2
    topp = np.flatnonzero(outer_f & (np.abs(ang - 90) < 6)).tolist()
    botp = np.flatnonzero(outer_f & (np.abs(ang + 90) < 6)).tolist()
    case = lc("diametral", [fixed("baixo", botp)], [force("P", topp, (0, -P, 0))])
    I = wz * tr**3 / 12
    ref = 0.1366 * P * Rm**3 / (E * I)
    for edge in (1.5, 1.0):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        ro_ = Rm + tr / 2
        right = Fi.mean_u([ctr[0] + ro_ - 0.3, ctr[1] - 1, b[0, 2]], [b[1, 0] + 1, ctr[1] + 1, b[1, 2]])
        left = Fi.mean_u([b[0, 0] - 1, ctr[1] - 1, b[0, 2]], [ctr[0] - ro_ + 0.3, ctr[1] + 1, b[1, 2]])
        row("P11 anel compressão diametral", f"h={edge}", "aumento do diâmetro horiz. (mm)",
            ref, right[0] - left[0], "anel fino (Roark), R/t=7,5", r)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P12 standing tube cantilever
if want("P12"):
    ro, ri, L, Fx = 8.0, 6.0, 100.0, 10.0
    tube = boolean("difference", trimesh.creation.cylinder(radius=ro, height=L, sections=96),
                   trimesh.creation.cylinder(radius=ri, height=L * 2, sections=96))  # fmt: skip
    stl = save(tube, "P12_tubo_flexao_em_pe")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    case = lc("flexao", [fixed("base", end_faces(s, 2, -1))], [force("F", end_faces(s, 2, +1), (Fx, 0, 0))])
    I = math.pi * (ro**4 - ri**4) / 4
    A = math.pi * (ro**2 - ri**2)
    m = ri / ro
    kt = 6 * (1 + NU) * (1 + m**2) ** 2 / ((7 + 6 * NU) * (1 + m**2) ** 2 + (20 + 12 * NU) * m**2)
    ref = Fx * L**3 / (3 * E * I) + Fx * L / (kt * G * A)
    for edge in (2.0, 1.2):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        tip = Fi.mean_u([b[0, 0], b[0, 1], b[1, 2] - 0.01], [b[1, 0], b[1, 1], b[1, 2] + 1])
        row("P12 tubo em pé à flexão", f"h={edge}", "flecha no topo (mm)", ref, tip[0],
            f"Timoshenko (kappa tubo={kt:.3f})", r)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P13 I-beam cantilever
if want("P13"):
    L, h, bf, tf, tw, Fz = 120.0, 20.0, 12.0, 2.5, 2.5, 20.0
    web = box(L, tw, h - 2 * tf, center=(0, 0, 0))
    fl1 = box(L, bf, tf, center=(0, 0, -(h - tf) / 2))
    fl2 = box(L, bf, tf, center=(0, 0, (h - tf) / 2))
    beam = boolean("union", web, fl1, fl2)
    stl = save(beam, "P13_viga_I")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    case = lc("flexao", [fixed("enc", end_faces(s, 0, -1))], [force("F", end_faces(s, 0, +1), (0, 0, -Fz))])
    I = (bf * h**3 - (bf - tw) * (h - 2 * tf) ** 3) / 12
    ref = Fz * L**3 / (3 * E * I) + Fz * L / (G * tw * h)
    for edge in (2.0, 1.2):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        tip = Fi.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])
        row("P13 viga I", f"h={edge}", "flecha na ponta (mm)", ref, -tip[2],
            "Timoshenko (corte na alma)", r)  # fmt: skip
        xm = b[:, 0].mean()
        sx = Fi.stress([xm - 4, b[0, 1], b[1, 2] - tf], [xm + 4, b[1, 1], b[1, 2]], 0)
        zf = h / 2 - tf / 2
        row("P13 viga I", f"h={edge}", "sxx no banzo sup. a L/2 (MPa)", Fz * L / 2 * zf / I, sx,
            "Euler-Bernoulli", r)  # fmt: skip
    dump(GROUP)

# ----------------------------------------------------------------- P14 deep cantilever
if want("P14"):
    L, bb, h, Fz = 30.0, 10.0, 15.0, 100.0
    stl = save(box(L, bb, h), "P14_viga_curta")
    info = solid(stl)
    s = surface_of(info["project"])
    b = s.bounds
    case = lc("flexao", [fixed("enc", end_faces(s, 0, -1))], [force("F", end_faces(s, 0, +1), (0, 0, -Fz))])
    I = bb * h**3 / 12
    ref = Fz * L**3 / (3 * E * I) + Fz * L / (K * G * bb * h)
    for edge in (1.5, 1.0, 0.7):
        r = analyse(info, case, f"o2_e{edge}", material="iso", edge=edge)
        Fi = Fields(r["_fields"])
        tip = Fi.mean_u([b[1, 0] - 0.01, b[0, 1], b[0, 2]], [b[1, 0] + 1, b[1, 1], b[1, 2]])
        row("P14 viga curta (L/h=2)", f"h={edge}", "flecha na ponta (mm)", ref, -tip[2],
            "Timoshenko (encastramento 3D não incluído)", r)  # fmt: skip
    dump(GROUP)

print("feito", len(ROWS))

from fealib import *
from composite import *
stl = ROOT/"pecas"/"P01_viga_quadrada.stl"
info = slice_part(stl, "padrao")
s = surface_of(info["project"])
case = lc("flexao", [fixed("enc", end_faces(s, 0, -1))], [force("F", end_faces(s, 0, +1), (0, 0, -10))])
b = s.bounds
pr = Print("pla"); rects,_ = flat_rect_section(pr,10,10); p = section_props(rects)
ref = timoshenko_cantilever(10,100,p["EIy"],p["GA"])
for e in (3.0, 2.0, 1.5, 1.0):
    r = analyse(info, case, f"n1_e{e}_v2", edge=e)
    F = Fields(r["_fields"]); d = -F.mean_u([b[1,0]-0.01,b[0,1],b[0,2]],[b[1,0]+1,b[1,1],b[1,2]])[2]
    old = yaml.safe_load(open(ROOT/f"resultados/{info['name']}/n1_e{e}/results.yaml"))
    print(e, "ref", round(ref,3), "antes", round(old["max_displacement_mm"],3), old["safety_factor"]["nominal"], "depois", round(d,3), r["max_displacement_mm"], r["safety_factor"]["nominal"], "massa", r["mass_g"], old["mass_g"], info["slicer_grams"], r["_seconds"], flush=True)

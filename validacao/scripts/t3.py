from fealib import *
from composite import *
pr = Print("pla", pattern="grid", density=0.15)
rects, info = flat_rect_section(pr, 10, 10)
p = section_props(rects); print(info, p)
print("EB", 10*100**3/(3*p["EIy"]), "Timo", timoshenko_cantilever(10,100,p["EIy"],p["GA"]))
print("infill local note", pr.infill_local()[1]); print(moduli(pr.infill()))
for d in (0.8, 1.0):
    q = Print("pla", pattern="grid", density=d); print(d, moduli(q.infill_local()[0]), q.infill_local()[1], moduli(q.C))

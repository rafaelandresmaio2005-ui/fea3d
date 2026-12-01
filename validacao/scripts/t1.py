import time, numpy as np
from fealib import *
from fea3d.core.schemas.loads import LoadCase, FixedSupport, ForceLoad
stl = ROOT/"pecas"/"A01_viga_quadrada.stl"
info = slice_part(stl, "padrao")
s = surface_of(info["project"]); b = s.bounds
left = faces_where(s, (-1,0,0), lambda c: c[:,0] < b[0,0]+1e-3)
right = faces_where(s, (1,0,0), lambda c: c[:,0] > b[1,0]-1e-3)
case = LoadCase(name="flexao", supports=(FixedSupport(name="enc", faces=tuple(left)),), loads=(ForceLoad(name="F", faces=tuple(right), force=(0,0,-10)),))
r = analyse(info, case, "pla_n1_e2", material="pla", edge=2.0)
print("N1", r["_seconds"], r["max_displacement_mm"], r["mass_g"], info["slicer_grams"], r["safety_factor"], r["notes"])
r = analyse(info, case, "pla_n2", material="pla", level="n2")
print("N2", r["_seconds"], r["max_displacement_mm"], r["mass_g"], r["safety_factor"], r["notes"])

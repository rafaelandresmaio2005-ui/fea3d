import time
from fealib import *
from fea3d.core.schemas.loads import LoadCase, FixedSupport, ForceLoad
write_materials()
stl = save(box(100,10,10), "A01_viga_quadrada")
info = slice_part(stl, "macico", {"wall_loops": 40, "top_shell_layers": 60, "bottom_shell_layers": 60, "top_shell_thickness": 0})
print(info)
s = surface_of(info["project"]); b = s.bounds; print(b)
left = faces_where(s, (-1,0,0), lambda c: c[:,0] < b[0,0]+1e-3)
right = faces_where(s, (1,0,0), lambda c: c[:,0] > b[1,0]-1e-3)
case = LoadCase(name="flexao", supports=(FixedSupport(name="enc", faces=tuple(left)),), loads=(ForceLoad(name="F", faces=tuple(right), force=(0,0,-10)),))
for e in (2.0,):
    r = analyse(info, case, f"iso_e{e}", material="iso", edge=e)
    print(e, r["_seconds"], r["max_displacement_mm"], r["inputs"]["mesh"], r["notes"])

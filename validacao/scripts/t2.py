import numpy as np
from fealib import *
F = Fields(str(ROOT/"resultados/A01_viga_quadrada__padrao/pla_n1_e2/fields.vtu"))
reg = F.cell["region"]; c = F.centres
x0 = c[:,0].min(); 
mid = (c[:,0] > c[:,0].mean()-10) & (c[:,0] < c[:,0].mean()+10)
for r in (1,2,3):
    sel = mid & (reg==r)
    print(r, sel.sum(), "z range", c[sel,2].min().round(2) if sel.any() else None, c[sel,2].max().round(2) if sel.any() else None, "y range", c[sel,1].min().round(2) if sel.any() else None, c[sel,1].max().round(2) if sel.any() else None)
print("axis_1 of walls sample", F.cell["axis_1"][mid & (reg==1)][:5])
print("axis_1 of solid sample", F.cell["axis_1"][mid & (reg==2)][:5])

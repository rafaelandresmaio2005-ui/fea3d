from fealib import *
import shutil
info = json.loads((ROOT/'fatiado/P02_viga_retangular__macico/slice.json').read_text())
s = surface_of(info["project"])
sup = [fixed("enc", end_faces(s, 0, -1))]; tipf = end_faces(s, 0, +1)
cases = [lc("Fz", sup, [force("F", tipf, (0, 0, -5))]), lc("Fy", sup, [force("F", tipf, (0, 10, 0))])]
for k in range(2):
    t = f"repro{k}"; shutil.rmtree(ROOT/'resultados'/info['name']/t, ignore_errors=True)
    r = analyse(info, cases, t, material="iso", edge=1.0)
    for c in ("01","02"):
        y = yaml.safe_load((ROOT/'resultados'/info['name']/t/'cases'/c/'results.yaml').read_text())
        print(k, c, y["max_displacement_mm"], y["equilibrium_error"], y["notes"])

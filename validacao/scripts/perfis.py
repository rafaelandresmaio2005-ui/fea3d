"""Dump the resolved Bambu Studio presets (P2S, 0.20 Standard, Generic PLA) as full JSON."""
import json, sys
from pathlib import Path
from fea3d.core.slicer.profiles import installed_libraries

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
lib = installed_libraries()["bambu"]
names = {"machine": "Bambu Lab P2S 0.4 nozzle", "process": "0.20mm Standard @BBL P2S",
         "filament": "Generic PLA @BBL P2S"}
for kind, name in names.items():
    r = lib.resolve(kind, name)
    data = dict(r.values)
    data.update({"type": kind, "name": name, "from": "system", "instantiation": "true"})
    (out / f"{kind}.json").write_text(json.dumps(data, indent=1))
    print(kind, " -> ".join(r.chain), len(data))

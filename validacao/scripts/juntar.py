import json, re, glob
from pathlib import Path
R = Path("../resultados")
rows = {}
KNOWN = set()
for src in glob.glob("grupo_*.py"):
    KNOWN |= set(re.findall(r'(?:row|study|mass_row)\(\s*f?"([^"{]+)"', open(src).read()))
KNOWN |= {"P15 enchimento %d%% %s" % (d, l) for d in (5,10,15,25,40,60,80,100) for l in ("N1","N2")}
KNOWN = sorted(KNOWN, key=len, reverse=True)
pat = re.compile(r"^  (.*?) ref=(\S+) fea=(\S+) desvio=(\S+)%$")
for f in sorted(R.glob("log_*.txt")):
    for line in f.read_text(errors="ignore").splitlines():
        m = pat.match(line)
        if not m: continue
        left = m.group(1)
        peca = next((k for k in KNOWN if left.startswith(k + " ")), None)
        if peca is None:
            parts = [p for p in re.split(r"\s{2,}", left.strip()) if p]
            peca, rest = parts[0], left[len(parts[0]):]
        else:
            rest = left[len(peca):]
        rest = rest.strip()
        # cenario padded to 28, grandeza to 34
        bits = [p for p in re.split(r"\s{2,}", rest) if p]
        if len(bits) >= 2:
            cen, gr = bits[0], " ".join(bits[1:])
        else:
            cen, gr = rest[:28].strip(), rest[28:].strip()
        rows[(peca, cen, gr)] = dict(peca=peca, cenario=cen, grandeza=gr, ref=float(m.group(2)), fea=float(m.group(3)), desvio_pct=float(m.group(4)), ref_tipo="", fonte=f.name)
for f in sorted(R.glob("linhas_*.json")):
    for r in json.loads(f.read_text()):
        rows[(r["peca"], r["cenario"], r["grandeza"])] = {**r, "fonte": f.name}
out = list(rows.values())
json.dump(out, open(R/"todas_linhas.json","w"), indent=1, default=float, ensure_ascii=False)
print(len(out))
from collections import Counter
print(Counter(r["peca"].split()[0] for r in out))

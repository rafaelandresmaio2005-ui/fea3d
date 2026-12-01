"""Join all rows (linhas_*.json) into one CSV and a Markdown summary per part."""

import csv
import glob
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows, seen = [], set()
for f in sorted(glob.glob(str(ROOT / "resultados" / "linhas_*.json"))):
    v2 = f.endswith("_v2.json")
    for r in json.loads(Path(f).read_text()):
        key = (r["peca"], r["cenario"], r["grandeza"], v2)
        if key in seen:
            continue
        seen.add(key)
        r["versao"] = "depois" if v2 else "antes"
        rows.append(r)
cols = ["versao", "peca", "cenario", "grandeza", "ref", "fea", "desvio_pct", "ref_tipo",
        "nivel", "elementos", "segundos"]  # fmt: skip
with open(ROOT / "relatorio_desvios.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(len(rows), "linhas")


def fmt(x):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:.4g}"


md = []
for version in ("antes", "depois"):
    sub = [r for r in rows if r["versao"] == version]
    if not sub:
        continue
    md.append(f"\n## {version}\n")
    peca = None
    for r in sub:
        if r["ref_tipo"] == "registo":
            continue
        if r["peca"] != peca:
            peca = r["peca"]
            md.append(f"\n### {peca}\n\n| cenário | grandeza | referência | FEA3D | desvio | tipo de referência |\n|---|---|---|---|---|---|")
        d = r["desvio_pct"]
        md.append(f"| {r['cenario']} | {r['grandeza']} | {fmt(r['ref'])} | {fmt(r['fea'])} | "
                  f"{'—' if d is None or not math.isfinite(d) else f'{d:+.1f} %'} | {r['ref_tipo']} |")
(ROOT / "relatorio_tabelas.md").write_text("\n".join(md), encoding="utf-8")

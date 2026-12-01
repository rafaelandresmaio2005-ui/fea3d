"""Critérios de sucesso verificáveis: estado da app e ficheiros escritos, sem LLM a julgar.

Cada critério de tasks.json é {"tipo": ..., parâmetros}. Uma tarefa tem sucesso quando
todos passam. Os que precisam da resposta final do agente (por exemplo o fator de
segurança lido no ecrã) só se avaliam quando ele diz que acabou.
"""

from __future__ import annotations

import re
from pathlib import Path


class Context:
    def __init__(self, window, sandbox, started: float, preexisting: set[Path]):
        self.window = window
        self.sandbox = sandbox
        self.started = started
        self.preexisting = preexisting

    def new_files(self, pattern: str) -> list[Path]:
        return [
            p
            for p in self.sandbox.workspace.rglob(pattern)
            if p not in self.preexisting and p.stat().st_mtime >= self.started - 1
        ]

    def all_items(self):
        return [item for case in self.window.load_panel.cases for item in case.items]

    def latest_results(self) -> Path | None:
        files = sorted(
            self.sandbox.workspace.rglob("results.yaml"), key=lambda p: p.stat().st_mtime
        )
        return files[-1] if files else None


def _numbers(text: str) -> list[float]:
    return [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", text or "")]


def _min_safety(results: Path) -> float | None:
    import yaml

    data = yaml.safe_load(results.read_text(encoding="utf-8"))
    sf = data.get("safety_factor") or {}
    if sf.get("nominal") is not None:
        return float(sf["nominal"])
    points = [p["safety_factor"] for p in data.get("critical_points", []) if p.get("safety_factor")]
    return min(points) if points else None


def check(criterion: dict, ctx: Context, answer: str | None) -> tuple[bool | None, str]:
    """(passou, explicação). ``None`` quando ainda não se pode avaliar."""
    w = ctx.window
    kind = criterion["tipo"]
    if kind == "projeto_aberto":
        model = w.model
        ok = model is not None and Path(model.path).name == criterion["ficheiro"]
        return ok, f"projeto aberto: {Path(model.path).name if model else 'nenhum'}"
    if kind == "peca_escolhida":
        obj = w.current_object()
        name = getattr(obj, "name", "") if obj is not None else ""
        return criterion[
            "nome_contem"
        ].lower() in name.lower(), f"peça escolhida: {name or 'nenhuma'}"
    if kind == "condicao":
        count = sum(1 for item in ctx.all_items() if item.kind == criterion["kind"])
        return count >= criterion.get("minimo", 1), f"{criterion['kind']}: {count}"
    if kind == "casos_de_carga":
        count = len(w.load_panel.cases)
        return count >= criterion["minimo"], f"casos de carga: {count}"
    if kind == "calculo_concluido":
        found = ctx.new_files("results.yaml")
        return bool(found), f"resultados novos: {len(found)}"
    if kind == "nivel":
        level = w.load_panel.level.currentData()
        return level == criterion["valor"], f"nível: {level}"
    if kind == "resultados_visiveis":
        return bool(w.showing_results), f"a mostrar resultados: {w.showing_results}"
    if kind == "material_escolhido":
        text = w.load_panel.material.currentText()
        return criterion["nome_contem"].lower() in text.lower(), f"material: {text}"
    if kind == "material_criado":
        path = ctx.sandbox.user_data / "materials.yaml"
        if not path.exists():
            return False, "nenhum material do utilizador gravado"
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        items = data.get("materials", data) if isinstance(data, dict) else data
        return bool(items), f"materiais do utilizador: {len(items) if items else 0}"
    if kind == "pdf_exportado":
        found = ctx.new_files("*.pdf")
        return bool(found), f"PDF novos: {[p.name for p in found]}"
    if kind == "preferencia":
        prefs = w.preferences
        value = (
            prefs.units.get(criterion["chave"])
            if criterion["chave"] in prefs.units
            else getattr(prefs, criterion["chave"], None)
        )
        return value == criterion["valor"], f"{criterion['chave']} = {value}"
    if kind == "tutorial_concluido":
        # Fechar o tutorial também o marca como visto: conta só chegar ao último passo.
        tutorial = w.tutorial
        if tutorial.active:
            ctx.tutorial_max = max(getattr(ctx, "tutorial_max", -1), tutorial.index)
        last = len(tutorial.steps) - 1
        reached = getattr(ctx, "tutorial_max", -1)
        return reached >= last, f"passo do tutorial mais adiantado: {reached + 1} de {last + 1}"
    if kind == "resposta_sf":
        if answer is None:
            return None, "à espera da resposta final"
        results = ctx.latest_results()
        target = _min_safety(results) if results else None
        if target is None:
            return False, "sem resultados para comparar"
        tolerance = criterion.get("tolerancia", 0.15)
        ok = any(abs(n - target) <= tolerance * max(abs(target), 1e-9) for n in _numbers(answer))
        return ok, f"resposta «{answer}» vs SF {target:.3g}"
    raise ValueError(f"Critério desconhecido: {kind}")


def evaluate(
    criteria: list[dict], ctx: Context, answer: str | None = None
) -> tuple[bool, list[dict]]:
    details, all_ok = [], True
    for criterion in criteria:
        try:
            ok, text = check(criterion, ctx, answer)
        except Exception as error:  # um critério partido não pode parar a execução
            ok, text = False, f"erro ao verificar: {error}"
        details.append({"criterio": criterion["tipo"], "passou": ok, "detalhe": text})
        all_ok = all_ok and ok is True
    return all_ok, details

"""Avaliação de uma série de execuções: gera report.md na pasta da série.

    ~/.venvs/fea3d/bin/python -m simulation.evaluate simulation/runs/<data-hora>
    ~/.venvs/fea3d/bin/python -m simulation.evaluate --ultima
    ~/.venvs/fea3d/bin/python -m simulation.evaluate --ultima --sem-llm

As taxas de sucesso, os erros técnicos e as falhas de acessibilidade contam-se aqui, sem
LLM. Os pontos de fricção e as sugestões de UX vêm do LLM, que lê o que cada persona
fez e pensou em cada passo (e as capturas finais das execuções que não acabaram bem).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import config

ICONS = {"sucesso": "✅", "falha": "❌", "desistencia": "🏳️", "limite": "⏱️"}
MAX_IMAGES = 8

PROMPT = """És um especialista em UX de software técnico. Abaixo estão os registos de uma simulação em que agentes de IA, cada um a fazer de uma persona diferente, usaram a app de computador FEA3D (análise de resistência de peças impressas em 3D, feita em Qt) para cumprir tarefas. Cada passo tem a ação, o controlo usado, o que a persona pensou e quão confusa estava (0 a 3). O resultado de cada execução foi verificado no estado da app, não pelo agente.

Escreve em português de Portugal, em Markdown, só estas duas secções:

## Pontos de fricção
Ordenados por gravidade (Crítico, Alto, Médio, Baixo). Para cada um: o que acontece, em que ecrã e componente (usa os nomes que aparecem na app), que personas e tarefas afetou (com números: quantas execuções), e a evidência (cita passos concretos: persona, tarefa, passo). Junta problemas iguais. Separa o que é problema da app do que é artefacto da simulação (por exemplo o diálogo de ficheiros do Qt em inglês, que na app real é o do macOS) e põe os artefactos num ponto final curto.

## Sugestões de UX
Concretas e acionáveis, cada uma ligada a um ou mais pontos de fricção, com o componente a mudar e o texto ou comportamento proposto. Primeiro as de maior impacto e menor esforço.

Não inventes nada que não esteja nos registos."""


def _load_runs(root: Path) -> list[dict]:
    runs = []
    for result_file in sorted(root.glob("*/resultado.json")):
        folder = result_file.parent
        result = json.loads(result_file.read_text(encoding="utf-8"))
        steps = []
        steps_file = folder / "passos.jsonl"
        if steps_file.exists():
            steps = [
                json.loads(line)
                for line in steps_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        console_file = folder / "consola.json"
        console = (
            json.loads(console_file.read_text(encoding="utf-8")) if console_file.exists() else {}
        )
        runs.append({"pasta": folder, "resultado": result, "passos": steps, "consola": console})
    return runs


def _rate(items: list[dict]) -> str:
    done = sum(r["resultado"]["resultado"] == "sucesso" for r in items)
    return f"{done}/{len(items)} ({100 * done / len(items):.0f} %)" if items else "—"


def _tables(runs: list[dict]) -> str:
    personas, tasks = config.personas(), config.tasks()
    by_task, by_persona = defaultdict(list), defaultdict(list)
    for run in runs:
        by_task[run["resultado"]["tarefa"]].append(run)
        by_persona[run["resultado"]["persona"]].append(run)
    lines = [
        "## Taxa de sucesso por tarefa",
        "",
        "| Tarefa | Sucesso | Passos (média) | Tempo médio |",
        "| --- | --- | --- | --- |",
    ]
    for task, items in sorted(by_task.items()):
        steps = sum(r["resultado"].get("passos", 0) for r in items) / len(items)
        seconds = sum(r["resultado"].get("tempo_s", 0) for r in items) / len(items)
        title = tasks.get(task, {}).get("titulo", task)
        lines.append(f"| {title} (`{task}`) | {_rate(items)} | {steps:.1f} | {seconds:.0f} s |")
    lines += [
        "",
        "## Taxa de sucesso por persona",
        "",
        "| Persona | Literacia | Paciência | Sucesso |",
        "| --- | --- | --- | --- |",
    ]
    for persona, items in sorted(by_persona.items()):
        p = personas.get(persona, {})
        lines.append(
            f"| {p.get('nome', persona)} (`{persona}`) | {p.get('literacia_digital', '')} | {p.get('paciencia', '')} | {_rate(items)} |"
        )
    task_ids = sorted(by_task)
    lines += [
        "",
        "## Matriz persona × tarefa",
        "",
        "✅ sucesso · ❌ falha (achou que acabou e não) · 🏳️ desistência · ⏱️ limite · ⚠️ erro",
        "",
    ]
    lines.append("| Persona | " + " | ".join(f"`{t}`" for t in task_ids) + " |")
    lines.append("| --- |" + " --- |" * len(task_ids))
    for persona, items in sorted(by_persona.items()):
        cells = []
        for task in task_ids:
            marks = [
                ICONS.get(r["resultado"]["resultado"], "⚠️")
                for r in items
                if r["resultado"]["tarefa"] == task
            ]
            cells.append("".join(marks) or "·")
        lines.append(f"| {persona} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Execuções",
        "",
        "| Persona | Tarefa | Resultado | Passos | Tempo | Tokens | Motivo |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in runs:
        r = run["resultado"]
        tokens = (r.get("tokens") or {}).get("input", 0)
        reason = str(r.get("motivo", "")).replace("|", "/").replace("\n", " ")[:140]
        lines.append(
            f"| {r['persona']} | {r['tarefa']} | {ICONS.get(r['resultado'], '⚠️')} {r['resultado']} | {r.get('passos', 0)} "
            f"| {r.get('tempo_s', 0)} s | {tokens:,} | {reason} |"
        )
    return "\n".join(lines)


def _technical(runs: list[dict]) -> str:
    errors: Counter = Counter()
    where: dict[str, set] = defaultdict(set)
    hosts: Counter = Counter()
    for run in runs:
        label = f"{run['resultado']['persona']} × {run['resultado']['tarefa']}"
        for error in run["consola"].get("erros", []):
            text = error["texto"].strip().splitlines()
            key = f"[{error['nivel']}/{error['origem']}] " + (text[-1] if text else "")[:200]
            errors[key] += 1
            where[key].add(label)
        for net in run["consola"].get("rede", []):
            hosts[net.get("anfitriao", "?")] += 1
    lines = ["## Erros técnicos (consola da app)", ""]
    if errors:
        lines += ["| Erro | Vezes | Execuções |", "| --- | --- | --- |"]
        for key, count in errors.most_common(40):
            text = key.replace("|", "/")
            lines.append(f"| `{text}` | {count} | {', '.join(sorted(where[key]))[:160]} |")
    else:
        lines.append("Nenhum erro, aviso ou exceção registado.")
    lines += ["", "## Pedidos de rede bloqueados", ""]
    if hosts:
        lines += [
            f"- `{host}`: {count} tentativas (bloqueadas: a simulação nunca sai para serviços reais)"
            for host, count in hosts.most_common()
        ]
    else:
        lines.append("Nenhum.")
    return "\n".join(lines)


def _accessibility(runs: list[dict]) -> str:
    seen: dict[str, dict] = {}
    for run in runs:
        for item in run["resultado"].get("sem_nome_acessivel", []):
            key = (
                f"{item.get('janela')}|{item.get('classe')}|{item.get('dica')}|{item.get('objeto')}"
            )
            seen.setdefault(key, item)
    lines = [
        "## Acessibilidade: controlos sem nome acessível",
        "",
        "Um leitor de ecrã (VoiceOver) anuncia estes controlos sem nome. Quando há dica (tooltip), basta usá-la também como `setAccessibleName`.",
        "",
    ]
    if not seen:
        return "\n".join([*lines, "Nenhum encontrado nos ecrãs visitados."])
    lines += ["| Janela | Papel | Classe | objectName | Dica |", "| --- | --- | --- | --- | --- |"]
    for item in sorted(seen.values(), key=lambda i: (i.get("janela", ""), i.get("dica", ""))):
        lines.append(
            f"| {item.get('janela', '')} | {item.get('papel', '')} | {item.get('classe', '')} | {item.get('objeto', '')} | {item.get('dica', '') or '—'} |"
        )
    return "\n".join(lines)


def _cost(runs: list[dict]) -> str:
    total_in = sum((r["resultado"].get("tokens") or {}).get("input", 0) for r in runs)
    total_out = sum((r["resultado"].get("tokens") or {}).get("output", 0) for r in runs)
    cached = sum((r["resultado"].get("tokens") or {}).get("cache_read", 0) for r in runs)
    steps = sum(r["resultado"].get("passos", 0) for r in runs) or 1
    return (
        "## Tokens dos agentes\n\n"
        f"Entrada {total_in:,} (dos quais {cached:,} da cache) · saída {total_out:,} · "
        f"{total_in / steps:,.0f} de entrada por passo, em {steps} passos."
    )


def _digest(run: dict) -> str:
    r = run["resultado"]
    lines = [
        f"### {r['persona']} × {r['tarefa']}: {r['resultado']} ({r.get('motivo', '')}) — {r.get('passos', 0)} passos, {r.get('tempo_s', 0)} s"
    ]
    for step in run["passos"]:
        action = step.get("acao")
        if not action:
            continue
        what = action.get("acao", "")
        extra = action.get("texto") or action.get("teclas") or action.get("resposta") or ""
        confusion = action.get("confusao")
        line = f"{step['passo']}. {what} {step.get('alvo') or ''} {('«' + extra + '»') if extra else ''}"
        line += f" | pensou: {action.get('pensamento', '')}"
        if confusion is not None:
            line += f" | confusão {confusion}"
        if step.get("resultado_anterior", "").startswith("não resultou"):
            line += f" | (o passo anterior falhou: {step['resultado_anterior']})"
        if step.get("erros_consola"):
            line += f" | erros na consola: {len(step['erros_consola'])}"
        lines.append(line)
    return "\n".join(lines)


def _llm_sections(runs: list[dict]) -> str:
    import anthropic

    client = anthropic.Anthropic(max_retries=4)
    model = config.setting("SIM_EVAL_MODEL", config.DEFAULT_EVAL_MODEL)
    personas = config.personas()
    context = "## Personas\n" + "\n".join(
        f"- {p['id']}: {p['nome']}, {p['idade']} anos, literacia {p['literacia_digital']}, FEA {p['conhecimento_fea']}, paciência {p['paciencia']}"
        for p in personas.values()
    )
    context += "\n\n## Tarefas\n" + "\n".join(
        f"- {t['id']}: {t['objetivo']}" for t in config.tasks().values()
    )
    context += "\n\n## Execuções\n" + "\n\n".join(_digest(run) for run in runs)
    content: list[dict] = []
    failed = [run for run in runs if run["resultado"]["resultado"] != "sucesso"]
    for run in failed[:MAX_IMAGES]:
        images = sorted(run["pasta"].glob("passo_*_marcas.png"))
        if not images:
            continue
        r = run["resultado"]
        content.append(
            {
                "type": "text",
                "text": f"Último ecrã de {r['persona']} × {r['tarefa']} ({r['resultado']}):",
            }
        )
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(images[-1].read_bytes()).decode(),
                },
            }
        )
    content.append({"type": "text", "text": context})
    with client.beta.messages.stream(
        model=model,
        max_tokens=32000,
        system=PROMPT,
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": content}],
    ) as stream:
        message = stream.get_final_message()
    if message.stop_reason == "refusal":
        return "## Pontos de fricção\n\n(o modelo recusou a avaliação)"
    return "\n".join(block.text for block in message.content if block.type == "text").strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("pasta", nargs="?", help="simulation/runs/<data-hora>")
    parser.add_argument("--ultima", action="store_true", help="a série mais recente")
    parser.add_argument("--sem-llm", action="store_true", help="só as partes calculadas aqui")
    args = parser.parse_args(argv)
    config.load_env()
    if args.ultima or not args.pasta:
        series = sorted(
            p for p in config.RUNS.glob("*") if p.is_dir() and any(p.glob("*/resultado.json"))
        )
        if not series:
            raise SystemExit("Ainda não há execuções em simulation/runs/.")
        root = series[-1]
    else:
        root = Path(args.pasta).resolve()
    runs = _load_runs(root)
    if not runs:
        raise SystemExit(f"Sem execuções em {root}")

    parts = [
        f"# Simulação de utilizadores: {root.name}",
        f"{len(runs)} execuções · sucesso em {_rate(runs)}.",
        _tables(runs),
    ]
    if args.sem_llm or not os.environ.get("ANTHROPIC_API_KEY"):
        parts.append(
            "## Pontos de fricção e sugestões\n\n(sem avaliação do LLM: falta ANTHROPIC_API_KEY ou foi pedido --sem-llm)"
        )
    else:
        try:
            parts.append(_llm_sections(runs))
        except Exception as error:  # o resto do relatório vale por si
            parts.append(
                f"## Pontos de fricção e sugestões\n\n(a avaliação do LLM falhou: {type(error).__name__}: {error})"
            )
    parts += [_technical(runs), _accessibility(runs), _cost(runs)]
    report = root / "report.md"
    report.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"Relatório: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

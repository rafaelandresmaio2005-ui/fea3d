"""Comando único: corre personas × tarefas, cada execução num processo próprio.

    ~/.venvs/fea3d/bin/python -m simulation.run                         # todas × todas
    ~/.venvs/fea3d/bin/python -m simulation.run --personas joana_maker --tarefas fluxo_completo
    ~/.venvs/fea3d/bin/python -m simulation.run --paralelo 2 --repeticoes 3 --avaliar
    ~/.venvs/fea3d/bin/python -m simulation.run --repeticao             # sem LLM (replays/)
    ~/.venvs/fea3d/bin/python -m simulation.run --listar

Os resultados ficam em simulation/runs/<data-hora>/<persona>_<tarefa>[_N]/.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config


def _pick(text: str | None, available: dict, label: str) -> list[str]:
    if not text or text in ("todas", "todos", "all"):
        return list(available)
    chosen = [t.strip() for t in text.split(",") if t.strip()]
    unknown = [c for c in chosen if c not in available]
    if unknown:
        raise SystemExit(f"{label} desconhecidas: {', '.join(unknown)}. Ver --listar.")
    return chosen


def _run_one(persona: str, task: str, out: Path, replay: bool, timeout: int) -> dict:
    command = [
        sys.executable,
        "-m",
        "simulation.run_one",
        "--persona",
        persona,
        "--tarefa",
        task,
        "--saida",
        str(out),
    ]
    if replay:
        command.append("--repeticao")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (
        (out / "processo.log").open("w", encoding="utf-8") as log,
        contextlib.suppress(subprocess.TimeoutExpired),
    ):
        subprocess.run(
            command,
            cwd=config.REPO,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    result_file = out / "resultado.json"
    if result_file.exists():
        return json.loads(result_file.read_text(encoding="utf-8"))
    return {
        "persona": persona, "tarefa": task, "resultado": "erro_app",
        "motivo": "o processo acabou sem resultado (ver processo.log)",
        "passos": 0, "tempo_s": round(time.time() - started, 1),
    }  # fmt: skip


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--personas", help="ids separados por vírgulas (por omissão: todas)")
    parser.add_argument("--tarefas", help="ids separados por vírgulas (por omissão: todas)")
    parser.add_argument(
        "--paralelo",
        type=int,
        default=1,
        help="execuções ao mesmo tempo (cada cálculo usa muita CPU: 2–3 no máximo)",
    )
    parser.add_argument(
        "--repeticoes", type=int, default=1, help="vezes que cada par persona × tarefa corre"
    )
    parser.add_argument(
        "--repeticao", action="store_true", help="sem LLM: segue replays/<tarefa>.json"
    )
    parser.add_argument(
        "--avaliar",
        action="store_true",
        help="no fim, gera report.md (python -m simulation.evaluate)",
    )
    parser.add_argument("--listar", action="store_true", help="mostra personas e tarefas e sai")
    args = parser.parse_args(argv)

    config.load_env()
    personas, tasks = config.personas(), config.tasks()
    if args.listar:
        print("Personas:")
        for p in personas.values():
            print(
                f"  {p['id']:<20} {p['nome']}, {p['idade']} — literacia {p['literacia_digital']}, paciência {p['paciencia']}"
            )
        print("Tarefas:")
        for t in tasks.values():
            replay = (
                " (tem repetição sem LLM)" if (config.REPLAYS / f"{t['id']}.json").exists() else ""
            )
            print(f"  {t['id']:<20} {t['titulo']}{replay}")
        return 0

    chosen_personas = _pick(args.personas, personas, "Personas")
    chosen_tasks = _pick(args.tarefas, tasks, "Tarefas")
    if args.repeticao:
        missing = [t for t in chosen_tasks if not (config.REPLAYS / f"{t}.json").exists()]
        if missing:
            raise SystemExit(
                f"Sem repetição gravada para: {', '.join(missing)} (replays/<tarefa>.json)"
            )
    elif not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "Falta ANTHROPIC_API_KEY em simulation/.env (ver .env.example). Ou usa --repeticao."
        )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    root = config.RUNS / stamp
    jobs = []
    for persona in chosen_personas:
        for task in chosen_tasks:
            for k in range(args.repeticoes):
                suffix = f"_{k + 1}" if args.repeticoes > 1 else ""
                jobs.append((persona, task, root / f"{persona}_{task}{suffix}"))
    print(
        f"{len(jobs)} execuções em {root} (paralelo {args.paralelo}{', sem LLM' if args.repeticao else ''})"
    )

    results = []

    def run(job):
        persona, task, out = job
        limit = int(tasks[task].get("limite_tempo_s", config.DEFAULT_MAX_SECONDS)) + 1200
        result = _run_one(persona, task, out, args.repeticao, limit)
        tokens = result.get("tokens") or {}
        print(
            f"  {result['resultado']:<12} {persona} × {task}: {result.get('passos', 0)} passos, "
            f"{result.get('tempo_s', 0)} s, {tokens.get('input', 0):,} tokens — {result.get('motivo', '')[:90]}",
            flush=True,
        )
        return result

    with ThreadPoolExecutor(max_workers=max(1, args.paralelo)) as pool:
        results = list(pool.map(run, jobs))

    summary = {
        "data": stamp,
        "execucoes": len(results),
        "sucessos": sum(r["resultado"] == "sucesso" for r in results),
        "resultados": results,
    }
    (root / "resumo.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"Sucesso em {summary['sucessos']} de {summary['execucoes']}. Resumo: {root / 'resumo.json'}"
    )
    if args.avaliar:
        from . import evaluate

        return evaluate.main([str(root)])
    return 0


if __name__ == "__main__":
    sys.exit(main())

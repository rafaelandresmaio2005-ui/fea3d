"""Uma execução: uma persona, uma tarefa, num processo próprio.

    python -m simulation.run_one --persona joana_maker --tarefa abrir_projeto --saida runs/x/y
    python -m simulation.run_one ... --repeticao      # sem LLM, segue replays/<tarefa>.json

Escreve na pasta de saída: passos.jsonl, passo_NN.png (ecrã), passo_NN_marcas.png (o que o
agente viu) e resultado.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path

from . import config
from .sandbox import Sandbox, capture_console, capture_qt_messages, console, guard_network

SETTLE_MS = 900


class Episode:
    def __init__(self, app, window, driver, policy, persona, task, sandbox, out: Path):
        self.app, self.window, self.driver, self.policy = app, window, driver, policy
        self.persona, self.task, self.sandbox, self.out = persona, task, sandbox, out
        self.max_steps = int(persona.get("limite_passos", 25))
        self.max_seconds = float(
            task.get(
                "limite_tempo_s", config.setting("SIM_MAX_SECONDS", config.DEFAULT_MAX_SECONDS)
            )
        )
        self.max_tokens = int(
            config.setting("SIM_MAX_INPUT_TOKENS", config.DEFAULT_MAX_INPUT_TOKENS)
        )
        self.keyboard_only = persona.get("acessibilidade") == "so_teclado"
        self.history: list[str] = []
        self.last_result = "(a app acabou de abrir)"
        self.index = 0
        self.actions = 0  # passos que não são esperar: é isto que gasta a paciência
        self.tokens = {"input": 0, "output": 0, "cache_read": 0}
        self.waited = 0.0
        self.finished = False
        self.result: dict = {}
        self.steps_file = (out / "passos.jsonl").open("w", encoding="utf-8")
        self.ctx = None
        self.started = time.time()

    # ----- preparação -----

    def prepare(self) -> None:
        from PySide6.QtCore import QTimer

        start = self.task.get("inicio", {})
        w = self.window
        try:
            if start.get("projeto"):
                if not w.open_project(self.sandbox.workspace / start["projeto"]):
                    raise RuntimeError(f"não abriu {start['projeto']}")
                if start.get("peca"):
                    self._select_part(start["peca"])
            for cond in start.get("condicoes", []):
                self._add_condition(cond)
            if start.get("calcular"):
                if not w.load_panel.run():
                    raise RuntimeError("o cálculo inicial não arrancou")
                self._wait_results(time.time())
                return
        except Exception as error:
            self.finish("erro_preparacao", f"preparação falhou: {error}")
            return
        QTimer.singleShot(800, self.begin)

    def _select_part(self, name: str) -> None:
        tree = self.window.project_tree
        root = tree.topLevelItem(0)
        for k in range(root.childCount()):
            if name.lower() in root.child(k).text(0).lower():
                tree.clearSelection()
                root.child(k).setSelected(True)
                return
        raise RuntimeError(f"peça {name} não existe")

    def _add_condition(self, cond: dict) -> None:
        import numpy as np

        w = self.window
        normals = w.surface.mesh.face_normals
        triangle = int(np.flatnonzero(normals @ np.asarray(cond["normal"], float) > 0.99)[0])
        w.pick_triangle(triangle, flat=False)
        w.load_panel.add_item(cond["kind"], value=cond.get("valor"))
        w.clear_selection()

    def _wait_results(self, since: float) -> None:
        from PySide6.QtCore import QTimer

        if self.window.showing_results:
            QTimer.singleShot(800, self.begin)
        elif time.time() - since > 900:
            self.finish("erro_preparacao", "o cálculo inicial demorou mais de 15 min")
        else:
            QTimer.singleShot(1000, lambda: self._wait_results(since))

    def begin(self) -> None:
        from . import checks

        existing = {p for p in self.sandbox.workspace.rglob("*")}
        self.started = time.time()
        self.ctx = checks.Context(self.window, self.sandbox, self.started, existing)
        console.new_since_last()  # o que a preparação deixou não conta
        self.step()

    # ----- ciclo -----

    def step(self) -> None:
        from PySide6.QtCore import QTimer

        from . import checks
        from .agent import MOUSE_ACTIONS, StepInput, png_bytes

        if self.finished:
            return
        elapsed = time.time() - self.started
        observation = self.driver.observe()
        errors, network = console.new_since_last()
        ok, details = checks.evaluate(self.task["criterios"], self.ctx)
        if ok:
            self._record(None, observation, errors, network, details, None)
            self.finish("sucesso", "critérios cumpridos")
            return
        if self.actions >= self.max_steps:
            self._record(None, observation, errors, network, details, None)
            self.finish("desistencia", f"paciência esgotada ({self.max_steps} passos)")
            return
        if elapsed > self.max_seconds:
            self._record(None, observation, errors, network, details, None)
            self.finish("limite", f"tempo máximo ({self.max_seconds:.0f} s)")
            return
        if self.tokens["input"] > self.max_tokens:
            self._record(None, observation, errors, network, details, None)
            self.finish("limite", f"teto de tokens ({self.max_tokens})")
            return
        self.index += 1
        image = png_bytes(observation.marked)
        try:
            decision = self.policy.decide(
                StepInput(
                    self.actions + 1,
                    self.max_steps,
                    elapsed,
                    observation,
                    self.history,
                    self.last_result,
                    image,
                )
            )
        except Exception as error:
            self._record(None, observation, errors, network, details, None)
            self.finish("erro_agente", f"{type(error).__name__}: {error}")
            return
        for key in self.tokens:
            self.tokens[key] += decision.usage.get(key, 0)
        action = decision.action
        name = action.get("acao")
        if name != "esperar":
            self.actions += 1
        target = self.driver.describe(action.get("elemento"), action.get("x"), action.get("y"))
        self._record(decision, observation, errors, network, details, target)
        line = f"{self.index}. {name} {target if name in MOUSE_ACTIONS or action.get('elemento') else ''}"
        if action.get("texto"):
            line += f" «{action['texto']}»"
        if action.get("teclas"):
            line += f" [{action['teclas']}]"
        line += f" — pensei: {action.get('pensamento', '')[:160]}"
        self.history.append(line)

        if name == "concluir":
            ok, details = checks.evaluate(
                self.task["criterios"], self.ctx, action.get("resposta", "")
            )
            self.result["criterios_final"] = details
            if ok:
                self.finish("sucesso", action.get("resposta") or "concluiu")
            else:
                self.finish(
                    "falha",
                    "a persona achou que acabou, mas os critérios não se cumprem: "
                    + (action.get("resposta") or ""),
                )
            return
        if name == "desistir":
            self.finish("desistencia", action.get("resposta") or "desistiu")
            return
        if self.keyboard_only and name in MOUSE_ACTIONS:
            self.last_result = "Recusado: esta persona não pode usar o rato. Usa o teclado."
            QTimer.singleShot(50, self.step)
            return
        delay = SETTLE_MS
        if name == "esperar":
            seconds = max(0.2, min(float(action.get("segundos") or 2), 120))
            self.waited += seconds
            if self.waited > float(self.persona.get("espera_max_s", 120)) * 1.5:
                self.finish("desistencia", f"esperou {self.waited:.0f} s, mais do que aguenta")
                return
            delay = int(seconds * 1000)
            self.last_result = f"passaram {seconds:.0f} s"
        else:
            self.last_result = "feito (vê o ecrã para saber o efeito)"
            QTimer.singleShot(0, lambda: self._perform(action))
        QTimer.singleShot(delay, self.step)

    def _perform(self, action: dict) -> None:
        d = self.driver
        name = action["acao"]
        try:
            if name in ("clicar", "duplo_clique", "clique_direito"):
                d.click(
                    action.get("elemento"), action.get("x"), action.get("y"), action.get("modificadores"),
                    button="right" if name == "clique_direito" else "left", double=name == "duplo_clique",
                )  # fmt: skip
            elif name == "pairar":
                d.hover(action.get("elemento"), action.get("x"), action.get("y"))
            elif name == "escrever":
                d.type_text(
                    action.get("texto") or "",
                    action.get("elemento"),
                    action.get("x"),
                    action.get("y"),
                )
            elif name == "tecla":
                d.keys(action.get("teclas") or action.get("texto") or "")
            elif name == "rodar_roda":
                d.scroll(
                    action.get("elemento"),
                    action.get("x"),
                    action.get("y"),
                    action.get("quantidade") or 1,
                )
            elif name == "arrastar":
                d.drag(
                    action["x"],
                    action["y"],
                    action["x2"],
                    action["y2"],
                    action.get("modificadores"),
                )
        except Exception as error:
            import traceback

            traceback.print_exc()  # fica no processo.log
            self.last_result = f"não resultou: {error}"

    def _record(self, decision, observation, errors, network, details, target) -> None:
        n = self.index
        clean = self.out / f"passo_{n:02d}.png"
        marked = self.out / f"passo_{n:02d}_marcas.png"
        if not clean.exists():
            observation.clean.save(str(clean))
            observation.marked.save(str(marked))
        record = {
            "passo": n,
            "decorrido_s": round(time.time() - self.started, 2),
            "janelas": observation.windows,
            "ecra": observation.text(),
            "resultado_anterior": self.last_result,
            "acao": decision.action if decision else None,
            "alvo": target,
            "latencia_llm_s": round(decision.latency_s, 2) if decision else None,
            "tokens": decision.usage if decision else None,
            "nota": decision.note if decision else None,
            "erros_consola": errors,
            "rede": network,
            "criterios": details,
            "imagem": clean.name,
            "imagem_agente": marked.name,
        }
        self.steps_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self.steps_file.flush()

    # ----- fim -----

    def finish(self, outcome: str, reason: str) -> None:
        if self.finished:
            return
        self.finished = True
        self.result.update(
            {
                "persona": self.persona["id"],
                "tarefa": self.task["id"],
                "resultado": outcome,
                "motivo": reason,
                "passos": self.index,
                "tempo_s": round(time.time() - self.started, 1),
                "tokens": self.tokens,
                "erros_consola": len(console.errors),
                "rede_bloqueada": console.network,
                "sem_nome_acessivel": list(self.driver.unnamed_seen.values()),
            }
        )
        self.steps_file.close()
        (self.out / "resultado.json").write_text(
            json.dumps(self.result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        (self.out / "consola.json").write_text(
            json.dumps(
                {"erros": console.errors, "rede": console.network},
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        job = getattr(self.window.load_panel, "job", None)
        if job is not None:
            with contextlib.suppress(Exception):
                job.cancel()
        threading.Timer(15, lambda: os._exit(0)).start()  # se algum diálogo prender o fecho
        self.app.exit(0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", required=True)
    parser.add_argument("--tarefa", required=True)
    parser.add_argument("--saida", required=True)
    parser.add_argument("--repeticao", action="store_true", help="sem LLM: replays/<tarefa>.json")
    args = parser.parse_args(argv)

    config.load_env()
    persona = config.personas()[args.persona]
    task = config.tasks()[args.tarefa]
    out = Path(args.saida).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.repeticao and not os.environ.get("ANTHROPIC_API_KEY"):
        print("Falta ANTHROPIC_API_KEY (em simulation/.env). Usa --repeticao para correr sem LLM.")
        return 2

    sandbox = Sandbox.create(out)
    sandbox.activate(float(persona["dispositivo"].get("escala", 1.0)))
    sandbox.add_files(task.get("ficheiros", []))
    guard_network()
    capture_console()

    from PySide6.QtCore import QCoreApplication, QSettings, Qt, QTimer
    from PySide6.QtWidgets import QApplication

    # Menus e diálogos do Qt em vez dos nativos do macOS, para o agente os ver e usar.
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeMenuBar, True)
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
    QCoreApplication.setOrganizationName("FEA3D-simulacao")
    QCoreApplication.setApplicationName("FEA3D")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    capture_qt_messages()

    from fea3d.ui.main_window import MainWindow
    from fea3d.ui.preferences import Preferences

    from .agent import LLMPolicy, ReplayPolicy
    from .driver import Driver

    settings = QSettings(str(sandbox.settings_file), QSettings.Format.IniFormat)
    settings.setValue("tutorial/done", not task.get("inicio", {}).get("primeira_vez", False))
    window = MainWindow(settings)
    window.apply_preferences(Preferences(language="pt", decimal="point"))
    width, height = persona["dispositivo"]["janela"]
    window.resize(width, height)
    window.show()
    driver = Driver(window, keyboard_only=persona.get("acessibilidade") == "so_teclado")
    if args.repeticao:
        steps = json.loads((config.REPLAYS / f"{task['id']}.json").read_text(encoding="utf-8"))
        policy = ReplayPolicy(steps, window, driver)
    else:
        policy = LLMPolicy(persona, task)
    episode = Episode(app, window, driver, policy, persona, task, sandbox, out)
    QTimer.singleShot(1500, episode.prepare)
    app.exec()
    if not episode.finished:
        episode.finish("erro_app", "a app fechou antes do fim")
    print(
        json.dumps(
            {
                k: episode.result.get(k)
                for k in ("persona", "tarefa", "resultado", "motivo", "passos", "tempo_s")
            },
            ensure_ascii=False,
        )
    )
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())

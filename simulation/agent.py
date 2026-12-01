"""Quem decide cada passo: o LLM a fazer de persona, ou uma repetição gravada (sem LLM).

Cada passo é um pedido novo e independente ao modelo (persona + tarefa no sistema; o
histórico resumido, os elementos do ecrã e a captura na mensagem). Assim não há
conversa a crescer, o custo por passo fica estável e nada do histórico se reescreve.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field

from PySide6.QtCore import QBuffer, QIODevice

from . import config

ACTIONS = [
    "clicar", "duplo_clique", "clique_direito", "pairar", "escrever", "tecla",
    "rodar_roda", "arrastar", "esperar", "desistir", "concluir",
]  # fmt: skip
MOUSE_ACTIONS = {"clicar", "duplo_clique", "clique_direito", "pairar", "rodar_roda", "arrastar"}

TOOL = {
    "name": "agir",
    "description": (
        "Faz uma ação na app, como a persona a faria. Uma ação por passo. Alvos: 'elemento' "
        "(o número [N] da lista e da imagem) ou 'x','y' em pixels do quadro (obrigatório na "
        "vista 3D). 'escrever' escreve no campo com foco (ou clica primeiro no elemento dado). "
        "'tecla' aceita combinações como 'Enter', 'Tab', 'Shift+Tab', 'Escape', 'Down', "
        "'Cmd+A' (Cmd = ⌘). 'modificadores' para cliques: 'shift', 'alt', 'cmd'. "
        "'esperar' deixa passar 'segundos' (por exemplo enquanto calcula). "
        "'concluir' quando a persona acha que acabou a tarefa (põe a resposta em 'resposta'); "
        "'desistir' quando a persona desistiria (explica porquê em 'resposta')."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "pensamento": {
                "type": "string",
                "description": "O que a persona pensa agora, na primeira pessoa e no seu tom, 1 a 3 frases: o que vê, o que espera que aconteça, dúvidas.",
            },
            "acao": {"type": "string", "enum": ACTIONS},
            "elemento": {"type": "integer"},
            "x": {"type": "integer"},
            "y": {"type": "integer"},
            "x2": {"type": "integer", "description": "Fim de 'arrastar'."},
            "y2": {"type": "integer", "description": "Fim de 'arrastar'."},
            "texto": {"type": "string"},
            "teclas": {"type": "string"},
            "modificadores": {"type": "string"},
            "quantidade": {"type": "integer", "description": "'rodar_roda': + afasta, - aproxima."},
            "segundos": {"type": "number"},
            "resposta": {"type": "string"},
            "confusao": {
                "type": "integer",
                "description": "0 a 3: quão perdida a persona se sente neste momento (0 = sabe o que fazer, 3 = perdida).",
            },
        },
        "required": ["pensamento", "acao"],
    },
}


def persona_text(p: dict) -> str:
    lines = [
        f"És {p['nome']}, {p['idade']} anos. {p['perfil']}",
        f"Literacia digital: {p['literacia_digital']}. Conhecimento de análise estrutural (FEA): {p['conhecimento_fea']}.",
        f"Paciência: {p['paciencia']}. Aguentas esperar no máximo {p['espera_max_s']} s por um cálculo.",
        f"Equipamento: {p['dispositivo']['descricao']}.",
        f"O que queres da app: {p['objetivo']}",
        "Como te comportas:",
        *[f"- {c}" for c in p["comportamentos"]],
    ]
    if p.get("acessibilidade") == "so_teclado":
        lines.append(
            "IMPORTANTE: só podes usar 'tecla', 'escrever', 'esperar', 'concluir' e 'desistir'. Nunca o rato."
        )
    return "\n".join(lines)


SYSTEM_RULES = """Estás a testar uma app de computador (FEA3D, análise de resistência de peças impressas em 3D) fazendo de uma pessoa real, para descobrir onde pessoas como tu se atrapalham. Não és um assistente: és a persona abaixo. Age como ela agiria, com os seus hábitos, pressas, erros e limites. Não uses conhecimento que a persona não teria.

Em cada passo recebes:
- o histórico do que já fizeste;
- uma captura do ecrã com números amarelos em cima dos controlos;
- a lista desses controlos (papel, nome, estado, posição). A lista só serve para indicares onde clicas: decide como a persona decidiria olhando para o ecrã. Se a persona não lê textos longos, não te guies por textos longos da lista.

Regras:
- Uma ação por passo, sempre com a ferramenta 'agir'.
- Os comportamentos da persona são para acontecer de verdade, com a frequência natural (por exemplo, quem erra a escrever erra de vez em quando, não sempre).
- Na vista 3D da peça não há controlos: clica com x,y do quadro (a grelha ajuda). Clicar numa face seleciona-a.
- Se algo não reagiu como esperavas, a persona reage como reagiria (tenta outra vez, procura noutro sítio, ou fica confusa).
- Quando achas que a tarefa está feita, usa 'concluir'. Se a persona desistiria, usa 'desistir' e diz porquê, nas palavras dela.
- O 'pensamento' é curto e na voz da persona, em português de Portugal."""


@dataclass
class StepInput:
    index: int
    max_steps: int
    elapsed_s: float
    observation: object  # driver.Observation
    history: list[str]
    last_result: str
    image_png: bytes


@dataclass
class Decision:
    action: dict
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    note: str = ""


def png_bytes(image) -> bytes:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(buffer.data())


class LLMPolicy:
    def __init__(self, persona: dict, task: dict):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=4)
        self.model = config.setting("SIM_AGENT_MODEL", config.DEFAULT_AGENT_MODEL)
        self.effort = config.setting("SIM_AGENT_EFFORT", config.DEFAULT_AGENT_EFFORT)
        self.system = [
            {
                "type": "text",
                "text": f"{SYSTEM_RULES}\n\n## A tua persona\n{persona_text(persona)}\n\n## A tua tarefa\n{task['objetivo']}",
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def decide(self, step: StepInput) -> Decision:
        history = "\n".join(step.history[-30:]) or "(ainda nada)"
        text = (
            f"Passo {step.index} (a tua paciência acaba ao passo {step.max_steps}); "
            f"passaram {step.elapsed_s:.0f} s.\n\n"
            f"Histórico:\n{history}\n\n"
            f"O que aconteceu na última ação: {step.last_result}\n\n"
            f"Controlos no ecrã:\n{step.observation.text()}\n\n"
            "Qual é a tua próxima ação?"
        )
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(step.image_png).decode(),
                },
            },
            {"type": "text", "text": text},
        ]
        usage = {"input": 0, "output": 0, "cache_read": 0}
        start = time.time()
        for attempt in range(2):
            messages = [{"role": "user", "content": content}]
            if attempt:
                messages.append(
                    {
                        "role": "system",
                        "content": "Responde só com uma chamada à ferramenta 'agir'.",
                    }
                )
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4000,
                system=self.system,
                tools=[TOOL],
                tool_choice={"type": "auto"},
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=messages,
            )
            u = response.usage
            usage["input"] += (
                (u.input_tokens or 0)
                + (u.cache_creation_input_tokens or 0)
                + (u.cache_read_input_tokens or 0)
            )
            usage["cache_read"] += u.cache_read_input_tokens or 0
            usage["output"] += u.output_tokens or 0
            if response.stop_reason == "refusal":
                return Decision(
                    {"acao": "desistir", "pensamento": "", "resposta": "o modelo recusou o pedido"},
                    usage, time.time() - start, "recusa",
                )  # fmt: skip
            for block in response.content:
                if block.type == "tool_use" and block.name == "agir":
                    action = (
                        block.input if isinstance(block.input, dict) else json.loads(block.input)
                    )
                    if action.get("acao") in ACTIONS:
                        return Decision(action, usage, time.time() - start)
        return Decision(
            {"acao": "esperar", "segundos": 1, "pensamento": "(o modelo não escolheu nenhuma ação)"},
            usage, time.time() - start, "sem_acao",
        )  # fmt: skip


class ReplayPolicy:
    """Repete uma sequência gravada (replays/<tarefa>.json), sem LLM: testa o sistema e
    serve de teste de regressão da interface. Os alvos procuram-se pelo nome no ecrã."""

    def __init__(self, steps: list[dict], window, driver):
        self.steps = list(steps)
        self.window = window
        self.driver = driver
        self.position = 0
        self.waiting_since: float | None = None

    def _find(self, spec: dict, observation) -> int | None:
        """O elemento pelo nome (igual, ou que o contenha), pelo papel e pela dica."""
        role = spec.get("papel")
        hint = spec.get("dica")
        candidates = [
            e
            for e in observation.elements
            if (not role or e.role == role) and (not hint or e.description == hint)
        ]
        if "nome" not in spec:
            return candidates[0].id if candidates else None
        wanted = spec["nome"].casefold()
        for match in (
            lambda e: e.name.casefold() == wanted,
            lambda e: wanted in e.name.casefold(),
        ):
            found = [e for e in candidates if match(e)]
            if found:
                return found[-1 if spec.get("ultimo") else 0].id
        return None

    def _results_count(self) -> int:
        project = self.window.load_panel.project
        return len(list(project.parent.rglob("results.yaml"))) if project is not None else 0

    def decide(self, step: StepInput) -> Decision:
        if self.position >= len(self.steps):
            return Decision({"acao": "concluir", "pensamento": "fim da repetição", "resposta": ""})
        spec = dict(self.steps[self.position])
        action = {
            k: v
            for k, v in spec.items()
            if k
            not in (
                "nome",
                "papel",
                "dica",
                "face",
                "ate",
                "max_s",
                "ultimo",
                "resposta_seguinte_a",
            )
        }
        action.setdefault("pensamento", spec.get("pensamento", "(repetição)"))
        if "resposta_seguinte_a" in spec:  # lê no ecrã o texto a seguir a um rótulo
            names = [e.name for e in step.observation.elements]
            label = spec["resposta_seguinte_a"]
            if label in names and names.index(label) + 1 < len(names):
                action["resposta"] = names[names.index(label) + 1]
        if spec["acao"] == "esperar" and "ate" in spec:
            if self.waiting_since is None:
                self.waiting_since = time.time()
                self.results_before = self._results_count()
            done = {
                "resultados": lambda: bool(self.window.showing_results),
                "sem_calculo": lambda: self.window.load_panel.job is None,
                "calculo_novo": lambda: self._results_count() > self.results_before,
            }[spec["ate"]]()
            if not done and time.time() - self.waiting_since < spec.get("max_s", 300):
                return Decision(
                    {"acao": "esperar", "segundos": 2, "pensamento": f"à espera: {spec['ate']}"}
                )
            self.waiting_since = None
            self.position += 1
            return Decision(
                {"acao": "esperar", "segundos": 0.5, "pensamento": f"pronto: {spec['ate']}"}
            )
        if "nome" in spec or "dica" in spec:
            element = self._find(spec, step.observation)
            if element is None:
                label = spec.get("nome", spec.get("dica"))
                return Decision(
                    {
                        "acao": "desistir",
                        "pensamento": "",
                        "resposta": f"não encontrei «{label}» no ecrã",
                    }
                )
            action["elemento"] = element
        if "face" in spec:
            point = self.driver.face_point(spec["face"])
            if point is None:
                return Decision(
                    {
                        "acao": "desistir",
                        "pensamento": "",
                        "resposta": f"face {spec['face']} não visível",
                    }
                )
            action["x"], action["y"] = point
        self.position += 1
        return Decision(action)

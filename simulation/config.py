"""Caminhos, limites por omissão e leitura do .env."""

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUNS = HERE / "runs"
PERSONAS_FILE = HERE / "personas.json"
TASKS_FILE = HERE / "tasks.json"
REPLAYS = HERE / "replays"

#: Modelo dos passos do agente e da avaliação (mudam-se no .env).
DEFAULT_AGENT_MODEL = "claude-opus-5-5"
DEFAULT_EVAL_MODEL = "claude-opus-5-5"
#: Esforço do raciocínio em cada passo: "low" chega para escolher um clique e poupa tokens.
DEFAULT_AGENT_EFFORT = "low"

#: Teto de tokens de entrada por execução (persona × tarefa). Ao chegar lá, a execução
#: acaba como "limite" e conta como falha técnica, não como desistência da persona.
DEFAULT_MAX_INPUT_TOKENS = 400_000
#: Teto de tempo por execução, em segundos, independente da paciência da persona.
DEFAULT_MAX_SECONDS = 20 * 60

#: Únicos anfitriões a que o processo da app pode ligar-se (o LLM). Tudo o resto (Keygen,
#: feed de atualizações, feedback) fica bloqueado e registado.
ALLOWED_HOSTS = {"api.anthropic.com"}


def load_env() -> None:
    """Lê simulation/.env (e depois .env na raiz, se existir) sem sobrepor o ambiente."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv em falta: só o ambiente conta
        return
    load_dotenv(HERE / ".env", override=False)
    load_dotenv(REPO / ".env", override=False)


def setting(name: str, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return type(default)(value) if not isinstance(default, str) else value


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def personas() -> dict[str, dict]:
    return {p["id"]: p for p in load_json(PERSONAS_FILE)}


def tasks() -> dict[str, dict]:
    return {t["id"]: t for t in load_json(TASKS_FILE)}

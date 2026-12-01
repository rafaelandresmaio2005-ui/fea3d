"""Isolamento de uma execução: pastas próprias, rede bloqueada e registo da "consola".

O "ambiente de teste" do FEA3D é a própria app com dados numa pasta temporária. A
"produção" são os ficheiros reais do utilizador (Application Support, preferências,
projetos) e os serviços externos (Keygen, atualizações, feedback): nunca se lhes toca.
"""

import importlib.util
import logging
import os
import shutil
import socket
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from . import config

#: Ficheiros de teste que as tarefas podem pedir (copiados para a pasta da execução).
SAMPLES = config.REPO / "amostras"
EXAMPLES = config.REPO / "examples"


@dataclass
class Console:
    """Avisos, erros e exceções da app, e ligações de rede bloqueadas ou falhadas."""

    errors: list[dict] = field(default_factory=list)
    network: list[dict] = field(default_factory=list)
    _seen: int = 0
    _seen_net: int = 0

    def add(self, level: str, source: str, text: str) -> None:
        self.errors.append({"t": time.time(), "nivel": level, "origem": source, "texto": text})

    def new_since_last(self) -> tuple[list[dict], list[dict]]:
        errors, self._seen = self.errors[self._seen :], len(self.errors)
        net, self._seen_net = self.network[self._seen_net :], len(self.network)
        return errors, net


console = Console()


def real_user_data() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "FEA3D"
    return Path.home() / ".local" / "share" / "fea3d"


@dataclass
class Sandbox:
    root: Path
    user_data: Path
    cache: Path
    settings_file: Path
    workspace: Path

    @classmethod
    def create(cls, run_dir: Path) -> "Sandbox":
        root = run_dir / "sandbox"
        box = cls(
            root=root,
            user_data=root / "user_data",
            cache=root / "cache",
            settings_file=root / "fea3d.ini",
            workspace=root / "projetos",
        )
        for folder in (box.user_data, box.cache, box.workspace):
            folder.mkdir(parents=True, exist_ok=True)
        return box

    def activate(self, scale: float = 1.0) -> None:
        """Variáveis de ambiente antes de importar o Qt e o fea3d."""
        os.environ["FEA3D_USER_DATA"] = str(self.user_data)
        os.environ["FEA3D_CACHE"] = str(self.cache)
        if scale and abs(scale - 1.0) > 1e-6:
            os.environ["QT_SCALE_FACTOR"] = str(scale)
        from fea3d.paths import user_data

        real = real_user_data().resolve()
        here = user_data().resolve()
        if here == real or real in here.parents:
            raise RuntimeError(f"Recusado: a execução ia usar os dados reais em {real}")
        os.chdir(self.workspace)  # o diálogo Abrir começa aqui

    def add_files(self, names: list[str]) -> list[Path]:
        """Copia os ficheiros de teste pedidos pela tarefa para a pasta de projetos."""
        out = []
        for name in names:
            if name == "caixa_simples.3mf":
                out.append(make_simple_box(self.workspace / name))
                continue
            source = SAMPLES / name if (SAMPLES / name).exists() else EXAMPLES / name
            if not source.exists():
                raise FileNotFoundError(
                    f"Ficheiro de teste em falta: {name} (amostras/ ou examples/)"
                )
            target = self.workspace / name
            shutil.copy2(source, target)
            out.append(target)
        return out


def make_simple_box(path: Path) -> Path:
    """Projeto Bambu Studio pequeno (caixa 20×10×5 mm), o mesmo dos testes: calcula depressa."""
    conftest = config.REPO / "tests" / "core" / "slicer" / "conftest.py"
    spec = importlib.util.spec_from_file_location("_fea3d_slicer_conftest", conftest)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import json

    import numpy as np

    m = module
    objects = m.BAMBU_OBJECT_MODEL.format(
        body=m.box_mesh_xml(1, (20, 10, 5), offset=(0, 0, 2.5)),
        modifier=m.box_mesh_xml(5, (4, 4, 4), offset=(0, 0, 2.5)),
    )
    files = {
        "3D/Objects/object_2.model": objects,
        "Metadata/project_settings.config": json.dumps(m.VARIANT_SETTINGS),
        "Metadata/model_settings.config": m.BAMBU_MODEL_SETTINGS,
        "Metadata/plate_1.png": b"\x89PNG",
    }
    root = m.BAMBU_ROOT_MODEL.format(transform=m.transform_text(np.eye(4)))
    return Path(m.write_3mf(path, root, files))


# ----- rede -----

_original_getaddrinfo = socket.getaddrinfo


def guard_network() -> None:
    """Só o LLM sai para a rede; o resto é recusado e fica registado."""

    def getaddrinfo(host, port, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name in config.ALLOWED_HOSTS or name in ("localhost", "127.0.0.1", "::1"):
            return _original_getaddrinfo(host, port, *args, **kwargs)
        console.network.append(
            {"t": time.time(), "anfitriao": name, "porta": port, "estado": "bloqueado"}
        )
        raise socket.gaierror(f"Rede bloqueada pela simulação: {name}")

    socket.getaddrinfo = getaddrinfo


# ----- consola -----


class _LogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith(("anthropic", "httpx", "httpcore", "httpx2")):
            return
        console.add(record.levelname.lower(), f"log:{record.name}", self.format(record))


def capture_console() -> None:
    """Exceções não tratadas, avisos Python, logging e mensagens do Qt."""

    def excepthook(kind, value, tb):
        console.add("excecao", "python", "".join(traceback.format_exception(kind, value, tb)))
        sys.__stderr__.write("".join(traceback.format_exception(kind, value, tb)))

    sys.excepthook = excepthook

    def showwarning(message, category, filename, lineno, file=None, line=None):
        console.add("aviso", "python", f"{category.__name__}: {message} ({filename}:{lineno})")

    warnings.showwarning = showwarning
    handler = _LogHandler(level=logging.WARNING)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(handler)


def capture_qt_messages() -> None:
    from PySide6.QtCore import QtMsgType, qInstallMessageHandler

    levels = {
        QtMsgType.QtWarningMsg: "aviso",
        QtMsgType.QtCriticalMsg: "erro",
        QtMsgType.QtFatalMsg: "fatal",
    }

    def handler(kind, context, message):
        level = levels.get(kind)
        if level is not None:
            console.add(level, "qt", message)

    qInstallMessageHandler(handler)

"""Feedback from the beta (pedido 42): one zip with what the tester wrote and what helps
to reproduce it.

The zip has the tester's text, the app's version, the Mac and Python versions, the log
of the session and, if they agree, the summary (``results.yaml``) of the results shown,
never the 3MF or the part itself. They send it by email or any channel; nothing leaves
the Mac by itself.
"""

import datetime as dt
import json
import platform
import sys
import zipfile
from pathlib import Path

from fea3d import __version__


def system_info() -> dict:
    return {
        "fea3d": __version__,
        "macos": platform.mac_ver()[0] or platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "date": dt.datetime.now().isoformat(timespec="seconds"),
    }


def write_feedback(
    folder: str | Path, text: str, log: str = "", results: str | Path | None = None
) -> Path:
    """The feedback zip in ``folder`` (the Desktop by default in the app)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"FEA3D-feedback-{stamp}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("feedback.txt", text)
        archive.writestr("system.json", json.dumps(system_info(), indent=1))
        if log:
            archive.writestr("log.txt", log)
        if results is not None:
            summary = Path(results) / "results.yaml"
            if summary.exists():
                archive.write(summary, "results.yaml")
    return path

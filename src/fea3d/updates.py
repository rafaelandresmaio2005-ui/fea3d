"""Is there a newer FEA3D? (pedido 41)

The app reads a small JSON feed (``UPDATE_FEED``)::

    {"version": "1.0.1", "url": "https://.../FEA3D-1.0.1.dmg", "notes": "What changed"}

and offers the download when its version is newer than the running one. Installing is
opening the signed .dmg (pedido 39) and dragging the app, as macOS users expect; the
feed is checked at most once a day, in the background, and never blocks the app.
Without a feed (``UPDATE_FEED`` empty, until the download site exists) nothing happens.
"""

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from fea3d import __version__

UPDATE_FEED = os.environ.get("FEA3D_UPDATE_FEED", "")


@dataclass(frozen=True)
class Release:
    version: str
    url: str
    notes: str = ""


def version_key(text: str) -> tuple:
    """ "1.10.2" > "1.9" > "1.0.0" > "1.0.0rc1" > "1.0.0.dev0", as numbers."""
    match = re.match(r"(\d+(?:\.\d+)*)(?:(a|b|rc)(\d+))?(?:\.dev(\d+))?", text.strip())
    if not match:
        return (0,)
    numbers = tuple(int(n) for n in match.group(1).split("."))
    numbers = numbers + (0,) * (4 - len(numbers))
    stage = {"a": 0, "b": 1, "rc": 2, None: 3}[match.group(2)]
    if match.group(4) is not None and match.group(2) is None:
        stage = -1  # "1.0.0.dev0" comes before every pre-release of 1.0.0
    pre = int(match.group(3) or 0)
    dev = -1 if match.group(4) is None else int(match.group(4))
    final = 1 if match.group(4) is None else 0
    return (*numbers, stage, pre, final, dev)


def newer(feed: dict, current: str = __version__) -> Release | None:
    version = str(feed.get("version", ""))
    if version and version_key(version) > version_key(current):
        return Release(version, str(feed.get("url", "")), str(feed.get("notes", "")))
    return None


def check(feed_url: str = "", current: str = __version__, timeout: float = 5.0):
    """The newer release in the feed, or None (also when offline or there is no feed)."""
    feed_url = feed_url or UPDATE_FEED
    if not feed_url:
        return None
    try:
        with urllib.request.urlopen(feed_url, timeout=timeout) as response:
            feed = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return newer(feed, current)


def download(release: Release, folder, timeout: float = 60.0):
    """Save the release's installer (.dmg on macOS, .exe on Windows) in ``folder``."""
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = release.url.rstrip("/").rsplit("/", 1)[-1] or f"FEA3D-{release.version}"
    path = folder / name
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(release.url, timeout=timeout) as response:
        partial.write_bytes(response.read())
    partial.replace(path)
    return path


def open_installer(path) -> None:  # pragma: no cover - opens a window of the system
    """macOS: mount the .dmg (drag the new FEA3D over the old one in Applications);
    Windows: run the installer, which replaces the old version in place."""
    import subprocess
    import sys

    if sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    elif sys.platform == "win32":
        os.startfile(str(path))

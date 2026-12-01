"""Where FEA3D keeps the user's files (calibrated materials, licence), by system."""

import os
import sys
from pathlib import Path


def user_data() -> Path:
    """macOS: ~/Library/Application Support/FEA3D; Windows: %APPDATA%\\FEA3D;
    elsewhere ~/.local/share/fea3d. ``FEA3D_USER_DATA`` overrides it (tests)."""
    override = os.environ.get("FEA3D_USER_DATA")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "FEA3D"
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "FEA3D"
    return Path.home() / ".local" / "share" / "fea3d"

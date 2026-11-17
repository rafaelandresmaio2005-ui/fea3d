"""Calculation runner: executes ``fea3d.core`` jobs outside the UI process.

Rule: nothing in this package may import Qt, so it can be tested headless.
The UI talks to it through QProcess; the Qt side of that link lives in ``fea3d.ui``.
"""

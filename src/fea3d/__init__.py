"""FEA3D: finite element analysis of FDM 3D-printed parts.

Package layout:

- ``fea3d.core``: calculation core (schemas, units, materials, meshing, solvers).
  Never imports Qt, so it runs and is tested without opening windows.
- ``fea3d.compute``: runs calculations in a separate process (progress, cancel, errors).
  Never imports Qt either.
- ``fea3d.ui``: PySide6 desktop application.
"""

__version__ = "0.1.0.dev0"

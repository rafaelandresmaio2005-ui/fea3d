# FEA3D

**Will your 3D-printed part hold?** FEA3D is a desktop app that checks the strength of
FDM-printed parts the way they are actually printed: walls, infill pattern and density,
layer orientation and how well the layers bond. It reads the projects and G-code of
**Bambu Studio** and **Orca Slicer**, runs a finite-element analysis with an orthotropic
material, and tells you the safety factor, where the part is weakest and how it fails.

Generic FEA treats a printed part as a solid block of isotropic plastic. Printed parts
are weakest *across the layers*, which is exactly where they break; FEA3D models that.

> Documentation in Portuguese, with the full development log: [LEIA-ME.md](LEIA-ME.md).

## What it does

- **Opens your slicer project** (Bambu Studio / Orca Slicer 3MF) and the sliced G-code.
- **Supports and loads by clicking faces**: fixed or sliding supports, forces,
  pressures, and **bolts** (rigid spider through the hole, preload on the washer area).
  Several load cases per study.
- **Two analysis levels**
  - **N1**: walls, top/bottom and infill rebuilt from the print settings; the infill
    stiffness comes from a periodic unit cell of its pattern (gyroid, grid, cubic…).
  - **N2**: the real toolpath turned into voxels, each with the bead direction of its
    lines, solved with one brick per voxel (about 3 million elements in 6 minutes on
    an M3 Pro laptop).
- **Results**: Tsai-Wu safety factor in the bead axes, with an uncertainty range;
  displacement and the stresses that open layers (σ33, τ13, τ23); cuts, thresholds,
  probes and the list of critical points.
- **Compare 6 orientations** of the part on the bed.
- **Recommend settings**: the walls, infill and layers with the least plastic that still
  reach a target safety factor, and export them as a 3MF for the slicer.
- **Thermal history and layer bonding** from the G-code (reptation healing, WLF or
  Arrhenius), which can weaken the layer interfaces in N2.
- **PDF reports**, PNG maps and VTK fields for ParaView.
- **Materials**: PLA, PETG, ABS, ASA and TPU to start from (indicative values), your own
  materials from a datasheet, and **calibration from tensile tests** recorded on an
  ESP32 + HX711 test bench (firmware in `firmware/bancada`), with characteristic values.
- Service temperature and humidity; English and Portuguese interface; light and dark
  themes.

**Material values are not calibrated** until you test your filament: every result says
so, and the safety factor is given as a range.

## Install

**macOS (Apple silicon):** download `FEA3D-<version>.dmg` from the
[Releases](https://github.com/rafaelandresmaio2005-ui/fea3d/releases), open it and drag
FEA3D to Applications. The app is not signed yet: the first time, right-click it and
choose *Open*. To update, drag the new version over the old one (the app tells you when
there is one).

**Windows:** the installer scripts are in `packaging/windows` (PyInstaller + Inno Setup);
a Windows build has not been published yet.

## Run from source

```bash
bash ambiente/setup_mac.sh            # Python 3.13 environment in ~/.venvs/fea3d
~/.venvs/fea3d/bin/fea3d              # the app
~/.venvs/fea3d/bin/pytest             # ~700 tests (QT_QPA_PLATFORM=offscreen for CI)
```

Command-line tools: `fea3d-3mf`, `fea3d-gcode`, `fea3d-voxels`, `fea3d-report`,
`fea3d-thermal`, `fea3d-tests` (bench recording and analysis), `fea3d-validate`, and
`python -m fea3d.core.solver.n2_benchmark`.

## Status

Version 1.0.0, developed in Portugal. Verified against analytical solutions (cantilever,
plate with a hole, thick cylinder), N2 against N1, a thermal slab, and a numerical
regression suite in CI. Validation against real broken parts is the next step.

## Licence

[GNU AGPL-3.0-or-later](LICENSE). The Lucide icons (ISC) and the Inter typeface (SIL OFL)
keep their own licences, next to their files. FEA3D reads the slicers' files and
reproduces no code from them.

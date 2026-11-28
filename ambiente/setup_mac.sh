#!/usr/bin/env bash
# FEA3D — instala as dependências num Mac com Apple Silicon (sem código da app).
# Stack: interface PySide6 + PyVistaQt (VTK) + PySide6-QtAds; cálculo com scikit-fem e afins.
#
# Uso:  bash setup_mac.sh [pasta_do_ambiente]
# Por omissão o ambiente Python fica em ~/.venvs/fea3d, fora do Desktop: se o Desktop
# sincronizar com o iCloud, os milhares de ficheiros do ambiente iam sincronizar também.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${1:-$HOME/.venvs/fea3d}"
PY_FORMULA="python@3.13"

[ "$(uname -m)" = "arm64" ] || { echo "Este script é para Macs com Apple Silicon (arm64)."; exit 1; }
command -v brew >/dev/null || { echo "Instale primeiro o Homebrew: https://brew.sh"; exit 1; }
xcode-select -p >/dev/null 2>&1 || { echo "Corra primeiro: xcode-select --install"; exit 1; }

MACOS_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
if [ "$MACOS_MAJOR" -lt 15 ]; then
  echo "Aviso: o pytetwild só tem pacote pronto para macOS 15 ou mais recente."
  echo "Nesta versão o pip vai tentar compilá-lo e pode falhar; atualizar o macOS resolve."
fi

# --- Sistema (Homebrew) ---
brew install "$PY_FORMULA" pango   # pango: usado pelo WeasyPrint nos relatórios PDF
BREW_PREFIX="$(brew --prefix)"
PY="$(brew --prefix "$PY_FORMULA")/bin/python3.13"

# --- Ambiente Python ---
mkdir -p "$(dirname "$VENV")"
"$PY" -m venv "$VENV"
# O WeasyPrint precisa de encontrar as bibliotecas do Homebrew sempre que o ambiente está ativo.
if ! grep -q DYLD_FALLBACK_LIBRARY_PATH "$VENV/bin/activate"; then
  echo "export DYLD_FALLBACK_LIBRARY_PATH=\"$BREW_PREFIX/lib\${DYLD_FALLBACK_LIBRARY_PATH:+:\$DYLD_FALLBACK_LIBRARY_PATH}\"" >> "$VENV/bin/activate"
fi
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$HERE/requirements.in"
# O próprio pacote fea3d (src/), em modo editável: "import fea3d" funciona em qualquer pasta.
"$VENV/bin/python" -m pip install --no-deps -e "$HERE/.."
"$VENV/bin/python" -m pip freeze --exclude-editable > "$HERE/requirements.lock.txt"

# --- Verificação ---
export DYLD_FALLBACK_LIBRARY_PATH="$BREW_PREFIX/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
"$VENV/bin/python" - <<'PY'
import importlib

mods = ["PySide6", "PySide6QtAds", "pyvista", "pyvistaqt", "pydantic", "pint", "yaml",
        "numpy", "scipy", "numba", "pyamg", "trimesh", "manifold3d", "meshio", "lib3mf", "serial",
        "pytetwild", "gmsh", "skfem", "weasyprint", "jinja2", "pytest", "ruff", "fea3d"]
falhas = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:  # noqa: BLE001 — queremos listar todas as falhas
        falhas.append(f"{m}: {e}")
if falhas:
    raise SystemExit("Falharam:\n  " + "\n  ".join(falhas))
print("Todas as bibliotecas importam.")
PY

echo
echo "Ambiente pronto em $VENV"
echo "Para o ativar:  source $VENV/bin/activate"
echo "Versões instaladas: $HERE/requirements.lock.txt"
# Opcionais, não instalados: solver PETSc (brew install petsc && pip install petsc4py)
# e OpenVDB (brew install openvdb).

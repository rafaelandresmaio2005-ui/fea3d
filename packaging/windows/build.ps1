# Build the FEA3D installer for Windows (x64): PyInstaller, then Inno Setup.
# Needs: Python 3.13 with FEA3D's requirements (pip install -r ambiente/requirements.in),
# PyInstaller, and Inno Setup 6 (iscc on the PATH). Signing needs a code-signing
# certificate (signtool), optional: without it Windows SmartScreen warns on first run.
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Resolve-Path "$Here\..\.."
$Version = (Select-String -Path "$Root\src\fea3d\__init__.py" -Pattern '__version__ = "(.+)"').Matches[0].Groups[1].Value

python -m pip install --quiet pyinstaller
Remove-Item -Recurse -Force "$Root\build", "$Root\dist" -ErrorAction SilentlyContinue
pyinstaller --noconfirm --distpath "$Root\dist" --workpath "$Root\build" "$Here\fea3d-win.spec"

$env:QT_QPA_PLATFORM = "offscreen"; $env:FEA3D_SMOKE_TEST = "1"
& "$Root\dist\FEA3D\FEA3D.exe"
if ($LASTEXITCODE -ne 0) { throw "The built app does not start." }
Remove-Item Env:FEA3D_SMOKE_TEST; Remove-Item Env:QT_QPA_PLATFORM

if ($env:SIGN_CERT) {
  signtool sign /f $env:SIGN_CERT /p $env:SIGN_PASSWORD /tr http://timestamp.digicert.com /td sha256 /fd sha256 "$Root\dist\FEA3D\FEA3D.exe"
}
iscc /DVersion=$Version "$Here\installer.iss"
if ($env:SIGN_CERT) {
  signtool sign /f $env:SIGN_CERT /p $env:SIGN_PASSWORD /tr http://timestamp.digicert.com /td sha256 /fd sha256 "$Root\dist\FEA3D-$Version-setup.exe"
}
Write-Output "$Root\dist\FEA3D-$Version-setup.exe"

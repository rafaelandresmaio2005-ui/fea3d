#!/usr/bin/env bash
# Build, sign, notarize and package FEA3D.app (pedido 39).
#
#   bash packaging/macos/build.sh                # unsigned build, to try it locally
#   DEVELOPER_ID="Developer ID Application: Name (TEAMID)" \
#   NOTARY_PROFILE=fea3d bash packaging/macos/build.sh   # signed, notarized, stapled
#
# Signing needs an Apple Developer account (paid) and its "Developer ID Application"
# certificate in the keychain; notarizing needs a notarytool profile, made once with:
#   xcrun notarytool store-credentials fea3d --apple-id <id> --team-id <team> --password <app password>
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
VENV="${VENV:-$HOME/.venvs/fea3d}"
DIST="$ROOT/dist"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/src/fea3d/__init__.py")"

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --quiet pyinstaller
rm -rf "$ROOT/build" "$DIST"
pyinstaller --noconfirm --distpath "$DIST" --workpath "$ROOT/build" "$HERE/fea3d.spec"
APP="$DIST/FEA3D.app"

# Smoke test: the bundled app imports and builds its window off screen.
QT_QPA_PLATFORM=offscreen FEA3D_SMOKE_TEST=1 "$APP/Contents/MacOS/FEA3D" || {
  echo "The built app does not start."; exit 1; }

if [ -n "${DEVELOPER_ID:-}" ]; then
  codesign --force --deep --timestamp --options runtime \
    --entitlements "$HERE/entitlements.plist" --sign "$DEVELOPER_ID" "$APP"
  codesign --verify --deep --strict --verbose=2 "$APP"
fi

# The disk image: the app next to a shortcut to Applications, to drag it there (and to
# drag a new version over the old one to update).
DMG="$DIST/FEA3D-$VERSION.dmg"
STAGE="$DIST/dmg"
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "FEA3D $VERSION" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
rm -rf "$STAGE"

if [ -n "${DEVELOPER_ID:-}" ]; then
  codesign --timestamp --sign "$DEVELOPER_ID" "$DMG"
  if [ -n "${NOTARY_PROFILE:-}" ]; then
    xcrun notarytool submit "$DMG" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$DMG"
    spctl --assess --type open --context context:primary-signature --verbose "$DMG"
  fi
else
  echo "Not signed: set DEVELOPER_ID (and NOTARY_PROFILE) to sign and notarize."
fi
echo "$DMG"

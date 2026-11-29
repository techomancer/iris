#!/usr/bin/env bash
# Build and package IRIS for Windows: iris-win32, the native Windows app, as an
# installer (Inno Setup) and a portable zip, plus the CLI zip holding iris.exe
# and iris-ci.exe. The egui binary (iris-gui) is no longer packaged for
# Windows, as IRIS.app replaced it on macOS and iris-gtk on Linux.
#
# The files keep the names the egui ones had (IRIS-Setup-windows-* and
# IRIS-gui-windows-*), and the installer its AppId, so installing one upgrades
# an older IRIS in place. Only the program inside changes: iris-gui.exe becomes
# iris-win32.exe, and the installer removes the old one.
#
#   scripts/dist/package-windows.sh [options]
#
# Run it from Git Bash (what GitHub's Windows runners use for `shell: bash`).
# Needs 7-Zip (7z) and Inno Setup 6; set ISCC to the compiler's path if it is
# not in the default install location.
source "$(dirname "$0")/lib.sh"

parse_common_args "$@"
set -- ${REST[@]+"${REST[@]}"}
case "${1:-}" in
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; common_usage; exit 0 ;;
    "") ;;
    *) die "unknown option: $1" ;;
esac

case "$TARGET" in
    x86_64-pc-windows-*)  ARCH=x64 ;;
    aarch64-pc-windows-*) ARCH=arm64 ;;
    *) die "unsupported Windows target $TARGET" ;;
esac

need 7z cygpath
ISCC="${ISCC:-/c/Program Files (x86)/Inno Setup 6/ISCC.exe}"
[ -f "$ISCC" ] || command -v "$ISCC" >/dev/null 2>&1 \
    || die "Inno Setup compiler not found at '$ISCC' (choco install innosetup, or set ISCC)"

GUI_FEATURES=$(with_bundled "$GUI_FEATURES")
build_win32 "$TARGET" "$GUI_FEATURES"
build_cli "$TARGET" "$CLI_FEATURES"
REL=$(release_dir "$TARGET")
GUI_BIN="$REL/iris-win32.exe"
[ -f "$GUI_BIN" ] || die "$GUI_BIN was not built"

winpath() { cygpath -w "$1"; }

group_start "installer"
WORK=$(stage_dir)
printf '%s\n\n\n---\n\n\n' "$(cat LICENSE)" > "$WORK/COMBINED-LICENSE.txt"
cat LICENSE-libchdman-rs.txt >> "$WORK/COMBINED-LICENSE.txt"
# Git Bash rewrites arguments that look like POSIX paths, and ISCC's /D, /O and
# /F switches do; without this it sees them as extra script filenames.
MSYS2_ARG_CONV_EXCL='*' "$ISCC" "/DMyAppVersion=$VERSION" "/DTargetArch=$ARCH" \
    "/DSourceDir=$(winpath "$REL")" \
    "/DAssetsDir=$(winpath "$DIST_ROOT/iris-gui/assets/icons")" \
    "/DLicenseFile=$(winpath "$WORK/COMBINED-LICENSE.txt")" \
    "/O$(winpath "$OUT_DIR")" \
    "/FIRIS-Setup-windows-${ARCH}-${VERSION}" \
    "$(winpath "$DIST_ROOT/installer/iris-gui.iss")"
rm -rf "$WORK"
[ -f "$OUT_DIR/IRIS-Setup-windows-${ARCH}-${VERSION}.exe" ] || die "the installer was not produced"
group_end

group_start "portable zip"
S=$(stage_dir)
GUI_ZIP="$OUT_DIR/IRIS-gui-windows-${ARCH}-${VERSION}.zip"
cp "$GUI_BIN" iris-gui/assets/icons/icon.ico LICENSE LICENSE-libchdman-rs.txt "$S/"
(cd "$S" && 7z a -bso0 "$(winpath "$GUI_ZIP")" *)
rm -rf "$S"
verify_members "$GUI_ZIP" iris-win32.exe icon.ico LICENSE LICENSE-libchdman-rs.txt
# The egui app is not shipped any more; make sure it cannot ride along.
if 7z l -ba "$(winpath "$GUI_ZIP")" | grep -qi 'iris-gui\.exe'; then
    die "$(basename "$GUI_ZIP") holds iris-gui.exe; only iris-win32.exe is shipped"
fi
group_end

group_start "CLI zip"
CLI="$OUT_DIR/IRIS-cli-windows-${ARCH}-${VERSION}.zip"
S=$(stage_dir)
cp "$REL/iris.exe" "$REL/iris-ci.exe" LICENSE LICENSE-libchdman-rs.txt "$S/"
(cd "$S" && 7z a -bso0 "$(winpath "$CLI")" *)
rm -rf "$S"
verify_members "$CLI" iris.exe iris-ci.exe LICENSE LICENSE-libchdman-rs.txt
group_end

log "done:"; ls -lh "$OUT_DIR" >&2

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

# Windows on ARM ships without the CPU JIT (jitv2): in a Windows 11 ARM VM
# (VMware on Apple silicon) the guest stalled with the CPU thread busy and
# 0-1 MIPS while the PROM drew its textport, and ran normally with
# IRIS_JIT_DISPATCH=off (2026-11-29). jitv2 works on arm64 macOS and Linux;
# put it back here once the Windows arm64 cause is found. The graphics JITs
# (gpujit) stay.
without_feature() {
    local list=",$1," f
    shift
    for f in "$@"; do list=${list//,$f,/,}; done
    list=${list#,}
    echo "${list%,}"
}
if [ "$ARCH" = arm64 ]; then
    GUI_FEATURES=$(without_feature "$GUI_FEATURES" iris/jitv2 jitv2)
    CLI_FEATURES=$(without_feature "$CLI_FEATURES" jitv2)
    log "Windows arm64: without jitv2 (gui: $GUI_FEATURES; cli: $CLI_FEATURES)"
fi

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

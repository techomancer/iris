#!/usr/bin/env bash
# Build iris-gtk, the GTK 4 app, as a self-contained AppImage with quick-sharun.
#
#   scripts/dist/appimage.sh [options] [--install-deps]
#
# Meant for the Arch Linux container CI uses (ghcr.io/pkgforge-dev/archlinux):
# quick-sharun collects libraries from the running system, and it writes into
# /usr, so run it as root in a throwaway container, not on your desktop.
# --install-deps installs the pacman packages it needs first.
#
# ANYLINUX_REF picks the Anylinux-AppImages revision the tools come from
# (default refs/heads/main; quick-sharun sha256-pins what it downloads itself).
source "$(dirname "$0")/lib.sh"

INSTALL_DEPS=0
parse_common_args "$@"
set -- ${REST[@]+"${REST[@]}"}
while [ $# -gt 0 ]; do
    case "$1" in
        --install-deps) INSTALL_DEPS=1; shift ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; common_usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

case "$TARGET" in
    x86_64-*)  ARCH=x64 ;;
    aarch64-*) ARCH=arm64 ;;
    *) die "no AppImage for $TARGET" ;;
esac

ANYLINUX_REF="${ANYLINUX_REF:-refs/heads/main}"
TOOLS="https://raw.githubusercontent.com/pkgforge-dev/Anylinux-AppImages/${ANYLINUX_REF}/useful-tools"

if [ "$INSTALL_DEPS" = 1 ]; then
    group_start "pacman dependencies"
    pacman -Syu --noconfirm \
        base-devel cmake rust clang alsa-lib gtk3 gtk4 libadwaita openssl pkgconf v4l-utils \
        adwaita-icon-theme \
        wget curl git \
        libxcb libxcursor libxi libxkbcommon libxkbcommon-x11 libxrandr libxtst \
        wayland wayland-protocols mesa vulkan-icd-loader \
        xorg-server-xvfb strace dbus file patchelf \
        desktop-file-utils shared-mime-info zsync
    group_end
fi
need wget

GUI_FEATURES=$(with_bundled "$GUI_FEATURES")
build_gtk "$TARGET" "$GUI_FEATURES"

WORK=$(stage_dir)
group_start "debloated runtime packages + quick-sharun"
wget --retry-connrefused --tries=30 -q "$TOOLS/get-debloated-pkgs.sh" -O "$WORK/get-debloated-pkgs.sh"
wget --retry-connrefused --tries=30 -q "$TOOLS/quick-sharun.sh" -O "$WORK/quick-sharun"
chmod +x "$WORK/get-debloated-pkgs.sh" "$WORK/quick-sharun"
(cd "$WORK" && ./get-debloated-pkgs.sh --add-common --add-mesa --prefer-nano)
group_end

# quick-sharun reads the app out of /usr, not out of target/.
install -Dm755 "$(release_dir "$TARGET")/iris-gtk" /usr/bin/iris-gtk
install -Dm644 iris-gui/assets/icons/icon-256.png /usr/share/icons/hicolor/256x256/apps/iris-gtk.png
install -Dm644 iris-gui/frontends/gtk4/iris-gtk.desktop /usr/share/applications/iris-gtk.desktop

group_start "AppImage"
# appimagetool reads OUTPATH/OUTNAME/VERSION, and emits the .zsync from
# GITHUB_REPOSITORY when that is set. Do not override APPIMAGETOOL_LINK:
# quick-sharun sha256-checks the appimagetool it ships with.
export OUTPATH="$OUT_DIR"
# The file name stays IRIS-gui-*: it is the same download, now carrying the
# GTK app, so existing links and the .zsync keep working.
export OUTNAME="IRIS-gui-linux-${ARCH}-${VERSION}.AppImage"
export VERSION
export ICON=/usr/share/icons/hicolor/256x256/apps/iris-gtk.png
export DESKTOP=/usr/share/applications/iris-gtk.desktop
# libdbus is dlopened when a file dialog opens, so strace mode never sees it
# and it has to be named. The egui app needed this because rfd reaches the XDG
# desktop portal through libdbus, and without it every Browse button fell
# through to zenity, which most systems do not have (techomancer/iris#457).
# GTK's own file dialog goes through GIO's GDBus instead and should not need
# it, but it is a couple of hundred kilobytes and the portal stack around it
# is not all GIO, so keep carrying it. The portal itself runs on the host, so
# a 64-bit libdbus here also serves a host whose own libdbus is 32-bit.
LIBDBUS=/usr/lib/libdbus-1.so.3
[ -e "$LIBDBUS" ] || die "$LIBDBUS not found (install dbus)"
(cd "$WORK" && ./quick-sharun /usr/bin/iris-gtk "$LIBDBUS")
# Check it landed: an AppImage without it builds and starts fine.
find "$WORK/AppDir" -name 'libdbus-1.so.3*' | grep -q . \
    || die "libdbus-1.so.3 was not bundled; the file dialogs would not reach the portal"

# quick-sharun sees libgtk-4 and brings the GSettings schemas, the gdk-pixbuf
# loaders and their caches, the immodules and the GIO modules. It copies only
# the hicolor icon theme, though, and GTK 4 and libadwaita draw their controls
# from Adwaita: without it a host that has no Adwaita of its own shows
# broken-image boxes for the window buttons, the arrows and the check marks.
# Carry it the same way quick-sharun carries hicolor.
ADWAITA=/usr/share/icons/Adwaita
[ -d "$ADWAITA" ] || die "$ADWAITA not found (install adwaita-icon-theme)"
mkdir -p "$WORK/AppDir/share/icons"
cp -r "$ADWAITA" "$WORK/AppDir/share/icons/"
[ -d "$WORK/AppDir/share/icons/Adwaita" ] \
    || die "the Adwaita icon theme was not bundled; GTK's own controls would draw as missing images"

(cd "$WORK" && ./quick-sharun --make-appimage)
group_end
rm -rf "$WORK"

[ -f "$OUT_DIR/$OUTNAME" ] || die "quick-sharun did not produce $OUTNAME"
log "done:"; ls -lh "$OUT_DIR" >&2

# The Linux packages carry iris-gtk, and three things about that bite

Status: current (2026-11-28).

`scripts/dist/package-linux.sh` and `scripts/dist/appimage.sh` build and ship
`iris-gtk`, not the egui `iris-gui`. Windows ships `iris-win32` (since the
same day) and macOS `iris-appkit`, so no package carries egui. The artifact names (`IRIS-gui-linux-<arch>-<version>.*`) and the
deb/rpm package name (`iris-gui`) were deliberately kept, so installing a new
package upgrades an older IRIS in place. Only the installed program changed,
from `/usr/bin/iris-gui` to `/usr/bin/iris-gtk`.

Three traps, each of which produced a wrong package before it was found.

## 1. The binary asset path must be exactly `target/release/<bin>`

cargo-deb and cargo-generate-rpm special-case a source path that *starts* with
`target/release/` and rewrite it to `target/<triple>/release/` when `--target`
is passed. The distribution scripts always pass `--target`.

`iris-gui/frontends/gtk4/Cargo.toml` first spelled the path relative to the
crate, `../../../target/release/iris-gtk`, which resolves to the same file on a
host build and looks right. It is not rewritten. cargo-deb says so and carries
on:

    warning: Only source paths starting with exactly 'target/release/' are
    detected as Cargo target dir. '../../../target/release/iris-gtk' does not
    match the pattern, and will not be built

The deb it then built held the **unstripped host** binary (180 MB) instead of
the stripped `--target` one (32 MB), and on a cross build, where nothing is in
`target/release/`, it would have packaged whatever stale host binary was there
or failed. Every other asset path *is* relative to the crate directory; only
this one prefix is magic.

## 2. cargo-generate-rpm's `-p` is a directory, cargo-deb's is a name

    cargo deb          -p iris-gui-gtk              # package name
    cargo generate-rpm -p iris-gui/frontends/gtk4   # path to the crate

`cargo generate-rpm -p iris-gui-gtk` fails with
`No such file or directory (os error 2): iris-gui-gtk/Cargo.toml`, in spite of
its `--help` saying "Name of a crate in the workspace". The two looked
identical for years only because the egui crate is named `iris-gui` and lives
in `iris-gui/`.

## 3. quick-sharun does not bundle Adwaita

quick-sharun detects GTK 4 by `libgtk-4*.so*` and brings the GSettings schemas,
the gdk-pixbuf loaders and their caches, the immodules and the GIO modules on
its own, so the AppImage needs no extra arguments for them. Its
`_deploy_datadirs` copies only the **hicolor** icon theme, though. GTK 4 and
libadwaita draw window controls, arrows and check marks from **Adwaita**, so on
a host without its own copy those come out as missing-image boxes. `appimage.sh`
installs `adwaita-icon-theme` in the container and copies
`/usr/share/icons/Adwaita` into `AppDir/share/icons/` itself, with a check that
it landed, the same way the `libdbus` bundling is checked.

## Checking a change here without CI

`--skip-build` packages binaries already in `target/<triple>/release`, so a
host build can be tested in seconds:

    cp target/release/{iris-gtk,iris,iris-ci} target/x86_64-unknown-linux-gnu/release/
    scripts/dist/package-linux.sh --skip-build --target x86_64-unknown-linux-gnu \
        --version 9.9.9 --formats deb,rpm,pkg,tar --out /tmp/dist

Then read the results, which is how traps 1 and 2 were found:

    dpkg-deb -f /tmp/dist/*.deb Package Version Architecture Depends
    dpkg-deb -c /tmp/dist/*.deb | grep usr/bin      # size tells you WHICH binary
    rpm -qp --requires /tmp/dist/*.rpm
    tar --zstd -xOf /tmp/dist/*.pkg.tar.zst .PKGINFO

A version string with a `-` in it makes the rpm step fail (`invalid version`);
rpm allows only alphanumerics, `. _ + % { } ~ ^`. Use `9.9.9`, not `9.9.9-test`.

The AppImage cannot be built this way: quick-sharun writes into `/usr` and
collects libraries from the running system, so it needs the Arch container,
as root. Only CI proves that path.

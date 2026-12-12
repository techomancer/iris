# Distribution builds

Every file IRIS publishes is made by a script in this directory. The GitHub
workflows install toolchains and call these scripts with explicit options, so
a local run with the same options produces the same files. Output goes to
`dist/` unless you pass `--out`.

| Script | Makes |
|---|---|
| `package-windows.sh` | the Windows app (`iris-win32`) as an Inno Setup installer and a portable zip; plus the CLI zip (run from Git Bash) |
| `package-macos.sh` | universal `IRIS.app` (the AppKit app) as dmg and zip, universal CLI tarball; signs and notarizes when credentials are set |
| `macos-bundle.sh` | just the egui `IRIS.app`, which macOS packages no longer ship: builds iris-gui, adds Info.plist and icon, signs |
| `iris-gui/frontends/appkit/scripts/bundle.sh` | just the AppKit `IRIS.app`: builds iris-appkit (or wraps `--binary`), adds Info.plist and icon, signs |
| `package-linux.sh` | the GTK app (`iris-gtk`) as deb, rpm, Arch pkg, optional GUI tarball; plus the CLI tarball |
| `appimage.sh` | the GTK app as an AppImage (in the Arch container CI uses) |
| `version.sh` | the version string: `nightly.YYYY.MM.DD`, `X.Y.Z`, or `dev.<commit>` |
| `release-notes.sh` | the release body with the downloads table, and the list of expected files |
| `publish-github.sh` | replaces a GitHub release with the files in a directory |

The packaging scripts take the same options:

```
--version V          default dev.<commit>
--target TRIPLE      default the host
--gui-features LIST  default the shipping set in lib.sh (DEFAULT_GUI_FEATURES)
--cli-features LIST  default the shipping set in lib.sh (DEFAULT_CLI_FEATURES)
--out DIR            default dist/
--skip-build         package what is already in target/
```

Packaged GUIs always add `bundled`, which hides the tools that only make sense
in a source checkout.

Examples:

```
scripts/dist/macos-bundle.sh                         # dist/IRIS.app, universal
scripts/dist/macos-bundle.sh --arch arm64 --features iris/lightning
scripts/dist/package-linux.sh --version 1.2.3
```

## Workflows

- `build.yml` builds everything for one commit and checks that every file the
  downloads table links to exists. Run it by hand to test a branch. It also
  boots three IRIX disks, each downloaded from a pinned URL and checked against
  a pinned SHA-256, to a login prompt on Linux, macOS and Windows with
  `iris-ci boot-test`: IRIX 5.3 and 6.5.22 on an Indy and IRIX 6.5.30 on an
  O2, each on the machine's built-in PROM. A failed boot stops the nightly or
  release from publishing. Each disk boots twice. With the PROM console on
  serial it watches for `login:`. With the console on the graphics board,
  where IRIX draws its login on the framebuffer only, `iris-ci screen-wait`
  waits for the screen to match the disk's golden in `scripts/boot-goldens/`
  (`indy-irix53.png`, `indy-irix6522.png`, `o2-irix6530.png`). The logs and
  screenshots are attached to the run, with a diff image when the screen does
  not match.
- `nightly.yml` runs daily at 05:00 UTC, builds `main` as
  `nightly.YYYY.MM.DD`, and replaces the single `nightly` pre-release. It skips
  the day when `main` has not moved.
- `release.yml` runs when a `vX.Y.Z` tag is pushed and publishes release
  `X.Y.Z`. Every other Friday at 15:00 UTC it also releases `main` by
  itself as `vYYYY.MM.DD`, the day's date, unless `main` has not moved since
  the latest release.
- `appstore.yml` (manual) builds the sandboxed, JIT-free App Store app (the
  native Mac app) and uploads it to App Store Connect. Its version is the one
  in `scripts/dist/appstore-version` (or the `version` input) and stays the
  same until the next release, so only the first TestFlight build of each
  version waits for Beta App Review. The version must stay above
  `20260824.1231`, a date-style version Apple approved before, so it is the
  date the release started (`20261129`); the release's name, `2.0` in
  `scripts/dist/appstore-name`, is what About and App Store Connect show. Its
  build number is `20261129.<run>`, the workflow's run number after a fixed
  first part that keeps it above the dated builds uploaded before.

## macOS signing and notarization

`build.yml` signs and notarizes the macOS app and CLI when these repository
secrets exist, and falls back to ad-hoc signing with a warning when they do
not:

| Secret | What it is |
|---|---|
| `MACOS_CERTIFICATE` | base64 of a .p12 holding the **Developer ID Application** certificate and its private key |
| `MACOS_CERTIFICATE_PWD` | the .p12 password |
| `APP_STORE_CONNECT_KEY_ID`, `APP_STORE_CONNECT_ISSUER_ID`, `APP_STORE_CONNECT_PRIVATE_KEY` | App Store Connect API key (base64 of the .p8), used for notarization. The App Store workflow already uses these. |
| `MACOS_NOTARIZE_APPLE_ID`, `MACOS_NOTARIZE_PASSWORD`, `MACOS_TEAM_ID` | alternative to the API key: Apple ID, app-specific password, team ID |

Locally, `package-macos.sh` reads `MACOS_SIGN_IDENTITY` and either
`NOTARY_KEY_ID`/`NOTARY_ISSUER_ID`/`NOTARY_KEY_PATH` or
`NOTARY_APPLE_ID`/`NOTARY_PASSWORD`/`NOTARY_TEAM_ID`.

## Versions

The version goes into the About window, `iris-ci --version`, the macOS
Info.plist, the Windows installer and every file name. deb and rpm versions
need a leading digit, so a nightly is packaged as `0~nightly.YYYY.MM.DD`,
which sorts below any real release.

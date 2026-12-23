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
| `package-android.sh` | the Android app: an APK to install by hand, or the bundle Google Play takes |
| `upload-play.sh` | puts a bundle on a Google Play testing track |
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
  `20261129`, the date-style version Apple approved last, so it is the
  date the release started (`20261222`); the release's name, `2.1` in
  `scripts/dist/appstore-name`, is what About and App Store Connect show. Its
  build number is `20261129.<run>`, the workflow's run number after a fixed
  first part that keeps it above the dated builds uploaded before.

- `play.yml` (manual) is the same for Google Play: it checks the secrets,
  builds and signs the Android bundle and uploads it to a testing track.
  `preflight_only` stops after the check, `validate_only` before the upload.
  The version people see is in `scripts/dist/play-version` (or the `version`
  input); the version code Play orders builds by is the workflow's run number
  times ten plus the attempt, so it always rises.

## Google Play

Play serves Android tablets, foldables, Chromebooks and Googlebooks alike, from
one bundle. Someone with a Play developer account has to set it up once; none
of it can be done from this repository:

1. **Create the app** in the [Play Console](https://play.google.com/console):
   free, and an app rather than a game. The package name,
   `io.github.danifunker.iris`, is fixed by the first upload.
2. **Make an upload key** and keep a copy somewhere safe:
   `keytool -genkeypair -v -keystore upload.jks -alias upload -keyalg RSA -keysize 4096 -validity 10000`.
   The alias must be `upload`. Use a key made for this app: anyone who can push
   to this repository can use its secrets.
3. **Add the two keystore secrets** in the table below.
4. **Upload the first bundle by hand.** Play's API cannot do it for a new app.
   Run `play.yml` with `validate_only` and it attaches the bundle to the run;
   release that under Testing > Internal testing, with a list of testers.
   Accept Play App Signing: Google holds the key devices see, so a lost upload
   key can be replaced. Do not upload a bundle built elsewhere: a version code
   above the workflow's next one would block it.
5. **Make a service account** for this app in a Google Cloud project, and
   enable the **Google Play Android Developer API** in that project. Invite the
   account's address in the Play Console under Users and permissions, with
   *Release apps to testing tracks* for this app only. Add its JSON key as
   `PLAY_SERVICE_ACCOUNT`.
6. **Run `play.yml` with `preflight_only`.** It says whether the key opens and
   whether Play lets the account in. "API has not been used in project" means
   the API is not enabled. "The caller does not have permission" means the
   invitation is missing or has not taken effect yet; it can also come at the
   very end of an upload, which the preflight cannot foresee.

| Secret | What it is |
|---|---|
| `ANDROID_UPLOAD_KEYSTORE` | base64 of `upload.jks` |
| `ANDROID_UPLOAD_KEYSTORE_PASSWORD` | its password |
| `PLAY_SERVICE_ACCOUNT` | the service account's JSON key; not needed with `validate_only` |

If Play says that only draft releases can be made, the first release has not
been rolled out yet: do that, or choose the `draft` status. A new personal
developer account must also run a closed test before it may publish; the
console says how many testers and days it wants. The workflow never releases to
production: promote a build that testers have had.

What the console asks, and what is true of this app:

- **Devices.** Leave phones out under Reach and devices > Device catalog. The
  manifest does not exclude small screens, because that would exclude
  foldables, which Play judges by their outer screen.
- **Data safety.** Nothing is collected or shared; `PRIVACY.md` is the policy
  to link.
- **Camera.** The app asks for the `CAMERA` permission, for the picture of an
  emulated Indy's IndyCam, when a machine or Camera Test first needs it. The
  frames are used on the device, while IRIS is on the screen, and nothing is
  sent to anyone, so under Data safety they are not "collected". Play wants a
  privacy policy that names the camera; `PRIVACY.md` does. The camera is
  marked as not required, so devices without one still get the app.
- **Foreground service.** If asked: type `shortService`, to save the state of
  a running machine when the app leaves the screen.
- **App access.** No sign-in. Reviewers have no IRIX disk, so say that a new
  machine starts to its PROM without one: New Machine, Continue to the end,
  Power On.
- **Listing.** Screenshots of a tablet and a Chromebook are separate slots.
  Say that IRIX is not included.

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

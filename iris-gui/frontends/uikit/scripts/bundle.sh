#!/usr/bin/env bash
# Build iris-uikit and wrap it in "IRIS.app" for an iPad, or for the iOS
# simulator, and optionally install it.
#
#   iris-gui/frontends/uikit/scripts/bundle.sh [options]
#
# Options:
#   --sim                   build for the simulator (signed ad hoc) instead of a device
#   --profile P             cargo profile (default: release; `developer` builds faster)
#   --bundle-id ID          CFBundleIdentifier (default: io.techomancer.iris.ipad).
#                           A device build needs one your provisioning profile covers.
#   --sign IDENTITY         codesign identity for a device ("Apple Development: ...")
#   --provisioning-profile F   the .mobileprovision to embed (device builds)
#   --install [DEVICE]      install it: on the booted simulator (or the one named),
#                           or with devicectl on the iPad named (see
#                           `xcrun devicectl list devices`)
#   --out DIR               where IRIS.app goes (default: dist/ios or dist/ios-sim)
#
# Needs the iOS Rust targets: rustup target add aarch64-apple-ios aarch64-apple-ios-sim
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
SIM=0
PROFILE=release
BUNDLE_ID=io.techomancer.iris.ipad
IDENTITY=""
PROVISION=""
INSTALL=0
DEVICE=""
OUT=""
FEATURES=lightning

while [ $# -gt 0 ]; do
    case "$1" in
        --sim) SIM=1; shift ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --bundle-id) BUNDLE_ID="$2"; shift 2 ;;
        --sign) IDENTITY="$2"; shift 2 ;;
        --provisioning-profile) PROVISION="$2"; shift 2 ;;
        --install)
            INSTALL=1; shift
            if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then DEVICE="$1"; shift; fi ;;
        --out) OUT="$2"; shift 2 ;;
        *) echo "bundle.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

if [ "$SIM" = 1 ]; then
    TARGET=aarch64-apple-ios-sim; PLATFORM=iPhoneSimulator; SDK=iphonesimulator
else
    TARGET=aarch64-apple-ios; PLATFORM=iPhoneOS; SDK=iphoneos
    if [ -z "$IDENTITY" ] || [ -z "$PROVISION" ]; then
        echo "bundle.sh: a device build needs --sign IDENTITY and --provisioning-profile FILE" >&2
        echo "  (list identities with: security find-identity -v -p codesigning)" >&2
        exit 2
    fi
fi
OUT="${OUT:-$ROOT/dist/$([ "$SIM" = 1 ] && echo ios-sim || echo ios)}"

# rustup's cargo and rustc, which read rust-toolchain.toml. A Homebrew Rust
# earlier on PATH does not, and has no iOS targets; cargo runs whichever rustc
# PATH finds first, so rustup's directory goes in front.
[ -d "$HOME/.cargo/bin" ] && export PATH="$HOME/.cargo/bin:$PATH"
CARGO="${CARGO:-cargo}"

export IPHONEOS_DEPLOYMENT_TARGET=17.0
(cd "$ROOT" && "$CARGO" build --profile "$PROFILE" -p iris-gui-uikit --features "$FEATURES" --target "$TARGET")

DIR="$PROFILE"; [ "$PROFILE" = dev ] && DIR=debug
BIN="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/$DIR/iris-uikit"
VERSION="0.1.0"
BUILD=$(git -C "$ROOT" rev-list --count HEAD 2>/dev/null || echo 1)
SDK_VERSION=$(xcrun --sdk "$SDK" --show-sdk-version)

APP="$OUT/IRIS.app"
rm -rf "$APP"
mkdir -p "$APP"
cp "$BIN" "$APP/iris-uikit"

# Family 1 (iPhone) too, so the app also runs on the simulators that come
# with Xcode; the layout is made for an iPad.
cat > "$APP/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
    <key>CFBundleExecutable</key><string>iris-uikit</string>
    <key>CFBundleName</key><string>IRIS</string>
    <key>CFBundleDisplayName</key><string>IRIS</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>CFBundleVersion</key><string>$BUILD</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleSupportedPlatforms</key><array><string>$PLATFORM</string></array>
    <key>DTPlatformName</key><string>$SDK</string>
    <key>DTSDKName</key><string>$SDK$SDK_VERSION</string>
    <key>MinimumOSVersion</key><string>$IPHONEOS_DEPLOYMENT_TARGET</string>
    <key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
    <key>UIRequiredDeviceCapabilities</key><array><string>arm64</string><string>metal</string></array>
    <key>UILaunchScreen</key><dict/>
    <key>UIApplicationSupportsIndirectInputEvents</key><true/>
    <key>UIFileSharingEnabled</key><true/>
    <key>LSSupportsOpeningDocumentsInPlace</key><true/>
    <key>UISupportedInterfaceOrientations~ipad</key>
    <array>
        <string>UIInterfaceOrientationLandscapeLeft</string>
        <string>UIInterfaceOrientationLandscapeRight</string>
        <string>UIInterfaceOrientationPortrait</string>
        <string>UIInterfaceOrientationPortraitUpsideDown</string>
    </array>
    <key>UIApplicationSceneManifest</key>
    <dict>
        <key>UIApplicationSupportsMultipleScenes</key><false/>
        <key>UISceneConfigurations</key>
        <dict>
            <key>UIWindowSceneSessionRoleApplication</key>
            <array>
                <dict>
                    <key>UISceneConfigurationName</key><string>Default</string>
                    <key>UISceneDelegateClassName</key><string>IRISSceneDelegate</string>
                </dict>
            </array>
        </dict>
    </dict>
</dict>
</plist>
PLIST
plutil -lint "$APP/Info.plist" >/dev/null

if [ "$SIM" = 1 ]; then
    codesign --force --sign - --timestamp=none "$APP"
else
    cp "$PROVISION" "$APP/embedded.mobileprovision"
    ENT=$(mktemp -t iris-entitlements)
    security cms -D -i "$PROVISION" > "$ENT.profile"
    /usr/libexec/PlistBuddy -x -c 'Print :Entitlements' "$ENT.profile" > "$ENT"
    codesign --force --sign "$IDENTITY" --entitlements "$ENT" --timestamp=none "$APP"
    rm -f "$ENT" "$ENT.profile"
fi
echo "bundle.sh: $APP"

if [ "$INSTALL" = 1 ]; then
    if [ "$SIM" = 1 ]; then
        xcrun simctl install "${DEVICE:-booted}" "$APP"
    else
        [ -n "$DEVICE" ] || { echo "bundle.sh: --install needs the iPad's name or id" >&2; exit 2; }
        xcrun devicectl device install app --device "$DEVICE" "$APP"
    fi
fi

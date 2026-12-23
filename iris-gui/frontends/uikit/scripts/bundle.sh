#!/usr/bin/env bash
# Build iris-uikit and wrap it in "IRIS.app" for an iPad or iPhone, or for
# the iOS simulator, and optionally install it.
#
#   iris-gui/frontends/uikit/scripts/bundle.sh [options]
#
# Options:
#   --sim                   build for the simulator (signed ad hoc) instead of a device
#   --profile P             cargo profile (default: release; `developer` builds faster)
#   --bundle-id ID          CFBundleIdentifier (default: io.github.danifunker.iris,
#                           the Mac app's, so the two are one App Store app).
#                           A device build needs one your provisioning profile covers.
#   --sign IDENTITY         codesign identity for a device ("Apple Development: ...")
#   --provisioning-profile F   the .mobileprovision to embed (device builds)
#   --install [DEVICE]      install it: on the booted simulator (or the one named),
#                           or with devicectl on the iPad or iPhone named (see
#                           `xcrun devicectl list devices`)
#   --out DIR               where IRIS.app goes (default: dist/ios or dist/ios-sim)
#   --ipad-only             leave iPhones out (UIDeviceFamily 2 alone). Not for
#                           App Store uploads, which carry both: App Store
#                           Connect does not let a later build drop a device
#                           family an approved one had
#   --ipa                   also make IRIS.ipa beside it, for App Store Connect
#                           (sign with an Apple Distribution identity and an App
#                           Store profile; upload with Transporter or
#                           `xcrun altool --upload-app`)
#   --version V             CFBundleShortVersionString (default: 0.1.0)
#   --build-version N       CFBundleVersion (default: the commit count); every
#                           upload to App Store Connect needs a higher one
#
# The App ID needs the Increased Memory Limit and Extended Virtual Addressing
# capabilities for large machines; their entitlements come from the profile.
#
# Needs the iOS Rust targets: rustup target add aarch64-apple-ios aarch64-apple-ios-sim
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
SIM=0
PROFILE=release
BUNDLE_ID=io.github.danifunker.iris
IDENTITY=""
PROVISION=""
INSTALL=0
DEVICE=""
OUT=""
FEATURES=lightning
IPHONE=1
IPA=0
VERSION="0.1.0"
BUILD=""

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
        --ipad-only) IPHONE=0; shift ;;
        --iphone) shift ;;  # the default now; still taken
        --ipa) IPA=1; shift ;;
        --version) VERSION="$2"; shift 2 ;;
        --build-version) BUILD="$2"; shift 2 ;;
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
BUILD="${BUILD:-$(git -C "$ROOT" rev-list --count HEAD 2>/dev/null || echo 1)}"
SDK_VERSION=$(xcrun --sdk "$SDK" --show-sdk-version)
SDK_BUILD=$(xcrun --sdk "$SDK" --show-sdk-build-version)
# What Xcode writes into every app it builds. App Store Connect reads them to
# check the app was built with an SDK and Xcode it still accepts.
XCODE_VERSION=$(xcodebuild -version | awk '/^Xcode/ {print $2}')
XCODE_BUILD=$(xcodebuild -version | awk '/^Build version/ {print $3}')
IFS=. read -r XC_MAJOR XC_MINOR XC_PATCH <<< "$XCODE_VERSION"
DT_XCODE=$(printf '%d%d%d' "$XC_MAJOR" "${XC_MINOR:-0}" "${XC_PATCH:-0}")
[ "$XC_MAJOR" -lt 10 ] && DT_XCODE="0$DT_XCODE"

APP="$OUT/IRIS.app"
rm -rf "$APP"
mkdir -p "$APP"
cp "$BIN" "$APP/iris-uikit"

FAMILY="<integer>2</integer>"
[ "$IPHONE" = 1 ] && FAMILY="<integer>1</integer><integer>2</integer>"
cp "$ROOT/iris-gui/frontends/uikit/PrivacyInfo.xcprivacy" "$APP/"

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
    <key>DTSDKBuild</key><string>$SDK_BUILD</string>
    <key>DTPlatformVersion</key><string>$SDK_VERSION</string>
    <key>DTPlatformBuild</key><string>$SDK_BUILD</string>
    <key>DTXcode</key><string>$DT_XCODE</string>
    <key>DTXcodeBuild</key><string>$XCODE_BUILD</string>
    <key>DTCompiler</key><string>com.apple.compilers.llvm.clang.1_0</string>
    <key>BuildMachineOSBuild</key><string>$(sw_vers -buildVersion)</string>
    <key>MinimumOSVersion</key><string>$IPHONEOS_DEPLOYMENT_TARGET</string>
    <key>UIDeviceFamily</key><array>$FAMILY</array>
    <key>NSCameraUsageDescription</key><string>Provides the IndyCam video input for SGI Indy emulation (VINO device).</string>
    <key>ITSAppUsesNonExemptEncryption</key><false/>
    <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
    <key>UIRequiresFullScreen</key><false/>
    <key>UIRequiredDeviceCapabilities</key><array><string>arm64</string><string>metal</string></array>
    <key>UILaunchScreen</key><dict/>
    <key>UIApplicationSupportsIndirectInputEvents</key><true/>
    <key>UIFileSharingEnabled</key><true/>
    <key>LSSupportsOpeningDocumentsInPlace</key><true/>
    <key>UISupportedInterfaceOrientations</key>
    <array>
        <string>UIInterfaceOrientationPortrait</string>
        <string>UIInterfaceOrientationLandscapeLeft</string>
        <string>UIInterfaceOrientationLandscapeRight</string>
    </array>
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

# The icon: the Mac's artwork without its frame, opaque (App Store Connect
# refuses an iOS icon with transparency; iPadOS draws the rounded corners),
# compiled into the app's asset catalog. The Mac artwork is a rounded square
# (about 102..922 px); the crop is the largest square inside its rounded
# corners, so none of the transparent corner (black once flattened) shows
# under iPadOS's own mask.
WORK=$(mktemp -d -t iris-ios-bundle)
ICONSET="$WORK/Assets.xcassets/AppIcon.appiconset"
mkdir -p "$ICONSET"
SRC="$ROOT/iris-gui/assets/icons/icon-1024.png"
sips -c 704 704 --cropOffset 160 160 "$SRC" --out "$WORK/crop.png" >/dev/null
sips -s format jpeg -s formatOptions 100 "$WORK/crop.png" --out "$WORK/flat.jpg" >/dev/null
sips -s format png -z 1024 1024 "$WORK/flat.jpg" --out "$ICONSET/AppIcon.png" >/dev/null
cat > "$WORK/Assets.xcassets/Contents.json" <<'JSON'
{ "info" : { "author" : "xcode", "version" : 1 } }
JSON
cat > "$ICONSET/Contents.json" <<'JSON'
{
  "images" : [ { "filename" : "AppIcon.png", "idiom" : "universal", "platform" : "ios", "size" : "1024x1024" } ],
  "info" : { "author" : "xcode", "version" : 1 }
}
JSON
xcrun actool "$WORK/Assets.xcassets" --compile "$APP" --platform "$SDK" \
    --minimum-deployment-target "$IPHONEOS_DEPLOYMENT_TARGET" --app-icon AppIcon \
    --target-device ipad $([ "$IPHONE" = 1 ] && echo "--target-device iphone") \
    --output-partial-info-plist "$WORK/icon.plist" >/dev/null
/usr/libexec/PlistBuddy -c "Merge $WORK/icon.plist" "$APP/Info.plist" >/dev/null
rm -rf "$WORK"

if [ "$SIM" = 1 ]; then
    codesign --force --sign - --timestamp=none "$APP"
else
    cp "$PROVISION" "$APP/embedded.mobileprovision"
    ENT=$(mktemp -t iris-entitlements)
    security cms -D -i "$PROVISION" > "$ENT.profile"
    /usr/libexec/PlistBuddy -x -c 'Print :Entitlements' "$ENT.profile" > "$ENT"
    # A distribution profile allows the team's whole keychain (TEAM.*); IRIS
    # keeps nothing in the keychain, so it claims none of it.
    /usr/libexec/PlistBuddy -c 'Delete :keychain-access-groups' "$ENT" >/dev/null 2>&1 || true
    codesign --force --sign "$IDENTITY" --entitlements "$ENT" --timestamp=none "$APP"
    rm -f "$ENT" "$ENT.profile"
fi
echo "bundle.sh: $APP"

if [ "$IPA" = 1 ]; then
    PAYLOAD=$(mktemp -d -t iris-ipa)
    mkdir "$PAYLOAD/Payload"
    cp -R "$APP" "$PAYLOAD/Payload/"
    rm -f "$OUT/IRIS.ipa"
    (cd "$PAYLOAD" && /usr/bin/zip -qry "$OUT/IRIS.ipa" Payload)
    rm -rf "$PAYLOAD"
    echo "bundle.sh: $OUT/IRIS.ipa"
fi

if [ "$INSTALL" = 1 ]; then
    if [ "$SIM" = 1 ]; then
        xcrun simctl install "${DEVICE:-booted}" "$APP"
    else
        [ -n "$DEVICE" ] || { echo "bundle.sh: --install needs the device's name or id" >&2; exit 2; }
        xcrun devicectl device install app --device "$DEVICE" "$APP"
    fi
fi

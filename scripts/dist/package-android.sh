#!/usr/bin/env bash
# Build the Android app (iris-gui/frontends/android) into dist/android.
#
#   package-android.sh --setup                  install what a build needs into
#                                               the Android SDK and Rust
#   package-android.sh --debug [--version V]    an APK signed with a debug key,
#                                               for a tablet at hand
#   package-android.sh --release --version V --code N
#                                               the app bundle Google Play takes
#
# A release is signed when these are set (Play keeps the real signing key; this
# is the upload key):
#   IRIS_ANDROID_KEYSTORE            path of the keystore
#   IRIS_ANDROID_KEYSTORE_PASSWORD, IRIS_ANDROID_KEY_ALIAS, IRIS_ANDROID_KEY_PASSWORD
#
# Needs ANDROID_HOME, a JDK (17 or newer) and cargo-ndk.
set -euo pipefail
cd "$(dirname "$0")/../.."

APP=iris-gui/frontends/android
OUT=dist/android
kind="" version="" code=""
while [ $# -gt 0 ]; do
    case "$1" in
        --setup | --debug | --release) kind="${1#--}" ;;
        --version) version="$2"; shift ;;
        --code) code="$2"; shift ;;
        -h | --help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option '$1'" >&2; exit 2 ;;
    esac
    shift
done
: "${ANDROID_HOME:?set ANDROID_HOME to the Android SDK}"

# The build file names the NDK; everything else follows it.
ndk=$(sed -n 's/.*ndkVersion = "\(.*\)".*/\1/p' $APP/app/build.gradle.kts)

case "$kind" in
    setup)
        rustup show
        rustup target add aarch64-linux-android x86_64-linux-android
        command -v cargo-ndk >/dev/null || cargo install cargo-ndk --version 4.1.2 --locked
        # The licences were accepted on GitHub's images.
        "$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager" --install "ndk;$ndk" "platforms;android-37.0" "build-tools;36.0.0"
        ;;
    debug)
        [ -z "$version" ] || export RELEASE_VERSION="$version" IRIS_ANDROID_VERSION_NAME="$version"
        (cd $APP && ./gradlew :app:assembleDebug)
        mkdir -p $OUT
        cp $APP/app/build/outputs/apk/debug/app-debug.apk "$OUT/IRIS-android-${version:-dev}-debug.apk"
        ;;
    release)
        [ -n "$version" ] && [ -n "$code" ] || { echo "--release needs --version and --code" >&2; exit 2; }
        export RELEASE_VERSION="$version" IRIS_ANDROID_VERSION_NAME="$version" IRIS_ANDROID_VERSION_CODE="$code"
        (cd $APP && ./gradlew :app:lintRelease :app:bundleRelease)
        mkdir -p $OUT
        cp $APP/app/build/outputs/bundle/release/app-release.aab "$OUT/IRIS-android-$version-$code.aab"
        [ -n "${IRIS_ANDROID_KEYSTORE:-}" ] || echo "note: not signed (IRIS_ANDROID_KEYSTORE is not set); Play will refuse it" >&2
        ;;
    *) echo "say --setup, --debug or --release" >&2; exit 2 ;;
esac
ls -l $OUT 2>/dev/null || true

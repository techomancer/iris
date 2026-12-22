#!/usr/bin/env bash
# Print the version a distribution build is stamped with.
#
#   version.sh nightly [YYYY-MM-DD]   nightly.YYYY.MM.DD (UTC today by default)
#   version.sh release vX.Y.Z         X.Y.Z  (accepts the tag or the bare version)
#   version.sh appstore [V]           the App Store version: V, or the one
#                                     in scripts/dist/appstore-version;
#                                     above 20260824.1231
#   version.sh appstore-ipad [V]      the iPad app's App Store version: V, or
#                                     the one in scripts/dist/appstore-ipad-version
#   version.sh appstore-build RUN     the App Store build number for
#                                     pipeline run RUN: 20261129.RUN (both apps)
#   version.sh appstore-name          the release's name (2.0), from
#                                     scripts/dist/appstore-name
#   version.sh play [V]               the Google Play version: V, or the one in
#                                     scripts/dist/play-version
#   version.sh play-code RUN ATTEMPT  Google Play's version code for that attempt
#                                     of pipeline run RUN
#   version.sh dev                    dev.<short commit>
#
# The same string goes into the About window, iris/iris-ci --version, the macOS
# Info.plist, the Windows installer and every file name. deb/rpm get a leading
# "0~" when the version does not start with a digit (see pkg_version in lib.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."

RELEASE_RE='^[0-9]+\.[0-9]+\.[0-9]+$'
APPSTORE_RE='^[0-9]+(\.[0-9]+){0,2}$'
# The highest version Apple has approved for the App Store. Every new version
# must be above it, compared number by number, so a version like 2.0 can never
# be used: the release's name goes in scripts/dist/appstore-name instead.
APPSTORE_APPROVED=20260824.1231
# The App Store build number's first part. A Mac build number must be above
# every build ever uploaded for the app, whatever its version; the last ones
# were dated (20261128.156), so the run number goes after this.
APPSTORE_BUILD_FLOOR=20261129

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# Whether dotted version $1 is above $2, number by number (missing parts are 0).
version_above() {
    local IFS=. i
    local -a a b
    read -r -a a <<< "$1"
    read -r -a b <<< "$2"
    for i in 0 1 2; do
        local x=$((10#${a[i]:-0})) y=$((10#${b[i]:-0}))
        [ "$x" -gt "$y" ] && return 0
        [ "$x" -lt "$y" ] && return 1
    done
    return 1
}

channel="${1:-}"
[ -n "$channel" ] || usage 2
shift

case "$channel" in
    nightly)
        if [ $# -gt 0 ]; then
            d="$1"
            [[ "$d" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || { echo "bad date '$d' (want YYYY-MM-DD)" >&2; exit 2; }
            echo "nightly.${d//-/.}"
        else
            date -u +nightly.%Y.%m.%d
        fi
        ;;
    release)
        [ $# -gt 0 ] || { echo "release needs a tag (vX.Y.Z)" >&2; exit 2; }
        v="${1#refs/tags/}"; v="${v#v}"
        [[ "$v" =~ $RELEASE_RE ]] || { echo "'$1' is not a vX.Y.Z release tag" >&2; exit 2; }
        echo "$v"
        ;;
    appstore)
        # CFBundleShortVersionString. It stays the same for every TestFlight
        # build of a release, so only the first build of each version waits
        # for Beta App Review; move it to that day's date (YYYYMMDD) when the
        # next release starts.
        if [ $# -gt 0 ] && [ -n "$1" ]; then
            v="${1#v}"
        else
            v=$(tr -d '[:space:]' < scripts/dist/appstore-version)
        fi
        [[ "$v" =~ $APPSTORE_RE ]] || { echo "'$v' is not an App Store version (up to three numbers, e.g. 20261129)" >&2; exit 2; }
        version_above "$v" "$APPSTORE_APPROVED" || { echo "App Store version '$v' is not above the approved $APPSTORE_APPROVED; Apple refuses it" >&2; exit 2; }
        echo "$v"
        ;;
    appstore-ipad)
        # The iPad's CFBundleShortVersionString. The iPad has no approved
        # versions behind it, so it starts at 1.0 and only has to grow.
        if [ $# -gt 0 ] && [ -n "$1" ]; then
            v="${1#v}"
        else
            v=$(tr -d '[:space:]' < scripts/dist/appstore-ipad-version)
        fi
        [[ "$v" =~ $APPSTORE_RE ]] || { echo "'$v' is not an App Store version (up to three numbers, e.g. 1.0)" >&2; exit 2; }
        echo "$v"
        ;;
    appstore-name)
        # What About and App Store Connect call the release.
        tr -d '\n' < scripts/dist/appstore-name
        echo
        ;;
    appstore-build)
        # CFBundleVersion: new on every upload, higher than every earlier one.
        [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]] || { echo "appstore-build needs the pipeline's run number" >&2; exit 2; }
        echo "${APPSTORE_BUILD_FLOOR}.$1"
        ;;
    play)
        # What Play and Android show. Only the version code has to grow.
        if [ $# -gt 0 ] && [ -n "$1" ]; then v="${1#v}"; else v=$(tr -d '[:space:]' < scripts/dist/play-version); fi
        [[ "$v" =~ $APPSTORE_RE ]] || { echo "'$v' is not a version (up to three numbers, e.g. 1.0)" >&2; exit 2; }
        echo "$v"
        ;;
    play-code)
        # Play takes each code once, also when what followed the upload
        # failed, so a second attempt of a run needs one of its own.
        { [ $# -eq 2 ] && [[ "$1" =~ ^[0-9]+$ ]] && [[ "$2" =~ ^[1-9]$ ]]; } || { echo "play-code needs the pipeline's run number and attempt (1 to 9)" >&2; exit 2; }
        echo $((10#$1 * 10 + $2))
        ;;
    dev)
        sha=$(git rev-parse --short=8 HEAD 2>/dev/null || echo unknown)
        echo "dev.${sha}"
        ;;
    -h|--help) usage ;;
    *) usage 2 ;;
esac

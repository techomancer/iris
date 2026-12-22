#!/usr/bin/env bash
# Upload an app bundle to a Google Play testing track.
#
#   upload-play.sh BUNDLE.aab TRACK STATUS
#
# TRACK is internal, alpha (closed testing) or beta (open testing); production
# is left to a person in the Play Console. STATUS is draft (someone presses
# Release in the console; the only one Play takes until the app's first
# release has been published) or completed (testers get it at once).
#
# PLAY_SERVICE_ACCOUNT holds the JSON key of a service account that may release
# to testing tracks of this app. Needs curl, jq and openssl.
set -euo pipefail

PACKAGE=io.github.danifunker.iris
[ $# -eq 3 ] || { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
bundle="$1" track="$2" status="$3"
case "$track" in internal | alpha | beta) ;; *) echo "'$track' is not a testing track" >&2; exit 2 ;; esac
case "$status" in draft | completed) ;; *) echo "'$status' is neither draft nor completed" >&2; exit 2 ;; esac
[ -f "$bundle" ] || { echo "no file '$bundle'" >&2; exit 2; }
: "${PLAY_SERVICE_ACCOUNT:?the JSON key of the service account}"

b64url() { openssl base64 -A | tr '+/' '-_' | tr -d '='; }
now=$(date +%s)
email=$(jq -r .client_email <<< "$PLAY_SERVICE_ACCOUNT")
claims=$(jq -cn --arg iss "$email" --argjson now "$now" \
    '{iss: $iss, scope: "https://www.googleapis.com/auth/androidpublisher", aud: "https://oauth2.googleapis.com/token", iat: $now, exp: ($now + 1200)}')
unsigned="$(printf '{"alg":"RS256","typ":"JWT"}' | b64url).$(printf '%s' "$claims" | b64url)"
signature=$(printf '%s' "$unsigned" | openssl dgst -sha256 -sign <(jq -r .private_key <<< "$PLAY_SERVICE_ACCOUNT") | b64url)

# Play says what is wrong in the body, which `curl --fail` alone would hide.
# The token goes in by a file descriptor, not on the command line.
play() { curl --silent --show-error --fail-with-body --retry 3 -H @<(printf 'Authorization: Bearer %s' "$token") "$@"; }
token=$(curl --silent --show-error --fail-with-body https://oauth2.googleapis.com/token \
    -d grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer \
    --data-urlencode assertion@<(printf '%s' "$unsigned.$signature") | jq -r .access_token)
[ -z "${GITHUB_ACTIONS:-}" ] || echo "::add-mask::$token"

api=https://androidpublisher.googleapis.com
edits="androidpublisher/v3/applications/$PACKAGE/edits"
edit=$(play -X POST -H 'Content-Type: application/json' -d '{}' "$api/$edits" | jq -r .id)
code=$(play -X POST -H 'Content-Type: application/octet-stream' --max-time 1200 \
    --data-binary "@$bundle" "$api/upload/$edits/$edit/bundles?uploadType=media" | jq -r .versionCode)
echo "Uploaded version code $code"
jq -cn --arg track "$track" --arg status "$status" --arg code "$code" \
    '{track: $track, releases: [{status: $status, versionCodes: [$code]}]}' |
    play -X PUT -H 'Content-Type: application/json' -d @- "$api/$edits/$edit/tracks/$track" > /dev/null
# Nothing above counts until this.
play -X POST -H 'Content-Length: 0' "$api/$edits/$edit:commit" > /dev/null
echo "On the $track track as $status"

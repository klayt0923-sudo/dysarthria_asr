#!/usr/bin/env bash
# Upload the EXP003 staging directory as a PRIVATE Kaggle dataset.
#
#   usage: upload_private_dataset.sh <staging_dir> [acct_config_dir]
#
#   <staging_dir>       must contain uaspeech_m5.tar.bin whisper_small_en.tar.bin
#                       bundle_manifest.json dataset-metadata.json (anon_salt.txt)
#   [acct_config_dir]   e.g. ~/.kaggle_acct1 or ~/.kaggle_acct2. When given, the
#                       script switches account via KAGGLE_CONFIG_DIR (plus the
#                       account's access_token path in KAGGLE_API_TOKEN).
#
# Auth (never stored here): either KAGGLE_API_TOKEN is already set, or the
# account dir holds access_token / kaggle.json (chmod 600). NEVER pass -u or
# --public: the dataset stays private.
set -euo pipefail

STAGING="${1:?usage: upload_private_dataset.sh <staging_dir> [acct_config_dir]}"
STAGING="$(cd "$STAGING" && pwd)"

if [ -n "${2:-}" ]; then
  ACCT="$(cd "$2" && pwd)"
  export KAGGLE_CONFIG_DIR="$ACCT"
  if [ -f "$ACCT/access_token" ]; then
    chmod 600 "$ACCT/access_token" 2>/dev/null || true
    export KAGGLE_API_TOKEN=$ACCT/access_token
  fi
fi

for f in uaspeech_m5.tar.bin whisper_small_en.tar.bin bundle_manifest.json dataset-metadata.json; do
  if [ ! -f "$STAGING/$f" ]; then echo "missing $STAGING/$f" >&2; exit 2; fi
done

TOKEN_FILE="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/access_token"
if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ ! -f "$TOKEN_FILE" ] && [ ! -f "$HOME/.kaggle/access_token" ]; then
  echo "no access token: set KAGGLE_API_TOKEN or provide an account dir with access_token" >&2
  exit 2
fi

KAGGLE_BIN="${KAGGLE_BIN:-kaggle}"
DATASET_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$STAGING/dataset-metadata.json")"
echo "dataset id: ${DATASET_ID}"

if "$KAGGLE_BIN" datasets status "$DATASET_ID" >/dev/null 2>&1; then
  echo "dataset already exists; create a new version with:"
  echo "  $KAGGLE_BIN datasets version -p \"$STAGING\" -m \"update\""
  exit 1
fi

# create WITHOUT -u/--public: Kaggle defaults to private, and we never pass them.
"$KAGGLE_BIN" datasets create -p "$STAGING"
"$KAGGLE_BIN" datasets status "$DATASET_ID"

#!/usr/bin/env bash
# Audit the locked dependency set with pip-audit.
# Fails on any known vulnerability that is not listed in .pip-audit-baseline.
set -euo pipefail

cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

uv export --frozen --no-hashes --all-extras --no-emit-project --no-emit-package ragplatform \
  --format requirements-txt -o "$tmp/requirements.txt" >/dev/null

ignore_args=()
while read -r id _; do
  [[ -z "$id" || "$id" == \#* ]] && continue
  ignore_args+=(--ignore-vuln "$id")
done < .pip-audit-baseline

uv run pip-audit \
  --requirement "$tmp/requirements.txt" \
  --no-deps --disable-pip \
  --progress-spinner off \
  --desc on \
  "${ignore_args[@]}"

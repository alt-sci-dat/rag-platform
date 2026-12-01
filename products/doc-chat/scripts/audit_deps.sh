#!/usr/bin/env bash
# Audit the pinned dependency set (requirements.txt and its transitive deps) with pip-audit.
# Fails on any known vulnerability that is not listed in .pip-audit-baseline.
set -euo pipefail

cd "$(dirname "$0")/.."

ignore_args=()
while read -r id _; do
  [[ -z "$id" || "$id" == \#* ]] && continue
  ignore_args+=(--ignore-vuln "$id")
done < .pip-audit-baseline

pip-audit \
  --requirement requirements.txt \
  --progress-spinner off \
  --desc on \
  "${ignore_args[@]}" \
  "$@"

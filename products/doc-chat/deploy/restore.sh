#!/usr/bin/env sh
# Restore a backup made by deploy/backup.sh into the compose stack's Chroma server.
#   deploy/restore.sh backups/chroma-20261201T021500Z.jsonl.gz [--replace]
# Without --replace, rows are upserted (missing ones come back, nothing is deleted).
# With --replace, each collection is dropped first: replicas report not-ready
# (/ready 503) until the restore finishes.
set -eu
cd "$(dirname "$0")/.."
file="${1:?usage: deploy/restore.sh <backup.jsonl.gz> [--replace]}"
shift
dir="$(cd "$(dirname "$file")" && pwd)"
docker compose -f docker-compose.prod.yml --profile ops run --rm -T \
  --user "$(id -u):$(id -g)" -v "$dir:/restore:ro" \
  backup restore --in "/restore/$(basename "$file")" "$@"

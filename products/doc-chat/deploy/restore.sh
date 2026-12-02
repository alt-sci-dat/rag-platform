#!/usr/bin/env sh
# Restore a backup made by deploy/backup.sh.
#   deploy/restore.sh backups/pg-20261201T021500Z.dump
#       Postgres: replaces every table in the dump (documents, tenants, audit log)
#       in one transaction. Replicas report not-ready while the tables are missing.
#   deploy/restore.sh backups/chroma-20261201T021500Z.jsonl.gz [--replace]
#       Chroma (VECTOR_BACKEND=chroma): rows are upserted; --replace drops each
#       collection first.
set -eu
cd "$(dirname "$0")/.."
file="${1:?usage: deploy/restore.sh <backup file> [--replace]}"
shift
compose="docker compose -f docker-compose.prod.yml"
case "$file" in
  *.dump)
    $compose exec -T postgres pg_restore -U docchat -d docchat --clean --if-exists \
      --no-owner --single-transaction --exit-on-error < "$file"
    echo "restore ok: $file"
    ;;
  *.jsonl.gz)
    dir="$(cd "$(dirname "$file")" && pwd)"
    $compose --profile ops run --rm -T --user "$(id -u):$(id -g)" -v "$dir:/restore:ro" \
      backup restore --in "/restore/$(basename "$file")" "$@"
    ;;
  *)
    echo "unknown backup type: $file" >&2; exit 2 ;;
esac

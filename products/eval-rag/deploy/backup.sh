#!/usr/bin/env sh
# Back up the compose stack to ./backups/, then keep the newest $KEEP of each kind.
#   * Postgres (documents in pgvector, tenants, audit log): pg_dump custom format,
#     checked with pg_restore --list.
#   * Chroma, only when the chroma profile is running (VECTOR_BACKEND=chroma, or
#     before migrating): gzip JSONL export, verified.
# Schedule it with cron, e.g.:
#   15 2 * * *  cd /srv/eval-rag-agent && deploy/backup.sh >> backups/backup.log 2>&1
set -eu
cd "$(dirname "$0")/.."
KEEP="${KEEP:-14}"
compose="docker compose -f docker-compose.prod.yml"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p backups

pg="backups/pg-$stamp.dump"
$compose exec -T postgres pg_dump -U evalrag -d evalrag --format=custom --no-owner > "$pg.part"
# A dump pg_restore cannot list is not a backup.
$compose exec -T postgres pg_restore --list < "$pg.part" > /dev/null
mv "$pg.part" "$pg"
echo "backup ok: $pg ($(wc -c < "$pg") bytes)"

if [ -n "$($compose ps -q chroma 2>/dev/null)" ]; then
  name="chroma-$stamp.jsonl.gz"
  $compose --profile ops run --rm -T --user "$(id -u):$(id -g)" -v "$PWD/backups:/backups" \
    backup export --out "/backups/$name"
  $compose --profile ops run --rm -T --user "$(id -u):$(id -g)" -v "$PWD/backups:/backups" \
    backup verify --in "/backups/$name"
  echo "backup ok: backups/$name"
fi

# Retention: the newest $KEEP backups of each kind stay.
for pattern in 'pg-*.dump' 'chroma-*.jsonl.gz'; do
  # shellcheck disable=SC2012,SC2086
  ls -1t backups/$pattern 2>/dev/null | tail -n +"$((KEEP + 1))" | xargs -r rm --
done
# Copy backups off this machine too (another disk, or any S3-compatible bucket via rclone).

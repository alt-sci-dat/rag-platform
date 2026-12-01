#!/usr/bin/env sh
# Export every Chroma collection of the compose stack to ./backups/ (gzip JSONL),
# then keep the newest $KEEP files. Schedule it with cron, e.g.:
#   15 2 * * *  cd /srv/eval-rag-agent && deploy/backup.sh >> backups/backup.log 2>&1
set -eu
cd "$(dirname "$0")/.."
KEEP="${KEEP:-14}"
mkdir -p backups
name="chroma-$(date -u +%Y%m%dT%H%M%SZ).jsonl.gz"
docker compose -f docker-compose.prod.yml --profile ops run --rm -T \
  --user "$(id -u):$(id -g)" -v "$PWD/backups:/backups" \
  backup export --out "/backups/$name"
docker compose -f docker-compose.prod.yml --profile ops run --rm -T \
  --user "$(id -u):$(id -g)" -v "$PWD/backups:/backups" \
  backup verify --in "/backups/$name"
# Retention: newest $KEEP backups stay.
ls -1t backups/chroma-*.jsonl.gz | tail -n +"$((KEEP + 1))" | xargs -r rm --
echo "backup ok: backups/$name"
# Copy backups off this machine too (another disk, or any S3-compatible bucket via rclone).

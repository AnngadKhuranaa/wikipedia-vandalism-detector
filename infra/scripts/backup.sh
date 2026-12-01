#!/usr/bin/env bash
# Nightly backup of the data that cannot be rebuilt from Wikipedia:
#   labels            reviewer verdicts + auto labels
#   model_versions    every trained model (the model text itself) and its metrics
#   training_examples labelled edits with the features they were scored with
#   reviewers         the accounts labels.reviewer_id points to
# Raw edits/scores are left out on purpose: they expire after 14 days anyway
# and are a replayable public stream.
#
# Cron (installed by docs/DEPLOY.md):  /etc/cron.d/revert-backup
# Restore: see "Backups" in docs/DEPLOY.md.
set -euo pipefail

cd "$(dirname "$0")"
backup_dir="${BACKUP_DIR:-/opt/revert/backups}"
keep_days="${BACKUP_KEEP_DAYS:-14}"
mkdir -p "${backup_dir}"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out="${backup_dir}/revert-${stamp}.dump"
tmp="${out}.partial"
trap 'rm -f "${tmp}"' EXIT

docker compose -f docker-compose.prod.yml exec -T timescaledb sh -c \
  'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom --no-owner --no-privileges \
     --table=labels --table=model_versions --table=training_examples --table=reviewers' \
  > "${tmp}"

# A dump pg_restore cannot list is not a backup.
docker compose -f docker-compose.prod.yml exec -T timescaledb pg_restore --list < "${tmp}" > /dev/null

mv "${tmp}" "${out}"
chmod 600 "${out}"
find "${backup_dir}" -maxdepth 1 -name 'revert-*.dump' -mtime "+${keep_days}" -delete
echo "$(date -u +%FT%TZ) backup ok: ${out} ($(du -h "${out}" | cut -f1))"

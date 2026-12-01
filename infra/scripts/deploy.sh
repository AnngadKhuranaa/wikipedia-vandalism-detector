#!/usr/bin/env bash
# Deploy one release on the VM:  /opt/revert/deploy.sh <image-tag>
#
# Run by GitHub Actions over SSH after it copied the current compose file,
# Caddyfile and scripts into /opt/revert. Also the manual path for a first
# deploy or a rollback (pass an older git SHA). Rolling back does NOT
# downgrade the database schema: migrations are forward-only.
set -euo pipefail

cd "$(dirname "$0")"
tag="${1:?usage: deploy.sh <image-tag>}"
compose() { docker compose -f docker-compose.prod.yml "$@"; }

[[ -f .env ]] || { echo "missing $(pwd)/.env (template: infra/prod.env.example)" >&2; exit 1; }

# Pin the release in .env so later manual `docker compose` commands keep using it.
if grep -q '^REVERT_IMAGE_TAG=' .env; then
  sed -i "s/^REVERT_IMAGE_TAG=.*/REVERT_IMAGE_TAG=${tag}/" .env
else
  printf '\nREVERT_IMAGE_TAG=%s\n' "${tag}" >> .env
fi

echo "==> pulling images for ${tag}"
compose pull --quiet

echo "==> starting TimescaleDB + Redpanda"
compose up -d --wait timescaledb redpanda

# Migrate before any new service code starts: new code may need the new
# schema. A failed migration stops the deploy with the old release running.
echo "==> alembic upgrade head"
compose run --rm -T migrate

echo "==> starting services"
compose up -d --remove-orphans
# The Caddyfile is bind-mounted: pick up a changed copy without a restart.
compose exec -T caddy caddy reload --config /etc/caddy/Caddyfile >/dev/null

echo "==> waiting for the API to report healthy"
for _ in $(seq 1 30); do
  status="$(docker inspect --format '{{.State.Health.Status}}' "$(compose ps -q api)" 2>/dev/null || true)"
  [[ "${status}" == "healthy" ]] && break
  sleep 2
done
compose ps
[[ "${status:-}" == "healthy" ]] || { echo "api is not healthy (${status:-unknown})" >&2; compose logs --tail 50 api >&2; exit 1; }

docker image prune -f >/dev/null
echo "==> deployed ${tag}"

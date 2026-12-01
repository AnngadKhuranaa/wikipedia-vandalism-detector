#!/usr/bin/env bash
# Regenerate src/lib/api/schema.ts from the FastAPI app's OpenAPI schema.
# Run after changing services/api (needs the repo's .venv; no server needed).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
../.venv/bin/python -c 'import json; from api.main import create_app; print(json.dumps(create_app().openapi()))' > "$tmp/openapi.json"
npx openapi-typescript "$tmp/openapi.json" -o src/lib/api/schema.ts

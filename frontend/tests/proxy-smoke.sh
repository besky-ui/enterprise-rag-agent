#!/usr/bin/env bash
# Requires images enterprise-rag-agent-api:ci and enterprise-rag-agent-frontend:ci.
# No real API key, task/checkpoint storage or live model is used.
set -euo pipefail
net="enterprise-proxy-ci-$$"
api="${net}-api"
ui="${net}-ui"
cleanup() {
  rc=$?
  if [ "$rc" -ne 0 ]; then docker logs "$api" || true; docker logs "$ui" || true; fi
  docker rm -f "$ui" "$api" >/dev/null 2>&1 || true
  docker network rm "$net" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker network create "$net" >/dev/null
docker run -d --name "$api" --network "$net" --network-alias api \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true \
  -v "$PWD/frontend/tests/proxy_fixture.py:/tmp/proxy_fixture.py:ro" \
  --entrypoint python enterprise-rag-agent-api:ci \
  -c "import runpy; runpy.run_path('/tmp/proxy_fixture.py', run_name='__main__')" >/dev/null
docker run -d --name "$ui" --network "$net" -p 127.0.0.1:15173:8080 \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges:true \
  enterprise-rag-agent-frontend:ci >/dev/null
base=http://127.0.0.1:15173
curl -fsS --retry 20 --retry-all-errors --retry-delay 1 --max-time 6 "$base/health" | python -c 'import json,sys; assert json.load(sys.stdin)["status"]=="alive"'
curl -fsS "$base/" | grep -q 'Enterprise AI'
# Check that compiled JS is present and accessible (not a SPA fallback).
asset=$(curl -fsS "$base/" | grep -oE '/assets/[^" ]+\.js' | head -n 1)
test -n "$asset"
curl -fsS "$base$asset" -o /dev/null
# Authorization, route and body survive the proxy; no retries for POST.
test "$(curl -sS -o /dev/null -w '%{http_code}' "$base/v1/tasks")" = 401
key='ci-proxy-test-key-not-a-real-secret'
curl -fsS -H "X-API-Key: $key" -H 'Content-Type: application/json' \
  --data '{"question":"Proxy smoke test"}' "$base/v1/query" | \
  python -c 'import json,sys; assert json.load(sys.stdin)["answer"]=="Proxy smoke test"'
curl -fsS -H "X-API-Key: $key" "$base/v1/tasks?status=pending&limit=2&after_id=42" | \
  python -c 'import json,sys; assert json.load(sys.stdin)["tasks"]==[]'
test "$(curl -sS -o /dev/null -w '%{http_code}' -H "X-API-Key: $key" -H 'Content-Type: application/json' --data '{"question":"test","approved":true}' "$base/v1/query")" = 422
test "$(docker exec "$ui" id -u)" != 0
echo 'Frontend image, static assets, API proxy and security smoke test passed.'

#!/usr/bin/env bash
# Deploy the `dev` environment end to end. Used by CI and for manual deploys:
#   scripts/deploy.sh                  # uses env auth (DATABRICKS_HOST + DATABRICKS_TOKEN), e.g. in CI
#   scripts/deploy.sh --profile DEFAULT
set -euo pipefail
cd "$(dirname "$0")/.."

TARGET="${TARGET:-dev}"
ARGS=(-t "$TARGET" "$@")

step() { printf '\n==> %s\n' "$*"; }

step "Validate bundle"
databricks bundle validate --strict "${ARGS[@]}"

step "Deploy bundle (schema, volume, model, experiment, job, app)"
databricks bundle deploy "${ARGS[@]}"

step "Run pipeline: ingest -> index -> evaluate (quality gate) -> deploy agent + smoke test"
databricks bundle run rag_job "${ARGS[@]}"

step "Deploy and start chat app"
databricks bundle run rag_chat "${ARGS[@]}"

step "Summary"
databricks bundle summary "${ARGS[@]}"

# RAG example on Databricks (Free Edition) with Declarative Automation Bundles

A small, full-circle RAG over a handful of Markdown docs (a fictional "Acme Cloud Storage" handbook),
deployed with one bundle. Serverless only, so it runs on Databricks Free Edition.

```
data/docs/*.md ──> UC volume raw_docs ──[ingest]──> Delta table docs_chunks (CDF on)
                                        ──[index]───> Vector Search Delta Sync index (managed gte-large-en embeddings)
                                        ──[build_and_evaluate]──> MLflow ResponsesAgent (LangGraph) → UC model
                                                                  → LLM-judge eval → @champion alias if it passes
                                        ──[deploy]──> Model Serving endpoint (scale to zero) + Review App
Databricks App (Streamlit) ──> agent endpoint
```

| Stage | Where | Practices |
|---|---|---|
| Ingestion & chunking | `src/rag/ingest.py`, `src/rag/chunking.py` | Files land in a governed UC volume; header-aware chunking; content-hash IDs + `MERGE` (idempotent, deletes removed chunks) |
| Indexing & retrieval | `src/rag/index.py` | Delta Sync index with managed embeddings (no embedding code); triggered sync; idempotent create-or-sync |
| Security & governance | `resources/*.yml` | Everything in one UC schema; agent declares its resources → scoped auto credentials, no secrets; app SP gets `CAN_QUERY` on one endpoint |
| Agent packaging & serving | `src/rag/agent.py`, `build_agent.py`, `deploy_agent.py` | Models-from-code, UC registry, alias-based promotion, MLflow tracing, `agents.deploy` |
| Evaluation & CI/CD | `build_agent.py`, `eval/eval_set.jsonl`, `scripts/deploy.sh`, `.github/workflows/ci.yml` | MLflow 3 GenAI judges gate promotion; smoke test on the live endpoint; lint/test/validate on PRs; deploy on `main` |

## Environment

There is one environment, `dev` (Free Edition limits: one Vector Search endpoint, few serving
endpoints/apps). Names are fixed (`workspace.rag_dev`, `rag-agent-dev`, `rag-chat-dev`). Bundle state lives in the
deployer's home folder. Free Edition has no service principals, so **one user deploys everything**:
locally through your CLI profile, in CI through that same user's personal access token (PAT).
Deploying as a different user would create a second, conflicting copy of the state.

## Deployment pipeline

`scripts/deploy.sh` is the single deploy path, used by CI and locally:

1. `bundle validate --strict`
2. `bundle deploy`: schema, volume, registered model, experiment, job, app
3. `bundle run rag_job`: ingest → index → build + **evaluate (quality gate)** → deploy agent, wait
   until it serves, **smoke test** the live endpoint, grant the app `CAN_QUERY`
4. `bundle run rag_chat`: deploy and start the app

If evaluation fails, the new model version is not promoted to `@champion` and the endpoint keeps
serving the previous version.

### Local

```bash
uv sync && uv run pytest
scripts/deploy.sh --profile <name>        # host + auth from ~/.databrickscfg
# or, with DATABRICKS_HOST and DATABRICKS_TOKEN in a git-ignored .env:
set -a && . ./.env && set +a && scripts/deploy.sh
```

### GitHub Actions (`.github/workflows/ci.yml`)

| Trigger | Jobs |
|---|---|
| pull request | lint + unit tests → `bundle validate` |
| push to `main` / manual | the above → `deploy-dev` (runs `scripts/deploy.sh`, one at a time) |

Setup:

1. In Databricks: User Settings → Developer → Access tokens → **Generate new token**. Give it a
   comment like `github-ci-dbx-rag-dab` and a short lifetime (e.g. 90 days), and put a reminder to
   rotate it.
2. In GitHub: Settings → Environments → create `dev` with
   - variable `DATABRICKS_HOST` = your workspace URL
   - secret `DATABRICKS_TOKEN` = the PAT

   Optionally restrict the environment to the `main` branch and add required reviewers, so the
   token is only usable by approved deploys.
The workspace URL is not committed: `databricks.yml` has no `host`, so the CLI takes it from
`DATABRICKS_HOST` (CI) or from `--profile` (local).

The PAT carries all of your permissions, so keep it in the environment secret only, never in the
repo or in job/app config. Jobs run as you; the chat app still uses its own auto-created
service principal, which only gets `CAN_QUERY` on the agent endpoint.

Try the endpoint directly:

```bash
databricks serving-endpoints query rag-agent-dev --profile <name> \
  --json '{"input":[{"role":"user","content":"Can I get a refund on an annual plan?"}]}'
```

## Free Edition notes

- Only one Vector Search endpoint is allowed; `rag-vs-endpoint` is created by the index task.
- No Claude endpoints are available; the default LLM is `databricks-meta-llama-3-3-70b-instruct` (`llm_endpoint` variable).
- Tune the quality gate with the `min_correctness` / `min_groundedness` variables.

## Layout

```
databricks.yml            bundle variables and the dev target
resources/                schema, volume, model, experiment, job, app
src/rag/                  pipeline tasks + agent
src/app/                  Streamlit chat app
scripts/deploy.sh         deploy pipeline (CI + local)
data/docs/                sample documents
eval/eval_set.jsonl       questions + expected facts
tests/                    local unit tests
```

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

## Prerequisites (local)

1. **Databricks CLI** ≥ 0.270 (bundles, `domain_friendly_name`, `--only`). Install and check:

   ```bash
   brew tap databricks/tap && brew install databricks     # macOS / Linux (Homebrew)
   # or: curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh
   databricks --version
   ```

2. **Authenticate**, using one of these:

   - **OAuth login (recommended for interactive use)**: opens a browser and stores a profile in
     `~/.databrickscfg`. Tokens are short-lived and refreshed automatically.

     ```bash
     databricks auth login --host https://<your-workspace>.cloud.databricks.com --profile <name>
     databricks auth profiles          # check: Valid = YES
     ```

   - **PAT in `.env`**: the same credentials CI uses (see [Personal access token](#personal-access-token)).

   If several profiles point to the same host, pass `--profile <name>` explicitly; otherwise the
   bundle commands refuse to guess.

3. **uv** for the Python environment: `brew install uv`, then `uv sync` (creates `.venv`, Python 3.12).

**In CI** nothing is configured by hand: `databricks/setup-cli` installs the CLI and it
authenticates from the `DATABRICKS_HOST` / `DATABRICKS_TOKEN` environment variables (no
`~/.databrickscfg`). Locally, use one method at a time: with `.env` loaded, the CLI mixes those
variables with `--profile` settings (or rejects the combination). To go back to the profile, open a
new shell or `unset DATABRICKS_HOST DATABRICKS_TOKEN`.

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

# Option A: CLI profile (host + auth from ~/.databrickscfg)
scripts/deploy.sh --profile <name>

# Option B: PAT in a git-ignored .env, same credentials as CI
cp .env.example .env                       # then fill in DATABRICKS_HOST and DATABRICKS_TOKEN
set -a && . ./.env && set +a && scripts/deploy.sh
```

Run a single task while iterating: `databricks bundle run rag_job -t dev --only ingest`
(comma-separate several task keys; upstream tasks are not run).

### GitHub Actions (`.github/workflows/ci.yml`)

| Trigger | Jobs |
|---|---|
| pull request | lint + unit tests → `bundle validate` |
| push to `main` / manual | the above → `deploy-dev` (runs `scripts/deploy.sh`, one at a time) |

Setup: in GitHub, **Settings → Environments → New environment** `dev`, then add

| Name | Kind | Value |
|---|---|---|
| `DATABRICKS_HOST` | **variable** | your workspace URL |
| `DATABRICKS_TOKEN` | **secret** | the PAT (see below) |

Add both to the `dev` *environment*, not as repository secrets: the workflow jobs declare
`environment: dev`, and a value set elsewhere resolves to empty (CI log shows `DATABRICKS_HOST:`
blank and auth fails). Recommended: **Deployment branches → `main` only** and **Required reviewers**,
so the token is only released to approved deploys from `main`. Fork PRs never receive secrets.

The workspace URL is not committed: `databricks.yml` has no `host`, so the CLI takes it from
`DATABRICKS_HOST` (CI, `.env`) or from `--profile` (local).

## Personal access token

Free Edition has no service principals, so CI authenticates with a PAT of the user who owns the
deployment. Jobs run as that user; the chat app still uses its own auto-created service principal,
which only gets `CAN_QUERY` on the agent endpoint.

**Create it:** User Settings → Developer → Access tokens → **Generate new token**

- **Comment:** something traceable, e.g. `github-ci-dbx-rag-dab`.
- **Lifetime:** short (e.g. 14–90 days). Set a reminder to rotate it.
- **Scope type:** **Other APIs**, then add these API scopes:

  | Scope | Access | Why |
  |---|---|---|
  | `workspace` | Read + Write | upload bundle files, create folders |
  | `files` | Read + Write | bundle state / file uploads |
  | `bundle-deployments` | Read + Write | deployment metadata written by the CLI |
  | `jobs` | **Read + Write** | create, update and run `rag_job` |
  | `apps` | **Read + Write** | create, deploy and start the chat app |
  | `unity-catalog` | Read + Write | schema, volume, registered model |
  | `mlflow` | Read + Write | experiment |
  | `scim`, `identity` | Read | current-user lookup done by every bundle command |

  Not needed: `model-serving`, `vector-search`, `sql`. Those calls are made by the job itself
  (running as you), not by the CLI. **Do not add `authentication`**: it lets the token mint new
  tokens with any scope. Leaving the scope list empty is *not* minimal; it grants full workspace access.

**Notes**

- Scope changes on an existing token can take up to ~10 minutes to apply.
- A missing scope fails with `Provided access token does not have required scopes: <scope>`;
  add that scope (Read + Write if the command creates or changes something).
- Check a token without deploying: `databricks jobs list`, `databricks apps list`,
  `databricks bundle validate -t dev` with the token loaded from `.env`.
- **Rotation:** generate a new token, update the GitHub secret and your `.env`, then revoke the old
  one. Revoke immediately if it ever leaks (Access tokens page → ⋮ → Revoke).
- Never put the token in `databricks.yml`, `app.yaml`, job parameters or code; only in the GitHub
  secret and your local `.env`.

## Try it

Query the agent endpoint:

```bash
# `serving-endpoints query` drops Responses-API fields, so call the REST endpoint directly
databricks api post /serving-endpoints/rag-agent-dev/invocations --profile <name> \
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
.env.example              template for local credentials (copy to .env)
```

## TODO: closing the gap to production

This repo is a teaching example. It is deliberately small and runs on Free Edition. What follows is
what a production version would add, roughly in order of value. Each item names the gap it closes.

### Evaluation

- [ ] **Grow `eval/eval_set.jsonl`** beyond 10 questions, and include questions the docs *cannot*
      answer (the agent must say it doesn't know) and a few adversarial ones.
- [ ] **Make the quality gate stable.** LLM judges are noisy, so a 0.7 threshold on 10 questions can
      flip between runs. Repeat the evaluation (e.g. 3 runs) and gate on the mean, or compare against
      the current `@champion` instead of a fixed number.
- [ ] **Evaluate retrieval separately** (precision@k / recall@k against labelled chunks), so a drop
      in quality can be traced to retrieval or to generation.
- [ ] **Replace the string-match smoke test** in `deploy_agent.py` (`"15" in answer`) with a check
      that does not break when the wording changes.

### Security and governance

- [ ] **Per-user access.** The app queries as its own service principal, so every user sees
      everything the index holds. Use on-behalf-of-user authorization, or filter on an ACL column
      in the index, if documents have different audiences.
- [ ] **Prompt injection.** Indexed text is untrusted input. Add input/output guardrails and decide
      who may write to the volume; the prompt alone is not a control.
- [ ] **Replace the personal access token** with a service principal and OAuth (not available on
      Free Edition). Rotate on a schedule until then.
- [ ] **Add a PII check** on ingestion if the source documents can contain personal data.

### Environments and delivery

- [ ] **Add a `prod` target** with its own catalog, endpoint and app names, and `mode: production`.
      Today there is only `dev`.
- [ ] **Promote one artifact.** Build and evaluate once, then deploy the same model version to each
      environment, instead of rebuilding per target.
- [ ] **Roll back by alias.** Document and test moving `@champion` back to the previous version.
- [ ] **Canary or traffic split** between the old and new version before full rollout.
- [ ] **Require approval** for production deploys (GitHub environment reviewers).

### Testing

- [ ] **Unit tests for the agent** (retrieve and generate nodes with a stubbed retriever and LLM),
      `config.py` and the app's response parsing. Only chunking is tested today.
- [ ] **Integration test in CI** against a small throwaway index, not only `bundle validate`.

### Operations

- [ ] **Monitoring.** Production traces and inference tables, a dashboard (latency, error rate,
      empty-retrieval rate, cost per question), and alerts, including on a *suspiciously fast* run.
- [ ] **Feedback loop.** Collect thumbs up/down from the app and the Review App, and turn bad
      answers into new eval questions.
- [ ] **Scheduled re-ingestion** (or file-arrival trigger) so the index follows the source documents.
- [ ] **Cost limits** on the serving endpoint and the Vector Search endpoint, with usage alerts.
- [ ] **Real streaming.** `predict_stream` currently returns the finished answer as one event.

"""Task 3 - log the agent to MLflow, register it in Unity Catalog, evaluate it, and promote
it to the @champion alias only if it passes the quality gate."""

import inspect
import json
import os
import sys
from importlib.metadata import version

# Serverless runs scripts via exec(), so __file__ is undefined; the code object knows the path.
HERE = os.path.dirname(os.path.abspath(inspect.currentframe().f_code.co_filename))
sys.path.insert(0, HERE)

import mlflow  # noqa: E402
from config import load_config  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.genai.scorers import (  # noqa: E402
    Correctness,
    RelevanceToQuery,
    RetrievalGroundedness,
    Safety,
)
from mlflow.models.resources import (  # noqa: E402
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
)

AGENT_FILE = os.path.join(HERE, "agent.py")


def load_eval_set(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [
        {
            "inputs": {"input": [{"role": "user", "content": r["question"]}]},
            "expectations": {"expected_facts": r["expected_facts"]},
        }
        for r in rows
    ]


def main() -> None:
    cfg = load_config()
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(cfg.experiment)

    with mlflow.start_run(run_name="rag-agent") as run:
        info = mlflow.pyfunc.log_model(
            name="agent",
            python_model=AGENT_FILE,
            model_config=cfg.agent_model_config(),
            # Declared resources => the serving endpoint gets scoped, auto-rotated credentials
            # for exactly these objects (no PATs or secrets in code).
            resources=[
                DatabricksServingEndpoint(endpoint_name=cfg.llm_endpoint),
                DatabricksServingEndpoint(endpoint_name=cfg.embedding_endpoint),
                DatabricksVectorSearchIndex(index_name=cfg.index_name),
            ],
            pip_requirements=[
                f"mlflow=={version('mlflow')}",
                f"databricks-langchain=={version('databricks-langchain')}",
                f"databricks-vectorsearch=={version('databricks-vectorsearch')}",
                f"langgraph=={version('langgraph')}",
            ],
            input_example={"input": [{"role": "user", "content": "How long is the free trial?"}]},
            registered_model_name=cfg.model_name,
        )
        model_version = info.registered_model_version
        print(f"Registered {cfg.model_name} v{model_version}")

        # Evaluate the exact artifact that would be deployed, with LLM judges.
        model = mlflow.pyfunc.load_model(info.model_uri)
        results = mlflow.genai.evaluate(
            data=load_eval_set(cfg.eval_set),
            predict_fn=lambda input: model.predict({"input": input}),
            scorers=[Correctness(), RetrievalGroundedness(), RelevanceToQuery(), Safety()],
        )
        metrics = results.metrics
        print(json.dumps(metrics, indent=2, default=str))

    correctness = metrics.get("correctness/mean", 0.0)
    groundedness = metrics.get("retrieval_groundedness/mean", 0.0)
    client = MlflowClient()
    client.set_model_version_tag(cfg.model_name, model_version, "eval_run_id", run.info.run_id)
    client.set_model_version_tag(cfg.model_name, model_version, "correctness", f"{correctness:.2f}")
    client.set_model_version_tag(cfg.model_name, model_version, "groundedness", f"{groundedness:.2f}")

    if correctness < cfg.min_correctness or groundedness < cfg.min_groundedness:
        raise SystemExit(
            f"Quality gate failed: correctness={correctness:.2f} (min {cfg.min_correctness}), "
            f"groundedness={groundedness:.2f} (min {cfg.min_groundedness}). Not promoting."
        )
    client.set_registered_model_alias(cfg.model_name, "champion", model_version)
    print(f"Promoted v{model_version} to @champion")


if __name__ == "__main__":
    main()

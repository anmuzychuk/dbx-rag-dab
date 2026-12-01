"""Task 4 - deploy the @champion model version, wait until it serves, smoke-test it, and grant
the chat app's service principal CAN_QUERY on the endpoint."""

import inspect
import os
import sys
from datetime import timedelta

# Serverless runs scripts via exec(), so __file__ is undefined; the code object knows the path.
HERE = os.path.dirname(os.path.abspath(inspect.currentframe().f_code.co_filename))
sys.path.insert(0, HERE)

import mlflow  # noqa: E402
from config import load_config  # noqa: E402
from databricks import agents  # noqa: E402
from databricks.sdk import WorkspaceClient  # noqa: E402
from databricks.sdk.errors import NotFound  # noqa: E402
from databricks.sdk.service.serving import (  # noqa: E402
    ServingEndpointAccessControlRequest,
    ServingEndpointPermissionLevel,
)
from mlflow import MlflowClient  # noqa: E402

SMOKE_QUESTION = "How much storage does the Free plan include?"


def main() -> None:
    cfg = load_config()
    w = WorkspaceClient()
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(cfg.experiment)  # endpoint traces are logged to this experiment
    champion = MlflowClient().get_model_version_by_alias(cfg.model_name, "champion")
    print(f"Deploying {cfg.model_name} v{champion.version} to endpoint {cfg.agent_endpoint}")

    # agents.deploy also enables MLflow tracing / inference logging and the Review App.
    deployment = agents.deploy(
        cfg.model_name,
        champion.version,
        endpoint_name=cfg.agent_endpoint,
        scale_to_zero=True,
        tags={"project": "dbx-rag-dab"},
    )
    print(f"Review App: {deployment.review_app_url}")

    # agents.deploy returns while the endpoint is still updating; block so the job only goes
    # green once the new version is actually serving.
    endpoint = w.serving_endpoints.wait_get_serving_endpoint_not_updating(
        cfg.agent_endpoint, timeout=timedelta(minutes=45)
    )
    if endpoint.state.ready.value != "READY":
        raise RuntimeError(f"Endpoint {cfg.agent_endpoint} not ready: {endpoint.state}")

    # Smoke test the live endpoint.
    resp = w.api_client.do(
        "POST",
        f"/serving-endpoints/{cfg.agent_endpoint}/invocations",
        body={"input": [{"role": "user", "content": SMOKE_QUESTION}]},
    )
    answer = "".join(p.get("text", "") for i in resp.get("output", []) for p in i.get("content", []) or [])
    print(f"Smoke test: {SMOKE_QUESTION!r} -> {answer!r}")
    if "15" not in answer:
        raise RuntimeError("Smoke test failed: expected the answer to mention 15 GB")

    # Least privilege for the chat app: query this one endpoint, nothing else.
    try:
        app_sp = w.apps.get(cfg.app_name).service_principal_client_id
    except NotFound:
        print(f"App {cfg.app_name} not found - skipping grant (run `bundle deploy` first)")
        return
    w.serving_endpoints.update_permissions(
        serving_endpoint_id=endpoint.id,
        access_control_list=[
            ServingEndpointAccessControlRequest(
                service_principal_name=app_sp, permission_level=ServingEndpointPermissionLevel.CAN_QUERY
            )
        ],
    )
    print(f"Granted CAN_QUERY on {cfg.agent_endpoint} to app {cfg.app_name}")


if __name__ == "__main__":
    main()

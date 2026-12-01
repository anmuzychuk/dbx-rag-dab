"""Task 2 - ensure the Vector Search endpoint + Delta Sync index exist, then sync and wait."""

import inspect
import os
import sys
import time

# Serverless runs scripts via exec(), so __file__ is undefined; the code object knows the path.
HERE = os.path.dirname(os.path.abspath(inspect.currentframe().f_code.co_filename))
sys.path.insert(0, HERE)

from config import load_config  # noqa: E402
from databricks.sdk import WorkspaceClient  # noqa: E402
from databricks.sdk.errors import NotFound  # noqa: E402
from databricks.sdk.service.vectorsearch import (  # noqa: E402
    DeltaSyncVectorIndexSpecRequest,
    EmbeddingSourceColumn,
    EndpointType,
    PipelineType,
    VectorIndexType,
)
from pyspark.sql import SparkSession  # noqa: E402

TIMEOUT_S = 45 * 60


def ensure_endpoint(w: WorkspaceClient, name: str) -> None:
    try:
        w.vector_search_endpoints.get_endpoint(name)
        print(f"Endpoint {name} exists")
    except NotFound:
        print(f"Creating endpoint {name} (takes ~5-10 min)")
        w.vector_search_endpoints.create_endpoint(name=name, endpoint_type=EndpointType.STANDARD)
    deadline = time.time() + TIMEOUT_S
    while True:
        state = w.vector_search_endpoints.get_endpoint(name).endpoint_status.state.value
        if state == "ONLINE":
            return
        if state in ("OFFLINE", "RED_STATE") or time.time() > deadline:
            raise RuntimeError(f"Endpoint {name} is {state}")
        print(f"Endpoint state: {state}")
        time.sleep(30)


def main() -> None:
    cfg = load_config()
    w = WorkspaceClient()
    spark = SparkSession.builder.getOrCreate()

    ensure_endpoint(w, cfg.vs_endpoint)

    try:
        w.vector_search_indexes.get_index(cfg.index_name)
        print(f"Index {cfg.index_name} exists - triggering sync")
        w.vector_search_indexes.sync_index(cfg.index_name)
    except NotFound:
        print(f"Creating index {cfg.index_name}")
        w.vector_search_indexes.create_index(
            name=cfg.index_name,
            endpoint_name=cfg.vs_endpoint,
            primary_key="chunk_id",
            index_type=VectorIndexType.DELTA_SYNC,
            delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
                source_table=cfg.chunks_table,
                pipeline_type=PipelineType.TRIGGERED,
                # Managed embeddings: Databricks embeds `chunk` at sync and at query time.
                embedding_source_columns=[
                    EmbeddingSourceColumn(name="chunk", embedding_model_endpoint_name=cfg.embedding_endpoint)
                ],
                columns_to_sync=["chunk_id", "doc_path", "section", "chunk"],
            ),
        )

    expected = spark.table(cfg.chunks_table).count()
    deadline = time.time() + TIMEOUT_S
    while True:
        status = w.vector_search_indexes.get_index(cfg.index_name).status
        print(f"ready={status.ready} indexed={status.indexed_row_count}/{expected} {status.message or ''}")
        if status.ready and status.indexed_row_count == expected:
            break
        if time.time() > deadline:
            raise TimeoutError(f"Index {cfg.index_name} not synced in time")
        time.sleep(30)

    hits = w.vector_search_indexes.query_index(
        index_name=cfg.index_name, columns=["doc_path", "chunk"], query_text="refund policy", num_results=1
    )
    print("Smoke query:", hits.result.data_array)


if __name__ == "__main__":
    main()

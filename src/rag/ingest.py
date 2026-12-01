"""Task 1 - land docs in a UC volume, chunk them, MERGE into a CDF-enabled Delta table."""

import inspect
import os
import shutil
import sys

# Serverless runs scripts via exec(), so __file__ is undefined; the code object knows the path.
HERE = os.path.dirname(os.path.abspath(inspect.currentframe().f_code.co_filename))
sys.path.insert(0, HERE)

from chunking import chunk_markdown  # noqa: E402
from config import load_config  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402


def main() -> None:
    cfg = load_config()
    spark = SparkSession.builder.getOrCreate()

    # 1. Landing: copy the docs shipped with the bundle into the governed UC volume.
    #    In a real project an upstream process would drop files here instead.
    os.makedirs(cfg.volume_path, exist_ok=True)
    for name in sorted(os.listdir(cfg.docs_src)):
        if name.endswith(".md"):
            shutil.copy(os.path.join(cfg.docs_src, name), os.path.join(cfg.volume_path, name))

    # 2. Chunk every file in the volume.
    rows = []
    for name in sorted(os.listdir(cfg.volume_path)):
        if not name.endswith(".md"):
            continue
        path = os.path.join(cfg.volume_path, name)
        with open(path, encoding="utf-8") as f:
            rows.extend(chunk_markdown(f.read(), doc_path=path))
    if not rows:
        raise RuntimeError(f"No markdown documents found in {cfg.volume_path}")
    print(f"Chunked {len(rows)} chunks from {cfg.volume_path}")

    # 3. Upsert. Change Data Feed is required for Delta Sync vector indexes.
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {cfg.chunks_table} (
            chunk_id STRING NOT NULL, doc_path STRING, section STRING, chunk STRING,
            updated_at TIMESTAMP
        ) TBLPROPERTIES (delta.enableChangeDataFeed = true)
        COMMENT 'Chunked documents - source table of the vector index'
    """)
    spark.createDataFrame(rows).createOrReplaceTempView("new_chunks")
    spark.sql(f"""
        MERGE INTO {cfg.chunks_table} t
        USING (SELECT *, current_timestamp() AS updated_at FROM new_chunks) s
        ON t.chunk_id = s.chunk_id
        WHEN NOT MATCHED THEN INSERT *
        WHEN NOT MATCHED BY SOURCE THEN DELETE
    """)
    total = spark.table(cfg.chunks_table).count()
    print(f"{cfg.chunks_table} now holds {total} chunks")


if __name__ == "__main__":
    main()

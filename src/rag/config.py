"""Single source of truth for names, built from the job parameters every task receives."""

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    catalog: str
    schema: str
    vs_endpoint: str
    embedding_endpoint: str
    llm_endpoint: str
    agent_endpoint: str
    app_name: str
    experiment: str
    min_correctness: float
    min_groundedness: float
    docs_src: str
    eval_set: str

    @property
    def volume_path(self) -> str:
        return f"/Volumes/{self.catalog}/{self.schema}/raw_docs"

    @property
    def chunks_table(self) -> str:
        return f"{self.catalog}.{self.schema}.docs_chunks"

    @property
    def index_name(self) -> str:
        return f"{self.catalog}.{self.schema}.docs_index"

    @property
    def model_name(self) -> str:
        return f"{self.catalog}.{self.schema}.rag_agent"

    def agent_model_config(self) -> dict:
        """Runtime config baked into the logged agent (see agent.py)."""
        return {
            "llm_endpoint": self.llm_endpoint,
            "index_name": self.index_name,
            "num_results": 4,
        }


def load_config(argv: list[str] | None = None) -> Config:
    p = argparse.ArgumentParser()
    for name in (
        "catalog",
        "schema",
        "vs_endpoint",
        "embedding_endpoint",
        "llm_endpoint",
        "agent_endpoint",
        "app_name",
        "experiment",
        "docs_src",
        "eval_set",
    ):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--min_correctness", type=float, default=0.7)
    p.add_argument("--min_groundedness", type=float, default=0.7)
    args, _ = p.parse_known_args(argv)
    return Config(**vars(args))

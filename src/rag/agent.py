"""RAG agent: a two-node LangGraph (retrieve -> generate) wrapped as an MLflow ResponsesAgent.

Logged with MLflow "models from code": this file IS the model. Runtime settings come from
mlflow.models.ModelConfig (set at log time in build_agent.py; env vars for local dev).
"""

import os
import uuid
from collections.abc import Generator
from typing import Any, TypedDict

import mlflow
from databricks_langchain import ChatDatabricks, DatabricksVectorSearch
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from mlflow.models import ModelConfig
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

mlflow.langchain.autolog()  # traces every step, incl. RETRIEVER spans used by eval judges

config = ModelConfig(
    development_config={
        "llm_endpoint": os.getenv("RAG_LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct"),
        "index_name": os.getenv("RAG_INDEX_NAME", "workspace.rag.docs_index"),
        "num_results": 4,
    }
)

SYSTEM_PROMPT = """You are a helpful assistant for the Acme Cloud Storage product.
Answer ONLY from the context below. If the answer is not in the context, say you don't know.
Be concise and cite sources inline as [1], [2] matching the numbered context.

Context:
{context}"""

# Lets MLflow / the Review App render retrieved chunks as citations.
mlflow.models.set_retriever_schema(
    primary_key="chunk_id", text_column="chunk", doc_uri="doc_path", other_columns=["section"]
)


class State(TypedDict, total=False):
    messages: list[dict]
    docs: list[Document]
    answer: str


_retriever = DatabricksVectorSearch(
    index_name=config.get("index_name"), columns=["chunk_id", "doc_path", "section", "chunk"]
).as_retriever(search_kwargs={"k": config.get("num_results")})
_llm = ChatDatabricks(endpoint=config.get("llm_endpoint"), temperature=0.0)


def retrieve(state: State) -> State:
    question = next(m["content"] for m in reversed(state["messages"]) if m["role"] == "user")
    return {"docs": _retriever.invoke(question)}


def generate(state: State) -> State:
    context = "\n\n".join(
        f"[{i}] ({os.path.basename(d.metadata.get('doc_path', ''))}) {d.page_content}"
        for i, d in enumerate(state["docs"], start=1)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}, *state["messages"]]
    return {"answer": _llm.invoke(messages).content}


graph = (
    StateGraph(State)
    .add_node("retrieve", retrieve)
    .add_node("generate", generate)
    .add_edge(START, "retrieve")
    .add_edge("retrieve", "generate")
    .add_edge("generate", END)
    .compile()
)


def _text(content: Any) -> str:
    """Responses API content may be a string or a list of typed parts."""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


class RagAgent(ResponsesAgent):
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        messages = []
        for item in request.input:
            m = item.model_dump() if hasattr(item, "model_dump") else dict(item)
            if m.get("role") in ("user", "assistant"):
                messages.append({"role": m["role"], "content": _text(m.get("content", ""))})

        result = graph.invoke({"messages": messages})
        sources = sorted({os.path.basename(d.metadata.get("doc_path", "")) for d in result["docs"]})
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=result["answer"], id=str(uuid.uuid4()))],
            custom_outputs={"sources": sources},
        )

    def predict_stream(
        self, request: ResponsesAgentRequest
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        response = self.predict(request)
        for item in response.output:
            yield ResponsesAgentStreamEvent(type="response.output_item.done", item=item)


AGENT = RagAgent()
mlflow.models.set_model(AGENT)

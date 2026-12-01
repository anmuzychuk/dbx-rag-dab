"""Minimal Streamlit chat UI for the RAG agent endpoint.

Auth: the app's service principal (injected by Databricks Apps) has CAN_QUERY on the endpoint only.
"""

import os

import streamlit as st
from databricks.sdk import WorkspaceClient

ENDPOINT = os.environ["SERVING_ENDPOINT"]
w = WorkspaceClient()


def ask(messages: list[dict]) -> tuple[str, list[str]]:
    resp = w.api_client.do("POST", f"/serving-endpoints/{ENDPOINT}/invocations", body={"input": messages})
    text = "".join(
        part.get("text", "")
        for item in resp.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
    )
    return text, (resp.get("custom_outputs") or {}).get("sources", [])


st.set_page_config(page_title="RAG chat", page_icon="💬")
st.title("Ask the Acme handbook")
st.caption(f"Agent endpoint: `{ENDPOINT}`")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("e.g. Can I get a refund on an annual plan?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking… (first call may take a minute while the endpoint scales up)"):
            try:
                answer, sources = ask(st.session_state.messages)
            except Exception as e:  # surface endpoint errors in the UI
                answer, sources = f"Error calling endpoint: {e}", []
        st.markdown(answer)
        if sources:
            st.caption("Sources: " + ", ".join(sources))
    st.session_state.messages.append({"role": "assistant", "content": answer})

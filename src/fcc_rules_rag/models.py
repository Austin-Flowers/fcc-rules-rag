"""Three small open models behind llama.cpp servers: one embeds, one reranks, one writes."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

EMBEDDER = os.environ.get("RULES_EMBEDDER", "http://127.0.0.1:8096")
RERANKER = os.environ.get("RULES_RERANKER", "http://127.0.0.1:8097")
WRITER = os.environ.get("RULES_WRITER", "http://127.0.0.1:8098")

TASK = "Given a question about telecommunications, retrieve the passage of the FCC rules that answers it"
LONGEST = 24_000  # characters; the few longer passages are tables

_http = httpx.Client(timeout=300)


def _post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    response = _http.post(url, json=body)
    if response.is_error:
        raise RuntimeError(f"{url} answered {response.status_code}: {response.text[:300]}")
    return response.json()


def embed(texts: list[str], batch: int = 32) -> list[list[float]]:
    def one(chunk: list[str]) -> list[list[float]]:
        data = _post(f"{EMBEDDER}/v1/embeddings", {"input": [t[:LONGEST] for t in chunk]})["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]

    chunks = [texts[i : i + batch] for i in range(0, len(texts), batch)]
    with ThreadPoolExecutor(4) as pool:
        return [v for vectors in pool.map(one, chunks) for v in vectors]


def embed_question(question: str) -> list[float]:
    """This embedding model expects questions, and only questions, to come with an instruction."""
    return embed([f"Instruct: {TASK}\nQuery:{question}"])[0]


def rerank(question: str, passages: list[str]) -> list[float]:
    body = {"query": question, "documents": [p[:6000] for p in passages]}
    results = _post(f"{RERANKER}/v1/rerank", body)["results"]
    return [r["relevance_score"] for r in sorted(results, key=lambda r: r["index"])]


def write(system: str, user: str, schema: dict[str, Any], limit: int = 700) -> dict[str, Any]:
    """One answer as JSON. The server only lets the model produce text that fits the schema."""
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
    }
    text = _post(f"{WRITER}/v1/chat/completions", body)["choices"][0]["message"]["content"]
    try:
        return json.loads(text)
    except json.JSONDecodeError:  # cut off at the limit
        return {}

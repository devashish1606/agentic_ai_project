"""RQ background task functions for Async RAG Q&A and Multimodal Image Analysis."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import time
from typing import Any

from rq import get_current_job

from multimodal_vision import (
    ImageDetail,
    build_gemini_vision_payload,
    build_openai_vision_messages,
    encode_image_to_base64_data_uri,
    estimate_vision_tokens,
)

logger = logging.getLogger("async_rag_tasks")

# Built-in sample knowledge base so async RAG runs end-to-end even without an external Vector DB
LOCAL_KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "id": "doc-valkey-eviction",
        "title": "Valkey Queue Persistence & Eviction Policy",
        "text": (
            "Always run Valkey or Redis queue brokers with maxmemory-policy set to "
            "noeviction and appendonly yes (appendfsync everysec). Eviction policies "
            "like allkeys-lru will silently delete rq:queue lists or job hashes under RAM pressure."
        ),
    },
    {
        "id": "doc-rq-fork",
        "title": "Python RQ Fork Copy-on-Write Workers",
        "text": (
            "Standard RQ Worker forks a child work-horse process per job. Copy-on-Write (CoW) "
            "shares preloaded read-only RAM pages and lets the OS reclaim 100% of child memory "
            "after each job exits, preventing Python ML memory leaks."
        ),
    },
    {
        "id": "doc-colpali",
        "title": "Multimodal RAG with ColPali",
        "text": (
            "ColPali embeds raw PDF page screenshots into ~1024 patch vectors (128-dim) "
            "and ranks pages via MaxSim late interaction, eliminating brittle OCR pipelines "
            "for charts, tables, and multi-column financial reports."
        ),
    },
    {
        "id": "doc-openai-tiles",
        "title": "OpenAI Vision 512x512 Tile Math",
        "text": (
            "OpenAI detail='low' costs a flat 85 tokens. detail='high' fits the image within "
            "2048x2048, scales the shortest side to 768px, splits into 512x512 tiles, and "
            "charges 85 + 170 * tiles tokens."
        ),
    },
]


def _update_job_progress(step: str, progress_pct: int) -> None:
    """Persist step metadata on the active RQ job so polling clients see live progress."""
    job = get_current_job()
    if job is not None:
        job.meta["step"] = step
        job.meta["progress_pct"] = progress_pct
        job.save_meta()


def _resolve_provider() -> str:
    """Choose provider based on LLM_PROVIDER and available environment keys."""
    requested = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    has_openai = bool(os.getenv("OPENAI_API_KEY", "").strip())
    has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())

    if requested == "openai" and has_openai:
        return "openai"
    if requested == "gemini" and has_gemini:
        return "gemini"
    if requested == "auto":
        if has_openai:
            return "openai"
        if has_gemini:
            return "gemini"
    return "mock"


def _simple_bm25_like_retrieve(query: str, top_k: int = 2) -> list[dict[str, Any]]:
    """Lightweight deterministic lexical retriever for offline/local RAG demonstration."""
    query_terms = {t.strip("?.,!").lower() for t in query.split() if len(t) > 2}
    scored: list[tuple[float, dict[str, str]]] = []
    for doc in LOCAL_KNOWLEDGE_BASE:
        haystack = f"{doc['title']} {doc['text']}".lower()
        hits = sum(1 for term in query_terms if term in haystack)
        score = hits / math.sqrt(len(doc["text"].split()) + 1)
        scored.append((round(score, 4), doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {"id": doc["id"], "title": doc["title"], "score": score, "snippet": doc["text"]}
        for score, doc in scored[:top_k]
    ]


def run_rag_chat(query: str, collection: str = "company_docs", top_k: int = 2) -> dict[str, Any]:
    """Execute an asynchronous RAG workflow inside an RQ worker process.

    Steps:
    1. Retrieve top-k context chunks (uses local KB; drop-in point for Qdrant/pgvector).
    2. Build grounded prompt.
    3. Call OpenAI, Gemini, or deterministic mock synthesizer.
    """
    started = time.perf_counter()
    logger.info("Starting RAG job query=%r collection=%s", query[:80], collection)

    _update_job_progress("retrieving_context", 25)
    contexts = _simple_bm25_like_retrieve(query, top_k=top_k)
    context_block = "\n\n".join(
        f"[{c['id']}] {c['title']}: {c['snippet']}" for c in contexts
    )

    _update_job_progress("synthesizing_answer", 65)
    provider = _resolve_provider()
    system_prompt = (
        "You are a precise technical RAG assistant. Answer using ONLY the retrieved "
        "context below and cite document IDs in brackets."
    )
    user_prompt = f"Collection: {collection}\n\nContext:\n{context_block}\n\nQuestion: {query}"

    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer = resp.choices[0].message.content or ""
    elif provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        resp = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        )
        answer = resp.text or ""
    else:
        # Local deterministic fallback so the full RQ pipeline works without API keys
        time.sleep(0.4)
        top_doc = contexts[0]
        answer = (
            f"[Mock RAG Mode — set OPENAI_API_KEY or GEMINI_API_KEY for live LLM synthesis] "
            f"Based on [{top_doc['id']}] ({top_doc['title']}): {top_doc['snippet']}"
        )

    _update_job_progress("completed", 100)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "mode": "rag_chat",
        "provider": provider,
        "collection": collection,
        "query": query,
        "answer": answer,
        "sources": contexts,
        "latency_ms": elapsed_ms,
    }


def run_multimodal_vision(
    prompt: str,
    image_path: str | None = None,
    image_url: str | None = None,
    detail: ImageDetail = "high",
    max_edge_px: int | None = 2048,
) -> dict[str, Any]:
    """Analyze an image asynchronously in an RQ worker using OpenAI or Gemini Vision.

    Supports either a local/shared-volume ``image_path`` (encoded to Base64 Data URI)
    or a pre-signed HTTPS ``image_url``.
    """
    started = time.perf_counter()
    if not image_path and not image_url:
        raise ValueError("Either 'image_path' or 'image_url' must be provided.")

    _update_job_progress("preparing_image", 20)
    encoded = None
    cost_info: dict[str, Any] | None = None

    if image_path:
        encoded = encode_image_to_base64_data_uri(image_path, max_edge_px=max_edge_px)
        est = estimate_vision_tokens(encoded.width, encoded.height, detail=detail)
        cost_info = {
            "width": encoded.width,
            "height": encoded.height,
            "mime_type": encoded.mime_type,
            "raw_bytes": encoded.raw_bytes_len,
            "detail": detail,
            "estimated_openai_tiles": est.openai_tiles,
            "estimated_openai_tokens": est.openai_tokens,
            "estimated_gemini_tokens": est.gemini_tokens,
        }
        vision_source = encoded.data_uri
    else:
        vision_source = str(image_url)

    _update_job_progress("calling_vlm", 65)
    provider = _resolve_provider()
    system_prompt = (
        "You are a precise multimodal vision analyst. Describe observed visual details "
        "accurately and state clearly if any region is unreadable."
    )

    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        model = os.getenv("OPENAI_VISION_MODEL", "gpt-4o")
        messages = build_openai_vision_messages(
            prompt=prompt,
            image_source=vision_source,
            detail=detail,
            system_prompt=system_prompt,
        )
        resp = client.chat.completions.create(
            model=model,
            temperature=0.1,
            max_tokens=1000,
            messages=messages,
        )
        analysis = resp.choices[0].message.content or ""
    elif provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if encoded is not None:
            # Also demonstrate payload builder compatibility
            _ = build_gemini_vision_payload(prompt, encoded, system_instruction=system_prompt)
            part = types.Part.from_bytes(
                data=Path(image_path).read_bytes(),  # type: ignore[arg-type]
                mime_type=encoded.mime_type,
            )
            contents: Any = [part, prompt]
        else:
            contents = f"Image URL: {vision_source}\n\nInstruction: {prompt}"

        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )
        analysis = resp.text or ""
    else:
        time.sleep(0.4)
        analysis = (
            f"[Mock Vision Mode — set OPENAI_API_KEY or GEMINI_API_KEY for live VLM inference] "
            f"Prepared image payload successfully for prompt: {prompt!r}."
        )

    _update_job_progress("completed", 100)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "mode": "multimodal_vision",
        "provider": provider,
        "prompt": prompt,
        "image_cost_estimate": cost_info,
        "analysis": analysis,
        "latency_ms": elapsed_ms,
    }

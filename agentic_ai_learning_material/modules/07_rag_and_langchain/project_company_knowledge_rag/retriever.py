"""Qdrant retriever factory with RBAC metadata pre-filtering and MMR support."""

from __future__ import annotations

import argparse
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http import models

load_dotenv()

SearchMode = Literal["similarity", "mmr", "similarity_score_threshold"]


def build_acl_and_metadata_filter(
    role: str | None = None,
    department: str | None = None,
) -> models.Filter | None:
    """Build a Qdrant pre-filter over LangChain's nested `metadata.*` payload fields.

    If `role` is provided, documents matching either `role` or `"public"` are permitted.
    """
    must_conditions: list[models.Condition] = []

    if role:
        allowed_principals = list(dict.fromkeys([role.strip(), "public"]))
        must_conditions.append(
            models.FieldCondition(
                key="metadata.allowed_roles",
                match=models.MatchAny(any=allowed_principals),
            )
        )

    if department:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.department",
                match=models.MatchValue(value=department.strip()),
            )
        )

    if not must_conditions:
        return None
    return models.Filter(must=must_conditions)


def get_vector_store(
    collection_name: str | None = None,
    qdrant_url: str | None = None,
    qdrant_api_key: str | None = None,
    embedding_model: str | None = None,
) -> QdrantVectorStore:
    """Connect to an existing Qdrant collection wrapped as a LangChain QdrantVectorStore."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is required to embed retrieval queries.")

    resolved_collection = collection_name or os.getenv("QDRANT_COLLECTION", "company_knowledge")
    resolved_url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
    resolved_qdrant_key = qdrant_api_key if qdrant_api_key is not None else os.getenv("QDRANT_API_KEY")
    resolved_emb_model = embedding_model or os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )

    embeddings = OpenAIEmbeddings(model=resolved_emb_model, api_key=api_key)
    client = QdrantClient(url=resolved_url, api_key=resolved_qdrant_key or None)

    return QdrantVectorStore(
        client=client,
        collection_name=resolved_collection,
        embedding=embeddings,
        retrieval_mode=RetrievalMode.DENSE,
    )


def build_retriever(
    search_mode: SearchMode = "mmr",
    k: int = 4,
    fetch_k: int = 20,
    lambda_mult: float = 0.6,
    score_threshold: float = 0.70,
    role: str | None = "public",
    department: str | None = None,
    collection_name: str | None = None,
    qdrant_url: str | None = None,
) -> VectorStoreRetriever:
    """Create a LangChain VectorStoreRetriever with RBAC pre-filtering and MMR options."""
    vector_store = get_vector_store(
        collection_name=collection_name,
        qdrant_url=qdrant_url,
    )

    search_kwargs: dict[str, object] = {"k": k}
    if search_mode == "mmr":
        search_kwargs["fetch_k"] = max(fetch_k, k * 3)
        search_kwargs["lambda_mult"] = lambda_mult
    elif search_mode == "similarity_score_threshold":
        search_kwargs["score_threshold"] = score_threshold

    qdrant_filter = build_acl_and_metadata_filter(role=role, department=department)
    if qdrant_filter is not None:
        search_kwargs["filter"] = qdrant_filter

    return vector_store.as_retriever(
        search_type=search_mode,
        search_kwargs=search_kwargs,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test Qdrant retriever with ACL & MMR options.")
    parser.add_argument("--query", type=str, required=True, help="Search query text.")
    parser.add_argument(
        "--role",
        type=str,
        default="public",
        help="Caller role for RBAC pre-filtering (e.g. public, engineering, security, admin).",
    )
    parser.add_argument("--department", type=str, default=None, help="Optional department filter.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["similarity", "mmr", "similarity_score_threshold"],
        default="mmr",
        help="Retrieval strategy.",
    )
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to return.")
    parser.add_argument("--fetch-k", type=int, default=20, help="Candidate pool size for MMR.")
    parser.add_argument(
        "--lambda-mult",
        type=float,
        default=0.6,
        help="MMR diversity trade-off (1.0=pure relevance, 0.0=max diversity).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.70,
        help="Minimum similarity score when --mode similarity_score_threshold.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    retriever = build_retriever(
        search_mode=args.mode,
        k=args.k,
        fetch_k=args.fetch_k,
        lambda_mult=args.lambda_mult,
        score_threshold=args.score_threshold,
        role=args.role,
        department=args.department,
    )
    docs = retriever.invoke(args.query)
    print(f"\nRetrieved {len(docs)} chunks (role={args.role}, mode={args.mode}):\n")
    for idx, doc in enumerate(docs, start=1):
        print(f"--- [{idx}] source={doc.metadata.get('source')} roles={doc.metadata.get('allowed_roles')} ---")
        print(doc.page_content[:400])
        print()

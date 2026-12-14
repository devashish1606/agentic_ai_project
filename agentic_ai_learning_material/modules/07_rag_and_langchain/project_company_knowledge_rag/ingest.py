"""Document ingestion pipeline for the Company Knowledge RAG system.

Supports Markdown (.md) and PDF (.pdf) documents, applies structural + recursive
chunking, attaches RBAC/department metadata, generates deterministic UUIDv5 point
IDs, upserts batches into Qdrant, and prunes stale chunks from prior versions.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from qdrant_client import QdrantClient
from qdrant_client.http import models

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ingest")

# Fixed UUID namespace for deterministic Qdrant point IDs across runs.
QDRANT_POINT_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

# Embedding dimensions for supported OpenAI models.
EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

ACL_HEADER_PATTERN = re.compile(r"^\s*<!--\s*acl:\s*(.*?)\s*-->\s*\n?", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Normalize Unicode ligatures and de-hyphenate wrapped PDF lines."""
    normalized = unicodedata.normalize("NFKC", text)
    # Rejoin words broken across PDF line wraps: "architec-\nture" -> "architecture"
    normalized = re.sub(r"(\w)-\n(\w)", r"\1\2", normalized)
    # Collapse excessive blank lines while preserving paragraph boundaries
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def parse_markdown_acl_header(
    raw_text: str,
    default_department: str,
    default_roles: list[str],
) -> tuple[str, dict[str, object]]:
    """Extract optional `<!-- acl: department=...; allowed_roles=... -->` header."""
    department = default_department
    allowed_roles = list(default_roles)

    match = ACL_HEADER_PATTERN.match(raw_text)
    if match:
        pairs = [item.strip() for item in match.group(1).split(";") if item.strip()]
        for pair in pairs:
            if "=" not in pair:
                continue
            key, value = [part.strip() for part in pair.split("=", 1)]
            if key == "department" and value:
                department = value
            elif key == "allowed_roles" and value:
                allowed_roles = [r.strip() for r in value.split(",") if r.strip()]
        cleaned_text = raw_text[match.end() :]
    else:
        cleaned_text = raw_text

    return cleaned_text, {
        "department": department,
        "allowed_roles": allowed_roles,
    }


def deterministic_chunk_id(source: str, chunk_index: int, content: str) -> str:
    """Generate a deterministic UUIDv5 string from source, position, and content hash."""
    content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    composite_key = f"{source}::chunk_{chunk_index}::{content_sha}"
    return str(uuid.uuid5(QDRANT_POINT_NAMESPACE, composite_key))


def load_and_split_markdown(
    file_path: Path,
    base_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    default_department: str,
    default_roles: list[str],
    ingest_run_id: str,
) -> list[Document]:
    """Load a Markdown file, split by headings then recursively, and enrich metadata."""
    raw_text = file_path.read_text(encoding="utf-8")
    body_text, acl_meta = parse_markdown_acl_header(
        raw_text, default_department, default_roles
    )
    body_text = normalize_text(body_text)
    if not body_text:
        return []

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    section_docs = header_splitter.split_text(body_text)

    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = char_splitter.split_documents(section_docs)

    rel_source = str(file_path.relative_to(base_dir))
    doc_sha256 = hashlib.sha256(body_text.encode("utf-8")).hexdigest()

    enriched: list[Document] = []
    for idx, chunk in enumerate(chunks):
        breadcrumb_parts = [
            chunk.metadata.get("h1"),
            chunk.metadata.get("h2"),
            chunk.metadata.get("h3"),
        ]
        breadcrumb = " > ".join(p for p in breadcrumb_parts if p)
        # Contextual prefix keeps isolated chunks anchored to their document/section.
        prefix = f"[Source: {rel_source}"
        if breadcrumb:
            prefix += f" | Section: {breadcrumb}"
        prefix += "]\n"

        chunk_content = prefix + chunk.page_content.strip()
        chunk.page_content = chunk_content
        chunk.metadata.update(
            {
                "source": rel_source,
                "file_type": "markdown",
                "chunk_index": idx,
                "doc_sha256": doc_sha256,
                "ingest_run_id": ingest_run_id,
                **acl_meta,
            }
        )
        enriched.append(chunk)

    return enriched


def load_and_split_pdf(
    file_path: Path,
    base_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    default_department: str,
    default_roles: list[str],
    ingest_run_id: str,
) -> list[Document]:
    """Load a PDF via PyMuPDF (falling back to PyPDF), split recursively, and enrich metadata."""
    try:
        loader = PyMuPDFLoader(str(file_path))
        pages = loader.load()
    except ImportError:
        logger.warning("pymupdf not installed; falling back to PyPDFLoader for %s", file_path.name)
        loader = PyPDFLoader(str(file_path))
        pages = loader.load()

    valid_pages: list[Document] = []
    for page in pages:
        cleaned = normalize_text(page.page_content or "")
        if len(cleaned) < 20:
            logger.warning(
                "Skipping low-text page %s in %s (possible scanned image requiring OCR).",
                page.metadata.get("page", "?"),
                file_path.name,
            )
            continue
        page.page_content = cleaned
        valid_pages.append(page)

    if not valid_pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(valid_pages)

    rel_source = str(file_path.relative_to(base_dir))
    full_text = "\n".join(p.page_content for p in valid_pages)
    doc_sha256 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()

    enriched: list[Document] = []
    for idx, chunk in enumerate(chunks):
        page_num = int(chunk.metadata.get("page", 0)) + 1
        chunk.page_content = f"[Source: {rel_source} | Page: {page_num}]\n{chunk.page_content}"
        chunk.metadata.update(
            {
                "source": rel_source,
                "file_type": "pdf",
                "page": page_num,
                "chunk_index": idx,
                "department": default_department,
                "allowed_roles": list(default_roles),
                "doc_sha256": doc_sha256,
                "ingest_run_id": ingest_run_id,
            }
        )
        enriched.append(chunk)

    return enriched


def ensure_qdrant_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create the Qdrant collection and payload indexes if they do not exist."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        logger.info(
            "Creating Qdrant collection '%s' (dim=%d, distance=Cosine, HNSW m=16)...",
            collection_name,
            vector_size,
        )
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
            hnsw_config=models.HnswConfigDiff(
                m=16,
                ef_construct=100,
            ),
        )
    else:
        logger.info("Using existing Qdrant collection '%s'.", collection_name)

    # Create inverted payload indexes for fast filtered HNSW & blue/green cleanup.
    index_fields = [
        ("metadata.allowed_roles", models.PayloadSchemaType.KEYWORD),
        ("metadata.department", models.PayloadSchemaType.KEYWORD),
        ("metadata.source", models.PayloadSchemaType.KEYWORD),
        ("metadata.ingest_run_id", models.PayloadSchemaType.KEYWORD),
    ]
    for field_name, schema_type in index_fields:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=schema_type,
            wait=True,
        )


def prune_stale_chunks(
    client: QdrantClient,
    collection_name: str,
    source: str,
    current_run_id: str,
) -> None:
    """Delete previous-version chunks for `source` after new chunks are safely upserted."""
    stale_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.source",
                match=models.MatchValue(value=source),
            )
        ],
        must_not=[
            models.FieldCondition(
                key="metadata.ingest_run_id",
                match=models.MatchValue(value=current_run_id),
            )
        ],
    )
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(filter=stale_filter),
        wait=True,
    )


def upsert_in_batches(
    vector_store: QdrantVectorStore,
    chunks: Sequence[Document],
    batch_size: int = 64,
) -> int:
    """Upsert Document chunks in bounded batches using deterministic UUIDv5 IDs."""
    total_upserted = 0
    for start in range(0, len(chunks), batch_size):
        batch = list(chunks[start : start + batch_size])
        ids = [
            deterministic_chunk_id(
                source=str(doc.metadata["source"]),
                chunk_index=int(doc.metadata["chunk_index"]),
                content=doc.page_content,
            )
            for doc in batch
        ]
        vector_store.add_documents(documents=batch, ids=ids)
        total_upserted += len(batch)
        logger.info("Upserted batch %d..%d (%d chunks).", start + 1, total_upserted, len(batch))
    return total_upserted


def ingest_directory(
    docs_dir: Path,
    collection_name: str,
    qdrant_url: str,
    qdrant_api_key: str | None,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    default_department: str,
    default_roles: list[str],
    batch_size: int,
) -> None:
    """Discover .md/.pdf files under `docs_dir`, chunk, embed, and upsert into Qdrant."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    files = sorted(
        p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".pdf"}
    )
    if not files:
        logger.warning("No .md or .pdf files found under %s", docs_dir)
        return

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is required for embedding generation.")

    embeddings = OpenAIEmbeddings(model=embedding_model, api_key=api_key)
    vector_size = EMBEDDING_DIMENSIONS.get(embedding_model, 1536)

    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key or None)
    ensure_qdrant_collection(client, collection_name, vector_size)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    ingest_run_id = str(uuid.uuid4())
    all_chunks: list[Document] = []
    processed_sources: list[str] = []

    for file_path in files:
        logger.info("Processing %s ...", file_path)
        if file_path.suffix.lower() == ".md":
            chunks = load_and_split_markdown(
                file_path=file_path,
                base_dir=docs_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                default_department=default_department,
                default_roles=default_roles,
                ingest_run_id=ingest_run_id,
            )
        else:
            chunks = load_and_split_pdf(
                file_path=file_path,
                base_dir=docs_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                default_department=default_department,
                default_roles=default_roles,
                ingest_run_id=ingest_run_id,
            )

        if chunks:
            all_chunks.extend(chunks)
            processed_sources.append(str(chunks[0].metadata["source"]))
            logger.info("  -> Produced %d chunks.", len(chunks))

    if not all_chunks:
        logger.warning("No non-empty chunks produced from discovered files.")
        return

    total = upsert_in_batches(vector_store, all_chunks, batch_size=batch_size)

    # Blue/green prune: remove any orphaned chunks from prior versions of each source.
    for source in processed_sources:
        prune_stale_chunks(client, collection_name, source, ingest_run_id)

    info = client.get_collection(collection_name)
    logger.info(
        "Ingestion complete: %d chunks upserted in run %s. Collection total points: %s",
        total,
        ingest_run_id[:8],
        info.points_count,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest Markdown and PDF company knowledge docs into Qdrant."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_docs",
        help="Directory containing .md and .pdf documents (default: ./sample_docs).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=os.getenv("QDRANT_COLLECTION", "company_knowledge"),
        help="Qdrant collection name.",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=os.getenv("QDRANT_URL", "http://localhost:6333"),
        help="Qdrant REST/HTTP URL.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        help="OpenAI embedding model name.",
    )
    parser.add_argument("--chunk-size", type=int, default=700, help="Target chunk size in chars.")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap in chars.")
    parser.add_argument("--batch-size", type=int, default=64, help="Upsert batch size.")
    parser.add_argument(
        "--default-department",
        type=str,
        default="general",
        help="Fallback department metadata if not declared in document.",
    )
    parser.add_argument(
        "--default-roles",
        type=str,
        default="public",
        help="Comma-separated fallback allowed_roles if not declared in document.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    roles = [r.strip() for r in args.default_roles.split(",") if r.strip()]
    ingest_directory(
        docs_dir=args.docs_dir.resolve(),
        collection_name=args.collection,
        qdrant_url=args.qdrant_url,
        qdrant_api_key=os.getenv("QDRANT_API_KEY"),
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        default_department=args.default_department,
        default_roles=roles,
        batch_size=args.batch_size,
    )

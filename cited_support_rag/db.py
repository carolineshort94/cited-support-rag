"""Weaviate: connect, create the DocChunk collection, load chunks."""

import weaviate
from weaviate.classes.config import Configure, DataType, Property, Tokenization
from weaviate.collections import Collection
from weaviate.util import generate_uuid5

from cited_support_rag.config import Settings
from cited_support_rag.schemas import Chunk


def connect(s: Settings) -> weaviate.WeaviateClient:
    # the key travels as a header; Weaviate uses it to call Gemini for embeddings
    return weaviate.connect_to_local(
        host=s.weaviate_host,
        port=s.weaviate_http_port,
        grpc_port=s.weaviate_grpc_port,
        headers={"X-Goog-Studio-Api-Key": s.gemini_api_key},
    )


def _keyword(name: str, data_type: DataType = DataType.TEXT) -> Property:
    # FIELD tokenization: the whole value is one token, so "v1" and "BXW-429" match exactly
    return Property(name=name, data_type=data_type, tokenization=Tokenization.FIELD)


def create_collection(client: weaviate.WeaviateClient, name: str) -> Collection:
    """Full rebuild: drop the collection if it exists, then create it."""
    if client.collections.exists(name):
        client.collections.delete(name)
    return client.collections.create(
        name=name,
        # only `text` (header + body) is embedded, by Gemini via Weaviate's text2vec-google module
        vector_config=Configure.Vectors.text2vec_google_gemini(
            source_properties=["text"], model="gemini-embedding-001"),
        properties=[
            Property(name="text", data_type=DataType.TEXT),
            Property(name="body", data_type=DataType.TEXT),
            Property(name="doc_title", data_type=DataType.TEXT),
            Property(name="section", data_type=DataType.TEXT),
            _keyword("chunk_id"), _keyword("doc_id"), _keyword("doc_type"),
            _keyword("api_version"), _keyword("release"), _keyword("topic"),
            _keyword("error_codes", DataType.TEXT_ARRAY),
            Property(name="effective_date", data_type=DataType.DATE),
            Property(name="chunk_index", data_type=DataType.INT),
        ],
    )


def to_properties(c: Chunk) -> dict:
    props = c.model_dump(mode="json")
    props["effective_date"] += "T00:00:00Z"   # Weaviate DATE wants RFC 3339
    return props


def load(chunks: list[Chunk], collection: Collection) -> None:
    # one small batch at a time, to stay under the free-tier Gemini rate limit
    with collection.batch.fixed_size(batch_size=20, concurrent_requests=1) as batch:
        for c in chunks:
            batch.add_object(properties=to_properties(c), uuid=generate_uuid5(c.chunk_id))
    failed = collection.batch.failed_objects
    if failed:
        raise RuntimeError(f"{len(failed)} chunks failed to insert "
                           "(often a Gemini 429: wait a minute and re-run, ingest is idempotent)")

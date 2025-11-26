from qdrant_client import QdrantClient
import os
from qdrant_client.models import VectorParams, Distance, PointStruct
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()
LANGSMITH_ENDPOINT= os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY= os.getenv("LANGSMITH_API_KEY")
LANGCHAIN_TRACING_V2=os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_PROJECT= os.getenv("LANGCHAIN_PROJECT")
def store_in_memory_qdrant(embeddings, chunks, dim):

    client = QdrantClient(":memory:")

    client.recreate_collection(
        collection_name="notes_docs",
        vectors_config=VectorParams(
            size=dim,
            distance=Distance.COSINE
        )
    )

    points = []
    for idx, emb in enumerate(embeddings):
        points.append(
            PointStruct(
                id=idx,
                vector=emb,
                payload={"text": chunks[idx]}
            )
        )

    client.upsert(collection_name="notes_docs", points=points)
    print("✔ Embeddings stored in in-memory Qdrant.")

    return client

@traceable
def retrieve_top_chunks(qdrant_client, query_text, embed_func, collection_name, k):

    query_emb = embed_func([query_text])[0]

    results = qdrant_client.search(
        collection_name=collection_name,
        query_vector=query_emb,
        limit=k
    )

    retrieved_texts = [r.payload["text"] for r in results]

    return "\n".join(retrieved_texts)

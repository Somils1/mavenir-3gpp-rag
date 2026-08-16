import chromadb

from config.settings import CHROMA_DIR, COLLECTION_NAME
from retrieval.embeddings import (
    create_embeddings,
    create_query_embedding
)


client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)


collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def add_chunks(chunks):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    metadata = [
        chunk["metadata"]
        for chunk in chunks
    ]

    ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    embeddings = create_embeddings(
        texts
    )

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadata
    )

    print(
        f"Added {len(chunks)} chunks to Chroma."
    )


def search(query, k=10):

    query_embedding = create_query_embedding(
        query
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    return results
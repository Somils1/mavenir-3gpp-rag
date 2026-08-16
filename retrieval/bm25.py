from rank_bm25 import BM25Okapi
import re

def tokenize(text):
    return re.findall(
        r"\b[a-zA-Z0-9]+(?:[-/][a-zA-Z0-9]+)*\b",
        text.lower()
    )

def create_bm25(chunks):
    """
    Create a BM25 index from document chunks.
    """

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    tokenized_texts = [
        tokenize(text)
        for text in texts
    ]

    bm25 = BM25Okapi(
        tokenized_texts
    )

    return bm25


def search_bm25(
    bm25,
    chunks,
    query,
    k=10
):
    """
    Search chunks using BM25.
    """

    query_tokens = tokenize(query)

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    results = []

    for index in ranked_indices:

        results.append({
            "text": chunks[index]["text"],
            "metadata": chunks[index]["metadata"],
            "score": float(scores[index])
        })

    return results
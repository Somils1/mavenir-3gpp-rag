from retrieval.chroma_store import search
from retrieval.bm25 import search_bm25
from retrieval.query_expansion import expand_query


def reciprocal_rank_fusion(chroma_results, bm25_results, k=60):

    scores = {}
    documents = {}

    for rank, result in enumerate(chroma_results, start=1):

        chunk_id = result["metadata"]["chunk_id"]

        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + 1 / (k + rank)
        )

        documents[chunk_id] = result

    for rank, result in enumerate(bm25_results, start=1):

        chunk_id = result["metadata"]["chunk_id"]

        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + 1 / (k + rank)
        )

        documents[chunk_id] = result

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    results = []

    for chunk_id in ranked_ids:

        result = documents[chunk_id].copy()

        result["rrf_score"] = scores[chunk_id]

        results.append(result)

    return results


def hybrid_search(query, bm25, chunks, k=20):

    expanded_query = expand_query(query)

    chroma_raw = search(expanded_query, k=k)

    chroma_results = []

    for i, text in enumerate(chroma_raw["documents"][0]):

        chroma_results.append({
            "text": text,
            "metadata": chroma_raw["metadatas"][0][i]
        })

    bm25_results = search_bm25(
        bm25,
        chunks,
        expanded_query,
        k=k
    )

    return reciprocal_rank_fusion(
        chroma_results,
        bm25_results
    )
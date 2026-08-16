from sentence_transformers import CrossEncoder


model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query, results, top_k=8, min_score=None):
    """
    min_score is optional and off by default — ms-marco cross-encoder
    scores are unbounded logits (often negative even for relevant
    passages), so a hardcoded ">= 0.0" cutoff silently drops good
    results or lets bad ones through depending on the query. If you
    do want a floor, calibrate it empirically first (print scores for
    a few known-relevant/irrelevant pairs) rather than guessing 0.0.
    """
    pairs = [(query, result["text"]) for result in results]

    scores = model.predict(pairs)

    for result, score in zip(results, scores):
        result["rerank_score"] = float(score)

    results.sort(key=lambda x: x["rerank_score"], reverse=True)

    if min_score is not None:
        results = [r for r in results if r["rerank_score"] >= min_score]

    return results[:top_k]

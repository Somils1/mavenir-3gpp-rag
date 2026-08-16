import re

import numpy as np

from config.settings import EVIDENCE_SIM_THRESHOLD
from retrieval.embeddings import model as embed_model


def _split_sentences(text: str):
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 3]


def validate_answer(answer: str, retrieved_chunks: list, threshold: float = None):
    """
    Anti-hallucination check: for every sentence in the generated
    answer, find its best cosine-similarity match against the
    retrieved chunks. Sentences that don't clear the threshold aren't
    grounded in anything we actually retrieved -- flag them instead of
    silently trusting the LLM.

    Returns:
      {
        "supported": bool,
        "sentence_scores": [...],
        "unsupported_sentences": [...]
      }
    """
    threshold = threshold or EVIDENCE_SIM_THRESHOLD

    sentences = _split_sentences(answer)

    if not sentences or "does not contain enough information" in answer.lower():
        return {"supported": True, "sentence_scores": [], "unsupported_sentences": []}

    chunk_texts = [c["text"] for c in retrieved_chunks]
    if not chunk_texts:
        return {
            "supported": False,
            "sentence_scores": [],
            "unsupported_sentences": sentences,
        }

    chunk_embeddings = np.array(
        embed_model.encode(chunk_texts, normalize_embeddings=True)
    )
    sentence_embeddings = np.array(
        embed_model.encode(sentences, normalize_embeddings=True)
    )

    sim_matrix = sentence_embeddings @ chunk_embeddings.T
    best_scores = sim_matrix.max(axis=1)

    sentence_scores = []
    unsupported = []

    for sentence, score in zip(sentences, best_scores):
        score = float(score)
        sentence_scores.append({"sentence": sentence, "max_similarity": score})
        if score < threshold:
            unsupported.append(sentence)

    return {
        "supported": len(unsupported) == 0,
        "sentence_scores": sentence_scores,
        "unsupported_sentences": unsupported,
    }

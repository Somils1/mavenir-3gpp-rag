from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL, EMBEDDING_QUERY_PREFIX


model = SentenceTransformer(EMBEDDING_MODEL)


def create_embeddings(texts):
    """
    Create embeddings for document chunks (no instruction prefix —
    bge only needs the prefix on the query side).
    """
    return model.encode(
        texts,
        normalize_embeddings=True
    ).tolist()


def create_query_embedding(query):
    """
    Create embedding for a user query. bge-family models retrieve
    noticeably better when the query is prefixed with an instruction;
    documents are left as-is.
    """
    return model.encode(
        EMBEDDING_QUERY_PREFIX + query,
        normalize_embeddings=True
    ).tolist()

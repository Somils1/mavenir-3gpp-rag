def enrich_metadata(chunks):

    for chunk in chunks:

        chunk.metadata["source"] = "3GPP TS 23.501"
        chunk.metadata["release"] = "18"
        chunk.metadata["version"] = "18.10.0"

        page = chunk.metadata.get("page")

        if page is not None:
            chunk.metadata["page"] = page + 1

        # clause_number / clause_title already set by the clause-aware
        # chunker — keep them as-is, just guard against missing keys
        # for the no-headers fallback path.
        chunk.metadata.setdefault("clause_number", None)
        chunk.metadata.setdefault("clause_title", None)

    return chunks

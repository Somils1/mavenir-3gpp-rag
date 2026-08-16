import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_OVERLAP, MAX_CLAUSE_CHARS

# Matches 3GPP clause headers like:
#   "5.2.3.1 AMF main functions"
#   "5.2.3.1\tAMF main functions"
# at the start of a line: 1-6 numeric groups, then a title.
CLAUSE_HEADER_RE = re.compile(
    r"^(?P<number>\d{1,2}(?:\.\d{1,3}){0,5})\s+(?P<title>[A-Z][^\n]{2,120})$",
    re.MULTILINE,
)

_fallback_splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CLAUSE_CHARS,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def _build_page_index(documents):
    """
    Concatenate all page texts into one string and remember, for every
    character offset, which page it came from — so after we re-split
    on clause boundaries we can still recover an accurate page number.
    """
    full_text = []
    offsets = []  # (start_offset, page_number)
    cursor = 0

    for doc in documents:
        page = doc.metadata.get("page", 0)
        text = doc.page_content
        offsets.append((cursor, page))
        full_text.append(text)
        cursor += len(text) + 1  # +1 for the joining newline

    return "\n".join(full_text), offsets


def _page_for_offset(offset, offsets):
    page = offsets[0][1]
    for start, p in offsets:
        if start > offset:
            break
        page = p
    return page


def create_chunks(documents, chunk_size=None, chunk_overlap=None):
    """
    Split on 3GPP clause boundaries (e.g. "5.2.3.1 AMF main functions")
    instead of blind character counts, so a clause's content stays
    together in one chunk. Clauses longer than MAX_CLAUSE_CHARS are
    sub-split with a recursive splitter, but keep their clause metadata.
    """
    full_text, offsets = _build_page_index(documents)

    matches = list(CLAUSE_HEADER_RE.finditer(full_text))

    chunks = []

    if not matches:
        # No clause headers found (unexpected layout) — fall back to
        # plain recursive splitting rather than producing zero chunks.
        raw_chunks = _fallback_splitter.split_documents(documents)
        for i, c in enumerate(raw_chunks):
            c.metadata["chunk_id"] = f"chunk_{i:06d}"
            c.metadata["clause_number"] = None
            c.metadata["clause_title"] = None
            chunks.append(c)
        print(f"Created {len(chunks)} chunks (no clause headers detected)")
        return chunks

    for idx, match in enumerate(matches):
        clause_number = match.group("number")
        clause_title = match.group("title").strip()

        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        clause_text = full_text[start:end].strip()

        if not clause_text:
            continue

        page = _page_for_offset(start, offsets)

        if len(clause_text) <= MAX_CLAUSE_CHARS:
            chunks.append(
                Document(
                    page_content=clause_text,
                    metadata={
                        "page": page,
                        "clause_number": clause_number,
                        "clause_title": clause_title,
                    },
                )
            )
        else:
            # Big clause (e.g. a long table-heavy section) — sub-split
            # but tag every piece with the same clause identity so
            # retrieval + citations still point to the right clause.
            sub_docs = _fallback_splitter.split_text(clause_text)
            for sub in sub_docs:
                chunks.append(
                    Document(
                        page_content=sub,
                        metadata={
                            "page": page,
                            "clause_number": clause_number,
                            "clause_title": clause_title,
                        },
                    )
                )

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk_{index:06d}"

    print(f"Created {len(chunks)} clause-aware chunks")

    return chunks

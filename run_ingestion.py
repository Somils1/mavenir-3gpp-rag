import json

from config.settings import (
    PDF_PATH,
    CHUNKS_PATH,
)

from ingestion.pdf_loader import load_pdf
from ingestion.chunker import create_chunks
from ingestion.metadata import enrich_metadata


def main():

    documents = load_pdf(
        PDF_PATH
    )

    chunks = create_chunks(
        documents
    )

    chunks = enrich_metadata(
        chunks
    )

    data = []

    for chunk in chunks:

        data.append(
            {
                "text": chunk.page_content,
                "metadata": chunk.metadata,
            }
        )

    CHUNKS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        CHUNKS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Saved {len(data)} chunks"
    )


if __name__ == "__main__":
    main()
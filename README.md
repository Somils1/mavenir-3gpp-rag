# Mavenir 3GPP RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers questions over **3GPP TS 23.501**
(5G System Architecture) documentation, built for near-zero hallucination through
hybrid retrieval, cross-encoder reranking, and a dedicated evidence-validation layer
that flags any generated sentence not grounded in the retrieved source text.

Built for the Mavenir Graduate Engineer Trainee application (submission: 17 Aug).

---

## 1. Problem & Approach

Generic RAG pipelines hallucinate for two main reasons: (1) retrieval misses the
right passage, so the LLM fills the gap from its own memory, or (2) retrieval finds
the right passage but the LLM still drifts from it during generation. This project
addresses both:

- **Retrieval side:** hybrid dense + sparse search, clause-aware chunking (so a 3GPP
  clause isn't split mid-sentence), acronym query expansion, and cross-encoder
  reranking.
- **Generation side:** a strict grounding prompt, low temperature, and a post-hoc
  **evidence validator** that checks every sentence of the answer against the
  retrieved chunks and flags anything unsupported instead of trusting the LLM blindly.

---

## 2. Source Document

- **Spec:** ETSI TS 123 501 V18.10.0 (2025-07)
- **Title:** 5G; System architecture for the 5G System (5GS)
- **3GPP reference:** TS 23.501, Release 18
- **Pages:** 722
- **File:** `data/raw/data.pdf`

This spec defines the 5G System architecture — network functions (AMF, SMF, UPF,
PCF, UDM, AUSF, NSSF, NRF), PDU sessions, QoS framework, and network slicing — which
is why it makes a good stress test for retrieval: heavy use of acronyms, deeply
nested clause numbering, and parameter tables.

---

## 3. Architecture

**The system follows a multi-stage RAG pipeline combining clause-aware ingestion, hybrid retrieval, cross-encoder reranking, grounded generation, and evidence validation.**

![3GPP RAG Architecture](architecture.png)

### Why these choices

**Clause-aware chunking (not fixed character count).** 3GPP clauses (e.g. `5.2.3.1`) are
self-contained rules; splitting mid-clause loses meaning.

**Hybrid retrieval (dense + BM25).** Telecom queries mix natural language with exact
acronyms (AMF, PDU, QoS) that pure embedding search under-retrieves.

**Acronym query expansion.** A query for "AMF" won't lexically match text that only
spells out "Access and Mobility Management Function," and vice versa.

**Cross-encoder reranker.** Bi-encoder retrieval is fast but coarse; reranking the
top-k with a cross-encoder meaningfully improves precision before it reaches the LLM.

**`bge-base-en-v1.5` embeddings.** Stronger general and technical-text retrieval than
MiniLM, at an acceptable latency cost.

**Cosine distance in Chroma.** Embeddings are L2-normalized; cosine is the metric that
actually matches how they were trained and compared.

**Evidence validation layer.** The core ask from Mavenir is "near-zero hallucination" —
retrieval quality alone doesn't guarantee the LLM didn't still drift; this is an
explicit, visible safety net.

**Groq LLM, low temperature.** Fast inference, deterministic-leaning generation for a
document-grounded QA task.

### Known limitation

Table-heavy clauses (e.g. QoS/5QI parameter tables) are extracted via `pypdf`, which
flattens table structure into linear text. This can degrade retrieval precision for
table-based questions specifically. A follow-up improvement would be a table-aware
extractor (e.g. `pdfplumber` or `unstructured`) for those sections.

---

## 4. Project Structure
mavenir-3gpp-rag/
├── app.py                             # Streamlit chat UI
├── run_ingestion.py                   # One-command ingestion: PDF -> chunks.json -> Chroma
├── config/
│ └── settings.py                      # All paths, model names, thresholds in one place
├── ingestion/
│ ├── pdf_loader.py                    # PDF -> page-wise text
│ ├── chunker.py                       # Clause-aware chunking
│ └── metadata.py                      # Attaches clause_number/title/page/source
├── retrieval/
│ ├── embeddings.py                    # bge-base-en-v1.5 dense embeddings
│ ├── chroma_store.py                  # Vector store (cosine distance)
│ ├── bm25.py                          # Sparse keyword retrieval
│ ├── hybrid.py                        # Dense + BM25 fusion
│ ├── query_expansion.py               # Acronym <-> full-form expansion
│ └── reranker.py                      # Cross-encoder reranking
├── generation/
│ ├── prompt.py                        # Strict "context-only" grounding prompt
│ └── llm.py                           # Groq API call
├── validation/
│ └── evidence.py                      # Sentence-level hallucination check
├── evaluation/
│ ├── question.json                    # Ground-truth eval set
│ └── evaluate.py                      # Retrieval + faithfulness scoring
├── tests/                             # Unit tests
├── data/
│ ├── raw/data.pdf                     # Source 3GPP spec
│ └── processed/                       # chunks.json + chroma/ (generated, gitignored)
├── pyproject.toml
├── uv.lock
└── .env.example

---

## 5. Installation (using `uv`)

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency and environment
management -- the repo already includes `pyproject.toml` and `uv.lock`, so setup is
deterministic.

### Prerequisites
- Python 3.13 (pinned in `.python-version`)
- `uv` installed:
```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
```
  (or see astral.sh/uv docs for Windows/other install methods)
- A free Groq API key (console.groq.com/keys)

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/Somils1/mavenir-3gpp-rag.git
cd mavenir-3gpp-rag

# 2. Install dependencies (creates .venv automatically, resolved from uv.lock)
uv sync

# 3. Set up environment variables
cp .env.example .env
# then edit .env and add:
#   GROQ_API_KEY=your_actual_key
#   GROQ_MODEL=llama-3.1-8b-instant   (or any Groq-hosted model you prefer)

# 4. Add the source document
# Place your 3GPP spec PDF at: data/raw/data.pdf
# (the repo ships with TS 23.501 already in place)

# 5. Run ingestion (parses PDF -> clause-aware chunks -> embeds -> indexes into Chroma)
uv run python run_ingestion.py

# 6. Launch the app
uv run streamlit run app.py
```

The app opens at `http://localhost:8501`. Ask a question -- e.g. "What are the main
functions of the AMF?" -- and you'll get an answer with source clause citations, plus
a warning expander if any part of the answer isn't well-grounded in the retrieved text.

### Running tests / evaluation

```bash
uv run pytest tests/
uv run python evaluation/evaluate.py
```

### Re-ingesting after a config change

If you change `EMBEDDING_MODEL`, `CHUNK_SIZE`, or swap the source PDF, delete the old
index and re-run ingestion (embeddings from different models aren't compatible):

```bash
rm -rf data/processed/chroma data/processed/chunks.json
uv run python run_ingestion.py
```

---

## 6. Why This Pipeline Achieves Near-Zero Hallucination

Hallucination in RAG systems comes from two failure points: the wrong passage gets
retrieved, or the right passage is retrieved but the LLM still drifts from it during
generation. Every stage below exists to close one of those gaps — in the order the
query actually flows through them.

1. **Clause-aware chunking** — keeps each 3GPP clause intact as a single unit instead
   of splitting it mid-sentence. A chunk that's missing half its clause is a chunk
   that forces the LLM to guess the rest.

2. **Acronym query expansion** — a question about "AMF" is expanded to also match
   "Access and Mobility Management Function" (and vice versa), so retrieval doesn't
   miss the right clause just because the query used a different form of the term.

3. **Hybrid retrieval (dense + BM25)** — dense embeddings catch semantic matches,
   BM25 catches exact keyword/acronym matches. Telecom spec text needs both; relying
   on embeddings alone under-retrieves exact technical terms.

4. **Cross-encoder reranking** — the initial retrieval is fast but approximate.
   Reranking the candidates with a cross-encoder pushes the truly relevant chunks to
   the top before they're handed to the LLM, so the model sees less irrelevant noise
   to hallucinate around.

5. **Strict context-only prompting** — the generation prompt explicitly instructs the
   model to answer only from the retrieved context and to say so when the spec
   doesn't cover the question, instead of filling gaps from its own training data.

6. **Low-temperature generation** — reduces the model's tendency to improvise or
   paraphrase loosely away from the source wording.

7. **Evidence validation (post-generation check)** — this is the final and most
   important safety net. After the answer is generated, `validation/evidence.py`
   independently re-checks every sentence against the retrieved chunks using cosine
   similarity, and flags any sentence that isn't well-grounded. This step doesn't
   trust the same LLM call that produced the answer — it's a separate, verifiable
   check, so even if steps 1–6 don't fully prevent drift, this step catches and
   surfaces it to the user instead of silently presenting an unverified claim as fact.

8. **Source citations** — every answer includes the clause number and page it came
   from, so a human reviewer can independently verify the answer against the actual
   spec text rather than trusting the system blindly.

**In short:** steps 1–4 maximize the chance the right information is retrieved, steps
5–6 constrain the LLM to stay close to that information, and steps 7–8 catch and
expose anything that still slips through — rather than relying on any single layer to
guarantee zero hallucination on its own.

---

## 7. Evaluation

`evaluation/question.json` holds a ground-truth question set used by
`evaluation/evaluate.py` to report retrieval precision/recall and answer
faithfulness -- used during development to validate the changes above actually
improved retrieval quality rather than just plausibly sounding like they would.

---

## 8. Tech Stack

- **Orchestration:** LangChain (LCEL)
- **UI:** Streamlit
- **Vector store:** Chroma (cosine similarity)
- **Sparse retrieval:** BM25 (`rank-bm25`)
- **Embeddings:** `BAAI/bge-base-en-v1.5` (`sentence-transformers`)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **LLM:** Groq-hosted model (via `langchain-groq`)
- **PDF parsing:** `pypdf`
- **Env/dependency management:** `uv`
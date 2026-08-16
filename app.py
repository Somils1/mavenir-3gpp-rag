import json
import streamlit as st

from retrieval.hybrid import hybrid_search
from retrieval.bm25 import create_bm25
from retrieval.reranker import rerank
from validation.evidence import validate_answer

from langchain_groq import ChatGroq


# =============================
# Page Configuration
# =============================

st.set_page_config(
    page_title="3GPP RAG",
    page_icon="📡",
    layout="wide"
)


# =============================
# Load chunks
# =============================

@st.cache_data
def load_chunks():

    with open(
        "data/processed/chunks.json",
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


chunks = load_chunks()


# =============================
# Create BM25
# =============================

@st.cache_resource
def load_bm25(chunks):
    return create_bm25(chunks)


bm25 = load_bm25(chunks)


# =============================
# LLM
# =============================

@st.cache_resource
def load_llm():

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )


llm = load_llm()


# =============================
# Generate Answer
# =============================

def generate_answer(
    query,
    results,
    chat_history=None
):

    context_parts = []

    for result in results:

        page = result["metadata"].get(
            "page",
            "Unknown"
        )

        context_parts.append(
            f"[Page {page}]\n"
            f"{result['text']}"
        )

    context = "\n\n".join(context_parts)


    # =============================
    # Conversation History
    # =============================

    history_text = ""

    if chat_history:

        recent_history = chat_history[-6:]

        history_parts = []

        for message in recent_history:

            role = message["role"].upper()

            content = message["content"]

            history_parts.append(
                f"{role}: {content}"
            )

        history_text = "\n".join(
            history_parts
        )


    # =============================
    # Prompt
    # =============================

    prompt = f"""
 You are a technical assistant answering questions from
 3GPP TS 23.501 documentation.
 
 Use ONLY the provided 3GPP context as factual evidence.
 
 The conversation history is provided only to understand
  references such as "it", "this function", "that", etc.
  Do NOT use conversation history as factual evidence if the
  information is not present in the retrieved context.
  
  STRICT RULES:
 
 1. Answer exactly what the user asked.
 
 2. Do not list every fact about an entity found in the context.

 3. For "role", "purpose", or "what does X do" questions:
     identify the central responsibility of the requested
     network function.
     Do not construct the answer by combining unrelated
    secondary functions.

 4. For "main functions" questions:
   use the explicitly stated main/basic functions from
   the retrieved context.
   Prefer the dedicated main-functions section when available.

 5. For questions asking for a specific type of information:
   return only that type of information.
   Do not add related information from other sections or
   special cases unless directly relevant.

 6. Do not invent or infer information that is not explicitly
   supported by the context.

 7. For "main functions" questions, return at most 4 primary
   functions. Combine closely related functions into one
   bullet when appropriate.

 8. Keep the answer concise and technically precise.

 9. Cite page numbers for factual claims.
 
 10. Do not use outside 3GPP knowledge.

 11. For AMF/SMF/UPF comparisons, use the retrieved
    main-function evidence for each specific network function.

 12. Acronyms:

    AMF = Access and Mobility Management Function
    SMF = Session Management Function
    UPF = User Plane Function

 13. Return the insufficient-information response ONLY when
    the retrieved context genuinely contains no information
    that answers the question.

 14. Do not use the insufficient-information response merely
    because the context does not contain a complete or ideal
    answer.
 
 15. When the retrieved context contains a dedicated section
     explicitly listing the main functions of AMF, SMF, or UPF,
    prioritize that section over incidental mentions of the
    same network function elsewhere.

 16. For "role", "responsibility", "purpose", or "what does X do"
    questions, do NOT reproduce the complete function list from
    the retrieved context.

    Give the central responsibility first, followed by only the
    2–4 most relevant core functions.

    Do not include specialized or secondary functions such as
    charging, lawful interception, CIoT optimization, time
    synchronization, or network slicing unless the question
    specifically asks about them.

 17. For a general role/responsibility question, prefer a concise
    paragraph or at most 4 bullet points.

 18. Never copy a long enumerated list from the 3GPP context merely
    because it appears in the dedicated function section.

 19. Distinguish between:
    - "What is the role/responsibility of X?" → central purpose +
      core functions.
    - "What are the main functions of X?" → up to 4 primary
      functions explicitly supported by the dedicated function
      section.
    - "What information does X provide?" → only the requested
      information.
    - "How does X handle Y?" → only information relevant to Y.

 CONVERSATION HISTORY:
 {history_text}

 RETRIEVED 3GPP CONTEXT:
 {context}

 CURRENT QUESTION:
 {query}

 ANSWER:
 """


    response = llm.invoke(prompt)

    return response.content


# =============================
# Streamlit UI
# =============================

st.title("📡 3GPP RAG Assistant")

st.caption(
    "Hybrid Search + BM25 + Chroma + Reranking + Groq"
)


# =============================
# Chat State
# =============================

if "messages" not in st.session_state:

    st.session_state.messages = []


# =============================
# Clear Chat Button
# =============================

with st.sidebar:

    st.header("Chat")

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# =============================
# Display Chat History
# =============================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# =============================
# Chat Input
# =============================

query = st.chat_input(
    "Ask a question about the 3GPP documentation..."
)


if query:

    # =============================
    # Show User Message
    # =============================

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):

        st.markdown(query)


    # =============================
    # Search + Generate
    # =============================

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching 3GPP documentation..."
        ):

            query_lower = query.lower()


            # =============================
            # Comparison Query
            # =============================

            is_comparison = (
                "amf" in query_lower
                and "smf" in query_lower
                and "upf" in query_lower
            )


            if is_comparison:

                amf_results = hybrid_search(
                    "main functions of AMF",
                    bm25,
                    chunks,
                    k=10
                )

                smf_results = hybrid_search(
                    "main functions of SMF",
                    bm25,
                    chunks,
                    k=10
                )

                upf_results = hybrid_search(
                    "main functions of UPF",
                    bm25,
                    chunks,
                    k=10
                )


                amf_results = rerank(
                    "main functions of AMF",
                    amf_results,
                    top_k=2,
                    min_score=0.0
                )

                smf_results = rerank(
                    "main functions of SMF",
                    smf_results,
                    top_k=2,
                    min_score=0.0
                )

                upf_results = rerank(
                    "main functions of UPF",
                    upf_results,
                    top_k=2,
                    min_score=0.0
                )


                reranked_results = (
                    amf_results
                    + smf_results
                    + upf_results
                )


            # =============================
            # Normal Query
            # =============================

            else:

                hybrid_results = hybrid_search(
                    query,
                    bm25,
                    chunks,
                    k=20
                )

                reranked_results = rerank(
                    query,
                    hybrid_results,
                    top_k=3,
                    min_score=0.0
                )


            # =============================
            # Generate Answer
            # =============================

            answer = generate_answer(
                query,
                reranked_results,
                st.session_state.messages[:-1]
            )


        st.markdown(answer)

        # =============================
        # Evidence Validation
        # =============================

        evidence = validate_answer(answer, reranked_results)

        if not evidence["supported"]:
            with st.expander("⚠️ Unverified claims in this answer", expanded=False):
                st.caption(
                    "These sentences did not closely match any retrieved "
                    "3GPP passage — treat them with caution."
                )
                for sentence in evidence["unsupported_sentences"]:
                    st.markdown(f"- {sentence}")


    # =============================
    # Save Assistant Message
    # =============================

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )


    # =============================
    # Retrieved Context
    # =============================

    with st.expander(
        "View retrieved context"
    ):

        for i, result in enumerate(
            reranked_results,
            start=1
        ):

            page = result["metadata"].get(
                "page",
                "Unknown"
            )

            score = result.get(
                "rerank_score",
                0
            )


            st.markdown(
                f"### Result {i} — Page {page}"
            )

            st.caption(
                f"Rerank score: {score:.4f}"
            )

            st.write(
                result["text"]
            )
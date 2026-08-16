from langchain_groq import ChatGroq
from config.settings import GROQ_API_KEY


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    temperature=0
)




def generate_answer(query, results):

    context = "\n\n".join(
        f"[Page {result['metadata'].get('page')}]\n"
        f"{result['text']}"
        for result in results
    )
    SYSTEM_PROMPT = f"""
 You are a technical assistant answering questions from 3GPP TS 23.501 documentation.
 Use ONLY the provided context.

 STRICT RULES:

 1. Answer exactly what the user asked.
 2. Do NOT list every fact about the entity found in the context.
  3. For questions asking for the "role", "main role", "purpose", or "function":
   - Identify the central responsibility described in the context.
    - Give only  the most important responsibilities directly related to that role.
   - Do NOT include specific procedures, special cases, configuration details,
      or unrela ted functions unless they are necessary to explain the main role.
  4. For questions asking for specific information, list only the information
    explicitly  requested.
  5. Do not co mbine unrelated passages merely because they mention the same entity.
 6. Do not invent or infer information that is not explicitly supported by context.
   7. Maximum 3 bullet points unless the question explicitly asks for more.
  8. Keep the answer concise and technically precise.
  9. Cite the  page number for factual claims.
  10. If the context does not contain enough information, respond ONLY:

  The provided  3GPP documentation does not contain enough information
  to answer this question.   

  CONTEXT:
  {context}  

 QUESTION :
 {query }

 ANSWER:
 """

    prompt = f"""
 {SYSTEM_PROMPT}

 3GPP CONTEXT:

 {context}

 USER QUESTION:

 {query}
 """

    response = llm.invoke(prompt)

    return response.content
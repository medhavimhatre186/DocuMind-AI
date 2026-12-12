
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError(
        "Gemini API key not found in .env file."
    )


# ==========================================
# EMBEDDING MODEL
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# GEMINI AI MODEL
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=api_key
)


# ==========================================
# CONVERT AI RESPONSE TO TEXT
# ==========================================

def response_to_text(response):

    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))

            else:
                parts.append(str(item))

        return "\n".join(parts)

    return str(content)


# ==========================================
# CREATE FAISS VECTOR STORE
# ==========================================

def create_vector_store(documents):

    return FAISS.from_documents(
        documents,
        embeddings
    )


# ==========================================
# RETRIEVE DOCUMENTS
# ==========================================

def retrieve_documents(
    vectorstores,
    question,
    k=4,
    max_docs=12
):

    if not isinstance(vectorstores, list):
        vectorstores = [vectorstores]

    results = []
    seen = set()

    for vectorstore in vectorstores:

        docs = vectorstore.similarity_search(
            question,
            k=k
        )

        for doc in docs:

            key = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", 0),
                doc.page_content[:200]
            )

            if key not in seen:

                seen.add(key)
                results.append(doc)

    return results[:max_docs]


# ==========================================
# FORMAT DOCUMENTS WITH SOURCE INFORMATION
# ==========================================

def format_documents_with_sources(docs):

    sections = []

    for doc in docs:

        source = Path(
            str(doc.metadata.get("source", "Unknown"))
        ).name

        page = doc.metadata.get("page")

        if isinstance(page, (int, float)):
            page_number = int(page) + 1
        else:
            page_number = "Unknown"

        sections.append(
            f"[Source: {source} | Page: {page_number}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(sections)


# ==========================================
# CHAT WITH DOCUMENTS
# ==========================================

def ask_question(
    vectorstores,
    question,
    chat_history=None
):

    if chat_history is None:
        chat_history = []

    history_text = "\n".join(
        f"User: {q}\nAssistant: {a}"
        for q, a in chat_history[-4:]
    )

    docs = retrieve_documents(
        vectorstores,
        question
    )

    context = format_documents_with_sources(docs)

    prompt = ChatPromptTemplate.from_template("""
You are DocuMind AI, an intelligent document assistant.

RULES:

1. Answer using only the supplied document context.
2. Do not invent facts.
3. Use conversation history to understand follow-up questions.
4. Cite the document filename and page number when possible.
5. If information is unavailable, clearly say so.
6. Give clear and well-organized answers.

Conversation History:
{history}

Document Context:
{context}

Question:
{question}

Provide your answer with source citations.
""")

    chain = prompt | llm

    response = chain.invoke({
        "history": history_text,
        "context": context,
        "question": question
    })

    answer = response_to_text(response)

    return answer, docs


# ==========================================
# DOCUMENT SUMMARY
# ==========================================

def summarize_document(vectorstores):

    docs = retrieve_documents(
        vectorstores,
        "Main topics objectives findings conclusions and important information"
    )

    context = format_documents_with_sources(docs)

    prompt = ChatPromptTemplate.from_template("""
You are DocuMind AI.

Create a clear and professional document summary.

Include these sections:

1. Document Overview
2. Main Topics
3. Key Points
4. Important Findings
5. Conclusion

Use simple language.

Do not invent information.

Document Content:
{context}
""")

    chain = prompt | llm

    response = chain.invoke({
        "context": context
    })

    return response_to_text(response)

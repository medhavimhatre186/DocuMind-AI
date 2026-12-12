
from rag_pipeline import (
    llm,
    retrieve_documents,
    format_documents_with_sources,
    response_to_text
)


# ==========================================
# RETRIEVE DOCUMENT CONTENT
# ==========================================

def get_document_context(vectorstore):

    queries = [
        "Main topic, purpose, overview and objectives",

        "Important facts, findings, results and conclusions",

        "Dates, names, amounts, requirements and obligations",

        "Key information, decisions and important details"
    ]

    all_docs = []
    seen = set()

    for query in queries:

        docs = retrieve_documents(
            vectorstore,
            query,
            k=4,
            max_docs=12
        )

        for doc in docs:

            key = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", 0),
                doc.page_content[:200]
            )

            if key not in seen:

                seen.add(key)
                all_docs.append(doc)

    return format_documents_with_sources(
        all_docs[:12]
    )


# ==========================================
# COMPARE TWO DOCUMENTS
# ==========================================

def compare_documents(
    first_vectorstore,
    second_vectorstore,
    first_name,
    second_name
):

    # Retrieve content from first document

    first_context = get_document_context(
        first_vectorstore
    )

    # Retrieve content from second document

    second_context = get_document_context(
        second_vectorstore
    )

    # Create AI comparison prompt

    prompt = f"""
You are DocuMind AI, an intelligent document comparison assistant.

Your task is to compare two PDF documents carefully.

DOCUMENT A:
{first_name}

{first_context}


DOCUMENT B:
{second_name}

{second_context}


INSTRUCTIONS:

Compare both documents using only the supplied document content.

Do not invent information.

Do not assume that information missing from one document
is necessarily incorrect.

Clearly distinguish confirmed differences from missing information.

Include source filenames and page numbers wherever possible.

Generate a professional comparison report using these sections:

# AI DOCUMENT COMPARISON REPORT

## 1. Document Overview
Briefly explain what each document is about.

## 2. Similarities
Identify information, topics and concepts common to both documents.

## 3. Key Differences
Explain the important differences between the documents.

## 4. Conflicting Information
Identify statements that appear inconsistent or contradictory.
If no conflicts are found in the retrieved content, say so.

## 5. Information Unique to Each Document
Explain important information found in only one document.

## 6. Final Conclusion
Summarize the overall comparison.

Use professional language and clear formatting.
"""

    # Generate comparison

    response = llm.invoke(prompt)

    result = response_to_text(response)

    return result

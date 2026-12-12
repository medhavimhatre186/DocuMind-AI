from rag_pipeline import (
    llm,
    retrieve_documents,
    format_documents_with_sources,
    response_to_text
)


def generate_report(
    vectorstore,
    document_name="Uploaded Document",
    report_type="Comprehensive Report"
):
    """
    Generate a structured report from a document.
    Returns the report as Markdown text.
    """

    queries = [
        "Document overview purpose and objectives",
        "Main topics and important sections",
        "Important facts data statistics and findings",
        "Dates names amounts requirements and responsibilities",
        "Recommendations decisions and conclusions"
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

    if not all_docs:
        raise ValueError("No document content was found to generate a report.")

    context = format_documents_with_sources(all_docs[:20])

    prompt = f"""
You are DocuMind AI, a professional AI report writing assistant.

Generate a {report_type} using the supplied document content.

DOCUMENT NAME:
{document_name}

DOCUMENT CONTENT:
{context}

REPORT REQUIREMENTS:

# {report_type}

## 1. Executive Summary
Provide a concise overview of the document and its most important points.

## 2. Introduction
Explain the document's purpose, background and objectives.

## 3. Main Topics
Describe the major topics and sections covered.

## 4. Key Information and Findings
Present important facts, figures, dates, statistics and findings.

## 5. Important Observations
Explain significant observations supported by the document.

## 6. Recommendations
Provide recommendations only when they are reasonably supported
by the document. Clearly identify any recommendations that are
your analysis rather than statements directly made in the document.

## 7. Conclusion
Summarize the overall meaning and important takeaways.

## 8. Sources
List source filenames and page numbers wherever available.

IMPORTANT RULES:
- Use only the supplied document content for factual claims.
- Never invent facts, statistics, names or references.
- Clearly state when information is unavailable.
- Use professional language and clear headings.
- Include page references for important claims where possible.
- Return the report in Markdown format.
"""

    response = llm.invoke(prompt)
    report = response_to_text(response)

    if not report.strip():
        raise ValueError("The AI returned an empty report.")

    return report

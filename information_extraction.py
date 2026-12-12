import json
import re

from rag_pipeline import (
    llm,
    retrieve_documents,
    format_documents_with_sources,
    response_to_text
)


def _parse_json_response(response_text):
    """Convert the AI response into a Python dictionary."""
    cleaned = response_text.strip()

    # Remove Markdown code fences if the model includes them.
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Find the JSON object in the response.
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("The AI did not return valid JSON.")

    return json.loads(cleaned[start:end + 1])


def extract_information(vectorstore, document_name="Uploaded Document"):
    """
    Extract important information from a document.

    Returns:
        {
            "document_name": str,
            "extracted_information": [
                {
                    "category": str,
                    "field": str,
                    "value": str,
                    "evidence": str,
                    "source": str,
                    "page": str
                }
            ]
        }
    """

    queries = [
        "Names of people, organizations, companies and locations",
        "Important dates, deadlines, years and timelines",
        "Financial information, prices, amounts, percentages and quantities",
        "Key facts, findings, statistics and important figures",
        "Requirements, responsibilities, rules, conditions and obligations",
        "Important decisions, objectives, conclusions and recommendations"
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
        raise ValueError("No document content was found for extraction.")

    context = format_documents_with_sources(all_docs[:20])

    prompt = f"""
You are DocuMind AI, an accurate document information extraction assistant.

Analyze the supplied document content and extract useful information.

DOCUMENT NAME:
{document_name}

DOCUMENT CONTENT:
{context}

Extract information such as:
- People and organization names
- Dates and deadlines
- Financial amounts and percentages
- Important facts and statistics
- Requirements and responsibilities
- Objectives and decisions
- Key findings and conclusions

RULES:
1. Use only information explicitly supported by the supplied content.
2. Do not invent or guess missing information.
3. Include a short supporting evidence quotation or explanation.
4. Include the source filename and page number when available.
5. If a detail is not present, do not include it.
6. Return valid JSON only. Do not include Markdown or explanations outside JSON.

Use exactly this JSON structure:

{{
  "extracted_information": [
    {{
      "category": "Dates",
      "field": "Submission Deadline",
      "value": "15 March 2026",
      "evidence": "The document states that submissions must be received by 15 March 2026.",
      "source": "example.pdf",
      "page": "2"
    }}
  ]
}}
"""

    response = llm.invoke(prompt)
    response_text = response_to_text(response)
    result = _parse_json_response(response_text)

    extracted_items = result.get("extracted_information", [])

    if not isinstance(extracted_items, list):
        raise ValueError("The AI returned an unexpected extraction format.")

    cleaned_items = []

    for item in extracted_items:
        if not isinstance(item, dict):
            continue

        cleaned_items.append({
            "category": str(item.get("category", "General")),
            "field": str(item.get("field", "Information")),
            "value": str(item.get("value", "")),
            "evidence": str(item.get("evidence", "")),
            "source": str(item.get("source", document_name)),
            "page": str(item.get("page", "Not specified"))
        })

    return {
        "document_name": document_name,
        "extracted_information": cleaned_items
    }

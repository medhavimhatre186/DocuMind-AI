
import pandas as pd


def get_document_analytics(documents):
    """
    Calculate analytics from uploaded document records.
    """

    if not documents:
        return None

    df = pd.DataFrame(documents)

    # Convert file size from bytes to MB
    df["file_size_mb"] = (
        df["file_size"].fillna(0) / (1024 * 1024)
    )

    analytics = {
        "total_documents": len(df),
        "total_pages": int(df["page_count"].fillna(0).sum()),
        "total_words": int(df["word_count"].fillna(0).sum()),
        "total_characters": int(
            df["character_count"].fillna(0).sum()
        ),
        "total_storage_mb": round(
            df["file_size_mb"].sum(), 2
        ),
        "average_pages": round(
            df["page_count"].fillna(0).mean(), 1
        ),
        "dataframe": df
    }

    return analytics

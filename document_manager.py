
import uuid
import shutil
from pathlib import Path

from pdf_processor import process_pdf
from rag_pipeline import create_vector_store
from database import add_document, get_all_documents, get_document, delete_document_record


BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
VECTOR_DIR = BASE_DIR / "vectorstore"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DIR.mkdir(parents=True, exist_ok=True)


def add_uploaded_document(uploaded_file):

    document_id = str(uuid.uuid4())

    original_name = Path(uploaded_file.name).name

    pdf_path = UPLOAD_DIR / f"{document_id}.pdf"
    vector_path = VECTOR_DIR / document_id

    try:

        # Save uploaded PDF permanently
        file_bytes = uploaded_file.getvalue()
        pdf_path.write_bytes(file_bytes)

        # Extract PDF content
        chunks = process_pdf(str(pdf_path))

        if not chunks:
            raise ValueError("No readable text found in this PDF.")

        # Add metadata
        for chunk in chunks:
            chunk.metadata["source"] = original_name
            chunk.metadata["document_id"] = document_id

        # Calculate document statistics
        full_text = "\n".join(
            chunk.page_content for chunk in chunks
        )

        page_numbers = {
            chunk.metadata.get("page", 0)
            for chunk in chunks
        }

        # Create individual FAISS database
        vectorstore = create_vector_store(chunks)

        vectorstore.save_local(str(vector_path))

        # Save document information in SQLite
        document = {
            "id": document_id,
            "filename": original_name,
            "file_path": str(pdf_path),
            "vector_path": str(vector_path),
            "page_count": len(page_numbers),
            "word_count": len(full_text.split()),
            "character_count": len(full_text),
            "file_size": len(file_bytes)
        }

        add_document(document)

        return document

    except Exception:

        if pdf_path.exists():
            pdf_path.unlink()

        if vector_path.exists():
            shutil.rmtree(vector_path)

        raise


def get_documents():
    return get_all_documents()


def load_document(document_id):

    document = get_document(document_id)

    if not document:
        raise ValueError("Document not found.")

    from rag_pipeline import embeddings
    from langchain_community.vectorstores import FAISS

    return FAISS.load_local(
        document["vector_path"],
        embeddings,
        allow_dangerous_deserialization=True
    )


def delete_document(document_id):

    document = get_document(document_id)

    if not document:
        return False

    pdf_path = Path(document["file_path"])
    vector_path = Path(document["vector_path"])

    if pdf_path.exists():
        pdf_path.unlink()

    if vector_path.exists():
        shutil.rmtree(vector_path)

    delete_document_record(document_id)

    return True


import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime

from database import (
    initialize_database,
    create_conversation,
    get_all_conversations,
    save_message,
    get_conversation_messages,
    delete_conversation
)

from document_manager import (
    add_uploaded_document,
    get_documents,
    load_document,
    delete_document
)

from rag_pipeline import ask_question, summarize_document
from document_comparison import compare_documents
from information_extraction import extract_information
from report_generator import generate_report


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

initialize_database()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "selected_document_ids": [],
    "active_conversation_id": None,
    "current_summary": "",
    "current_report": "",
    "current_extraction": None,
    "chat_messages": [],
    "last_error": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_document_name(document):
    return document.get("filename", "Unnamed Document")


def get_document_id(document):
    return str(document.get("id"))


def get_selected_documents():
    documents = get_documents()
    selected_ids = st.session_state.selected_document_ids

    return [
        doc for doc in documents
        if get_document_id(doc) in selected_ids
    ]


def load_selected_vectorstores():
    selected_documents = get_selected_documents()
    vectorstores = []

    for document in selected_documents:
        vectorstore = load_document(get_document_id(document))

        if vectorstore is not None:
            vectorstores.append(vectorstore)

    return vectorstores


def load_one_vectorstore(document_id):
    return load_document(str(document_id))


def show_error(error):
    st.error(f"Something went wrong: {error}")


def get_page_number(page):
    try:
        return int(page) + 1
    except (TypeError, ValueError):
        return page


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("📚 DocuMind AI")
st.sidebar.caption("Intelligent AI Document Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "📊 Dashboard",
        "📤 Upload Documents",
        "📁 Manage Documents",
        "💬 Chat with Documents",
        "📝 Document Summary",
        "🔍 Compare Documents",
        "✨ Information Extraction",
        "📑 AI Report Generator",
        "⬇️ Downloads"
    ]
)

st.sidebar.divider()

documents = get_documents()

st.sidebar.metric("Total Documents", len(documents))

if documents:
    st.sidebar.caption("Select documents to use in the chatbot.")

    selected_ids = st.sidebar.multiselect(
        "Choose documents",
        options=[get_document_id(doc) for doc in documents],
        default=[
            doc_id
            for doc_id in st.session_state.selected_document_ids
            if doc_id in [get_document_id(doc) for doc in documents]
        ],
        format_func=lambda doc_id: next(
            (
                get_document_name(doc)
                for doc in documents
                if get_document_id(doc) == doc_id
            ),
            str(doc_id)
        )
    )

    st.session_state.selected_document_ids = selected_ids


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "📊 Dashboard":

    st.title("📊 DocuMind AI Dashboard")
    st.write("Your intelligent document analysis workspace.")

    documents = get_documents()

    total_documents = len(documents)

    total_pages = sum(
        int(doc.get("page_count") or 0)
        for doc in documents
    )

    total_words = sum(
        int(doc.get("word_count") or 0)
        for doc in documents
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Documents", total_documents)
    col2.metric("Total Pages", total_pages)
    col3.metric("Total Words", f"{total_words:,}")

    st.divider()

    # Recent Documents

    st.subheader("Recent Documents")

    if documents:

        dashboard_data = []

        for doc in documents:
            dashboard_data.append({
                "Document": get_document_name(doc),
                "Pages": doc.get("page_count", 0),
                "Words": doc.get("word_count", 0),
                "File Size (bytes)": doc.get("file_size", 0),
                "Uploaded": doc.get("created_at", "")
            })

        analytics_df = pd.DataFrame(dashboard_data)

        st.dataframe(
            analytics_df,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # DOCUMENT ANALYTICS
        # --------------------------------------------------

        st.divider()
        st.subheader("📈 Document Analytics")

        chart_col1, chart_col2 = st.columns(2)

        # Words per Document

        with chart_col1:

            st.subheader("Words per Document")

            words_chart = px.bar(
                analytics_df,
                x="Document",
                y="Words",
                title="Word Count by Document",
                color="Document"
            )

            words_chart.update_layout(
                showlegend=False,
                xaxis_title="Document",
                yaxis_title="Number of Words"
            )

            st.plotly_chart(
                words_chart,
                use_container_width=True
            )

        # Pages per Document

        with chart_col2:

            st.subheader("Pages per Document")

            pages_chart = px.pie(
                analytics_df,
                names="Document",
                values="Pages",
                title="Page Distribution"
            )

            st.plotly_chart(
                pages_chart,
                use_container_width=True
            )

        # File Size Comparison

        st.subheader("📊 File Size Comparison")

        size_chart = px.bar(
            analytics_df,
            x="Document",
            y="File Size (bytes)",
            title="PDF File Sizes",
            color="Document"
        )

        size_chart.update_layout(
            showlegend=False,
            xaxis_title="Document",
            yaxis_title="File Size (bytes)"
        )

        st.plotly_chart(
            size_chart,
            use_container_width=True
        )

    else:

        st.info("No documents uploaded yet. Upload a PDF to get started.")

    # Available AI Features

    st.divider()

    st.subheader("Available AI Features")

    feature_cols = st.columns(4)

    feature_cols[0].info("💬 Chat with your PDFs")
    feature_cols[1].info("🔍 Compare documents")
    feature_cols[2].info("✨ Extract key information")
    feature_cols[3].info("📑 Generate AI reports")


# --------------------------------------------------
# UPLOAD DOCUMENTS
# --------------------------------------------------

elif page == "📤 Upload Documents":

    st.title("📤 Upload Documents")

    st.write(
        "Upload one or more PDF documents to analyze them with DocuMind AI."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Upload Documents", type="primary"):

        if not uploaded_files:

            st.warning("Please select at least one PDF file.")

        else:

            progress = st.progress(0)
            successful = 0

            for index, uploaded_file in enumerate(uploaded_files):

                try:

                    add_uploaded_document(uploaded_file)
                    successful += 1

                    st.success(
                        f"Uploaded successfully: {uploaded_file.name}"
                    )

                except Exception as error:

                    st.error(
                        f"Could not upload {uploaded_file.name}: {error}"
                    )

                progress.progress((index + 1) / len(uploaded_files))

            if successful:

                st.success(
                    f"{successful} document(s) uploaded successfully."
                )

                st.rerun()


# --------------------------------------------------
# MANAGE DOCUMENTS
# --------------------------------------------------

elif page == "📁 Manage Documents":

    st.title("📁 Manage Documents")

    documents = get_documents()

    if not documents:

        st.info("No documents available. Upload a PDF first.")

    else:

        for document in documents:

            doc_id = get_document_id(document)
            filename = get_document_name(document)

            with st.expander(f"📄 {filename}"):

                col1, col2 = st.columns(2)

                col1.write(
                    f"**Pages:** {document.get('page_count', 0)}"
                )

                col1.write(
                    f"**Words:** {document.get('word_count', 0)}"
                )

                col1.write(
                    f"**Characters:** {document.get('character_count', 0)}"
                )

                col2.write(
                    f"**File size:** {document.get('file_size', 0)} bytes"
                )

                col2.write(
                    f"**Uploaded:** {document.get('created_at', '')}"
                )

                if st.button(
                    f"Delete {filename}",
                    key=f"delete_{doc_id}",
                    type="secondary"
                ):

                    try:

                        delete_document(doc_id)

                        if doc_id in st.session_state.selected_document_ids:
                            st.session_state.selected_document_ids.remove(doc_id)

                        st.success("Document deleted.")
                        st.rerun()

                    except Exception as error:

                        show_error(error)


# --------------------------------------------------
# CHAT WITH DOCUMENTS
# --------------------------------------------------

elif page == "💬 Chat with Documents":

    st.title("💬 Chat with Your Documents")

    selected_documents = get_selected_documents()

    if not selected_documents:

        st.warning(
            "Select at least one document from the sidebar before chatting."
        )

    else:

        st.caption(
            "Selected: " + ", ".join(
                get_document_name(doc) for doc in selected_documents
            )
        )

        try:

            vectorstores = load_selected_vectorstores()

            if not vectorstores:

                st.error("Could not load the selected document indexes.")

            else:

                conversations = get_all_conversations()

                conversation_options = {
                    str(conversation.get("id")):
                    conversation.get("title", "Untitled Conversation")
                    for conversation in conversations
                }

                conversation_ids = list(conversation_options.keys())

                selected_conversation = st.selectbox(
                    "Chat history",
                    options=["New conversation"] + conversation_ids,
                    format_func=lambda item: (
                        "New conversation"
                        if item == "New conversation"
                        else conversation_options.get(item, "Conversation")
                    )
                )

                # Load selected conversation

                if selected_conversation == "New conversation":

                    if st.session_state.active_conversation_id is not None:

                        st.session_state.active_conversation_id = None
                        st.session_state.chat_messages = []

                else:

                    try:

                        conversation_id = int(selected_conversation)

                        if (
                            st.session_state.active_conversation_id
                            != conversation_id
                        ):

                            st.session_state.active_conversation_id = conversation_id

                            saved_messages = get_conversation_messages(
                                conversation_id
                            )

                            st.session_state.chat_messages = []

                            for message in saved_messages:

                                st.session_state.chat_messages.append({
                                    "role": message.get("role", "user"),
                                    "content": message.get("content", "")
                                })

                    except (ValueError, TypeError) as error:

                        st.warning(f"Could not load this conversation: {error}")

                # Start New Chat

                if st.button("➕ Start New Chat"):

                    st.session_state.active_conversation_id = None
                    st.session_state.chat_messages = []

                    st.rerun()

                st.divider()

                # Display Chat History

                for message in st.session_state.chat_messages:

                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

                # Chat Input

                user_question = st.chat_input(
                    "Ask a question about your documents..."
                )

                if user_question:

                    if st.session_state.active_conversation_id is None:

                        conversation_id = create_conversation(
                            user_question[:60]
                        )

                        st.session_state.active_conversation_id = conversation_id

                    conversation_id = st.session_state.active_conversation_id

                    st.session_state.chat_messages.append({
                        "role": "user",
                        "content": user_question
                    })

                    save_message(
                        conversation_id,
                        "user",
                        user_question
                    )

                    with st.chat_message("user"):
                        st.markdown(user_question)

                    chat_history = []

                    previous_messages = st.session_state.chat_messages[:-1]

                    for index in range(0, len(previous_messages) - 1, 2):

                        first = previous_messages[index]
                        second = previous_messages[index + 1]

                        if (
                            first["role"] == "user"
                            and second["role"] == "assistant"
                        ):

                            chat_history.append((
                                first["content"],
                                second["content"]
                            ))

                    with st.chat_message("assistant"):

                        with st.spinner("Analyzing your documents..."):

                            try:

                                answer, source_docs = ask_question(
                                    vectorstores,
                                    user_question,
                                    chat_history
                                )

                                st.markdown(answer)

                                st.markdown("**Sources used**")

                                if source_docs:

                                    source_rows = []

                                    for doc in source_docs:

                                        source_rows.append({
                                            "Source": doc.metadata.get(
                                                "source", "Unknown"
                                            ),
                                            "Page": get_page_number(
                                                doc.metadata.get("page", 0)
                                            )
                                        })

                                    source_df = pd.DataFrame(
                                        source_rows
                                    ).drop_duplicates()

                                    st.dataframe(
                                        source_df,
                                        use_container_width=True,
                                        hide_index=True
                                    )

                                else:

                                    st.caption(
                                        "No source documents were returned."
                                    )

                                st.session_state.chat_messages.append({
                                    "role": "assistant",
                                    "content": answer
                                })

                                save_message(
                                    conversation_id,
                                    "assistant",
                                    answer
                                )

                            except Exception as error:

                                show_error(error)

                # Conversation Management

                st.divider()

                st.subheader("Conversation Management")

                if conversations:

                    conversation_to_delete = st.selectbox(
                        "Select a conversation to delete",
                        options=conversation_ids,
                        format_func=lambda item: conversation_options.get(
                            item, "Conversation"
                        ),
                        key="delete_conversation_select"
                    )

                    if st.button("Delete Selected Conversation"):

                        try:

                            delete_conversation(
                                int(conversation_to_delete)
                            )

                            st.session_state.active_conversation_id = None
                            st.session_state.chat_messages = []

                            st.success("Conversation deleted.")
                            st.rerun()

                        except Exception as error:

                            show_error(error)

        except Exception as error:

            show_error(error)


# --------------------------------------------------
# DOCUMENT SUMMARY
# --------------------------------------------------

elif page == "📝 Document Summary":

    st.title("📝 AI Document Summary")

    documents = get_documents()

    if not documents:

        st.info("Upload a PDF document first.")

    else:

        document_choices = {
            str(get_document_id(doc)): get_document_name(doc)
            for doc in documents
        }

        selected_id = st.selectbox(
            "Choose a document",
            options=list(document_choices.keys()),
            format_func=lambda item: document_choices[item]
        )

        if st.button("Generate Summary", type="primary"):

            try:

                with st.spinner("Generating document summary..."):

                    vectorstore = load_one_vectorstore(selected_id)

                    summary = summarize_document(vectorstore)

                    st.session_state.current_summary = summary

                st.success("Summary generated successfully.")

            except Exception as error:

                show_error(error)

        if st.session_state.current_summary:

            st.subheader("Generated Summary")

            st.markdown(st.session_state.current_summary)

            st.download_button(
                "⬇️ Download Summary",
                data=st.session_state.current_summary,
                file_name="DocuMind_AI_Summary.txt",
                mime="text/plain"
            )


# --------------------------------------------------
# DOCUMENT COMPARISON
# --------------------------------------------------

elif page == "🔍 Compare Documents":

    st.title("🔍 AI Document Comparison")

    documents = get_documents()

    if len(documents) < 2:

        st.info("Upload at least two PDF documents to compare them.")

    else:

        document_choices = {
            str(get_document_id(doc)): get_document_name(doc)
            for doc in documents
        }

        col1, col2 = st.columns(2)

        with col1:

            first_id = st.selectbox(
                "Select First Document",
                options=list(document_choices.keys()),
                format_func=lambda item: document_choices[item],
                key="comparison_first"
            )

        with col2:

            second_options = [
                item
                for item in document_choices.keys()
                if item != first_id
            ]

            second_id = st.selectbox(
                "Select Second Document",
                options=second_options,
                format_func=lambda item: document_choices[item],
                key="comparison_second"
            )

        if st.button("Compare Documents", type="primary"):

            try:

                with st.spinner("AI is comparing both documents..."):

                    first_vectorstore = load_one_vectorstore(first_id)
                    second_vectorstore = load_one_vectorstore(second_id)

                    comparison = compare_documents(
                        first_vectorstore,
                        second_vectorstore,
                        document_choices[first_id],
                        document_choices[second_id]
                    )

                    st.session_state.current_report = comparison

                st.success("Document comparison completed.")

            except Exception as error:

                show_error(error)

        if st.session_state.current_report:

            st.subheader("Comparison Report")

            st.markdown(st.session_state.current_report)

            st.download_button(
                "⬇️ Download Comparison Report",
                data=st.session_state.current_report,
                file_name="DocuMind_Comparison_Report.md",
                mime="text/markdown"
            )


# --------------------------------------------------
# INFORMATION EXTRACTION
# --------------------------------------------------

elif page == "✨ Information Extraction":

    st.title("✨ Smart Information Extraction")

    documents = get_documents()

    if not documents:

        st.info("Upload a PDF document first.")

    else:

        document_choices = {
            str(get_document_id(doc)): get_document_name(doc)
            for doc in documents
        }

        selected_id = st.selectbox(
            "Choose a document",
            options=list(document_choices.keys()),
            format_func=lambda item: document_choices[item],
            key="extraction_document"
        )

        if st.button("Extract Information", type="primary"):

            try:

                with st.spinner("Extracting important information..."):

                    vectorstore = load_one_vectorstore(selected_id)

                    extraction = extract_information(
                        vectorstore,
                        document_choices[selected_id]
                    )

                    st.session_state.current_extraction = extraction

                st.success("Information extraction completed.")

            except Exception as error:

                show_error(error)

        extraction = st.session_state.current_extraction

        if extraction:

            st.subheader("Extracted Information")

            items = extraction.get("extracted_information", [])

            if items:

                extraction_df = pd.DataFrame(items)

                st.dataframe(
                    extraction_df,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = extraction_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Extracted Information (CSV)",
                    data=csv_data,
                    file_name="DocuMind_Extracted_Information.csv",
                    mime="text/csv"
                )

            else:

                st.info("No extractable information was found.")


# --------------------------------------------------
# AI REPORT GENERATOR
# --------------------------------------------------

elif page == "📑 AI Report Generator":

    st.title("📑 AI Report Generator")

    documents = get_documents()

    if not documents:

        st.info("Upload a PDF document first.")

    else:

        document_choices = {
            str(get_document_id(doc)): get_document_name(doc)
            for doc in documents
        }

        selected_id = st.selectbox(
            "Choose a document",
            options=list(document_choices.keys()),
            format_func=lambda item: document_choices[item],
            key="report_document"
        )

        report_type = st.selectbox(
            "Choose Report Type",
            [
                "Comprehensive Report",
                "Executive Report",
                "Research Report",
                "Business Analysis Report",
                "Technical Report"
            ]
        )

        if st.button("Generate AI Report", type="primary"):

            try:

                with st.spinner("Generating your professional report..."):

                    vectorstore = load_one_vectorstore(selected_id)

                    report = generate_report(
                        vectorstore,
                        document_choices[selected_id],
                        report_type
                    )

                    st.session_state.current_report = report

                st.success("AI report generated successfully.")

            except Exception as error:

                show_error(error)

        if st.session_state.current_report:

            st.subheader("Generated Report")

            st.markdown(st.session_state.current_report)

            st.download_button(
                "⬇️ Download AI Report",
                data=st.session_state.current_report,
                file_name="DocuMind_AI_Report.md",
                mime="text/markdown"
            )


# --------------------------------------------------
# DOWNLOADS
# --------------------------------------------------

elif page == "⬇️ Downloads":

    st.title("⬇️ Downloads")

    st.write("Download the results generated during your current session.")

    if st.session_state.current_summary:

        st.download_button(
            "Download Latest Summary",
            data=st.session_state.current_summary,
            file_name="DocuMind_Summary.txt",
            mime="text/plain"
        )

    if st.session_state.current_report:

        st.download_button(
            "Download Latest Report",
            data=st.session_state.current_report,
            file_name="DocuMind_Report.md",
            mime="text/markdown"
        )

    if st.session_state.current_extraction:

        items = st.session_state.current_extraction.get(
            "extracted_information", []
        )

        if items:

            extraction_df = pd.DataFrame(items)

            st.download_button(
                "Download Latest Extracted Information",
                data=extraction_df.to_csv(index=False).encode("utf-8"),
                file_name="DocuMind_Extraction.csv",
                mime="text/csv"
            )

    if not any([
        st.session_state.current_summary,
        st.session_state.current_report,
        st.session_state.current_extraction
    ]):

        st.info(
            "No generated results are available yet. "
            "Generate a summary, report or extraction first."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("DocuMind AI | Intelligent Document Analysis")

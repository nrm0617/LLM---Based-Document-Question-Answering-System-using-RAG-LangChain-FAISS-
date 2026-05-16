import re
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Streamlit title
st.title("RAG Document Question Answering System")

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF File",
    type="pdf"
)

if uploaded_file is not None:

    # Save uploaded file
    with open(uploaded_file.name, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF Uploaded Successfully!")

    # Load PDF
    loader = PyPDFLoader(uploaded_file.name)

    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50
    )

    docs = text_splitter.split_documents(documents)

    # Clean chunks
    cleaned_docs = []

    for doc in docs:

        text = doc.page_content.strip()

        # Remove URLs
        text = re.sub(r'http\S+', '', text)

        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)

        # Keep meaningful chunks
        if len(text) > 80:

            doc.page_content = text

            cleaned_docs.append(doc)

    st.write(f"Total Clean Chunks Created: {len(cleaned_docs)}")

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS vector database
    vectorstore = FAISS.from_documents(
        cleaned_docs,
        embeddings
    )

    # User question
    query = st.text_input(
        "Ask a Question from PDF"
    )

    if query:

        # Retrieve top chunks
        relevant_docs = vectorstore.similarity_search(
            query,
            k=3
        )

        # Combine retrieved chunks
        combined_answer = "\n\n".join([
            doc.page_content
            for doc in relevant_docs
        ])

        # Show answer
        st.subheader("Retrieved Relevant Context")

        st.write(combined_answer)
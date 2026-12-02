
from pathlib import Path
import hashlib
import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "chroma_db"

COLLECTION = "university_knowledge"

DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.mkdir(parents=True, exist_ok=True)


# ==========================================
# INITIALIZE EMBEDDING MODEL
# ==========================================

def get_vectorstore():

    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )


# ==========================================
# PDF INGESTION
# ==========================================

def ingest_pdf(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    filename = Path(uploaded_file.name).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()

    # Check for duplicate documents
    existing = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1
    )

    if existing["ids"]:
        return f"Already indexed: {filename}"

    try:

        # Save PDF
        pdf_path.write_bytes(pdf_bytes)

        # Load PDF
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()

        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No extractable text found in PDF.")

        # Attach metadata
        for chunk in chunks:
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = filename
            chunk.metadata["source"] = saved_name

        # Generate unique IDs
        chunk_ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        # Store in ChromaDB
        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

        return (
            f"Successfully indexed {filename} "
            f"({len(chunks)} chunks)"
        )

    except Exception:

        partial = vectorstore.get(
            where={"file_hash": file_hash}
        )

        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])

        pdf_path.unlink(missing_ok=True)

        raise


# ==========================================
# LIST PDF DOCUMENTS
# ==========================================

def list_documents():

    return sorted(
        DATA_DIR.glob("*.pdf")
    )


# ==========================================
# LOCAL EXECUTION
# ==========================================

if __name__ == "__main__":

    class LocalPDF:

        def __init__(self, path):

            self.name = path.name
            self._bytes = path.read_bytes()

        def getvalue(self):

            return self._bytes

    pdf_files = [
        path for path in list_documents()
        if not re.match(r"^[a-f0-9]{12}_", path.name)
    ]

    if not pdf_files:

        print("No PDF files found in data folder.")

    else:

        print(f"Found {len(pdf_files)} PDF file(s).")

        for pdf_path in pdf_files:

            print(f"\nProcessing: {pdf_path.name}")

            try:

                result = ingest_pdf(
                    LocalPDF(pdf_path)
                )

                print(result)

            except Exception as error:

                print(f"Error: {error}")

        print("\nIngestion process completed.")

"""Local PDF extraction. Keep the upload index owned by one Streamlit session."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from . import ROOT

SAMPLE = ROOT / "output" / "pdf" / "budget_speech.pdf"
PAPERS = ROOT / "RAG Document Q&A" / "research_papers"


def read_pdf(name, data):
    pages = []
    for number, page in enumerate(PdfReader(BytesIO(data)).pages, 1):
        content = (page.extract_text() or "").strip()
        if content:
            pages.append(Document(page_content=content, metadata={"source": name, "page": number}))
    if not pages:
        raise ValueError(f"{name} has no extractable text. Use a text PDF or run OCR first.")
    return pages


def load_papers(folder=PAPERS):
    paths = sorted(Path(folder).glob("*.pdf"))
    if not paths:
        raise ValueError("No PDF files found in the research_papers folder.")
    return [page for path in paths for page in read_pdf(path.name, path.read_bytes())]


def chunks(pages):
    return RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)


def upload_index(state, files, get_embeddings):
    # A content digest detects replacements even when filenames are unchanged.
    uploads = {sha256(f.getvalue()).hexdigest(): f for f in files}
    signature = tuple(sorted((key, f.name) for key, f in uploads.items()))
    if signature != state.get("signature"):
        state.pop("vectors", None)
        state.pop("signature", None)
        state["histories"] = {}
        if uploads:
            pages = [page for f in uploads.values() for page in read_pdf(f.name, f.getvalue())]
            parts = chunks(pages)
            store = InMemoryVectorStore(get_embeddings())
            store.add_documents(parts, ids=[str(i) for i in range(len(parts))])
            state["vectors"] = store
        state["signature"] = signature
    return state.get("vectors")

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def load_pdf(path: Path):
    if not Path(path).exists():
        raise FileNotFoundError("The troubleshooting guide PDF was not found.")

    documents = PyPDFLoader(str(path)).load()
    if not documents:
        raise ValueError("The PDF contains no extractable text.")

    for document in documents:
        document.metadata["source"] = Path(path).name
        page = document.metadata.get("page")
        document.metadata["page"] = page + 1 if isinstance(page, int) else page
    return documents

from src.retriever import chunk_key


def test_chunk_key_is_metadata_specific():
    class Document:
        page_content = "text"
        metadata = {"source": "guide.pdf", "page": 3}
    key = chunk_key(Document())
    assert key == ("guide.pdf", 3, "text")

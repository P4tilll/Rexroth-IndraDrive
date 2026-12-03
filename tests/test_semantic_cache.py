from src.semantic_cache import SemanticCache


class FakeEmbeddings:
    def embed_query(self, text):
        if "pressure" in text.lower():
            return [1.0, 0.0]
        return [0.0, 1.0]


def test_semantic_cache_configuration(tmp_path, monkeypatch):
    import src.semantic_cache as module
    monkeypatch.setattr(module, "CACHE_DB", tmp_path / "cache.db")
    cache = SemanticCache(FakeEmbeddings(), threshold=0.99)
    entry_id = cache.add("hydraulic pressure fault", "Use the pressure checklist", "FACTUAL")
    result = cache.lookup("hydraulic pressure fault")
    assert entry_id > 0
    assert result["hit"] is True

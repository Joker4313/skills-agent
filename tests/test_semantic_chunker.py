from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import fitz
import pytest
import requests
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import semantic_chunker as sc


WORKSPACE_TMP_DIR = Path(".pytest_tmp")
WORKSPACE_TMP_DIR.mkdir(exist_ok=True)


class FakeResponse:
    def __init__(self, payload: dict, error: Exception | None = None) -> None:
        self._payload = payload
        self._error = error

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def json(self) -> dict:
        return self._payload


class FakeVector:
    def __init__(self, values: tuple[float, ...]) -> None:
        self.values = values

    def __matmul__(self, other: "FakeVector") -> float:
        return sum(left * right for left, right in zip(self.values, other.values))


class FakeEmbeddingModel:
    def __init__(self, vectors_by_text: dict[str, tuple[float, ...]]) -> None:
        self._vectors_by_text = vectors_by_text

    def encode(
        self,
        paragraphs: list[str],
        normalize_embeddings: bool = True,
    ) -> list[FakeVector]:
        assert normalize_embeddings is True
        return [
            FakeVector(self._vectors_by_text[paragraph]) for paragraph in paragraphs
        ]


def test_split_by_markdown_headings_splits_sections() -> None:
    text = "### Intro\nfirst\n### Method\nsecond"

    sections = sc.split_by_markdown_headings(text)

    assert sections == ["### Intro\nfirst", "### Method\nsecond"]


def test_merge_small_chunks_merges_short_tail_into_previous_chunk() -> None:
    chunks = ["alpha beta", "x", "y"]

    merged = sc.merge_small_chunks(chunks, min_chunk_length=5)

    assert merged == ["alpha beta\n\nx\n\ny"]


def test_request_semantic_chunks_returns_service_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_post(url: str, json: dict, timeout: float) -> FakeResponse:
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse({"chunks": ["chunk-a", "chunk-b"]})

    monkeypatch.setattr(sc.requests, "post", fake_post)

    chunks = sc.request_semantic_chunks("sample text", group_size=3, timeout=1.5)

    assert chunks == ["chunk-a", "chunk-b"]
    assert captured == {
        "url": sc.SEMANTIC_CHUNKS_API_URL,
        "json": {"text": "sample text", "group_size": 3},
        "timeout": 1.5,
    }


def test_request_semantic_chunks_falls_back_to_original_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, json: dict, timeout: float) -> FakeResponse:
        raise requests.RequestException("service unavailable")

    monkeypatch.setattr(sc.requests, "post", fake_post)

    chunks = sc.request_semantic_chunks("fallback text", group_size=2)

    assert chunks == ["fallback text"]


def test_ensure_embedding_model_path_downloads_to_models_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory(dir=WORKSPACE_TMP_DIR) as tmp_dir:
        models_dir = Path(tmp_dir) / "models"
        captured: dict[str, str] = {}

        def fake_snapshot_download(model_id: str, cache_dir: str) -> str:
            captured["model_id"] = model_id
            captured["cache_dir"] = cache_dir
            return str(models_dir / "AI-ModelScope" / "m3e-small")

        monkeypatch.setattr(sc, "MODELS_DIR", models_dir)
        monkeypatch.setattr(sc, "snapshot_download", fake_snapshot_download)

        model_path = sc.ensure_embedding_model_path()

        assert model_path == models_dir / "AI-ModelScope" / "m3e-small"
        assert models_dir.exists()
        assert captured == {
            "model_id": sc.EMBEDDING_MODEL_ID,
            "cache_dir": str(models_dir),
        }


def test_ensure_embedding_model_path_uses_local_files_without_redownloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory(dir=WORKSPACE_TMP_DIR) as tmp_dir:
        models_dir = Path(tmp_dir) / "models"
        local_model_dir = models_dir / "AI-ModelScope" / "m3e-small"
        local_model_dir.mkdir(parents=True)
        (local_model_dir / "config.json").write_text("{}", encoding="utf-8")

        monkeypatch.setattr(sc, "MODELS_DIR", models_dir)
        monkeypatch.setattr(
            sc,
            "snapshot_download",
            lambda *args, **kwargs: pytest.fail(
                "snapshot_download should not be called"
            ),
        )

        model_path = sc.ensure_embedding_model_path()

        assert model_path == local_model_dir


def test_get_embedding_model_loads_sentence_transformer_from_local_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory(dir=WORKSPACE_TMP_DIR) as tmp_dir:
        captured: dict[str, str] = {}
        model_path = Path(tmp_dir) / "models" / "AI-ModelScope" / "m3e-small"

        class FakeSentenceTransformer:
            def __init__(self, path: str, device: str) -> None:
                captured["path"] = path
                captured["device"] = device

        sc.get_embedding_model.cache_clear()
        monkeypatch.setattr(sc, "ensure_embedding_model_path", lambda: model_path)
        monkeypatch.setattr(sc, "SentenceTransformer", FakeSentenceTransformer)

        model = sc.get_embedding_model()

        assert isinstance(model, FakeSentenceTransformer)
        assert captured["path"] == str(model_path)
        assert captured["device"] in {"cpu", "cuda"}
        sc.get_embedding_model.cache_clear()


def test_semantic_chunk_paragraphs_keeps_original_order() -> None:
    paragraphs = ["p1", "p2", "p3", "p4"]
    embedding_model = FakeEmbeddingModel(
        {
            "p1": (1.0, 0.0),
            "p2": (1.0, 0.0),
            "p3": (0.0, 1.0),
            "p4": (0.0, 1.0),
        }
    )

    chunks = sc.semantic_chunk_paragraphs(
        paragraphs=paragraphs,
        group_size=2,
        embedding_model=embedding_model,
        min_chunk_length=1,
    )

    assert chunks == ["p1\n\np2", "p3\n\np4"]


def test_create_semantic_chunks_returns_raw_text_for_short_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called() -> None:
        raise AssertionError("embedding model should not be loaded for short text")

    monkeypatch.setattr(sc, "get_embedding_model", fail_if_called)
    request = sc.SemanticChunksRequest(text="short text", group_size=2)

    response = sc.create_semantic_chunks(request)

    assert response.chunks == ["short text"]


def test_create_semantic_chunks_prefers_markdown_headings() -> None:
    original_config = sc.CONFIG
    sc.CONFIG = sc.ChunkerConfig(min_text_length=1)
    request = sc.SemanticChunksRequest(
        text="### Intro\nfirst\n### Method\nsecond",
        group_size=2,
    )

    try:
        response = sc.create_semantic_chunks(request)
    finally:
        sc.CONFIG = original_config

    assert response.chunks == ["### Intro\nfirst", "### Method\nsecond"]


def test_create_semantic_chunks_uses_semantic_splitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_config = sc.CONFIG
    sc.CONFIG = sc.ChunkerConfig(min_text_length=1, min_chunk_length=1)
    text = "p1\n\np2\n\np3\n\np4"
    embedding_model = FakeEmbeddingModel(
        {
            "p1": (1.0, 0.0),
            "p2": (1.0, 0.0),
            "p3": (0.0, 1.0),
            "p4": (0.0, 1.0),
        }
    )
    monkeypatch.setattr(sc, "get_embedding_model", lambda: embedding_model)
    request = sc.SemanticChunksRequest(text=text, group_size=2)

    try:
        response = sc.create_semantic_chunks(request)
    finally:
        sc.CONFIG = original_config

    assert response.chunks == ["p1\n\np2", "p3\n\np4"]


def test_chunk_documents_preserves_parent_child_relationships(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = Document(
        page_content="source text", metadata={"source": "demo", "page": 1}
    )

    class FakeSplitter:
        def create_documents(
            self,
            texts: list[str],
            metadatas: list[dict[str, object]],
        ) -> list[Document]:
            text = texts[0]
            metadata = metadatas[0]
            if text == "parent chunk":
                return [
                    Document(page_content=text, metadata=metadata),
                    Document(page_content="child chunk", metadata=metadata),
                ]
            return [Document(page_content=text, metadata=metadata)]

    monkeypatch.setattr(sc, "DEFAULT_TEXT_SPLITTER", FakeSplitter())
    monkeypatch.setattr(
        sc,
        "request_semantic_chunks",
        lambda text, group_size, timeout: ["parent chunk", "second parent"],
    )

    chunked_documents = sc.chunk_documents(
        [document],
        config=sc.ChunkerConfig(max_parent_chunk_length=1000),
    )

    assert [doc.page_content for doc in chunked_documents] == [
        "parent chunk",
        "second parent",
        "child chunk",
    ]
    assert (
        chunked_documents[2].metadata["parent_id"]
        == chunked_documents[0].metadata["unique_id"]
    )


def test_load_pdf_documents_filters_pages_and_clips_footer() -> None:
    with tempfile.TemporaryDirectory(dir=WORKSPACE_TMP_DIR) as tmp_dir:
        pdf_path = Path(tmp_dir) / "sample.pdf"
        pdf = fitz.open()
        for page_number in range(3):
            page = pdf.new_page()
            page.insert_text((72, 72), f"Page {page_number + 1} body")
            page.insert_text((72, page.rect.height - 10), "footer text")
        pdf.save(pdf_path)
        pdf.close()

        documents = sc.load_pdf_documents(
            str(pdf_path),
            config=sc.ChunkerConfig(
                first_content_page_index=0,
                last_content_page_index=1,
                bottom_clip_height=40,
            ),
        )

        assert len(documents) == 2
        assert documents[0].metadata["page"] == 1
        assert documents[1].metadata["page"] == 2
        assert "Page 1 body" in documents[0].page_content
        assert "footer text" not in documents[0].page_content


def test_local_m3e_small_model_directory_structure_is_complete() -> None:
    model_path = sc.MODELS_DIR / "AI-ModelScope" / "m3e-small"
    if not model_path.exists():
        pytest.skip("Local ModelScope embedding model has not been downloaded")

    required_files = [
        "config.json",
        "modules.json",
        "pytorch_model.bin",
        "tokenizer.json",
        "1_Pooling/config.json",
    ]

    for relative_path in required_files:
        assert (model_path / relative_path).is_file()


def test_local_m3e_small_model_can_encode_text() -> None:
    model_path = sc.MODELS_DIR / "AI-ModelScope" / "m3e-small"
    if not model_path.exists():
        pytest.skip("Local ModelScope embedding model has not been downloaded")

    sc.get_embedding_model.cache_clear()
    model = sc.get_embedding_model()
    embeddings = model.encode(["测试文本"], normalize_embeddings=True)

    assert len(embeddings) == 1
    assert len(embeddings[0]) > 0
    sc.get_embedding_model.cache_clear()

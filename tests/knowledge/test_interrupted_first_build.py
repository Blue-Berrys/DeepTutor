"""Adding files to a KB whose first LlamaIndex build was interrupted (#3915)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deeptutor.knowledge.add_documents import DocumentAdder
from deeptutor.knowledge.indexing_run import IndexingCancelled, IndexingRun, load_run
from deeptutor.knowledge.manager import KnowledgeBaseManager
from deeptutor.services.rag.index_probe import has_ready_provider_index
from deeptutor.services.rag.index_versioning import EmbeddingSignature


@pytest.fixture
def interrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A KB with ``first.txt`` checkpointed and ``second.txt`` still missing."""
    pytest.importorskip("llama_index.core")
    from llama_index.core import Settings
    from llama_index.core.embeddings import MockEmbedding

    from deeptutor.services.rag import embedding_binding, service
    from deeptutor.services.rag.pipelines.llamaindex import storage
    from deeptutor.services.rag.pipelines.llamaindex.pipeline import LlamaIndexPipeline

    base = tmp_path / "kbs"
    raw = base / "kb" / "raw"
    raw.mkdir(parents=True)
    for name in ("first", "second"):
        (raw / f"{name}.txt").write_text(f"The {name} source.", encoding="utf-8")

    signature = EmbeddingSignature("test", "resume", 4, "https://embedding.test", "")

    async def verified() -> None:
        return None

    def make_pipeline(**_kwargs):
        pipeline = LlamaIndexPipeline(str(base), signature_provider=lambda: signature)
        monkeypatch.setattr(pipeline, "_configure_settings", lambda: None)
        monkeypatch.setattr(pipeline, "_verify_embedding_connectivity", verified)
        return pipeline

    monkeypatch.setattr(Settings, "_embed_model", MockEmbedding(embed_dim=4))
    monkeypatch.setattr(storage.retrievers, "persist_bm25_retriever", lambda *_a, **_k: False)
    monkeypatch.setattr(service, "get_pipeline", make_pipeline)
    monkeypatch.setattr(embedding_binding, "uses_bound_embedding", lambda _entry: False)

    embedded: list[str] = []
    to_nodes = storage.ingestion.documents_to_nodes

    def track(documents, **kwargs):
        embedded.extend(Path(doc.metadata["file_path"]).name for doc in documents)
        return to_nodes(documents, **kwargs)

    monkeypatch.setattr(storage.ingestion, "documents_to_nodes", track)
    write_snapshot = storage._write_embedding_snapshot

    async def interrupt(error: BaseException) -> None:
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise error
            return write_snapshot(*args, **kwargs)

        monkeypatch.setattr(storage, "_write_embedding_snapshot", fail_second)
        files = [str(raw / "first.txt"), str(raw / "second.txt")]
        with pytest.raises(type(error)):
            async with IndexingRun(raw.parent, files, provider="llamaindex"):
                await make_pipeline().initialize("kb", files)
        monkeypatch.setattr(storage, "_write_embedding_snapshot", write_snapshot)
        embedded.clear()

    return base, interrupt, embedded


def _adder(base: Path) -> DocumentAdder:
    return DocumentAdder(kb_name="kb", base_dir=str(base), rag_provider="llamaindex")


def _new_file(tmp_path: Path) -> str:
    path = tmp_path / "third.txt"
    path.write_text("The third source.", encoding="utf-8")
    return str(path)


@pytest.mark.asyncio
async def test_adding_a_file_finishes_the_build_and_reuses_the_checkpoint(interrupted, tmp_path):
    base, interrupt, embedded = interrupted
    await interrupt(OSError("power loss"))

    adder = _adder(base)
    result = await adder.process_new_documents(adder.add_documents([_new_file(tmp_path)]))

    assert sorted(embedded) == ["second.txt", "third.txt"]
    assert not result.has_failures
    assert {path.name for path in result.processed_files} == {
        "first.txt",
        "second.txt",
        "third.txt",
    }
    assert set(adder.get_ingested_hashes()) == {"first.txt", "second.txt", "third.txt"}
    assert has_ready_provider_index(base / "kb", "llamaindex")
    assert _adder(base).resumes_first_build is False


@pytest.mark.asyncio
async def test_changed_source_is_not_silently_embedded_again(interrupted, tmp_path):
    base, interrupt, embedded = interrupted
    await interrupt(OSError("power loss"))
    candidate = load_run(base / "kb")["candidate_storage"]
    (base / "kb" / "raw" / "first.txt").write_text("edited", encoding="utf-8")

    adder = _adder(base)
    with pytest.raises(ValueError, match="reindex required"):
        await adder.process_new_documents(adder.add_documents([_new_file(tmp_path)]))

    assert embedded == []
    assert (Path(candidate) / ".embedding-checkpoint.json").is_file()
    # One automatic attempt only; the next add asks for an explicit rebuild.
    with pytest.raises(ValueError, match="reindex required"):
        _adder(base)


@pytest.mark.asyncio
async def test_cancelled_build_is_not_resumed_automatically(interrupted):
    base, interrupt, _ = interrupted
    await interrupt(IndexingCancelled("stop"))

    assert load_run(base / "kb")["state"] == "cancelled"
    with pytest.raises(ValueError, match="reindex required"):
        _adder(base)


@pytest.mark.parametrize("task_id, status", [("dead", "error"), ("queued", "processing")])
def test_live_status_of_a_dead_worker_is_reported_as_interrupted(tmp_path, task_id, status):
    kb_dir = tmp_path / "kb"
    (kb_dir / "raw").mkdir(parents=True)
    with IndexingRun(kb_dir, [], task_id="dead", provider="llamaindex") as run:
        run.finish("failed")
    journal = load_run(kb_dir)
    journal.update(state="running", process_started_at=-1)
    (kb_dir / ".indexing-run.json").write_text(json.dumps(journal), encoding="utf-8")

    manager = KnowledgeBaseManager(base_dir=str(tmp_path))
    manager.update_kb_status(
        "kb", "processing", progress={"stage": "processing_documents", "task_id": task_id}
    )

    info = manager.get_info("kb")
    assert info["status"] == status
    assert info["progress"]["stage"] == ("error" if status == "error" else "processing_documents")

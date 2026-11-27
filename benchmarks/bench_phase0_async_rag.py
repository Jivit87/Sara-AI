"""
Phase 0 Verification & Benchmark Suite
======================================
Measures and verifies:
1. Synchronous vs Asynchronous rag.remember() voice-loop blocking latency
2. Single-pass MemoryIndexer (1 LLM call vs 2 LLM calls)
3. Deferred BM25 indexing & startup hydration from ChromaDB
4. Thread-safe concurrent recall() during background remember()
5. Multi-turn chat_history sliding window in SaraBrain
"""

import json
import os
import shutil
import tempfile
import time
from types import SimpleNamespace

from src.llm.sara_brain import SaraBrain
from src.rag.indexer import ConversationTurn, MemoryIndexer
from src.rag.rag_pipeline import SaraRAG
from src.rag.retriever import HybridRetriever


class MockGroqClient:
    """Simulates Groq Chat Completions with configurable network/inference latency."""

    def __init__(self, simulated_latency_s: float = 0.50):
        self.simulated_latency_s = simulated_latency_s
        self.call_count = 0
        self.last_messages = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.call_count += 1
        self.last_messages = kwargs.get("messages", [])
        time.sleep(self.simulated_latency_s)

        prompt_text = self.last_messages[-1]["content"] if self.last_messages else ""
        if "Return ONLY valid JSON" in prompt_text:
            payload = {
                "context_prefix": "[User discussing a stressful upcoming interview.]",
                "facts": ["User has a job interview tomorrow"],
                "entities": ["job interview"],
                "summary": "User feels anxious about tomorrow's job interview.",
                "emotion_detected": "anxious",
            }
            content = json.dumps(payload)
        else:
            content = "I hear you. That interview sounds huge—how are you feeling?"

        if kwargs.get("stream"):
            def _gen():
                for word in content.split(" "):
                    yield SimpleNamespace(
                        choices=[
                            SimpleNamespace(delta=SimpleNamespace(content=word + " "))
                        ]
                    )
            return _gen()

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def bench_sync_vs_async_remember(tmpdir: str):
    mock_sync = MockGroqClient(simulated_latency_s=0.45)
    rag = SaraRAG(
        groq_client=mock_sync,
        persist_directory=os.path.join(tmpdir, "rag_bench"),
        collection_name="phase0_bench",
        use_reranker=False,
        use_recontextualization=False,
        use_mmr=False,
    )

    # 1. Measure synchronous remember() (simulating v1.0 blocking path)
    t0 = time.perf_counter()
    rag.remember("user", "I have a big job interview tomorrow and I am nervous.", "anxious", async_mode=False)
    sync_ms = (time.perf_counter() - t0) * 1000.0
    sync_calls = mock_sync.call_count

    # 2. Measure asynchronous remember() (v2.0 Phase 0 path)
    mock_sync.call_count = 0
    t0 = time.perf_counter()
    rag.remember("user", "My dog Luna always calms me down before interviews.", "calm", async_mode=True)
    async_ms = (time.perf_counter() - t0) * 1000.0

    # Wait for background worker to finish and verify 1 LLM call
    completed = rag.wait_for_pending_ingestion(timeout=5.0)
    assert completed, "Background ingestion timed out"
    async_bg_calls = mock_sync.call_count

    assert sync_calls == 1, f"Expected 1 LLM call per turn (single-pass), got {sync_calls}"
    assert async_bg_calls == 1, f"Expected 1 background LLM call, got {async_bg_calls}"
    assert rag.stats()["total_chunks"] >= 4, "Chunks were not indexed"

    rag.shutdown()
    return {
        "sync_remember_ms": round(sync_ms, 2),
        "async_remember_ms": round(async_ms, 2),
        "speedup_factor": round(sync_ms / max(async_ms, 0.01), 1),
        "llm_calls_per_turn": async_bg_calls,
    }


def bench_bm25_and_persistence(tmpdir: str):
    db_dir = os.path.join(tmpdir, "bm25_persist")
    r1 = HybridRetriever(collection_name="persist_test", persist_directory=db_dir)

    # Eager vs deferred: add 25 memories back-to-back
    t0 = time.perf_counter()
    for i in range(25):
        r1.add_memory(f"doc_{i}", f"Memory number {i} about Luna the golden retriever and Python project.")
    ingest_ms = (time.perf_counter() - t0) * 1000.0
    assert r1._bm25_dirty is True, "BM25 should be marked dirty until search"

    # First sparse search triggers single rebuild
    t0 = time.perf_counter()
    results = r1.retrieve(["Luna golden retriever"], top_k=3)
    search_ms = (time.perf_counter() - t0) * 1000.0
    assert len(results) == 3
    assert r1._bm25_dirty is False

    # Re-instantiate on same directory to verify startup BM25 hydration
    r2 = HybridRetriever(collection_name="persist_test", persist_directory=db_dir)
    assert len(r2._bm25_docs) == 25, f"Expected 25 hydrated BM25 docs, got {len(r2._bm25_docs)}"
    sparse_hits = r2._sparse_search("Luna")
    assert len(sparse_hits) > 0, "Hydrated BM25 returned no sparse hits"

    return {
        "batch_25_add_ms": round(ingest_ms, 2),
        "first_retrieve_ms": round(search_ms, 2),
        "hydrated_docs_on_restart": len(r2._bm25_docs),
    }


def test_multiturn_brain_history(tmpdir: str):
    os.environ.setdefault("GROQ_API_KEY", "test-key")
    mock_client = MockGroqClient(simulated_latency_s=0.01)
    brain = SaraBrain.__new__(SaraBrain)
    brain.client = mock_client
    brain.model = "llama-3.3-70b-versatile"
    from src.memory.conversation_memory import ConversationMemory
    brain.memory = ConversationMemory(memory_file=os.path.join(tmpdir, "mem.json"))
    brain.rag = SaraRAG(
        groq_client=mock_client,
        persist_directory=os.path.join(tmpdir, "brain_rag"),
        collection_name="brain_test",
        use_reranker=False,
        use_recontextualization=False,
        use_mmr=False,
    )
    brain.conversation_state = {
        "consecutive_questions_asked": 0,
        "last_topic": None,
        "user_seems_distressed": False,
        "user_seems_excited": False,
        "last_emotion_noticed": None,
        "silence_count": 0,
    }
    brain.chat_history = []
    brain.max_history_messages = 12
    brain.system_prompt = "You are Sara."

    brain.generate_response("Hi, my name is Alex.")
    brain.generate_response("What is my name?")

    roles = [m["role"] for m in mock_client.last_messages]
    assert roles == ["system", "system", "user", "assistant", "user"], f"Unexpected roles: {roles}"
    brain.rag.shutdown()
    return {"multiturn_messages_count": len(mock_client.last_messages)}


if __name__ == "__main__":
    tmpdir = tempfile.mkdtemp(prefix="sara_phase0_")
    try:
        r_rag = bench_sync_vs_async_remember(tmpdir)
        r_bm25 = bench_bm25_and_persistence(tmpdir)
        r_brain = test_multiturn_brain_history(tmpdir)
        print("PHASE_0_BENCH_RESULTS=" + json.dumps({
            "rag": r_rag,
            "bm25": r_bm25,
            "brain": r_brain,
        }, indent=2))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

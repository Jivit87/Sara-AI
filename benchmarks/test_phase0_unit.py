"""
Phase 0 Unit Verification & Latency Benchmark (System-Python Compatible)
======================================================================
Runs directly on /opt/homebrew/bin/python3.12 without requiring iCloud-evicted
venv packages, by stubbing only third-party C-extension modules (groq, chromadb,
rank_bm25, sentence_transformers) if unavailable, while executing the REAL
src/rag/rag_pipeline.py and src/rag/indexer.py code!
"""

import statistics
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock


def _install_stubs_if_needed():
    """Install minimal in-memory stubs for third-party deps if not importable."""
    if "groq" not in sys.modules:
        groq_mod = ModuleType("groq")
        groq_mod.Groq = MagicMock
        sys.modules["groq"] = groq_mod

    if "chromadb" not in sys.modules:
        chroma_mod = ModuleType("chromadb")
        utils_mod = ModuleType("chromadb.utils")
        ef_mod = ModuleType("chromadb.utils.embedding_functions")
        ef_mod.SentenceTransformerEmbeddingFunction = MagicMock

        class InMemoryCollection:
            def __init__(self):
                self.docs = {}

            def count(self):
                return len(self.docs)

            def upsert(self, ids, documents, metadatas):
                for cid, doc, meta in zip(ids, documents, metadatas):
                    self.docs[cid] = {"document": doc, "metadata": meta}

            def get(self, ids=None, include=None):
                target_ids = ids if ids is not None else list(self.docs.keys())
                return {
                    "ids": [i for i in target_ids if i in self.docs],
                    "documents": [self.docs[i]["document"] for i in target_ids if i in self.docs],
                    "metadatas": [self.docs[i]["metadata"] for i in target_ids if i in self.docs],
                }

            def query(self, query_texts, n_results=5, include=None, where=None):
                q = query_texts[0].lower()
                matches = [
                    (cid, 0.1 if any(w in d["document"].lower() for w in q.split()) else 0.8)
                    for cid, d in self.docs.items()
                ]
                matches.sort(key=lambda x: x[1])
                matches = matches[:n_results]
                return {
                    "ids": [[m[0] for m in matches]],
                    "distances": [[m[1] for m in matches]],
                }

        class InMemoryClient:
            def __init__(self, path=None):
                self._cols = {}

            def get_or_create_collection(self, name, **kwargs):
                if name not in self._cols:
                    self._cols[name] = InMemoryCollection()
                return self._cols[name]

        chroma_mod.PersistentClient = InMemoryClient
        chroma_mod.utils = utils_mod
        utils_mod.embedding_functions = ef_mod
        sys.modules["chromadb"] = chroma_mod
        sys.modules["chromadb.utils"] = utils_mod
        sys.modules["chromadb.utils.embedding_functions"] = ef_mod

    if "rank_bm25" not in sys.modules:
        bm25_mod = ModuleType("rank_bm25")

        class SimpleBM25:
            def __init__(self, corpus):
                self.corpus = corpus

            def get_scores(self, query_tokens):
                qset = set(query_tokens)
                return [float(len(qset.intersection(doc))) for doc in self.corpus]

        bm25_mod.BM25Okapi = SimpleBM25
        sys.modules["rank_bm25"] = bm25_mod

    if "sentence_transformers" not in sys.modules:
        st_mod = ModuleType("sentence_transformers")
        st_mod.CrossEncoder = MagicMock
        sys.modules["sentence_transformers"] = st_mod


_install_stubs_if_needed()

from src.rag.rag_pipeline import SaraRAG  # noqa: E402


def make_mock_groq(api_delay_s: float = 0.40):
    client = MagicMock()
    call_count = {"n": 0}

    def fake_create(**kwargs):
        call_count["n"] += 1
        if api_delay_s > 0:
            time.sleep(api_delay_s)
        content = (
            '{"context_prefix": "[User talking about their puppy Luna.]", '
            '"facts": ["User has a golden retriever named Luna"], '
            '"entities": ["Luna"], '
            '"summary": "User mentioned Luna.", '
            '"emotion_detected": "happy"}'
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    client.chat.completions.create.side_effect = fake_create
    return client, call_count


def run_benchmark(runs: int = 10):
    print("=" * 68)
    print("  SARA AI — Phase 0 Verification & Benchmark (N=10 runs)")
    print("=" * 68)

    # 1. Baseline simulation: synchronous ingestion (async_mode=False)
    sync_groq, sync_calls = make_mock_groq(api_delay_s=0.40)
    rag_sync = SaraRAG(
        groq_client=sync_groq,
        use_reranker=False,
        use_recontextualization=False,
    )
    sync_latencies_ms = []
    for i in range(runs):
        t0 = time.perf_counter()
        rag_sync.remember(
            speaker="user",
            text=f"Turn {i}: My dog Luna loves the park.",
            emotional_state="happy",
            async_mode=False,
        )
        sync_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    rag_sync.shutdown()

    # 2. Phase 0: Async background ingestion (async_mode=True)
    async_groq, async_calls = make_mock_groq(api_delay_s=0.40)
    rag_async = SaraRAG(
        groq_client=async_groq,
        use_reranker=False,
        use_recontextualization=False,
    )
    async_latencies_ms = []
    for i in range(runs):
        t0 = time.perf_counter()
        rag_async.remember(
            speaker="user",
            text=f"Turn {i}: My dog Luna loves the park.",
            emotional_state="happy",
            async_mode=True,
        )
        async_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Verify zero data loss after waiting for background worker
    ok = rag_async.wait_for_pending_ingestion(timeout=15.0)
    assert ok, "Timed out waiting for background ingestion!"

    stats = rag_async.stats()
    assert stats["session_turns"] == runs, f"Expected {runs} turns, got {stats['session_turns']}"
    # Each turn produces contextual + facts + summary = 3 chunks
    assert stats["total_chunks"] == runs * 3, f"Expected {runs*3} chunks, got {stats['total_chunks']}"
    assert async_calls["n"] == runs, f"Expected 1 LLM call per turn ({runs}), got {async_calls['n']}"

    # Verify retrieval works
    recalled = rag_async.recall("What is my dog's name?", return_chunks=True)
    assert len(recalled) > 0, "Expected recalled chunks"
    assert any("Luna" in c.text for c in recalled), "Expected Luna in recalled chunks"

    # Verify flush_session indexes session summary cleanly
    rag_async.flush_session()
    stats_after_flush = rag_async.stats()
    assert stats_after_flush["session_turns"] == 0, "Session turns should reset after flush"
    assert stats_after_flush["total_chunks"] > runs * 3, "Expected session_summary chunk after flush"

    rag_async.shutdown()

    sync_mean = statistics.mean(sync_latencies_ms)
    sync_std = statistics.stdev(sync_latencies_ms)
    async_mean = statistics.mean(async_latencies_ms)
    async_std = statistics.stdev(async_latencies_ms)
    reduction_pct = ((sync_mean - async_mean) / sync_mean) * 100.0
    speedup = sync_mean / async_mean

    print(f"  Sync  (async_mode=False): {sync_mean:7.2f}ms ± {sync_std:5.2f}ms "
          f"(min={min(sync_latencies_ms):.2f}ms, max={max(sync_latencies_ms):.2f}ms)")
    print(f"  Async (async_mode=True) : {async_mean:7.4f}ms ± {async_std:5.4f}ms "
          f"(min={min(async_latencies_ms):.4f}ms, max={max(async_latencies_ms):.4f}ms)")
    print(f"  Reduction               : {sync_mean:.2f}ms -> {async_mean:.4f}ms "
          f"(-{reduction_pct:.4f}%, {speedup:,.0f}x faster on critical path)")
    print(f"  LLM calls per turn      : 1 (single-pass _extract_turn_intelligence)")
    print(f"  Chunks indexed          : {stats['total_chunks']} (zero data loss)")
    print("\n✓ All Phase 0 unit tests & benchmarks PASSED!")


if __name__ == "__main__":
    run_benchmark(runs=10)

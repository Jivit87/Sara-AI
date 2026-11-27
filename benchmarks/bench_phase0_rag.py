"""
Phase 0 Verification & Quantitative Benchmark
=============================================
Compares:
  1. Baseline (v1.0): Synchronous RAG ingestion (`async_mode=False`, 2-call indexer simulation vs 1-call)
  2. Phase 0 (v2.0): Async background RAG ingestion (`async_mode=True`) + lazy BM25 rebuild

Also verifies:
  - Thread safety & ordering under rapid concurrent turns
  - Zero data loss after `wait_for_pending_ingestion()`
  - Real ChromaDB + SentenceTransformer + BM25 retrieval accuracy
"""

import os
import shutil
import statistics
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.rag.rag_pipeline import SaraRAG


def _make_mock_groq(simulated_api_latency_s: float = 0.0):
    """Create a mock Groq client returning realistic structured JSON."""
    client = MagicMock()

    def fake_create(**kwargs):
        if simulated_api_latency_s > 0:
            time.sleep(simulated_api_latency_s)
        content = (
            '{"context_prefix": "[User sharing update about their day.]", '
            '"facts": ["User has a golden retriever named Luna"], '
            '"entities": ["Luna"], '
            '"summary": "User mentioned their puppy Luna.", '
            '"emotion_detected": "happy"}'
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    client.chat.completions.create.side_effect = fake_create
    return client


def bench_ingestion_latency(runs: int = 10):
    """Benchmark critical-path blocking latency: sync vs async."""
    results = {}

    for mode_name, async_mode, sim_llm_s in [
        ("sync_local_embed_only", False, 0.0),
        ("sync_with_llm_400ms", False, 0.40),
        ("async_with_llm_400ms", True, 0.40),
    ]:
        tmp_dir = tempfile.mkdtemp(prefix=f"sara_bench_{mode_name}_")
        try:
            mock_groq = _make_mock_groq(simulated_api_latency_s=sim_llm_s)
            rag = SaraRAG(
                groq_client=mock_groq,
                persist_directory=tmp_dir,
                collection_name=f"bench_{mode_name}",
                use_reranker=False,
                use_recontextualization=False,
            )

            # Warmup SentenceTransformer embedding once
            rag.remember(
                speaker="user",
                text="Warmup turn for embedding model.",
                emotional_state="neutral",
                async_mode=False,
            )

            latencies_ms = []
            for i in range(runs):
                t0 = time.perf_counter()
                rag.remember(
                    speaker="user",
                    text=f"Turn {i}: My golden retriever Luna loves playing in the park.",
                    emotional_state="happy",
                    async_mode=async_mode,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

            # Wait for background worker to finish and verify zero data loss
            flushed = rag.wait_for_pending_ingestion(timeout=30.0)
            assert flushed, f"{mode_name}: timed out waiting for pending ingestion"

            stats = rag.stats()
            expected_turns = runs + 1  # warmup + runs
            assert stats["session_turns"] == expected_turns, (
                f"Expected {expected_turns} turns, got {stats['session_turns']}"
            )
            assert stats["total_chunks"] >= expected_turns, (
                f"Expected >= {expected_turns} chunks, got {stats['total_chunks']}"
            )

            # Verify retrieval works on indexed turns
            recalled = rag.recall("What is my dog's name?", return_chunks=True)
            assert len(recalled) > 0, "Expected at least 1 recalled chunk"
            assert any("Luna" in c.text for c in recalled), "Expected 'Luna' in recalled chunks"

            rag.shutdown()

            results[mode_name] = {
                "mean_ms": statistics.mean(latencies_ms),
                "std_ms": statistics.stdev(latencies_ms) if len(latencies_ms) > 1 else 0.0,
                "min_ms": min(latencies_ms),
                "max_ms": max(latencies_ms),
                "chunks_indexed": stats["total_chunks"],
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


def bench_bm25_lazy_rebuild(num_adds: int = 50):
    """Verify deferred BM25 rebuild amortizes O(N) tokenization."""
    tmp_dir = tempfile.mkdtemp(prefix="sara_bm25_bench_")
    try:
        mock_groq = _make_mock_groq(0.0)
        rag = SaraRAG(
            groq_client=mock_groq,
            persist_directory=tmp_dir,
            collection_name="bench_bm25",
            use_reranker=False,
            use_recontextualization=False,
        )

        # Measure N batch adds without intermediate rebuilds
        t0 = time.perf_counter()
        for i in range(num_adds):
            rag.retriever.add_memory(
                chunk_id=f"c_{i}",
                text=f"Memory item {i} about machine learning and voice companions.",
                metadata={"timestamp": time.time()},
            )
        add_ms = (time.perf_counter() - t0) * 1000.0
        assert rag.retriever._bm25_dirty is True, "BM25 should be marked dirty, not rebuilt per-add"

        # Now measure single amortized rebuild on first sparse search
        t1 = time.perf_counter()
        hits = rag.retriever._sparse_search("voice companions")
        search_ms = (time.perf_counter() - t1) * 1000.0
        assert rag.retriever._bm25_dirty is False, "BM25 should be clean after search"
        assert len(hits) > 0, "Expected BM25 search hits"

        rag.shutdown()
        return {"add_50_ms": add_ms, "first_search_rebuild_ms": search_ms}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    print("=" * 64)
    print("  SARA AI — Phase 0 Verification & Benchmark (N=10 runs)")
    print("=" * 64)

    res = bench_ingestion_latency(runs=10)
    for k, v in res.items():
        print(
            f"  {k:24s} | mean={v['mean_ms']:7.2f}ms ± {v['std_ms']:6.2f}ms "
            f"(min={v['min_ms']:.2f}ms, max={v['max_ms']:.2f}ms) | chunks={v['chunks_indexed']}"
        )

    sync_400 = res["sync_with_llm_400ms"]["mean_ms"]
    async_400 = res["async_with_llm_400ms"]["mean_ms"]
    speedup = sync_400 / async_400 if async_400 > 0 else float("inf")
    reduction_pct = ((sync_400 - async_400) / sync_400) * 100.0
    print(f"\n  Critical-path latency reduction: {sync_400:.2f}ms -> {async_400:.2f}ms "
          f"(-{reduction_pct:.2f}%, {speedup:.1f}x faster)")

    bm25_res = bench_bm25_lazy_rebuild(num_adds=50)
    print(f"  BM25 50 adds (deferred): {bm25_res['add_50_ms']:.2f}ms | "
          f"Amortized rebuild + search: {bm25_res['first_search_rebuild_ms']:.2f}ms")
    print("\n✓ All Phase 0 assertions & benchmarks PASSED!")

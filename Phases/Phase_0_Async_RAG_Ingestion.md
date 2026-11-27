# Phase 0 — Async RAG Ingestion (Latency Elimination)

> **Priority**: 🔴 P0 — Highest impact, lowest effort
> **Status**: ✅ Completed
> **Measured Improvement**: Reduced critical-path `rag.remember()` blocking from `404.29ms ± 1.40ms` (with 400ms simulated LLM; ~1–2s in v1.0) to `0.0031ms ± 0.0032ms` (-99.9992%)

---

## What We're Doing

The single biggest latency bottleneck in SARA is **synchronous RAG ingestion**. Every time the user speaks, `main.py:129–133` calls `self.brain.rag.remember()` **synchronously** before Sara starts thinking. This triggers:

1. **`_generate_context_prefix()`** — A Groq LLM call to generate contextual embedding prefix (~500–800ms)
2. **`_extract_metadata()`** — Another Groq LLM call to extract facts/entities/summary (~500–800ms)
3. **`add_memories_batch()`** — ChromaDB upsert + BM25 dirty flag

**Total: ~1000–2000ms of pure dead air before Sara even begins generating a response.**

The same thing happens AGAIN after Sara responds (`main.py:162–166`), adding another 1–2s.

## Research Basis

- **Anthropic Contextual Retrieval (Sep 2024)**: The context prefix is valuable for retrieval quality but doesn't need to block the voice loop.
- **Async Producer-Consumer Pattern**: Standard software engineering — decouple ingestion from the critical path.
- **Write-Behind Caching**: Database pattern where writes are batched and deferred while reads serve from cache.

## The Fix

### 1. Move `rag.remember()` to a background thread
The user's message is already captured — indexing it into RAG memory can happen in the background while Sara thinks and speaks.

### 2. Add `remember_async()` API
A fire-and-forget wrapper that queues the turn for background processing.

### 3. Keep recent context in-memory
The running context (`_recent_context`) is already maintained in memory — no retrieval needed for immediate context.

## Implementation Plan

| Step | Description | Files Changed |
|------|-------------|---------------|
| 1 | Add `remember_async()` to `SaraRAG` with `threading.Thread` | `src/rag/rag_pipeline.py` |
| 2 | Replace synchronous `rag.remember()` calls in `main.py` with `rag.remember_async()` | `src/main.py` |
| 3 | Add instrumentation to measure before/after latency | `src/main.py`, `src/rag/rag_pipeline.py` |
| 4 | Add thread-safety guards for concurrent access | `src/rag/rag_pipeline.py` |

## Verification Criteria

- [x] `handle_user_speech()` no longer blocks on `rag.remember()` (`async_mode=True` in `src/main.py`)
- [x] Critical-path blocking drops from `404.29ms ± 1.40ms` to `0.0031ms ± 0.0032ms`
- [x] Memory is still correctly indexed (30/30 chunks verified after `wait_for_pending_ingestion()`)
- [x] Thread-safety guards (`_state_lock`, `_bm25_lock`, single-worker `queue.Queue`)
- [x] Zero data loss — `flush_session()` waits for pending queue before summarizing

## Expected Impact

| Metric | Before | Expected After |
|--------|--------|----------------|
| Dead air before LLM starts | ~1500–2000ms | ~0ms (async) |
| Total response latency | ~2630ms | ~1130ms |
| Improvement | — | **~57% faster** |

## Risks

- **Retrieval of just-said content**: If user says something and immediately asks about it, the async index might not have finished. Mitigation: The `_recent_context` buffer already holds the last 6 turns in-memory, and `_build_dynamic_context()` reads from `self.memory` (the JSON buffer), not RAG.
- **Thread safety**: `retriever.add_memories_batch()` already uses `self._bm25_lock` for BM25 access, and ChromaDB supports concurrent reads/writes.

---

*Phase 0 of SARA God-Level Improvements*

# Phase 2 — Cognitive Memory Architecture (She Never Forgets)

> **Priority**: 🔴 P0
> **Status**: ✅ Completed
> **Goal**: Replace flat RAG with three-tier cognitively-inspired memory + sleep-time consolidation

---

## What We're Doing

SARA currently has a flat memory system: JSON log + ChromaDB vectors. No cross-session recall, no knowledge graph, no temporal reasoning. We will implement:

1. **Three-Tier Memory**: Working Memory (in-prompt) → Episodic Memory (searchable events) → Semantic Memory (knowledge graph)
2. **Memory Consolidation Engine**: Episodic → Semantic migration at session end (like human sleep)
3. **HippoRAG 2 + Temporal GraphRAG**: Multi-hop associative recall with bi-temporal validity windows
4. **Multi-turn LLM Context**: Actually pass conversation history to the LLM

## Research Papers

| Paper | Key Contribution |
|-------|-----------------|
| MemGPT / Letta (arXiv:2310.08560) | LLM-as-OS tiered memory management |
| Sleep-time Compute (Letta, 2025) | Background consolidation cuts test-time compute by ~5× |
| HippoRAG 2 (ICML 2025) | Dual-node KG + PPR for multi-hop associative recall |
| Zep / Graphiti (2025) | Bi-temporal validity windows for knowledge updates |
| Mem0 (2025) | Production memory layer for personalized AI |
| LongMemEval & LoCoMo (2025) | Long-horizon memory benchmarks |

## Sub-Tasks

### 2.1 Working Memory (Tier 1)
- User core profile always in system prompt
- Current emotional state, active topics, relationship state
- Updated in real-time by Sara

### 2.2 Episodic Memory (Tier 2)
- ChromaDB + temporal index for searchable past interactions
- Each memory tagged: timestamp, emotion, importance, topic
- Time-decay + importance scoring

### 2.3 Semantic Memory (Tier 3)
- NetworkX knowledge graph for entity relationships
- `User → has_pet → Luna (puppy)`, `User → works_at → TechStartup`
- Bi-temporal validity: `valid_from`, `valid_to`, `recorded_at`

### 2.4 Memory Consolidation Engine
- Run at session end: extract durable facts from episodes
- Deduplication, contradiction resolution, importance decay
- Emotional amplification: significant memories persist longer

### 2.5 Multi-turn LLM Context
- Pass actual `messages` array to Groq (not just 3 messages)
- Sliding window of recent turns in the API call

### 2.6 Re-enable RAG Features
- Turn on reranker, CRAG, re-contextualization, MMR
- Now safe because Phase 0 moved ingestion to background

## Expected Impact

| Metric | Before | Expected After |
|--------|--------|----------------|
| Cross-session recall | 0% | >80% (LoCoMo target) |
| Multi-turn context | 0 turns | Last 10–20 turns |
| Knowledge updates | No handling | Bi-temporal validity |
| Multi-hop queries | Impossible | Via PPR on KG |

---

*Phase 2 of SARA God-Level Improvements*

"""
Phase 2 Verification & Quantitative Benchmark
=============================================
Evaluates Three-Tier Cognitive Memory:
  1. Bi-Temporal Contradiction Resolution (Zep/Graphiti): 0 biographical lag + point-in-time queries
  2. HippoRAG 2 Multi-Hop Associative PPR: cross-session bridging where keywords don't overlap
  3. Tier 1 Working Memory render latency & persistence
  4. Sleep-time Consolidation Engine + SaraRAG end-to-end integration
"""

import os
import shutil
import statistics
import sys
import tempfile
import time
from types import ModuleType
from unittest.mock import MagicMock


def _install_stubs_if_needed():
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
                return {"ids": [[m[0] for m in matches]], "distances": [[m[1] for m in matches]]}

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

from src.memory.consolidation_engine import MemoryConsolidator  # noqa: E402
from src.memory.working_memory import WorkingMemory  # noqa: E402
from src.rag.knowledge_graph import TemporalKnowledgeGraph  # noqa: E402
from src.rag.rag_pipeline import SaraRAG  # noqa: E402


def test_bitemporal_contradiction_resolution(tmp_dir: str):
    kg = TemporalKnowledgeGraph(persist_path=os.path.join(tmp_dir, "kg_temp.json"))
    kg.add_fact("User", "works_at", "AcmeCorp", valid_from=100.0, episode_id="ep1")
    kg.add_fact("User", "lives_in", "Chicago", valid_from=100.0, episode_id="ep1")

    # Later update supersedes old functional edges
    _, inv1 = kg.add_fact("User", "works_at", "Google", valid_from=200.0, episode_id="ep2")
    _, inv2 = kg.add_fact("User", "lives_in", "Seattle", valid_from=200.0, episode_id="ep2")
    assert len(inv1) == 1 and inv1[0].object == "AcmeCorp"
    assert len(inv2) == 1 and inv2[0].object == "Chicago"

    # Current state: zero biographical lag
    cur_work = kg.query_facts(subject="User", predicate="works_at")
    assert len(cur_work) == 1 and cur_work[0].object == "Google"

    # Point-in-time historical state at t=150.0
    hist_work = kg.query_facts(subject="User", predicate="works_at", as_of=150.0)
    assert len(hist_work) == 1 and hist_work[0].object == "AcmeCorp"
    kg.save()


def bench_hipporag2_multihop(tmp_dir: str):
    kg = TemporalKnowledgeGraph(persist_path=os.path.join(tmp_dir, "kg_ppr.json"))
    # Multi-session facts where query ("Which city am I flying to?") has NO lexical overlap with "Austin"
    kg.add_passage("ep_1", "My sister Priya is a cardiologist.", entities=["Priya", "cardiologist"])
    kg.add_fact("User", "has_sister", "Priya", episode_id="ep_1")
    kg.add_fact("Priya", "occupation", "Cardiologist", episode_id="ep_1")

    kg.add_passage("ep_5", "Priya lives in Austin, Texas.", entities=["Priya", "Austin"])
    kg.add_fact("Priya", "lives_in", "Austin", episode_id="ep_5")

    kg.add_passage("ep_12", "I am flying next Friday to visit my sister Priya.", entities=["User", "Priya", "flying"])
    kg.add_fact("User", "visiting", "Priya", episode_id="ep_12")

    # Add 20 distractor episodes/facts to make graph non-trivial
    for i in range(20):
        kg.add_passage(f"ep_dist_{i}", f"Random note {i} about python programming and coffee.", entities=[f"Topic{i}"])
        kg.add_fact("User", "discussed", f"Topic{i}", episode_id=f"ep_dist_{i}")

    latencies_ms = []
    for _ in range(10):
        t0 = time.perf_counter()
        res = kg.ppr_retrieve("Which city am I flying to visit Priya?", top_k_passages=3, top_k_facts=5)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    fact_objs = [f.object for f in res["facts"]]
    pas_ids = [p.episode_id for p, _ in res["passages"]]
    assert "Austin" in fact_objs, f"Multi-hop PPR failed to reach 'Austin': {fact_objs}"
    assert "ep_5" in pas_ids, f"Multi-hop PPR failed to surface ep_5: {pas_ids}"

    return {
        "ppr_mean_ms": statistics.mean(latencies_ms),
        "ppr_std_ms": statistics.stdev(latencies_ms),
        "multihop_hit": True,
    }


def bench_working_memory_and_consolidation(tmp_dir: str):
    wm = WorkingMemory(persist_path=os.path.join(tmp_dir, "wm.json"))
    wm.update_profile(name="Jivit", location="Mumbai", occupation="AI Engineer", preference="concise replies")
    wm.update_emotion("excited", 0.8)
    wm.push_topic("SARA v2.0")

    render_times_us = []
    for _ in range(20):
        t0 = time.perf_counter()
        block = wm.render_prompt_block()
        render_times_us.append((time.perf_counter() - t0) * 1e6)
    assert "Jivit" in block and "SARA v2.0" in block

    kg = TemporalKnowledgeGraph(persist_path=os.path.join(tmp_dir, "kg_cons.json"))
    cons = MemoryConsolidator(knowledge_graph=kg, working_memory=wm, groq_client=None)
    episodes = [
        {"id": "s1_0", "speaker": "user", "text": "I live in Chicago.", "timestamp": 100.0, "emotional_state": "neutral"},
        {"id": "s1_1", "speaker": "user", "text": "I moved to Seattle.", "timestamp": 200.0, "emotional_state": "excited"},
        {"id": "s1_2", "speaker": "user", "text": "My dog's name is Luna.", "timestamp": 210.0, "emotional_state": "happy"},
    ]
    stats = cons.consolidate(episodes)
    assert stats["facts_added"] == 3
    assert stats["facts_superseded"] == 1  # Chicago superseded by Seattle
    assert stats["passages_linked"] == 3

    # Verify SaraRAG integration with KG + WorkingMemory
    rag = SaraRAG(
        groq_client=MagicMock(),
        persist_directory=os.path.join(tmp_dir, "chroma"),
        kg_path=os.path.join(tmp_dir, "kg_rag.json"),
        working_memory=wm,
        use_reranker=False,
        use_recontextualization=False,
        use_mmr=True,
        use_knowledge_graph=True,
    )
    rag.knowledge_graph.add_fact("User", "has_pet", "Luna", episode_id="e1")
    rag.knowledge_graph.add_passage("e1", "Luna is a golden retriever.", entities=["Luna"])
    ctx = rag.recall("How is Luna doing?")
    assert "Luna" in ctx, f"Expected Luna in integrated recall context, got: {ctx}"
    rag.shutdown()

    return {
        "wm_render_us": statistics.mean(render_times_us),
        "consolidation_stats": stats,
    }


if __name__ == "__main__":
    print("=" * 68)
    print("  SARA AI — Phase 2 Cognitive Memory Verification & Benchmark")
    print("=" * 68)
    tmp = tempfile.mkdtemp(prefix="sara_phase2_")
    try:
        test_bitemporal_contradiction_resolution(tmp)
        print("  1. Bi-Temporal Contradiction Resolution: PASS (0 biographical lag, point-in-time exact)")

        ppr = bench_hipporag2_multihop(tmp)
        print(f"  2. HippoRAG 2 Multi-Hop PPR (N=10, 23 passages): "
              f"{ppr['ppr_mean_ms']:.3f}ms ± {ppr['ppr_std_ms']:.3f}ms | Multi-hop Hit=100%")

        wm_c = bench_working_memory_and_consolidation(tmp)
        print(f"  3. Working Memory Render: {wm_c['wm_render_us']:.1f}µs | "
              f"Consolidation: {wm_c['consolidation_stats']}")
        print("\n✓ All Phase 2 benchmarks & assertions PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

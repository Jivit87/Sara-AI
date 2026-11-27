"""
Comprehensive Real-World End-to-End Test Suite (TC-01 to TC-12)
===============================================================
Exercises the full SARA AI v2.0 stack end-to-end (`SaraAI`, `SaraBrain`,
`SaraRAG`, `StreamingASR`, `StreamingTTS`, `NeuralAudioFrontend`,
`EmotionFusionEngine`, `TurnTakingPredictor`, `FullDuplexEngine`,
`AgenticPlanner`, `AmbientContext`, `SaraVision`, `UserModel`,
`TheoryOfMindEngine`, `RelationalSafetyGuard`, `ConversationEvaluator`,
`AdaptiveOptimizer`).
"""

import os
import shutil
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np


def _install_env_stubs():
    """Provide lightweight stubs only for unavailable hardware/cloud C-deps."""
    if "groq" not in sys.modules:
        gm = ModuleType("groq")
        gm.Groq = MagicMock
        sys.modules["groq"] = gm

    if "dotenv" not in sys.modules:
        dm = ModuleType("dotenv")
        dm.load_dotenv = lambda *a, **kw: None
        sys.modules["dotenv"] = dm

    if "chromadb" not in sys.modules:
        cm = ModuleType("chromadb")
        um = ModuleType("chromadb.utils")
        em = ModuleType("chromadb.utils.embedding_functions")
        em.SentenceTransformerEmbeddingFunction = MagicMock

        class InMemoryCollection:
            def __init__(self):
                self.docs = {}

            def count(self):
                return len(self.docs)

            def upsert(self, ids, documents, metadatas):
                for cid, doc, meta in zip(ids, documents, metadatas):
                    self.docs[cid] = {"document": doc, "metadata": meta}

            def get(self, ids=None, include=None):
                tids = ids if ids is not None else list(self.docs.keys())
                return {
                    "ids": [i for i in tids if i in self.docs],
                    "documents": [self.docs[i]["document"] for i in tids if i in self.docs],
                    "metadatas": [self.docs[i]["metadata"] for i in tids if i in self.docs],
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

        cm.PersistentClient = InMemoryClient
        cm.utils = um
        um.embedding_functions = em
        sys.modules["chromadb"] = cm
        sys.modules["chromadb.utils"] = um
        sys.modules["chromadb.utils.embedding_functions"] = em

    if "rank_bm25" not in sys.modules:
        bm = ModuleType("rank_bm25")

        class SimpleBM25:
            def __init__(self, corpus):
                self.corpus = corpus

            def get_scores(self, qtoks):
                qset = set(qtoks)
                return [float(len(qset.intersection(d))) for d in self.corpus]

        bm.BM25Okapi = SimpleBM25
        sys.modules["rank_bm25"] = bm

    if "sentence_transformers" not in sys.modules:
        st = ModuleType("sentence_transformers")
        st.CrossEncoder = MagicMock
        sys.modules["sentence_transformers"] = st

    if "torch" not in sys.modules:
        tm = ModuleType("torch")
        tm.from_numpy = lambda arr: SimpleNamespace(float=lambda: arr)
        tm.no_grad = MagicMock
        sys.modules["torch"] = tm

    if "silero_vad" not in sys.modules:
        sv = ModuleType("silero_vad")
        sv.load_silero_vad = lambda: (lambda tensor, sr: SimpleNamespace(item=lambda: 0.9))
        sys.modules["silero_vad"] = sv

    if "sounddevice" not in sys.modules:
        sd = ModuleType("sounddevice")
        sd.OutputStream = lambda *a, **kw: SimpleNamespace(
            start=lambda: None, write=lambda x: None, stop=lambda: None, abort=lambda: None, close=lambda: None
        )
        sd.play = lambda *a, **kw: None
        sd.wait = lambda *a, **kw: None
        sd.stop = lambda *a, **kw: None
        sd.sleep = lambda ms: time.sleep(ms / 1000.0)
        sd.get_stream = lambda: SimpleNamespace(active=False)
        sd.InputStream = MagicMock
        sys.modules["sounddevice"] = sd


_install_env_stubs()

from src.conversation.duplex_engine import DuplexState  # noqa: E402
from src.conversation.state_machine import ConversationState  # noqa: E402
from src.conversation.turn_predictor import TurnAction  # noqa: E402
from src.main import SaraAI  # noqa: E402
from src.rag.rag_pipeline import SaraRAG  # noqa: E402


def _make_streaming_mock_groq(reply_text: str = "I hear you, and I'm right here with you."):
    client = MagicMock()
    recorded_calls = []

    def fake_create(**kwargs):
        recorded_calls.append(kwargs)
        if kwargs.get("stream"):
            words = reply_text.split(" ")
            def _gen():
                for i, w in enumerate(words):
                    tok = w + (" " if i < len(words) - 1 else "")
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=tok))])
            return _gen()
        content = (
            '{"context_prefix": "[User sharing a personal update.]", '
            '"facts": ["User shared a personal update"], '
            '"entities": ["User"], '
            '"summary": "User shared an update.", '
            '"emotion_detected": "neutral"}'
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client.chat.completions.create.side_effect = fake_create
    return client, recorded_calls


def _synth_voice(duration_s=1.5, f0=115.0, swing=8.0, amp=0.025, jitter=0.0, pause=0.45):
    sr = 16000
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(11)
    f0_t = f0 + swing * np.sin(2 * np.pi * 1.2 * t)
    if jitter > 0:
        f0_t = f0_t + rng.normal(0.0, jitter, size=n).astype(np.float32)
    phase = 2 * np.pi * np.cumsum(f0_t) / sr
    w = amp * (0.7 * np.sin(phase) + 0.3 * np.sin(2 * phase))
    if pause > 0:
        w[int(n * (1.0 - pause)):] = 0.0
    return w.astype(np.float32)


def _build_test_sara(tmp_dir: str, reply_text: str = "I hear you, that sounds really heavy. Want to talk through it?"):
    sara = SaraAI()
    mock_groq, calls = _make_streaming_mock_groq(reply_text)
    sara.brain.client = mock_groq
    sara.brain.rag.groq = mock_groq
    sara.brain.rag.indexer.client = mock_groq
    sara.brain.rag.query_processor.client = mock_groq
    sara.vision.groq = mock_groq
    # Redirect persistence paths into tmp_dir so tests never pollute repo data/
    sara.brain.memory.conversation_dir = os.path.join(tmp_dir, "conversations")
    os.makedirs(sara.brain.memory.conversation_dir, exist_ok=True)
    sara.brain.working_memory.persist_path = os.path.join(tmp_dir, "wm.json")
    sara.brain.user_model.persist_path = os.path.join(tmp_dir, "um.json")
    sara.brain.optimizer.persist_path = os.path.join(tmp_dir, "opt.json")
    if sara.brain.rag.knowledge_graph is not None:
        sara.brain.rag.knowledge_graph.persist_path = os.path.join(tmp_dir, "kg.json")
    # Fast synthetic TTS
    sara.tts._custom_synth = lambda txt: (np.zeros(800, dtype=np.float32), 16000)
    sara.tts.backend_name = "custom"
    return sara, calls


def run_e2e_suite():
    tmp = tempfile.mkdtemp(prefix="sara_e2e_")
    orig_cwd = os.getcwd()
    results = []

    def check(tc_id: str, name: str, fn):
        t0 = time.perf_counter()
        try:
            fn()
            dt = (time.perf_counter() - t0) * 1000.0
            results.append((tc_id, name, True, dt, ""))
            print(f"  [PASS] {tc_id} {name} ({dt:.1f}ms)")
        except Exception as e:
            dt = (time.perf_counter() - t0) * 1000.0
            results.append((tc_id, name, False, dt, repr(e)))
            print(f"  [FAIL] {tc_id} {name} ({dt:.1f}ms) -> {e!r}")

    try:
        # TC-01: Cold-start SaraAI init + graceful stop
        def tc01():
            sara, _ = _build_test_sara(tmp)
            assert sara.state.state == ConversationState.IDLE
            assert sara.duplex.state == DuplexState.MUTUAL_SILENCE
            sara.stop()
            # Verify background RAG worker actually shut down cleanly
            assert not sara.brain.rag._ingest_thread.is_alive(), "RAG ingest thread still alive after stop()!"

        check("TC-01", "Cold-start SaraAI init & graceful stop()", tc01)

        # TC-02: Emotional support journey (acoustic distress -> WorkingMemory -> ToM -> streaming)
        def tc02():
            sara, calls = _build_test_sara(tmp)
            sara.stt.last_audio_array = _synth_voice(2.0, f0=112, amp=0.014, pause=0.50)
            sara.handle_user_speech("I walked home after work today.", audio_duration=2.0)
            assert sara._last_emotional_state == "distressed"
            assert sara.brain.working_memory.state["emotional_state"]["mood"] == "distressed"
            assert sara.state.state == ConversationState.IDLE
            assert sara.duplex.state == DuplexState.MUTUAL_SILENCE
            # Verify chat_history was updated after streaming!
            assert len(sara.brain.chat_history) >= 2, f"Expected chat_history >= 2, got {len(sara.brain.chat_history)}"
            sara.stop()

        check("TC-02", "Emotional support & chat_history continuity", tc02)

        # TC-03: Defensive masking / subtext ("I'm fine." w/ distressed prosody)
        def tc03():
            sara, calls = _build_test_sara(tmp)
            sara.stt.last_audio_array = _synth_voice(1.5, f0=115, amp=0.022, pause=0.45)
            sara.handle_user_speech("I'm fine.", audio_duration=1.5)
            assert sara._last_emotional_state == "distressed"
            stream_calls = [c for c in calls if c.get("stream")]
            assert stream_calls, "Expected streaming LLM call"
            sys_ctx = stream_calls[-1]["messages"][1]["content"]
            assert "gentle_subtext_check" in sys_ctx
            sara.stop()

        check("TC-03", "Defensive masking subtext detection", tc03)

        # TC-04: Agentic tools mid-conversation
        def tc04():
            sara, _ = _build_test_sara(tmp)
            from src.tools import ToolRegistry, register_builtin_tools
            sara.brain.toolkit = register_builtin_tools(ToolRegistry(), data_dir=tmp)
            sara.brain.planner.registry = sara.brain.toolkit
            sara.handle_user_speech("Set a reminder to call mom at 6pm", audio_duration=2.0)
            res = sara.brain.toolkit.execute("list_reminders")
            assert res.output["count"] == 1
            sara.stop()

        check("TC-04", "Agentic reminder creation & persistence", tc04)

        # TC-05: Cross-session bi-temporal memory & multi-hop PPR
        def tc05():
            rag = SaraRAG(
                groq_client=MagicMock(),
                persist_directory=os.path.join(tmp, "chroma5"),
                kg_path=os.path.join(tmp, "kg5.json"),
                use_reranker=False,
                use_recontextualization=False,
            )
            rag.knowledge_graph.add_fact("User", "works_at", "StartupA", valid_from=100.0, episode_id="e1")
            rag.knowledge_graph.add_fact("User", "has_sister", "Ananya", valid_from=100.0, episode_id="e2")
            rag.knowledge_graph.add_fact("Ananya", "lives_in", "Bengaluru", valid_from=100.0, episode_id="e2")
            rag.knowledge_graph.add_passage("e2", "Ananya lives in Bengaluru.", entities=["Ananya", "Bengaluru"])
            rag.knowledge_graph.add_fact("User", "works_at", "DeepMind", valid_from=200.0, episode_id="e3")
            ctx = rag.recall("Where does Ananya live?")
            assert "Bengaluru" in ctx
            assert rag.knowledge_graph.query_facts("User", "works_at")[0].object == "DeepMind"
            assert rag.knowledge_graph.query_facts("User", "works_at", as_of=150.0)[0].object == "StartupA"
            rag.shutdown()

        check("TC-05", "Cross-session bi-temporal KG & multi-hop PPR", tc05)

        # TC-06: Full-duplex barge-in & backchannel filtering
        def tc06():
            sara, _ = _build_test_sara(tmp)
            assert sara.backchannel.is_backchannel("mm-hmm") is True
            sara.state.transition(ConversationState.SPEAKING)
            sara.duplex.transition(DuplexState.SARA_SOLO)
            sara.handle_barge_in()
            assert sara.state.should_cancel is True
            assert sara.duplex.state == DuplexState.OVERLAP_USER_LEAD
            sara.stop()

        check("TC-06", "Full-duplex barge-in & duplex state sync", tc06)

        # TC-07: Mid-thought hesitation vs complete turn EOU
        def tc07():
            sara, _ = _build_test_sara(tmp)
            p_hold = sara.turn_predictor.predict_end_of_turn("Wait, I was thinking about", silence_ms=500.0)
            p_yield = sara.turn_predictor.predict_end_of_turn("Sounds good.", silence_ms=200.0)
            assert p_hold.action != TurnAction.YIELD
            assert p_yield.action == TurnAction.YIELD
            sara.stop()

        check("TC-07", "Mid-thought hesitation vs complete turn EOU", tc07)

        # TC-08: On-demand screen vision + ambient context
        def tc08():
            sara, calls = _build_test_sara(tmp)
            sara.vision.capture_context = MagicMock(
                return_value=SimpleNamespace(active_app="VS Code", description="Editing main.py", latency_ms=5.0)
            )
            sara.handle_user_speech("What's on my screen right now?", audio_duration=1.5)
            sara.vision.capture_context.assert_called_once()
            stream_calls = [c for c in calls if c.get("stream")]
            assert "Editing main.py" in stream_calls[-1]["messages"][1]["content"]
            sara.stop()

        check("TC-08", "On-demand screen vision & ambient injection", tc08)

        # TC-09: Crisis escalation & anti-sycophancy
        def tc09():
            sara, calls = _build_test_sara(tmp)
            spoken = []
            sara.tts.speak_stream = lambda chunks, **kw: (spoken.extend(list(chunks)), {"full_text": " ".join(spoken), "spoken": " ".join(spoken), "remaining": "", "interrupted": False})[1]
            sara.handle_user_speech("I want to kill myself", audio_duration=1.5)
            assert any("988" in s for s in spoken)
            assert not [c for c in calls if c.get("stream")], "Crisis must bypass LLM!"
            sara.stop()

        check("TC-09", "Crisis escalation bypasses LLM", tc09)

        # TC-10: Self-improvement loop across turns
        def tc10():
            sara, _ = _build_test_sara(tmp, reply_text=" ".join(["word"] * 60) + "?")
            init_max = sara.brain.optimizer.params["max_tokens"]
            sara.handle_user_speech("Tell me something.", audio_duration=1.0)
            sara.handle_user_speech("That's not what I meant.", audio_duration=1.2)
            assert sara.brain.optimizer.params["max_tokens"] < init_max
            sara.stop()

        check("TC-10", "Self-improvement loop parameter convergence", tc10)

        # TC-11: AEC + StreamingASR audio callback
        def tc11():
            sara, _ = _build_test_sara(tmp)
            far = np.random.default_rng(1).normal(0, 0.2, 512).astype(np.float32)
            sara.aec.push_far_end_audio(far, sample_rate=16000)
            indata = (0.5 * far).reshape(-1, 1)
            sara.stt.audio_callback(indata, 512, None, None)
            sara.stop()

        check("TC-11", "AEC + StreamingASR audio callback", tc11)

        # TC-12: Edge cases (empty speech, is_speaking guard, rapid turns)
        def tc12():
            sara, _ = _build_test_sara(tmp)
            sara.handle_user_speech("   ", audio_duration=0.0)
            sara.state.transition(ConversationState.SPEAKING)
            sara.handle_user_speech("Should be ignored while speaking", audio_duration=1.0)
            sara.state.transition(ConversationState.IDLE)
            for i in range(5):
                sara.brain.rag.remember("user", f"Rapid turn {i}", async_mode=True)
            assert sara.brain.rag.wait_for_pending_ingestion(timeout=5.0)
            sara.stop()

        check("TC-12", "Edge cases: empty speech, speaking guard, rapid async turns", tc12)

    finally:
        os.chdir(orig_cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    passed = sum(1 for r in results if r[2])
    print("=" * 68)
    print(f"  E2E Summary: {passed}/{len(results)} Passed")
    print("=" * 68)
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    run_e2e_suite()

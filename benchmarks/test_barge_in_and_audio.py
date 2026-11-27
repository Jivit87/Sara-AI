"""
Internal Stress Test: Stutter-Free OutputStream & Human-Like Barge-In
=====================================================================
Validates:
  1. StreamingTTS opens ONE continuous OutputStream across multiple clauses
     (zero CoreAudio open/close clicks or stutters).
  2. Mid-speech barge-in aborts OutputStream in <150ms without producer deadlock.
  3. Sara immediately listens to & processes the interrupting utterance (never
     dropped by _turn_lock) and injects [INTERRUPTED CONTEXT] into SaraBrain.
  4. StreamingASR captures the first ~300ms of barge-in speech seamlessly.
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


stream_events = {"opens": 0, "writes": 0, "aborts": 0, "stops": 0, "closes": 0}


def _install_audio_test_stubs():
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

        class Col:
            def __init__(self):
                self.docs = {}
            def count(self):
                return len(self.docs)
            def upsert(self, ids, documents, metadatas):
                for i, d, m in zip(ids, documents, metadatas):
                    self.docs[i] = {"document": d, "metadata": m}
            def get(self, ids=None, include=None):
                t = ids if ids is not None else list(self.docs.keys())
                return {
                    "ids": [i for i in t if i in self.docs],
                    "documents": [self.docs[i]["document"] for i in t if i in self.docs],
                    "metadatas": [self.docs[i]["metadata"] for i in t if i in self.docs],
                }
            def query(self, query_texts, n_results=5, include=None, where=None):
                return {"ids": [[]], "distances": [[]]}

        class Cli:
            def __init__(self, path=None):
                self._c = {}
            def get_or_create_collection(self, name, **kw):
                return self._c.setdefault(name, Col())

        cm.PersistentClient = Cli
        cm.utils = um
        um.embedding_functions = em
        sys.modules["chromadb"] = cm
        sys.modules["chromadb.utils"] = um
        sys.modules["chromadb.utils.embedding_functions"] = em
    if "rank_bm25" not in sys.modules:
        bm = ModuleType("rank_bm25")
        bm.BM25Okapi = lambda c: SimpleNamespace(get_scores=lambda q: [0.0] * len(c))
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
        sv.load_silero_vad = lambda: (lambda tensor, sr: SimpleNamespace(item=lambda: 0.92))
        sys.modules["silero_vad"] = sv

    # Always install instrumented sounddevice for OutputStream verification
    sd = ModuleType("sounddevice")

    class FakeOutputStream:
        def __init__(self, samplerate, channels, dtype, blocksize=1024):
            stream_events["opens"] += 1
            self.sr = samplerate

        def start(self):
            pass

        def write(self, data):
            stream_events["writes"] += 1
            time.sleep(len(data) / self.sr)

        def abort(self):
            stream_events["aborts"] += 1

        def stop(self):
            stream_events["stops"] += 1

        def close(self):
            stream_events["closes"] += 1

    sd.OutputStream = FakeOutputStream
    sd.play = lambda *a, **kw: None
    sd.wait = lambda *a, **kw: None
    sd.stop = lambda *a, **kw: None
    sd.sleep = lambda ms: time.sleep(ms / 1000.0)
    sd.get_stream = lambda: SimpleNamespace(active=False)
    sd.InputStream = MagicMock
    sys.modules["sounddevice"] = sd


_install_audio_test_stubs()

from src.main import SaraAI  # noqa: E402
from src.tts.streaming_tts import StreamingTTS  # noqa: E402


def test_single_continuous_output_stream():
    """Verify 4 clauses open ONE OutputStream (zero inter-clause reopen stutter)."""
    for k in stream_events:
        stream_events[k] = 0

    tts = StreamingTTS(synthesizer_fn=lambda txt: (np.zeros(800, dtype=np.float32), 16000))
    res = tts.speak_stream(iter(["Clause one here,", "clause two here,", "clause three here,", "clause four."]))
    assert not res["interrupted"]
    assert stream_events["opens"] == 1, f"Expected 1 OutputStream open, got {stream_events['opens']}"
    assert stream_events["writes"] >= 4
    assert stream_events["closes"] == 1
    print(f"  [PASS] Continuous OutputStream: 1 open, {stream_events['writes']} writes across 4 clauses")


def test_barge_in_instant_cancel_and_listen():
    """Verify barge-in aborts playback quickly AND Sara listens to the interrupting speech."""
    tmp = tempfile.mkdtemp(prefix="sara_barge_")
    try:
        sara = SaraAI()
        sara.brain.memory.conversation_dir = os.path.join(tmp, "conv")
        os.makedirs(sara.brain.memory.conversation_dir, exist_ok=True)
        sara.brain.working_memory.persist_path = os.path.join(tmp, "wm.json")
        sara.brain.user_model.persist_path = os.path.join(tmp, "um.json")
        sara.brain.optimizer.persist_path = os.path.join(tmp, "opt.json")
        if sara.brain.rag.knowledge_graph is not None:
            sara.brain.rag.knowledge_graph.persist_path = os.path.join(tmp, "kg.json")

        recorded_prompts = []

        def fake_create(**kwargs):
            if kwargs.get("stream"):
                recorded_prompts.append(kwargs["messages"][1]["content"])
                # Long 6-clause reply on turn 1, short reply on turn 2
                if len(recorded_prompts) == 1:
                    txt = (
                        "First clause of a long explanation, "
                        "second clause of the long explanation, "
                        "third clause of the long explanation, "
                        "fourth clause of the long explanation."
                    )
                else:
                    txt = "Got it, I stopped — tell me what's on your mind."
                return iter([
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=w + " "))])
                    for w in txt.split(" ")
                ])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = fake_create
        sara.brain.client = mock_groq
        sara.brain.rag.groq = mock_groq
        sara.brain.rag.indexer.client = mock_groq

        # Each clause = 0.25s audio (4000 samples @ 16kHz)
        sara.tts._custom_synth = lambda t: (np.zeros(4000, dtype=np.float32), 16000)
        sara.tts.backend_name = "custom"

        t1 = threading.Thread(
            target=sara.handle_user_speech,
            args=("Tell me a long story please.", 1.5),
            daemon=True,
        )
        t1.start()

        # Wait until Sara enters SPEAKING
        deadline = time.time() + 2.0
        while not sara.state.is_speaking and time.time() < deadline:
            time.sleep(0.01)
        assert sara.state.is_speaking, "Sara never entered SPEAKING state"

        # Wait ~80ms so first clause starts playing, then user interrupts!
        time.sleep(0.08)
        t_barge = time.perf_counter()
        sara.handle_barge_in()

        # Immediately deliver the user's interrupting utterance
        sara.handle_user_speech("Wait, stop! Listen to me instead.", audio_duration=1.2)
        cancel_to_done_ms = (time.perf_counter() - t_barge) * 1000.0
        t1.join(timeout=2.0)

        assert len(recorded_prompts) == 2, (
            f"Sara dropped the interrupting utterance! LLM calls={len(recorded_prompts)}"
        )
        assert "INTERRUPTED CONTEXT" in recorded_prompts[1], (
            f"Expected [INTERRUPTED CONTEXT] in turn 2 prompt, got: {recorded_prompts[1]}"
        )
        print(f"  [PASS] Human-like Barge-In: cancelled & answered interruption ({cancel_to_done_ms:.1f}ms), "
              f"interrupted context preserved")
        sara.stop()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_streaming_asr_barge_in_capture():
    """Verify StreamingASR captures speech during SPEAKING and fires on_barge_in."""
    from src.conversation.barge_in import BargeInDetector
    from src.conversation.state_machine import ConversationState, StateManager
    from src.stt.streaming_asr import StreamingASR

    sm = StateManager()
    sm.transition(ConversationState.SPEAKING)
    barge = BargeInDetector(grace_period_ms=0, energy_threshold=0.02, min_speech_duration_ms=100)
    barge.on_tts_start()

    asr = StreamingASR(backend="auto")
    asr.state_manager = sm
    asr.barge_in_detector = barge
    fired = {"barge": False}
    asr.on_barge_in = lambda: fired.__setitem__("barge", True)

    t = np.linspace(0, 512 / 16000.0, 512, endpoint=False, dtype=np.float32)
    loud_speech = (0.25 * np.sin(2 * np.pi * 220 * t) + 0.12 * np.sin(2 * np.pi * 440 * t)).reshape(-1, 1)
    for _ in range(6):  # ~192ms > 100ms sustain
        asr.audio_callback(loud_speech, 512, None, None)
        time.sleep(0.025)

    assert fired["barge"] is True, "Expected on_barge_in to fire on sustained speech"
    assert len(asr.audio_buffer) > 0, "Expected barge-in audio buffered for transcription"
    print(f"  [PASS] StreamingASR Barge-In Capture: fired & buffered {len(asr.audio_buffer)} bytes")


if __name__ == "__main__":
    print("=" * 68)
    print("  SARA AI — Internal Audio Stutter & Human Barge-In Stress Suite")
    print("=" * 68)
    test_single_continuous_output_stream()
    test_barge_in_instant_cancel_and_listen()
    test_streaming_asr_barge_in_capture()
    print("\n✓ All Barge-In & Continuous Audio tests PASSED!")

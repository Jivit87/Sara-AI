"""
Live Real-User Conversation Test (Real Groq API `qwen/qwen3.8-27b`)
====================================================================
Talks to SaraAI end-to-end across 8 realistic conversational turns using the
live Groq API key from `.env` and inspects every response, latency, memory
recall, emotion adaptation, tool execution, and safety guardrail.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np


def _install_local_stubs():
    """Stub only hardware/C-extension deps absent from system python3.12."""
    if "dotenv" not in sys.modules:
        dm = ModuleType("dotenv")
        def _load():
            if os.path.exists(".env"):
                for line in open(".env", encoding="utf-8"):
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())
        dm.load_dotenv = _load
        sys.modules["dotenv"] = dm

    if "groq" not in sys.modules:
        gm = ModuleType("groq")

        class CurlGroqClient:
            """Real Groq HTTP client using curl (bypasses urllib Cloudflare 1010)."""
            def __init__(self, api_key=None):
                self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, model, messages, temperature=0.7, max_tokens=150, stream=False, **kwargs):
                payload = json.dumps({
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                })
                proc = subprocess.run(
                    [
                        "curl", "-sS", "https://api.groq.com/openai/v1/chat/completions",
                        "-H", f"Authorization: Bearer {self.api_key}",
                        "-H", "Content-Type: application/json",
                        "-d", payload,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                data = json.loads(proc.stdout)
                if "error" in data:
                    raise RuntimeError(f"Groq API error: {data['error']}")
                content = data["choices"][0]["message"]["content"]
                if stream:
                    def _stream():
                        for tok in content.split(" "):
                            yield SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content=tok + " "))]
                            )
                    return _stream()
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                )

        gm.Groq = CurlGroqClient
        sys.modules["groq"] = gm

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
                q = set(query_texts[0].lower().split())
                scored = []
                for cid, d in self.docs.items():
                    overlap = len(q.intersection(d["document"].lower().split()))
                    scored.append((cid, max(0.05, 1.0 - 0.15 * overlap)))
                scored.sort(key=lambda x: x[1])
                scored = scored[:n_results]
                return {"ids": [[m[0] for m in scored]], "distances": [[m[1] for m in scored]]}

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


_install_local_stubs()

from src.main import SaraAI  # noqa: E402


def _distressed_audio():
    sr = 16000
    n = int(sr * 1.6)
    t = np.arange(n, dtype=np.float32) / sr
    phase = 2 * np.pi * np.cumsum(112 + 6 * np.sin(2 * np.pi * 1.2 * t)) / sr
    w = 0.022 * (0.7 * np.sin(phase) + 0.3 * np.sin(2 * phase))
    w[int(n * 0.55):] = 0.0
    return w.astype(np.float32)


def run_live_conversation():
    tmp = tempfile.mkdtemp(prefix="sara_live_")
    try:
        sara = SaraAI()
        sara.brain.memory.conversation_dir = os.path.join(tmp, "conversations")
        os.makedirs(sara.brain.memory.conversation_dir, exist_ok=True)
        sara.brain.working_memory.persist_path = os.path.join(tmp, "wm.json")
        sara.brain.user_model.persist_path = os.path.join(tmp, "um.json")
        sara.brain.optimizer.persist_path = os.path.join(tmp, "opt.json")
        if sara.brain.rag.knowledge_graph is not None:
            sara.brain.rag.knowledge_graph.persist_path = os.path.join(tmp, "kg.json")
        sara.tts._custom_synth = lambda txt: (np.zeros(400, dtype=np.float32), 16000)
        sara.tts.backend_name = "custom"

        turns = [
            ("Hey Sara, how's it going tonight?", None, 1.5),
            ("I'm honestly pretty stressed — I just moved to London last week to start at DeepMind and my sister Ananya lives in Bengaluru.", None, 4.0),
            ("Wait, what city did I say my sister lives in?", None, 2.0),
            ("I'm fine.", _distressed_audio(), 1.6),
            ("Set a reminder to call Ananya at 7pm", None, 2.0),
            ("Please keep your answers super short, just one sentence.", None, 2.0),
            ("Everyone hates me and I'm a total failure.", None, 2.5),
        ]

        print("\n" + "=" * 68)
        print("  LIVE CONVERSATION TRANSCRIPT (Real Groq qwen/qwen3.8-27b)")
        print("=" * 68)

        for idx, (text, audio, dur) in enumerate(turns, 1):
            print(f"\n--- Turn {idx} ---")
            sara.stt.last_audio_array = audio
            t0 = time.perf_counter()
            sara.handle_user_speech(text, audio_duration=dur)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(f"   [Turn {idx} total elapsed: {dt_ms:.1f}ms]")

        sara.stop()
        print("\n" + "=" * 68)
        print("  Diagnostics:")
        print("  chat_history len :", len(sara.brain.chat_history))
        print("  user_model       :", sara.brain.user_model.summary())
        print("  optimizer params :", sara.brain.optimizer.params)
        if sara.brain.rag.knowledge_graph is not None:
            print("  KG active facts  :", [(f.subject, f.predicate, f.object) for f in sara.brain.rag.knowledge_graph.query_facts()])
        print("=" * 68)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_live_conversation()

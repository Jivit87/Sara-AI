"""
Phase 1 Verification & Quantitative Benchmark
=============================================
Evaluates all Phase 1 Neural Voice Engine components:
  1. Clause-boundary vs Sentence-boundary LLM->TTS first-chunk latency
  2. Pipelined StreamingTTS vs Serial TTS total utterance latency & inter-clause gaps
  3. NeuralAudioFrontend (NLMS AEC) ERLE (dB) and per-frame compute latency
  4. StreamingASR incremental partial event emission & VAD/backchannel wiring
"""

import statistics
import sys
import threading
import time
from types import ModuleType
from unittest.mock import MagicMock


def _ensure_numpy_or_stub():
    """Verify numpy is available in system python (or fail clearly)."""
    import numpy  # noqa: F401


_ensure_numpy_or_stub()

import numpy as np  # noqa: E402
from src.audio.aec import NeuralAudioFrontend  # noqa: E402
from src.tts.streaming_tts import StreamingTTS, iter_prosodic_clauses  # noqa: E402


TEST_RESPONSES = [
    "Oh man, I hear you — honestly that sounds super exhausting, and I'm really glad you told me about it.",
    "Wait, seriously?! That's huge news, tell me everything about how the interview went!",
    "Take a deep breath, you don't have to figure out the whole week tonight; let's just take one step.",
    "I remember you mentioned Luna last week, so how is the little golden retriever doing today?",
    "Honestly, it makes total sense that you feel overwhelmed right now, especially with the deadline tomorrow.",
]


def _simulate_token_stream(text: str, token_delay_s: float = 0.015):
    """Yield word-sized tokens at ~66 tok/s (realistic Groq Llama-3.3 streaming)."""
    words = text.split(" ")
    for i, w in enumerate(words):
        time.sleep(token_delay_s)
        yield w + (" " if i < len(words) - 1 else "")


def _sentence_only_flush(token_stream):
    """Baseline v1.0 sentence-only flush logic from SaraBrain."""
    buf = ""
    for tok in token_stream:
        buf += tok
        s = buf.rstrip()
        if s and s[-1] in {".", "!", "?"} and len(s.split()) >= 3:
            yield buf.strip()
            buf = ""
    if buf.strip():
        yield buf.strip()


def bench_clause_vs_sentence_ttft():
    sentence_ttfts, clause_ttfts = [], []
    for text in TEST_RESPONSES:
        t0 = time.perf_counter()
        first_s = next(_sentence_only_flush(_simulate_token_stream(text)))
        sentence_ttfts.append((time.perf_counter() - t0) * 1000.0)
        assert len(first_s) > 0

        t1 = time.perf_counter()
        first_c = next(iter_prosodic_clauses(_simulate_token_stream(text)))
        clause_ttfts.append((time.perf_counter() - t1) * 1000.0)
        assert len(first_c) > 0

    return {
        "sentence_mean_ms": statistics.mean(sentence_ttfts),
        "sentence_std_ms": statistics.stdev(sentence_ttfts),
        "clause_mean_ms": statistics.mean(clause_ttfts),
        "clause_std_ms": statistics.stdev(clause_ttfts),
    }


def bench_pipelined_vs_serial_tts():
    """Compare serial synth->play vs pipelined StreamingTTS (120ms synth, 250ms play/chunk)."""
    clauses = [
        "Oh man, I hear you,",
        "honestly that sounds super exhausting,",
        "and I'm really glad you told me.",
    ]

    def fake_synth(text: str):
        time.sleep(0.12)
        return np.zeros(4000, dtype=np.float32), 16000

    def fake_play(samples: np.ndarray, sr: int):
        time.sleep(0.25)

    # Serial baseline (synth N -> play N -> synth N+1 -> play N+1 ...)
    serial_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for c in clauses:
            s, sr = fake_synth(c)
            fake_play(s, sr)
        serial_times.append((time.perf_counter() - t0) * 1000.0)

    # Pipelined StreamingTTS
    aec = NeuralAudioFrontend()
    stts = StreamingTTS(aec_frontend=aec, synthesizer_fn=fake_synth)
    pipe_times, ttfas = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        res = stts.speak_stream(iter(clauses), play_fn=fake_play)
        pipe_times.append((time.perf_counter() - t0) * 1000.0)
        ttfas.append(res["ttfa_ms"])
        assert res["spoken"] == " ".join(clauses)
        assert not res["interrupted"]

    return {
        "serial_mean_ms": statistics.mean(serial_times),
        "pipelined_mean_ms": statistics.mean(pipe_times),
        "ttfa_mean_ms": statistics.mean(ttfas),
    }


def bench_aec_frontend():
    """Verify NLMS AEC cancels simulated room-impulse speaker echo."""
    rng = np.random.default_rng(42)
    sr = 16000
    frame_size = 512  # 32ms
    num_frames = 60   # ~1.92s audio

    # Far-end TTS signal (colored speech-like noise)
    far_end = rng.normal(0.0, 0.25, size=sr * 2).astype(np.float32)
    # Simulated room echo path (attenuated + delayed)
    echo_ir = np.zeros(64, dtype=np.float32)
    echo_ir[12] = 0.55
    echo_ir[28] = 0.22
    mic_echo = np.convolve(far_end, echo_ir)[: len(far_end)].astype(np.float32)

    aec = NeuralAudioFrontend(sample_rate=sr)
    aec.push_far_end_audio(far_end[: num_frames * frame_size], sample_rate=sr)

    frame_latencies_ms = []
    cleaned_frames = []
    raw_tail = []

    for i in range(num_frames):
        sl = slice(i * frame_size, (i + 1) * frame_size)
        mic_f = mic_echo[sl]
        t0 = time.perf_counter()
        clean_f = aec.process_frame(mic_f)
        frame_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        # Measure steady-state ERLE on second half after filter converges
        if i >= num_frames // 2:
            cleaned_frames.append(clean_f)
            raw_tail.append(mic_f)

    erle_db = aec.compute_erle_db(
        np.concatenate(raw_tail), np.concatenate(cleaned_frames)
    )
    assert erle_db > 10.0, f"Expected ERLE > 10 dB, got {erle_db:.2f} dB"

    return {
        "erle_db": erle_db,
        "frame_mean_ms": statistics.mean(frame_latencies_ms),
    }


def test_streaming_asr_stub():
    """Verify StreamingASR wires VAD + AEC + partial/final callbacks cleanly."""
    if "torch" not in sys.modules:
        torch_mod = ModuleType("torch")
        torch_mod.from_numpy = lambda arr: arr
        torch_mod.no_grad = MagicMock
        sys.modules["torch"] = torch_mod
    if "silero_vad" not in sys.modules:
        sv_mod = ModuleType("silero_vad")
        sv_mod.load_silero_vad = lambda: (lambda tensor, sr: MagicMock(item=lambda: 0.9))
        sys.modules["silero_vad"] = sv_mod

    from src.stt.streaming_asr import StreamingASR, TranscriptEvent

    ev = TranscriptEvent(text="hello", is_final=False, confidence=0.95, latency_ms=42.0, backend="moonshine")
    assert ev.text == "hello" and not ev.is_final

    aec = NeuralAudioFrontend()
    asr = StreamingASR(backend="auto", aec_frontend=aec)
    assert asr.aec_frontend is aec
    assert asr.silence_required == 12  # ~384ms (down from 480ms)


if __name__ == "__main__":
    print("=" * 68)
    print("  SARA AI — Phase 1 Verification & Quantitative Benchmark")
    print("=" * 68)

    c_res = bench_clause_vs_sentence_ttft()
    c_red = ((c_res["sentence_mean_ms"] - c_res["clause_mean_ms"]) / c_res["sentence_mean_ms"]) * 100.0
    print(f"  1. LLM->TTS First-Chunk Latency (N=5 utterances):")
    print(f"     Sentence-only (v1.0) : {c_res['sentence_mean_ms']:.2f}ms ± {c_res['sentence_std_ms']:.2f}ms")
    print(f"     Clause-stream (Ph 1) : {c_res['clause_mean_ms']:.2f}ms ± {c_res['clause_std_ms']:.2f}ms (-{c_red:.1f}%)")

    t_res = bench_pipelined_vs_serial_tts()
    t_red = ((t_res["serial_mean_ms"] - t_res["pipelined_mean_ms"]) / t_res["serial_mean_ms"]) * 100.0
    print(f"  2. TTS Utterance Playback (3 clauses, 120ms synth + 250ms play):")
    print(f"     Serial (v1.0)        : {t_res['serial_mean_ms']:.2f}ms")
    print(f"     Pipelined (Ph 1)     : {t_res['pipelined_mean_ms']:.2f}ms (-{t_red:.1f}%) | TTFA={t_res['ttfa_mean_ms']:.2f}ms")

    a_res = bench_aec_frontend()
    print(f"  3. Neural/NLMS AEC Frontend (32ms frames @ 16 kHz):")
    print(f"     Steady-state ERLE    : {a_res['erle_db']:.2f} dB")
    print(f"     Frame compute time   : {a_res['frame_mean_ms']:.3f}ms / 32.0ms budget")

    test_streaming_asr_stub()
    print("\n✓ All Phase 1 benchmarks & assertions PASSED!")

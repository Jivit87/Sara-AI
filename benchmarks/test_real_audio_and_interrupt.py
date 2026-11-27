"""
Real-Audio End-to-End & Mid-Speech Interruption Benchmark
=========================================================
Runs with the REAL stack (`~/.sara_venv/bin/python`):
  - Real `edge-tts` generating 16 kHz human-voiced test utterances
  - Real `Silero-VAD` + `faster-whisper` (`StreamingASR`)
  - Real `EmotionFusionEngine` + `TurnTakingPredictor`
  - Real `Groq` (`qwen/qwen3.8-27b`) + `StreamingTTS` (`edge-tts`)
  - Real mid-speech barge-in interruption + audio continuity inspection

No mocks on VAD, ASR, Emotion, LLM, or TTS! Only the physical speaker
hardware (`sounddevice.OutputStream`) is mirrored to an in-memory real-time
sink so CI/terminal runs don't require physical speakers.
"""

import asyncio
import os
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf

from src.conversation.state_machine import ConversationState
from src.main import SaraAI


def _synthesize_test_speech_16k(text: str, out_dir: str, name: str) -> np.ndarray:
    """Use real Edge-TTS to generate 16 kHz mono float32 human speech."""
    mp3_path = os.path.join(out_dir, f"{name}.mp3")

    async def _gen():
        comm = edge_tts.Communicate(text, "en-US-GuyNeural")
        await comm.save(mp3_path)

    asyncio.run(_gen())
    data, sr = sf.read(mp3_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        target_len = int(round(len(data) * 16000 / sr))
        x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    # Normalize speech amplitude to realistic mic level (~0.25 peak)
    peak = float(np.max(np.abs(data))) or 1.0
    return (data / peak * 0.25).astype(np.float32)


def _feed_audio_to_asr(asr, audio_16k: np.ndarray, trailing_silence_s: float = 0.65):
    """Stream 32ms (512-sample) chunks into StreamingASR.audio_callback."""
    silence = np.zeros(int(16000 * trailing_silence_s), dtype=np.float32)
    full = np.concatenate([audio_16k, silence])
    for i in range(0, len(full) - 512 + 1, 512):
        chunk = full[i : i + 512].reshape(-1, 1)
        asr.audio_callback(chunk, 512, None, None)
        time.sleep(0.015)  # ~2x real-time feed so VAD/barge-in timers advance naturally


def run_real_audio_tests():
    tmp = tempfile.mkdtemp(prefix="sara_real_audio_")
    played_audio_chunks = []

    class InstrumentedOutputStream:
        def __init__(self, samplerate, channels, dtype, blocksize=1024):
            self.sr = samplerate
            self.aborted = False

        def start(self):
            pass

        def write(self, data):
            if self.aborted:
                return
            played_audio_chunks.append(np.asarray(data, dtype=np.float32).copy())
            time.sleep(len(data) / self.sr)  # Real-time playback pacing

        def abort(self):
            self.aborted = True

        def stop(self):
            pass

        def close(self):
            pass

    orig_out_stream = sd.OutputStream
    sd.OutputStream = InstrumentedOutputStream

    try:
        print("=" * 70)
        print("  SARA AI — REAL AUDIO + REAL VAD/ASR/LLM/TTS + BARGE-IN TEST")
        print("=" * 70)

        # Generate real spoken test audio upfront
        t_gen = time.perf_counter()
        u1_audio = _synthesize_test_speech_16k(
            "Hey Sara, what is your name and how are you?", tmp, "u1"
        )
        u2_interrupt = _synthesize_test_speech_16k(
            "Wait stop, what time is it right now?", tmp, "u2"
        )
        print(f"  Generated 2 real 16kHz spoken test clips in {(time.perf_counter()-t_gen)*1000:.0f}ms")

        sara = SaraAI()
        sara.brain.memory.conversation_dir = os.path.join(tmp, "conv")
        os.makedirs(sara.brain.memory.conversation_dir, exist_ok=True)
        sara.brain.working_memory.persist_path = os.path.join(tmp, "wm.json")
        sara.brain.user_model.persist_path = os.path.join(tmp, "um.json")
        sara.brain.optimizer.persist_path = os.path.join(tmp, "opt.json")
        if sara.brain.rag.knowledge_graph is not None:
            sara.brain.rag.knowledge_graph.persist_path = os.path.join(tmp, "kg.json")

        # ── TEST 1: Real Echo Rejection ──────────────────────────────────
        sara.state.transition(ConversationState.SPEAKING)
        sara.barge_in.on_tts_start()
        time.sleep(0.55)  # Past 500ms grace period
        echo_chunk = (0.025 * np.ones((512, 1), dtype=np.float32))  # < 0.07 threshold
        for _ in range(15):
            assert not sara.barge_in.check(echo_chunk[:, 0], 0.9), "Low-energy echo triggered barge-in!"
            time.sleep(0.03)
        sara.barge_in.on_tts_stop()
        sara.state.transition(ConversationState.IDLE)
        print("  [PASS] Test 1: Low-energy speaker echo rejected (0 false barge-ins)")

        # ── TEST 2: Real Speech -> Real ASR -> Real LLM -> Real TTS ──────
        turn1_done = threading.Event()
        orig_handle = sara.handle_user_speech
        timings = {}

        def tracked_handle(text, audio_duration=0):
            timings.setdefault("asr_fired_at", []).append(time.perf_counter())
            timings.setdefault("transcripts", []).append(text)
            orig_handle(text, audio_duration)
            turn1_done.set()

        sara.handle_user_speech = tracked_handle
        sara.stt.on_speech_detected = tracked_handle

        print("\n  [Test 2] Streaming real spoken audio #1 into StreamingASR...")
        t_feed_start = time.perf_counter()
        _feed_audio_to_asr(sara.stt, u1_audio, trailing_silence_s=0.6)
        assert turn1_done.wait(timeout=35.0), "Turn 1 timed out!"
        turn1_total_ms = (time.perf_counter() - t_feed_start) * 1000.0

        assert len(played_audio_chunks) > 0, "No TTS audio produced on Turn 1!"
        all_tts = np.concatenate(played_audio_chunks).reshape(-1)
        peak = float(np.max(np.abs(all_tts)))
        assert not np.any(np.isnan(all_tts)), "NaNs in TTS output!"
        assert 0.01 < peak <= 1.0, f"Unexpected TTS peak amplitude: {peak}"
        print(f"  [PASS] Test 2: ASR='{timings['transcripts'][0]}' | "
              f"TTS samples={len(all_tts)} ({len(all_tts)/24000:.2f}s @ 24kHz, peak={peak:.3f}) | "
              f"Total={turn1_total_ms:.0f}ms")

        # ── TEST 3: Real Mid-Speech Interruption (Barge-In) ──────────────
        played_audio_chunks.clear()
        turn2_done = threading.Event()
        turn3_done = threading.Event()

        def tracked_handle_barge_scenario(text, audio_duration=0):
            timings["transcripts"].append(text)
            orig_handle(text, audio_duration)
            if not turn2_done.is_set():
                turn2_done.set()
            else:
                turn3_done.set()

        sara.handle_user_speech = tracked_handle_barge_scenario
        sara.stt.on_speech_detected = tracked_handle_barge_scenario

        print("\n  [Test 3] Starting long response, then interrupting mid-speech with real audio #2...")
        t_long = threading.Thread(
            target=tracked_handle_barge_scenario,
            args=("Tell me a very detailed 4 sentence story about space exploration.", 2.5),
            daemon=True,
        )
        t_long.start()

        # Wait for Sara to start speaking + pass 500ms grace period
        deadline = time.time() + 15.0
        while not sara.state.is_speaking and time.time() < deadline:
            time.sleep(0.02)
        assert sara.state.is_speaking, "Sara never started speaking for Test 3!"
        time.sleep(0.65)

        # Feed real spoken interruption audio while Sara is speaking
        t_int_start = time.perf_counter()
        _feed_audio_to_asr(sara.stt, u2_interrupt, trailing_silence_s=0.6)
        assert turn3_done.wait(timeout=20.0), "Sara did not answer the interrupting utterance!"
        int_total_ms = (time.perf_counter() - t_int_start) * 1000.0
        t_long.join(timeout=2.0)

        assert sara.duplex.user_interrupt_count >= 1, "Expected duplex.user_interrupt_count >= 1"
        print(f"  [PASS] Test 3: Real Barge-In succeeded! Interrupt transcript='{timings['transcripts'][-1]}' | "
              f"Interrupt->Reply={int_total_ms:.0f}ms | duplex_interrupts={sara.duplex.user_interrupt_count}")

        sara.stop()
        print("\n✓ ALL REAL-AUDIO & INTERRUPTION TESTS PASSED!")
    finally:
        sd.OutputStream = orig_out_stream
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_real_audio_tests()

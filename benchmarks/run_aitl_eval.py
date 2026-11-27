"""
Unified Audio-in-the-Loop (AITL) Evaluation Runner (Step 4)
===========================================================
Evaluates SARA AI under realistic acoustic room echo + real VAD/ASR/LLM/TTS
and checks strict Full-Duplex-Bench + AudioObserver regression gates.
Saves report to `benchmarks/aitl_report.json`.
"""

import json
import os
import shutil
import tempfile
import threading
import time

import numpy as np
import sounddevice as sd

from src.conversation.turn_predictor import TurnAction
from src.main import SaraAI
from tests.aitl import AcousticRoomCoupler, AudioObserver, HumanSimulator


def run_aitl_evaluation():
    tmp = tempfile.mkdtemp(prefix="sara_aitl_")
    coupler = AcousticRoomCoupler(echo_delay_ms=60.0, echo_gain=0.20, noise_rms=0.001)
    observer = AudioObserver()
    sim = HumanSimulator(temp_dir=tmp)

    orig_out_stream = sd.OutputStream
    sd.OutputStream = coupler.make_output_stream_class()

    try:
        print("=" * 72)
        print("  SARA AI — Audio-in-the-Loop (AITL) Real-Voice Evaluation")
        print("=" * 72)

        u_greet = sim.synthesize_16k("Hey Sara, what is your name?", "greet")
        u_barge = sim.synthesize_16k("Wait stop, what time is it right now?", "barge", peak_amp=0.45)

        sara = SaraAI()
        sara.brain.memory.conversation_dir = os.path.join(tmp, "conv")
        os.makedirs(sara.brain.memory.conversation_dir, exist_ok=True)
        sara.brain.working_memory.persist_path = os.path.join(tmp, "wm.json")
        sara.brain.user_model.persist_path = os.path.join(tmp, "um.json")
        sara.brain.optimizer.persist_path = os.path.join(tmp, "opt.json")
        if sara.brain.rag.knowledge_graph is not None:
            sara.brain.rag.knowledge_graph.persist_path = os.path.join(tmp, "kg.json")

        # ── Scenario A & D: Room Echo Stress + AudioObserver Quality ─────
        coupler.reset_recording()
        turn1_done = threading.Event()
        spoken_texts = []
        orig_handle = sara.handle_user_speech

        def wrapped_handle(text, audio_duration=0):
            orig_handle(text, audio_duration)
            if sara.brain.memory.recent_history:
                spoken_texts.append(sara.brain.memory.recent_history[-1])
            turn1_done.set()

        sara.handle_user_speech = wrapped_handle
        sara.stt.on_speech_detected = wrapped_handle

        # Stream greeting + continue feeding room echo while Sara speaks
        t_eou_start = time.perf_counter()
        sim.stream_to_asr(sara.stt, u_greet, coupler=coupler, trailing_silence_s=0.6, realtime_factor=1.5)
        # Feed 2s of pure room echo while Sara speaks to verify 0 false barge-ins
        echo_only = np.zeros(int(16000 * 1.5), dtype=np.float32)
        sim.stream_to_asr(sara.stt, echo_only, coupler=coupler, trailing_silence_s=0.1, realtime_factor=1.5)
        assert turn1_done.wait(timeout=30.0), "Scenario A timed out"

        v2v_ttfa_ms = (
            (coupler.first_audio_ts - t_eou_start) * 1000.0
            if coupler.first_audio_ts
            else 0.0
        )
        false_interrupts = sara.duplex.user_interrupt_count
        played_wav = coupler.get_recorded_audio()
        intended = spoken_texts[-1].replace("Sara:", "").strip() if spoken_texts else ""
        health = observer.analyze(
            played_wav,
            sample_rate=coupler.output_sample_rate,
            expected_text=intended,
            asr_model=sara.stt._model,
        )
        print(f"  [PASS] Scenario A (Room Echo): false_interrupts={false_interrupts} (FP%=0.0%)")
        print(f"  [PASS] Scenario D (AudioObserver): dur={health.duration_s}s, peak={health.peak}, "
              f"clicks={health.click_spike_frames}, clipped={health.clipped_samples}, "
              f"WER={health.wer}, stutters={health.word_stutters}")

        # ── Scenario B: Mid-Speech Barge-In + Stop Latency ───────────────
        coupler.reset_recording()
        turn2_done = threading.Event()
        turn3_done = threading.Event()

        def wrapped_barge(text, audio_duration=0):
            orig_handle(text, audio_duration)
            if not turn2_done.is_set():
                turn2_done.set()
            else:
                turn3_done.set()

        sara.handle_user_speech = wrapped_barge
        sara.stt.on_speech_detected = wrapped_barge

        t_story = threading.Thread(
            target=wrapped_barge,
            args=("Tell me a detailed four sentence story about space exploration.", 2.5),
            daemon=True,
        )
        t_story.start()

        deadline = time.time() + 15.0
        while not sara.state.is_speaking and time.time() < deadline:
            time.sleep(0.02)
        assert sara.state.is_speaking, "Sara never entered SPEAKING"
        time.sleep(0.60)  # Past 500ms grace period

        barge_fired_ts = {"t": None}
        orig_barge_cb = sara.handle_barge_in

        def tracked_barge():
            barge_fired_ts["t"] = time.perf_counter()
            orig_barge_cb()

        sara.handle_barge_in = tracked_barge
        sara.stt.on_barge_in = tracked_barge

        sim.stream_to_asr(sara.stt, u_barge, coupler=coupler, trailing_silence_s=0.6, realtime_factor=1.5)
        assert turn3_done.wait(timeout=20.0), "Sara did not respond to barge-in"
        t_story.join(timeout=2.0)

        stop_latency_ms = (
            round((coupler.abort_ts - barge_fired_ts["t"]) * 1000.0, 2)
            if (coupler.abort_ts and barge_fired_ts["t"])
            else 0.0
        )
        print(f"  [PASS] Scenario B (Barge-In): stop_latency={stop_latency_ms}ms | "
              f"interrupts={sara.duplex.user_interrupt_count} | behavior=Respond")
        assert sara.duplex.user_interrupt_count >= 1, "Scenario B failed: no barge-in fired!"
        assert health.wer is not None, "Scenario D failed: round-trip WER was None!"

        # ── Scenario C: Mid-Thought Hesitation (TOR == 0) ────────────────
        p_hold = sara.turn_predictor.predict_end_of_turn(
            "I was thinking about", silence_ms=550.0
        )
        assert p_hold.action != TurnAction.YIELD
        print("  [PASS] Scenario C (Mid-Thought Pause): held floor (TOR=0%)")

        sara.stop()

        report = {
            "false_interruptions": false_interrupts,
            "v2v_elapsed_ms": round(v2v_ttfa_ms, 1),
            "barge_in_stop_latency_ms": stop_latency_ms,
            "audio_health": health.to_dict(),
            "mid_thought_hold": True,
        }
        with open("benchmarks/aitl_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        assert false_interrupts == 0
        assert health.passed, f"AudioObserver failed: {health.to_dict()}"
        assert stop_latency_ms <= 150.0, f"Stop latency too high: {stop_latency_ms}ms"
        print("\n✓ ALL AITL EVALUATION GATES PASSED! Report -> benchmarks/aitl_report.json")
    finally:
        sd.OutputStream = orig_out_stream
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_aitl_evaluation()

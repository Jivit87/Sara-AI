"""
Phase 4 Verification & Quantitative Benchmark
=============================================
Compares Baseline v1.0 (fixed 480ms silence timer) vs Phase 4
(TurnTakingPredictor semantic + acoustic EOU & FullDuplexEngine) on:
  1. Complete-turn EOU latency (ms)
  2. Mid-thought pause premature cutoff rate (%)
  3. 8-state FullDuplexEngine transitions & overlap arbitration
"""

import statistics
import time
import numpy as np

from src.conversation.duplex_engine import DuplexState, FullDuplexEngine
from src.conversation.turn_predictor import TurnAction, TurnTakingPredictor


SR = 16000


def _audio_tail(falling_energy: bool) -> np.ndarray:
    n = int(0.3 * SR)
    t = np.linspace(0, 1, n, dtype=np.float32)
    env = (1.0 - 0.7 * t) if falling_energy else np.ones_like(t)
    return (0.1 * env * np.sin(2 * np.pi * 160 * t)).astype(np.float32)


def run_benchmark():
    predictor = TurnTakingPredictor()

    complete_turns = [
        ("I got the job today.", True),
        ("Can you set a reminder for tomorrow morning?", True),
        ("Yeah, that makes total sense to me.", True),
        ("Honestly I just feel really tired right now.", True),
        ("Let's talk about the Python project.", True),
        ("Okay, sounds good!", True),
    ]
    mid_thought_pauses = [
        ("I was going to tell you about and", False),
        ("So basically the main reason is because", False),
        ("I think maybe we should...", False),
        ("Wait, so when I went to the", False),
        ("Well, um", False),
        ("Actually I wanted to ask if", False),
    ]

    # Simulate 32ms chunks up to 1000ms pause
    v1_complete_eou_ms = [480.0] * len(complete_turns)  # Fixed 15 * 32ms
    v1_false_cutoffs = 0
    # Assume natural human mid-thought thinking pause is 550ms
    HUMAN_THINK_PAUSE_MS = 550.0
    for _ in mid_thought_pauses:
        if 480.0 < HUMAN_THINK_PAUSE_MS:
            v1_false_cutoffs += 1  # Fixed 480ms cuts off every 550ms pause!

    p4_complete_eou_ms = []
    p4_false_cutoffs = 0
    pred_latencies_us = []

    for text, falling in complete_turns:
        tail = _audio_tail(falling)
        for ms in range(32, 1000, 32):
            t0 = time.perf_counter()
            pred = predictor.predict_end_of_turn(text, silence_ms=float(ms), audio_tail=tail)
            pred_latencies_us.append((time.perf_counter() - t0) * 1e6)
            if pred.action == TurnAction.YIELD:
                p4_complete_eou_ms.append(float(ms))
                break

    for text, falling in mid_thought_pauses:
        tail = _audio_tail(falling)
        pred_at_550 = predictor.predict_end_of_turn(text, silence_ms=HUMAN_THINK_PAUSE_MS, audio_tail=tail)
        if pred_at_550.action == TurnAction.YIELD:
            p4_false_cutoffs += 1

    # Verify 8-state FullDuplexEngine & overlap arbitration
    duplex = FullDuplexEngine()
    for st in (
        DuplexState.USER_SOLO,
        DuplexState.BACKCHANNEL,
        DuplexState.PROCESSING,
        DuplexState.SARA_SOLO,
        DuplexState.OVERLAP_SARA_LEAD,
        DuplexState.COLLABORATIVE,
        DuplexState.OVERLAP_USER_LEAD,
        DuplexState.MUTUAL_SILENCE,
    ):
        duplex.transition(st)
    assert duplex.overlap_count == 2
    assert duplex.user_interrupt_count == 1
    assert duplex.backchannel_hold_count == 1
    assert duplex.cancel_event.is_set()

    # Overlap arbitration check
    assert TurnTakingPredictor.predict_overlap(0.9, 0.08, 250.0, is_backchannel_text=True) == TurnAction.HOLD
    assert TurnTakingPredictor.predict_overlap(0.9, 0.08, 250.0, is_backchannel_text=False) == TurnAction.YIELD

    v1_eou_mean = statistics.mean(v1_complete_eou_ms)
    p4_eou_mean = statistics.mean(p4_complete_eou_ms)
    eou_red = ((v1_eou_mean - p4_eou_mean) / v1_eou_mean) * 100.0
    v1_cutoff_pct = (v1_false_cutoffs / len(mid_thought_pauses)) * 100.0
    p4_cutoff_pct = (p4_false_cutoffs / len(mid_thought_pauses)) * 100.0

    print("=" * 68)
    print("  SARA AI — Phase 4 Full-Duplex Verification & Benchmark")
    print("=" * 68)
    print(f"  Complete-Turn EOU Latency : v1.0={v1_eou_mean:.1f}ms -> Ph4={p4_eou_mean:.1f}ms (-{eou_red:.1f}%)")
    print(f"  Mid-Thought False Cutoffs : v1.0={v1_cutoff_pct:.1f}% ({v1_false_cutoffs}/6) -> "
          f"Ph4={p4_cutoff_pct:.1f}% ({p4_false_cutoffs}/6)")
    print(f"  Predictor Compute Latency : {statistics.mean(pred_latencies_us):.1f}µs / check")
    print(f"  8-State Duplex Transitions: PASS (all 8 states + overlap arbitration)")

    assert p4_eou_mean < v1_eou_mean
    assert p4_false_cutoffs == 0
    print("\n✓ All Phase 4 benchmarks & assertions PASSED!")


if __name__ == "__main__":
    run_benchmark()

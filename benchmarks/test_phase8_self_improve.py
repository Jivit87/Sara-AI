"""
Phase 8 Verification & Quantitative Benchmark
=============================================
Evaluates Self-Improving System:
  1. ConversationEvaluator separation between high-quality empathetic turns vs
     robotic/verbose/repair-triggering turns
  2. AdaptiveOptimizer convergence on `max_tokens` and `question_probability`
  3. Per-turn evaluation + parameter update latency (us)
"""

import os
import shutil
import statistics
import tempfile
import time

from src.user import AdaptiveOptimizer, ConversationEvaluator


def run_benchmark():
    tmp = tempfile.mkdtemp(prefix="sara_phase8_")
    try:
        ev = ConversationEvaluator()
        opt = AdaptiveOptimizer(persist_path=os.path.join(tmp, "adaptive.json"))

        # High-quality turns: concise, natural, positive engagement + valence lift
        good_turns = [
            ("God, that must've stung. Want to talk about what happened?", "Yeah, honestly I've been replaying the whole interview in my head since noon.", -0.5, -0.1),
            ("Take a breath — one rough round doesn't erase everything you've built.", "You're right, I actually feel a bit lighter hearing that.", -0.2, 0.3),
        ]
        # Poor turns: verbose (>50 words) / robotic / repair-triggering
        long_verbose = "As an AI, I'd be happy to assist you! " + ("Here is a detailed list of tips. " * 10) + "How may I help?"
        bad_turns = [
            (long_verbose, "That's not what I meant.", 0.0, -0.3),
            (long_verbose, "No.", -0.2, -0.3),
            (long_verbose, "That's not it.", -0.2, -0.3),
        ]

        latencies_us = []
        good_scores = []
        for sr, ur, vb, va in good_turns:
            t0 = time.perf_counter()
            sc = ev.score_turn(sr, ur, vb, va)
            latencies_us.append((time.perf_counter() - t0) * 1e6)
            good_scores.append(sc.overall)

        bad_scores = []
        init_max_tok = opt.params["max_tokens"]
        init_q_prob = opt.params["question_probability"]
        for sr, ur, vb, va in bad_turns:
            t0 = time.perf_counter()
            sc = ev.score_turn(sr, ur, vb, va)
            opt.record_and_update(sc)
            latencies_us.append((time.perf_counter() - t0) * 1e6)
            bad_scores.append(sc.overall)

        opt.save()
        reloaded = AdaptiveOptimizer(persist_path=os.path.join(tmp, "adaptive.json"))
        assert reloaded.params["max_tokens"] < init_max_tok
        assert reloaded.params["question_probability"] < init_q_prob

        good_mean = statistics.mean(good_scores)
        bad_mean = statistics.mean(bad_scores)
        assert good_mean > bad_mean + 0.35

        print("=" * 68)
        print("  SARA AI — Phase 8 Self-Improving System Benchmark")
        print("=" * 68)
        print(f"  Quality Score Separation  : good={good_mean:.3f} vs bad={bad_mean:.3f}")
        print(f"  Adaptive max_tokens       : {init_max_tok} -> {reloaded.params['max_tokens']} (converged down)")
        print(f"  Adaptive question_prob    : {init_q_prob:.2f} -> {reloaded.params['question_probability']:.3f} (converged down)")
        print(f"  Eval + Update Latency     : {statistics.mean(latencies_us):.1f}µs / turn")
        print("\n✓ All Phase 8 benchmarks & assertions PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_benchmark()

"""
Phase 6 Verification & Quantitative Benchmark
=============================================
Evaluates Multimodal Perception:
  1. AmbientContext real macOS signal collection latency (with & without battery `pmset`)
  2. SaraVision on-demand visual trigger gating accuracy (8-case suite)
  3. Vision-LLM describe pipeline with mocked Groq Vision response
"""

import os
import statistics
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.vision import AmbientContext, SaraVision


def run_benchmark():
    amb = AmbientContext()

    # 1. AmbientContext latency (fast path without pmset vs with pmset)
    fast_times_ms = []
    for _ in range(10):
        t0 = time.perf_counter()
        summary = amb.render_context_summary(include_battery=False)
        fast_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert "Ambient:" in summary

    t0 = time.perf_counter()
    sig_full = amb.get_signals(include_battery=True)
    batt_ms = (time.perf_counter() - t0) * 1000.0
    assert sig_full["time_period"] in {"morning", "afternoon", "evening", "late_night"}

    # 2. Visual trigger gating (4 visual + 4 non-visual)
    cases = [
        ("What's on my screen right now?", True),
        ("Can you look at my screen and help me?", True),
        ("Read this error for me.", True),
        ("Look at this code.", True),
        ("I'm feeling stressed about tomorrow.", False),
        ("Set a reminder for 9am.", False),
        ("Tell me a story.", False),
        ("How are you today?", False),
    ]
    correct = sum(1 for q, exp in cases if SaraVision.needs_visual_context(q) == exp)
    assert correct == len(cases), f"Expected 8/8 trigger hits, got {correct}"

    # 3. Vision pipeline with temp PNG + mocked Groq Vision
    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="VS Code is open showing Python code."))]
    )
    vision = SaraVision(groq_client=mock_groq)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(b"\x89PNG\r\n\x1a\n")
        tmp_png = tf.name
    try:
        vctx = vision.capture_context(source="screen", capture_fn=lambda: tmp_png)
        assert "VS Code" in vctx.description
    finally:
        if os.path.exists(tmp_png):
            os.remove(tmp_png)

    print("=" * 68)
    print("  SARA AI — Phase 6 Multimodal Perception Benchmark")
    print("=" * 68)
    print(f"  Ambient Context (no pmset): {statistics.mean(fast_times_ms):.3f}ms / turn")
    print(f"  Ambient Context (+ pmset) : {batt_ms:.2f}ms (battery={sig_full.get('battery_pct')}%)")
    print(f"  Visual Trigger Gating     : {correct}/{len(cases)} (100.0%)")
    print(f"  Vision Describe Pipeline  : PASS ({vctx.latency_ms:.2f}ms mocked)")
    print("\n✓ All Phase 6 benchmarks & assertions PASSED!")


if __name__ == "__main__":
    run_benchmark()

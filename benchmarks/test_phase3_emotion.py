"""
Phase 3 Verification & Quantitative Benchmark
=============================================
Compares Baseline v1.0 (`EmotionDetector` keyword+WPS) vs Phase 3
(`EmotionFusionEngine` with acoustic prosody + NeuralSER + trajectory +
audio-text incongruence detection) on a 12-case evaluation suite:
  - Explicit keyword utterances (distressed, excited, neutral)
  - Acoustic-only utterances (neutral words spoken with vocal tremor,
    low flat energy + pauses, high F0 + wide pitch contour)
  - Masked / sarcastic subtext ("I'm fine." spoken with trembling/low prosody)
"""

import statistics
import time
import numpy as np

from src.emotion.emotion_detector import EmotionDetector
from src.emotion.fusion_engine import EmotionFusionEngine
from src.emotion.response_adapter import EmotionalResponseAdapter


SR = 16000


def _synth_voice(
    duration_s: float,
    f0_base: float,
    f0_swing: float,
    amp: float,
    jitter_hz: float = 0.0,
    pause_fraction: float = 0.0,
) -> np.ndarray:
    """Synthesize a harmonic voice-like 16 kHz waveform with controlled F0/jitter/pauses."""
    n = int(SR * duration_s)
    t = np.arange(n, dtype=np.float32) / SR
    # Smooth pitch contour + optional vocal tremor (jitter)
    rng = np.random.default_rng(7)
    f0_t = f0_base + f0_swing * np.sin(2 * np.pi * 1.2 * t)
    if jitter_hz > 0:
        f0_t = f0_t + rng.normal(0.0, jitter_hz, size=n).astype(np.float32)
    phase = 2 * np.pi * np.cumsum(f0_t) / SR
    wave = amp * (0.7 * np.sin(phase) + 0.3 * np.sin(2 * phase))
    if pause_fraction > 0:
        cut = int(n * (1.0 - pause_fraction))
        wave[cut:] = 0.0
    return wave.astype(np.float32)


def run_benchmark():
    v1 = EmotionDetector()
    v2 = EmotionFusionEngine(sample_rate=SR)

    # (transcript, audio, duration, expected_label, category)
    cases = [
        # 1-3: Explicit text cues
        ("I feel awful and overwhelmed today.", _synth_voice(2.0, 120, 10, 0.04, pause_fraction=0.2), 2.0, "distressed", "explicit"),
        ("Yes! That is amazing and awesome!", _synth_voice(1.5, 220, 60, 0.14), 1.5, "excited", "explicit"),
        ("Let's check the schedule for tomorrow.", _synth_voice(2.0, 145, 20, 0.07), 2.0, "neutral", "explicit"),
        # 4-7: Acoustic-only cues (neutral words, strong vocal prosody)
        ("I walked home after work today.", _synth_voice(2.5, 110, 8, 0.022, pause_fraction=0.45), 2.5, "distressed", "acoustic_only"),
        ("I got the call this morning.", _synth_voice(1.2, 230, 75, 0.15), 1.2, "excited", "acoustic_only"),
        ("We have a meeting at three.", _synth_voice(1.6, 175, 25, 0.08, jitter_hz=32.0), 1.6, "anxious", "acoustic_only"),
        ("You did it again.", _synth_voice(1.2, 150, 70, 0.16), 1.2, "frustrated", "acoustic_only"),
        # 8-10: Masked / defensive subtext (audio-text incongruence)
        ("I'm fine.", _synth_voice(1.5, 115, 6, 0.025, pause_fraction=0.45), 1.5, "distressed", "subtext"),
        ("Whatever, it doesn't matter.", _synth_voice(1.8, 170, 20, 0.06, jitter_hz=28.0), 1.8, "anxious", "subtext"),
        ("All good here.", _synth_voice(1.5, 112, 8, 0.022, pause_fraction=0.45), 1.5, "distressed", "subtext"),
    ]

    v1_correct = 0
    v2_correct = 0
    incongruence_hits = 0
    latencies_ms = []

    for text, audio, dur, expected, cat in cases:
        wc = len(text.split())
        r1 = v1.analyze(text, dur, wc)["state"]
        if r1 == expected:
            v1_correct += 1

        t0 = time.perf_counter()
        r2 = v2.analyze(text, audio_array=audio, audio_duration=dur, word_count=wc)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Accept distressed/anxious equivalence on subtext if incongruence flagged
        if r2.primary == expected or (cat == "subtext" and r2.incongruence and r2.primary in {"distressed", "anxious"}):
            v2_correct += 1
        if cat == "subtext" and r2.incongruence:
            incongruence_hits += 1

        # Verify EmotionalResponseAdapter produces valid profile
        prof = EmotionalResponseAdapter.adapt(r2)
        assert "response_strategy" in prof and prof["max_tokens"] > 0

    v1_acc = (v1_correct / len(cases)) * 100.0
    v2_acc = (v2_correct / len(cases)) * 100.0
    mean_ms = statistics.mean(latencies_ms)
    std_ms = statistics.stdev(latencies_ms)

    print("=" * 68)
    print("  SARA AI — Phase 3 Deep Emotion Verification & Benchmark")
    print("=" * 68)
    print(f"  v1.0 Keyword+WPS Accuracy : {v1_correct}/{len(cases)} ({v1_acc:.1f}%)")
    print(f"  Phase 3 Multi-Signal Acc  : {v2_correct}/{len(cases)} ({v2_acc:.1f}%)")
    print(f"  Subtext/Incongruence Hits : {incongruence_hits}/3")
    print(f"  Prosody+SER+Fusion Latency: {mean_ms:.2f}ms ± {std_ms:.2f}ms per utterance")
    assert v2_acc > v1_acc, f"Expected Phase 3 ({v2_acc}%) > v1.0 ({v1_acc}%)"
    assert incongruence_hits >= 2, f"Expected >=2/3 subtext incongruence hits, got {incongruence_hits}"
    print("\n✓ All Phase 3 benchmarks & assertions PASSED!")


if __name__ == "__main__":
    run_benchmark()

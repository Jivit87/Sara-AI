---
name: voice-audio-qa
description: Audio-in-the-Loop (AITL) QA workflow for testing SARA AI's real speech pipeline, TTS perceptual/DSP quality (clicks, gaps, WER, stutters), acoustic room echo rejection, and full-duplex barge-in stop latency.
---

# Voice & Audio QA Skill (`voice-audio-qa`)

Use this skill whenever modifying `src/audio/`, `src/stt/`, `src/tts/`, `src/conversation/`, or `src/main.py` to verify real-world audio behavior beyond mocked unit tests.

## 1. Run the Automated AITL Evaluation Suite

```bash
PYTHONPATH=. /Users/jivitrana/.sara_venv/bin/python -u benchmarks/run_aitl_eval.py
```

This runs:
- **Scenario A (Room Echo Stress)**: Routes `60ms`-delayed `OutputStream` echo back into `StreamingASR` and asserts `0` false self-interruptions.
- **Scenario B (Mid-Speech Barge-In)**: Interrupts Sara with real `16 kHz` consonant-heavy speech and measures `barge_in_stop_latency_ms` (`<= 150ms` gate) + post-interruption response.
- **Scenario C (Mid-Thought Pause)**: Verifies `TurnTakingPredictor` holds the floor on `550ms` hesitations.
- **Scenario D (AudioObserver)**: Inspects captured `24 kHz` speaker audio for clipping, NaNs, RMS click spikes, internal silence gaps, word-stutter N-grams, and round-trip `faster-whisper` WER.

## 2. Inspect Results

Read `benchmarks/aitl_report.json` and check all gates:
- `false_interruptions == 0`
- `barge_in_stop_latency_ms <= 150.0`
- `audio_health.click_spike_frames == 0` and `audio_health.clipped_samples == 0`
- `audio_health.wer <= 0.20` and `audio_health.word_stutters == 0`

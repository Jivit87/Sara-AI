# 🎙️ SARA AI — Real-World Voice & Audio-in-the-Loop (AITL) Evaluation Plan

> **Purpose**: Bridge the gap between *"all unit tests pass"* and *"works flawlessly on real speakers, microphones, room acoustics, and human interruptions."*
> **Core Idea**: Build an automated **Human-Simulating Caller + Audio-Understanding Observer** connected via **Audio-in-the-Loop (AITL)** loopback, perceptual TTS evaluators (**UTMOS / DNSMOS**), DSP artifact detectors, and **Full-Duplex-Bench** latency/interruption telemetry.

---

## 1. Why "Code Tests Pass" ≠ "Real-World Voice Works"

During live testing of SARA AI on macOS, every single bug that hurt real-world usability passed standard mocked unit tests:

| Real-World Failure Mode | Why Unit Tests Missed It | Real-World Root Cause |
|---|---|---|
| **Inter-clause `trrr` audio stutter** | Mocked `sd.play()` is a no-op | `sd.play()` closed & reopened CoreAudio `OutputStream` on every clause |
| **3.1s dead air before LLM** | Mocked TTS returns in `<1ms` | `play_thinking_sound()` made a blocking cloud Edge-TTS call before Groq started |
| **Barge-in never firing on real speech** | Sine-wave tests have constant RMS | Real human consonants (`t, s, p`) and word gaps dip RMS for 3–5 frames, resetting `BargeInDetector` |
| **Sara interrupting herself** | No speaker-to-mic acoustic coupling | MacBook speaker echo has 40–100ms room delay (>8ms NLMS taps) & triggers `Silero-VAD` |
| **Voice timbre changing mid-session** | No CoreAudio hardware state | Opening a 16 kHz `InputStream` switches Bluetooth headphones into 16 kHz HFP call mode |

**Conclusion**: Testing a voice companion requires **real waveforms, real-time clocks, acoustic room/echo coupling, and an Audio Observer that inspects what actually came out of the speaker.**

---

## 2. Target Architecture: Audio-in-the-Loop (AITL) Test Harness

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    AUTOMATED VOICE QA HARNESS (AITL)                        │
│                                                                             │
│  ┌─────────────────────────┐       ┌─────────────────────────────────────┐  │
│  │  HUMAN-VOICE SIMULATOR  │       │  ACOUSTIC ROOM & ECHO COUPLER       │  │
│  │  • Multi-voice TTS/clips│──────▶│  • Mic = UserSpeech + RIR(SpeakerOut)│  │
│  │  • Fillers/pauses/noise │       │  • Simulates 40–100ms room delay     │  │
│  │  • Timed barge-in events│       │  • Optional BlackHole 2ch loopback  │  │
│  └─────────────────────────┘       └──────────────────┬──────────────────┘  │
│                                                       │ 16 kHz PCM          │
│                                                       ▼                     │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         SARA AI (REAL STACK)                          │  │
│  │  InputStream ─▶ AEC ─▶ Silero-VAD ─▶ StreamingASR ─▶ Brain ─▶ OutStream│  │
│  └────────────────────────────────────────────────────┬──────────────────┘  │
│                                                       │ Captured 24 kHz WAV │
│                                                       ▼                     │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                    AUDIO-UNDERSTANDING OBSERVER                       │  │
│  │  1. DSP Artifact Check   : clicks/pops, clipping, >60ms gap stutters  │  │
│  │  2. Perceptual MOS       : UTMOS (1–5) + DNSMOS (SIG / BAK / OVRL)    │  │
│  │  3. Round-Trip ASR + WER : Whisper on played WAV vs intended text     │  │
│  │  4. Full-Duplex Metrics  : V2V latency, Stop latency, TP% / FP% / TOR │  │
│  │  5. Behavioral Judge     : Respond / Resume / Off-target / Silent     │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Research Basis

1. **Audio-in-the-Loop (AITL) & BlackHole Virtual Routing**:
   - Route test audio through **BlackHole 2ch** (macOS zero-latency virtual audio driver) or a software Acoustic Room Coupler so `SaraAI` runs with zero code mocks while maintaining clock synchronization (`512`-sample fixed blocks, locked `16 kHz`/`24 kHz` rates).
2. **Perceptual TTS & Artifact Evaluation**:
   - **UTMOS** (`tarepan/SpeechMOS`): SSL-based MOS predictor (1.0–5.0) correlating strongly with human naturalness judgments.
   - **DNSMOS (P.835 / P.808)**: Evaluates Signal Quality (`SIG`), Background Noise (`BAK`), and Overall Quality (`OVRL`).
   - **Round-Trip Intelligibility (`WER` + N-gram stutter check)**: Run `faster-whisper` / Whisper on the *captured speaker WAV* vs. the LLM's intended text (`jiwer`), catching skipped words, cutoffs, or repeated-word loops.
   - **DSP Click/Gap Detector**: Frame-by-frame RMS transient spike detection (`> 5×` rolling median) and silence-gap detection (`> 60ms` unintended mid-utterance gaps between clauses).
3. **Full-Duplex-Bench (v1–v3) & VoiceBench Metrics**:
   - **Voice-to-Voice (V2V) Latency**: User EOU timestamp → first non-silent audio frame on `OutputStream`.
   - **Stop Latency (Barge-In)**: Onset of user interruption → `OutputStream` energy drops to zero (`< 150ms` target).
   - **Interruption Recall (`TP%`) vs. False Interruption Rate (`FP%`)**: Valid interruptions caught vs. speaker echo / coughs / background noise falsely stopping Sara.
   - **Takeover Rate (`TOR`)**: On mid-thought pauses (*"Wait, um..."*), Sara should hold/backchannel rather than seize the floor prematurely.
   - **Post-Interruption Behavior Label**: Automated judge classifies Sara's reply as `Respond` (addressed interruption), `Resume` (ignored interruption), `Off-target`, or `Silent`.

---

## 4. Phased Implementation Plan

### Step 1 — Acoustic Room & Loopback Driver (`tests/aitl/audio_coupler.py`)
- Implement a dual-mode audio harness:
  1. **Software Acoustic Coupler** (CI/headless-safe): Captures `OutputStream` audio in real time, convolves it with a configurable Room Impulse Response (`40–100ms` delay, `0.15–0.45` echo gain), mixes it with simulated user speech + ambient noise, and feeds `StreamingASR.audio_callback()`.
  2. **BlackHole 2ch Hardware Loopback** (macOS live driver check): Optional `BLACKHOLE_TEST=1` mode routing audio through real CoreAudio virtual devices to catch sample-rate / buffer-size / driver-reopen bugs.

### Step 2 — Audio-Understanding Observer (`tests/aitl/audio_observer.py`)
- Analyze every captured TTS output WAV:
  - **DSP Health**: `peak_amplitude`, `clipping_count`, `click_spike_frames`, `inter_clause_gap_ms`, `nan_count`.
  - **Round-Trip ASR**: Transcribe played audio with `faster-whisper`, compute `WER` against `result["spoken"]`, and detect word-level stutters (`w[i] == w[i+1]`).
  - **Perceptual Quality**: Optional `UTMOS` / `DNSMOS` scorer (with graceful fallback to spectral flatness + SNR when `SpeechMOS` isn't cached).

### Step 3 — Human-Simulating Multi-Scenario Caller (`tests/aitl/human_simulator.py`)
- Generate/replay realistic human test scenarios:
  - **Scenario A (Echo Stress)**: Loud Sara speech (`0.8` amplitude) + 60ms room echo → verify `0%` self-interruption (`FP% == 0`).
  - **Scenario B (Mid-Speech Barge-In)**: Interrupt Sara at `t = 0.6s, 1.2s, 2.0s` with natural consonant-heavy speech (*"Wait stop, change that to 5pm"*) → verify `Stop Latency < 150ms`, `TP% >= 95%`, and `Behavior == Respond`.
  - **Scenario C (Mid-Thought Hesitation)**: *"I was thinking... [550ms pause] ...maybe tomorrow"* → verify Sara holds the floor (`TOR == 0` during pause).
  - **Scenario D (Noisy Room & Whispering)**: Add `-15 dB` pink noise + quiet speech (`RMS ~ 0.02`) → verify `WER` and emotion stability.
  - **Scenario E (Multi-Clause Streaming Continuity)**: Long 4-clause response → verify `0` clicks and `inter_clause_gap_ms < 40ms`.

### Step 4 — Latency & Regression Gate (`benchmarks/run_aitl_eval.py`)
- Produce `benchmarks/aitl_report.json` with strict pass/fail gates:
  - `V2V_TTFA_p50 <= 1200ms` (with local TTS target `< 450ms`)
  - `BargeIn_Stop_Latency_p95 <= 150ms`
  - `False_Interruption_Rate <= 5%`
  - `Interruption_Recall >= 95%`
  - `RoundTrip_TTS_WER <= 0.12`
  - `Click_Spikes == 0` and `Clipped_Samples == 0`

### Step 5 — Reusable Agent Skill (`voice-audio-qa`)
- Package a local skill at `.agents/skills/voice-audio-qa/SKILL.md` that instructs the coding agent on:
  1. How to run `run_aitl_eval.py` against any voice/audio change
  2. How to inspect captured WAVs, UTMOS/WER/click reports, and latency percentiles
  3. How to diagnose CoreAudio, VAD, Barge-In, and AEC regressions automatically before shipping.

---

*Next Action*: Implement Step 1–5 incrementally, starting with `tests/aitl/audio_observer.py` and `tests/aitl/audio_coupler.py`, then `benchmarks/run_aitl_eval.py` and the `voice-audio-qa` skill.

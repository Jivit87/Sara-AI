# Phase 1 — The Neural Voice Engine (Latency Annihilation)

> **Priority**: 🔴 P0  
> **Status**: ✅ Completed  
> **Goal**: Crush end-to-end voice latency from ~1.5–3.5 s down to < 500 ms using streaming ASR, streaming conversational TTS, LLM ↔ TTS dual-streaming, and Neural AEC.

---

## 1. Baseline Audit

- **STT (`src/stt/speech_recognizer.py`)**: Uses `faster-whisper` (`small`, CPU `int8`), batch-transcribing after a fixed 480 ms silence window (`silence_required = 15`). ~400 ms+ per utterance, no partial transcripts.
- **TTS (`src/tts/voice_generator.py`)**: Uses Kokoro-82M ONNX (weights `kokoro-v0_19.onnx` missing in repo → falls back to `edge-tts` cloud synthesis). Synthesizes full sentences before playback (~300–500 ms+ TTFA).
- **Audio Frontend**: No Acoustic Echo Cancellation (`DTLN-aec`) or neural noise suppression (`DeepFilterNet`); relies on energy + VAD thresholds in `BargeInDetector`.

---

## 2. Research Basis

- **Moonshine** (arXiv:2410.15608): RoPE-based variable-length streaming ASR, ~5× lower compute on short segments, ~50 ms TTFT.
- **Apple Silicon MLX Stack** (`mlx-whisper`, `mlx-audio`): Zero-copy unified memory inference on M-series Macs.
- **Sesame CSM-1B / F5-TTS (arXiv:2410.06885) / CosyVoice 2**: Context-aware & flow-matching streaming TTS with 100–180 ms TTFA.
- **DTLN-aec & DeepFilterNet**: Sub-1 ms neural AEC using far-end TTS reference signal + real-time dereverberation.

---

## 3. Implementation Plan

1. **Streaming ASR (`src/stt/streaming_asr.py`)**:
   - Implement `StreamingASR` supporting Moonshine ONNX / `mlx-whisper` with fallback to `faster-whisper`.
   - Emit `TranscriptEvent(text, is_final, confidence, latency_ms)` incrementally.
2. **Dual-Streaming TTS (`src/tts/streaming_tts.py`)**:
   - Accept LLM token stream directly, flush at prosodic clause boundaries (`,`, `;`, `.`, `!`, `?`, `—`) rather than waiting for full sentences.
   - Support `mlx-audio` / Kokoro ONNX (download or configure weights) / Edge-TTS fallback.
3. **Neural Audio Frontend (`src/audio/aec.py`)**:
   - Far-end TTS reference ring buffer + DTLN-aec ONNX runner + DeepFilterNet denoising.

---

## 4. Evaluation Metrics

- STT Time-to-First-Token (TTFT) and Word Error Rate (WER) on short/medium utterances.
- TTS Time-to-First-Audio (TTFA) at clause-boundary vs. sentence-boundary streaming.
- Echo Return Loss Enhancement (ERLE) & false barge-in rate during simultaneous playback.

# Phase 1 — The Neural Voice Engine (Latency Annihilation)

> **Priority**: 🔴 P0
> **Status**: ⏳ Pending (after Phase 0)
> **Goal**: Crush end-to-end latency from ~2s down to <500ms

---

## What We're Doing

Replace the batch-mode voice pipeline with streaming components that overlap execution:

1. **Streaming ASR**: Replace Faster-Whisper batch transcription with Moonshine/MLX-Whisper for real-time partial transcripts
2. **Streaming TTS**: Replace Kokoro-82M batch synthesis with F5-TTS/CSM-1B/MLX-Audio for token-level audio streaming
3. **LLM ↔ TTS Dual Streaming**: Feed LLM tokens directly to TTS at clause boundaries instead of full sentences

## Research Papers

| Paper | Key Contribution |
|-------|-----------------|
| Moonshine (arXiv:2410.15608) | RoPE-based streaming ASR, 5× faster than Whisper on short segments |
| F5-TTS (arXiv:2410.06885) | DiT flow-matching TTS with zero-shot cloning |
| CSM-1B (Sesame, 2025) | Llama + Mimi RVQ context-aware conversational TTS |
| CosyVoice 2 / Qwen3-TTS (2025) | Sub-100ms TTFA streaming TTS |
| MLX-Audio (Apple, 2025) | Native Apple Silicon TTS/ASR with unified memory |

## Sub-Tasks

### 1.1 Streaming ASR (Moonshine / MLX-Whisper)
- Replace `SpeechRecognizer` with streaming engine
- Emit partial transcripts as user speaks
- Enable semantic endpointing from partial text
- Target: ~50ms time-to-first-token

### 1.2 Streaming TTS (F5-TTS / CSM-1B / MLX-Audio)
- Replace Kokoro-82M batch synthesis
- Accept text chunks, emit audio chunks
- Emotion-adaptive prosody control
- Target: ~100–180ms TTFA

### 1.3 LLM ↔ TTS Dual Streaming
- Feed LLM tokens to TTS at clause boundaries (not sentence boundaries)
- Play first audio chunk while rest is still generating
- Target: ~330ms total time-to-first-audio

### 1.4 Neural AEC + Denoising
- DTLN-aec for echo cancellation (<1ms per frame)
- DeepFilterNet for noise suppression
- Use TTS output as far-end reference signal

## Expected Impact

| Metric | Before | Expected After |
|--------|--------|----------------|
| ASR latency per utterance | ~400ms (batch) | ~50ms (streaming) |
| TTS TTFA | ~300–500ms | ~100–180ms |
| End-to-end response latency | ~2630ms | ~330ms |
| Improvement | — | **~87% faster** |

## Verification Criteria

- [ ] Partial transcripts arrive within 50ms of speech
- [ ] First audio plays within 330ms of user finishing speech
- [ ] Voice quality subjectively matches or exceeds Kokoro-82M
- [ ] AEC prevents Sara's voice from triggering false speech detection

---

*Phase 1 of SARA God-Level Improvements*

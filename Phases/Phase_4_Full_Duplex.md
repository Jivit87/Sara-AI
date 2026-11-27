# Phase 4 — Full-Duplex Conversation (She Speaks Like a Human)

> **Priority**: 🟢 P2
> **Status**: ✅ Completed
> **Goal**: True full-duplex conversation with neural turn-taking prediction

---

## What We're Doing

1. **Semantic Turn Detection**: Replace fixed 480ms timer with VAP/Smart-Turn
2. **Parallel Audio Streams**: Listen while speaking via dual-stream architecture
3. **Overlap-Aware State Machine**: 8-state model for concurrent speech
4. **Neural Backchannel Generation**: "mm-hmm" without stopping speech

## Research Papers

| Paper | Key Contribution |
|-------|-----------------|
| Moshi (arXiv:2410.00037) | Full-duplex speech-to-speech with inner monologue |
| VAP / SAM-VAP (NeurIPS) | Continuous turn prediction over 2-second future window |
| LiveKit Turn Detector v1.1 (2025–2026) | Semantic + acoustic endpointing |

## Expected Impact

| Metric | Before | Expected After |
|--------|--------|----------------|
| Turn detection | Fixed 480ms silence | Semantic + acoustic prediction |
| False interruption rate | ~15–20% | <5% |
| End-of-turn latency | 480ms | ~200ms |
| Duplex mode | Half-duplex | Full-duplex |

---

*Phase 4 of SARA God-Level Improvements*

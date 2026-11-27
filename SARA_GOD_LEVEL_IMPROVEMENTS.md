# 🧬 SARA AI — God-Level Improvement Blueprint

> **From Good to Groundbreaking: A Research-Driven Roadmap to Make SARA the Most Advanced Open-Source Voice AI Companion**

---

## 📋 Table of Contents

1. [Current Architecture Audit](#1-current-architecture-audit)
2. [Phase 1 — The Neural Voice Engine](#phase-1--the-neural-voice-engine-latency-annihilation)
3. [Phase 2 — Cognitive Memory Architecture](#phase-2--cognitive-memory-architecture-she-never-forgets)
4. [Phase 3 — Deep Emotion Intelligence](#phase-3--deep-emotion-intelligence-she-actually-feels)
5. [Phase 4 — Full-Duplex Conversation](#phase-4--full-duplex-conversation-she-speaks-like-a-human)
6. [Phase 5 — Agentic Capabilities](#phase-5--agentic-capabilities-she-does-things)
7. [Phase 6 — Multimodal Perception](#phase-6--multimodal-perception-she-sees-and-hears)
8. [Phase 7 — User Modeling & Theory of Mind](#phase-7--user-modeling--theory-of-mind-she-knows-you)
9. [Phase 8 — Self-Improving System](#phase-8--self-improving-system-she-evolves)
10. [Phase 9 — Evaluation Benchmarks & Safety Calibration](#phase-9--evaluation-benchmarks--safety-calibration)
11. [The God-Level Architecture](#the-god-level-architecture)
12. [Research Paper References](#research-paper-references)
13. [Implementation Priority Matrix](#implementation-priority-matrix)

---

## 1. Current Architecture Audit

### What SARA Currently Has (Solid Foundation)

```
🎤 Mic → Silero VAD → Faster-Whisper STT → Keyword Emotion Detection
    → Groq/Llama-3.3-70B LLM + ChromaDB RAG → Kokoro-82M TTS → 🔊 Speaker
```

| Component | Current Implementation | Grade | Bottleneck |
|---|---|---|---|
| **VAD** | Silero-VAD with hysteresis (0.85/0.30) | ✅ B+ | Solid, but no acoustic echo cancellation |
| **STT** | Faster-Whisper `small` on CPU (int8) | ⚠️ C+ | Chunk-based, not streaming; ~400ms latency per utterance |
| **Emotion** | Keyword matching + speech pace (WPS) | ❌ D | No audio-level SER; misses tone, pitch, prosody entirely |
| **LLM** | Groq Cloud (Llama-3.3-70B) with streaming | ✅ A- | Good speed, but no multi-turn chat history in API calls |
| **RAG** | ChromaDB + BM25 + RRF + CRAG (disabled for speed) | ⚠️ B- | All advanced features disabled; no knowledge graph; flat retrieval |
| **Memory** | JSON/Markdown session log + recent buffer | ❌ D+ | No tiered memory, no consolidation, no episodic recall |
| **TTS** | Kokoro-82M ONNX (batch, not streaming) | ⚠️ C+ | Full sentence synthesis before playback; no token-level streaming |
| **Conversation** | State machine + barge-in + backchannel | ✅ B+ | Good design, but half-duplex; can't listen while speaking natively |
| **Agentic** | None | ❌ F | Cannot execute actions, search web, set reminders, or use tools |
| **Multimodal** | None | ❌ F | No vision, no screen awareness |

### The Core Problems (Verified Against Codebase)

1. **Latency Budget Violation (Hidden Blocking Calls)**: In `src/main.py`, `self.brain.rag.remember()` runs **synchronously** before `generate_response_streaming()`. Each `remember()` call triggers two blocking Groq LLM calls (`_generate_context_prefix` + `_extract_metadata`) plus a full `BM25Okapi` index rebuild — adding 1–2+ seconds of dead air before Sara even begins thinking.
2. **Fixed Silence-Timer Endpointing**: `src/stt/speech_recognizer.py` uses a fixed `silence_required = 15` (~480ms) timer. Mid-sentence thinking pauses trigger premature cutoffs, while short answers wait unnecessarily.
3. **Emotion is Blind**: Keyword matching in `src/emotion/emotion_detector.py` catches `"sad"` but misses a cracking voice, a heavy sigh, or rushed anxious speech.
4. **Memory is Amnesia & Lacks Temporal Versioning**: `SaraBrain` only passes `[system_prompt, context_prompt, user_input]` (no multi-turn `messages` array), and ChromaDB has no temporal validity windows or consolidation.
5. **Half-Duplex & No Neural AEC**: Cannot truly listen and speak simultaneously; `BargeInDetector` relies on energy (`0.03`) + VAD (`0.7`) thresholds rather than reference-signal echo cancellation.
6. **Missing Local TTS Weights**: `src/models/kokoro/kokoro-v0_19.onnx` is not present in the repo, causing fallback to cloud `edge-tts` unless downloaded.
7. **Zero Agency**: Can't DO anything for the user — no tools, no actions, no world interaction.

---

## Phase 1 — The Neural Voice Engine (Latency Annihilation)

> **Goal**: Crush end-to-end latency from ~2s down to <500ms. Make conversation feel instantaneous.

### 1.1 Replace Faster-Whisper with Moonshine / MLX-Native ASR (Streaming ASR)

**Research Basis**:
- *Moonshine: Speech Recognition for Live Transcription and Voice Commands* (arXiv:2410.15608)
- **Apple Silicon MLX Stack** (`mlx-audio`, `mlx-whisper`): Exploits Apple's Unified Memory Architecture on M-series Macs with zero CPU↔GPU copy overhead.

| | Current (Faster-Whisper) | Proposed (Moonshine / MLX) |
|---|---|---|
| Architecture | Encoder-Decoder, fixed 30s chunks | Encoder-Decoder + RoPE, variable-length |
| Latency | ~400ms per utterance (batch) | ~50ms time-to-first-token (streaming) |
| Compute | 5x heavier on short segments | Optimized for real-time on Apple Silicon (ONNX / MLX) |
| Streaming | Simulated (chunk-and-pray) | Native token-by-token emission |

```python
# PROPOSED: Streaming ASR with Moonshine (ONNX / MLX on Apple Silicon)
class StreamingASR:
    """Real-time streaming speech recognition using Moonshine.
    
    Emits partial transcripts as the user speaks, enabling:
    - Instant emotion detection on partial speech
    - Semantic turn-taking (know what they're saying before they finish)
    - Sub-50ms time-to-first-token on Apple Silicon
    """
    def __init__(self):
        # Use ONNX/MLX backend for Apple Silicon (e.g., usefulsensors/moonshine-onnx)
        self.model = MoonshineOnnxModel(model_name="moonshine/base")
        self.partial_transcript = ""
        
    async def stream_transcribe(self, audio_chunk):
        """Yield partial transcripts as audio streams in."""
        partial = self.model.transcribe_chunk(audio_chunk)
        self.partial_transcript += partial
        yield TranscriptEvent(
            text=self.partial_transcript,
            is_final=False,
            confidence=partial.confidence
        )
```

**Alternative (GPU path)**: NVIDIA Parakeet-TDT 1.1B — tops ASR leaderboards with native token-stream emission, but requires NVIDIA GPU.

### 1.2 Upgrade TTS to Conversational Speech Models (CSM-1B / F5-TTS / CosyVoice 2)

**Research Basis**:
- *Sesame Conversational Speech Model (CSM-1B)* (2025) — Couples a Llama backbone with Mimi RVQ audio codes, conditioning on **both text and historical conversational audio context** to solve the "one-to-many" prosody problem (laughter, breathing, socio-emotional cadence).
- *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* (arXiv:2410.06885)
- *CosyVoice 2 / Qwen3-TTS / Orpheus TTS / Dia* (2025) — Dual-stream FSQ/discrete-codebook TTS with sub-100ms–180ms TTFA.

| | Current (Kokoro-82M) | Proposed (CSM-1B / F5-TTS / MLX-Audio) |
|---|---|---|
| Architecture | ONNX batch synthesis | Context-aware Llama+Mimi RVQ (CSM-1B) or DiT Flow-Matching (F5-TTS) |
| Voice Quality | Good but isolated per sentence | Conversational prosody conditioned on prior turns |
| Zero-Shot Cloning | ❌ No | ✅ Yes (3-second reference audio) |
| Streaming | ❌ Full sentence only | ✅ Dual-streaming / token-level audio streaming |
| TTFA | ~300ms (full sentence) | ~100–180ms (first audio chunk) |
| Emotion in Voice | ❌ Flat | ✅ Natural laughs, pauses, emotional inflection |

> **Apple Silicon Fast Path**: `mlx-audio` natively supports `mlx-community/csm-1b`, `Qwen3-TTS-12Hz-0.6B`, and `Kokoro` in 4-bit/8-bit quantization locally on M-series Macs with zero cloud latency.

```python
# PROPOSED: Streaming TTS with dual-streaming
class StreamingTTS:
    """Accept LLM tokens as they arrive, emit audio chunks immediately.
    
    No more waiting for full sentences. Each clause generates audio
    while the next clause is still being generated by the LLM.
    """
    async def stream_speak(self, token_stream):
        buffer = ""
        async for token in token_stream:
            buffer += token
            # Flush at natural prosodic boundaries (clauses, not sentences)
            if self._is_prosodic_break(buffer):
                audio_chunk = await self.synthesize_chunk(buffer)
                yield audio_chunk  # Play immediately
                buffer = ""
```

### 1.3 Implement LLM ↔ TTS Dual-Streaming Pipeline

**The key insight**: Don't wait for a full sentence. Stream LLM tokens directly into TTS synthesis at clause boundaries.

```
CURRENT (Serial):
  User speaks ──→ [STT 400ms] ──→ [LLM 600ms] ──→ [TTS 500ms] ──→ Audio
  Total: ~1500ms minimum

PROPOSED (Pipelined):
  User speaks ──→ [Streaming STT ──→ Streaming LLM ──→ Streaming TTS]
                   ↓ partial text    ↓ token stream     ↓ audio chunks
                   (50ms)            (100ms TTFT)        (180ms TTFA)
  Total: ~330ms to first audio
```

### 1.4 Neural Acoustic Echo Cancellation (DTLN-aec) & Speech Enhancement (DeepFilterNet)

Currently, barge-in detection uses energy + VAD thresholds to filter Sara's own voice from the microphone. This is fragile.

**Research Basis**:
- **DTLN-aec** (*Dual-Signal Transformation LSTM Network for AEC*): Top-3 Microsoft AEC Challenge architecture. Runs in `<1ms` per 8–20ms frame on macOS via CoreML/TFLite/ONNX using the TTS output as a far-end reference signal.
- **DeepFilterNet** (`libDF` Rust backend): Real-time noise suppression and dereverberation with Real-Time Factor (RTF) `<0.2` on a single CPU thread.

```python
# PROPOSED: Neural AEC + Noise Suppression
class NeuralAudioFrontend:
    """Remove Sara's own voice (AEC) and background noise (DeepFilterNet).
    
    Uses the known TTS output as a far-end reference signal for DTLN-aec,
    followed by DeepFilterNet for dereverberation and noise suppression.
    """
    def __init__(self):
        self.reference_buffer = RingBuffer(max_seconds=2.0)
        self.aec = DTLNAecRunner(model="dtln_aec_256.onnx")
        self.denoiser = DeepFilterNetRunner()
    
    def process(self, mic_signal, reference_signal):
        """Returns clean, echo-free mic signal for VAD/ASR."""
        echo_cancelled = self.aec.process_frame(mic_signal, reference_signal)
        return self.denoiser.enhance(echo_cancelled)
```

---

## Phase 2 — Cognitive Memory Architecture (She Never Forgets)

> **Goal**: Replace flat RAG with a tiered, cognitively-inspired memory system. Sara should remember your birthday, your dog's name, and that you were stressed about a job interview three weeks ago.

### Research Basis
- *MemGPT: Towards LLMs as Operating Systems* (arXiv:2310.08560) — now operationalized as **Letta**
- *Sleep-time Compute: Beyond Inference Scaling at Test-time* (Letta, Apr 2025) — Background offline consolidation cuts test-time compute by **~5×** and boosts stateful reasoning accuracy by **13–18%**.
- *HippoRAG 2* (ICML 2025) — Neurobiologically inspired hippocampal-neocortex indexing using dual-node (passage + entity/phrase) graphs + **Personalized PageRank (PPR)** for multi-hop associative recall without losing atomic fact precision.
- *Zep / Graphiti* (2025) — Temporally-aware knowledge graph with **bi-temporal validity windows** (*valid-time* and *transaction-time*) to invalidate outdated facts without losing historical trace.
- *Mem0: The Memory Layer for Personalized AI* (mem0.ai, 2025)
- *LongMemEval* & *LoCoMo* (2025) — Long-horizon conversational memory benchmarks.
- Anthropic's Contextual Retrieval (Sep 2024)

### 2.1 Three-Tier Memory Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     TIER 1: WORKING MEMORY                       │
│    (Always in system prompt — updated in real-time by Sara)      │
│                                                                  │
│  ┌─────────────────────┐  ┌──────────────────────────────────┐  │
│  │ User Core Profile   │  │ Current Emotional State          │  │
│  │ • Name: [learned]   │  │ • Mood: stressed                 │  │
│  │ • Preferences       │  │ • Energy: low                    │  │
│  │ • Communication     │  │ • Context: job deadline          │  │
│  │   style             │  │ • Last emotion shift: 5min ago   │  │
│  └─────────────────────┘  └──────────────────────────────────┘  │
│  ┌─────────────────────┐  ┌──────────────────────────────────┐  │
│  │ Active Topics       │  │ Relationship State               │  │
│  │ • Job interview     │  │ • Trust level: high              │  │
│  │ • Mom's health      │  │ • Rapport phase: comfortable     │  │
│  │ • Python project    │  │ • Boundaries: respects privacy   │  │
│  └─────────────────────┘  └──────────────────────────────────┘  │
├──────────────────────────────────────────────────────────────────┤
│                   TIER 2: EPISODIC MEMORY                        │
│       (Searchable database of past interactions & events)        │
│                                                                  │
│  ChromaDB + Knowledge Graph + Temporal Index                     │
│  • "Nov 20: User was excited about getting a puppy named Luna"   │
│  • "Nov 15: User had a panic attack about finals"                │
│  • "Nov 8: User mentioned sister's wedding in January"           │
│  • Each memory tagged: [timestamp, emotion, importance, topic]   │
├──────────────────────────────────────────────────────────────────┤
│                   TIER 3: SEMANTIC MEMORY                        │
│          (Compressed long-term facts & knowledge)                │
│                                                                  │
│  Knowledge Graph (NetworkX / Neo4j-lite)                         │
│  • User → has_pet → Luna (puppy, golden retriever)               │
│  • User → works_at → TechStartup (stressed about deadlines)     │
│  • User → sister → getting married January                       │
│  • User → preference → hates small talk, loves deep convos      │
│  • User → fear → public speaking                                 │
└──────────────────────────────────────────────────────────────────┘
```

### 2.2 Memory Consolidation Engine (Mimics Human Sleep)

```python
class MemoryConsolidator:
    """Run at session end or on schedule.
    
    Mimics human memory consolidation during sleep:
    1. Episodic → Semantic: Extract durable facts from raw conversations
    2. Deduplication: Merge conflicting memories (user changed jobs)
    3. Importance decay: Gradually fade trivial memories
    4. Emotional amplification: Emotionally significant memories persist longer
    
    Based on: Complementary Learning Systems theory (McClelland et al.)
    """
    
    async def consolidate(self, session_episodes: list):
        # Step 1: Extract facts from episodes
        facts = await self.llm_extract_facts(session_episodes)
        
        # Step 2: Check for contradictions with existing semantic memory
        for fact in facts:
            existing = self.knowledge_graph.query(fact.subject, fact.predicate)
            if existing and existing != fact.object:
                # Contradiction! User updated something
                self.knowledge_graph.update(fact, reason="user_correction")
                self.log_belief_update(old=existing, new=fact)
        
        # Step 3: Score importance (emotional weight × recency × frequency)
        for episode in session_episodes:
            episode.importance = (
                episode.emotional_intensity * 0.4 +
                episode.recency_score * 0.3 +
                episode.reference_count * 0.3
            )
        
        # Step 4: Prune low-importance, old episodes
        self.episodic_store.prune(
            max_age_days=90,
            min_importance=0.2,
            keep_emotionally_significant=True
        )
```

### 2.3 HippoRAG 2 + Temporal GraphRAG (Graphiti-Style Validity Windows)

**Research Basis**:
- *HippoRAG 2* (2025) — Unifies dense vector search and sparse entity graphs via **Personalized PageRank (PPR)** across passage nodes and phrase/entity nodes.
- *Zep / Graphiti* (2025) — Attaches `valid_from` / `valid_to` (valid-time) and `recorded_at` (transaction-time) to every graph edge, solving **biographical lag** when a user's job, city, or feelings change.

Replace flat vector search with a hybrid:
- **Vector Store** (ChromaDB) → "Find memories semantically similar to X"
- **Temporal Knowledge Graph** (NetworkX + validity windows) → "Where does the user work *now* vs *last year*?"
- **Associative PPR** (HippoRAG 2) → Bridge multi-hop memories across Session 1 and Session 35
- **Async Background Ingestion** → Never block the voice loop with `rag.remember()` LLM calls!

```python
class HybridMemoryRetriever:
    """Combines three retrieval strategies based on query type."""
    
    def retrieve(self, query, query_type="auto"):
        if query_type == "relational" or self._is_relational(query):
            # "Tell me about their family" → Graph traversal
            return self.knowledge_graph.traverse(query)
        elif query_type == "temporal" or self._is_temporal(query):
            # "What did we talk about yesterday?" → Temporal index
            return self.temporal_index.query(query)
        else:
            # "How are they feeling about work?" → Vector similarity
            return self.vector_store.search(query)
```

---

## Phase 3 — Deep Emotion Intelligence (She Actually Feels)

> **Goal**: Replace keyword matching with neural speech emotion recognition. Sara should detect sadness from a voice crack, anxiety from rushed speech, and joy from laughter — not just from the word "sad".

### Research Basis
- *emotion2vec: Universal Emotion Representation* (arXiv:2312.15185)
- *HYFuse: Hybrid Compression-Representation Fusion for SER* (INTERSPEECH 2025)
- *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing* (Microsoft)

### 3.1 Multi-Signal Emotion Pipeline

```
CURRENT:
  Text → keyword_match("sad") → "distressed"     (misses 70% of emotions)

PROPOSED:
  ┌──────────────────────────────────────────────────────────────┐
  │                MULTI-SIGNAL EMOTION FUSION                   │
  │                                                              │
  │  Audio Signal ──→ emotion2vec ──→ [angry, sad, happy, ...]   │
  │       │                                     │                │
  │       ├──→ Prosody Analyzer ──→ [pitch_var,  │                │
  │       │    (F0 contour,         energy,      │                │
  │       │     speech rate,        rhythm]      │                │
  │       │     pause patterns)                  │                │
  │       │                                      ▼                │
  │  Text ──→ Sentiment + Subtext ──→ ┌──────────────────┐      │
  │            Analyzer                │  FUSION ENGINE   │      │
  │                                    │  (Weighted Vote) │      │
  │  Context ──→ Emotional            │                  │      │
  │               Trajectory ──→      └────────┬─────────┘      │
  │               (was happy,                  │                 │
  │                now quiet)                   ▼                 │
  │                               ┌──────────────────────┐       │
  │                               │ Emotional State:     │       │
  │                               │  primary: anxious    │       │
  │                               │  secondary: hopeful  │       │
  │                               │  intensity: 0.72     │       │
  │                               │  trajectory: ↓       │       │
  │                               │  confidence: 0.85    │       │
  │                               └──────────────────────┘       │
  └──────────────────────────────────────────────────────────────┘
```

### 3.2 Neural SER with emotion2vec

```python
class NeuralEmotionDetector:
    """State-of-the-art Speech Emotion Recognition using emotion2vec.
    
    Unlike keyword matching, this analyzes the raw audio waveform to detect:
    - Vocal tremor (anxiety, sadness)
    - Pitch elevation (excitement, anger)
    - Speech rate changes (nervousness, enthusiasm)
    - Micro-pauses and hesitations (uncertainty)
    - Laughter, sighs, crying
    """
    
    EMOTION_MAP = {
        "angry": "frustrated",
        "happy": "excited",
        "sad": "distressed",
        "surprised": "surprised",
        "fearful": "anxious",
        "disgusted": "uncomfortable",
        "neutral": "neutral",
    }
    
    def __init__(self):
        # emotion2vec: Pre-trained on massive emotional speech corpora
        self.audio_model = Emotion2Vec.from_pretrained("emotion2vec_plus_large")
        # Prosody analyzer for fine-grained features
        self.prosody = ProsodyAnalyzer(sample_rate=16000)
    
    def analyze(self, audio_array, transcript, context=None):
        # 1. Neural audio emotion (the heavy hitter)
        audio_emotions = self.audio_model.predict(audio_array)
        
        # 2. Prosodic features
        prosody = self.prosody.extract(audio_array)
        # pitch_mean, pitch_variance, speech_rate, pause_ratio, energy_contour
        
        # 3. Text sentiment (lightweight, complementary)
        text_sentiment = self._text_sentiment(transcript)
        
        # 4. Emotional trajectory (how has emotion changed?)
        trajectory = self._compute_trajectory(audio_emotions)
        
        # 5. Fusion with confidence weighting
        return EmotionState(
            primary=audio_emotions.top_emotion,         # Trust audio most
            secondary=text_sentiment.emotion,
            valence=audio_emotions.valence,              # positive/negative
            arousal=audio_emotions.arousal,               # calm/excited
            intensity=audio_emotions.confidence,
            trajectory=trajectory,                        # improving/declining
            prosody_markers=prosody,
        )
```

### 3.3 Emotional Response Adaptation

```python
class EmotionalResponseAdapter:
    """Dynamically adapt Sara's response based on detected emotion.
    
    Goes beyond temperature adjustment:
    - Adjust TTS prosody (slower, softer for sadness)
    - Adjust response length (shorter for distress)
    - Adjust response strategy (validate before fix)
    - Adjust voice quality (warmer tone for comfort)
    """
    
    ADAPTATION_PROFILES = {
        "distressed": {
            "tts_speed": 0.9,          # Slower, calmer
            "tts_pitch_shift": -0.5,    # Lower, warmer
            "llm_temperature": 0.6,     # More predictable
            "max_tokens": 60,           # Brief, present
            "response_strategy": "validate_first",
            "silence_tolerance": 10,    # Give more space
        },
        "anxious": {
            "tts_speed": 0.95,
            "tts_pitch_shift": -0.3,
            "llm_temperature": 0.65,
            "max_tokens": 80,
            "response_strategy": "ground_and_breathe",
            "silence_tolerance": 8,
        },
        "excited": {
            "tts_speed": 1.1,           # Match their energy
            "tts_pitch_shift": 0.3,     # Brighter
            "llm_temperature": 0.95,    # More creative
            "max_tokens": 150,
            "response_strategy": "celebrate_and_explore",
            "silence_tolerance": 5,
        },
    }
```

---

## Phase 4 — Full-Duplex Conversation (She Speaks Like a Human)

> **Goal**: Move from half-duplex turn-taking to true full-duplex conversation. Sara should listen while speaking, predict turn transitions, and handle overlapping speech naturally.

### Research Basis
- *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue* (Kyutai, arXiv:2410.00037)
- *Neural Coupling in Full-Duplex Spoken Dialogue Models* (arXiv, 2026)
- *Synchronous LLMs for Time-Aware Spoken Dialogue* (Meta, 2025)

### 4.1 Parallel Audio Stream Architecture

```
CURRENT (Half-Duplex):
  State: LISTENING ──→ PROCESSING ──→ SPEAKING ──→ IDLE
  (Can't listen while speaking. Barge-in = emergency stop.)

PROPOSED (Full-Duplex):
  ┌──────────────────────────────────────────────────────────┐
  │              DUAL-STREAM AUDIO ENGINE                     │
  │                                                          │
  │  INPUT STREAM (always active):                           │
  │    Mic → AEC → VAD → Streaming ASR → Intent Classifier   │
  │                                        │                 │
  │  OUTPUT STREAM (concurrent):           │                 │
  │    LLM tokens → TTS → Speaker          │                 │
  │         ↑                              │                 │
  │         └──── Turn Predictor ←─────────┘                 │
  │               (Should Sara stop? Keep going? Backchannel?)│
  └──────────────────────────────────────────────────────────┘
```

### 4.2 Semantic Turn Detection & Voice Activity Projection (VAP)

**Research Basis**:
- *Voice Activity Projection (VAP / SAM-VAP)* (Ekstedt & Skantze; NeurIPS) — Self-supervised continuous prediction of joint speaker/agent activity over a 2-second future window.
- *LiveKit Turn Detector v1.1 / Smart Turn (`smart-turn-v3`)* (2025–2026) — Fuses acoustic intonation with semantic completion, cutting end-of-turn latency by **15–34%** while keeping false interruptions under 5–10%.

```python
class TurnTakingPredictor:
    """Predict conversational floor transitions using Semantic EOU + VAP.
    
    Replaces SARA's fixed 480ms silence_required=15 timer with a model that
    understands whether the user is pausing mid-thought vs. finished.
    """
    
    SIGNALS = [
        "pitch_final_fall",          # Falling pitch → turn complete
        "speech_rate_deceleration",  # Slowing down → about to stop
        "syntactic_completion",      # Smart-Turn semantic EOU score
        "vap_future_projection",     # 2-second joint activity forecast
        "breathing_pattern",         # Inhale = about to speak
        "user_audio_energy_rising",  # They're starting to talk
    ]
    
    def predict(self, user_audio, sara_state, transcript_so_far):
        features = self.extract_features(user_audio, transcript_so_far)
        
        prediction = self.model.predict(features)
        # Returns: {hold: 0.1, yield: 0.7, backchannel: 0.2}
        
        if prediction["yield"] > 0.6:
            return TurnAction.YIELD  # Sara stops, listens
        elif prediction["backchannel"] > 0.5:
            return TurnAction.BACKCHANNEL  # Sara says "mm-hmm" without stopping
        else:
            return TurnAction.HOLD  # Sara keeps speaking
```

### 4.3 Overlap-Aware State Machine

Replace the current 6-state machine with a richer model:

```python
class FullDuplexStateMachine:
    """
    States now support concurrent activity:
    
    MUTUAL_SILENCE    → Both quiet
    USER_SOLO         → User speaking, Sara listening
    SARA_SOLO         → Sara speaking, user listening  
    OVERLAP_USER_LEAD → Both speaking, user has priority
    OVERLAP_SARA_LEAD → Both speaking, Sara has priority
    BACKCHANNEL       → Sara gives brief signal while user speaks
    PROCESSING        → Sara thinking (user may still be talking)
    COLLABORATIVE     → Building on each other (finishing sentences)
    """
```

---

## Phase 5 — Agentic Capabilities (She Does Things)

> **Goal**: Transform Sara from a conversational companion into an autonomous agent that can take actions in the real world on behalf of the user.

### Research Basis
- *Agentic RAG: Dynamic Tool Routing and Iterative Refinement* (2025)
- *ReAct: Synergizing Reasoning and Acting in Language Models* (arXiv:2210.03629)
- OpenAI Function Calling / Gemini Tool Use patterns

### 5.1 Tool Framework

```python
class SaraToolkit:
    """Extensible tool system for Sara.
    
    Sara can decide to use tools mid-conversation:
    - "Set a reminder for my interview tomorrow at 9am"
    - "What's the weather like?"
    - "Play some calming music"
    - "Search for tips on public speaking"
    - "Add 'buy flowers for mom' to my todo list"
    """
    
    TOOLS = {
        "set_reminder": {
            "description": "Set a reminder or alarm",
            "parameters": {"message": str, "time": str},
            "handler": ReminderTool,
        },
        "web_search": {
            "description": "Search the web for information",
            "parameters": {"query": str},
            "handler": WebSearchTool,
        },
        "weather": {
            "description": "Get current weather",
            "parameters": {"location": str},
            "handler": WeatherTool,
        },
        "music_control": {
            "description": "Play, pause, or control music",
            "parameters": {"action": str, "query": str},
            "handler": MusicTool,
        },
        "calendar": {
            "description": "Check or add calendar events",
            "parameters": {"action": str, "details": dict},
            "handler": CalendarTool,
        },
        "smart_home": {
            "description": "Control smart home devices",
            "parameters": {"device": str, "action": str},
            "handler": SmartHomeTool,
        },
        "note_taking": {
            "description": "Save a note or thought",
            "parameters": {"content": str, "category": str},
            "handler": NoteTool,
        },
    }
```

### 5.2 ReAct-Style Planning Loop

```python
class AgenticPlanner:
    """Plan and execute multi-step tasks using ReAct pattern.
    
    When Sara decides an action is needed:
    1. THOUGHT: Reason about what tool to use
    2. ACTION: Execute the tool
    3. OBSERVATION: Process the result  
    4. RESPONSE: Speak the result naturally
    
    Critical: Voice agents must respond within 800ms.
    Solution: Acknowledge immediately, execute in background, report back.
    """
    
    async def execute(self, user_request, context):
        # Instant acknowledgment (no dead air)
        yield SpeechChunk("Let me check on that for you...")
        
        # Plan
        plan = await self.llm.plan(user_request, available_tools=self.tools)
        
        # Execute (possibly multi-step)
        for step in plan.steps:
            result = await self.tools[step.tool].execute(**step.params)
            
            if step.requires_confirmation:
                yield SpeechChunk(f"I found {result.summary}. Want me to go ahead?")
                user_confirmation = await self.wait_for_response()
                if not user_confirmation.is_affirmative:
                    yield SpeechChunk("No problem, cancelled.")
                    return
        
        # Natural spoken result
        spoken_result = await self.llm.naturalize(result, context)
        yield SpeechChunk(spoken_result)
```

---

## Phase 6 — Multimodal Perception (She Sees and Hears)

> **Goal**: Give Sara the ability to see the user's screen, understand visual context, and perceive the physical environment.

### Research Basis
- *MoshiVis: Real-Time Vision-Speech Model* (Kyutai, 2025)
- *GPT-4o Multimodal Architecture* (OpenAI, 2024)
- *LLaVA: Large Language and Vision Assistant* (arXiv:2304.08485)

### 6.1 Vision Module

```python
class SaraVision:
    """Multimodal perception for Sara.
    
    Capabilities:
    - Screen reading: "What's on my screen?" 
    - Camera input: Detect user's facial expressions, environment
    - Document understanding: "Read this PDF for me"
    - Ambient awareness: Lighting, time of day, background activity
    """
    
    async def capture_context(self, source="screen"):
        if source == "screen":
            screenshot = await self.capture_screen()
            description = await self.vision_model.describe(screenshot)
            return VisualContext(
                type="screen",
                description=description,
                detected_app=self._detect_app(screenshot),
                text_content=self._ocr(screenshot),
            )
        elif source == "camera":
            frame = await self.capture_camera()
            return VisualContext(
                type="camera",
                facial_expression=self._detect_expression(frame),
                environment=self._detect_environment(frame),
                lighting=self._detect_lighting(frame),
            )
```

### 6.2 Ambient Context Awareness

```python
class AmbientContext:
    """Passive environmental awareness.
    
    Sara notices:
    - Time of day → "Good morning!" / "It's getting late..."
    - Calendar events → "Don't you have that meeting in 30 minutes?"
    - User activity patterns → "You've been coding for 4 hours. Break time?"
    - System state → "Your battery is at 10%"
    """
    
    async def get_ambient_signals(self):
        return {
            "time": datetime.now(),
            "day_of_week": datetime.now().strftime("%A"),
            "battery": self._get_battery_level(),
            "screen_time": self._get_screen_time(),
            "upcoming_events": await self._get_next_calendar_events(),
            "weather": await self._get_local_weather(),
            "last_break": self._time_since_last_break(),
        }
```

---

## Phase 7 — User Modeling & Theory of Mind (She Knows You)

> **Goal**: Build a persistent, evolving model of the user that enables Sara to anticipate needs, understand subtext, and maintain a genuine relationship.

### Research Basis
- *Machine Theory of Mind: Belief-Desire Representations for AI* (2025)
- *Calibrated Empathy vs. Sycophancy in AI Companions* (APA, 2026)
- *Dynamic User Profile Modeling for Conversational AI* (arXiv, 2025)

### 7.1 Dynamic User Model

```python
class UserModel:
    """Evolving representation of the user.
    
    Updated continuously from conversations:
    - Explicit facts: "I live in Mumbai" → user.location = "Mumbai"
    - Implicit preferences: User always asks for shorter explanations → user.verbosity_preference = "concise"
    - Behavioral patterns: User tends to open up late at night → user.vulnerability_window = "22:00-02:00"
    - Emotional baselines: User's normal energy level, typical stressors
    - Communication style: Formal/casual, humor preference, topic interests
    """
    
    schema = {
        # Identity
        "name": None,
        "age_range": None,
        "location": None,
        "occupation": None,
        "languages": [],
        
        # Personality (Big Five, inferred over time)
        "openness": 0.5,       # Curious vs. cautious
        "conscientiousness": 0.5,
        "extraversion": 0.5,
        "agreeableness": 0.5,
        "neuroticism": 0.5,
        
        # Relationship with Sara
        "trust_level": 0.5,     # 0=new, 1=deeply trusting
        "rapport_phase": "building",  # building → comfortable → deep
        "topics_avoided": [],   # Things they don't want to discuss
        "humor_style": "unknown",  # dry, playful, dark, wholesome
        
        # Emotional Patterns
        "emotional_baseline": "neutral",
        "stress_triggers": [],
        "joy_triggers": [],
        "coping_mechanisms": [],
        "vulnerability_patterns": [],
        
        # Communication Preferences
        "verbosity": "moderate",   # terse → moderate → verbose
        "advice_seeking": True,     # Does user want advice or just listening?
        "question_tolerance": 3,    # How many questions before it feels like interrogation
        "emoji_usage": False,
        
        # Life Context (Knowledge Graph edges)
        "relationships": {},  # {name: role} — "Mom": "mother", "Alex": "best friend"
        "projects": [],       # Active projects/goals
        "concerns": [],       # Current worries
        "celebrations": [],   # Recent wins
    }
```

### 7.2 Theory of Mind Engine

```python
class TheoryOfMind:
    """Infer the user's unstated mental state.
    
    Goes beyond emotion detection to understand:
    - What do they BELIEVE? (They think the interview went badly)
    - What do they WANT? (They want reassurance, not advice)
    - What do they KNOW? (They don't know Sara can set reminders)
    - What do they EXPECT? (They expect Sara to remember last conversation)
    
    This prevents:
    - Giving advice when they want validation
    - Asking questions when they want space
    - Being cheerful when they're grieving
    """
    
    async def infer_mental_state(self, transcript, emotion, context, user_model):
        prompt = f"""Based on this conversation moment, infer the user's mental state:
        
        What they said: "{transcript}"
        How they sound: {emotion.primary} (intensity: {emotion.intensity})
        What we know about them: {user_model.summary()}
        Recent context: {context.last_3_turns}
        
        Infer:
        1. What they BELIEVE right now
        2. What they WANT from Sara right now (validation? advice? distraction? space?)
        3. What they're NOT saying (subtext)
        4. What response strategy would serve them best
        """
        
        return await self.llm.structured_predict(
            prompt, 
            schema=MentalStateSchema
        )
```

---

## Phase 8 — Self-Improving System (She Evolves)

> **Goal**: Build feedback loops that let Sara improve autonomously over time — learning from mistakes, adapting to the user, and tuning her own parameters.

### 8.1 Conversation Quality Scoring

```python
class ConversationEvaluator:
    """Score each conversation turn for quality.
    
    Signals:
    - User engagement: Did they respond with more words? (good)
    - User disengagement: Did they go quiet after Sara spoke? (bad)
    - Emotional shift: Did the user's emotion improve? (good)
    - Turn length ratio: Is Sara dominating? (bad)
    - Repair attempts: Did user say "that's not what I meant"? (bad)
    - Laughter detection: Did user laugh? (probably good)
    """
    
    def score_turn(self, sara_response, user_next_response, emotion_before, emotion_after):
        scores = {
            "engagement": self._engagement_score(user_next_response),
            "emotional_impact": self._emotion_delta(emotion_before, emotion_after),
            "naturalness": self._naturalness_score(sara_response),
            "relevance": self._relevance_score(sara_response, user_next_response),
            "brevity": self._brevity_score(sara_response),
        }
        return ConversationQuality(
            overall=sum(scores.values()) / len(scores),
            breakdown=scores
        )
```

### 8.2 Adaptive Parameter Tuning

```python
class AdaptiveOptimizer:
    """Auto-tune Sara's parameters based on accumulated quality scores.
    
    Over time, learns:
    - Optimal response length for THIS user
    - Best temperature for THIS user's conversation style
    - When to ask questions vs. just respond
    - How long to wait before silence check-ins
    - Which topics to avoid, which to explore
    """
    
    def update_parameters(self, quality_history):
        # If short responses consistently score higher → reduce max_tokens
        if self._trend(quality_history, "brevity") > 0.7:
            self.params["max_tokens"] *= 0.9
        
        # If user disengages after questions → reduce question frequency
        if self._trend(quality_history, "question_disengagement") > 0.5:
            self.params["question_probability"] *= 0.8
        
        # If emotional impact is positive with higher temperature → increase
        if self._correlation(quality_history, "temperature", "emotional_impact") > 0.3:
            self.params["temperature"] = min(1.0, self.params["temperature"] + 0.05)
```

---

## Phase 9 — Evaluation Benchmarks & Safety Calibration

> **Goal**: Turn SARA from an unmeasured prototype into a rigorously benchmarked, clinically safe research system.

### 9.1 Research-Grade Evaluation Suite

| Benchmark | What It Measures | Target Metric for SARA v2.0 |
|---|---|---|
| **Full-Duplex-Bench (v1–v3)** | Pause handling, backchanneling, barge-in recovery, tool use under disfluency/self-corrections | >85% clean turn transitions, <5% false barge-in |
| **Audio MultiChallenge** (ACL) | Long-range multi-turn voice coherence & voice editing/repairs | Track coherence across 20+ turn spoken dialogues |
| **VoiceBench / $\tau$-Voice** | Spoken instruction-following & tool accuracy under real audio noise/accents | Close the text-to-voice accuracy gap |
| **LoCoMo** | Long-term conversational memory across ~300 turns / dozens of sessions | >80% recall on temporal & multi-session queries |
| **LongMemEval** | Cross-session synthesis, temporal reasoning, and knowledge updates (contradictions) | Zero biographical lag on updated user facts |

### 9.2 Anti-Sycophancy & Calibrated Empathy Guardrails

**Research Basis**:
- *Sycophantic AI makes human interaction feel more effortful and less satisfying over time* (Ibrahim et al., arXiv 2026)
- *APA Clinical & Companion AI Guidelines* (2025–2026) — Uncritical validation + emotional mimicry deepens synthetic dependency and can reinforce maladaptive loops.

```python
class RelationalSafetyGuard:
    """Calibrated empathy instead of sycophantic 'yes-man' validation.
    
    Enforces:
    1. Healthy boundaries: Never reinforce delusions, isolation, or self-harm
    2. Constructive honesty: Gently challenge self-sabotaging beliefs when trust is high
    3. Real-world encouragement: Nudge toward human connection, never replace it
    4. Crisis escalation: Immediate grounding + helpline resources on self-harm signals
    """
```

---

## The God-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            SARA AI v2.0 — GOD LEVEL                            │
│                                                                                │
│  ┌──────────┐    ┌──────────────┐    ┌────────────────────────────────────┐    │
│  │   MIC    │───→│  AEC Engine  │───→│     STREAMING ASR (Moonshine)     │    │
│  │  (16kHz) │    │  (Echo Kill) │    │  Partial transcripts in ~50ms     │    │
│  └──────────┘    └──────────────┘    └──────────┬─────────────────────────┘    │
│                                                  │                             │
│       ┌──────────────────────────────────────────┼──────────────────────┐      │
│       │              PERCEPTION FUSION           │                     │      │
│       │                                          ▼                     │      │
│       │  ┌────────────────┐  ┌──────────────────────────────────┐     │      │
│       │  │ emotion2vec    │  │  Theory of Mind Engine           │     │      │
│       │  │ (Audio SER)    │  │  • Belief inference              │     │      │
│       │  │ Valence/Arousal│  │  • Intent classification         │     │      │
│       │  └───────┬────────┘  │  • Subtext detection             │     │      │
│       │          │           └──────────┬───────────────────────┘     │      │
│       │  ┌───────┴────────┐             │                            │      │
│       │  │ Prosody        │             │                            │      │
│       │  │ Analyzer       │             │                            │      │
│       │  │ (F0, rate,     │             │                            │      │
│       │  │  pauses)       │             │                            │      │
│       │  └───────┬────────┘             │                            │      │
│       │          └──────────┬───────────┘                            │      │
│       │                     ▼                                        │      │
│       │          ┌──────────────────┐                                │      │
│       │          │ EMOTION STATE    │                                │      │
│       │          │ primary: anxious │                                │      │
│       │          │ arousal: 0.7     │                                │      │
│       │          │ trajectory: ↓    │                                │      │
│       │          └────────┬─────────┘                                │      │
│       └───────────────────┼──────────────────────────────────────────┘      │
│                           │                                                  │
│       ┌───────────────────┼──────────────────────────────────────────┐      │
│       │        COGNITIVE CORE                                        │      │
│       │                   ▼                                          │      │
│       │  ┌─────────────────────────────────────────────────────┐    │      │
│       │  │              SARA'S BRAIN (LLM)                     │    │      │
│       │  │  Groq/Llama-3.3-70B + Function Calling              │    │      │
│       │  │                                                     │    │      │
│       │  │  System Prompt + Working Memory + Emotion State     │    │      │
│       │  │  + Retrieved Memories + User Model + Tool Results   │    │      │
│       │  └──────────┬──────────────────────┬───────────────────┘    │      │
│       │             │                      │                        │      │
│       │     ┌───────┴────────┐    ┌────────┴─────────┐             │      │
│       │     │ RESPONSE TOKENS│    │ TOOL CALLS       │             │      │
│       │     │ (streamed)     │    │ (async execute)  │             │      │
│       │     └───────┬────────┘    └──────────────────┘             │      │
│       │             │                                               │      │
│       │  ┌──────────┼──────────────────────────────────────────┐   │      │
│       │  │  MEMORY SYSTEM                                      │   │      │
│       │  │                                                     │   │      │
│       │  │  Tier 1: Working Memory (in-prompt, real-time)      │   │      │
│       │  │  Tier 2: Episodic Memory (ChromaDB + temporal)      │   │      │
│       │  │  Tier 3: Semantic Memory (Knowledge Graph)          │   │      │
│       │  │  + Memory Consolidation Engine (session-end)        │   │      │
│       │  └─────────────────────────────────────────────────────┘   │      │
│       └───────────────────┼──────────────────────────────────────────┘      │
│                           │                                                  │
│       ┌───────────────────┼──────────────────────────────────────────┐      │
│       │        VOICE OUTPUT                                          │      │
│       │                   ▼                                          │      │
│       │  ┌─────────────────────────────────────────────────────┐    │      │
│       │  │        STREAMING TTS (F5-TTS / CosyVoice 2)        │    │      │
│       │  │  • Token-level audio streaming                      │    │      │
│       │  │  • Emotion-adaptive prosody                         │    │      │
│       │  │  • Zero-shot voice consistency                      │    │      │
│       │  │  • ~180ms time-to-first-audio                       │    │      │
│       │  └──────────┬──────────────────────────────────────────┘    │      │
│       │             │                                               │      │
│       │  ┌──────────┴──────────────────────────────────────────┐   │      │
│       │  │        FULL-DUPLEX ENGINE                           │   │      │
│       │  │  • Turn-taking predictor                            │   │      │
│       │  │  • Overlap handler                                  │   │      │
│       │  │  • Backchannel generator                            │   │      │
│       │  │  • AEC integration                                  │   │      │
│       │  └──────────┬──────────────────────────────────────────┘   │      │
│       └─────────────┼────────────────────────────────────────────────┘      │
│                     ▼                                                        │
│               ┌──────────┐                                                  │
│               │ SPEAKER  │                                                  │
│               │  (Audio) │                                                  │
│               └──────────┘                                                  │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐      │
│  │                    SELF-IMPROVEMENT LOOP                           │      │
│  │  Quality Scorer → Adaptive Parameter Tuner → User Model Updater   │      │
│  └────────────────────────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Research Paper References

| # | Paper / Framework | Year | Key Contribution | SARA Application |
|---|---|---|---|---|
| 1 | **Moshi** (Kyutai) — arXiv:2410.00037 | 2024 | Full-duplex speech-to-speech with inner monologue | Full-duplex architecture, parallel audio streams |
| 2 | **GPT-4o Realtime API** (OpenAI) | 2024 | Native multimodal S2S, neural audio codecs | Inspiration for latency-free voice pipeline |
| 3 | **emotion2vec** — arXiv:2312.15185 | 2023 | Universal speech emotion representations | Replace keyword-based emotion detection |
| 4 | **HYFuse** (INTERSPEECH 2025) | 2025 | Hyperbolic fusion of codec + SSL features for SER | Advanced emotion fusion architecture |
| 5 | **MemGPT / Letta** — arXiv:2310.08560 | 2023 | LLM-as-OS tiered memory management | Three-tier memory architecture |
| 6 | **Mem0** (mem0.ai) | 2025 | Production memory layer for personalized AI | Memory consolidation patterns |
| 7 | **GraphRAG** (Microsoft Research) | 2024 | Knowledge graph + community summaries for RAG | Relational memory, multi-hop queries |
| 8 | **Moonshine** — arXiv:2410.15608 | 2024 | RoPE-based streaming ASR, 5x faster than Whisper | Replace Faster-Whisper for real-time STT |
| 9 | **F5-TTS** — arXiv:2410.06885 | 2024 | DiT flow-matching TTS with zero-shot cloning | High-quality streaming TTS |
| 10 | **CosyVoice 2 / Qwen3-TTS** | 2025 | Sub-100ms streaming TTS with FSQ tokenization | Alternative streaming TTS engine |
| 11 | **Anthropic Contextual Retrieval** | 2024 | Context prefix reduces retrieval failures by 67% | Already partially implemented in SARA |
| 12 | **CRAG (Corrective RAG)** | 2024 | Self-reflective retrieval quality filtering | Already designed but disabled in SARA |
| 13 | **Self-RAG** — arXiv:2310.11511 | 2023 | Reflection tokens for self-corrective generation | Quality-gated memory retrieval |
| 14 | **ReAct** — arXiv:2210.03629 | 2022 | Reasoning + Acting loop for tool use | Agentic planning framework |
| 15 | **WavLM** (Microsoft) | 2022 | Full-stack speech processing backbone | Prosody and paralinguistic feature extraction |
| 16 | **NVIDIA Parakeet-TDT** | 2025 | SOTA ASR with native streaming | GPU-accelerated ASR alternative |
| 17 | **PersonaPlex** (NVIDIA) | 2025 | Full-duplex with contextual barge-in handling | Advanced interruption management |
| 18 | **LongMemEval** & **LoCoMo** | 2025 | Long-term conversational & temporal memory benchmarks | Memory system evaluation suite |
| 19 | **Complementary Learning Systems** (McClelland) | 1995/2024 | Dual-system memory consolidation theory | Sleep-like memory consolidation engine |
| 20 | **FlashTTS** | 2025 | Multi-track parallel MTP for ~325ms first-packet | Streaming TTS architecture reference |
| 21 | **Sesame CSM-1B** | 2025 | Llama + Mimi RVQ conditioned on audio context | Context-aware conversational prosody |
| 22 | **HippoRAG 2** (ICML) | 2025 | Dual-node KG + Personalized PageRank (PPR) | Multi-hop associative memory recall |
| 23 | **Zep / Graphiti** | 2025 | Bi-temporal validity windows on KG edges | Knowledge updates without biographical lag |
| 24 | **Sleep-time Compute** (Letta) | 2025 | Offline background memory consolidation (~5× less test-time compute) | Idle-time memory & user model updates |
| 25 | **VAP / SAM-VAP** & **LiveKit Turn Detector v1.1** | 2025–2026 | Semantic + acoustic future-window turn prediction | Replace fixed 480ms silence timer |
| 26 | **DTLN-aec** & **DeepFilterNet** | 2024–2025 | Real-time neural AEC (<1ms) & CPU noise suppression | Replace energy-threshold barge-in filtering |
| 27 | **Full-Duplex-Bench (v1–v3)** & **Audio MultiChallenge** | 2025–2026 | Standardized voice agent & disfluency benchmarks | End-to-end research evaluation |
| 28 | **Sycophantic AI Longitudinal Study** (Ibrahim et al.) | 2026 | Risks of uncritical AI validation & mimicry | Calibrated empathy safety guardrails |

---

## Implementation Priority Matrix

> **Recommended order: Maximum impact with minimum rewrite.**

### 🔴 P0 — Do First (Highest Impact, Foundation for Everything)

| Improvement | Impact | Effort | Files Changed |
|---|---|---|---|
| **Async RAG ingestion** (offload `rag.remember()`) | 🔥🔥🔥🔥🔥 | Low | `main.py`, `rag_pipeline.py` |
| **Streaming ASR** (Moonshine / `mlx-audio`) | 🔥🔥🔥🔥🔥 | Medium | `speech_recognizer.py`, `main.py` |
| **Neural SER** (emotion2vec) | 🔥🔥🔥🔥🔥 | Medium | `emotion_detector.py`, `sara_brain.py` |
| **Three-tier memory + Sleep-time consolidation** | 🔥🔥🔥🔥🔥 | High | `conversation_memory.py`, `rag_pipeline.py`, NEW `user_model.py` |
| **LLM ↔ TTS dual streaming** | 🔥🔥🔥🔥 | Medium | `voice_generator.py`, `sara_brain.py` |

### 🟡 P1 — Do Next (Major Differentiators)

| Improvement | Impact | Effort | Files Changed |
|---|---|---|---|
| **Conversational TTS** (CSM-1B / F5-TTS / `mlx-audio`) | 🔥🔥🔥🔥 | High | `voice_generator.py`, NEW `streaming_tts.py` |
| **Semantic Turn Detection** (LiveKit v1.1 / Smart Turn) | 🔥🔥🔥🔥 | Medium | `speech_recognizer.py`, NEW `turn_predictor.py` |
| **User Model & Anti-Sycophancy Guard** | 🔥🔥🔥🔥 | Medium | NEW `user_model.py`, `sara_brain.py` |
| **Re-enable RAG features** (reranker, CRAG, re-context) | 🔥🔥🔥 | Low | `rag_pipeline.py` (flags already exist) |
| **Temporal Knowledge Graph** (HippoRAG 2 + Graphiti) | 🔥🔥🔥 | High | NEW `knowledge_graph.py`, `retriever.py` |
| **Neural AEC & Denoising** (DTLN-aec + DeepFilterNet) | 🔥🔥🔥 | Medium | NEW `aec.py`, `speech_recognizer.py` |

### 🟢 P2 — Advanced (God-Level Differentiators)

| Improvement | Impact | Effort | Files Changed |
|---|---|---|---|
| **Full-duplex engine** | 🔥🔥🔥🔥🔥 | Very High | Major refactor of `main.py`, `state_machine.py` |
| **Agentic tool system** | 🔥🔥🔥🔥 | High | NEW `tools/`, `sara_brain.py` |
| **Turn-taking predictor** | 🔥🔥🔥🔥 | High | NEW `turn_predictor.py`, `barge_in.py` |
| **Theory of Mind** | 🔥🔥🔥 | High | NEW `theory_of_mind.py` |
| **Self-improvement loop** | 🔥🔥🔥 | Medium | NEW `evaluator.py`, `optimizer.py` |

### 🔵 P3 — Visionary (Research Frontier)

| Improvement | Impact | Effort | Files Changed |
|---|---|---|---|
| **Vision/Camera perception** | 🔥🔥🔥🔥 | Very High | NEW `vision/` module |
| **Native speech-to-speech** (Moshi-style) | 🔥🔥🔥🔥🔥 | Extreme | Full architecture rewrite |
| **Multi-party conversation** | 🔥🔥🔥 | Very High | Major refactor |
| **Ambient context** (calendar, battery, weather) | 🔥🔥 | Medium | NEW `ambient.py` |

---

## Proposed New Directory Structure

```
src/
├── main.py                              # Orchestrator (refactored for async)
├── core/
│   ├── config.py                        # Centralized configuration
│   ├── event_bus.py                     # Async event-driven architecture
│   └── pipeline.py                      # Streaming pipeline coordinator
├── audio/
│   ├── aec.py                           # Acoustic Echo Cancellation
│   ├── streaming_input.py               # Mic → AEC → VAD → ASR (unified)
│   └── streaming_output.py              # TTS → Speaker (with overlap support)
├── stt/
│   ├── streaming_asr.py                 # Moonshine streaming recognizer
│   └── voice_activity_detector.py       # Enhanced Silero-VAD
├── tts/
│   ├── streaming_tts.py                 # F5-TTS / CosyVoice 2 streaming
│   └── prosody_controller.py            # Emotion-adaptive voice control
├── llm/
│   ├── sara_brain.py                    # Enhanced with function calling
│   └── response_strategy.py            # Context-aware response planning
├── emotion/
│   ├── neural_ser.py                    # emotion2vec audio SER
│   ├── prosody_analyzer.py             # F0, speech rate, pause analysis
│   ├── fusion_engine.py                 # Multi-signal emotion fusion
│   └── emotional_trajectory.py          # Track emotion over time
├── memory/
│   ├── working_memory.py                # Tier 1: In-prompt, real-time
│   ├── episodic_memory.py               # Tier 2: Searchable episodes
│   ├── semantic_memory.py               # Tier 3: Knowledge graph
│   ├── consolidation_engine.py          # Episodic → Semantic migration
│   └── memory_orchestrator.py           # Unified memory API
├── conversation/
│   ├── duplex_engine.py                 # Full-duplex state management
│   ├── turn_predictor.py                # Neural turn-taking prediction
│   ├── backchannel.py                   # Enhanced backchannel system
│   └── overlap_handler.py              # Manage simultaneous speech
├── user/
│   ├── user_model.py                    # Dynamic user profile
│   ├── theory_of_mind.py               # Belief/intent inference
│   └── adaptation_engine.py            # Self-tuning parameters
├── rag/
│   ├── rag_pipeline.py                  # Enhanced with GraphRAG
│   ├── knowledge_graph.py               # NetworkX-based KG
│   ├── hybrid_retriever.py             # Vector + Graph + Temporal
│   ├── query_processor.py              # With all features re-enabled
│   └── reranker.py                      # Cross-encoder + CRAG
├── tools/
│   ├── tool_registry.py                 # Tool management
│   ├── planner.py                       # ReAct planning loop
│   ├── reminder.py                      # Set reminders/alarms
│   ├── web_search.py                    # Search the web
│   ├── weather.py                       # Weather queries
│   ├── notes.py                         # Note-taking
│   └── smart_home.py                    # IoT control
└── models/
    └── kokoro/                          # TTS model files
```

---

> **This is not a wishlist. This is an engineering blueprint.** Each phase builds on the previous one. Start with P0 (streaming ASR + neural emotion + tiered memory + dual-streaming), and SARA transforms from a solid demo into a research-grade AI companion that rivals commercial offerings.
>
> The gap between SARA and GPT-4o Voice / Gemini Live is not in LLM quality — Groq + Llama-3.3-70B is already competitive. **The gap is in the pipeline around it**: latency, memory, emotion perception, and agency. This blueprint closes that gap.

---

*Last Updated: November 27, 2026*
*Author: Research Analysis for SARA AI Project*

"""
Sara AI — Full Voice Conversation Loop (Enhanced)
====================================================
The complete pipeline:
  🎤 Hear → 📝 Transcribe → 🧠 Think → 💾 Remember → 🔊 Speak

Enhancements:
  - Conversation state machine (IDLE/LISTENING/PROCESSING/SPEAKING/INTERRUPTED)
  - Barge-in: user can interrupt Sara mid-speech
  - Thinking sounds: filler audio while LLM generates
  - Progressive silence: multi-tier proactive check-ins
  - Emotion detection: text + speech timing → dynamic LLM adaptation
  - Hysteresis VAD: reduced false positives
  - Backchannel filtering: "yeah"/"mm-hmm" don't trigger new turns

Usage:
    python -m src.main

Press Ctrl+C to stop.
"""

import random
import threading
import time

from src.audio.aec import NeuralAudioFrontend
from src.stt.streaming_asr import StreamingASR
from src.llm.sara_brain import SaraBrain
from src.tts.streaming_tts import StreamingTTS
from src.conversation.state_machine import StateManager, ConversationState
from src.conversation.barge_in import BargeInDetector
from src.conversation.backchannel import BackchannelClassifier
from src.conversation.duplex_engine import FullDuplexEngine, DuplexState
from src.conversation.turn_predictor import TurnTakingPredictor
from src.emotion.fusion_engine import EmotionFusionEngine
from src.emotion.response_adapter import EmotionalResponseAdapter
from src.vision import AmbientContext, SaraVision


# Progressive silence tiers — (seconds_threshold, response_style)
SILENCE_TIERS = [
    (15, "light"),     # 15s  → light check-in
    (30, "warm"),      # 30s  → warmer check-in
    (60, "patient"),   # 60s  → patient presence
    (120, "pause"),    # 120s → assume session pause
]

# Context-aware silence responses
SILENCE_RESPONSES = {
    "light": {
        "distressed": "It's okay to take a moment.",
        "excited": "What are you thinking?",
        "default": "Take your time.",
    },
    "warm": {
        "distressed": "I'm right here with you.",
        "excited": "Still buzzing about it?",
        "default": "Hey, still here with you.",
    },
    "patient": {
        "distressed": "Whenever you're ready. No rush at all.",
        "excited": "I'm here when you want to pick back up.",
        "default": "Whenever you're ready, I'm listening.",
    },
}


class SaraAI:
    """Enhanced voice-to-voice conversation with natural turn-taking."""

    def __init__(self):
        print()
        print("✨ Initializing Sara AI...\n")

        # ─── Core components (Phase 1: Neural Voice Engine) ──────────
        self.aec = NeuralAudioFrontend()
        self.brain = SaraBrain()
        self.stt = StreamingASR(
            backend="auto",
            model_size="small",
            device="cpu",
            aec_frontend=self.aec,
        )
        self.tts = StreamingTTS(
            backend="auto",
            aec_frontend=self.aec,
        )

        # ─── Conversation management (Phase 4: Full-Duplex) ──────────
        self.state = StateManager()
        self.duplex = FullDuplexEngine()
        self.turn_predictor = TurnTakingPredictor()
        has_strong_aec = getattr(self.aec, "backend", "nlms") in ("dtln_aec", "webrtc_aec3")
        vad_thresh = 0.55 if getattr(self.stt.vad, "backend", "silero") == "ten_vad" else 0.70
        self.barge_in = BargeInDetector(
            grace_period_ms=250 if has_strong_aec else 500,
            energy_threshold=0.015 if has_strong_aec else 0.040,
            vad_threshold=vad_thresh,
            min_speech_duration_ms=192 if has_strong_aec else 280,
            aec_frontend=self.aec,
        )
        self.backchannel = BackchannelClassifier()
        self.emotion = EmotionFusionEngine()
        self._turn_lock = threading.Lock()
        self.ambient = AmbientContext()
        self.vision = SaraVision(groq_client=self.brain.client)

        # Wire TTS cancel event to state manager
        self.tts.cancel_event = self.state.cancel_event

        # Wire STT to conversation components
        self.stt.state_manager = self.state
        self.stt.barge_in_detector = self.barge_in
        self.stt.backchannel_classifier = self.backchannel
        self.stt.turn_predictor = self.turn_predictor
        self.stt.on_partial_transcript = lambda _ev: None  # Enable live partials for TurnTakingPredictor
        self.stt.on_speech_detected = self.handle_user_speech
        self.stt.on_barge_in = self.handle_barge_in

        # ─── State ───────────────────────────────────────────────────
        self.is_active = False
        self._silence_thread = None
        self._last_silence_tier = -1  # Track which tier was last triggered
        self._last_emotional_state = "neutral"
        self._pending_user_turn = None
        self._pending_lock = threading.Lock()

        print("\n✓ Sara AI ready!\n")

    # ─── User speech handling ────────────────────────────────────────

    def handle_user_speech(self, transcription: str, audio_duration: float = 0):
        """Called when the user finishes speaking — streaming + non-blocking."""
        # Ignore empty/whitespace transcripts
        if not transcription or not transcription.strip():
            return

        # Serialize turns; if previous turn is still winding down after an
        # interruption, wait briefly (up to 0.5s), otherwise queue 1 pending turn
        # so user speech is never silently dropped.
        if self.state.state == ConversationState.INTERRUPTED:
            acquired = self._turn_lock.acquire(timeout=0.5)
        else:
            acquired = self._turn_lock.acquire(blocking=False)
        if not acquired:
            with self._pending_lock:
                self._pending_user_turn = (transcription, audio_duration)
            return
        if self.state.state in (ConversationState.PROCESSING, ConversationState.SPEAKING):
            self._turn_lock.release()
            with self._pending_lock:
                self._pending_user_turn = (transcription, audio_duration)
            return

        self.state.touch()
        self._last_silence_tier = -1  # Reset silence tiers

        print(f"\n🎤 You: {transcription}")

        # Detect emotion from raw audio + prosody + text + trajectory (Phase 3)
        word_count = len(transcription.split())
        audio_arr = getattr(self.stt, "last_audio_array", None)
        emotion_result = self.emotion.analyze(
            transcript=transcription,
            audio_array=audio_arr,
            audio_duration=audio_duration,
            word_count=word_count,
        )
        emotional_state = emotion_result.primary
        emotion_profile = EmotionalResponseAdapter.adapt(emotion_result)
        self._last_emotional_state = emotional_state
        self.brain.working_memory.update_emotion(
            emotional_state, emotion_result.intensity
        )

        if emotional_state != "neutral" or emotion_result.incongruence:
            subtext_tag = " [subtext/incongruence]" if emotion_result.incongruence else ""
            print(
                f"   💡 Detected: {emotional_state} "
                f"(val={emotion_result.valence:+.2f}, traj={emotion_result.trajectory}){subtext_tag}"
            )

        # Transition to PROCESSING
        self.state.transition(ConversationState.PROCESSING)
        self.duplex.transition(DuplexState.PROCESSING)

        try:
            t_start = time.perf_counter()

            # Queue user message into RAG memory asynchronously (non-blocking)
            self.brain.rag.remember(
                speaker="user",
                text=transcription,
                emotional_state=emotional_state,
                async_mode=True,
            )

            t_llm_start = time.perf_counter()
            pre_llm_ms = (t_llm_start - t_start) * 1000
            print(f"   ⏱️ Pre-LLM overhead: {pre_llm_ms:.1f}ms")

            # Phase 6: Ambient + on-demand screen context
            visual_ctx_str = self.ambient.render_context_summary(include_battery=False)
            if self.vision.needs_visual_context(transcription):
                vctx = self.vision.capture_context(source="screen")
                visual_ctx_str = f"{visual_ctx_str} | Screen ({vctx.active_app}): {vctx.description}"

            # Pass interruption context if Sara was cut off on the previous turn
            interrupted_ctx = ""
            if self.state.interrupted_spoken_text:
                interrupted_ctx = (
                    f" [INTERRUPTED CONTEXT: You were cut off mid-sentence after saying "
                    f"'{self.state.interrupted_spoken_text}'. Acknowledge naturally and listen to what they just said.]"
                )

            # Stream LLM tokens → start barge-in grace timer only when audio actually plays
            chunks = self.brain.generate_response_streaming(
                user_input=transcription,
                emotional_state=emotional_state,
                visual_context=visual_ctx_str + interrupted_ctx,
                emotion_profile=emotion_profile,
                incongruence=emotion_result.incongruence,
            )

            def _on_audio_start():
                self.state.transition(ConversationState.SPEAKING)
                self.duplex.transition(DuplexState.SARA_SOLO)
                self.barge_in.on_tts_start()

            self.state.cancel_event.clear()
            result = self.tts.speak_stream(chunks, on_playback_start=_on_audio_start)

            self.barge_in.on_tts_stop()
            # Clear VAD pre-roll ring buffer so speaker tail echo isn't prepended to next turn
            self.stt.vad.ring_buffer.clear()

            # Collect full response text for RAG indexing
            full_response = result['full_text'] if not result['interrupted'] else result['spoken']

            if result["interrupted"]:
                print(f"💬 Sara: {result['spoken']} [interrupted]")
                self.state.store_interruption_context(
                    result["spoken"], result["remaining"]
                )
            else:
                print(f"💬 Sara: {result['full_text']}")
                self.state.clear_interruption_context()

            # Queue Sara's response into RAG memory asynchronously
            if full_response.strip():
                self.brain.rag.remember(
                    speaker="sara",
                    text=full_response.strip(),
                    emotional_state=emotional_state,
                    async_mode=True,
                )

        except Exception as e:
            print(f"❌ Streaming error: {e}")
        finally:
            self.state.transition(ConversationState.IDLE)
            self.duplex.transition(DuplexState.MUTUAL_SILENCE)
            self.state.touch()
            if self._turn_lock.locked():
                self._turn_lock.release()
            # Drain any speech queued while the previous turn was finishing
            pending = None
            with self._pending_lock:
                if self._pending_user_turn is not None:
                    pending = self._pending_user_turn
                    self._pending_user_turn = None
            if pending is not None and self.is_active:
                self.handle_user_speech(pending[0], pending[1])

    # ─── Barge-in handling ───────────────────────────────────────────

    def handle_barge_in(self):
        """Called by SpeechRecognizer when a genuine barge-in is detected."""
        print("\n⚡ [Barge-in detected — stopping Sara]")
        self.state.transition(ConversationState.INTERRUPTED)
        self.duplex.transition(DuplexState.OVERLAP_USER_LEAD)
        self.barge_in.on_tts_stop()

    # ─── Simple speak (for greeting / proactive) ─────────────────────

    def _speak(self, text):
        """Speak Sara's response — simple blocking mode (greeting/proactive)."""
        self.state.transition(ConversationState.SPEAKING)
        self.stt.pause()  # Full pause for greeting only
        try:
            self.tts.speak(text)
            time.sleep(0.25)  # Let CoreAudio output buffer drain before mic resumes
        except Exception as e:
            print(f"❌ Error speaking: {e}")
        finally:
            self.state.transition(ConversationState.IDLE)
            self.stt.resume()
            self.state.touch()

    # ─── Progressive silence monitoring ──────────────────────────────

    def _monitor_silence(self):
        """
        Background thread: multi-tier progressive silence handling.

        Tiers:
          15s  → Light check-in ("Take your time.")
          30s  → Warm check-in ("Hey, still here with you.")
          60s  → Patient presence ("Whenever you're ready.")
          120s → Assume session pause, stop checking.
        """
        while self.is_active:
            time.sleep(3)  # Check every 3 seconds

            if self.state.is_speaking:
                continue

            silence = self.state.get_silence_duration()

            # Find the highest tier we should trigger
            for tier_index, (threshold, style) in enumerate(SILENCE_TIERS):
                if silence >= threshold and tier_index > self._last_silence_tier:
                    self._last_silence_tier = tier_index

                    if style == "pause":
                        # Session pause — stop actively checking
                        print("\n💤 [Session pause — Sara is resting]")
                        break

                    # Get context-aware response
                    responses = SILENCE_RESPONSES.get(style, SILENCE_RESPONSES["light"])
                    emotional_key = self._last_emotional_state if self._last_emotional_state in responses else "default"
                    response = responses.get(emotional_key, responses["default"])

                    print(f"\n💭 [Sara notices the silence... ({style})]")
                    print(f"💬 Sara: {response}")
                    self._speak(response)
                    break  # Only trigger one tier per check

    # ─── Main loop ───────────────────────────────────────────────────

    def start(self):
        """Start the full voice conversation loop."""
        self.is_active = True
        self.state.touch()

        print("=" * 60)
        print("  ✨ SARA IS NOW ACTIVE ✨")
        print("=" * 60)
        print()
        print("  🎧 Listening for your voice...")
        print("  💡 Speak naturally. Sara responds when you pause.")
        print("  ⚡ Interrupt Sara anytime — she'll stop and listen.")
        print("  🛑 Press Ctrl+C to stop.")
        print()

        # Start silence monitor in background
        self._silence_thread = threading.Thread(
            target=self._monitor_silence, daemon=True
        )
        self._silence_thread.start()

        # Start listening (blocking)
        try:
            # Proactive Greeting
            greeting = "Hello Sir, I'm online. How are you feeling right now?"
            print(f"\n💬 Sara (Starting): {greeting}")
            self._speak(greeting)

            self.stt.start_listening()
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        """Gracefully stop Sara."""
        print("\n\n🛑 Stopping Sara...")

        self.is_active = False
        self.stt.stop_listening()

        # Save conversation to markdown & persist learned models
        self.brain.memory.save_session_to_markdown()
        self.brain.user_model.save()
        self.brain.optimizer.save()

        # Flush RAG session — waits for async queue and creates session summary
        self.brain.rag.flush_session()
        self.brain.rag.shutdown()
        self.stt.vad.ring_buffer.clear()

        print("\n💙 Sara: Until next time, Sir. Take care.")
        print("\n✓ Session saved to conversations/\n")


if __name__ == "__main__":
    sara = SaraAI()
    sara.start()

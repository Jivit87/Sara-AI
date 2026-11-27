"""
Dual-Streaming Text-to-Speech (Phase 1 — Neural Voice Engine)
=============================================================
Overlaps LLM token arrival, TTS synthesis, and speaker playback using a
producer-consumer pipeline:

  [LLM Tokens] -> [ProsodicClauseChunker] -> [Synthesizer Thread] -> [Audio Queue] -> [Speaker]
                                                                                          |
                                                                              (Far-end AEC Ref)

Key improvements over batch `VoiceGenerator`:
  1. Clause-boundary flushing (`,`, `;`, `:`, `—`, `.`, `!`, `?`) instead of
     waiting for full sentences -> ~50-65% lower Time-to-First-Audio (TTFA).
  2. Lookahead pipelining: Chunk N+1 synthesizes while Chunk N plays -> zero
     inter-clause synthesis dead air.
  3. Feeds played audio into `NeuralAudioFrontend` far-end reference buffer.
  4. Supports `mlx-audio` (CSM-1B / Kokoro MLX), `kokoro_onnx`, and `edge_tts`.
"""

import os
import queue
import random
import tempfile
import threading
import time
from typing import Callable, Generator, Iterator, Optional, Tuple

import numpy as np

from src.audio.aec import NeuralAudioFrontend


CLAUSE_BREAKS = {",", ";", ":", "—", "–", ".", "!", "?"}
SENTENCE_ENDINGS = {".", "!", "?"}


def iter_prosodic_clauses(
    token_stream: Iterator[str],
    min_clause_words: int = 6,
    min_sentence_words: int = 2,
    soft_max_words: int = 18,
) -> Generator[str, None, None]:
    """
    Buffer raw LLM tokens and yield natural prosodic clauses for streaming TTS.

    Flushes when:
      - A sentence ending (`.`, `!`, `?`) is reached with >= `min_sentence_words`
      - A clause break (`,`, `;`, `:`, `—`, `–`) is reached with >= `min_clause_words`
      - Buffer reaches `soft_max_words` without punctuation (prevents long stalls)
    """
    buf = ""
    first_chunk = True
    for token in token_stream:
        if token is None:
            continue
        buf += token
        stripped = buf.rstrip()
        if not stripped:
            continue

        words = stripped.split()
        last_char = stripped[-1]
        clause_req = 3 if first_chunk else min_clause_words

        if last_char in SENTENCE_ENDINGS and len(words) >= min_sentence_words:
            yield buf.strip()
            buf = ""
            first_chunk = False
        elif last_char in CLAUSE_BREAKS and len(words) >= clause_req:
            yield buf.strip()
            buf = ""
            first_chunk = False
        elif len(words) >= soft_max_words and token.endswith(" "):
            yield buf.strip()
            buf = ""
            first_chunk = False

    if buf.strip():
        yield buf.strip()


class StreamingTTS:
    """Pipelined dual-streaming TTS engine with barge-in & AEC reference feed."""

    def __init__(
        self,
        backend: str = "auto",
        voice: str = "af_bella",
        aec_frontend: Optional[NeuralAudioFrontend] = None,
        synthesizer_fn: Optional[Callable[[str], Tuple[np.ndarray, int]]] = None,
    ):
        self.voice = voice
        self.aec_frontend = aec_frontend
        self.cancel_event: Optional[threading.Event] = None
        self._play_lock = threading.Lock()
        self.temp_dir = tempfile.mkdtemp(prefix="sara_stts_")

        self.backend_name = "none"
        self._kokoro = None
        self._mlx_model = None
        self._edge_tts = False
        self._custom_synth = synthesizer_fn

        if synthesizer_fn is not None:
            self.backend_name = "custom"
        else:
            self._init_backend(backend)

    def _init_backend(self, preferred: str) -> None:
        order = (
            ["mlx_audio", "kokoro_onnx", "edge_tts"]
            if preferred == "auto"
            else [preferred]
        )
        for name in order:
            if name == "mlx_audio" and self._try_load_mlx_audio():
                return
            if name == "kokoro_onnx" and self._try_load_kokoro():
                return
            if name == "edge_tts":
                self._edge_tts = True
                self.backend_name = "edge_tts"
                print("🔊 StreamingTTS using Edge-TTS fallback")
                return

    def _try_load_mlx_audio(self) -> bool:
        try:
            from mlx_audio.tts.utils import load_model  # type: ignore

            self._mlx_model = load_model("mlx-community/Kokoro-82M-bf16")
            # Warmup Metal shaders & G2P pipeline so Turn 1 has zero cold compile lag
            list(self._mlx_model.generate(text="Ready.", voice=self.voice))
            self.backend_name = "mlx_audio"
            print("🔊 StreamingTTS loaded mlx-audio (Kokoro-82M MLX)")
            return True
        except Exception:
            self._mlx_model = None
            return False

    def _try_load_kokoro(self) -> bool:
        candidates = [
            ("src/models/kokoro/kokoro-v1.0.onnx", "src/models/kokoro/voices-v1.0.bin"),
            ("src/models/kokoro/kokoro-v0_19.onnx", "src/models/kokoro/voices.bin"),
        ]
        for rel_model, rel_voices in candidates:
            model_path = os.path.abspath(rel_model)
            voices_path = os.path.abspath(rel_voices)
            if not (os.path.exists(model_path) and os.path.exists(voices_path)):
                continue
            try:
                from kokoro_onnx import Kokoro

                self._kokoro = Kokoro(model_path, voices_path)
                # Warmup ONNX graph so first user turn has zero cold-start penalty
                self._kokoro.create("Ready.", voice=self.voice, speed=1.0, lang="en-us")
                self.backend_name = "kokoro_onnx"
                print(f"🔊 StreamingTTS loaded Kokoro-82M ONNX ({os.path.basename(model_path)})")
                return True
            except Exception:
                self._kokoro = None
        return False

    def synthesize_chunk(self, text: str) -> Tuple[np.ndarray, int]:
        """Synthesize a single text clause into (float32_audio, sample_rate)."""
        if self._custom_synth is not None:
            return self._custom_synth(text)

        if self.backend_name == "mlx_audio" and self._mlx_model is not None:
            results = list(self._mlx_model.generate(text=text, voice=self.voice))
            arr = np.concatenate([np.asarray(r.audio, dtype=np.float32) for r in results])
            fade = min(int(24000 * 0.010), len(arr) // 4)
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                arr[:fade] *= ramp
                arr[-fade:] *= ramp[::-1]
            return arr, 24000

        if self.backend_name == "kokoro_onnx" and self._kokoro is not None:
            samples, sr = self._kokoro.create(
                text, voice=self.voice, speed=1.0, lang="en-us"
            )
            arr = np.asarray(samples, dtype=np.float32)
            # Apply 10ms edge fade to prevent inter-clause DC click spikes
            fade = min(int(int(sr) * 0.010), len(arr) // 4)
            if fade > 1:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                arr[:fade] *= ramp
                arr[-fade:] *= ramp[::-1]
            return arr, int(sr)

        # Edge-TTS fallback
        import asyncio
        import edge_tts
        import soundfile as sf

        out_path = os.path.join(self.temp_dir, f"chunk_{threading.get_ident()}.mp3")

        async def _gen():
            edge_voice = os.getenv("SARA_EDGE_VOICE", "en-US-AvaNeural")
            comm = edge_tts.Communicate(text, edge_voice)
            await comm.save(out_path)

        asyncio.run(_gen())
        data, sr = sf.read(out_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        try:
            os.remove(out_path)
        except OSError:
            pass
        return np.asarray(data, dtype=np.float32), int(sr)

    def speak_stream(
        self,
        chunks: Iterator[str],
        play_fn: Optional[Callable[[np.ndarray, int], None]] = None,
        on_playback_start: Optional[Callable[[], None]] = None,
    ) -> dict:
        """
        Pipelined synthesis + playback over clause chunks.

        Producer thread synthesizes Chunk N+1 while Consumer plays Chunk N.
        Returns dict compatible with `VoiceGenerator.speak_stream()`.
        """
        t_start = time.perf_counter()
        if self.cancel_event is not None:
            self.cancel_event.clear()
        audio_queue: "queue.Queue[Optional[Tuple[str, np.ndarray, int]]]" = queue.Queue(maxsize=4)
        remaining_parts = []
        spoken_parts = []
        interrupted = False
        first_audio_ms: Optional[float] = None

        def _producer():
            try:
                for raw_chunk in chunks:
                    chunk = raw_chunk.strip()
                    if not chunk:
                        continue
                    if self.cancel_event and self.cancel_event.is_set():
                        remaining_parts.append(chunk)
                        for rest in chunks:
                            if rest.strip():
                                remaining_parts.append(rest.strip())
                        break
                    samples, sr = self.synthesize_chunk(chunk)
                    # Non-blocking put loop so cancel_event never deadlocks producer
                    while True:
                        if self.cancel_event and self.cancel_event.is_set():
                            remaining_parts.append(chunk)
                            break
                        try:
                            audio_queue.put((chunk, samples, sr), timeout=0.05)
                            break
                        except queue.Full:
                            continue
            finally:
                try:
                    audio_queue.put(None, timeout=0.2)
                except queue.Full:
                    pass

        prod = threading.Thread(target=_producer, daemon=True, name="sara-tts-synth")
        prod.start()

        out_stream = None
        stream_sr = None

        try:
            while True:
                item = audio_queue.get()
                if item is None:
                    break

                chunk_text, samples, sr = item
                if self.cancel_event and self.cancel_event.is_set():
                    interrupted = True
                    remaining_parts.insert(0, chunk_text)
                    break

                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - t_start) * 1000.0
                    if on_playback_start is not None:
                        on_playback_start()

                if play_fn is not None:
                    if self.aec_frontend is not None:
                        self.aec_frontend.push_far_end_audio(samples, sample_rate=sr)
                    play_fn(samples, sr)
                    spoken_parts.append(chunk_text)
                else:
                    import sounddevice as sd

                    with self._play_lock:
                        # Reuse a single continuous OutputStream across all clauses
                        # to eliminate CoreAudio open/close clicks & stutters.
                        if out_stream is None or stream_sr != sr:
                            if out_stream is not None:
                                out_stream.stop()
                                out_stream.close()
                            stream_sr = sr
                            out_stream = sd.OutputStream(
                                samplerate=sr,
                                channels=1,
                                dtype="float32",
                                blocksize=1024,
                            )
                            out_stream.start()

                        block = max(1, int(sr * 0.025))  # 25ms write blocks for instant cancel
                        mono = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
                        for pos in range(0, len(mono), block):
                            if self.cancel_event and self.cancel_event.is_set():
                                fade_len = min(int(sr * 0.012), len(mono) - pos)
                                if fade_len > 1:
                                    tail = mono[pos : pos + fade_len].copy()
                                    tail[:, 0] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                                    out_stream.write(tail)
                                out_stream.abort()
                                interrupted = True
                                break
                            blk = mono[pos : pos + block]
                            if self.aec_frontend is not None:
                                self.aec_frontend.push_far_end_audio(blk[:, 0], sample_rate=sr)
                            out_stream.write(blk)

                    if self.aec_frontend is not None:
                        # Allow smooth exponential decay rather than hard drop to 0.0
                        # to protect against CoreAudio hardware buffer tail echo (~100-200ms)
                        self.aec_frontend.current_speaker_rms *= 0.5
                    spoken_parts.append(chunk_text)
                    if interrupted:
                        break
        finally:
            if out_stream is not None:
                try:
                    if interrupted:
                        out_stream.abort()
                    else:
                        out_stream.stop()
                    out_stream.close()
                except Exception:
                    pass

        prod.join(timeout=0.5)

        spoken = " ".join(spoken_parts)
        remaining = " ".join(remaining_parts)
        return {
            "full_text": (spoken + " " + remaining).strip(),
            "spoken": spoken,
            "remaining": remaining,
            "interrupted": interrupted,
            "ttfa_ms": first_audio_ms or 0.0,
        }

    def speak(self, text: str) -> None:
        """Blocking single-utterance playback with AEC reference feed."""
        if not text or not text.strip():
            return
        try:
            import sounddevice as sd

            samples, sr = self.synthesize_chunk(text.strip())
            if self.aec_frontend is not None:
                self.aec_frontend.push_far_end_audio(samples, sample_rate=sr)
            with self._play_lock:
                sd.play(samples, sr)
                sd.wait()
        except Exception as e:
            print(f"❌ StreamingTTS speak error: {e}")

    def play_thinking_sound(self) -> None:
        """Play a short filler sound to mask network/LLM TTFT."""
        sound = random.choice(["Hmm...", "Well...", "Mmm.", "Yeah..."])
        try:
            self.speak(sound)
        except Exception:
            pass

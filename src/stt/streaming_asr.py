"""
Streaming Automatic Speech Recognition (Phase 1 — Neural Voice Engine)
========================================================================
Replaces batch-only Faster-Whisper with a multi-backend streaming ASR engine:
  1. Moonshine ONNX / `useful-moonshine` (sliding-window streaming, ~50–130ms TTFT)
  2. `mlx-whisper` (Apple Silicon unified memory Metal/ANE)
  3. `faster-whisper` (CPU int8 fallback)

Emits incremental `TranscriptEvent` objects while the user is still speaking,
and integrates optional `NeuralAudioFrontend` (AEC) + `VoiceActivityDetector` +
`BargeInDetector` + `BackchannelClassifier`.
"""

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from src.audio.aec import NeuralAudioFrontend
from src.stt.voice_activity_detector import VoiceActivityDetector


@dataclass
class TranscriptEvent:
    """Incremental or final ASR transcript event."""

    text: str
    is_final: bool
    confidence: float = 1.0
    latency_ms: float = 0.0
    backend: str = "unknown"


class StreamingASR:
    """
    Low-latency streaming ASR with automatic Apple Silicon backend selection.
    """

    def __init__(
        self,
        backend: str = "auto",
        model_size: str = "small",
        device: str = "cpu",
        sample_rate: int = 16000,
        chunk_size: int = 512,
        partial_interval_chunks: int = 8,  # ~256ms at 32ms/chunk
        aec_frontend: Optional[NeuralAudioFrontend] = None,
    ):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.partial_interval_chunks = partial_interval_chunks
        self.aec_frontend = aec_frontend

        self.vad = VoiceActivityDetector()
        self.is_listening = False
        self.is_paused = False
        self.audio_buffer = bytearray()
        self._barge_in_audio_buffer = bytearray()
        self.min_audio_seconds = 0.4
        self.silence_after_speech_chunks = 0
        self.silence_required = 12  # ~384ms (down from 480ms with partial lookahead)
        self._speech_chunk_count = 0
        self._speech_start_time: float = 0.0
        self.last_audio_array: Optional[np.ndarray] = None

        # Callbacks
        self.on_partial_transcript: Optional[Callable[[TranscriptEvent], None]] = None
        self.on_speech_detected: Optional[Callable[[str, float], None]] = None
        self.on_barge_in: Optional[Callable[[], None]] = None

        # External conversation components
        self.barge_in_detector = None
        self.backchannel_classifier = None
        self.state_manager = None
        self.turn_predictor = None
        self._latest_partial_text: str = ""

        self.backend_name = "none"
        self._model = None
        self._init_backend(backend, model_size, device)

    def _init_backend(self, preferred: str, model_size: str, device: str) -> None:
        order = (
            ["moonshine", "mlx_whisper", "faster_whisper"]
            if preferred == "auto"
            else [preferred]
        )
        for name in order:
            if name == "moonshine" and self._try_load_moonshine():
                return
            if name == "mlx_whisper" and self._try_load_mlx_whisper():
                return
            if name == "faster_whisper" and self._try_load_faster_whisper(model_size, device):
                return
        print("⚠️ StreamingASR: no ASR backend loaded (running in stub/audio-only mode)")

    def _try_load_moonshine(self) -> bool:
        try:
            import moonshine_onnx  # type: ignore

            self._model = moonshine_onnx.MoonshineOnnxModel(model_name="moonshine/base")
            self.backend_name = "moonshine"
            print("🎤 StreamingASR loaded Moonshine ONNX (moonshine/base)")
            return True
        except Exception:
            return False

    def _try_load_mlx_whisper(self) -> bool:
        try:
            import mlx_whisper  # type: ignore

            self._model = mlx_whisper
            self.backend_name = "mlx_whisper"
            print("🎤 StreamingASR loaded mlx-whisper (Apple Silicon MLX)")
            return True
        except Exception:
            return False

    def _try_load_faster_whisper(self, model_size: str, device: str) -> bool:
        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(model_size, device=device, compute_type="int8")
            self.backend_name = "faster_whisper"
            print(f"🎤 StreamingASR loaded faster-whisper ({model_size}, {device})")
            return True
        except Exception:
            return False

    def transcribe_array(self, audio_array: np.ndarray, is_final: bool = True) -> TranscriptEvent:
        """Transcribe a float32 mono 16 kHz numpy array using the active backend."""
        t0 = time.perf_counter()
        text = ""
        if self._model is not None and len(audio_array) > 0:
            if self.backend_name == "moonshine":
                tokens = self._model.generate(audio_array[np.newaxis, :])
                import moonshine_onnx  # type: ignore

                text = moonshine_onnx.load_tokenizer().decode_batch(tokens)[0].strip()
            elif self.backend_name == "mlx_whisper":
                out = self._model.transcribe(
                    audio_array, path_or_hf_repo="mlx-community/whisper-small-mlx"
                )
                text = (out.get("text") or "").strip()
            elif self.backend_name == "faster_whisper":
                segments, _ = self._model.transcribe(
                    audio_array,
                    language="en",
                    beam_size=1 if not is_final else 5,
                    vad_filter=is_final,
                )
                text = " ".join(seg.text for seg in segments).strip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TranscriptEvent(
            text=text,
            is_final=is_final,
            confidence=0.95 if text else 0.0,
            latency_ms=latency_ms,
            backend=self.backend_name,
        )

    def audio_callback(self, indata, frames, time_info, status):
        """Real-time sounddevice callback with AEC + VAD + incremental partials."""
        if self.is_paused:
            return

        audio_chunk = indata[:, 0].astype(np.float32)

        # Apply AEC before VAD/ASR so Sara's own speaker output is cancelled
        if self.aec_frontend is not None:
            audio_chunk = self.aec_frontend.process_frame(audio_chunk)

        is_speech, prob = self.vad.is_speech(audio_chunk)

        if (
            self.state_manager
            and self.state_manager.is_speaking
            and self.barge_in_detector
        ):
            if prob > 0.3:
                self._barge_in_audio_buffer.extend(audio_chunk.tobytes())
            else:
                self._barge_in_audio_buffer = bytearray()

            if self.barge_in_detector.check(audio_chunk, prob):
                self.audio_buffer = self._barge_in_audio_buffer + self.audio_buffer
                self._barge_in_audio_buffer = bytearray()
                self.vad.is_speaking = True
                self._speech_start_time = time.time() - 0.3
                if self.on_barge_in:
                    self.on_barge_in()
            return

        if is_speech:
            self.silence_after_speech_chunks = 0
            self._speech_chunk_count += 1
            if not self.vad.is_speaking:
                self.vad.is_speaking = True
                self._speech_start_time = time.time()
                for buffered_chunk in self.vad.ring_buffer:
                    self.audio_buffer.extend(buffered_chunk.tobytes())

            self.audio_buffer.extend(audio_chunk.tobytes())

            # Emit partial transcript periodically while user is still speaking
            if (
                self.on_partial_transcript
                and self._speech_chunk_count % self.partial_interval_chunks == 0
            ):
                snapshot = bytes(self.audio_buffer)
                threading.Thread(
                    target=self._emit_partial, args=(snapshot,), daemon=True
                ).start()
        else:
            self.vad.ring_buffer.append(audio_chunk.copy())
            if self.vad.is_speaking:
                self.silence_after_speech_chunks += 1
                self.audio_buffer.extend(audio_chunk.tobytes())
                silence_ms = self.silence_after_speech_chunks * (self.chunk_size / self.sample_rate) * 1000.0
                should_end = self.silence_after_speech_chunks >= self.silence_required
                if self.turn_predictor is not None:
                    tail_bytes = bytes(self.audio_buffer[-self.sample_rate * 2 :])
                    tail_arr = np.frombuffer(tail_bytes, dtype=np.float32) if tail_bytes else None
                    pred = self.turn_predictor.predict_end_of_turn(
                        self._latest_partial_text, silence_ms, audio_tail=tail_arr
                    )
                    should_end = pred.action.value == "yield"

                if should_end:
                    audio_duration = time.time() - self._speech_start_time
                    self.vad.is_speaking = False
                    self.silence_after_speech_chunks = 0
                    self._speech_chunk_count = 0
                    self._latest_partial_text = ""
                    audio_copy = bytes(self.audio_buffer)
                    self.audio_buffer = bytearray()
                    threading.Thread(
                        target=self._process_final,
                        args=(audio_copy, audio_duration),
                        daemon=True,
                    ).start()

    def _emit_partial(self, audio_bytes: bytes) -> None:
        arr = np.frombuffer(audio_bytes, dtype=np.float32)
        if len(arr) / self.sample_rate < 0.25:
            return
        event = self.transcribe_array(arr, is_final=False)
        if event.text:
            self._latest_partial_text = event.text
            if self.on_partial_transcript:
                self.on_partial_transcript(event)

    def _process_final(self, audio_bytes: bytes, audio_duration: float) -> None:
        arr = np.frombuffer(audio_bytes, dtype=np.float32)
        if len(arr) / self.sample_rate < self.min_audio_seconds:
            return
        event = self.transcribe_array(arr, is_final=True)
        if not event.text:
            return
        if (
            self.backchannel_classifier
            and self.backchannel_classifier.is_backchannel(event.text)
        ):
            return
        if self.on_speech_detected:
            self.last_audio_array = arr
            self.on_speech_detected(event.text, audio_duration)

    def start_listening(self):
        import sounddevice as sd

        self.is_listening = True
        self.is_paused = False
        print(f"🎧 StreamingASR listening ({self.backend_name})...")
        with sd.InputStream(
            channels=1,
            samplerate=self.sample_rate,
            blocksize=self.chunk_size,
            dtype="float32",
            callback=self.audio_callback,
        ):
            while self.is_listening:
                sd.sleep(100)

    def stop_listening(self):
        self.is_listening = False

    def pause(self):
        self.is_paused = True
        self.audio_buffer = bytearray()
        self._barge_in_audio_buffer = bytearray()
        self.vad.ring_buffer.clear()

    def resume(self):
        self.is_paused = False
        self.audio_buffer = bytearray()
        self._barge_in_audio_buffer = bytearray()
        self.vad.ring_buffer.clear()

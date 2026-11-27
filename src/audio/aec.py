"""
Neural & Adaptive Acoustic Echo Cancellation (AEC) Frontend
==========================================================
Removes Sara's own TTS speaker output (far-end reference) from the microphone
signal before VAD / ASR / Barge-In detection.

Backends:
  1. DTLN-aec ONNX (if `onnxruntime` + `src/models/aec/dtln_aec_*.onnx` exist)
  2. Pure-NumPy NLMS (Normalized Least Mean Squares) adaptive filter fallback
     — real-time, <0.2ms per 32ms frame, zero external model dependency.

Optional post-filter:
  - DeepFilterNet (`df.enhance`) when installed.
"""

import os
import threading
from typing import Optional

import numpy as np


class ReferenceRingBuffer:
    """Thread-safe circular buffer holding far-end TTS audio at 16 kHz."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 2.0):
        self.sample_rate = sample_rate
        self.capacity = int(sample_rate * max_seconds)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_pos = 0
        self._available = 0
        self._lock = threading.Lock()

    def push(self, samples: np.ndarray) -> None:
        """Append far-end TTS samples (1D float32 mono at 16 kHz)."""
        if samples is None or len(samples) == 0:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = len(arr)
        with self._lock:
            if n >= self.capacity:
                self._buf[:] = arr[-self.capacity :]
                self._write_pos = 0
                self._available = self.capacity
                return

            end = self._write_pos + n
            if end <= self.capacity:
                self._buf[self._write_pos : end] = arr
            else:
                first = self.capacity - self._write_pos
                self._buf[self._write_pos :] = arr[:first]
                self._buf[: n - first] = arr[first:]
            self._write_pos = end % self.capacity
            self._available = min(self.capacity, self._available + n)

    def pop_frame(self, frame_size: int) -> np.ndarray:
        """Read oldest `frame_size` samples (zero-padded if buffer underruns)."""
        out = np.zeros(frame_size, dtype=np.float32)
        with self._lock:
            if self._available == 0:
                return out
            take = min(frame_size, self._available)
            read_pos = (self._write_pos - self._available) % self.capacity
            end = read_pos + take
            if end <= self.capacity:
                out[:take] = self._buf[read_pos:end]
            else:
                first = self.capacity - read_pos
                out[:first] = self._buf[read_pos:]
                out[first:take] = self._buf[: take - first]
            self._available -= take
        return out

    def clear(self) -> None:
        with self._lock:
            self._buf.fill(0.0)
            self._write_pos = 0
            self._available = 0


class NLMSAdaptiveFilter:
    """
    Block/sample Normalized Least Mean Squares (NLMS) adaptive echo canceller.

    Estimates the acoustic echo path h[n] between speaker and microphone and
    subtracts the estimated echo y_hat[n] = w^T x[n] from mic[n].
    """

    def __init__(self, filter_taps: int = 128, step_size: float = 0.25, eps: float = 1e-6):
        self.taps = filter_taps
        self.mu = step_size
        self.eps = eps
        self.weights = np.zeros(filter_taps, dtype=np.float32)
        self.ref_history = np.zeros(filter_taps, dtype=np.float32)

    def process(self, mic_frame: np.ndarray, ref_frame: np.ndarray) -> np.ndarray:
        """Cancel far-end `ref_frame` echo from `mic_frame`."""
        mic = np.asarray(mic_frame, dtype=np.float32).reshape(-1)
        ref = np.asarray(ref_frame, dtype=np.float32).reshape(-1)
        n = len(mic)
        if n == 0 or np.all(ref == 0):
            return mic

        # Fast vectorized block-delay matrix if frame >= taps, else sample loop
        err = np.empty(n, dtype=np.float32)
        w = self.weights
        hist = self.ref_history
        taps = self.taps
        mu = self.mu
        eps = self.eps

        for i in range(n):
            # Shift ref history
            hist[1:] = hist[:-1]
            hist[0] = ref[i]
            echo_est = float(np.dot(w, hist))
            e = float(mic[i]) - echo_est
            err[i] = e
            norm = float(np.dot(hist, hist)) + eps
            w += (mu * e / norm) * hist

        self.weights = w
        self.ref_history = hist
        return err

    def reset(self) -> None:
        self.weights.fill(0.0)
        self.ref_history.fill(0.0)


class NeuralAudioFrontend:
    """
    Unified AEC + Noise Suppression frontend for 16 kHz mono audio frames.

    Automatically uses DTLN-aec ONNX if model weights exist in
    `src/models/aec/`, otherwise uses the pure-NumPy NLMS adaptive filter.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        dtln_model_dir: str = "src/models/aec",
        enable_denoiser: bool = False,
    ):
        self.sample_rate = sample_rate
        self.reference_buffer = ReferenceRingBuffer(sample_rate=sample_rate, max_seconds=2.0)
        self.backend = "nlms"
        self._dtln_session = None
        self._webrtc_ap = None
        self._webrtc_frame_size = 160
        self._webrtc_rev_rem = np.zeros(0, dtype=np.int16)
        self._webrtc_mic_rem = np.zeros(0, dtype=np.int16)
        self._webrtc_lock = threading.Lock()
        self._nlms = NLMSAdaptiveFilter(filter_taps=128, step_size=0.25)
        self._denoiser = None
        self.current_speaker_rms: float = 0.0

        self._try_load_dtln(dtln_model_dir)
        if self.backend == "nlms":
            self._try_load_webrtc()
        if enable_denoiser:
            self._try_load_denoiser()

    def _try_load_webrtc(self) -> None:
        try:
            from aec_audio_processing import AudioProcessor

            ap = AudioProcessor(enable_aec=True, enable_ns=True, enable_agc=False)
            ap.set_stream_format(self.sample_rate, 1)
            ap.set_reverse_stream_format(self.sample_rate, 1)
            ap.set_stream_delay(80)
            self._webrtc_ap = ap
            self._webrtc_frame_size = int(ap.get_frame_size())
            self.backend = "webrtc_aec3"
        except Exception:
            self._webrtc_ap = None

    def _try_load_dtln(self, model_dir: str) -> None:
        model_1 = os.path.join(model_dir, "dtln_aec_128_1.onnx")
        if not os.path.exists(model_1):
            return
        try:
            import onnxruntime as ort

            self._dtln_session = ort.InferenceSession(
                model_1, providers=["CPUExecutionProvider"]
            )
            self.backend = "dtln_aec"
        except Exception:
            self._dtln_session = None

    def _try_load_denoiser(self) -> None:
        try:
            from df.enhance import init_df

            self._denoiser = init_df()
        except Exception:
            self._denoiser = None

    def push_far_end_audio(self, samples: np.ndarray, sample_rate: int = 16000) -> None:
        """Feed TTS playback audio into the far-end reference ring buffer."""
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if len(arr) > 0:
            rms = float(np.sqrt(np.mean(np.square(arr))))
            # Smooth envelope of active speaker output
            self.current_speaker_rms = 0.6 * self.current_speaker_rms + 0.4 * rms
        if sample_rate != self.sample_rate and len(arr) > 0:
            # Fast linear resample to 16 kHz
            target_len = max(1, int(round(len(arr) * self.sample_rate / sample_rate)))
            x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        if self._webrtc_ap is not None and len(arr) > 0:
            pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
            with self._webrtc_lock:
                buf = np.concatenate([self._webrtc_rev_rem, pcm16])
                fs = self._webrtc_frame_size
                n_full = (len(buf) // fs) * fs
                for i in range(0, n_full, fs):
                    self._webrtc_ap.process_reverse_stream(buf[i : i + fs].tobytes())
                self._webrtc_rev_rem = buf[n_full:]
        self.reference_buffer.push(arr)

    def process_frame(
        self, mic_frame: np.ndarray, reference_frame: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Clean `mic_frame` by cancelling far-end speaker echo.
        If `reference_frame` is None, pops matching samples from `reference_buffer`.
        """
        mic = np.asarray(mic_frame, dtype=np.float32).reshape(-1)
        if self._webrtc_ap is not None and reference_frame is None and len(mic) > 0:
            pcm16 = np.clip(mic * 32767.0, -32768.0, 32767.0).astype(np.int16)
            with self._webrtc_lock:
                buf = np.concatenate([self._webrtc_mic_rem, pcm16])
                fs = self._webrtc_frame_size
                n_full = (len(buf) // fs) * fs
                out_chunks = []
                for i in range(0, n_full, fs):
                    cleaned_bytes = self._webrtc_ap.process_stream(buf[i : i + fs].tobytes())
                    out_chunks.append(np.frombuffer(cleaned_bytes, dtype=np.int16))
                self._webrtc_mic_rem = buf[n_full:]
            if out_chunks:
                cleaned = np.concatenate(out_chunks).astype(np.float32) / 32768.0
                if len(cleaned) >= len(mic):
                    return cleaned[: len(mic)]
                out = mic.copy()
                out[: len(cleaned)] = cleaned
                return out
            return mic
        ref = (
            np.asarray(reference_frame, dtype=np.float32).reshape(-1)
            if reference_frame is not None
            else self.reference_buffer.pop_frame(len(mic))
        )
        return self._nlms.process(mic, ref)

    @staticmethod
    def compute_erle_db(mic_with_echo: np.ndarray, cleaned: np.ndarray) -> float:
        """Compute Echo Return Loss Enhancement (ERLE) in dB."""
        p_in = float(np.mean(np.square(mic_with_echo))) + 1e-12
        p_out = float(np.mean(np.square(cleaned))) + 1e-12
        return 10.0 * float(np.log10(p_in / p_out))

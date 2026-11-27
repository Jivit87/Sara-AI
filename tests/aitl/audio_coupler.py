"""
Acoustic Room & Loopback Coupler (Step 1 of REAL_VOICE_EVAL_PLAN)
==================================================================
Simulates physical MacBook speaker-to-mic acoustic coupling:
  - Captures Sara's live `OutputStream` audio blocks (`24 kHz`)
  - Resamples to `16 kHz`, applies configurable room echo delay (`60ms`)
    and room attenuation (`echo_gain`), plus optional ambient noise
  - Mixes room echo with simulated user microphone speech and feeds
    `StreamingASR.audio_callback()` in real time!
"""

import collections
import threading
import time
from typing import Deque, List, Optional

import numpy as np


class AcousticRoomCoupler:
    """Real-time software acoustic room loopback + OutputStream recorder."""

    def __init__(
        self,
        echo_delay_ms: float = 60.0,
        echo_gain: float = 0.22,
        noise_rms: float = 0.001,
    ):
        self.echo_delay_chunks = max(1, int(round(echo_delay_ms / 32.0)))
        self.echo_gain = echo_gain
        self.noise_rms = noise_rms

        self._lock = threading.Lock()
        self.recorded_output: List[np.ndarray] = []
        self.output_sample_rate: int = 24000
        self.first_audio_ts: Optional[float] = None
        self.abort_ts: Optional[float] = None
        self._echo_queue: Deque[np.ndarray] = collections.deque(maxlen=200)
        self._pending_16k = np.zeros(0, dtype=np.float32)
        self._rng = np.random.default_rng(123)

    def reset_recording(self) -> None:
        with self._lock:
            self.recorded_output.clear()
            self.first_audio_ts = None
            self.abort_ts = None
            self._echo_queue.clear()
            self._pending_16k = np.zeros(0, dtype=np.float32)

    def get_recorded_audio(self) -> np.ndarray:
        with self._lock:
            if not self.recorded_output:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self.recorded_output).reshape(-1)

    def _on_speaker_block(self, data: np.ndarray, sr: int) -> None:
        mono = np.asarray(data, dtype=np.float32).reshape(-1)
        now = time.perf_counter()
        with self._lock:
            self.output_sample_rate = sr
            if self.first_audio_ts is None:
                self.first_audio_ts = now
            self.recorded_output.append(mono.copy())

            # Resample to 16 kHz for mic echo coupling
            if sr != 16000 and len(mono) > 0:
                t_len = max(1, int(round(len(mono) * 16000 / sr)))
                x_o = np.linspace(0.0, 1.0, len(mono), endpoint=False)
                x_n = np.linspace(0.0, 1.0, t_len, endpoint=False)
                m16 = np.interp(x_n, x_o, mono).astype(np.float32)
            else:
                m16 = mono

            self._pending_16k = np.concatenate([self._pending_16k, m16])
            while len(self._pending_16k) >= 512:
                self._echo_queue.append(self._pending_16k[:512])
                self._pending_16k = self._pending_16k[512:]

    def pop_echo_chunk(self) -> np.ndarray:
        """Pop a 512-sample 16 kHz room-echo chunk (plus subtle ambient noise)."""
        with self._lock:
            if len(self._echo_queue) > self.echo_delay_chunks:
                echo = self._echo_queue.popleft() * self.echo_gain
            else:
                echo = np.zeros(512, dtype=np.float32)
        if self.noise_rms > 0:
            echo = echo + self._rng.normal(0.0, self.noise_rms, size=512).astype(np.float32)
        return echo.astype(np.float32)

    def make_output_stream_class(self):
        """Return a `sounddevice.OutputStream`-compatible class bound to this coupler."""
        coupler = self

        class CoupledOutputStream:
            def __init__(self, samplerate, channels, dtype, blocksize=1024):
                self.sr = samplerate
                self.aborted = False

            def start(self):
                pass

            def write(self, data):
                if self.aborted:
                    return
                coupler._on_speaker_block(data, self.sr)
                time.sleep(len(data) / self.sr)

            def abort(self):
                self.aborted = True
                coupler.abort_ts = time.perf_counter()

            def stop(self):
                pass

            def close(self):
                pass

        return CoupledOutputStream

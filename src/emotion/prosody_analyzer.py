"""
Acoustic Prosody Analyzer (Phase 3 — Deep Emotion Intelligence)
===============================================================
Extracts fine-grained paralinguistic cues from raw 16 kHz mono audio
in pure NumPy (<2 ms per utterance):
  - F0 pitch contour (mean, std, range) via normalized autocorrelation
  - Vocal tremor / jitter proxy (cycle-to-cycle F0 perturbation)
  - RMS energy mean & dynamic variance
  - Pause ratio (silence / hesitation proportion)
  - Speech rate (words per second)
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ProsodyFeatures:
    f0_mean: float = 0.0
    f0_std: float = 0.0
    f0_range: float = 0.0
    jitter_proxy: float = 0.0
    rms_mean: float = 0.0
    rms_std: float = 0.0
    pause_ratio: float = 0.0
    speech_rate_wps: float = 0.0


class ProsodyAnalyzer:
    """Fast pure-NumPy acoustic prosody extractor for 16 kHz speech."""

    def __init__(self, sample_rate: int = 16000, f0_min: float = 70.0, f0_max: float = 380.0):
        self.sample_rate = sample_rate
        self.min_lag = max(1, int(sample_rate / f0_max))
        self.max_lag = max(self.min_lag + 2, int(sample_rate / f0_min))

    def extract(self, audio: np.ndarray, word_count: int = 0) -> ProsodyFeatures:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(arr) < self.sample_rate * 0.15:
            return ProsodyFeatures()

        duration_s = len(arr) / self.sample_rate
        wps = (word_count / duration_s) if (word_count > 0 and duration_s > 0) else 0.0

        frame_len = int(0.030 * self.sample_rate)  # 30ms
        hop_len = int(0.015 * self.sample_rate)    # 15ms
        if len(arr) < frame_len:
            return ProsodyFeatures(speech_rate_wps=wps)

        rms_vals = []
        f0_vals = []
        silence_thresh = max(0.008, float(np.max(np.abs(arr))) * 0.08)

        for start in range(0, len(arr) - frame_len + 1, hop_len):
            frame = arr[start : start + frame_len]
            rms = float(np.sqrt(np.mean(np.square(frame))))
            rms_vals.append(rms)
            if rms < silence_thresh:
                continue

            # Autocorrelation F0 estimation on voiced frame
            frame_c = frame - np.mean(frame)
            energy = float(np.dot(frame_c, frame_c))
            if energy < 1e-8:
                continue
            ac = np.correlate(frame_c, frame_c, mode="full")[frame_len - 1 :]
            if self.max_lag >= len(ac):
                continue
            search = ac[self.min_lag : self.max_lag]
            if len(search) == 0:
                continue
            peak_idx = int(np.argmax(search))
            peak_val = float(search[peak_idx]) / energy
            if peak_val > 0.35:
                lag = self.min_lag + peak_idx
                f0_vals.append(self.sample_rate / lag)

        rms_arr = np.asarray(rms_vals, dtype=np.float32) if rms_vals else np.zeros(1, dtype=np.float32)
        pause_ratio = float(np.mean(rms_arr < silence_thresh))

        if len(f0_vals) >= 2:
            f0_arr = np.asarray(f0_vals, dtype=np.float32)
            f0_mean = float(np.mean(f0_arr))
            f0_std = float(np.std(f0_arr))
            f0_range = float(np.max(f0_arr) - np.min(f0_arr))
            jitter_proxy = float(np.mean(np.abs(np.diff(f0_arr))) / max(1.0, f0_mean))
        elif len(f0_vals) == 1:
            f0_mean, f0_std, f0_range, jitter_proxy = f0_vals[0], 0.0, 0.0, 0.0
        else:
            f0_mean = f0_std = f0_range = jitter_proxy = 0.0

        return ProsodyFeatures(
            f0_mean=round(f0_mean, 2),
            f0_std=round(f0_std, 2),
            f0_range=round(f0_range, 2),
            jitter_proxy=round(jitter_proxy, 4),
            rms_mean=round(float(np.mean(rms_arr)), 4),
            rms_std=round(float(np.std(rms_arr)), 4),
            pause_ratio=round(pause_ratio, 3),
            speech_rate_wps=round(wps, 2),
        )

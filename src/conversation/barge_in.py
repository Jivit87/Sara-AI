"""
Barge-In Detection
===================
Monitors the microphone during TTS playback to detect genuine user
interruptions while filtering out echoes, noise, and backchannels.

Uses four conditions that must ALL hold simultaneously:
  1. Grace period elapsed (ignore first 200ms of echo)
  2. Audio energy above threshold (above background noise)
  3. VAD probability above threshold (speech, not noise)
  4. Speech sustained for 300ms+ (not a transient)
"""

import time
import numpy as np


class BargeInDetector:
    """Detects real user interruptions during TTS playback."""

    def __init__(
        self,
        grace_period_ms: float = 200,
        energy_threshold: float = 0.03,
        vad_threshold: float = 0.7,
        min_speech_duration_ms: float = 300,
        aec_frontend=None,
    ):
        self.grace_period_ms = grace_period_ms
        self.energy_threshold = energy_threshold
        self.vad_threshold = vad_threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.aec_frontend = aec_frontend

        # Internal state
        self._tts_start_time: float = 0
        self._speech_frames: int = 0
        self._missed_frames: int = 0
        self._required_frames: int = max(2, int(round(min_speech_duration_ms / 32.0)))
        self._is_monitoring: bool = False

    def on_tts_start(self):
        """Call when TTS playback begins."""
        self._tts_start_time = time.time()
        self._speech_frames = 0
        self._missed_frames = 0
        self._is_monitoring = True

    def on_tts_stop(self):
        """Call when TTS playback ends."""
        self._is_monitoring = False
        self._speech_frames = 0
        self._missed_frames = 0

    def check(self, audio_chunk: np.ndarray, vad_probability: float) -> bool:
        """
        Check if the current audio represents a real barge-in.

        Args:
            audio_chunk: Raw float32 audio samples
            vad_probability: Speech probability from Silero-VAD (0.0–1.0)

        Returns:
            True if this is a genuine user interruption
        """
        if not self._is_monitoring:
            return False

        # Condition 1: Grace period — ignore echo right after TTS starts
        elapsed_ms = (time.time() - self._tts_start_time) * 1000
        if elapsed_ms < self.grace_period_ms:
            return False

        # Condition 2 & 3: Energy + VAD with 6-frame (~192ms) consonant/pause tolerance.
        # When WebRTC AEC3 or DTLN-aec is active, speaker echo is already cancelled
        # (~0.002-0.013 RMS, VAD <= 0.36), so normal user speech (~0.018+ RMS) can interrupt cleanly.
        # Only raise the threshold dynamically when falling back to unaligned NLMS.
        eff_thresh = self.energy_threshold
        eff_vad_thresh = self.vad_threshold
        backend = getattr(self.aec_frontend, "backend", "nlms") if self.aec_frontend is not None else "nlms"
        if self.aec_frontend is not None and backend not in ("dtln_aec", "webrtc_aec3"):
            spk_rms = getattr(self.aec_frontend, "current_speaker_rms", 0.0)
            if spk_rms > 0.005:
                eff_thresh = max(self.energy_threshold, min(0.070, spk_rms * 0.75))
                eff_vad_thresh = max(self.vad_threshold, 0.72)

        energy = float(np.sqrt(np.mean(audio_chunk ** 2)))
        if energy < eff_thresh or vad_probability < eff_vad_thresh:
            self._missed_frames += 1
            if self._missed_frames > 6:
                self._speech_frames = 0
            return False

        self._missed_frames = 0
        self._speech_frames += 1

        # Condition 4: Accumulated speech frames (robust across consonants/pauses)
        if self._speech_frames < self._required_frames:
            return False

        # All four conditions met — genuine barge-in
        return True

    def reset(self):
        """Reset all state."""
        self._tts_start_time = 0
        self._speech_frames = 0
        self._missed_frames = 0
        self._is_monitoring = False

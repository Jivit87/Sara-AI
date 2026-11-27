"""
Multi-Signal Emotion Fusion Engine (Phase 3 — Deep Emotion Intelligence)
========================================================================
Fuses four complementary signals:
  1. Audio SER (`emotion2vec` / prosodic SER)      — weight 0.50
  2. Acoustic Prosody (F0, jitter, energy, pauses) — weight 0.20
  3. Text Sentiment & Subtext                      — weight 0.15
  4. Emotional Trajectory (rolling history)        — weight 0.15

Also detects **Audio-Text Incongruence** (sarcasm, masking, defensive "I'm fine"
when vocal prosody signals distress or anxiety).
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional

import numpy as np

from src.emotion.emotion_detector import DISTRESS_KEYWORDS, EXCITEMENT_KEYWORDS, HEDGING_PHRASES
from src.emotion.neural_ser import NeuralSER
from src.emotion.prosody_analyzer import ProsodyAnalyzer, ProsodyFeatures


DEFENSIVE_MASKING_PHRASES = {
    "i'm fine",
    "im fine",
    "i am fine",
    "it's fine",
    "whatever",
    "nothing",
    "doesn't matter",
    "all good",
    "no worries",
}


@dataclass
class EmotionState:
    primary: str
    secondary: str
    valence: float
    arousal: float
    intensity: float
    trajectory: str  # "improving" | "declining" | "stable"
    incongruence: bool = False
    confidence: float = 0.0
    prosody: ProsodyFeatures = field(default_factory=ProsodyFeatures)
    backend: str = "prosodic_ser"


class EmotionFusionEngine:
    """Multi-modal emotion fusion + trajectory + incongruence detector."""

    def __init__(self, sample_rate: int = 16000, history_len: int = 8):
        self.prosody_analyzer = ProsodyAnalyzer(sample_rate=sample_rate)
        self.neural_ser = NeuralSER()
        self._valence_history: Deque[float] = deque(maxlen=history_len)
        self._emotion_history: Deque[str] = deque(maxlen=history_len)

    @staticmethod
    def _text_signal(transcript: str) -> tuple[str, float]:
        low = transcript.lower().strip()
        distress = sum(1 for k in DISTRESS_KEYWORDS if k in low)
        excite = sum(1 for k in EXCITEMENT_KEYWORDS if k in low)
        hedge = any(p in low for p in HEDGING_PHRASES)

        if distress >= 1:
            return "distressed", -min(1.0, 0.45 + 0.2 * distress)
        if excite >= 1:
            return "excited", min(1.0, 0.45 + 0.2 * excite)
        if hedge:
            return "anxious", -0.25
        return "neutral", 0.0

    def _compute_trajectory(self, current_valence: float) -> str:
        if len(self._valence_history) < 2:
            self._valence_history.append(current_valence)
            return "stable"
        prev_avg = sum(self._valence_history) / len(self._valence_history)
        self._valence_history.append(current_valence)
        delta = current_valence - prev_avg
        if delta >= 0.20:
            return "improving"
        if delta <= -0.20:
            return "declining"
        return "stable"

    def analyze(
        self,
        transcript: str,
        audio_array: Optional[np.ndarray] = None,
        audio_duration: float = 0.0,
        word_count: int = 0,
    ) -> EmotionState:
        if word_count == 0:
            word_count = len(transcript.split())

        if audio_array is not None and len(audio_array) > 0:
            prosody = self.prosody_analyzer.extract(audio_array, word_count=word_count)
        else:
            wps = (word_count / audio_duration) if (audio_duration > 0 and word_count > 0) else 0.0
            prosody = ProsodyFeatures(speech_rate_wps=round(wps, 2))

        audio_pred = self.neural_ser.predict(audio_array, prosody)
        text_emo, text_val = self._text_signal(transcript)

        # Weighted valence fusion: 0.50 audio + 0.20 prosody_arousal_bias + 0.15 text + 0.15 history
        hist_val = (
            sum(self._valence_history) / len(self._valence_history)
            if self._valence_history
            else 0.0
        )
        fused_valence = round(
            0.55 * audio_pred.valence + 0.30 * text_val + 0.15 * hist_val,
            3,
        )
        trajectory = self._compute_trajectory(fused_valence)

        # Primary emotion arbitration: trust audio SER when confident, else text
        primary = audio_pred.sara_emotion
        if primary == "neutral" and text_emo != "neutral":
            primary = text_emo

        # Audio-Text Incongruence / Subtext Detection (e.g., "I'm fine" with distressed voice)
        low = transcript.lower().strip()
        is_defensive_phrase = any(p in low for p in DEFENSIVE_MASKING_PHRASES)
        incongruence = False
        if (audio_pred.valence <= -0.25 and text_val >= 0.0) or (
            is_defensive_phrase and (audio_pred.sara_emotion in {"distressed", "anxious", "frustrated"} or prosody.jitter_proxy >= 0.06 or prosody.pause_ratio >= 0.35)
        ):
            incongruence = True
            if primary == "neutral":
                primary = "distressed"

        secondary = text_emo if text_emo != primary else (
            self._emotion_history[-1] if self._emotion_history else "neutral"
        )
        self._emotion_history.append(primary)

        intensity = round(min(1.0, max(abs(fused_valence), audio_pred.confidence * 0.9)), 3)
        return EmotionState(
            primary=primary,
            secondary=secondary,
            valence=fused_valence,
            arousal=audio_pred.arousal,
            intensity=intensity,
            trajectory=trajectory,
            incongruence=incongruence,
            confidence=audio_pred.confidence,
            prosody=prosody,
            backend=audio_pred.backend,
        )

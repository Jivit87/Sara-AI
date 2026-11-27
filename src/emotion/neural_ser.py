"""
Neural Speech Emotion Recognition (Phase 3 — emotion2vec + Prosodic Fallback)
=============================================================================
Supports:
  1. `funasr` `iic/emotion2vec_plus_base` (9-class universal SER) when installed
  2. Calibrated Acoustic-Prosodic SER fallback (F0, jitter, energy, pause, WPS)

Maps 9-class categorical probabilities onto Russell Circumplex (Valence, Arousal)
and SARA's companion emotion taxonomy.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from src.emotion.prosody_analyzer import ProsodyFeatures


# Russell Circumplex projection (valence, arousal) for emotion2vec 9-class labels
CIRCUMPLEX_MAP: Dict[str, tuple] = {
    "happy": (0.85, 0.70),
    "surprised": (0.35, 0.85),
    "neutral": (0.00, 0.00),
    "sad": (-0.80, -0.55),
    "fearful": (-0.70, 0.75),
    "angry": (-0.75, 0.85),
    "disgusted": (-0.65, 0.30),
    "other": (0.00, 0.10),
    "unknown": (0.00, 0.00),
}

SARA_EMOTION_MAP: Dict[str, str] = {
    "angry": "frustrated",
    "happy": "excited",
    "sad": "distressed",
    "surprised": "surprised",
    "fearful": "anxious",
    "disgusted": "uncomfortable",
    "neutral": "neutral",
    "other": "neutral",
    "unknown": "neutral",
}


@dataclass
class AudioEmotionPrediction:
    raw_label: str
    sara_emotion: str
    confidence: float
    valence: float
    arousal: float
    scores: Dict[str, float]
    backend: str = "prosodic_ser"


class NeuralSER:
    """Universal Speech Emotion Recognition (emotion2vec + acoustic fallback)."""

    def __init__(self, model_id: str = "iic/emotion2vec_plus_base"):
        self.model_id = model_id
        self._model = None
        self.backend = "prosodic_ser"
        self._try_load_emotion2vec()

    def _try_load_emotion2vec(self) -> None:
        try:
            from funasr import AutoModel  # type: ignore

            self._model = AutoModel(model=self.model_id)
            self.backend = "emotion2vec"
            print(f"💜 NeuralSER loaded {self.model_id}")
        except Exception:
            self._model = None

    def predict(
        self, audio: Optional[np.ndarray], prosody: ProsodyFeatures
    ) -> AudioEmotionPrediction:
        """Predict emotion from raw audio waveform + extracted prosody."""
        if self._model is not None and audio is not None and len(audio) > 0:
            try:
                res = self._model.generate(
                    input=audio, granularity="utterance", extract_embedding=False
                )
                if res and isinstance(res, list):
                    labels = res[0].get("labels", [])
                    probs = res[0].get("scores", [])
                    score_dict = {
                        lbl.split("/")[-1].lower(): float(sc)
                        for lbl, sc in zip(labels, probs)
                    }
                    if score_dict:
                        return self._build_prediction(score_dict, backend="emotion2vec")
            except Exception:
                pass

        # Acoustic-prosodic SER fallback
        scores = self._prosodic_scores(prosody)
        return self._build_prediction(scores, backend="prosodic_ser")

    @staticmethod
    def _prosodic_scores(p: ProsodyFeatures) -> Dict[str, float]:
        """Map acoustic prosody markers to 9-class probability distribution."""
        scores = {
            "angry": 0.05,
            "fearful": 0.05,
            "happy": 0.08,
            "sad": 0.05,
            "surprised": 0.04,
            "disgusted": 0.02,
            "neutral": 0.45,
        }
        if p.f0_mean == 0.0 and p.rms_mean == 0.0:
            scores["neutral"] = 1.0
            return scores

        # High jitter / vocal tremor (not normal pitch inflection) -> anxious/fearful
        if p.jitter_proxy >= 0.15:
            scores["fearful"] += 0.42
            scores["sad"] += 0.18
            scores["neutral"] -= 0.20

        # High energy + wide pitch range + fast speech -> happy or angry
        if p.rms_mean >= 0.08 and p.f0_range >= 45.0:
            if p.f0_mean >= 185.0:
                scores["happy"] += 0.45
                scores["surprised"] += 0.12
            else:
                scores["angry"] += 0.45
            scores["neutral"] -= 0.25

        # Low energy + flat pitch + high pause ratio -> sad (calibrated for quiet real mics)
        if p.rms_mean > 0 and p.rms_mean <= 0.015 and p.pause_ratio >= 0.45 and p.f0_std <= 14.0:
            scores["sad"] += 0.48
            scores["neutral"] -= 0.25

        # Fast speech with moderate energy -> anxious/excited
        if p.speech_rate_wps >= 2.8:
            scores["fearful"] += 0.22
            scores["happy"] += 0.15

        # Normalize to probabilities
        clipped = {k: max(0.001, v) for k, v in scores.items()}
        total = sum(clipped.values())
        return {k: round(v / total, 4) for k, v in clipped.items()}

    @staticmethod
    def _build_prediction(
        scores: Dict[str, float], backend: str
    ) -> AudioEmotionPrediction:
        top_label = max(scores, key=scores.get)
        conf = float(scores[top_label])
        valence = sum(
            prob * CIRCUMPLEX_MAP.get(lbl, (0.0, 0.0))[0]
            for lbl, prob in scores.items()
        )
        arousal = sum(
            prob * CIRCUMPLEX_MAP.get(lbl, (0.0, 0.0))[1]
            for lbl, prob in scores.items()
        )
        return AudioEmotionPrediction(
            raw_label=top_label,
            sara_emotion=SARA_EMOTION_MAP.get(top_label, "neutral"),
            confidence=round(conf, 3),
            valence=round(valence, 3),
            arousal=round(arousal, 3),
            scores=scores,
            backend=backend,
        )

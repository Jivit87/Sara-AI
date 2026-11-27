"""
Emotional Response Adapter (Phase 3 — Deep Emotion Intelligence)
================================================================
Maps detected `EmotionState` to dynamic LLM & TTS control parameters:
  - `tts_speed`, `tts_pitch_shift`
  - `llm_temperature`, `max_tokens`
  - `response_strategy` (e.g. `validate_first`, `ground_and_breathe`, `gentle_subtext_check`)
  - `silence_tolerance`
"""

from typing import Any, Dict

from src.emotion.fusion_engine import EmotionState


ADAPTATION_PROFILES: Dict[str, Dict[str, Any]] = {
    "distressed": {
        "tts_speed": 0.90,
        "tts_pitch_shift": -0.5,
        "llm_temperature": 0.60,
        "max_tokens": 80,
        "response_strategy": "validate_first",
        "silence_tolerance": 10,
    },
    "anxious": {
        "tts_speed": 0.95,
        "tts_pitch_shift": -0.3,
        "llm_temperature": 0.65,
        "max_tokens": 95,
        "response_strategy": "ground_and_breathe",
        "silence_tolerance": 8,
    },
    "frustrated": {
        "tts_speed": 0.95,
        "tts_pitch_shift": -0.2,
        "llm_temperature": 0.65,
        "max_tokens": 100,
        "response_strategy": "acknowledge_without_defensiveness",
        "silence_tolerance": 7,
    },
    "excited": {
        "tts_speed": 1.08,
        "tts_pitch_shift": 0.3,
        "llm_temperature": 0.95,
        "max_tokens": 160,
        "response_strategy": "celebrate_and_explore",
        "silence_tolerance": 5,
    },
    "surprised": {
        "tts_speed": 1.05,
        "tts_pitch_shift": 0.2,
        "llm_temperature": 0.90,
        "max_tokens": 140,
        "response_strategy": "match_curiosity",
        "silence_tolerance": 5,
    },
    "neutral": {
        "tts_speed": 1.00,
        "tts_pitch_shift": 0.0,
        "llm_temperature": 0.85,
        "max_tokens": 150,
        "response_strategy": "conversational",
        "silence_tolerance": 6,
    },
}


class EmotionalResponseAdapter:
    """Selects LLM & TTS adaptation profile from an `EmotionState`."""

    @staticmethod
    def adapt(state: EmotionState) -> Dict[str, Any]:
        profile = dict(ADAPTATION_PROFILES.get(state.primary, ADAPTATION_PROFILES["neutral"]))
        if state.incongruence:
            profile["response_strategy"] = "gentle_subtext_check"
            profile["llm_temperature"] = min(profile["llm_temperature"], 0.65)
            profile["max_tokens"] = min(profile["max_tokens"], 90)
        if state.trajectory == "declining":
            profile["tts_speed"] = round(min(profile["tts_speed"], 0.92), 2)
        return profile

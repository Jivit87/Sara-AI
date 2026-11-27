"""
Conversation Quality Evaluator (Phase 8 — Self-Improving System)
================================================================
Scores each (Sara response -> User next turn) pair across 5 signals:
  - Engagement        : User response length & continuity
  - Emotional impact  : Valence shift (after - before)
  - Naturalness       : Absence of robotic AI clichés
  - Brevity           : Concise spoken length (ideal <= 45 words)
  - Repair detection  : Penalizes user repair ("that's not what I meant")
"""

from dataclasses import dataclass
from typing import Dict


ROBOTIC_CLICHES = (
    "as an ai",
    "i'd be happy to",
    "i am here to assist",
    "how may i help",
    "as a language model",
)

REPAIR_PHRASES = (
    "that's not what i meant",
    "thats not what i meant",
    "you misunderstood",
    "no, i said",
    "that's not it",
    "listen to what i said",
)


@dataclass
class TurnQualityScore:
    overall: float
    breakdown: Dict[str, float]
    repair_detected: bool
    sara_word_count: int
    sara_asked_question: bool


class ConversationEvaluator:
    """Evaluates turn-level conversational quality from observable user signals."""

    @staticmethod
    def score_turn(
        sara_response: str,
        user_next_response: str,
        valence_before: float = 0.0,
        valence_after: float = 0.0,
    ) -> TurnQualityScore:
        user_words = len(user_next_response.split())
        sara_words = len(sara_response.split())
        low_user = user_next_response.lower()
        low_sara = sara_response.lower()

        repair = any(p in low_user for p in REPAIR_PHRASES)

        # 1. Engagement (0..1)
        if repair:
            engagement = 0.15
        elif user_words >= 12:
            engagement = 0.95
        elif user_words >= 5:
            engagement = 0.75
        elif user_words >= 2:
            engagement = 0.50
        else:
            engagement = 0.25

        # 2. Emotional impact (0..1, centered at 0.5)
        delta = valence_after - valence_before
        emotional_impact = max(0.0, min(1.0, 0.5 + delta * 0.5))

        # 3. Naturalness (0..1)
        cliche_hits = sum(1 for c in ROBOTIC_CLICHES if c in low_sara)
        naturalness = max(0.0, 1.0 - 0.4 * cliche_hits)

        # 4. Brevity (0..1 — voice responses shine at 8–45 words)
        if 6 <= sara_words <= 45:
            brevity = 1.0
        elif sara_words < 6:
            brevity = 0.70
        else:
            brevity = max(0.2, 1.0 - (sara_words - 45) / 80.0)

        # 5. Repair penalty
        repair_score = 0.0 if repair else 1.0

        breakdown = {
            "engagement": round(engagement, 3),
            "emotional_impact": round(emotional_impact, 3),
            "naturalness": round(naturalness, 3),
            "brevity": round(brevity, 3),
            "no_repair": repair_score,
        }
        overall = round(
            0.30 * engagement
            + 0.25 * emotional_impact
            + 0.20 * naturalness
            + 0.15 * brevity
            + 0.10 * repair_score,
            3,
        )
        return TurnQualityScore(
            overall=overall,
            breakdown=breakdown,
            repair_detected=repair,
            sara_word_count=sara_words,
            sara_asked_question=("?" in sara_response),
        )

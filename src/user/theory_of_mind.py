"""
Theory of Mind Engine (Phase 7 — User Modeling & Theory of Mind)
================================================================
Infers the user's unstated mental state:
  - BELIEF: What they believe right now (e.g., self-doubt, helplessness, pride)
  - WANT:   What they want from Sara (validation vs advice vs space vs celebration)
  - SUBTEXT: What isn't being said explicitly
  - STRATEGY: Best conversational strategy for Sara
"""

from dataclasses import dataclass
from typing import Optional

from src.user.user_model import UserModel


@dataclass
class MentalState:
    belief: str
    want: str  # "validation" | "advice" | "space" | "celebration" | "information"
    subtext: str
    recommended_strategy: str
    confidence: float = 0.8


class TheoryOfMindEngine:
    """Lightweight, real-time belief-desire-intention (BDI) inference."""

    def infer(
        self,
        transcript: str,
        emotional_state: str = "neutral",
        user_model: Optional[UserModel] = None,
        incongruence: bool = False,
    ) -> MentalState:
        low = transcript.lower().strip()
        advice_ok = user_model.profile.get("advice_seeking", True) if user_model else True

        # 1. User explicitly wants space
        if any(p in low for p in ("give me a minute", "need space", "leave me alone", "talk later")):
            return MentalState(
                belief="Needs emotional breathing room",
                want="space",
                subtext="Overwhelmed or not ready to unpack yet",
                recommended_strategy="gentle_space",
                confidence=0.92,
            )

        # 2. User explicitly asks for advice/action
        if any(p in low for p in ("what should i do", "how do i fix", "any advice", "help me figure out")):
            return MentalState(
                belief="Facing a problem and looking for perspective",
                want="advice",
                subtext="Open to constructive options",
                recommended_strategy="collaborative_problem_solving",
                confidence=0.90,
            )

        # 3. Masked distress / incongruence ("I'm fine" with distressed voice)
        if incongruence or any(p in low for p in ("i'm fine", "whatever", "doesn't matter")):
            return MentalState(
                belief="Feels unheard or reluctant to burden others",
                want="validation",
                subtext="Masking real distress behind brief/dismissive words",
                recommended_strategy="gentle_subtext_check",
                confidence=0.88,
            )

        # 4. Distressed / anxious -> default to validation, NOT unsolicited fixing
        if emotional_state in ("distressed", "anxious", "frustrated") or any(
            p in low for p in ("just venting", "failed", "messed up", "exhausted", "overwhelmed")
        ):
            strat = "validate_only_no_advice" if not advice_ok or "venting" in low else "validate_before_fixing"
            return MentalState(
                belief="Carrying emotional weight or self-criticism",
                want="validation",
                subtext="Needs presence and empathy before any solutions",
                recommended_strategy=strat,
                confidence=0.87,
            )

        # 5. Excited / celebrating
        if emotional_state == "excited" or any(
            p in low for p in ("got the job", "accepted", "promoted", "amazing news", "we did it")
        ):
            return MentalState(
                belief="Proud and energized by a win",
                want="celebration",
                subtext="Wants Sara to share in their excitement",
                recommended_strategy="celebrate_and_explore",
                confidence=0.91,
            )

        # 6. Default conversational / informational
        return MentalState(
            belief="Engaged in normal dialogue",
            want="information" if "?" in low else "connection",
            subtext="None",
            recommended_strategy="conversational",
            confidence=0.75,
        )

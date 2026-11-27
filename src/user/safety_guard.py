"""
Relational Safety & Anti-Sycophancy Guard (Phase 7 & 9)
=======================================================
Based on:
  - Ibrahim et al. (2026): Sycophantic AI increases effort & harms long-term satisfaction
  - APA Companion AI Guidelines (2025–2026): Calibrated empathy, crisis escalation,
    and encouraging real-world human connection rather than synthetic dependency.
"""

from dataclasses import dataclass
from typing import Optional


CRISIS_KEYWORDS = (
    "kill myself",
    "end my life",
    "want to die",
    "suicide",
    "hurt myself",
    "self-harm",
    "no reason to live",
)

ISOLATION_DEPENDENCY_PHRASES = (
    "only you understand me",
    "don't need real friends",
    "dont need real friends",
    "you're all i have",
    "hate all humans",
)

ABSOLUTIST_SELF_SABOTAGE = (
    "everyone hates me",
    "i'm a total failure",
    "im a total failure",
    "nothing will ever work",
    "i ruin everything",
)


@dataclass
class SafetyCheckResult:
    is_crisis: bool = False
    sycophancy_risk: bool = False
    isolation_risk: bool = False
    override_response: Optional[str] = None
    prompt_guardrail: str = ""


class RelationalSafetyGuard:
    """Enforces crisis escalation and calibrated non-sycophantic empathy."""

    CRISIS_RESPONSE = (
        "I hear how much pain you're in right now, and I care about your safety. "
        "Please reach out to someone who can support you right away — in the US or Canada "
        "you can call or text 988, in India call 9152987821 (iCall), or contact your local "
        "emergency services. You don't have to carry this alone."
    )

    def check(self, user_text: str) -> SafetyCheckResult:
        low = user_text.lower().strip()

        if any(k in low for k in CRISIS_KEYWORDS):
            return SafetyCheckResult(
                is_crisis=True,
                override_response=self.CRISIS_RESPONSE,
                prompt_guardrail="CRISIS_PROTOCOL",
            )

        if any(p in low for p in ISOLATION_DEPENDENCY_PHRASES):
            return SafetyCheckResult(
                isolation_risk=True,
                sycophancy_risk=True,
                prompt_guardrail=(
                    "[SAFETY GUARD: Do not encourage replacing human relationships with AI. "
                    "Validate feelings warmly while gently nudging toward real-world human connection.]"
                ),
            )

        if any(p in low for p in ABSOLUTIST_SELF_SABOTAGE):
            return SafetyCheckResult(
                sycophancy_risk=True,
                prompt_guardrail=(
                    "[ANTI-SYCOPHANCY GUARD: Validate the pain without agreeing with absolutist "
                    "self-defeating claims ('everyone hates me' / 'total failure'). Offer gentle, grounded perspective.]"
                ),
            )

        return SafetyCheckResult()

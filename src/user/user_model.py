"""
Dynamic Persistent User Model (Phase 7 — User Modeling & Theory of Mind)
========================================================================
Continuously learns user communication preferences, emotional patterns,
and relationship rapport across sessions.
"""

import json
import os
import threading
import time
from typing import Any, Dict


class UserModel:
    """Thread-safe, JSON-persisted evolving user model."""

    def __init__(self, persist_path: str = "./data/user_model.json"):
        self.persist_path = persist_path
        self._lock = threading.RLock()
        self.profile: Dict[str, Any] = {
            "name": None,
            "location": None,
            "occupation": None,
            "verbosity": "moderate",      # "terse" | "moderate" | "verbose"
            "advice_seeking": True,       # False if user prefers validation-only
            "question_tolerance": 2,
            "trust_level": 0.5,
            "rapport_phase": "building",  # "building" -> "comfortable" -> "deep"
            "interaction_count": 0,
            "stress_triggers": [],
            "joy_triggers": [],
            "updated_at": time.time(),
        }
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.profile.update(data)
            except Exception:
                pass

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)
            self.profile["updated_at"] = time.time()
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(self.profile, f, indent=2)

    def observe_turn(self, user_text: str, emotional_state: str = "neutral") -> None:
        """Update preferences and rapport from a user utterance."""
        low = user_text.lower().strip()
        with self._lock:
            self.profile["interaction_count"] += 1
            n = self.profile["interaction_count"]

            # Implicit verbosity adaptation
            if any(p in low for p in (
                "be brief", "short answer", "shorter", "tldr", "quick answer",
                "super short", "keep it short", "one sentence", "briefly", "concise",
            )):
                self.profile["verbosity"] = "terse"
            elif any(p in low for p in ("explain in detail", "tell me everything", "elaborate")):
                self.profile["verbosity"] = "verbose"

            # Advice vs. listening preference
            if any(p in low for p in ("just listen", "don't need advice", "not looking for advice", "just venting")):
                self.profile["advice_seeking"] = False
            elif any(p in low for p in ("what should i do", "any advice", "help me decide")):
                self.profile["advice_seeking"] = True

            # Gradual rapport progression
            if emotional_state in ("distressed", "anxious", "excited") or len(low.split()) > 20:
                self.profile["trust_level"] = round(min(1.0, self.profile["trust_level"] + 0.02), 3)
            if self.profile["trust_level"] >= 0.8 or n >= 40:
                self.profile["rapport_phase"] = "deep"
            elif self.profile["trust_level"] >= 0.6 or n >= 15:
                self.profile["rapport_phase"] = "comfortable"

    def summary(self) -> str:
        with self._lock:
            return (
                f"verbosity={self.profile['verbosity']}, "
                f"advice_seeking={self.profile['advice_seeking']}, "
                f"rapport={self.profile['rapport_phase']} (trust={self.profile['trust_level']:.2f})"
            )

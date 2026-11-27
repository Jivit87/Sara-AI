"""
Adaptive Parameter Optimizer (Phase 8 — Self-Improving System)
==============================================================
Continuously tunes Sara's conversational parameters (`max_tokens`,
`temperature`, `question_probability`) from accumulated `TurnQualityScore`s.
Persisted to JSON so Sara's tuning carries across sessions.
"""

import json
import os
import threading
from typing import Any, Dict, List

from src.user.evaluator import TurnQualityScore


class AdaptiveOptimizer:
    """Bounded online hill-climbing optimizer for conversational parameters."""

    def __init__(self, persist_path: str = "./data/adaptive_params.json"):
        self.persist_path = persist_path
        self._lock = threading.RLock()
        self.params: Dict[str, Any] = {
            "max_tokens": 150,
            "temperature": 0.85,
            "question_probability": 0.50,
            "updates": 0,
        }
        self.history: List[TurnQualityScore] = []
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.params.update(data)
            except Exception:
                pass

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(self.params, f, indent=2)

    def record_and_update(self, score: TurnQualityScore) -> Dict[str, Any]:
        """Record a turn score and apply bounded parameter updates."""
        with self._lock:
            self.history.append(score)
            self.history = self.history[-50:]

            # 1. If long responses (>45 words) score poorly on engagement, tighten max_tokens
            if score.sara_word_count > 45 and score.breakdown["engagement"] < 0.5:
                self.params["max_tokens"] = max(70, int(self.params["max_tokens"] * 0.90))
            elif score.overall >= 0.80 and score.sara_word_count >= 25:
                self.params["max_tokens"] = min(200, int(self.params["max_tokens"] + 5))

            # 2. If user disengages or repairs after a question, lower question_probability
            if score.sara_asked_question and (score.repair_detected or score.breakdown["engagement"] < 0.45):
                self.params["question_probability"] = round(
                    max(0.15, self.params["question_probability"] * 0.85), 3
                )
            elif score.sara_asked_question and score.breakdown["engagement"] >= 0.85:
                self.params["question_probability"] = round(
                    min(0.80, self.params["question_probability"] + 0.03), 3
                )

            # 3. Gentle temperature tuning from emotional impact
            if score.breakdown["emotional_impact"] >= 0.70:
                self.params["temperature"] = round(
                    min(0.95, self.params["temperature"] + 0.02), 3
                )
            elif score.repair_detected:
                self.params["temperature"] = round(
                    max(0.55, self.params["temperature"] - 0.03), 3
                )

            self.params["updates"] += 1
            return dict(self.params)

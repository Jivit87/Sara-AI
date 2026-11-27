"""
Tier 1: Working Memory (Always-in-Prompt Real-Time State)
========================================================
Maintains a compact, persistent representation of the user's core profile,
current emotional state, active topics, and relationship state.
Injected directly into SaraBrain's system context (<150 tokens).
"""

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional


class WorkingMemory:
    """Thread-safe, JSON-persisted Tier 1 working memory."""

    def __init__(self, persist_path: str = "./data/working_memory.json"):
        self.persist_path = persist_path
        self._lock = threading.RLock()
        self.state: Dict[str, Any] = {
            "user_profile": {
                "name": None,
                "location": None,
                "occupation": None,
                "preferences": [],
            },
            "emotional_state": {
                "mood": "neutral",
                "intensity": 0.0,
                "last_shift_ts": None,
            },
            "active_topics": [],
            "relationship": {
                "trust_level": 0.5,
                "rapport_phase": "building",
            },
            "updated_at": time.time(),
        }
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if k in self.state and isinstance(v, dict) and isinstance(self.state[k], dict):
                            self.state[k].update(v)
                        else:
                            self.state[k] = v
            except Exception:
                pass

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)
            self.state["updated_at"] = time.time()
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)

    def update_emotion(self, mood: str, intensity: float = 0.5) -> None:
        with self._lock:
            prev = self.state["emotional_state"]["mood"]
            self.state["emotional_state"]["mood"] = mood
            self.state["emotional_state"]["intensity"] = round(float(intensity), 2)
            if mood != prev:
                self.state["emotional_state"]["last_shift_ts"] = time.time()

    def update_profile(self, **kwargs: Any) -> None:
        with self._lock:
            prof = self.state["user_profile"]
            for k, v in kwargs.items():
                if v is None:
                    continue
                if k == "preference" and isinstance(v, str):
                    if v not in prof["preferences"]:
                        prof["preferences"].append(v)
                        prof["preferences"] = prof["preferences"][-10:]
                elif k in prof:
                    prof[k] = v
        self.save()

    def push_topic(self, topic: str, max_topics: int = 5) -> None:
        topic = topic.strip()
        if not topic:
            return
        with self._lock:
            topics: List[str] = self.state["active_topics"]
            if topic in topics:
                topics.remove(topic)
            topics.append(topic)
            self.state["active_topics"] = topics[-max_topics:]

    def render_prompt_block(self) -> str:
        """Render a compact Tier 1 working-memory block for the LLM prompt."""
        with self._lock:
            prof = self.state["user_profile"]
            emo = self.state["emotional_state"]
            topics = self.state["active_topics"]
            rel = self.state["relationship"]

            parts = []
            id_bits = [
                f"{k}={prof[k]}"
                for k in ("name", "location", "occupation")
                if prof.get(k)
            ]
            if id_bits:
                parts.append("User(" + ", ".join(id_bits) + ")")
            if prof.get("preferences"):
                parts.append("Prefs: " + ", ".join(prof["preferences"][-4:]))
            if emo.get("mood") and emo["mood"] != "neutral":
                parts.append(f"Mood: {emo['mood']} ({emo.get('intensity', 0.5):.1f})")
            if topics:
                parts.append("Active topics: " + ", ".join(topics[-3:]))
            parts.append(f"Rapport: {rel.get('rapport_phase', 'building')} (trust={rel.get('trust_level', 0.5):.1f})")
            return "[WORKING MEMORY] " + " | ".join(parts)

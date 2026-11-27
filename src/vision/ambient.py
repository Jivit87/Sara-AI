"""
Ambient Context Awareness (Phase 6 — Multimodal Perception)
===========================================================
Collects lightweight, privacy-safe environmental & system signals on macOS:
  - Time of day & day of week
  - Battery percentage & AC/charging status (via `pmset -g batt`)
  - Continuous session duration / time since last break
"""

import re
import subprocess
import time
from datetime import datetime
from typing import Any, Dict, Optional


class AmbientContext:
    """Passive environmental & system context provider."""

    def __init__(self):
        self.session_start_ts: float = time.time()
        self.last_break_ts: float = self.session_start_ts

    @staticmethod
    def _time_period(hour: int) -> str:
        if 5 <= hour < 12:
            return "morning"
        if 12 <= hour < 17:
            return "afternoon"
        if 17 <= hour < 22:
            return "evening"
        return "late_night"

    @staticmethod
    def get_battery_status() -> Dict[str, Any]:
        """Query macOS battery percentage and power source via `pmset`."""
        try:
            out = subprocess.check_output(
                ["pmset", "-g", "batt"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            )
            m_pct = re.search(r"(\d+)%", out)
            pct = int(m_pct.group(1)) if m_pct else None
            charging = "AC Power" in out or "charging;" in out
            return {"battery_pct": pct, "on_ac_power": charging}
        except Exception:
            return {"battery_pct": None, "on_ac_power": None}

    def record_break(self) -> None:
        self.last_break_ts = time.time()

    def get_signals(self, include_battery: bool = True) -> Dict[str, Any]:
        now = datetime.now()
        batt = self.get_battery_status() if include_battery else {}
        session_mins = round((time.time() - self.session_start_ts) / 60.0, 1)
        since_break_mins = round((time.time() - self.last_break_ts) / 60.0, 1)
        return {
            "time_str": now.strftime("%I:%M %p"),
            "time_period": self._time_period(now.hour),
            "day_of_week": now.strftime("%A"),
            "session_minutes": session_mins,
            "minutes_since_break": since_break_mins,
            **batt,
        }

    def render_context_summary(self, include_battery: bool = True) -> str:
        sig = self.get_signals(include_battery=include_battery)
        parts = [f"{sig['day_of_week']} {sig['time_period']} ({sig['time_str']})"]
        pct = sig.get("battery_pct")
        if pct is not None and pct <= 15 and not sig.get("on_ac_power"):
            parts.append(f"low battery ({pct}%)")
        if sig["minutes_since_break"] >= 90:
            parts.append(f"user active {sig['minutes_since_break']:.0f}m without break")
        return "Ambient: " + ", ".join(parts)

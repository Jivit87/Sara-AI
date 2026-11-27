"""
ReAct Agentic Planner with Voice-First Instant Acknowledgment (Phase 5)
=======================================================================
Implements Thought -> Action -> Observation -> Spoken Response.
For network/slow tools (`requires_ack=True`), yields an immediate spoken
acknowledgment ("Let me check on that for you...") BEFORE executing the tool
so the voice loop never hits dead air.
"""

import json
import re
from typing import Any, Dict, Generator, Optional, Tuple

from src.tools.tool_registry import ToolRegistry, ToolResult


class AgenticPlanner:
    """Routes actionable user requests to tools and formats spoken results."""

    def __init__(
        self,
        registry: ToolRegistry,
        groq_client: Any = None,
        model: str = "llama-3.3-70b-versatile",
    ):
        self.registry = registry
        self.groq = groq_client
        self.model = model

    @staticmethod
    def detect_tool_intent_fast(user_input: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """
        Zero-latency (<0.1ms) rule router for common voice commands.
        Returns `(tool_name, kwargs)` or None if conversational.
        """
        text = user_input.strip()
        low = text.lower()

        # Reminder creation
        m_rem = re.search(
            r"\b(?:set a reminder|remind me)(?:\s+to)?\s+(.+?)(?:\s+(?:at|for|tomorrow|in)\s+(.+))?$",
            low,
        )
        if m_rem:
            msg = m_rem.group(1).strip(" .!?")
            t_str = (m_rem.group(2) or "soon").strip(" .!?")
            return ("set_reminder", {"message": msg, "time_str": t_str})

        if any(p in low for p in ("what are my reminders", "list my reminders", "check my reminders")):
            return ("list_reminders", {})

        # Notes
        m_note = re.search(r"\b(?:take a note|save a note|note that|add to my notes)\s*[:,-]?\s*(.+)$", low)
        if m_note:
            return ("save_note", {"content": m_note.group(1).strip(" .!?")})

        m_snote = re.search(r"\b(?:search my notes|find in notes|check my notes)(?:\s+for)?\s+(.+)$", low)
        if m_snote:
            return ("search_notes", {"query": m_snote.group(1).strip(" .!?")})

        # Time / Date
        if any(p in low for p in ("what time is it", "current time", "what's the time", "what day is it", "what's today's date")):
            return ("get_current_time", {})

        # Weather
        m_wx = re.search(r"\bweather(?:\s+like)?\s+(?:in|for|at)\s+([a-zA-Z\s]+)", text, flags=re.IGNORECASE)
        if m_wx:
            return ("get_weather", {"location": m_wx.group(1).strip(" .!?")})

        # Web search
        m_ws = re.search(r"\b(?:search the web|look up|google)\s+(?:for\s+)?(.+)$", low)
        if m_ws:
            return ("web_search", {"query": m_ws.group(1).strip(" .!?")})

        return None

    @staticmethod
    def format_result_spoken(result: ToolResult) -> str:
        """Convert structured tool output into concise, natural spoken text."""
        if not result.success:
            return f"I tried to run that, but hit a snag: {result.error}."

        out = result.output
        name = result.tool_name
        if name == "set_reminder":
            rem = out.get("reminder", {})
            return f"Got it, I've set a reminder to {rem.get('message')} for {rem.get('time')}."
        if name == "list_reminders":
            rems = out.get("reminders", [])
            if not rems:
                return "You don't have any active reminders right now."
            items = "; ".join(f"{r['message']} ({r['time']})" for r in rems[:3])
            return f"You have {len(rems)} reminder{'s' if len(rems) != 1 else ''}: {items}."
        if name == "save_note":
            return "Saved that to your notes."
        if name == "search_notes":
            notes = out.get("notes", [])
            if not notes:
                return "I couldn't find any matching notes."
            return f"I found {len(notes)} note{'s' if len(notes) != 1 else ''}: {notes[0]['content']}."
        if name == "get_current_time":
            return f"It's {out.get('time')} on {out.get('day')}, {out.get('date')}."
        if name == "get_weather":
            if "error" in out:
                return f"Sorry, {out['error']}."
            return f"In {out.get('location')}, it's currently {out.get('temperature_c')} degrees Celsius with wind at {out.get('wind_kmh')} kilometers per hour."
        if name == "web_search":
            summary = out.get("summary") or (out.get("related") or ["nothing clear"])[0]
            return f"Here's what I found: {summary}"
        return json.dumps(out)

    def stream_react(self, user_input: str) -> Optional[Generator[str, None, None]]:
        """
        If `user_input` maps to a tool, return a generator that:
          1. Immediately yields a spoken acknowledgment if `tool.requires_ack`
          2. Executes the tool (Action -> Observation)
          3. Yields the naturalized spoken result.
        Returns None if the input is purely conversational.
        """
        intent = self.detect_tool_intent_fast(user_input)
        if intent is None:
            return None

        tool_name, kwargs = intent
        tool = self.registry.get(tool_name)
        if tool is None:
            return None

        def _gen():
            if tool.requires_ack:
                yield "Let me check on that for you."
            result = self.registry.execute(tool_name, **kwargs)
            yield self.format_result_spoken(result)

        return _gen()

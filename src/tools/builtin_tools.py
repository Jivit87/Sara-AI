"""
Built-in Agentic Tools for SARA AI (Phase 5)
============================================
Provides 7 practical tools:
  1. set_reminder     (local JSON store)
  2. list_reminders   (local JSON store)
  3. save_note        (local JSON store)
  4. search_notes     (local JSON store)
  5. get_current_time (local system clock)
  6. get_weather      (Open-Meteo HTTP API, zero extra deps)
  7. web_search       (DuckDuckGo Instant Answer API, zero extra deps)
"""

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Dict, List

from src.tools.tool_registry import ToolDefinition, ToolRegistry


def _load_json_list(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_json_list(path: str, items: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def register_builtin_tools(
    registry: ToolRegistry, data_dir: str = "./data"
) -> ToolRegistry:
    """Register all 7 built-in tools into `registry`."""
    reminders_path = os.path.join(data_dir, "reminders.json")
    notes_path = os.path.join(data_dir, "notes.json")

    def set_reminder(message: str, time_str: str = "soon") -> Dict[str, Any]:
        items = _load_json_list(reminders_path)
        entry = {
            "id": len(items) + 1,
            "message": message.strip(),
            "time": time_str.strip(),
            "created_at": time.time(),
            "done": False,
        }
        items.append(entry)
        _save_json_list(reminders_path, items)
        return {"status": "saved", "reminder": entry}

    def list_reminders() -> Dict[str, Any]:
        items = [r for r in _load_json_list(reminders_path) if not r.get("done")]
        return {"count": len(items), "reminders": items}

    def save_note(content: str, category: str = "general") -> Dict[str, Any]:
        items = _load_json_list(notes_path)
        entry = {
            "id": len(items) + 1,
            "content": content.strip(),
            "category": category.strip(),
            "created_at": time.time(),
        }
        items.append(entry)
        _save_json_list(notes_path, items)
        return {"status": "saved", "note": entry}

    def search_notes(query: str) -> Dict[str, Any]:
        q = query.lower().strip()
        items = _load_json_list(notes_path)
        hits = [
            n for n in items
            if q in n.get("content", "").lower() or q in n.get("category", "").lower()
        ]
        return {"count": len(hits), "notes": hits}

    def get_current_time() -> Dict[str, str]:
        now = datetime.now()
        return {
            "time": now.strftime("%I:%M %p"),
            "date": now.strftime("%B %d, %Y"),
            "day": now.strftime("%A"),
        }

    def get_weather(location: str) -> Dict[str, Any]:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?count=1&name="
            + urllib.parse.quote(location)
        )
        with urllib.request.urlopen(geo_url, timeout=4.0) as resp:
            geo = json.loads(resp.read().decode("utf-8"))
        results = geo.get("results") or []
        if not results:
            return {"error": f"Location '{location}' not found"}
        lat, lon = results[0]["latitude"], results[0]["longitude"]
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,wind_speed_10m"
        )
        with urllib.request.urlopen(wx_url, timeout=4.0) as resp:
            wx = json.loads(resp.read().decode("utf-8"))
        cur = wx.get("current", {})
        return {
            "location": results[0].get("name", location),
            "temperature_c": cur.get("temperature_2m"),
            "wind_kmh": cur.get("wind_speed_10m"),
        }

    def web_search(query: str) -> Dict[str, Any]:
        url = (
            "https://api.duckduckgo.com/?format=json&no_html=1&q="
            + urllib.parse.quote(query)
        )
        with urllib.request.urlopen(url, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        abstract = data.get("AbstractText") or data.get("Answer") or ""
        related = [
            t.get("Text", "")
            for t in (data.get("RelatedTopics") or [])[:3]
            if isinstance(t, dict) and t.get("Text")
        ]
        return {"query": query, "summary": abstract, "related": related}

    registry.register(ToolDefinition(
        name="set_reminder",
        description="Set a reminder or alarm for the user.",
        parameters={
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "What to remind about"},
                "time_str": {"type": "string", "description": "When to remind"},
            },
            "required": ["message"],
        },
        handler=set_reminder,
    ))
    registry.register(ToolDefinition(
        name="list_reminders",
        description="List active reminders.",
        parameters={"type": "object", "properties": {}},
        handler=list_reminders,
    ))
    registry.register(ToolDefinition(
        name="save_note",
        description="Save a note or thought for the user.",
        parameters={
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "category": {"type": "string"},
            },
            "required": ["content"],
        },
        handler=save_note,
    ))
    registry.register(ToolDefinition(
        name="search_notes",
        description="Search saved notes by keyword.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=search_notes,
    ))
    registry.register(ToolDefinition(
        name="get_current_time",
        description="Get current local time, date, and day of week.",
        parameters={"type": "object", "properties": {}},
        handler=get_current_time,
    ))
    registry.register(ToolDefinition(
        name="get_weather",
        description="Get current weather for a city or location.",
        parameters={
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
        handler=get_weather,
        requires_ack=True,
    ))
    registry.register(ToolDefinition(
        name="web_search",
        description="Search the web for factual information.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=web_search,
        requires_ack=True,
    ))
    return registry

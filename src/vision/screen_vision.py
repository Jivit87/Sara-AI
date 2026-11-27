"""
Screen & Visual Context Perception (Phase 6 — Multimodal Perception)
====================================================================
On-demand screen capture + vision model / OCR description so Sara only
captures the screen when explicitly asked ("What's on my screen?",
"Look at this error", "Read this").
"""

import base64
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Optional


VISUAL_TRIGGER_PHRASES = (
    "on my screen",
    "see my screen",
    "look at my screen",
    "what am i looking at",
    "read this",
    "what's this error",
    "see this",
    "look at this",
)


@dataclass
class VisualContext:
    source: str  # "screen" | "camera"
    description: str
    active_app: str = "unknown"
    latency_ms: float = 0.0


class SaraVision:
    """On-demand macOS screen capture and vision-LLM describer."""

    def __init__(
        self,
        groq_client: Any = None,
        vision_model: str = "llama-3.2-11b-vision-preview",
    ):
        self.groq = groq_client
        self.vision_model = vision_model
        self.temp_dir = tempfile.mkdtemp(prefix="sara_vision_")

    @staticmethod
    def needs_visual_context(transcript: str) -> bool:
        low = transcript.lower().strip()
        return any(p in low for p in VISUAL_TRIGGER_PHRASES)

    @staticmethod
    def get_frontmost_app() -> str:
        try:
            out = subprocess.check_output(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to get name of first application process whose frontmost is true',
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            )
            return out.strip() or "unknown"
        except Exception:
            return "unknown"

    def capture_screen(self) -> Optional[str]:
        """Capture main display to a temporary PNG using macOS `screencapture`."""
        out_path = os.path.join(self.temp_dir, "screen.png")
        try:
            subprocess.run(
                ["screencapture", "-x", out_path],
                check=True,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            return out_path if os.path.exists(out_path) else None
        except Exception:
            return None

    def describe_image(self, image_path: str, prompt: str = "Briefly describe what is on the user's screen in 2 sentences.") -> str:
        if self.groq is None or not os.path.exists(image_path):
            return ""
        try:
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            resp = self.groq.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    }
                ],
                max_tokens=120,
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return ""

    def capture_context(self, source: str = "screen", capture_fn=None) -> VisualContext:
        t0 = time.perf_counter()
        app = self.get_frontmost_app() if source == "screen" else "camera"
        img_path = capture_fn() if capture_fn is not None else self.capture_screen()
        desc = self.describe_image(img_path) if img_path else ""
        if not desc:
            desc = f"User is currently in {app}."
        if img_path and os.path.exists(img_path) and capture_fn is None:
            try:
                os.remove(img_path)
            except OSError:
                pass
        return VisualContext(
            source=source,
            description=desc,
            active_app=app,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

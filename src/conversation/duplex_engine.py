"""
8-State Full-Duplex Conversation Engine (Phase 4 — Full-Duplex Conversation)
=============================================================================
Replaces the 6-state half-duplex model with an overlap-aware 8-state machine:
  - MUTUAL_SILENCE     : Both quiet
  - USER_SOLO          : User speaking, Sara listening
  - SARA_SOLO          : Sara speaking, user listening
  - OVERLAP_USER_LEAD  : Both speaking, user taking floor (yield/cancel TTS)
  - OVERLAP_SARA_LEAD  : Both speaking, user gave brief backchannel (Sara holds floor)
  - BACKCHANNEL        : Sara gives brief acknowledgment while user speaks
  - PROCESSING         : Sara thinking (input stream stays active)
  - COLLABORATIVE      : Building on each other
"""

import threading
import time
from enum import Enum
from typing import Callable, List, Optional


class DuplexState(Enum):
    MUTUAL_SILENCE = "mutual_silence"
    USER_SOLO = "user_solo"
    SARA_SOLO = "sara_solo"
    OVERLAP_USER_LEAD = "overlap_user_lead"
    OVERLAP_SARA_LEAD = "overlap_sara_lead"
    BACKCHANNEL = "backchannel"
    PROCESSING = "processing"
    COLLABORATIVE = "collaborative"


class FullDuplexEngine:
    """Thread-safe 8-state full-duplex floor & overlap manager."""

    def __init__(self):
        self.state = DuplexState.MUTUAL_SILENCE
        self.previous_state: Optional[DuplexState] = None
        self._lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.state_entered_at: float = time.time()
        self.overlap_count: int = 0
        self.user_interrupt_count: int = 0
        self.backchannel_hold_count: int = 0
        self._callbacks: List[Callable[[DuplexState, DuplexState], None]] = []

    def transition(self, new_state: DuplexState) -> None:
        with self._lock:
            if new_state == self.state:
                return
            old = self.state
            self.previous_state = old
            self.state = new_state
            self.state_entered_at = time.time()

            if new_state == DuplexState.OVERLAP_USER_LEAD:
                self.overlap_count += 1
                self.user_interrupt_count += 1
                self.cancel_event.set()
            elif new_state == DuplexState.OVERLAP_SARA_LEAD:
                self.overlap_count += 1
                self.backchannel_hold_count += 1
            elif new_state == DuplexState.SARA_SOLO:
                self.cancel_event.clear()

            for cb in self._callbacks:
                try:
                    cb(old, new_state)
                except Exception:
                    pass

    def on_transition(self, cb: Callable[[DuplexState, DuplexState], None]) -> None:
        self._callbacks.append(cb)

    @property
    def is_sara_speaking(self) -> bool:
        return self.state in (
            DuplexState.SARA_SOLO,
            DuplexState.OVERLAP_SARA_LEAD,
            DuplexState.COLLABORATIVE,
        )

    @property
    def is_overlap(self) -> bool:
        return self.state in (
            DuplexState.OVERLAP_USER_LEAD,
            DuplexState.OVERLAP_SARA_LEAD,
            DuplexState.COLLABORATIVE,
        )

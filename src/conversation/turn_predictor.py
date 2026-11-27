"""
Semantic + Acoustic Turn-Taking Predictor (Phase 4 — Full-Duplex Conversation)
==============================================================================
Inspired by:
  - Voice Activity Projection (VAP / SAM-VAP, Ekstedt & Skantze)
  - LiveKit Turn Detector v1.1 / Smart Turn v3 (2025–2026)

Replaces SARA's fixed 480ms silence timer (`silence_required = 15`) with an
adaptive predictor that fuses:
  1. Syntactic completion (incomplete conjunctions/fillers vs complete clauses)
  2. Acoustic intonation (final pitch fall vs rising/flat pitch)
  3. Trailing energy decay
  4. User-speech-during-Sara-TTS overlap signals

Outputs a `TurnPrediction(action, yield_prob, hold_prob, backchannel_prob,
recommended_silence_ms, reason)`.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class TurnAction(Enum):
    YIELD = "yield"              # User finished or taking floor -> Sara yields/responds
    HOLD = "hold"                # User mid-thought pause -> wait longer / keep floor
    BACKCHANNEL = "backchannel"  # Brief "mm-hmm" without seizing the floor


# Trailing tokens that strongly indicate the speaker is mid-thought
INCOMPLETE_TRAILING_WORDS = {
    "and", "but", "so", "because", "or", "if", "when", "while", "although",
    "though", "unless", "until", "since", "that", "which", "who", "where",
    "um", "uh", "erm", "like", "just", "really", "very", "the", "a", "an",
    "my", "your", "to", "for", "with", "of", "in", "on", "at", "about",
}


@dataclass
class TurnPrediction:
    action: TurnAction
    yield_prob: float
    hold_prob: float
    backchannel_prob: float
    recommended_silence_ms: float
    reason: str


class TurnTakingPredictor:
    """Fuses syntactic completion + acoustic prosody for adaptive EOU."""

    def __init__(
        self,
        fast_eou_ms: float = 192.0,       # 6 chunks @ 32ms when turn is clearly complete
        default_eou_ms: float = 352.0,    # 11 chunks @ 32ms for ambiguous turns
        hesitation_eou_ms: float = 768.0, # 24 chunks @ 32ms when mid-thought
        sample_rate: int = 16000,
    ):
        self.fast_eou_ms = fast_eou_ms
        self.default_eou_ms = default_eou_ms
        self.hesitation_eou_ms = hesitation_eou_ms
        self.sample_rate = sample_rate
        self._st_sess = None
        self._st_fe = None
        self._try_load_smart_turn()

    def _try_load_smart_turn(self) -> None:
        """Load Pipecat Smart Turn v3.2 (8.7MB ONNX) if cached locally."""
        try:
            import os
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from transformers import WhisperFeatureExtractor

            st_path = hf_hub_download(
                "pipecat-ai/smart-turn-v3",
                "smart-turn-v3.2-cpu.onnx",
                local_files_only=True,
            )
            if os.path.exists(st_path):
                self._st_sess = ort.InferenceSession(st_path, providers=["CPUExecutionProvider"])
                self._st_fe = WhisperFeatureExtractor(chunk_length=8)
        except Exception:
            self._st_sess = None
            self._st_fe = None

    def smart_turn_score(self, audio_tail: Optional[np.ndarray]) -> Optional[float]:
        """Run Pipecat Smart Turn v3.2 ONNX (~18ms) on real audio tail (>=0.5s)."""
        if self._st_sess is None or self._st_fe is None:
            return None
        if audio_tail is None or len(audio_tail) < int(0.5 * self.sample_rate):
            return None
        try:
            arr = np.asarray(audio_tail, dtype=np.float32).reshape(-1)[-self.sample_rate * 8 :]
            feats = self._st_fe(
                arr,
                sampling_rate=self.sample_rate,
                return_tensors="np",
                padding="max_length",
                max_length=self.sample_rate * 8,
                truncation=True,
                do_normalize=True,
            )["input_features"].astype(np.float32)
            logit = float(self._st_sess.run(None, {"input_features": feats})[0][0][0])
            return float(1.0 / (1.0 + np.exp(-logit)))
        except Exception:
            return None

    @staticmethod
    def syntactic_completion_score(transcript: str) -> tuple[float, str]:
        """Return (completion_score in [0,1], reason)."""
        text = transcript.strip()
        if not text:
            return 0.5, "empty_transcript"

        if text.endswith("...") or text.endswith("—") or text.endswith("-"):
            return 0.15, "trailing_hesitation_punct"

        # Remove trailing punctuation to inspect last word
        cleaned = text.rstrip(".!?,;:")
        words = cleaned.lower().split()
        if not words:
            return 0.5, "no_words"

        last_word = words[-1]
        if last_word in INCOMPLETE_TRAILING_WORDS:
            return 0.12, f"incomplete_trailing_word:{last_word}"

        norm_phrase = " ".join(w.strip(".,!?;:") for w in words)
        if len(words) <= 3 and norm_phrase in {"hey sara", "hey sarah", "hi sara", "hi sarah", "sara", "sarah", "okay sara", "ok sara"}:
            return 0.35, "vocative_greeting"

        if text[-1] in {".", "!", "?"}:
            return 0.92, "terminal_punctuation"

        if len(words) >= 4:
            return 0.72, "complete_clause_heuristic"

        return 0.55, "short_ambiguous"

    def acoustic_finality_score(self, audio_tail: Optional[np.ndarray]) -> float:
        """
        Estimate acoustic turn-finality in [0, 1] from trailing energy decay
        and pitch-proxy drop (higher = more likely finished).
        """
        if audio_tail is None or len(audio_tail) < int(0.15 * self.sample_rate):
            return 0.5

        arr = np.asarray(audio_tail, dtype=np.float32).reshape(-1)
        mid = len(arr) // 2
        e1 = float(np.sqrt(np.mean(np.square(arr[:mid])))) + 1e-6
        e2 = float(np.sqrt(np.mean(np.square(arr[mid:])))) + 1e-6
        energy_ratio = e2 / e1

        # Falling energy at tail (<0.75) suggests turn completion; sustained (>0.95) suggests holding
        if energy_ratio < 0.70:
            return 0.85
        if energy_ratio > 0.95:
            return 0.30
        return 0.55

    def predict_end_of_turn(
        self,
        transcript_so_far: str,
        silence_ms: float,
        audio_tail: Optional[np.ndarray] = None,
    ) -> TurnPrediction:
        """Decide whether user has finished their turn (`YIELD`) or is pausing mid-thought (`HOLD`)."""
        syn_score, reason = self.syntactic_completion_score(transcript_so_far)
        aco_score = self.acoustic_finality_score(audio_tail)
        if silence_ms >= 160.0 and audio_tail is not None and len(audio_tail) >= int(0.5 * self.sample_rate):
            st_prob = self.smart_turn_score(audio_tail)
            if st_prob is not None:
                aco_score = 0.70 * st_prob + 0.30 * aco_score
                reason = f"{reason}+smart_turn({st_prob:.2f})"

        completion = 0.65 * syn_score + 0.35 * aco_score

        if completion >= 0.72:
            rec_ms = self.fast_eou_ms
        elif completion <= 0.35:
            rec_ms = self.hesitation_eou_ms
        else:
            rec_ms = self.default_eou_ms

        yield_prob = round(min(0.99, completion * (0.5 + 0.5 * min(1.5, silence_ms / max(1.0, rec_ms)))), 3)
        hold_prob = round(max(0.01, 1.0 - yield_prob), 3)
        backchannel_prob = round(0.45 if (completion <= 0.35 and 280 <= silence_ms <= 650) else 0.05, 3)

        if silence_ms >= rec_ms:
            action = TurnAction.YIELD
        elif backchannel_prob >= 0.40:
            action = TurnAction.BACKCHANNEL
        else:
            action = TurnAction.HOLD

        return TurnPrediction(
            action=action,
            yield_prob=yield_prob,
            hold_prob=hold_prob,
            backchannel_prob=backchannel_prob,
            recommended_silence_ms=rec_ms,
            reason=reason,
        )

    @staticmethod
    def predict_overlap(
        user_vad_prob: float,
        user_energy: float,
        user_sustained_ms: float,
        is_backchannel_text: bool = False,
    ) -> TurnAction:
        """Arbitrate simultaneous speech while Sara is speaking."""
        if is_backchannel_text:
            return TurnAction.HOLD
        if user_vad_prob >= 0.70 and user_energy >= 0.03 and user_sustained_ms >= 220.0:
            return TurnAction.YIELD
        return TurnAction.HOLD

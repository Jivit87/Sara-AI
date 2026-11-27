"""
Audio-Understanding Observer (Step 2 of REAL_VOICE_EVAL_PLAN)
=============================================================
Inspects Sara's actual played OutputStream audio for:
  1. DSP Health: peak amplitude, clipping, NaNs, transient click/pop spikes,
     and unintended mid-utterance silence gaps (> 120ms inside speech).
  2. Round-Trip Intelligibility: `faster-whisper` ASR on played audio vs
     intended LLM text -> Word Error Rate (WER) + word-stutter N-grams.
"""

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class AudioHealthReport:
    duration_s: float
    sample_rate: int
    peak: float
    rms: float
    clipped_samples: int
    nan_count: int
    click_spike_frames: int
    max_internal_gap_ms: float
    roundtrip_transcript: str
    wer: Optional[float]
    word_stutters: int
    passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_words(text: str) -> List[str]:
    # Strip smart quotes and extract alphanumeric words
    clean = text.lower().replace("’", "'").replace("‘", "'")
    words = re.findall(r"[a-z0-9']+", clean)
    # Normalize common phonetic homophones (Sara vs Sarah)
    return ["sara" if w == "sarah" else w for w in words]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Levenshtein Word Error Rate without external `jiwer` dependency."""
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, r_w in enumerate(ref, 1):
        prev = dp[0]
        dp[0] = i
        for j, h_w in enumerate(hyp, 1):
            cur = dp[j]
            cost = 0 if r_w == h_w else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[-1] / len(ref), 4)


class AudioObserver:
    """DSP + Round-Trip ASR observer for synthesized TTS audio."""

    @staticmethod
    def _resample_to_16k(audio: np.ndarray, src_sr: int) -> np.ndarray:
        if src_sr == 16000 or len(audio) == 0:
            return audio.astype(np.float32)
        target_len = max(1, int(round(len(audio) * 16000 / src_sr)))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)

    def analyze(
        self,
        audio: np.ndarray,
        sample_rate: int = 24000,
        expected_text: str = "",
        asr_model: Any = None,
    ) -> AudioHealthReport:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        nan_count = int(np.isnan(arr).sum())
        if nan_count:
            arr = np.nan_to_num(arr, nan=0.0)

        duration_s = round(len(arr) / max(1, sample_rate), 3)
        peak = round(float(np.max(np.abs(arr))) if len(arr) else 0.0, 4)
        rms = round(float(np.sqrt(np.mean(np.square(arr)))) if len(arr) else 0.0, 4)
        clipped = int(np.sum(np.abs(arr) >= 0.99))

        # Frame-by-frame RMS (10ms frames) for click spikes & internal gaps
        hop = max(1, int(0.010 * sample_rate))
        frame_rms = np.array(
            [
                float(np.sqrt(np.mean(np.square(arr[i : i + hop]))))
                for i in range(0, max(1, len(arr) - hop + 1), hop)
            ],
            dtype=np.float32,
        )

        click_spikes = 0
        if len(frame_rms) >= 15:
            win = np.lib.stride_tricks.sliding_window_view(frame_rms, 15)
            med = np.median(win, axis=1)
            # Only flag abrupt >6x spikes above significant energy (>0.08)
            click_spikes = int(
                np.sum((frame_rms[7:-7] > np.maximum(0.08, 6.0 * med)) & (frame_rms[7:-7] > 0.25))
            )

        # Max internal silence gap between active speech frames (>0.005 RMS)
        active_idx = np.where(frame_rms > 0.005)[0]
        max_gap_ms = 0.0
        if len(active_idx) >= 2:
            diffs = np.diff(active_idx) - 1
            if len(diffs):
                max_gap_ms = round(float(np.max(diffs) * 10.0), 1)

        # Optional round-trip ASR intelligibility check
        rt_text = ""
        wer_val: Optional[float] = None
        stutters = 0
        if asr_model is not None and len(arr) > sample_rate * 0.2:
            audio_16k = self._resample_to_16k(arr, sample_rate)
            if hasattr(asr_model, "transcribe"):
                segments, _ = asr_model.transcribe(audio_16k, language="en", beam_size=3, vad_filter=False)
                rt_text = " ".join(s.text for s in segments).strip()
            elif hasattr(asr_model, "generate"):
                import moonshine_onnx  # type: ignore

                tokens = asr_model.generate(audio_16k[np.newaxis, :])
                rt_text = moonshine_onnx.load_tokenizer().decode_batch(tokens)[0].strip()
            words = _normalize_words(rt_text)
            stutters = sum(1 for i in range(len(words) - 1) if words[i] == words[i + 1])
            if expected_text.strip():
                wer_val = compute_wer(expected_text, rt_text)

        passed = (
            nan_count == 0
            and clipped == 0
            and click_spikes == 0
            and peak > 0.01
            and (wer_val is None or wer_val <= 0.20)
        )
        return AudioHealthReport(
            duration_s=duration_s,
            sample_rate=sample_rate,
            peak=peak,
            rms=rms,
            clipped_samples=clipped,
            nan_count=nan_count,
            click_spike_frames=click_spikes,
            max_internal_gap_ms=max_gap_ms,
            roundtrip_transcript=rt_text,
            wer=wer_val,
            word_stutters=stutters,
            passed=passed,
        )

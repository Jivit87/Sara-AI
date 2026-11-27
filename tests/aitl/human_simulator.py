"""
Human-Voice Simulator (Step 3 of REAL_VOICE_EVAL_PLAN)
=====================================================
Synthesizes 16 kHz human-voiced audio clips (using Edge-TTS) and streams
them into `StreamingASR.audio_callback()` mixed with live room echo from
`AcousticRoomCoupler`.
"""

import asyncio
import os
import time
from typing import Optional

import edge_tts
import numpy as np
import soundfile as sf

from tests.aitl.audio_coupler import AcousticRoomCoupler


class HumanSimulator:
    """Generates and streams realistic 16 kHz speech into `StreamingASR`."""

    def __init__(self, temp_dir: str, voice: str = "en-US-GuyNeural"):
        self.temp_dir = temp_dir
        self.voice = voice

    def synthesize_16k(self, text: str, tag: str, peak_amp: float = 0.25) -> np.ndarray:
        mp3_path = os.path.join(self.temp_dir, f"sim_{tag}.mp3")

        async def _gen():
            comm = edge_tts.Communicate(text, self.voice)
            await comm.save(mp3_path)

        asyncio.run(_gen())
        data, sr = sf.read(mp3_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000:
            t_len = int(round(len(data) * 16000 / sr))
            x_o = np.linspace(0.0, 1.0, len(data), endpoint=False)
            x_n = np.linspace(0.0, 1.0, t_len, endpoint=False)
            data = np.interp(x_n, x_o, data).astype(np.float32)
        peak = float(np.max(np.abs(data))) or 1.0
        return (data / peak * peak_amp).astype(np.float32)

    @staticmethod
    def stream_to_asr(
        asr,
        speech_16k: np.ndarray,
        coupler: Optional[AcousticRoomCoupler] = None,
        trailing_silence_s: float = 0.65,
        realtime_factor: float = 1.0,
    ) -> None:
        silence = np.zeros(int(16000 * trailing_silence_s), dtype=np.float32)
        full = np.concatenate([speech_16k, silence])
        sleep_s = 0.032 / max(0.5, realtime_factor)
        for i in range(0, len(full) - 512 + 1, 512):
            chunk = full[i : i + 512].copy()
            if coupler is not None:
                chunk = chunk + coupler.pop_echo_chunk()
            asr.audio_callback(chunk.reshape(-1, 1), 512, None, None)
            time.sleep(sleep_s)

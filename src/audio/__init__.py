"""Audio frontend package (Neural AEC & speech enhancement)."""

from src.audio.aec import NeuralAudioFrontend, ReferenceRingBuffer

__all__ = ["NeuralAudioFrontend", "ReferenceRingBuffer"]

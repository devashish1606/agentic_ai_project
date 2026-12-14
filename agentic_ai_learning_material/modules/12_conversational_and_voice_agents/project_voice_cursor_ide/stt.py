"""Speech-to-Text (STT) wrapper with PCM16 audio framing, energy VAD simulation,
and OpenAI Audio Transcriptions API support.

Supports two execution modes:
- ``mock``: Synthesizes realistic PCM16 frames, computes energy-based VAD endpointing,
  and returns deterministic transcript results with zero network or API-key dependencies.
- ``openai``: Sends WAV/PCM audio bytes to OpenAI's ``audio.transcriptions.create``
  endpoint (default model: ``gpt-4o-transcribe``).
"""

from __future__ import annotations

import io
import math
import os
import struct
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class AudioFormatSpec:
    """Canonical PCM16 audio specification for voice agent pipelines."""

    sample_rate_hz: int = 16000
    channels: int = 1
    sample_width_bytes: int = 2  # 16-bit signed little-endian

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate_hz * self.channels * self.sample_width_bytes

    def duration_ms(self, byte_count: int) -> float:
        """Compute duration in milliseconds for raw PCM16 payload bytes."""
        return (byte_count / self.bytes_per_second) * 1000.0

    def frame_bytes(self, frame_ms: int = 20) -> int:
        """Bytes in one fixed-size VAD frame (default 20ms = 640 bytes at 16kHz PCM16)."""
        return int(self.bytes_per_second * (frame_ms / 1000.0))


@dataclass(frozen=True)
class TranscriptResult:
    """Structured output from the STT + VAD endpointing stage."""

    text: str
    language: str
    audio_duration_ms: float
    vad_endpoint_ms: float
    stt_latency_ms: float
    provider: str
    rms_dbfs: float
    pcm_bytes_processed: int


def compute_pcm16_rms_dbfs(pcm_bytes: bytes) -> float:
    """Calculate root-mean-square loudness in dBFS for signed 16-bit PCM audio."""
    sample_count = len(pcm_bytes) // 2
    if sample_count == 0:
        return -96.0
    samples = struct.unpack(f"<{sample_count}h", pcm_bytes[: sample_count * 2])
    mean_sq = sum(s * s for s in samples) / sample_count
    rms = math.sqrt(mean_sq)
    if rms <= 1.0:
        return -96.0
    return 20.0 * math.log10(rms / 32768.0)


def synthesize_mock_pcm16(duration_ms: float = 1200.0, freq_hz: float = 220.0, spec: AudioFormatSpec | None = None) -> bytes:
    """Generate a deterministic PCM16 sine-wave + trailing silence buffer for tests/demos."""
    fmt = spec or AudioFormatSpec()
    total_samples = int(fmt.sample_rate_hz * (duration_ms / 1000.0))
    speech_samples = int(total_samples * 0.8)  # Last 20% simulates trailing endpoint silence
    buf = bytearray()
    for i in range(total_samples):
        if i < speech_samples:
            amp = int(9000 * math.sin(2.0 * math.pi * freq_hz * (i / fmt.sample_rate_hz)))
        else:
            amp = 0
        buf.extend(struct.pack("<h", amp))
    return bytes(buf)


def wrap_pcm16_as_wav(pcm_bytes: bytes, spec: AudioFormatSpec | None = None) -> bytes:
    """Wrap raw PCM16 frames into a valid RIFF/WAV byte buffer for REST STT uploads."""
    fmt = spec or AudioFormatSpec()
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(fmt.channels)
        wf.setsampwidth(fmt.sample_width_bytes)
        wf.setframerate(fmt.sample_rate_hz)
        wf.writeframes(pcm_bytes)
    return out.getvalue()


class SpeechToTextEngine:
    """Transcribes user voice commands with mock VAD/PCM simulation or OpenAI Audio API."""

    def __init__(
        self,
        mode: Literal["mock", "openai"] = "mock",
        model: str | None = None,
        vad_silence_threshold_ms: float = 450.0,
        audio_spec: AudioFormatSpec | None = None,
    ) -> None:
        self.mode = mode
        self.model = model or os.getenv("OPENAI_STT_MODEL", "gpt-4o-transcribe")
        self.vad_silence_threshold_ms = vad_silence_threshold_ms
        self.audio_spec = audio_spec or AudioFormatSpec()

    def transcribe_mock_utterance(
        self,
        spoken_text: str,
        simulated_speech_ms: float = 1200.0,
    ) -> TranscriptResult:
        """Simulate audio frame ingestion, energy VAD endpointing, and STT decoding."""
        t0 = time.perf_counter()
        pcm_payload = synthesize_mock_pcm16(duration_ms=simulated_speech_ms, spec=self.audio_spec)

        # Walk 20ms frames to measure speech energy & simulate trailing-silence endpointing
        frame_size = self.audio_spec.frame_bytes(frame_ms=20)
        trailing_silence_ms = 0.0
        speech_frames = 0
        for offset in range(0, len(pcm_payload), frame_size):
            chunk = pcm_payload[offset : offset + frame_size]
            if compute_pcm16_rms_dbfs(chunk) > -45.0:
                speech_frames += 1
                trailing_silence_ms = 0.0
            else:
                trailing_silence_ms += 20.0

        rms_dbfs = compute_pcm16_rms_dbfs(pcm_payload)
        vad_endpoint_ms = min(self.vad_silence_threshold_ms, max(trailing_silence_ms, 180.0))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TranscriptResult(
            text=spoken_text.strip(),
            language="en",
            audio_duration_ms=self.audio_spec.duration_ms(len(pcm_payload)),
            vad_endpoint_ms=round(vad_endpoint_ms, 2),
            stt_latency_ms=round(max(elapsed_ms, 1.0), 2),
            provider=f"mock-stt(frames={speech_frames})",
            rms_dbfs=round(rms_dbfs, 2),
            pcm_bytes_processed=len(pcm_payload),
        )

    def transcribe_file(self, audio_path: str | Path, prompt_bias: str = "") -> TranscriptResult:
        """Transcribe a local audio file (.wav/.mp3/.m4a) via OpenAI Audio API."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        raw_bytes = path.read_bytes()
        return self.transcribe_audio_bytes(raw_bytes, filename=path.name, prompt_bias=prompt_bias)

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "command.wav",
        prompt_bias: str = "",
    ) -> TranscriptResult:
        """Transcribe audio bytes via OpenAI STT or deterministic mock fallback."""
        if self.mode == "mock":
            return self.transcribe_mock_utterance(
                spoken_text="Add zero division protection to divide in calculator dot py",
                simulated_speech_ms=self.audio_spec.duration_ms(len(audio_bytes)) or 1100.0,
            )

        try:
            from openai import OpenAI  # Lazy import so --mock/--test need zero external packages
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for live STT mode. Install with: pip install openai"
            ) from exc

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set for live STT mode.")

        client = OpenAI(api_key=api_key)
        file_obj = io.BytesIO(audio_bytes)
        file_obj.name = filename

        t0 = time.perf_counter()
        response = client.audio.transcriptions.create(
            model=self.model,
            file=file_obj,
            prompt=prompt_bias or "Python code editor commands, filenames, function names, git diff.",
        )
        stt_ms = (time.perf_counter() - t0) * 1000.0
        text = getattr(response, "text", str(response)).strip()

        return TranscriptResult(
            text=text,
            language="en",
            audio_duration_ms=0.0,
            vad_endpoint_ms=self.vad_silence_threshold_ms,
            stt_latency_ms=round(stt_ms, 2),
            provider=f"openai:{self.model}",
            rms_dbfs=0.0,
            pcm_bytes_processed=len(audio_bytes),
        )

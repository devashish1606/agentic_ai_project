"""Streaming Text-to-Speech (TTS) synthesizer and playback JitterBuffer.

Supports:
- ``mock``: Generates deterministic 24kHz PCM16 audio frames in streaming 20ms chunks,
  pushes them through a ``JitterBuffer``, and honors ``cancel_event`` immediately for
  barge-in testing.
- ``openai``: Uses ``client.audio.speech.with_streaming_response.create`` with
  ``gpt-4o-mini-tts`` (or ``tts-1``) and ``response_format="pcm"`` (24kHz PCM16).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PCM24K_BYTES_PER_SEC = 24000 * 1 * 2  # 24 kHz, mono, 16-bit = 48,000 bytes/sec
PCM24K_FRAME_20MS_BYTES = 960  # 20ms frame at 48,000 bytes/sec


@dataclass(frozen=True)
class TTSChunkStats:
    """Telemetry for a single synthesized sentence streamed to audio playback."""

    sentence_index: int
    text: str
    bytes_generated: int
    audio_duration_ms: float
    ttfb_ms: float
    total_synth_ms: float
    cancelled_mid_stream: bool
    provider: str


class JitterBuffer:
    """Smooths bursty network TTS frames before fixed-rate audio hardware playback."""

    def __init__(
        self,
        frame_bytes: int = PCM24K_FRAME_20MS_BYTES,
        target_prebuffer_frames: int = 3,
        max_capacity_frames: int = 100,
    ) -> None:
        self.frame_bytes = frame_bytes
        self.target_prebuffer_frames = target_prebuffer_frames
        self.max_capacity_frames = max_capacity_frames
        self._queue: deque[bytes] = deque()
        self._primed = False
        self.underruns = 0
        self.overruns = 0
        self.frames_played = 0

    @property
    def buffered_frames(self) -> int:
        return len(self._queue)

    @property
    def buffered_ms(self) -> float:
        return (len(self._queue) * self.frame_bytes / PCM24K_BYTES_PER_SEC) * 1000.0

    def push_bytes(self, pcm_chunk: bytes) -> int:
        """Slice an arbitrary network byte chunk into fixed 20ms frames and enqueue."""
        pushed = 0
        for offset in range(0, len(pcm_chunk), self.frame_bytes):
            frame = pcm_chunk[offset : offset + self.frame_bytes]
            if len(self._queue) >= self.max_capacity_frames:
                self._queue.popleft()  # Drop oldest frame on overflow rather than blocking
                self.overruns += 1
            self._queue.append(frame)
            pushed += 1
        if not self._primed and len(self._queue) >= self.target_prebuffer_frames:
            self._primed = True
        return pushed

    def pop_frame(self) -> bytes | None:
        """Pop the next 20ms playback frame once prebuffered; returns None on underrun."""
        if not self._primed:
            return None
        if not self._queue:
            self.underruns += 1
            self._primed = False
            return None
        self.frames_played += 1
        return self._queue.popleft()

    def flush(self) -> int:
        """Immediately discard queued audio frames (critical on user barge-in!)."""
        dropped = len(self._queue)
        self._queue.clear()
        self._primed = False
        return dropped


class TextToSpeechEngine:
    """Streams spoken sentences into PCM16 24kHz audio chunks with barge-in support."""

    def __init__(
        self,
        mode: Literal["mock", "openai"] = "mock",
        model: str | None = None,
        voice: str | None = None,
        instructions: str | None = None,
    ) -> None:
        self.mode = mode
        self.model = model or os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
        self.voice = voice or os.getenv("OPENAI_TTS_VOICE", "alloy")
        self.instructions = instructions or (
            "Speak clearly, concisely, and calmly like a senior pair programmer."
        )

    def synthesize_sentence(
        self,
        text: str,
        sentence_index: int,
        jitter_buffer: JitterBuffer,
        cancel_event: threading.Event | None = None,
        output_pcm_sink: bytearray | None = None,
    ) -> TTSChunkStats:
        """Synthesize a single sentence in streaming chunks until done or cancelled."""
        if self.mode == "mock":
            return self._synthesize_mock(
                text=text,
                sentence_index=sentence_index,
                jitter_buffer=jitter_buffer,
                cancel_event=cancel_event,
                output_pcm_sink=output_pcm_sink,
            )
        return self._synthesize_openai(
            text=text,
            sentence_index=sentence_index,
            jitter_buffer=jitter_buffer,
            cancel_event=cancel_event,
            output_pcm_sink=output_pcm_sink,
        )

    def _synthesize_mock(
        self,
        text: str,
        sentence_index: int,
        jitter_buffer: JitterBuffer,
        cancel_event: threading.Event | None,
        output_pcm_sink: bytearray | None,
    ) -> TTSChunkStats:
        """Simulate streaming 24kHz PCM16 synthesis (~14 chars/sec spoken cadence)."""
        t0 = time.perf_counter()
        # Estimate realistic spoken duration (~70ms per character, bounded)
        estimated_ms = max(450.0, min(4200.0, len(text) * 65.0))
        total_bytes = int((estimated_ms / 1000.0) * PCM24K_BYTES_PER_SEC)
        # Align to 20ms frame boundary (960 bytes)
        total_bytes = max(PCM24K_FRAME_20MS_BYTES, (total_bytes // PCM24K_FRAME_20MS_BYTES) * PCM24K_FRAME_20MS_BYTES)

        chunk_size = PCM24K_FRAME_20MS_BYTES * 4  # 80ms network packets
        bytes_emitted = 0
        ttfb_ms = 0.0
        cancelled = False

        for offset in range(0, total_bytes, chunk_size):
            if cancel_event and cancel_event.is_set():
                jitter_buffer.flush()
                cancelled = True
                break

            size = min(chunk_size, total_bytes - offset)
            # Deterministic non-zero mock PCM payload byte pattern
            packet = bytes([0x10, 0x00] * (size // 2))
            if ttfb_ms == 0.0:
                ttfb_ms = max(1.0, round((time.perf_counter() - t0) * 1000.0, 2))

            jitter_buffer.push_bytes(packet)
            if output_pcm_sink is not None:
                output_pcm_sink.extend(packet)
            bytes_emitted += len(packet)

            # Drain one frame per packet in mock playback simulation
            jitter_buffer.pop_frame()

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audio_ms = round((bytes_emitted / PCM24K_BYTES_PER_SEC) * 1000.0, 2)

        return TTSChunkStats(
            sentence_index=sentence_index,
            text=text,
            bytes_generated=bytes_emitted,
            audio_duration_ms=audio_ms,
            ttfb_ms=ttfb_ms,
            total_synth_ms=total_ms,
            cancelled_mid_stream=cancelled,
            provider=f"mock-tts({self.voice})",
        )

    def _synthesize_openai(
        self,
        text: str,
        sentence_index: int,
        jitter_buffer: JitterBuffer,
        cancel_event: threading.Event | None,
        output_pcm_sink: bytearray | None,
    ) -> TTSChunkStats:
        """Stream PCM16 audio chunks from OpenAI Audio Speech API."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install 'openai' package to use live OpenAI TTS.") from exc

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for live OpenAI TTS.")

        client = OpenAI(api_key=api_key)
        kwargs: dict[str, str] = {
            "model": self.model,
            "voice": self.voice,
            "input": text,
            "response_format": "pcm",
        }
        if "gpt-4o" in self.model:
            kwargs["instructions"] = self.instructions

        t0 = time.perf_counter()
        ttfb_ms = 0.0
        bytes_emitted = 0
        cancelled = False

        with client.audio.speech.with_streaming_response.create(**kwargs) as response:
            for chunk in response.iter_bytes(chunk_size=4096):
                if cancel_event and cancel_event.is_set():
                    jitter_buffer.flush()
                    cancelled = True
                    break
                if not chunk:
                    continue
                if ttfb_ms == 0.0:
                    ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                jitter_buffer.push_bytes(chunk)
                if output_pcm_sink is not None:
                    output_pcm_sink.extend(chunk)
                bytes_emitted += len(chunk)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audio_ms = round((bytes_emitted / PCM24K_BYTES_PER_SEC) * 1000.0, 2)

        return TTSChunkStats(
            sentence_index=sentence_index,
            text=text,
            bytes_generated=bytes_emitted,
            audio_duration_ms=audio_ms,
            ttfb_ms=ttfb_ms,
            total_synth_ms=total_ms,
            cancelled_mid_stream=cancelled,
            provider=f"openai:{self.model}({self.voice})",
        )

    @staticmethod
    def save_pcm24k_to_wav(pcm_bytes: bytes, output_path: str | Path) -> Path:
        """Persist synthesized 24kHz mono PCM16 bytes as a playable WAV file."""
        import wave

        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(dest), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm_bytes)
        return dest

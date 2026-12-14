"""Voice Cursor IDE — Complete Chained Voice Agent Pipeline & Self-Test Suite.

Demonstrates the end-to-end chained voice architecture:
  1. Audio capture / PCM16 framing + VAD endpointing & STT (``stt.py``)
  2. Workspace grounding, diff preview, and atomic sandboxed edits (``workspace_tools.py``)
  3. Streaming LLM planner + early sentence-boundary chunker (``llm_coder.py``)
  4. Streaming TTS synthesis + JitterBuffer playback + barge-in cancellation (``tts.py``)

Usage:
  python3 main.py --test        # Run pure-Python self-tests (zero API keys needed)
  python3 main.py --demo        # Run multi-turn Voice IDE demo (edit, search, barge-in, undo)
  python3 main.py --mock        # Interactive mock Voice IDE REPL
  python3 main.py --live --audio command.wav   # Live OpenAI Audio STT + LLM + TTS
"""

from __future__ import annotations

import argparse
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path

# Ensure sibling modules resolve regardless of working directory
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from llm_coder import (  # noqa: E402
    CodeEditPlan,
    StreamingSentenceChunker,
    VoiceCodePlanner,
)
from stt import (  # noqa: E402
    AudioFormatSpec,
    SpeechToTextEngine,
    TranscriptResult,
    compute_pcm16_rms_dbfs,
    synthesize_mock_pcm16,
    wrap_pcm16_as_wav,
)
from tts import JitterBuffer, TTSChunkStats, TextToSpeechEngine  # noqa: E402
from workspace_tools import (  # noqa: E402
    EditResult,
    SandboxSecurityError,
    WorkspaceSandbox,
    seed_demo_workspace,
)


@dataclass
class LatencyWaterfall:
    """Tracks per-stage millisecond latencies for a single voice turn."""

    vad_endpoint_ms: float = 0.0
    stt_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    first_sentence_ms: float = 0.0
    tts_ttfb_ms: float = 0.0
    total_ttfa_ms: float = 0.0  # End-of-speech -> First Audio Frame (Time-To-First-Audio)
    edit_apply_ms: float = 0.0
    barge_in_cancelled: bool = False

    def format_waterfall(self) -> str:
        """Render an ASCII latency waterfall breakdown for observability."""
        lines = [
            "Latency Waterfall (ms):",
            f"  [1] VAD Endpointing     : {self.vad_endpoint_ms:>7.2f} ms",
            f"  [2] STT Transcription   : {self.stt_ms:>7.2f} ms",
            f"  [3] LLM First Token     : {self.llm_ttft_ms:>7.2f} ms",
            f"  [4] 1st Sentence Chunk  : {self.first_sentence_ms:>7.2f} ms",
            f"  [5] TTS First Audio     : {self.tts_ttfb_ms:>7.2f} ms",
            "  -----------------------------------------",
            f"  [=] Time-To-First-Audio : {self.total_ttfa_ms:>7.2f} ms",
            f"  [*] Workspace Apply     : {self.edit_apply_ms:>7.2f} ms",
            f"  [!] Barge-In Triggered  : {self.barge_in_cancelled}",
        ]
        return "\n".join(lines)


@dataclass
class TurnReport:
    """Complete result object returned by ``VoiceCursorIDE.run_turn``."""

    transcript: TranscriptResult
    plan: CodeEditPlan | None
    edit_result: EditResult | None
    tts_stats: list[TTSChunkStats] = field(default_factory=list)
    waterfall: LatencyWaterfall = field(default_factory=LatencyWaterfall)
    spoken_sentences: list[str] = field(default_factory=list)
    audio_bytes_synthesized: int = 0


class VoiceCursorIDE:
    """Coordinates STT -> Workspace Context -> Streaming LLM -> Streaming TTS -> Safe Apply."""

    def __init__(
        self,
        workspace: WorkspaceSandbox,
        mode: str = "mock",
        auto_apply: bool = True,
        save_audio_dir: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.mode = "openai" if mode == "live" else "mock"
        self.auto_apply = auto_apply
        self.save_audio_dir = save_audio_dir

        self.stt = SpeechToTextEngine(mode=self.mode)  # type: ignore[arg-type]
        self.planner = VoiceCodePlanner(mode=self.mode)  # type: ignore[arg-type]
        self.tts = TextToSpeechEngine(mode=self.mode)  # type: ignore[arg-type]
        self.turn_counter = 0

    def run_turn(
        self,
        voice_command_text: str | None = None,
        audio_file: Path | None = None,
        simulate_barge_in_after_sentences: int | None = None,
        confirm_callback: callable | None = None,
    ) -> TurnReport:
        """Execute one full conversational Voice Cursor IDE turn with optional barge-in."""
        self.turn_counter += 1
        waterfall = LatencyWaterfall()

        # --- Stage 1: Speech-to-Text + VAD Endpointing ---
        if audio_file is not None:
            transcript = self.stt.transcribe_file(audio_file)
        elif voice_command_text is not None and self.mode == "mock":
            transcript = self.stt.transcribe_mock_utterance(voice_command_text)
        elif voice_command_text is not None:
            # Live LLM+TTS mode driven by typed text fallback
            transcript = TranscriptResult(
                text=voice_command_text,
                language="en",
                audio_duration_ms=0.0,
                vad_endpoint_ms=0.0,
                stt_latency_ms=0.0,
                provider="text-override",
                rms_dbfs=0.0,
                pcm_bytes_processed=0,
            )
        else:
            raise ValueError("Provide either voice_command_text or audio_file.")

        waterfall.vad_endpoint_ms = transcript.vad_endpoint_ms
        waterfall.stt_ms = transcript.stt_latency_ms

        # --- Stage 2: Workspace Context Resolution ---
        workspace_context = self.workspace.build_context_summary()

        # --- Stage 3 & 4: Concurrent Streaming LLM -> Sentence Queue -> Streaming TTS ---
        sentence_queue: queue.Queue[str | None] = queue.Queue()
        cancel_event = threading.Event()
        jitter_buffer = JitterBuffer()
        pcm_sink = bytearray()
        tts_stats_list: list[TTSChunkStats] = []
        spoken_sentences: list[str] = []

        plan_holder: dict[str, CodeEditPlan | None] = {"plan": None}
        turn_t0 = time.perf_counter()

        def tts_worker() -> None:
            idx = 0
            while True:
                item = sentence_queue.get()
                if item is None:
                    sentence_queue.task_done()
                    break
                if cancel_event.is_set():
                    sentence_queue.task_done()
                    continue

                stats = self.tts.synthesize_sentence(
                    text=item,
                    sentence_index=idx,
                    jitter_buffer=jitter_buffer,
                    cancel_event=cancel_event,
                    output_pcm_sink=pcm_sink,
                )
                tts_stats_list.append(stats)
                if idx == 0:
                    waterfall.tts_ttfb_ms = stats.ttfb_ms
                    waterfall.total_ttfa_ms = round(
                        waterfall.vad_endpoint_ms
                        + waterfall.stt_ms
                        + waterfall.first_sentence_ms
                        + stats.ttfb_ms,
                        2,
                    )
                idx += 1

                # Simulate user interrupting mid-response ("barge-in")
                if (
                    simulate_barge_in_after_sentences is not None
                    and idx >= simulate_barge_in_after_sentences
                ):
                    cancel_event.set()
                    waterfall.barge_in_cancelled = True
                    jitter_buffer.flush()
                sentence_queue.task_done()

        worker = threading.Thread(target=tts_worker, daemon=True)
        worker.start()

        for event in self.planner.stream_plan(
            user_command=transcript.text,
            workspace_context=workspace_context,
            cancel_event=cancel_event,
        ):
            if event.kind == "ttft":
                waterfall.llm_ttft_ms = float(event.payload)
            elif event.kind == "sentence":
                if waterfall.first_sentence_ms == 0.0:
                    waterfall.first_sentence_ms = round((time.perf_counter() - turn_t0) * 1000.0, 2)
                sentence_text = str(event.payload)
                spoken_sentences.append(sentence_text)
                sentence_queue.put(sentence_text)
            elif event.kind == "cancelled":
                waterfall.barge_in_cancelled = True
                break
            elif event.kind == "plan":
                plan_holder["plan"] = event.payload  # type: ignore[assignment]

        sentence_queue.put(None)
        worker.join(timeout=15.0)

        # Persist synthesized audio in live mode if requested
        if self.save_audio_dir and pcm_sink:
            wav_out = self.save_audio_dir / f"turn_{self.turn_counter:02d}.wav"
            self.tts.save_pcm24k_to_wav(bytes(pcm_sink), wav_out)

        # --- Stage 5: Safe Diff Preview & Atomic Apply (skipped on barge-in) ---
        plan = plan_holder["plan"]
        edit_result: EditResult | None = None
        if plan is not None and not waterfall.barge_in_cancelled:
            t_apply = time.perf_counter()
            edit_result = self._execute_plan(plan, confirm_callback=confirm_callback)
            waterfall.edit_apply_ms = round((time.perf_counter() - t_apply) * 1000.0, 2)

        return TurnReport(
            transcript=transcript,
            plan=plan,
            edit_result=edit_result,
            tts_stats=tts_stats_list,
            waterfall=waterfall,
            spoken_sentences=spoken_sentences,
            audio_bytes_synthesized=len(pcm_sink),
        )

    def _execute_plan(
        self,
        plan: CodeEditPlan,
        confirm_callback: callable | None = None,
    ) -> EditResult | None:
        """Apply edit/undo/search safely inside the workspace sandbox."""
        if plan.action == "undo":
            return self.workspace.rollback_last_edit()

        if plan.action == "search":
            matches = self.workspace.search_code(plan.search_query or "def")
            summary = "\n".join(
                f"  {m.rel_path}:{m.line_number}: {m.line_text}" for m in matches
            ) or "  No matches found."
            return EditResult(
                success=True,
                rel_path="",
                diff="",
                message=f"Search results for '{plan.search_query}':\n{summary}",
            )

        if plan.action == "edit" and plan.target_file and plan.old_snippet:
            dry = self.workspace.apply_edit(
                rel_path=plan.target_file,
                old_snippet=plan.old_snippet,
                new_snippet=plan.new_snippet,
                dry_run=True,
            )
            if not dry.success:
                return dry

            approved = self.auto_apply
            if not approved and confirm_callback is not None:
                approved = bool(confirm_callback(dry.diff))
            if not approved:
                return EditResult(
                    success=False,
                    rel_path=plan.target_file,
                    diff=dry.diff,
                    message="Edit declined by developer confirmation gate.",
                )
            return self.workspace.apply_edit(
                rel_path=plan.target_file,
                old_snippet=plan.old_snippet,
                new_snippet=plan.new_snippet,
                dry_run=False,
            )

        return EditResult(
            success=True,
            rel_path=plan.target_file,
            diff="",
            message=plan.spoken_summary,
        )


def print_turn_report(report: TurnReport, turn_num: int) -> None:
    """Pretty-print transcript, spoken sentences, code diff, and latency waterfall."""
    print(f"\n==================== VOICE TURN {turn_num} ====================")
    print(f"[STT] ({report.transcript.provider}) -> \"{report.transcript.text}\"")
    print(f"[TTS] Synthesized {len(report.tts_stats)} chunk(s), {report.audio_bytes_synthesized} PCM bytes:")
    for idx, sentence in enumerate(report.spoken_sentences, start=1):
        print(f"      Chunk {idx}: {sentence}")
    if report.edit_result:
        print(f"[IDE] {report.edit_result.message}")
        if report.edit_result.diff:
            print("--- Unified Diff ---")
            print(report.edit_result.diff.rstrip())
            print("--------------------")
    print(report.waterfall.format_waterfall())


def run_demo() -> int:
    """Run a realistic 4-turn offline Voice Cursor IDE demonstration."""
    demo_dir = Path(tempfile.mkdtemp(prefix="voice_cursor_demo_"))
    try:
        sandbox = seed_demo_workspace(demo_dir)
        ide = VoiceCursorIDE(workspace=sandbox, mode="mock", auto_apply=True)

        turns = [
            ("Add a zero division guard to divide in calculator dot py", None),
            ("Search where divide is defined", None),
            ("Add a health check route to routes dot py", 1),  # Trigger barge-in after sentence 1!
            ("Undo my last edit", None),
        ]
        for idx, (cmd, barge_in_after) in enumerate(turns, start=1):
            report = ide.run_turn(
                voice_command_text=cmd,
                simulate_barge_in_after_sentences=barge_in_after,
            )
            print_turn_report(report, idx)
        return 0
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)


def run_interactive_mock(workspace_dir: Path) -> int:
    """Interactive text-simulated Voice Cursor IDE loop."""
    sandbox = seed_demo_workspace(workspace_dir)
    ide = VoiceCursorIDE(workspace=sandbox, mode="mock", auto_apply=False)

    print(f"Voice Cursor IDE (--mock) workspace: {sandbox.root}")
    print("Files:", ", ".join(sandbox.list_files()))
    print("Type a spoken command (or 'quit' to exit). Try: 'Add zero division guard to calculator.py'")

    def ask_confirm(diff_text: str) -> bool:
        print("\nProposed diff:\n" + diff_text)
        ans = input("Apply patch? [y/N]: ").strip().lower()
        return ans in {"y", "yes"}

    while True:
        try:
            cmd = input("\n[Mic Transcript] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Voice Cursor IDE.")
            return 0
        if not cmd or cmd.lower() in {"quit", "exit"}:
            return 0
        report = ide.run_turn(voice_command_text=cmd, confirm_callback=ask_confirm)
        print_turn_report(report, ide.turn_counter)


# ---------------------------------------------------------------------------
# Pure-Python Self-Test Suite (--test)
# ---------------------------------------------------------------------------
class VoiceCursorIDETests(unittest.TestCase):
    """Deterministic unit & integration tests verifying every pipeline invariant."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="voice_ide_test_"))
        self.sandbox = seed_demo_workspace(self.tmp_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_sandbox_blocks_path_traversal(self) -> None:
        with self.assertRaises(SandboxSecurityError):
            self.sandbox.resolve_safe_path("../../etc/passwd")
        with self.assertRaises(SandboxSecurityError):
            self.sandbox.resolve_safe_path("")

    def test_atomic_edit_and_rollback(self) -> None:
        res = self.sandbox.apply_edit(
            "calculator.py",
            "def divide(a: float, b: float) -> float:\n    return a / b",
            "def divide(a: float, b: float) -> float:\n    if b == 0:\n        raise ValueError('zero')\n    return a / b",
        )
        self.assertTrue(res.success)
        self.assertIn("raise ValueError", self.sandbox.read_raw("calculator.py"))

        undo = self.sandbox.rollback_last_edit()
        self.assertTrue(undo.success)
        self.assertNotIn("raise ValueError", self.sandbox.read_raw("calculator.py"))

    def test_ambiguous_snippet_is_rejected(self) -> None:
        (self.tmp_dir / "dup.py").write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
        res = self.sandbox.apply_edit("dup.py", "x = 1", "x = 99")
        self.assertFalse(res.success)
        self.assertIn("2 locations", res.message)

    def test_pcm16_framing_and_wav_wrapping(self) -> None:
        spec = AudioFormatSpec(sample_rate_hz=16000, channels=1, sample_width_bytes=2)
        pcm = synthesize_mock_pcm16(duration_ms=500.0, spec=spec)
        self.assertEqual(len(pcm), 16000)  # 0.5s * 32,000 bytes/sec
        self.assertGreater(compute_pcm16_rms_dbfs(pcm), -30.0)
        wav_bytes = wrap_pcm16_as_wav(pcm, spec=spec)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav_bytes[:16])

    def test_sentence_chunker_protects_filenames_and_decimals(self) -> None:
        chunker = StreamingSentenceChunker(min_first_clause_chars=24, min_sentence_chars=16)
        stream = (
            "Checking calculator.py v1.2 for e.g. pi equals 3.14 bugs. "
            "Applying the fix now!"
        )
        chunks: list[str] = []
        for i in range(0, len(stream), 3):
            chunks.extend(chunker.push(stream[i : i + 3]))
        chunks.extend(chunker.flush())

        # Must NOT split inside calculator.py, v1.2, e.g., or 3.14
        self.assertEqual(len(chunks), 2)
        self.assertIn("calculator.py", chunks[0])
        self.assertIn("3.14", chunks[0])
        self.assertEqual(chunks[1], "Applying the fix now!")

    def test_jitter_buffer_prebuffer_and_flush(self) -> None:
        jb = JitterBuffer(target_prebuffer_frames=3)
        jb.push_bytes(b"\x01\x00" * 960)  # 2 frames (1920 bytes)
        self.assertIsNone(jb.pop_frame())  # Not yet primed (needs 3 frames)
        jb.push_bytes(b"\x02\x00" * 480)  # +1 frame = 3 frames -> primed!
        frame = jb.pop_frame()
        self.assertIsNotNone(frame)
        dropped = jb.flush()
        self.assertEqual(dropped, 2)
        self.assertEqual(jb.buffered_frames, 0)

    def test_end_to_end_mock_voice_edit_turn(self) -> None:
        ide = VoiceCursorIDE(workspace=self.sandbox, mode="mock", auto_apply=True)
        report = ide.run_turn(voice_command_text="Add zero division guard to calculator.py")
        self.assertIsNotNone(report.edit_result)
        self.assertTrue(report.edit_result.success)
        self.assertGreater(len(report.spoken_sentences), 0)
        self.assertGreater(report.audio_bytes_synthesized, 0)
        self.assertGreater(report.waterfall.total_ttfa_ms, 0.0)
        self.assertIn("Cannot divide by zero", self.sandbox.read_raw("calculator.py"))

    def test_barge_in_cancels_tts_and_skips_apply(self) -> None:
        ide = VoiceCursorIDE(workspace=self.sandbox, mode="mock", auto_apply=True)
        before_routes = self.sandbox.read_raw("routes.py")
        report = ide.run_turn(
            voice_command_text="Add a health check route to routes.py",
            simulate_barge_in_after_sentences=1,
        )
        self.assertTrue(report.waterfall.barge_in_cancelled)
        self.assertIsNone(report.edit_result)
        self.assertEqual(self.sandbox.read_raw("routes.py"), before_routes)


def run_tests() -> int:
    """Execute the pure-Python self-test suite."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VoiceCursorIDETests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Voice Cursor IDE (Chained Voice Agent)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--test", action="store_true", help="Run pure-Python self-tests")
    mode_group.add_argument("--demo", action="store_true", help="Run scripted 4-turn offline demo")
    mode_group.add_argument("--mock", action="store_true", help="Interactive mock Voice IDE loop")
    mode_group.add_argument("--live", action="store_true", help="Use live OpenAI STT/LLM/TTS APIs")

    parser.add_argument("--workspace", type=Path, default=PROJECT_DIR / "sample_workspace")
    parser.add_argument("--audio", type=Path, default=None, help="Input .wav/.mp3 command for --live")
    parser.add_argument("--text", type=str, default=None, help="Text command override for --live")
    parser.add_argument("--save-audio", type=Path, default=PROJECT_DIR / "output_audio")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.test:
        return run_tests()
    if args.demo:
        return run_demo()
    if args.live:
        if not os.getenv("OPENAI_API_KEY"):
            print("Error: OPENAI_API_KEY must be set in your environment for --live mode.", file=sys.stderr)
            return 2
        sandbox = seed_demo_workspace(args.workspace)
        ide = VoiceCursorIDE(
            workspace=sandbox,
            mode="live",
            auto_apply=False,
            save_audio_dir=args.save_audio,
        )
        if not args.audio and not args.text:
            print("Provide --audio <file.wav> or --text '<command>' in --live mode.", file=sys.stderr)
            return 2
        report = ide.run_turn(
            voice_command_text=args.text,
            audio_file=args.audio,
            confirm_callback=lambda d: input(f"\n{d}\nApply? [y/N]: ").strip().lower() in {"y", "yes"},
        )
        print_turn_report(report, 1)
        return 0

    # Default to interactive --mock
    return run_interactive_mock(args.workspace)


if __name__ == "__main__":
    raise SystemExit(main())

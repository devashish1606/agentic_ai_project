"""Runnable Google Gemma Instruct inference runner with streaming & optional 4-bit quantization.

Supports:
- Automatic accelerator selection: NVIDIA CUDA -> Apple Silicon MPS -> CPU
- Optimal dtype selection (`torch.bfloat16` / `torch.float16` / `torch.float32`)
- Optional 4-bit NF4 quantization via `bitsandbytes` on CUDA GPUs
- Safe chat template application (`tokenizer.apply_chat_template`) with automatic
  system-prompt folding for models (e.g., Gemma 2) whose Jinja template omits `system` role
- Dual stop-token handling (`eos_token_id` + `<end_of_turn>`)
- Real-time token streaming via `TextIteratorStreamer`

Usage:
    export HF_TOKEN=hf_...
    python hf_gemma_inference.py --prompt "Explain KV caching in 3 bullet points."
    python hf_gemma_inference.py --model google/gemma-2-2b-it --load-in-4bit
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from typing import Any

import torch
from dotenv import load_dotenv
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TextIteratorStreamer,
)


def select_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select the best available compute device and numerically safe dtype.

    Returns:
        Tuple of `(device_string, torch_dtype)`.
    """
    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability()
        # Ampere (SM 8.0+) natively accelerates bfloat16 Tensor Cores
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        return "cuda", dtype

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Apple Silicon unified memory supports float16 / bfloat16 on modern macOS
        return "mps", torch.bfloat16

    return "cpu", torch.float32


def build_prompt(
    tokenizer: PreTrainedTokenizerBase,
    user_prompt: str,
    system_prompt: str | None = None,
) -> str:
    """Format messages using the model's bundled Jinja2 chat template.

    Falls back to folding `system_prompt` into the first `user` message if the
    model's `chat_template` (such as Gemma 2) rejects `role="system"`.
    """
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # Gemma-2 templates raise TemplateError on "system" role; fold into user turn
        if system_prompt:
            folded = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            return tokenizer.apply_chat_template(
                folded,
                tokenize=False,
                add_generation_prompt=True,
            )
        raise


def resolve_stop_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Collect both `<eos>` and `<end_of_turn>` token IDs so generation stops cleanly."""
    stop_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        stop_ids.append(int(tokenizer.eos_token_id))

    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot_id, int) and eot_id != tokenizer.unk_token_id and eot_id not in stop_ids:
        stop_ids.append(eot_id)

    return stop_ids


def load_model_and_tokenizer(
    model_id: str,
    token: str | None,
    device: str,
    dtype: torch.dtype,
    load_in_4bit: bool,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Load tokenizer and causal LM weights from Hugging Face Hub."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)

    model_kwargs: dict[str, Any] = {
        "token": token,
        "low_cpu_mem_usage": True,
    }

    if load_in_4bit:
        if device != "cuda":
            raise RuntimeError(
                "--load-in-4bit requires an NVIDIA CUDA GPU with bitsandbytes installed. "
                f"Detected device '{device}'. Omit --load-in-4bit on MPS/CPU."
            )
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["dtype"] = dtype
        if device == "cuda":
            model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if not load_in_4bit and device != "cuda":
        model = model.to(device)
    model.eval()
    return tokenizer, model


def generate_response(
    *,
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    device: str,
    formatted_prompt: str,
    max_new_tokens: int,
    temperature: float,
    stream: bool,
) -> str:
    """Run autoregressive generation with optional real-time token streaming."""
    target_device = model.device if hasattr(model, "device") else torch.device(device)
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(target_device)
    stop_ids = resolve_stop_token_ids(tokenizer)

    gen_kwargs: dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": stop_ids if stop_ids else tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    if not stream:
        with torch.inference_mode():
            output_ids = model.generate(**gen_kwargs)
        new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    gen_kwargs["streamer"] = streamer

    def _run_generate() -> None:
        with torch.inference_mode():
            model.generate(**gen_kwargs)

    worker = threading.Thread(target=_run_generate, daemon=True)
    worker.start()

    chunks: list[str] = []
    for token_text in streamer:
        print(token_text, end="", flush=True)
        chunks.append(token_text)
    print()

    worker.join()
    return "".join(chunks)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Gemma inference script."""
    parser = argparse.ArgumentParser(
        description="Run Google Gemma Instruct models from Hugging Face Hub."
    )
    parser.add_argument(
        "--model",
        default="google/gemma-2-2b-it",
        help="Hugging Face repo ID (default: google/gemma-2-2b-it).",
    )
    parser.add_argument(
        "--prompt",
        default="Explain why bfloat16 is safer than float16 for LLM inference in 3 bullet points.",
        help="User prompt to send to the model.",
    )
    parser.add_argument(
        "--system",
        default="You are a concise, accurate systems engineering assistant.",
        help="Optional system instruction.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate (default: 256).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature; 0.0 uses greedy decoding (default: 0.3).",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Enable 4-bit NF4 bitsandbytes quantization (NVIDIA CUDA only).",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable TextIteratorStreamer and print full response once complete.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    load_dotenv()
    args = parse_args()

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print(
            "[WARN] HF_TOKEN is not set. Gated models like google/gemma-2-2b-it require\n"
            "       accepting the license on huggingface.co and exporting HF_TOKEN=hf_...",
            file=sys.stderr,
        )

    device, dtype = select_device_and_dtype()
    print(f"[INFO] Model: {args.model} | Device: {device} | Dtype: {dtype} | 4-bit: {args.load_in_4bit}")

    tokenizer, model = load_model_and_tokenizer(
        model_id=args.model,
        token=hf_token,
        device=device,
        dtype=dtype,
        load_in_4bit=args.load_in_4bit,
    )
    formatted_prompt = build_prompt(tokenizer, args.prompt, args.system)

    print("\n--- Model Output ---")
    result = generate_response(
        tokenizer=tokenizer,
        model=model,
        device=device,
        formatted_prompt=formatted_prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        stream=not args.no_stream,
    )
    if args.no_stream:
        print(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

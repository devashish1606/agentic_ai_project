"""Multimodal vision utilities: image encoding, token cost math, and LLM payload builders."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageOps

ImageDetail = Literal["low", "high", "auto"]
SupportedMime = Literal["image/png", "image/jpeg", "image/webp", "image/gif"]

FORMAT_TO_MIME: dict[str, SupportedMime] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


@dataclass(frozen=True)
class EncodedImage:
    """Represents a normalized, base64-encoded image ready for VLM APIs."""

    mime_type: SupportedMime
    base64_data: str
    data_uri: str
    width: int
    height: int
    raw_bytes_len: int


@dataclass(frozen=True)
class VisionCostEstimate:
    """Estimated visual token breakdown for OpenAI and Gemini models."""

    original_width: int
    original_height: int
    scaled_width: int
    scaled_height: int
    detail: ImageDetail
    openai_tiles: int
    openai_tokens: int
    gemini_tokens: int


def encode_image_to_base64_data_uri(
    image_path: str | Path,
    *,
    max_edge_px: int | None = None,
) -> EncodedImage:
    """Load an image, fix EXIF orientation, optionally resize, and encode to Base64 Data URI.

    Args:
        image_path: Path to a local PNG, JPEG, WEBP, or GIF file.
        max_edge_px: Optional maximum width/height to downscale oversized images
            before encoding (reduces both base64 payload bytes and vision tile cost).

    Returns:
        EncodedImage containing MIME type, raw base64 string, full data URI, and dimensions.

    Raises:
        FileNotFoundError: If image_path does not exist.
        ValueError: If image format is unsupported.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        img_format = (img.format or "PNG").upper()
        mime_type = FORMAT_TO_MIME.get(img_format)
        if mime_type is None:
            raise ValueError(
                f"Unsupported image format '{img_format}'. Supported: {list(FORMAT_TO_MIME)}"
            )

        # Normalize smartphone EXIF rotation tags before encoding
        normalized = ImageOps.exif_transpose(img)

        if max_edge_px is not None and max(normalized.size) > max_edge_px:
            normalized = normalized.copy()
            normalized.thumbnail((max_edge_px, max_edge_px), Image.Resampling.LANCZOS)

        width, height = normalized.size
        buffer = BytesIO()
        save_format = img_format
        if save_format == "JPEG" and normalized.mode not in ("RGB", "L"):
            normalized = normalized.convert("RGB")
        normalized.save(buffer, format=save_format)
        raw_bytes = buffer.getvalue()

    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    data_uri = f"data:{mime_type};base64,{b64_str}"
    return EncodedImage(
        mime_type=mime_type,
        base64_data=b64_str,
        data_uri=data_uri,
        width=width,
        height=height,
        raw_bytes_len=len(raw_bytes),
    )


def estimate_vision_tokens(
    width: int,
    height: int,
    detail: ImageDetail = "high",
) -> VisionCostEstimate:
    """Estimate vision token cost for OpenAI (512x512 tile math) and Gemini (768x768 tiling).

    OpenAI ``gpt-4o`` standard algorithm:
    - ``detail="low"``: flat 85 tokens.
    - ``detail="high"`` (or ``"auto"`` worst-case):
      1. Fit within 2048x2048 bounding box preserving aspect ratio.
      2. Scale shortest side down to 768px if min(w, h) > 768.
      3. Count 512x512 tiles: ceil(w / 512) * ceil(h / 512).
      4. Tokens = 85 + 170 * tiles.

    Gemini 1.5 / 2.0 / 2.5 approximation:
    - If max(w, h) <= 384: flat 258 tokens.
    - Otherwise split into 768x768 tiles (258 tokens per tile).
    """
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive integers.")

    # Gemini estimate
    if max(width, height) <= 384:
        gemini_tokens = 258
    else:
        gem_tiles = math.ceil(width / 768) * math.ceil(height / 768)
        gemini_tokens = 258 * min(gem_tiles, 16)

    if detail == "low":
        return VisionCostEstimate(
            original_width=width,
            original_height=height,
            scaled_width=min(width, 512),
            scaled_height=min(height, 512),
            detail=detail,
            openai_tiles=0,
            openai_tokens=85,
            gemini_tokens=gemini_tokens,
        )

    # Step 1: Fit inside 2048x2048
    w1, h1 = float(width), float(height)
    if max(w1, h1) > 2048:
        scale1 = 2048.0 / max(w1, h1)
        w1 = math.floor(w1 * scale1)
        h1 = math.floor(h1 * scale1)

    # Step 2: Scale shortest side to 768 if > 768
    w2, h2 = int(w1), int(h1)
    if min(w2, h2) > 768:
        scale2 = 768.0 / min(w2, h2)
        w2 = math.floor(w2 * scale2)
        h2 = math.floor(h2 * scale2)

    # Step 3 & 4: 512x512 tiles
    tiles_x = math.ceil(w2 / 512)
    tiles_y = math.ceil(h2 / 512)
    total_tiles = tiles_x * tiles_y
    openai_tokens = 85 + 170 * total_tiles

    return VisionCostEstimate(
        original_width=width,
        original_height=height,
        scaled_width=w2,
        scaled_height=h2,
        detail=detail,
        openai_tiles=total_tiles,
        openai_tokens=openai_tokens,
        gemini_tokens=gemini_tokens,
    )


def build_openai_vision_messages(
    prompt: str,
    image_source: str,
    *,
    detail: ImageDetail = "high",
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build an OpenAI Chat Completions ``messages`` payload with an image.

    Args:
        prompt: User instruction or question about the image.
        image_source: Either an HTTPS URL (e.g. pre-signed S3 URL) or a Base64 data URI.
        detail: ``"low"``, ``"high"``, or ``"auto"``.
        system_prompt: Optional system persona / extraction instructions.
    """
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_source,
                        "detail": detail,
                    },
                },
            ],
        }
    )
    return messages


def build_gemini_vision_payload(
    prompt: str,
    encoded_image: EncodedImage,
    *,
    system_instruction: str | None = None,
) -> dict[str, Any]:
    """Build a Gemini REST / ``google-genai`` compatible inline_data payload dict."""
    payload: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": encoded_image.mime_type,
                            "data": encoded_image.base64_data,
                        }
                    },
                ],
            }
        ]
    }
    if system_instruction:
        payload["system_instruction"] = {"parts": [{"text": system_instruction}]}
    return payload

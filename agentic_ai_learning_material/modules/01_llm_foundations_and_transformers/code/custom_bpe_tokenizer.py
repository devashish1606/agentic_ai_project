"""Pure-Python Byte-Level BPE Tokenizer (from scratch, zero external dependencies).

Implements a complete Byte-Pair Encoding (BPE) tokenizer inspired by GPT-2/GPT-4
(`tiktoken`), using only the Python standard library:
  - Reversible byte-to-unicode mapping (every byte 0..255 maps to a printable char)
  - Regex-based pre-tokenization (preventing merges across word/number/punctuation boundaries)
  - Iterative pair-frequency counting & merge rule training
  - Rank-ordered encoding (applying learned merges in priority order, not greedily)
  - Safe UTF-8 decoding with replacement for partial byte sequences
  - Special token registration, boundary-aware splitting, and JSON save/load

Note on regex:
    Production `tiktoken` uses the third-party `regex` library for Unicode category
    classes like `\\p{L}` and `\\p{N}`. To remain 100% stdlib-only, this educational
    implementation uses an equivalent ASCII/Unicode-friendly `re` pattern.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple, Union


# Pre-tokenization pattern (stdlib `re`-compatible adaptation of GPT-2's pattern).
# Splits contractions, optional-leading-space words, numbers (1-3 digits),
# punctuation sequences, and whitespace runs without merging across categories.
GPT2_STDLIB_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def bytes_to_unicode() -> Dict[int, str]:
    """Return a reversible bijection mapping all 256 byte values to printable Unicode chars.

    Why do GPT-2 / tiktoken do this?
    Raw bytes 0..31 and 127..160 include control characters (newline, null, del) that
    break text-based vocab inspection and JSON serialization. Mapping every byte to a
    visible Unicode codepoint guarantees every token string is cleanly printable while
    preserving exact 1-to-1 reversibility for arbitrary binary or UTF-8 inputs.
    """
    bs: List[int] = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs: List[int] = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def get_pair_stats(
    word_freqs: Dict[Tuple[int, ...], int],
) -> Counter[Tuple[int, int]]:
    """Count adjacent token-ID pairs weighted by word frequency."""
    counts: Counter[Tuple[int, int]] = Counter()
    for token_tuple, freq in word_freqs.items():
        if len(token_tuple) < 2:
            continue
        for i in range(len(token_tuple) - 1):
            counts[(token_tuple[i], token_tuple[i + 1])] += freq
    return counts


def merge_pair_in_sequence(
    ids: Tuple[int, ...],
    pair: Tuple[int, int],
    new_id: int,
) -> Tuple[int, ...]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    if len(ids) < 2:
        return ids
    merged: List[int] = []
    i = 0
    n = len(ids)
    p0, p1 = pair
    while i < n:
        if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return tuple(merged)


class ByteLevelBPETokenizer:
    """Complete Byte-Level BPE Tokenizer with training, encoding, decoding, and persistence."""

    def __init__(self, pattern: str = GPT2_STDLIB_PATTERN) -> None:
        self.pattern_str: str = pattern
        self.compiled_pattern: re.Pattern[str] = re.compile(pattern)

        # Reversible byte <-> printable-char lookup tables
        self.byte_encoder: Dict[int, str] = bytes_to_unicode()
        self.byte_decoder: Dict[str, int] = {v: k for k, v in self.byte_encoder.items()}

        # Base vocabulary: 256 single-byte tokens (IDs 0..255)
        self.vocab: Dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
        # Ordered merge rules: (id_a, id_b) -> merged_id
        self.merges: Dict[Tuple[int, int], int] = {}
        # Special tokens: "<|endoftext|>" -> token_id
        self.special_tokens: Dict[str, int] = {}
        self.inverse_special_tokens: Dict[int, str] = {}

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including base bytes, learned merges, and special tokens."""
        return len(self.vocab) + len(self.special_tokens)

    def register_special_tokens(self, special_tokens: Dict[str, int]) -> None:
        """Register special tokens with explicit integer IDs.

        Args:
            special_tokens: Mapping of token string (e.g., '<|endoftext|>') to ID.
                IDs must not collide with existing base/merge vocab IDs.
        """
        for token, idx in special_tokens.items():
            if idx in self.vocab:
                raise ValueError(
                    f"Special token {token!r} ID {idx} collides with existing vocab ID."
                )
            self.special_tokens[token] = idx
            self.inverse_special_tokens[idx] = token

    def train(
        self,
        text: str,
        vocab_size: int,
        min_frequency: int = 2,
        verbose: bool = False,
    ) -> List[Tuple[Tuple[int, int], int, int]]:
        """Train BPE merge rules on `text` up to `vocab_size` tokens.

        Args:
            text: Training corpus string.
            vocab_size: Target vocabulary size (>= 256).
            min_frequency: Stop early if the most frequent pair appears fewer than this.
            verbose: Print merge trace during training.

        Returns:
            History of merges as tuples: ((left_id, right_id), new_id, pair_frequency).
        """
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256 (got {vocab_size}).")

        # Reset learned state while preserving pattern
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}

        # 1. Pre-tokenize text into chunks so merges never cross regex boundaries
        chunks = self.compiled_pattern.findall(text)

        # 2. Deduplicate chunks into frequency table of byte-ID tuples for fast training
        word_freqs: Dict[Tuple[int, ...], int] = Counter(
            tuple(chunk.encode("utf-8")) for chunk in chunks
        )

        num_merges = vocab_size - 256
        merge_history: List[Tuple[Tuple[int, int], int, int]] = []

        for step in range(num_merges):
            pair_counts = get_pair_stats(word_freqs)
            if not pair_counts:
                break

            # Deterministic tie-breaking: highest frequency first, then lowest pair tuple
            best_pair, best_freq = max(
                pair_counts.items(),
                key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]),
            )
            if best_freq < min_frequency:
                if verbose:
                    print(
                        f"[stop] Best pair {best_pair} freq={best_freq} < min_frequency={min_frequency}"
                    )
                break

            new_id = 256 + step
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            merge_history.append((best_pair, new_id, best_freq))

            # Apply merge across all unique chunk sequences
            word_freqs = {
                merge_pair_in_sequence(seq, best_pair, new_id): freq
                for seq, freq in word_freqs.items()
            }

            if verbose:
                preview = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"merge {step + 1:>3}/{num_merges}: "
                    f"{best_pair} -> {new_id} ({preview!r}, freq={best_freq})"
                )

        # Shift special tokens if any were registered prior to training
        if self.special_tokens:
            offset = len(self.vocab)
            remapped = {
                tok: (idx if idx >= offset else offset + i)
                for i, (tok, idx) in enumerate(self.special_tokens.items())
            }
            self.special_tokens = remapped
            self.inverse_special_tokens = {v: k for k, v in remapped.items()}

        return merge_history

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        """Encode a single regex chunk into token IDs by applying merges in learned rank order."""
        ids: Tuple[int, ...] = tuple(chunk_bytes)
        while len(ids) >= 2:
            # Find all adjacent pairs present in `ids`
            candidate_pairs = {(ids[i], ids[i + 1]) for i in range(len(ids) - 1)}
            # Pick the pair with the lowest merge rank (earliest learned merge = lowest new_id)
            best_pair: Optional[Tuple[int, int]] = None
            best_rank = float("inf")
            for pair in candidate_pairs:
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break
            ids = merge_pair_in_sequence(ids, best_pair, int(best_rank))

        return list(ids)

    def encode_ordinary(self, text: str) -> List[int]:
        """Encode text ignoring special tokens (treats everything as literal UTF-8 text)."""
        if not text:
            return []
        ids: List[int] = []
        for chunk in self.compiled_pattern.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(
        self,
        text: str,
        allowed_special: Union[Literal["all", "none", "none_raise"], Set[str]] = "none_raise",
    ) -> List[int]:
        """Encode text into token IDs, handling special tokens safely.

        Args:
            text: Input string.
            allowed_special:
                - 'all': All registered special tokens are recognized.
                - 'none': Special tokens are encoded as ordinary text.
                - 'none_raise': Raises ValueError if any registered special token appears.
                - set[str]: Explicit allowlist of recognized special tokens.
        """
        if not text:
            return []

        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            for tok in self.special_tokens:
                if tok in text:
                    raise ValueError(
                        f"Encountered special token {tok!r} in text with allowed_special='none_raise'."
                    )
        elif isinstance(allowed_special, set):
            special = {
                k: v for k, v in self.special_tokens.items() if k in allowed_special
            }
        else:
            raise ValueError(f"Invalid allowed_special={allowed_special!r}")

        if not special:
            return self.encode_ordinary(text)

        # Sort longest-first so overlapping special tokens match greedily
        escaped = [re.escape(k) for k in sorted(special.keys(), key=len, reverse=True)]
        special_pattern = "(" + "|".join(escaped) + ")"
        parts = re.split(special_pattern, text)

        ids: List[int] = []
        for part in parts:
            if not part:
                continue
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Decode a sequence of token IDs back into a UTF-8 string.

        Invalid/incomplete UTF-8 byte sequences (e.g., from a truncated generation)
        are safely replaced with the Unicode replacement character U+FFFD.
        """
        byte_chunks: List[bytes] = []
        for idx in ids:
            if idx in self.vocab:
                byte_chunks.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                byte_chunks.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"Unknown token ID: {idx}")
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def inspect_tokens(self, text: str, allowed_special: Literal["all", "none"] = "all") -> List[Tuple[int, str, bytes]]:
        """Return [(token_id, printable_repr, raw_bytes), ...] for debugging tokenization."""
        ids = self.encode(text, allowed_special=allowed_special)
        details: List[Tuple[int, str, bytes]] = []
        for idx in ids:
            if idx in self.vocab:
                raw = self.vocab[idx]
                printable = "".join(self.byte_encoder[b] for b in raw)
            else:
                s = self.inverse_special_tokens[idx]
                raw = s.encode("utf-8")
                printable = s
            details.append((idx, printable, raw))
        return details

    def save(self, path: Union[str, Path]) -> None:
        """Save tokenizer configuration, merges, and special tokens as readable JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": "1.0",
            "type": "ByteLevelBPETokenizer",
            "pattern": self.pattern_str,
            "merges": [
                {
                    "pair": [p0, p1],
                    "new_id": new_id,
                    "token_printable": "".join(
                        self.byte_encoder[b] for b in self.vocab[new_id]
                    ),
                }
                for (p0, p1), new_id in sorted(
                    self.merges.items(), key=lambda kv: kv[1]
                )
            ],
            "special_tokens": self.special_tokens,
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ByteLevelBPETokenizer":
        """Reconstruct a ByteLevelBPETokenizer from a saved JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tokenizer = cls(pattern=data["pattern"])
        for entry in data["merges"]:
            p0, p1 = entry["pair"]
            new_id = int(entry["new_id"])
            tokenizer.merges[(p0, p1)] = new_id
            tokenizer.vocab[new_id] = tokenizer.vocab[p0] + tokenizer.vocab[p1]
        if data.get("special_tokens"):
            tokenizer.register_special_tokens(
                {k: int(v) for k, v in data["special_tokens"].items()}
            )
        return tokenizer


def _run_self_tests() -> None:
    """Comprehensive self-test suite & visual demonstration."""
    corpus = (
        "Transformers predict the next token in a sequence. "
        "Tokenization splits text into subword tokens using Byte-Pair Encoding (BPE). "
        "Subword tokenization handles rare words, multilingual text, and emojis like 🚀🔥! "
        "Repeated patterns like tokenization, tokenizer, token, and transformer "
        "compress efficiently when frequent byte pairs are merged iteratively. "
        "Numbers like 1234567 and arithmetic 381 + 492 behave differently under subword splitting."
    ) * 4

    print("=" * 72)
    print("1. Training Byte-Level BPE Tokenizer (vocab_size=310)")
    print("=" * 72)
    tok = ByteLevelBPETokenizer()
    history = tok.train(corpus, vocab_size=310, min_frequency=2, verbose=True)
    assert len(history) > 0, "Expected at least one BPE merge"

    # Register ChatML-style special tokens
    tok.register_special_tokens({
        "<|im_start|>": 1000,
        "<|im_end|>": 1001,
        "<|endoftext|>": 1002,
    })

    # Test 1: Exact UTF-8 round-trip (ASCII, Unicode, emojis, newlines, tabs)
    samples = [
        "Tokenization splits text into subword tokens!",
        "Multilingual: café, naïve, 東京, مرحبا, 🚀🔥🧠",
        "Edge cases:   12345   \t\n  don't you're we'll",
        "",
    ]
    for s in samples:
        ids = tok.encode(s)
        decoded = tok.decode(ids)
        assert decoded == s, f"Round-trip mismatch: {decoded!r} != {s!r}"

    # Test 2: Compression ratio
    raw_bytes = len(corpus.encode("utf-8"))
    compressed_tokens = len(tok.encode(corpus))
    ratio = raw_bytes / compressed_tokens
    print(f"\nCompression: {raw_bytes} UTF-8 bytes -> {compressed_tokens} tokens ({ratio:.2f}x)")
    assert compressed_tokens < raw_bytes, "BPE should compress repetitive text"

    # Test 3: Special token enforcement & handling
    chat_prompt = "<|im_start|>user\nExplain BPE in one sentence.<|im_end|><|endoftext|>"
    try:
        tok.encode(chat_prompt, allowed_special="none_raise")
        raise AssertionError("Should have raised ValueError for disallowed special token")
    except ValueError:
        pass

    chat_ids = tok.encode(chat_prompt, allowed_special="all")
    assert chat_ids[0] == 1000 and chat_ids[-2] == 1001 and chat_ids[-1] == 1002
    assert tok.decode(chat_ids) == chat_prompt

    literal_ids = tok.encode(chat_prompt, allowed_special="none")
    assert 1000 not in literal_ids and tok.decode(literal_ids) == chat_prompt

    # Test 4: Save and Load round-trip
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "bpe_tokenizer.json"
        tok.save(save_path)
        reloaded = ByteLevelBPETokenizer.load(save_path)
        assert reloaded.encode(chat_prompt, allowed_special="all") == chat_ids
        assert reloaded.decode(chat_ids) == chat_prompt

    # Test 5: Visual token inspection
    print("\n" + "=" * 72)
    print("2. Token Inspection (ChatML + Emoji + Number)")
    print("=" * 72)
    demo_text = "<|im_start|>user\nTokenize 1234567 & 🚀!<|im_end|>"
    for tid, printable, raw in tok.inspect_tokens(demo_text):
        print(f"  ID={tid:<5} | printable={printable!r:<18} | bytes={raw!r}")

    print("\n[PASS] All ByteLevelBPETokenizer self-tests passed!")


if __name__ == "__main__":
    _run_self_tests()

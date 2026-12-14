"""Pure-Python Embeddings, Sinusoidal PE, RoPE, Scaled Dot-Product, Causal, MHA & GQA.

Implemented using ONLY the Python standard library (`math`, `random`, `typing`) so it
runs anywhere without NumPy or PyTorch, while preserving exact matrix shapes and
mathematical definitions used in modern Transformer LLMs (GPT, LLaMA, Qwen, Mistral).

Covers:
  1. Vector Embedding lookup table & Cosine Similarity
  2. Sinusoidal Positional Encodings ("Attention Is All You Need", 2017)
  3. Rotary Position Embeddings / RoPE (Su et al., 2021 — used in LLaMA/Qwen/Mistral)
  4. Scaled Dot-Product Attention & empirical proof of 1/sqrt(d_k) stabilization
  5. Causal Masking (-inf upper triangle before softmax)
  6. Multi-Head Attention (MHA) with RoPE integration
  7. Grouped-Query Attention (GQA) & KV-cache memory savings comparison
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

Matrix = List[List[float]]
Vector = List[float]


# ---------------------------------------------------------------------------
# Linear Algebra Primitives (Pure Python)
# ---------------------------------------------------------------------------

def matmul(a: Matrix, b: Matrix) -> Matrix:
    """Multiply matrix A (M x K) by matrix B (K x N) -> (M x N)."""
    m, k_a = len(a), len(a[0])
    k_b, n = len(b), len(b[0])
    if k_a != k_b:
        raise ValueError(f"Incompatible shapes for matmul: ({m}x{k_a}) @ ({k_b}x{n})")
    # Transpose B once for cache-friendly inner dot products
    b_t = [[b[r][c] for r in range(k_b)] for c in range(n)]
    return [
        [sum(row[i] * col[i] for i in range(k_a)) for col in b_t]
        for row in a
    ]


def transpose(a: Matrix) -> Matrix:
    """Transpose matrix A (M x N) -> (N x M)."""
    return [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]


def dot(u: Vector, v: Vector) -> float:
    """Dot product of two equal-length vectors."""
    if len(u) != len(v):
        raise ValueError(f"Vector length mismatch: {len(u)} vs {len(v)}")
    return sum(a * b for a, b in zip(u, v))


def cosine_similarity(u: Vector, v: Vector) -> float:
    """Cosine similarity: (u . v) / (||u|| * ||v||)."""
    norm_u = math.sqrt(sum(x * x for x in u))
    norm_v = math.sqrt(sum(x * x for x in v))
    if norm_u == 0.0 or norm_v == 0.0:
        return 0.0
    return dot(u, v) / (norm_u * norm_v)


def softmax_row(logits: Vector) -> Vector:
    """Numerically stable softmax: subtract max(logits) before exp()."""
    finite_vals = [x for x in logits if not math.isinf(x)]
    if not finite_vals:
        return [0.0 for _ in logits]
    max_val = max(finite_vals)
    exps = [0.0 if math.isinf(x) and x < 0 else math.exp(x - max_val) for x in logits]
    denom = sum(exps)
    if denom == 0.0:
        return [0.0 for _ in logits]
    return [e / denom for e in exps]


def shannon_entropy(probs: Vector) -> float:
    """Compute Shannon entropy H(p) = -sum(p * log(p)) in nats."""
    return -sum(p * math.log(p) for p in probs if p > 1e-15)


def init_matrix(rows: int, cols: int, std: float, rng: random.Random) -> Matrix:
    """Initialize a weight matrix from N(0, std^2)."""
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


# ---------------------------------------------------------------------------
# 1. Token Embedding Lookup Table
# ---------------------------------------------------------------------------

class EmbeddingTable:
    """Token embedding matrix E of shape (vocab_size, d_model)."""

    def __init__(self, vocab_size: int, d_model: int, seed: int = 42) -> None:
        rng = random.Random(seed)
        # Standard GPT initialization scale ~ N(0, 0.02^2) or 1/sqrt(d_model)
        std = 1.0 / math.sqrt(d_model)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.weight: Matrix = init_matrix(vocab_size, d_model, std, rng)

    def forward(self, token_ids: Sequence[int]) -> Matrix:
        """Look up rows E[token_id] -> shape (seq_len, d_model)."""
        out: Matrix = []
        for tid in token_ids:
            if not (0 <= tid < self.vocab_size):
                raise IndexError(f"Token ID {tid} out of range [0, {self.vocab_size})")
            out.append(self.weight[tid][:])
        return out


# ---------------------------------------------------------------------------
# 2. Sinusoidal Positional Encodings (Vaswani et al., 2017)
# ---------------------------------------------------------------------------

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> Matrix:
    """Compute fixed sinusoidal positional encodings of shape (seq_len, d_model).

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even for sinusoidal PE (got {d_model})")
    pe: Matrix = []
    for pos in range(seq_len):
        row = [0.0] * d_model
        for i in range(0, d_model, 2):
            div_term = math.exp(-(i / d_model) * math.log(10000.0))
            angle = pos * div_term
            row[i] = math.sin(angle)
            row[i + 1] = math.cos(angle)
        pe.append(row)
    return pe


def add_matrices(a: Matrix, b: Matrix) -> Matrix:
    """Elementwise matrix addition A + B."""
    return [[x + y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


# ---------------------------------------------------------------------------
# 3. Rotary Position Embeddings / RoPE (Su et al., 2021)
# ---------------------------------------------------------------------------

def apply_rope(
    x: Matrix,
    theta_base: float = 10000.0,
    position_offset: int = 0,
) -> Matrix:
    """Apply Rotary Position Embedding (RoPE) to Q or K of shape (seq_len, head_dim).

    Pairs adjacent dimensions (x_{2i}, x_{2i+1}) as a 2D vector and rotates by angle:
        m * theta_i,  where theta_i = theta_base^(-2i / head_dim)
        [x'_{2i}  ]   [cos(m*theta_i)  -sin(m*theta_i)] [x_{2i}  ]
        [x'_{2i+1}] = [sin(m*theta_i)   cos(m*theta_i)] [x_{2i+1}]

    Crucial property:
        dot(RoPE(q, m), RoPE(k, n)) depends ONLY on relative distance (m - n)!
    """
    seq_len = len(x)
    head_dim = len(x[0])
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE (got {head_dim})")

    rotated: Matrix = []
    for pos_idx in range(seq_len):
        m = pos_idx + position_offset
        vec = x[pos_idx]
        out_vec = [0.0] * head_dim
        for i in range(0, head_dim, 2):
            freq = theta_base ** (-i / head_dim)
            angle = m * freq
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            x0, x1 = vec[i], vec[i + 1]
            out_vec[i] = x0 * cos_a - x1 * sin_a
            out_vec[i + 1] = x0 * sin_a + x1 * cos_a
        rotated.append(out_vec)
    return rotated


# ---------------------------------------------------------------------------
# 4. Scaled Dot-Product Attention & Causal Masking
# ---------------------------------------------------------------------------

def build_causal_mask(seq_len_q: int, seq_len_k: int) -> Matrix:
    """Upper-triangular mask with 0.0 for allowed positions and -inf for future positions."""
    neg_inf = float("-inf")
    mask: Matrix = []
    for i in range(seq_len_q):
        row = [0.0 if j <= i else neg_inf for j in range(seq_len_k)]
        mask.append(row)
    return mask


def scaled_dot_product_attention(
    q: Matrix,
    k: Matrix,
    v: Matrix,
    causal: bool = True,
    scale: Optional[float] = None,
) -> Tuple[Matrix, Matrix]:
    """Compute Attention(Q, K, V) = softmax((Q K^T) * scale + M) V.

    Args:
        q: Query matrix (T_q, d_k)
        k: Key matrix   (T_k, d_k)
        v: Value matrix (T_k, d_v)
        causal: If True, prevent position i from attending to j > i.
        scale: Defaults to 1 / sqrt(d_k). Pass 1.0 to inspect unscaled behavior.

    Returns:
        (output (T_q, d_v), attention_weights (T_q, T_k))
    """
    d_k = len(q[0])
    inv_sqrt_dk = (1.0 / math.sqrt(d_k)) if scale is None else scale

    # Raw scores = Q @ K^T -> (T_q, T_k)
    scores = matmul(q, transpose(k))
    scaled_scores = [[val * inv_sqrt_dk for val in row] for row in scores]

    if causal:
        mask = build_causal_mask(len(q), len(k))
        scaled_scores = add_matrices(scaled_scores, mask)

    attn_weights = [softmax_row(row) for row in scaled_scores]
    output = matmul(attn_weights, v)
    return output, attn_weights


# ---------------------------------------------------------------------------
# 5. Multi-Head Attention (MHA) & Grouped-Query Attention (GQA)
# ---------------------------------------------------------------------------

class MultiHeadAttention:
    """Standard Multi-Head Self-Attention with optional RoPE (GPT / LLaMA style)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        use_rope: bool = True,
        seed: int = 7,
    ) -> None:
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope

        rng = random.Random(seed)
        std = 1.0 / math.sqrt(d_model)
        self.w_q: Matrix = init_matrix(d_model, d_model, std, rng)
        self.w_k: Matrix = init_matrix(d_model, d_model, std, rng)
        self.w_v: Matrix = init_matrix(d_model, d_model, std, rng)
        self.w_o: Matrix = init_matrix(d_model, d_model, std, rng)

    def _split_heads(self, x: Matrix) -> List[Matrix]:
        """Split (T, d_model) -> list of `num_heads` matrices of shape (T, head_dim)."""
        heads: List[Matrix] = []
        for h in range(self.num_heads):
            start = h * self.head_dim
            end = start + self.head_dim
            heads.append([row[start:end] for row in x])
        return heads

    def _concat_heads(self, head_outputs: List[Matrix]) -> Matrix:
        """Concatenate `num_heads` matrices (T, head_dim) -> (T, d_model)."""
        seq_len = len(head_outputs[0])
        concat: Matrix = []
        for t in range(seq_len):
            row: Vector = []
            for h_out in head_outputs:
                row.extend(h_out[t])
            concat.append(row)
        return concat

    def forward(self, x: Matrix, causal: bool = True) -> Tuple[Matrix, List[Matrix]]:
        """Run MHA forward pass on X of shape (seq_len, d_model)."""
        q_all = matmul(x, self.w_q)
        k_all = matmul(x, self.w_k)
        v_all = matmul(x, self.w_v)

        q_heads = self._split_heads(q_all)
        k_heads = self._split_heads(k_all)
        v_heads = self._split_heads(v_all)

        head_outputs: List[Matrix] = []
        head_weights: List[Matrix] = []

        for q_h, k_h, v_h in zip(q_heads, k_heads, v_heads):
            if self.use_rope:
                q_h = apply_rope(q_h)
                k_h = apply_rope(k_h)
            out_h, w_h = scaled_dot_product_attention(q_h, k_h, v_h, causal=causal)
            head_outputs.append(out_h)
            head_weights.append(w_h)

        merged = self._concat_heads(head_outputs)
        projected = matmul(merged, self.w_o)
        return projected, head_weights


class GroupedQueryAttention:
    """Grouped-Query Attention (GQA): `num_heads` query heads share `num_kv_heads` KV heads.

    Special cases:
      - num_kv_heads == num_heads -> Standard Multi-Head Attention (MHA)
      - num_kv_heads == 1         -> Multi-Query Attention (MQA)
      - 1 < num_kv_heads < num_heads -> Grouped-Query Attention (GQA, e.g. Llama-3 8B: 32 Q / 8 KV)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        use_rope: bool = True,
        seed: int = 11,
    ) -> None:
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_heads // num_kv_heads
        self.head_dim = d_model // num_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.use_rope = use_rope

        rng = random.Random(seed)
        std = 1.0 / math.sqrt(d_model)
        self.w_q: Matrix = init_matrix(d_model, d_model, std, rng)
        self.w_k: Matrix = init_matrix(d_model, self.kv_dim, std, rng)
        self.w_v: Matrix = init_matrix(d_model, self.kv_dim, std, rng)
        self.w_o: Matrix = init_matrix(d_model, d_model, std, rng)

    def _slice_heads(self, mat: Matrix, count: int) -> List[Matrix]:
        return [
            [row[h * self.head_dim:(h + 1) * self.head_dim] for row in mat]
            for h in range(count)
        ]

    def forward(self, x: Matrix, causal: bool = True) -> Tuple[Matrix, List[Matrix]]:
        q_heads = self._slice_heads(matmul(x, self.w_q), self.num_heads)
        k_heads = self._slice_heads(matmul(x, self.w_k), self.num_kv_heads)
        v_heads = self._slice_heads(matmul(x, self.w_v), self.num_kv_heads)

        if self.use_rope:
            q_heads = [apply_rope(q_h) for q_h in q_heads]
            k_heads = [apply_rope(k_h) for k_h in k_heads]

        head_outputs: List[Matrix] = []
        head_weights: List[Matrix] = []
        for q_idx, q_h in enumerate(q_heads):
            kv_idx = q_idx // self.group_size
            out_h, w_h = scaled_dot_product_attention(
                q_h, k_heads[kv_idx], v_heads[kv_idx], causal=causal
            )
            head_outputs.append(out_h)
            head_weights.append(w_h)

        seq_len = len(x)
        concat = [
            [val for h_out in head_outputs for val in h_out[t]]
            for t in range(seq_len)
        ]
        return matmul(concat, self.w_o), head_weights


# ---------------------------------------------------------------------------
# Visual Diagnostics & Self-Tests
# ---------------------------------------------------------------------------

def _print_attention_matrix(tokens: Sequence[str], weights: Matrix, title: str) -> None:
    print(f"\n--- {title} ---")
    header = "        " + " ".join(f"{tok:>7}" for tok in tokens)
    print(header)
    for tok, row in zip(tokens, weights):
        cells = " ".join(f"{w:7.3f}" for w in row)
        print(f"{tok:>7} {cells}")


def _demo_and_verify() -> None:
    tokens = ["The", "cat", "sat", "quietly"]
    vocab: Dict[str, int] = {t: i for i, t in enumerate(tokens)}
    token_ids = [vocab[t] for t in tokens]

    d_model = 16
    num_heads = 4
    emb_table = EmbeddingTable(vocab_size=len(vocab), d_model=d_model, seed=42)
    x_emb = emb_table.forward(token_ids)

    # 1. Verify Sinusoidal PE shape & properties
    pe = sinusoidal_positional_encoding(seq_len=len(tokens), d_model=d_model)
    assert len(pe) == len(tokens) and len(pe[0]) == d_model
    # Position 0 has sin(0)=0, cos(0)=1 alternating
    assert abs(pe[0][0] - 0.0) < 1e-9 and abs(pe[0][1] - 1.0) < 1e-9

    # 2. Verify RoPE Relative-Position Invariance Theorem:
    #    dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m + delta), RoPE(k, n + delta))
    rng = random.Random(123)
    q_vec = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
    k_vec = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
    m, n, delta = 3, 9, 100
    dot_mn = dot(
        apply_rope([q_vec], position_offset=m)[0],
        apply_rope([k_vec], position_offset=n)[0],
    )
    dot_shifted = dot(
        apply_rope([q_vec], position_offset=m + delta)[0],
        apply_rope([k_vec], position_offset=n + delta)[0],
    )
    assert abs(dot_mn - dot_shifted) < 1e-9, (
        f"RoPE relative invariance violated: {dot_mn} != {dot_shifted}"
    )

    print("=" * 72)
    print("1. RoPE Relative-Position Invariance Check")
    print("=" * 72)
    print(f"dot(RoPE(q, {m}), RoPE(k, {n}))       = {dot_mn:.10f}")
    print(f"dot(RoPE(q, {m+delta}), RoPE(k, {n+delta})) = {dot_shifted:.10f}")
    print(f"Absolute difference                   = {abs(dot_mn - dot_shifted):.2e}")

    # 3. Demonstrate why 1/sqrt(d_k) scaling prevents softmax saturation
    print("\n" + "=" * 72)
    print("2. Why 1/sqrt(d_k) Scaling Prevents Softmax Gradient Vanishing")
    print("=" * 72)
    for d_k in (8, 64, 512):
        q_test = [rng.gauss(0.0, 1.0) for _ in range(d_k)]
        k_tests = [[rng.gauss(0.0, 1.0) for _ in range(d_k)] for _ in range(8)]
        raw_dots = [dot(q_test, k_row) for k_row in k_tests]
        unscaled_probs = softmax_row(raw_dots)
        scaled_probs = softmax_row([s / math.sqrt(d_k) for s in raw_dots])
        print(
            f"d_k={d_k:<3} | max_unscaled_p={max(unscaled_probs):.4f} (H={shannon_entropy(unscaled_probs):.3f}) "
            f"| max_scaled_p={max(scaled_probs):.4f} (H={shannon_entropy(scaled_probs):.3f})"
        )

    # 4. Run Multi-Head Attention (Causal vs Non-Causal)
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, use_rope=True)
    x_with_sin = add_matrices(x_emb, pe)
    out_causal, weights_causal = mha.forward(x_emb, causal=True)
    out_bidir, weights_bidir = mha.forward(x_with_sin, causal=False)

    assert len(out_causal) == len(tokens) and len(out_causal[0]) == d_model
    assert len(out_bidir) == len(tokens) and len(out_bidir[0]) == d_model

    # Verify strict causal masking (upper triangle == 0) & row stochasticity (sum == 1)
    for head_w in weights_causal:
        for i, row in enumerate(head_w):
            assert abs(sum(row) - 1.0) < 1e-6, "Attention row must sum to 1.0"
            for j in range(i + 1, len(row)):
                assert row[j] == 0.0, f"Future leak at ({i}, {j}): {row[j]}"

    print("\n" + "=" * 72)
    print("3. Attention Weight Matrices (Head 0)")
    print("=" * 72)
    _print_attention_matrix(tokens, weights_causal[0], "Causal Decoder Attention (GPT / LLaMA)")
    _print_attention_matrix(tokens, weights_bidir[0], "Bidirectional Encoder Attention (BERT)")

    # 5. Grouped-Query Attention (GQA) vs MHA KV-Cache Check
    gqa = GroupedQueryAttention(d_model=d_model, num_heads=4, num_kv_heads=2, use_rope=True)
    gqa_out, gqa_weights = gqa.forward(x_emb, causal=True)
    assert len(gqa_out) == len(tokens) and len(gqa_out[0]) == d_model
    # Verify Heads 0 and 1 share identical KV projections -> verify shapes & causality
    for head_w in gqa_weights:
        for i, row in enumerate(head_w):
            assert abs(sum(row) - 1.0) < 1e-6
            assert all(row[j] == 0.0 for j in range(i + 1, len(row)))

    mha_kv_params = 2 * d_model * d_model
    gqa_kv_params = 2 * d_model * gqa.kv_dim
    print("\n" + "=" * 72)
    print("4. MHA vs GQA KV Projection & Cache Reduction")
    print("=" * 72)
    print(f"MHA (4 Q, 4 KV heads): KV projection params = {mha_kv_params}, KV cache = 100%")
    print(
        f"GQA (4 Q, 2 KV heads): KV projection params = {gqa_kv_params}, "
        f"KV cache = {100 * gqa.num_kv_heads / gqa.num_heads:.0f}%"
    )
    print("\n[PASS] All Attention, Positional Encoding, RoPE, MHA & GQA self-tests passed!")


if __name__ == "__main__":
    _demo_and_verify()

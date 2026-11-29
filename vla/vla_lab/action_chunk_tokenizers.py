"""Action-chunk tokenizers in NumPy: a frequency tokenizer in the style of FAST and a B-spline tokenizer in the style of BEAST.

Plain words. `rt_action_tokens.py` turns ONE action into 7 integers. A robot that runs at 10 to 50 Hz needs a CHUNK
of actions, for example the next second. One token per value is long and repetitive, because neighbouring actions
are almost equal. Both tokenizers below first describe the whole chunk as a smooth curve, then store the curve:

  FAST style     cosine waves: discrete cosine transform (DCT) -> round -> flatten -> byte-pair merge (variable length)
  BEAST style    a few B-spline control points per dimension -> 256 bins (fixed length)

Sources:
  FAST: Pertsch et al. 2025, arXiv 2501.09747, Sec. V-B and Algorithm 1: quantile normalization to [-1, 1], DCT per
    dimension, round(scale * C), flatten with all low-frequency components first, byte-pair encoding (BPE).
    Defaults there: scale 10, BPE vocabulary 1024, 1-second chunks.
  FAST reference code (Apache-2.0): Hugging Face `physical-intelligence/fast`, processing_action_tokenizer.py
    lines 52-57 (encode) and 81-95 (decode). openpi loads it in third_party/openpi/src/openpi/models/tokenizer.py:61.
    `FastStyleTokenizer.coefficients` is tested to give the same integers as that code (vla/tests).
  BEAST: Zhou et al. 2025, arXiv 2506.06072, Sec. 3 (clamped uniform B-spline) and Sec. 4.1 (ridge regression for
    the control points, uniform quantization to [0, 255], flatten by basis function).
  Byte-pair merge: Gage 1994, "A new algorithm for data compression" (reference 27 of the FAST paper).
Ours: all code in this file, the BPE implementation, the bounds of the control points, the time grid u = t / (T - 1).
No code is copied from the sources.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dct, idct

# ---------------------------------------------------------------------------------------------------------------------
# Shared steps: normalize, cut into chunks, measure
# ---------------------------------------------------------------------------------------------------------------------


def quantile_bounds(actions: np.ndarray, q: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension q-th and (100 - q)-th percentile. FAST Sec. V-B uses the 1st and 99th."""
    a = np.asarray(actions, dtype=np.float64)
    low, high = np.percentile(a, q, axis=0), np.percentile(a, 100.0 - q, axis=0)
    return low, np.where(high > low, high, low + 1e-6)


def normalize(actions: np.ndarray, low: np.ndarray, high: np.ndarray, clip: bool = True) -> np.ndarray:
    """Map [low, high] to [-1, 1]. `clip=True` (ours) cuts the outliers so every tokenizer sees the same target."""
    x = 2.0 * (np.asarray(actions, dtype=np.float64) - low) / (high - low) - 1.0
    return np.clip(x, -1.0, 1.0) if clip else x


def denormalize(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) + 1.0) * 0.5 * (high - low) + low


def wrap_angle_positive(angle: np.ndarray) -> np.ndarray:
    """Map an angle to [0, 2*pi). An angle stored in [-pi, pi] jumps by 2*pi when it crosses pi; this removes the jump
    for a tool that points near pi (ours; the UTokyo xArm roll does that, see the lesson)."""
    return np.mod(np.asarray(angle, dtype=np.float64), 2.0 * np.pi)


def make_chunks(actions: np.ndarray, episodes: np.ndarray, horizon: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows of `horizon` steps that stay inside one episode. Returns (chunks [N, H, D], episode id of each chunk)."""
    chunks, owner = [], []
    for e in np.unique(episodes):
        a = actions[episodes == e]
        for start in range(0, len(a) - horizon + 1, stride):
            chunks.append(a[start:start + horizon])
            owner.append(e)
    return np.stack(chunks), np.asarray(owner)


def reconstruction_error(chunks: np.ndarray, recon: np.ndarray) -> dict:
    """Errors in normalized units (the full range of a dimension is 2)."""
    err = np.abs(np.asarray(recon) - np.asarray(chunks))
    return {"mae": float(err.mean()), "rmse": float(np.sqrt((err ** 2).mean())), "max": float(err.max())}


# ---------------------------------------------------------------------------------------------------------------------
# Baseline: one token per value (RT-1 / RT-2 / OpenVLA style), with optional subsampling in time
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class BinTokenizer:
    """`bins` uniform bins on [-1, 1] per value, nearest bin (ours: round, not floor as in RT-1).

    keep_every > 1 keeps every k-th step and the last step; decode fills the gaps by linear interpolation. The FAST
    paper sweeps the "subsampling frequency" of naive tokenization in the same way (Fig. 12).
    """

    bins: int = 256
    keep_every: int = 1

    def _kept(self, horizon: int) -> np.ndarray:
        idx = np.arange(0, horizon, self.keep_every)
        return idx if idx[-1] == horizon - 1 else np.append(idx, horizon - 1)

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(chunk, dtype=np.float64)[self._kept(len(chunk))], -1.0, 1.0)
        return np.rint((x + 1.0) * 0.5 * (self.bins - 1)).astype(np.int64).ravel()

    def decode(self, tokens: np.ndarray, horizon: int, dim: int) -> np.ndarray:
        kept = self._kept(horizon)
        values = np.asarray(tokens, dtype=np.float64).reshape(len(kept), dim) / (self.bins - 1) * 2.0 - 1.0
        steps = np.arange(horizon)
        return np.stack([np.interp(steps, kept, values[:, d]) for d in range(dim)], axis=1)

    @property
    def vocab_size(self) -> int:
        return self.bins


# ---------------------------------------------------------------------------------------------------------------------
# Byte-pair merge on integer sequences (the lossless part of FAST)
# ---------------------------------------------------------------------------------------------------------------------

_SEP = -1  # separator between sequences; never part of a pair


def _merge_pair(seq: np.ndarray, a: int, b: int, new: int) -> np.ndarray:
    """Replace every non-overlapping occurrence of the pair (a, b), scanned left to right, by `new`."""
    hit = np.nonzero((seq[:-1] == a) & (seq[1:] == b))[0]
    if hit.size == 0:
        return seq
    if a == b:
        # In a run a a a a a the pairs overlap. Keep hits at even offsets inside each run of consecutive hits.
        run_start = np.ones(hit.size, dtype=bool)
        run_start[1:] = np.diff(hit) != 1
        offset = np.arange(hit.size) - np.maximum.accumulate(np.where(run_start, np.arange(hit.size), 0))
        hit = hit[offset % 2 == 0]
    out = seq.copy()
    out[hit] = new
    return np.delete(out, hit + 1)


@dataclass
class BytePairEncoder:
    """Byte-pair encoding over integer symbols 0..alphabet-1. Token ids: 0..alphabet-1 are symbols, then one id per merge."""

    alphabet: int
    merges: list[tuple[int, int]] = field(default_factory=list)

    @classmethod
    def train(cls, sequences: list[np.ndarray], alphabet: int, vocab_size: int, min_frequency: int = 2) -> "BytePairEncoder":
        """Greedy training: merge the most frequent adjacent pair until the vocabulary is full.

        A tie goes to the pair with the smaller (left, right) ids, so training is deterministic (ours).
        min_frequency 2 is the value in the FAST reference code (processing_action_tokenizer.py:140).
        """
        if vocab_size < alphabet:
            raise ValueError(f"vocab_size {vocab_size} is smaller than the alphabet {alphabet}")
        enc = cls(alphabet=alphabet)
        seq = cls._join(sequences)
        for new in range(alphabet, vocab_size):
            left, right = seq[:-1], seq[1:]
            valid = (left != _SEP) & (right != _SEP)
            if not valid.any():
                break
            keys, counts = np.unique(left[valid].astype(np.int64) * vocab_size + right[valid], return_counts=True)
            best = int(np.argmax(counts))  # np.unique sorts the keys, argmax takes the first maximum
            if counts[best] < min_frequency:
                break
            a, b = divmod(int(keys[best]), vocab_size)
            enc.merges.append((a, b))
            seq = _merge_pair(seq, a, b, new)
        return enc

    @staticmethod
    def _join(sequences: list[np.ndarray]) -> np.ndarray:
        parts = []
        for s in sequences:
            parts += [np.asarray(s, dtype=np.int64), np.array([_SEP])]
        return np.concatenate(parts)

    @property
    def vocab_size(self) -> int:
        return self.alphabet + len(self.merges)

    def encode_many(self, sequences: list[np.ndarray]) -> list[np.ndarray]:
        """Apply the merges in the order of training to all sequences at once."""
        seq = self._join(sequences)
        if seq.size and (seq.max() >= self.alphabet or seq[seq != _SEP].min() < 0):
            raise ValueError("symbol outside the alphabet")
        for i, (a, b) in enumerate(self.merges):
            seq = _merge_pair(seq, a, b, self.alphabet + i)
        cuts = np.nonzero(seq == _SEP)[0]
        return [part[1:] if k else part for k, part in enumerate(np.split(seq, cuts)[:-1])]

    def encode(self, sequence: np.ndarray) -> np.ndarray:
        return self.encode_many([sequence])[0]

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        """Expand every token back to its symbols. Lossless."""
        table: list[list[int]] = [[s] for s in range(self.alphabet)]
        for a, b in self.merges:
            table.append(table[a] + table[b])
        out: list[int] = []
        for t in np.asarray(tokens, dtype=np.int64).tolist():
            if not 0 <= t < len(table):
                raise ValueError(f"token {t} is outside the vocabulary of {len(table)}")
            out += table[t]
        return np.asarray(out, dtype=np.int64)


# ---------------------------------------------------------------------------------------------------------------------
# FAST style: DCT -> round -> flatten (low frequencies first) -> byte-pair merge
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class FastStyleTokenizer:
    """Frequency-domain chunk tokenizer after FAST Algorithm 1. Token count varies from chunk to chunk."""

    scale: float = 10.0
    vocab_size: int = 1024
    min_symbol: int = 0          # smallest integer coefficient seen in training; coefficients are shifted by it
    bpe: BytePairEncoder | None = None

    def coefficients(self, chunk: np.ndarray) -> np.ndarray:
        """[H, D] chunk -> [H, D] integers. Row h holds frequency h of every dimension (FAST Sec. V-B)."""
        return np.rint(dct(np.asarray(chunk, dtype=np.float64), axis=0, norm="ortho") * self.scale).astype(np.int64)

    def from_coefficients(self, coeff: np.ndarray) -> np.ndarray:
        return idct(np.asarray(coeff, dtype=np.float64) / self.scale, axis=0, norm="ortho")

    @classmethod
    def fit(cls, chunks: np.ndarray, scale: float = 10.0, vocab_size: int = 1024) -> "FastStyleTokenizer":
        """Learn the byte-pair merges from training chunks [N, H, D]. The alphabet is the integer range seen there."""
        tok = cls(scale=scale, vocab_size=vocab_size)
        coeff = [tok.coefficients(c) for c in chunks]
        low, high = min(int(c.min()) for c in coeff), max(int(c.max()) for c in coeff)
        tok.min_symbol = low
        alphabet = high - low + 1
        tok.bpe = BytePairEncoder.train([c.ravel() - low for c in coeff], alphabet, max(vocab_size, alphabet))
        return tok

    def _symbols(self, chunk: np.ndarray) -> np.ndarray:
        """Row-major flatten of [frequency, dimension]: all dimensions of frequency 0, then of frequency 1, ..."""
        sym = self.coefficients(chunk).ravel() - self.min_symbol
        return np.clip(sym, 0, self.bpe.alphabet - 1)  # a coefficient outside the training range is clipped (lossy)

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        return self.bpe.encode(self._symbols(chunk))

    def encode_many(self, chunks: np.ndarray) -> list[np.ndarray]:
        return self.bpe.encode_many([self._symbols(c) for c in chunks])

    def decode(self, tokens: np.ndarray, horizon: int, dim: int) -> np.ndarray:
        sym = self.bpe.decode(tokens)
        if sym.size != horizon * dim:
            raise ValueError(f"tokens decode to {sym.size} coefficients, expected {horizon * dim}")
        return self.from_coefficients((sym + self.min_symbol).reshape(horizon, dim))


# ---------------------------------------------------------------------------------------------------------------------
# BEAST style: clamped uniform B-spline -> control points by ridge regression -> 256 bins
# ---------------------------------------------------------------------------------------------------------------------


def clamped_bspline_basis(n_basis: int, degree: int, n_steps: int) -> np.ndarray:
    """Basis matrix [n_steps, n_basis] of a clamped uniform B-spline, by the Cox-de Boor recursion.

    Knots (BEAST Sec. 3): the first and last knot repeat degree + 1 times, the inner knots are uniform, and the number
    of knot intervals is n_basis + degree. The curve starts at the first control point and ends at the last.
    Time grid (ours): u_t = t / (n_steps - 1), so step 0 is u = 0 and the last step is u = 1.
    """
    if not 0 <= degree < n_basis:
        raise ValueError("need 0 <= degree < n_basis")
    inner = np.linspace(0.0, 1.0, n_basis - degree + 1)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])
    u = np.linspace(0.0, 1.0, n_steps) if n_steps > 1 else np.zeros(1)
    # Degree 0: indicator of the knot interval [k_i, k_{i+1}). The point u = 1 belongs to the last non-empty interval.
    basis = np.zeros((n_steps, len(knots) - 1))
    for i in range(len(knots) - 1):
        basis[:, i] = (knots[i] <= u) & (u < knots[i + 1])
    basis[u >= 1.0, :] = 0.0
    basis[u >= 1.0, n_basis - 1] = 1.0
    for p in range(1, degree + 1):
        nxt = np.zeros((n_steps, len(knots) - 1 - p))
        for i in range(len(knots) - 1 - p):
            d1, d2 = knots[i + p] - knots[i], knots[i + p + 1] - knots[i + 1]
            if d1 > 0:
                nxt[:, i] += (u - knots[i]) / d1 * basis[:, i]
            if d2 > 0:
                nxt[:, i] += (knots[i + p + 1] - u) / d2 * basis[:, i + 1]
        basis = nxt
    return basis


@dataclass
class BSplineTokenizer:
    """Fixed-length chunk tokenizer after BEAST Sec. 4.1: n_basis control points per dimension, 256 bins each."""

    n_basis: int = 5
    degree: int = 3
    bins: int = 256
    ridge: float = 1e-6                 # lambda of the ridge regression (BEAST Sec. 4.1 names it, ours: the value)
    low: np.ndarray | None = None       # per-dimension bounds of the control points, set by `fit`
    high: np.ndarray | None = None

    def __post_init__(self):
        self.degree = min(self.degree, self.n_basis - 1)

    def control_points(self, chunk: np.ndarray) -> np.ndarray:
        """c = (Phi^T Phi + lambda I)^-1 Phi^T a for every dimension. Returns [n_basis, D]."""
        phi = clamped_bspline_basis(self.n_basis, self.degree, len(chunk))
        gram = phi.T @ phi + self.ridge * np.eye(self.n_basis)
        return np.linalg.solve(gram, phi.T @ np.asarray(chunk, dtype=np.float64))

    def from_control_points(self, points: np.ndarray, horizon: int) -> np.ndarray:
        return clamped_bspline_basis(self.n_basis, self.degree, horizon) @ points

    @classmethod
    def fit(cls, chunks: np.ndarray, n_basis: int = 5, degree: int = 3, bins: int = 256) -> "BSplineTokenizer":
        """No learning: only the range of the control points comes from the data (ours: min and max, at least [-1, 1])."""
        tok = cls(n_basis=n_basis, degree=degree, bins=bins)
        points = np.stack([tok.control_points(c) for c in chunks])
        tok.low = np.minimum(points.min(axis=(0, 1)), -1.0)
        tok.high = np.maximum(points.max(axis=(0, 1)), 1.0)
        return tok

    def encode(self, chunk: np.ndarray) -> np.ndarray:
        """n_basis * D tokens. Row-major over [basis function, dimension] (BEAST Sec. 4.1: interleave the dimensions)."""
        unit = (np.clip(self.control_points(chunk), self.low, self.high) - self.low) / (self.high - self.low)
        return np.rint(unit * (self.bins - 1)).astype(np.int64).ravel()

    def decode(self, tokens: np.ndarray, horizon: int, dim: int) -> np.ndarray:
        unit = np.asarray(tokens, dtype=np.float64).reshape(self.n_basis, dim) / (self.bins - 1)
        return self.from_control_points(unit * (self.high - self.low) + self.low, horizon)

    @property
    def vocab_size(self) -> int:
        return self.bins


def evaluate(tokenizer, chunks: np.ndarray) -> dict:
    """Tokens per chunk and reconstruction error of a tokenizer on chunks [N, H, D] (normalized units)."""
    horizon, dim = chunks.shape[1:]
    if hasattr(tokenizer, "encode_many"):
        tokens = tokenizer.encode_many(chunks)
    else:
        tokens = [tokenizer.encode(c) for c in chunks]
    recon = np.stack([tokenizer.decode(t, horizon, dim) for t in tokens])
    counts = np.array([len(t) for t in tokens])
    vocab = int(tokenizer.bpe.vocab_size) if isinstance(tokenizer, FastStyleTokenizer) else int(tokenizer.vocab_size)
    return {
        "tokens_mean": float(counts.mean()), "tokens_min": int(counts.min()), "tokens_max": int(counts.max()),
        "vocab": vocab, "bits_mean": float(counts.mean() * np.log2(vocab)),
        "compression_vs_one_token_per_value": float(horizon * dim / counts.mean()),
        **reconstruction_error(chunks, recon),
    }

"""Lossless bit-level codecs: fixed-length packing, adaptive Golomb-Rice, and Huffman."""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from ephem_comp.quantization.parameters import ParameterSpec


@dataclass(frozen=True)
class EncodedBitstream:
    """Bit-packed binary payload with exact valid bit count."""

    data: bytes
    n_bits: int


@dataclass(frozen=True)
class FixedLengthSpec:
    """Broadcast-safe per-parameter fixed-width unsigned field specification."""

    offsets: tuple[int, ...]
    bit_widths: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.offsets) != len(self.bit_widths):
            raise ValueError("offsets and bit_widths must have the same length.")
        if any(w < 0 for w in self.bit_widths):
            raise ValueError("All bit_widths must be >= 0.")

    @property
    def n_params(self) -> int:
        return len(self.bit_widths)

    @property
    def total_bits(self) -> int:
        return int(sum(self.bit_widths))


class _BitWriter:
    """MSB-first variable-width bitstream writer supporting arbitrary-precision ints."""

    def __init__(self) -> None:
        self._buf = 0
        self._nbits = 0
        self._out = bytearray()
        self.total_bits = 0

    def write_bits(self, value: int, width: int) -> None:
        if width < 0:
            raise ValueError(f"width must be >= 0, got {width}")
        if width == 0:
            if value != 0:
                raise ValueError("Nonzero value cannot be encoded in 0 bits.")
            return
        if value < 0 or value >= (1 << width):
            raise ValueError(f"Value {value} out of range for width {width}.")

        self._buf = (self._buf << width) | value
        self._nbits += width
        self.total_bits += width
        while self._nbits >= 8:
            shift = self._nbits - 8
            self._out.append((self._buf >> shift) & 0xFF)
            self._nbits = shift
            self._buf &= (1 << shift) - 1 if shift > 0 else 0

    def write_zeros_then_one(self, count_zeros: int) -> None:
        if count_zeros < 0:
            raise ValueError(f"count_zeros must be >= 0, got {count_zeros}")
        self.write_bits(1, count_zeros + 1)

    def finish(self) -> EncodedBitstream:
        if self._nbits > 0:
            self._out.append((self._buf << (8 - self._nbits)) & 0xFF)
            self._buf = 0
            self._nbits = 0
        return EncodedBitstream(data=bytes(self._out), n_bits=self.total_bits)


class _BitReader:
    """MSB-first variable-width bitstream reader."""

    def __init__(self, bitstream: EncodedBitstream) -> None:
        self._data = bitstream.data
        self._total_bits = bitstream.n_bits
        self._byte_idx = 0
        self._buf = 0
        self._nbits = 0
        self.bits_read = 0

    @property
    def bits_remaining(self) -> int:
        return self._total_bits - self.bits_read

    def read_bits(self, width: int) -> int:
        if width < 0:
            raise ValueError(f"width must be >= 0, got {width}")
        if width == 0:
            return 0
        if width > self.bits_remaining:
            raise ValueError(
                f"Attempted to read {width} bits with only {self.bits_remaining} remaining."
            )

        while self._nbits < width:
            self._buf = (self._buf << 8) | self._data[self._byte_idx]
            self._byte_idx += 1
            self._nbits += 8

        shift = self._nbits - width
        val = self._buf >> shift
        self._nbits = shift
        self._buf &= (1 << shift) - 1 if shift > 0 else 0
        self.bits_read += width
        return val

    def read_zeros_then_one(self) -> int:
        zeros = 0
        while self.read_bits(1) == 0:
            zeros += 1
        return zeros


def zigzag_encode(q: int) -> int:
    """Map signed integer ``q`` bijectively onto unsigned ``u >= 0``."""
    return (2 * q) if q >= 0 else (-2 * q - 1)


def zigzag_decode(u: int) -> int:
    """Inverse ZigZag map from unsigned ``u >= 0`` back to signed ``q``."""
    if u < 0:
        raise ValueError(f"ZigZag unsigned integer must be >= 0, got {u}")
    half = u >> 1
    return half if (u & 1) == 0 else -(half + 1)


def encode_fixed_length(values: Sequence[int], spec: FixedLengthSpec) -> EncodedBitstream:
    """Pack quantized integer values using fixed per-parameter bit widths."""
    if len(values) != spec.n_params:
        raise ValueError(f"Expected {spec.n_params} values, got {len(values)}")
    writer = _BitWriter()
    for val, offset, width in zip(values, spec.offsets, spec.bit_widths, strict=True):
        writer.write_bits(int(val) - offset, width)
    return writer.finish()


def decode_fixed_length(bitstream: EncodedBitstream, spec: FixedLengthSpec) -> list[int]:
    """Unpack fixed-width quantized integer values according to ``spec``."""
    reader = _BitReader(bitstream)
    out = [
        offset + reader.read_bits(width)
        for offset, width in zip(spec.offsets, spec.bit_widths, strict=True)
    ]
    return out


_RICE_GROUP_FAMILY = {
    "poly": 0,
    "cos": 1,
    "sin": 1,
    "phase": 2,
    "freq": 3,
    "cart_cheb": 4,
    "ig_oe": 5,
    "ig_cheb": 6,
    "ig_fourier": 7,
    "anom_carrier": 8,
}


def semantic_group_order(
    specs: Sequence[ParameterSpec],
    max_block_size: int = 16,
) -> tuple[list[int], list[int]]:
    """Return a deterministic permutation grouping parameters with similar scale together."""
    if max_block_size < 1:
        raise ValueError(f"max_block_size must be >= 1, got {max_block_size}")
    if not specs:
        return [], []

    buckets: dict[tuple[int, int], list[int]] = {}
    for pos, spec in enumerate(specs):
        fam = _RICE_GROUP_FAMILY[spec.group]
        # Separate axis/element scales only by degree for cart_cheb vs equinoctial groups.
        key = (fam, spec.order_idx)
        buckets.setdefault(key, []).append(pos)

    perm: list[int] = []
    group_sizes: list[int] = []
    for key in sorted(buckets):
        indices = buckets[key]
        for start in range(0, len(indices), max_block_size):
            chunk = indices[start : start + max_block_size]
            perm.extend(chunk)
            group_sizes.append(len(chunk))
    return perm, group_sizes


def _resolve_blocks(n_values: int, group_sizes: Sequence[int] | None, block_size: int) -> list[int]:
    if n_values == 0:
        return []
    if group_sizes is not None:
        sizes = [int(s) for s in group_sizes]
        if any(s <= 0 for s in sizes):
            raise ValueError("All group_sizes must be positive.")
        if sum(sizes) != n_values:
            raise ValueError(f"sum(group_sizes)={sum(sizes)} != n_values={n_values}")
        return sizes
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    sizes = [block_size] * (n_values // block_size)
    rem = n_values % block_size
    if rem:
        sizes.append(rem)
    return sizes


def _select_rice_param(block_u: list[int]) -> tuple[int, int, int]:
    """Select optimal Rice parameter ``k in 0..30`` or raw escape ``31`` minimizing bit cost."""
    max_u = max(block_u)
    w_raw = max_u.bit_length()
    if w_raw > 255:
        raise ValueError(f"Coefficient magnitude exceeds 255-bit Rice raw escape: {w_raw} bits")

    # Mode 31 = raw-escape: 5-bit mode (31) + 8-bit width + len(block) * width bits.
    best_k = 31
    best_bits = 5 + 8 + len(block_u) * w_raw

    for k in range(31):
        # Skip guaranteed suboptimal parameters with excessive unary quotients.
        if (max_u >> k) > best_bits:
            continue
        cost = 5 + sum((u >> k) + 1 + k for u in block_u)
        if cost < best_bits:
            best_bits = cost
            best_k = k
    return best_k, best_bits, w_raw


def _encode_rice_block(writer: _BitWriter, block_u: list[int]) -> None:
    best_k, _, w_raw = _select_rice_param(block_u)
    writer.write_bits(best_k, 5)
    if best_k == 31:
        writer.write_bits(w_raw, 8)
        for u in block_u:
            writer.write_bits(u, w_raw)
    else:
        mask = (1 << best_k) - 1
        for u in block_u:
            writer.write_zeros_then_one(u >> best_k)
            writer.write_bits(u & mask, best_k)


def _decode_rice_block(reader: _BitReader, length: int) -> list[int]:
    k = reader.read_bits(5)
    if k == 31:
        w_raw = reader.read_bits(8)
        return [reader.read_bits(w_raw) for _ in range(length)]
    return [(reader.read_zeros_then_one() << k) | reader.read_bits(k) for _ in range(length)]


def encode_golomb_rice(
    values: Sequence[int],
    group_sizes: Sequence[int] | None = None,
    block_size: int = 16,
) -> EncodedBitstream:
    """Encode signed integers with ZigZag + block-adaptive Golomb-Rice (with raw escape)."""
    blocks = _resolve_blocks(len(values), group_sizes, block_size)
    u_all = [zigzag_encode(int(v)) for v in values]

    writer = _BitWriter()
    cursor = 0
    for b_len in blocks:
        _encode_rice_block(writer, u_all[cursor : cursor + b_len])
        cursor += b_len
    return writer.finish()


def decode_golomb_rice(
    bitstream: EncodedBitstream,
    n_values: int,
    group_sizes: Sequence[int] | None = None,
    block_size: int = 16,
) -> list[int]:
    """Decode ZigZag + block-adaptive Golomb-Rice bitstream back to signed ints."""
    blocks = _resolve_blocks(n_values, group_sizes, block_size)
    reader = _BitReader(bitstream)
    out: list[int] = []
    for b_len in blocks:
        for u in _decode_rice_block(reader, b_len):
            out.append(zigzag_decode(u))
    return out


def encode_column_golomb_rice(seq: Sequence[Sequence[int]]) -> EncodedBitstream:
    """Encode an ``S x P`` sequence column-wise so each parameter learns its own Rice ``k``."""
    n_segments = len(seq)
    if n_segments == 0:
        return EncodedBitstream(data=b"", n_bits=0)
    n_params = len(seq[0])
    if any(len(row) != n_params for row in seq):
        raise ValueError("All rows in seq must have equal length.")
    if n_params == 0:
        return EncodedBitstream(data=b"", n_bits=0)

    writer = _BitWriter()
    for col in range(n_params):
        col_u = [zigzag_encode(int(seq[s][col])) for s in range(n_segments)]
        _encode_rice_block(writer, col_u)
    return writer.finish()


def decode_column_golomb_rice(
    bitstream: EncodedBitstream,
    n_segments: int,
    n_params: int,
) -> list[list[int]]:
    """Decode a column-wise Golomb-Rice bitstream back to an ``S x P`` signed integer list."""
    if n_segments < 0 or n_params < 0:
        raise ValueError("n_segments and n_params must be >= 0.")
    if n_segments == 0 or n_params == 0:
        return [[] for _ in range(n_segments)]

    reader = _BitReader(bitstream)
    rows = [[0] * n_params for _ in range(n_segments)]
    for col in range(n_params):
        for s_idx, u in enumerate(_decode_rice_block(reader, n_segments)):
            rows[s_idx][col] = zigzag_decode(u)
    return rows


def _category_and_suffix(u: int) -> tuple[int, int, int]:
    """Split unsigned integer ``u >= 0`` into ``(category, suffix, suffix_len)``."""
    cat = u.bit_length()
    if cat <= 1:
        return cat, 0, 0
    suffix_len = cat - 1
    suffix = u - (1 << suffix_len)
    return cat, suffix, suffix_len


def _reconstruct_from_category(cat: int, suffix: int) -> int:
    if cat <= 1:
        return cat
    return (1 << (cat - 1)) | suffix


def build_canonical_huffman(
    symbol_counts: dict[int, int],
) -> tuple[dict[int, int], dict[int, tuple[int, int]]]:
    """Construct canonical Huffman bit lengths and ``(code, length)`` table."""
    active = {sym: cnt for sym, cnt in symbol_counts.items() if cnt > 0}
    if not active:
        return {}, {}
    if len(active) == 1:
        sym = next(iter(active))
        return {sym: 1}, {sym: (0, 1)}

    heap: list[tuple[int, int, int, object]] = []
    uid = 0
    for sym in sorted(active):
        heapq.heappush(heap, (active[sym], sym, uid, sym))
        uid += 1

    while len(heap) > 1:
        c1, m1, _, left = heapq.heappop(heap)
        c2, m2, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (c1 + c2, min(m1, m2), uid, (left, right)))
        uid += 1

    bit_lengths: dict[int, int] = {}

    def _walk(node: object, depth: int) -> None:
        if isinstance(node, int):
            bit_lengths[node] = depth
        else:
            left_n, right_n = node  # type: ignore[misc]
            _walk(left_n, depth + 1)
            _walk(right_n, depth + 1)

    _walk(heap[0][3], 0)
    if max(bit_lengths.values()) > 31:
        raise ValueError("Huffman code length exceeded 31-bit header limit.")

    code_table = _canonical_codes_from_lengths(bit_lengths)
    return bit_lengths, code_table


def _canonical_codes_from_lengths(bit_lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    ordered = sorted((length, sym) for sym, length in bit_lengths.items() if length > 0)
    code_table: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for length, sym in ordered:
        code <<= length - prev_len
        code_table[sym] = (code, length)
        code += 1
        prev_len = length
    return code_table


class _CanonicalHuffmanDecoder:
    """Fast canonical Huffman table lookup matching ``_canonical_codes_from_lengths``."""

    def __init__(self, bit_lengths: dict[int, int]) -> None:
        active = [(length, sym) for sym, length in bit_lengths.items() if length > 0]
        if not active:
            self.max_len = 0
            self.len_counts: list[int] = []
            self.sorted_syms: list[int] = []
            return
        active.sort()
        self.max_len = active[-1][0]
        self.len_counts = [0] * (self.max_len + 1)
        for length, _ in active:
            self.len_counts[length] += 1
        self.sorted_syms = [sym for _, sym in active]

    def decode_symbol(self, reader: _BitReader) -> int:
        code = 0
        first = 0
        idx = 0
        for length in range(1, self.max_len + 1):
            code = (code << 1) | reader.read_bits(1)
            count = self.len_counts[length]
            if code - count < first:
                return self.sorted_syms[idx + (code - first)]
            idx += count
            first = (first + count) << 1
        raise ValueError("Invalid canonical Huffman code encountered in bitstream.")


def _write_huffman_header(writer: _BitWriter, bit_lengths: dict[int, int]) -> None:
    max_sym = max(bit_lengths)
    if max_sym > 255:
        raise ValueError(f"Huffman category {max_sym} exceeds 8-bit header limit.")
    writer.write_bits(max_sym, 8)
    for sym in range(max_sym + 1):
        writer.write_bits(bit_lengths.get(sym, 0), 5)


def _read_huffman_header(reader: _BitReader) -> dict[int, int]:
    max_sym = reader.read_bits(8)
    bit_lengths: dict[int, int] = {}
    for sym in range(max_sym + 1):
        length = reader.read_bits(5)
        if length > 0:
            bit_lengths[sym] = length
    return bit_lengths


def _write_huffman_payload(
    writer: _BitWriter,
    values: Sequence[int],
    code_table: dict[int, tuple[int, int]],
) -> None:
    for q in values:
        u = zigzag_encode(int(q))
        cat, suffix, s_len = _category_and_suffix(u)
        code, c_len = code_table[cat]
        writer.write_bits(code, c_len)
        writer.write_bits(suffix, s_len)


def _read_huffman_payload(
    reader: _BitReader,
    n_values: int,
    decoder: _CanonicalHuffmanDecoder,
) -> list[int]:
    out: list[int] = []
    for _ in range(n_values):
        cat = decoder.decode_symbol(reader)
        suffix_len = max(cat - 1, 0)
        suffix = reader.read_bits(suffix_len)
        u = _reconstruct_from_category(cat, suffix)
        out.append(zigzag_decode(u))
    return out


def encode_canonical_huffman(
    values: Sequence[int],
    *,
    fixed_lengths: dict[int, int] | None = None,
) -> EncodedBitstream:
    """Encode signed integers with ZigZag + canonical Huffman over magnitude categories."""
    if len(values) == 0:
        return EncodedBitstream(data=b"", n_bits=0)

    writer = _BitWriter()
    if fixed_lengths is None:
        cats = [zigzag_encode(int(q)).bit_length() for q in values]
        bit_lengths, code_table = build_canonical_huffman(dict(Counter(cats)))
        _write_huffman_header(writer, bit_lengths)
    else:
        code_table = _canonical_codes_from_lengths(fixed_lengths)

    _write_huffman_payload(writer, values, code_table)
    return writer.finish()


def decode_canonical_huffman(
    bitstream: EncodedBitstream,
    n_values: int,
    *,
    fixed_lengths: dict[int, int] | None = None,
) -> list[int]:
    """Decode canonical Huffman ``(category, suffix)`` bitstream back to signed ints."""
    if n_values == 0:
        return []
    reader = _BitReader(bitstream)
    bit_lengths = _read_huffman_header(reader) if fixed_lengths is None else fixed_lengths
    decoder = _CanonicalHuffmanDecoder(bit_lengths)
    return _read_huffman_payload(reader, n_values, decoder)


def encode_canonical_huffman_sequence(seq: Sequence[Sequence[int]]) -> EncodedBitstream:
    """Encode a sequence of integer vectors using ONE shared canonical Huffman codebook."""
    total_vals = sum(len(seg) for seg in seq)
    if total_vals == 0:
        return EncodedBitstream(data=b"", n_bits=0)

    counts = Counter(zigzag_encode(int(q)).bit_length() for seg in seq for q in seg)
    bit_lengths, code_table = build_canonical_huffman(dict(counts))

    writer = _BitWriter()
    _write_huffman_header(writer, bit_lengths)
    for seg in seq:
        _write_huffman_payload(writer, seg, code_table)
    return writer.finish()


def decode_canonical_huffman_sequence(
    bitstream: EncodedBitstream,
    seq_lengths: Sequence[int],
) -> list[list[int]]:
    """Decode a multi-vector shared-codebook Huffman bitstream."""
    if sum(seq_lengths) == 0:
        return [[] for _ in seq_lengths]
    reader = _BitReader(bitstream)
    bit_lengths = _read_huffman_header(reader)
    decoder = _CanonicalHuffmanDecoder(bit_lengths)
    return [_read_huffman_payload(reader, int(n), decoder) for n in seq_lengths]


def category_suffix_entropy_bits(values: Sequence[int]) -> float:
    """Compute exact Shannon entropy bound of ZigZag ``(category, suffix)`` representation."""
    n = len(values)
    if n == 0:
        return 0.0

    cats = [zigzag_encode(int(q)).bit_length() for q in values]
    counts = Counter(cats)
    entropy_cat = 0.0
    for cnt in counts.values():
        p = cnt / n
        entropy_cat -= p * math.log2(p)
    suffix_bits = sum(max(cat - 1, 0) for cat in cats)
    return float(n * entropy_cat + suffix_bits)

"""Lossless inter-segment linear and phase-coherent prediction codecs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from ephem_comp.quantization.coding import (
    EncodedBitstream,
    _BitReader,
    _BitWriter,
    _decode_rice_block,
    _encode_rice_block,
    _select_rice_param,
    decode_canonical_huffman_sequence,
    decode_column_golomb_rice,
    decode_golomb_rice,
    encode_canonical_huffman_sequence,
    encode_column_golomb_rice,
    encode_golomb_rice,
    semantic_group_order,
    zigzag_decode,
    zigzag_encode,
)
from ephem_comp.quantization.parameters import ParameterSpec

PredictionMode = Literal["none", "delta1", "delta2", "phase_rot1", "phase_rot2"]
ResidualCoder = Literal["rice", "rice_semantic", "huffman", "column_rice"]
_TWO_PI = 2.0 * math.pi


def _build_prediction_topology(
    specs: Sequence[ParameterSpec],
    resolutions_k: np.ndarray,
    delta_t_s: float,
) -> tuple[
    list[tuple[int, int, float, float, float, float, float, float]],
    set[int],
    tuple[int, int] | None,
]:
    """Precompute trigonometric factors and scale ratios for phase-coherent prediction."""
    cos_sin_pairs: list[tuple[int, int, float, float, float, float, float, float]] = []
    paired_indices: set[int] = set()
    lam0_idx: int | None = None
    lam1_idx: int | None = None

    for spec in specs:
        if spec.group == "cos" and spec.pair_index is not None:
            ic = spec.index
            is_ = spec.pair_index
            theta = spec.omega_rad_s * delta_t_s
            ct1 = math.cos(theta)
            st1 = math.sin(theta)
            ct2 = math.cos(2.0 * theta)
            st2 = math.sin(2.0 * theta)
            dk = int(resolutions_k[ic]) - int(resolutions_k[is_])
            s_cs = math.ldexp(1.0, dk)
            s_sc = math.ldexp(1.0, -dk)
            cos_sin_pairs.append((ic, is_, ct1, st1, ct2, st2, s_cs, s_sc))
            paired_indices.add(ic)
            paired_indices.add(is_)
        elif spec.element_idx == 5 and spec.group == "poly" and spec.order_idx == 0:
            lam0_idx = spec.index
        elif spec.element_idx == 5 and spec.group == "poly" and spec.order_idx == 1:
            lam1_idx = spec.index

    lam_pair = (lam0_idx, lam1_idx) if (lam0_idx is not None and lam1_idx is not None) else None
    return cos_sin_pairs, paired_indices, lam_pair


def _predict_next_segment(
    prev1: Sequence[int],
    prev2: Sequence[int] | None,
    mode: PredictionMode,
    cos_sin_pairs: Sequence[tuple[int, int, float, float, float, float, float, float]],
    paired_indices: set[int],
    lam_pair: tuple[int, int] | None,
    resolutions_k: np.ndarray | None,
) -> list[int]:
    """Compute exact integer prediction vector (used identically by encoder & decoder)."""
    n = len(prev1)
    use_order2 = mode in ("delta2", "phase_rot2") and prev2 is not None

    if mode in ("delta1", "delta2"):
        if use_order2:
            assert prev2 is not None
            return [2 * int(prev1[i]) - int(prev2[i]) for i in range(n)]
        return [int(prev1[i]) for i in range(n)]

    # Phase-coherent rotation for (cos, sin) pairs + wrapped lam_0 secular step.
    assert resolutions_k is not None
    pred = [0] * n
    skip = set(paired_indices)
    if lam_pair is not None:
        skip.add(lam_pair[0])

    for i in range(n):
        if i in skip:
            continue
        if use_order2:
            assert prev2 is not None
            pred[i] = 2 * int(prev1[i]) - int(prev2[i])
        else:
            pred[i] = int(prev1[i])

    for ic, is_, ct1, st1, ct2, st2, s_cs, s_sc in cos_sin_pairs:
        c1 = float(prev1[ic])
        s1 = float(prev1[is_])
        v1_c = c1 * ct1 + s1 * s_cs * st1
        v1_s = -c1 * s_sc * st1 + s1 * ct1
        if use_order2:
            assert prev2 is not None
            c2 = float(prev2[ic])
            s2 = float(prev2[is_])
            v2_c = c2 * ct2 + s2 * s_cs * st2
            v2_s = -c2 * s_sc * st2 + s2 * ct2
            pred[ic] = int(round(2.0 * v1_c - v2_c))
            pred[is_] = int(round(2.0 * v1_s - v2_s))
        else:
            pred[ic] = int(round(v1_c))
            pred[is_] = int(round(v1_s))

    if lam_pair is not None:
        i0, i1 = lam_pair
        k0 = int(resolutions_k[i0])
        k1 = int(resolutions_k[i1])
        lam0_prev = math.ldexp(float(prev1[i0]), -k0)
        lam1_prev = math.ldexp(float(prev1[i1]), -k1)
        # x_{s-1}(t_{mid, s}) = +2.0 when consecutive equal-span segments abut.
        lam0_pred = (lam0_prev + 2.0 * lam1_prev) % _TWO_PI
        pred[i0] = int(round(math.ldexp(lam0_pred, k0)))

    return pred


def _validate_prediction_args(
    mode: PredictionMode,
    specs: Sequence[ParameterSpec] | None,
    resolutions_k: np.ndarray | None,
    delta_t_s: float,
) -> tuple[
    list[tuple[int, int, float, float, float, float, float, float]],
    set[int],
    tuple[int, int] | None,
    np.ndarray | None,
]:
    if mode not in ("none", "delta1", "delta2", "phase_rot1", "phase_rot2"):
        raise ValueError(f"Unsupported prediction mode: {mode!r}")
    if mode in ("phase_rot1", "phase_rot2"):
        if specs is None or resolutions_k is None:
            raise ValueError(f"mode={mode!r} requires specs and resolutions_k.")
        if delta_t_s <= 0.0:
            raise ValueError(f"mode={mode!r} requires positive delta_t_s, got {delta_t_s}")
        k_arr = np.asarray(resolutions_k, dtype=np.int64)
        pairs, paired, lam_pair = _build_prediction_topology(specs, k_arr, float(delta_t_s))
        return pairs, paired, lam_pair, k_arr
    return [], set(), None, None


def predict_intersegment_residuals(
    q_seq: Sequence[Sequence[int]],
    mode: PredictionMode,
    *,
    specs: Sequence[ParameterSpec] | None = None,
    resolutions_k: np.ndarray | None = None,
    delta_t_s: float = 0.0,
) -> list[list[int]]:
    """Transform aligned quantized segment sequence into integer prediction residuals."""
    if len(q_seq) == 0:
        return []
    n_params = len(q_seq[0])
    if any(len(seg) != n_params for seg in q_seq):
        raise ValueError("All segments in q_seq must have equal parameter length.")

    pairs, paired, lam_pair, k_arr = _validate_prediction_args(
        mode, specs, resolutions_k, delta_t_s
    )
    if mode == "none":
        return [[int(v) for v in seg] for seg in q_seq]

    residuals: list[list[int]] = [[int(v) for v in q_seq[0]]]
    for s_idx in range(1, len(q_seq)):
        prev1 = q_seq[s_idx - 1]
        prev2 = q_seq[s_idx - 2] if s_idx >= 2 else None
        pred = _predict_next_segment(prev1, prev2, mode, pairs, paired, lam_pair, k_arr)
        curr = q_seq[s_idx]
        residuals.append([int(curr[i]) - pred[i] for i in range(n_params)])
    return residuals


def reconstruct_intersegment_sequence(
    residuals: Sequence[Sequence[int]],
    mode: PredictionMode,
    *,
    specs: Sequence[ParameterSpec] | None = None,
    resolutions_k: np.ndarray | None = None,
    delta_t_s: float = 0.0,
) -> list[list[int]]:
    """Losslessly invert ``predict_intersegment_residuals`` back to quantized integers."""
    if len(residuals) == 0:
        return []
    n_params = len(residuals[0])
    if any(len(seg) != n_params for seg in residuals):
        raise ValueError("All residual vectors must have equal parameter length.")

    pairs, paired, lam_pair, k_arr = _validate_prediction_args(
        mode, specs, resolutions_k, delta_t_s
    )
    if mode == "none":
        return [[int(v) for v in seg] for seg in residuals]

    reconstructed: list[list[int]] = [[int(v) for v in residuals[0]]]
    for s_idx in range(1, len(residuals)):
        prev1 = reconstructed[s_idx - 1]
        prev2 = reconstructed[s_idx - 2] if s_idx >= 2 else None
        pred = _predict_next_segment(prev1, prev2, mode, pairs, paired, lam_pair, k_arr)
        res_s = residuals[s_idx]
        reconstructed.append([int(res_s[i]) + pred[i] for i in range(n_params)])
    return reconstructed


def _write_anchor_blocks(
    writer: _BitWriter,
    seg0: Sequence[int],
    specs: Sequence[ParameterSpec] | None,
    block_size: int,
) -> None:
    """Write anchor segment ``s=0`` into ``writer`` using semantic-grouped or fixed Rice blocks."""
    n_params = len(seg0)
    if specs is not None:
        perm, seg_groups = semantic_group_order(specs, max_block_size=block_size)
        ordered_u = [zigzag_encode(int(seg0[idx])) for idx in perm]
    else:
        seg_groups = [min(block_size, n_params - i) for i in range(0, n_params, block_size)]
        ordered_u = [zigzag_encode(int(v)) for v in seg0]

    cursor = 0
    for g_len in seg_groups:
        _encode_rice_block(writer, ordered_u[cursor : cursor + g_len])
        cursor += g_len


def _read_anchor_blocks(
    reader: _BitReader,
    n_params: int,
    specs: Sequence[ParameterSpec] | None,
    block_size: int,
) -> list[int]:
    """Decode anchor segment ``s=0`` written by ``_write_anchor_blocks``."""
    if specs is not None:
        perm, seg_groups = semantic_group_order(specs, max_block_size=block_size)
    else:
        perm = list(range(n_params))
        seg_groups = [min(block_size, n_params - i) for i in range(0, n_params, block_size)]

    ordered_q: list[int] = []
    for g_len in seg_groups:
        for u in _decode_rice_block(reader, g_len):
            ordered_q.append(zigzag_decode(u))

    if specs is None:
        return ordered_q

    restored = [0] * n_params
    for pos, orig_idx in enumerate(perm):
        restored[orig_idx] = ordered_q[pos]
    return restored


def encode_segment_sequence(
    q_seq: Sequence[Sequence[int]],
    mode: PredictionMode,
    coder: ResidualCoder = "huffman",
    *,
    specs: Sequence[ParameterSpec] | None = None,
    resolutions_k: np.ndarray | None = None,
    delta_t_s: float = 0.0,
    block_size: int = 16,
) -> EncodedBitstream:
    """Losslessly encode a sequence of aligned quantized segments into one bitstream."""
    residuals = predict_intersegment_residuals(
        q_seq,
        mode,
        specs=specs,
        resolutions_k=resolutions_k,
        delta_t_s=delta_t_s,
    )
    n_segments = len(residuals)
    if n_segments == 0 or len(residuals[0]) == 0:
        return EncodedBitstream(data=b"", n_bits=0)

    if coder == "huffman":
        return encode_canonical_huffman_sequence(residuals)

    n_params = len(residuals[0])
    if coder == "rice":
        seg_blocks = [min(block_size, n_params - i) for i in range(0, n_params, block_size)]
        flat = [val for seg in residuals for val in seg]
        return encode_golomb_rice(flat, group_sizes=seg_blocks * n_segments)

    if coder == "rice_semantic":
        if specs is None:
            raise ValueError("coder='rice_semantic' requires specs.")
        perm, seg_groups = semantic_group_order(specs, max_block_size=block_size)
        flat = [seg[idx] for seg in residuals for idx in perm]
        return encode_golomb_rice(flat, group_sizes=seg_groups * n_segments)

    if coder == "column_rice":
        if mode == "none":
            return encode_column_golomb_rice(residuals)
        writer = _BitWriter()
        _write_anchor_blocks(writer, residuals[0], specs, block_size)
        if n_segments > 1:
            for col in range(n_params):
                col_u = [zigzag_encode(residuals[s][col]) for s in range(1, n_segments)]
                _encode_rice_block(writer, col_u)
        return writer.finish()

    raise ValueError(f"Unsupported residual coder: {coder!r}")


def decode_segment_sequence(
    bitstream: EncodedBitstream,
    n_segments: int,
    n_params: int,
    mode: PredictionMode,
    coder: ResidualCoder = "huffman",
    *,
    specs: Sequence[ParameterSpec] | None = None,
    resolutions_k: np.ndarray | None = None,
    delta_t_s: float = 0.0,
    block_size: int = 16,
) -> list[list[int]]:
    """Decode a multi-segment bitstream back to the original quantized integers."""
    if n_segments == 0 or n_params == 0:
        return [[] for _ in range(n_segments)]

    if coder == "huffman":
        residuals = decode_canonical_huffman_sequence(bitstream, [n_params] * n_segments)
    elif coder == "rice":
        seg_blocks = [min(block_size, n_params - i) for i in range(0, n_params, block_size)]
        flat = decode_golomb_rice(
            bitstream, n_values=n_segments * n_params, group_sizes=seg_blocks * n_segments
        )
        residuals = [
            flat[s * n_params : (s + 1) * n_params] for s in range(n_segments)
        ]
    elif coder == "rice_semantic":
        if specs is None:
            raise ValueError("coder='rice_semantic' requires specs.")
        perm, seg_groups = semantic_group_order(specs, max_block_size=block_size)
        flat = decode_golomb_rice(
            bitstream,
            n_values=n_segments * n_params,
            group_sizes=seg_groups * n_segments,
        )
        residuals = []
        for s in range(n_segments):
            chunk = flat[s * n_params : (s + 1) * n_params]
            restored = [0] * n_params
            for pos, orig_idx in enumerate(perm):
                restored[orig_idx] = chunk[pos]
            residuals.append(restored)
    elif coder == "column_rice":
        if mode == "none":
            residuals = decode_column_golomb_rice(bitstream, n_segments, n_params)
        else:
            reader = _BitReader(bitstream)
            seg0 = _read_anchor_blocks(reader, n_params, specs, block_size)
            residuals = [seg0] + [[0] * n_params for _ in range(n_segments - 1)]
            if n_segments > 1:
                for col in range(n_params):
                    for s_offset, u in enumerate(_decode_rice_block(reader, n_segments - 1)):
                        residuals[1 + s_offset][col] = zigzag_decode(u)
    else:
        raise ValueError(f"Unsupported residual coder: {coder!r}")

    return reconstruct_intersegment_sequence(
        residuals,
        mode,
        specs=specs,
        resolutions_k=resolutions_k,
        delta_t_s=delta_t_s,
    )


def encode_adaptive_segment_sequence(
    q_seq: Sequence[Sequence[int]],
    *,
    specs: Sequence[ParameterSpec] | None = None,
    resolutions_k: np.ndarray | None = None,
    delta_t_s: float = 0.0,
    allowed_modes: Sequence[PredictionMode] = ("none", "delta1", "phase_rot1", "phase_rot2"),
    block_size: int = 16,
) -> tuple[EncodedBitstream, dict[str, int]]:
    """Encode an ``S x P`` sequence selecting the bit-optimal predictor per parameter."""
    if not allowed_modes:
        raise ValueError("allowed_modes must be non-empty.")
    n_segments = len(q_seq)
    if n_segments == 0 or len(q_seq[0]) == 0:
        return EncodedBitstream(data=b"", n_bits=0), {}
    n_params = len(q_seq[0])
    if any(len(seg) != n_params for seg in q_seq):
        raise ValueError("All segments in q_seq must have equal parameter length.")

    writer = _BitWriter()
    if n_segments == 1:
        _write_anchor_blocks(writer, q_seq[0], specs, block_size)
        return writer.finish(), {str(allowed_modes[0]): n_params}

    cand_res: dict[PredictionMode, list[list[int]]] = {
        mode: predict_intersegment_residuals(
            q_seq,
            mode,
            specs=specs,
            resolutions_k=resolutions_k,
            delta_t_s=delta_t_s,
        )
        for mode in allowed_modes
    }

    mode_bits = max((len(allowed_modes) - 1).bit_length(), 1)
    chosen_ids: list[int] = []
    chosen_cols_u: list[list[int]] = []
    mode_counts: dict[str, int] = {str(m): 0 for m in allowed_modes}

    for col in range(n_params):
        best_id = 0
        best_cost = math.inf
        best_col_u: list[int] = []
        for m_id, mode in enumerate(allowed_modes):
            col_u = [zigzag_encode(cand_res[mode][s][col]) for s in range(1, n_segments)]
            _, bit_cost, _ = _select_rice_param(col_u)
            if bit_cost < best_cost:
                best_cost = bit_cost
                best_id = m_id
                best_col_u = col_u
        chosen_ids.append(best_id)
        chosen_cols_u.append(best_col_u)
        mode_counts[str(allowed_modes[best_id])] += 1

    for m_id in chosen_ids:
        writer.write_bits(m_id, mode_bits)
    _write_anchor_blocks(writer, q_seq[0], specs, block_size)
    for col_u in chosen_cols_u:
        _encode_rice_block(writer, col_u)

    return writer.finish(), mode_counts


def decode_adaptive_segment_sequence(
    bitstream: EncodedBitstream,
    n_segments: int,
    n_params: int,
    *,
    specs: Sequence[ParameterSpec] | None = None,
    resolutions_k: np.ndarray | None = None,
    delta_t_s: float = 0.0,
    allowed_modes: Sequence[PredictionMode] = ("none", "delta1", "phase_rot1", "phase_rot2"),
    block_size: int = 16,
) -> list[list[int]]:
    """Losslessly decode an adaptive per-parameter multi-segment bitstream."""
    if not allowed_modes:
        raise ValueError("allowed_modes must be non-empty.")
    if n_segments == 0 or n_params == 0:
        return [[] for _ in range(n_segments)]

    reader = _BitReader(bitstream)
    if n_segments == 1:
        return [_read_anchor_blocks(reader, n_params, specs, block_size)]

    mode_bits = max((len(allowed_modes) - 1).bit_length(), 1)
    mode_ids = [reader.read_bits(mode_bits) for _ in range(n_params)]
    if any(m_id >= len(allowed_modes) for m_id in mode_ids):
        raise ValueError("Decoded invalid mode ID from adaptive bitstream.")

    seg0 = _read_anchor_blocks(reader, n_params, specs, block_size)
    tail_res = [[0] * n_params for _ in range(n_segments - 1)]
    for col in range(n_params):
        for s_offset, u in enumerate(_decode_rice_block(reader, n_segments - 1)):
            tail_res[s_offset][col] = zigzag_decode(u)

    active_modes = {allowed_modes[m_id] for m_id in mode_ids if allowed_modes[m_id] != "none"}
    mode_args = {
        mode: _validate_prediction_args(mode, specs, resolutions_k, delta_t_s)
        for mode in active_modes
    }

    reconstructed: list[list[int]] = [seg0]
    for s_idx in range(1, n_segments):
        prev1 = reconstructed[s_idx - 1]
        prev2 = reconstructed[s_idx - 2] if s_idx >= 2 else None
        pred_by_mode: dict[PredictionMode, list[int]] = {}
        for mode, (pairs, paired, lam_pair, k_arr) in mode_args.items():
            pred_by_mode[mode] = _predict_next_segment(
                prev1, prev2, mode, pairs, paired, lam_pair, k_arr
            )

        res_row = tail_res[s_idx - 1]
        row = [0] * n_params
        for col, m_id in enumerate(mode_ids):
            mode = allowed_modes[m_id]
            row[col] = res_row[col] if mode == "none" else res_row[col] + pred_by_mode[mode][col]
        reconstructed.append(row)

    return reconstructed

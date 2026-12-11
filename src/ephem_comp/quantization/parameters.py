"""Canonical parameter packing and unpacking for ephemeris models."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal, overload

import numpy as np

from ephem_comp.basis.modulated import ModulatedFourierSeries, PoissonSeries
from ephem_comp.elements.equinoctial import ELEMENT_NAMES
from ephem_comp.fitting.anomaly_modulated import (
    AnomalyModulatedElementSeries,
    AnomalyModulatedEphemerisModel,
    EccentricCarrier,
)
from ephem_comp.fitting.baselines import (
    EquinoctialEphemerisModel,
    PiecewiseCartesianChebyshevModel,
)
from ephem_comp.fitting.iiyama_gao import IiyamaGaoEphemerisModel

ParameterGroup = Literal[
    "poly",
    "cos",
    "sin",
    "phase",
    "freq",
    "cart_cheb",
    "ig_oe",
    "ig_cheb",
    "ig_fourier",
    "anom_carrier",
]
EphemerisModel = (
    EquinoctialEphemerisModel
    | PiecewiseCartesianChebyshevModel
    | IiyamaGaoEphemerisModel
    | AnomalyModulatedEphemerisModel
)
_TWO_PI = 2.0 * np.pi
_IG_OE_METADATA: tuple[tuple[str, bool, float | None], ...] = (
    ("a", False, None),
    ("e", True, 1.0),
    ("i", True, math.pi),
    ("lam", True, 2.0 * math.pi),
    ("w", True, 2.0 * math.pi),
    ("M", True, 2.0 * math.pi),
)
_ANOM_CARRIER_META: tuple[tuple[str, str, bool, float | None], ...] = (
    ("e_bar", "e_bar", True, 1.0),
    ("pomega_bar", "pomega_bar_rad", True, 2.0 * math.pi),
    ("lam0_bar", "lam0_bar_rad", True, 2.0 * math.pi),
    ("n_bar", "n_bar_rad_s", False, None),
)


@dataclass(frozen=True)
class ParameterSpec:
    """Metadata describing a single scalar parameter within an ephemeris model."""

    index: int
    name: str
    group: ParameterGroup
    element_idx: int
    term_idx: int
    order_idx: int
    segment_idx: int
    is_bounded: bool
    is_nonnegative: bool
    omega_rad_s: float = 0.0
    pair_index: int | None = None
    physical_range: float | None = None


def canonicalize_equinoctial_model(
    model: EquinoctialEphemerisModel,
) -> EquinoctialEphemerisModel:
    """Wrap the constant mean-longitude offset ``lam_poly_0`` into ``[0, 2*pi)``.

    Preserves ``evaluate_cartesian`` to machine precision because equinoctial-to-Cartesian
    conversion reduces ``lam`` modulo ``2*pi``.
    """
    lam_model = model.element_models[5]
    if lam_model.poly_order < 0 or len(lam_model.poly_coeffs) == 0:
        return model

    wrapped_poly = lam_model.poly_coeffs.copy()
    wrapped_poly[0] = float(np.mod(wrapped_poly[0], _TWO_PI))
    new_lam_model = replace(lam_model, poly_coeffs=wrapped_poly)
    new_models = list(model.element_models)
    new_models[5] = new_lam_model
    return replace(model, element_models=tuple(new_models))


def flatten_model(
    model: EphemerisModel,
    include_frequencies: bool = True,
) -> tuple[np.ndarray, list[ParameterSpec]]:
    """Flatten an ephemeris model into a 1D float64 vector and matching ``ParameterSpec`` list."""
    values: list[float] = []
    specs: list[ParameterSpec] = []

    if isinstance(model, EquinoctialEphemerisModel):
        for col, elem_model in enumerate(model.element_models):
            elem_name = ELEMENT_NAMES[col]

            for deg, val in enumerate(elem_model.poly_coeffs):
                val_f = float(val)
                is_bounded = (col == 5) and (deg == 0)
                is_nonneg = ((col == 0) and (deg == 0) and (val_f >= 0.0)) or (
                    (col == 5) and (deg == 0) and (0.0 <= val_f < _TWO_PI)
                )
                specs.append(
                    ParameterSpec(
                        index=len(specs),
                        name=f"{elem_name}_poly_{deg}",
                        group="poly",
                        element_idx=col,
                        term_idx=-1,
                        order_idx=deg,
                        segment_idx=0,
                        is_bounded=is_bounded,
                        is_nonnegative=is_nonneg,
                    )
                )
                values.append(val_f)

            n_terms = len(elem_model.amp_orders)
            if isinstance(elem_model, ModulatedFourierSeries) and (
                elem_model.phase_mode == "fundamental"
            ):
                if elem_model.freq_combinations is None:
                    raise ValueError("freq_combinations must be present in 'fundamental' mode.")
                omega_terms = (
                    elem_model.freq_combinations @ elem_model.frequencies
                    if n_terms > 0
                    else np.empty(0, dtype=np.float64)
                )
            else:
                omega_terms = elem_model.frequencies

            for j in range(n_terms):
                omega_j = float(omega_terms[j])
                cos_arr = elem_model.cos_coeffs[j]
                sin_arr = elem_model.sin_coeffs[j]
                if len(cos_arr) != len(sin_arr):
                    raise ValueError(
                        f"Mismatched cos/sin lengths at element {col}, term {j}: "
                        f"{len(cos_arr)} vs {len(sin_arr)}"
                    )
                for l_idx in range(len(cos_arr)):
                    c_idx = len(specs)
                    s_idx = c_idx + 1
                    specs.append(
                        ParameterSpec(
                            index=c_idx,
                            name=f"{elem_name}_cos_t{j}_l{l_idx}",
                            group="cos",
                            element_idx=col,
                            term_idx=j,
                            order_idx=l_idx,
                            segment_idx=0,
                            is_bounded=False,
                            is_nonnegative=False,
                            omega_rad_s=omega_j,
                            pair_index=s_idx,
                        )
                    )
                    values.append(float(cos_arr[l_idx]))
                    specs.append(
                        ParameterSpec(
                            index=s_idx,
                            name=f"{elem_name}_sin_t{j}_l{l_idx}",
                            group="sin",
                            element_idx=col,
                            term_idx=j,
                            order_idx=l_idx,
                            segment_idx=0,
                            is_bounded=False,
                            is_nonnegative=False,
                            omega_rad_s=omega_j,
                            pair_index=c_idx,
                        )
                    )
                    values.append(float(sin_arr[l_idx]))

            if isinstance(elem_model, ModulatedFourierSeries):
                for r_idx, beta_arr in enumerate(elem_model.phase_coeffs):
                    for k_idx, beta_val in enumerate(beta_arr):
                        specs.append(
                            ParameterSpec(
                                index=len(specs),
                                name=f"{elem_name}_phase_t{r_idx}_d{k_idx + 2}",
                                group="phase",
                                element_idx=col,
                                term_idx=r_idx,
                                order_idx=k_idx + 2,
                                segment_idx=0,
                                is_bounded=False,
                                is_nonnegative=False,
                            )
                        )
                        values.append(float(beta_val))

            if include_frequencies:
                for r_idx, freq_val in enumerate(elem_model.frequencies):
                    f_val = float(freq_val)
                    specs.append(
                        ParameterSpec(
                            index=len(specs),
                            name=f"{elem_name}_freq_{r_idx}",
                            group="freq",
                            element_idx=col,
                            term_idx=r_idx,
                            order_idx=-1,
                            segment_idx=0,
                            is_bounded=False,
                            is_nonnegative=bool(f_val >= 0.0),
                        )
                    )
                    values.append(f_val)

        return np.asarray(values, dtype=np.float64), specs

    if isinstance(model, PiecewiseCartesianChebyshevModel):
        for seg_idx, coeff_mat in enumerate(model.coeffs):
            for axis in range(3):
                for deg in range(model.degree + 1):
                    specs.append(
                        ParameterSpec(
                            index=len(specs),
                            name=f"cart_s{seg_idx}_ax{axis}_d{deg}",
                            group="cart_cheb",
                            element_idx=axis,
                            term_idx=-1,
                            order_idx=deg,
                            segment_idx=seg_idx,
                            is_bounded=False,
                            is_nonnegative=False,
                        )
                    )
                    values.append(float(coeff_mat[deg, axis]))
        return np.asarray(values, dtype=np.float64), specs

    if isinstance(model, IiyamaGaoEphemerisModel):
        if model.mode != "cheby_only":
            assert model.oe_mid is not None
            for col, (oe_name, is_bounded, phys_rng) in enumerate(_IG_OE_METADATA):
                val_f = float(model.oe_mid[col])
                specs.append(
                    ParameterSpec(
                        index=len(specs),
                        name=f"ig_oe_{oe_name}",
                        group="ig_oe",
                        element_idx=col,
                        term_idx=-1,
                        order_idx=-1,
                        segment_idx=0,
                        is_bounded=is_bounded,
                        is_nonnegative=True,
                        physical_range=phys_rng,
                    )
                )
                values.append(val_f)

        axes_names = ("x", "y", "z")
        for axis, axis_name in enumerate(axes_names):
            for deg in range(model.cheby_order + 1):
                specs.append(
                    ParameterSpec(
                        index=len(specs),
                        name=f"ig_{axis_name}_cheb_{deg}",
                        group="ig_cheb",
                        element_idx=axis,
                        term_idx=-1,
                        order_idx=deg,
                        segment_idx=0,
                        is_bounded=False,
                        is_nonnegative=False,
                    )
                )
                values.append(float(model.coeffs[deg, axis]))

            if model.mode == "oe_cheby_fourier":
                for comp_idx, comp_name in ((0, "cos"), (1, "sin")):
                    specs.append(
                        ParameterSpec(
                            index=len(specs),
                            name=f"ig_{axis_name}_fourier_{comp_name}",
                            group="ig_fourier",
                            element_idx=axis,
                            term_idx=0,
                            order_idx=comp_idx,
                            segment_idx=0,
                            is_bounded=False,
                            is_nonnegative=False,
                        )
                    )
                    values.append(float(model.coeffs[model.cheby_order + 1 + comp_idx, axis]))

        return np.asarray(values, dtype=np.float64), specs

    if isinstance(model, AnomalyModulatedEphemerisModel):
        if include_frequencies:
            for c_idx, (c_name, attr_name, is_bounded, phys_rng) in enumerate(_ANOM_CARRIER_META):
                val_f = float(getattr(model.carrier, attr_name))
                specs.append(
                    ParameterSpec(
                        index=len(specs),
                        name=f"anom_carrier_{c_name}",
                        group="anom_carrier",
                        element_idx=c_idx,
                        term_idx=-1,
                        order_idx=-1,
                        segment_idx=0,
                        is_bounded=is_bounded,
                        is_nonnegative=bool(val_f >= 0.0),
                        physical_range=phys_rng,
                    )
                )
                values.append(val_f)

        for col, elem_model in enumerate(model.element_models):
            elem_name = ELEMENT_NAMES[col]
            for deg, val in enumerate(elem_model.poly_coeffs):
                val_f = float(val)
                is_bounded = (col == 5) and (deg == 0)
                is_nonneg = ((col == 0) and (deg == 0) and (val_f >= 0.0)) or (
                    (col == 5) and (deg == 0) and (0.0 <= val_f < _TWO_PI)
                )
                specs.append(
                    ParameterSpec(
                        index=len(specs),
                        name=f"{elem_name}_poly_{deg}",
                        group="poly",
                        element_idx=col,
                        term_idx=-1,
                        order_idx=deg,
                        segment_idx=0,
                        is_bounded=is_bounded,
                        is_nonnegative=is_nonneg,
                        physical_range=float(_TWO_PI) if is_bounded else None,
                    )
                )
                values.append(val_f)

            for j in range(len(elem_model.amp_orders)):
                omega_j = (
                    float(elem_model.harmonics_e[j]) * model.carrier.n_bar_rad_s
                    + float(elem_model.harmonics_slow[j]) * model.carrier.w_slow_rad_s
                )
                cos_arr = elem_model.cos_coeffs[j]
                sin_arr = elem_model.sin_coeffs[j]
                for l_idx in range(len(cos_arr)):
                    c_idx = len(specs)
                    s_idx = c_idx + 1
                    specs.append(
                        ParameterSpec(
                            index=c_idx,
                            name=f"{elem_name}_cos_t{j}_l{l_idx}",
                            group="cos",
                            element_idx=col,
                            term_idx=j,
                            order_idx=l_idx,
                            segment_idx=0,
                            is_bounded=False,
                            is_nonnegative=False,
                            omega_rad_s=omega_j,
                            pair_index=s_idx,
                        )
                    )
                    values.append(float(cos_arr[l_idx]))
                    specs.append(
                        ParameterSpec(
                            index=s_idx,
                            name=f"{elem_name}_sin_t{j}_l{l_idx}",
                            group="sin",
                            element_idx=col,
                            term_idx=j,
                            order_idx=l_idx,
                            segment_idx=0,
                            is_bounded=False,
                            is_nonnegative=False,
                            omega_rad_s=omega_j,
                            pair_index=c_idx,
                        )
                    )
                    values.append(float(sin_arr[l_idx]))

        return np.asarray(values, dtype=np.float64), specs

    raise TypeError(f"Unsupported model type: {type(model).__name__}")


@overload
def unflatten_model(
    template_model: EquinoctialEphemerisModel,
    values: np.ndarray,
    include_frequencies: bool = True,
) -> EquinoctialEphemerisModel: ...


@overload
def unflatten_model(
    template_model: PiecewiseCartesianChebyshevModel,
    values: np.ndarray,
    include_frequencies: bool = True,
) -> PiecewiseCartesianChebyshevModel: ...


@overload
def unflatten_model(
    template_model: IiyamaGaoEphemerisModel,
    values: np.ndarray,
    include_frequencies: bool = True,
) -> IiyamaGaoEphemerisModel: ...


@overload
def unflatten_model(
    template_model: AnomalyModulatedEphemerisModel,
    values: np.ndarray,
    include_frequencies: bool = True,
) -> AnomalyModulatedEphemerisModel: ...


def unflatten_model(
    template_model: EphemerisModel,
    values: np.ndarray,
    include_frequencies: bool = True,
) -> EphemerisModel:
    """Reconstruct a fresh immutable ephemeris model from a flat parameter vector."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1:
        raise ValueError(f"Expected 1D parameter vector, got shape {vals.shape}")

    expected = template_model.total_parameters(include_frequencies=include_frequencies)
    if len(vals) != expected:
        raise ValueError(
            f"Expected {expected} parameters (include_frequencies={include_frequencies}), "
            f"got {len(vals)}"
        )

    cursor = 0
    if isinstance(template_model, EquinoctialEphemerisModel):
        new_models: list[ModulatedFourierSeries | PoissonSeries] = []
        for elem_model in template_model.element_models:
            n_poly = len(elem_model.poly_coeffs)
            poly_coeffs = vals[cursor : cursor + n_poly].copy()
            cursor += n_poly

            cos_coeffs: list[np.ndarray] = []
            sin_coeffs: list[np.ndarray] = []
            for j in range(len(elem_model.amp_orders)):
                width = len(elem_model.cos_coeffs[j])
                pair_slice = vals[cursor : cursor + 2 * width]
                cursor += 2 * width
                cos_coeffs.append(pair_slice[0::2].copy())
                sin_coeffs.append(pair_slice[1::2].copy())

            if isinstance(elem_model, ModulatedFourierSeries):
                phase_coeffs: list[np.ndarray] = []
                for beta_arr in elem_model.phase_coeffs:
                    n_beta = len(beta_arr)
                    phase_coeffs.append(vals[cursor : cursor + n_beta].copy())
                    cursor += n_beta

                if include_frequencies:
                    n_freq = len(elem_model.frequencies)
                    frequencies = vals[cursor : cursor + n_freq].copy()
                    cursor += n_freq
                else:
                    frequencies = elem_model.frequencies.copy()

                new_models.append(
                    ModulatedFourierSeries(
                        t_start=elem_model.t_start,
                        t_end=elem_model.t_end,
                        poly_order=elem_model.poly_order,
                        poly_coeffs=poly_coeffs,
                        frequencies=frequencies,
                        amp_orders=elem_model.amp_orders.copy(),
                        cos_coeffs=cos_coeffs,
                        sin_coeffs=sin_coeffs,
                        phase_mode=elem_model.phase_mode,
                        phase_orders=elem_model.phase_orders.copy(),
                        phase_coeffs=phase_coeffs,
                        freq_combinations=(
                            elem_model.freq_combinations.copy()
                            if elem_model.freq_combinations is not None
                            else None
                        ),
                    )
                )
            elif isinstance(elem_model, PoissonSeries):
                if include_frequencies:
                    n_freq = len(elem_model.frequencies)
                    frequencies = vals[cursor : cursor + n_freq].copy()
                    cursor += n_freq
                else:
                    frequencies = elem_model.frequencies.copy()

                new_models.append(
                    PoissonSeries(
                        t_start=elem_model.t_start,
                        t_end=elem_model.t_end,
                        poly_order=elem_model.poly_order,
                        poly_coeffs=poly_coeffs,
                        frequencies=frequencies,
                        amp_orders=elem_model.amp_orders.copy(),
                        cos_coeffs=cos_coeffs,
                        sin_coeffs=sin_coeffs,
                    )
                )
            else:
                raise TypeError(f"Unsupported element model type: {type(elem_model).__name__}")

        return EquinoctialEphemerisModel(
            element_models=tuple(new_models),
            diagnostics=template_model.diagnostics,
            mu_m3s2=template_model.mu_m3s2,
        )

    if isinstance(template_model, PiecewiseCartesianChebyshevModel):
        n_deg = template_model.degree + 1
        new_coeffs: list[np.ndarray] = []
        for _ in range(template_model.n_segments):
            mat = np.empty((n_deg, 3), dtype=np.float64)
            for axis in range(3):
                mat[:, axis] = vals[cursor : cursor + n_deg]
                cursor += n_deg
            new_coeffs.append(mat)
        return PiecewiseCartesianChebyshevModel(
            segment_edges=template_model.segment_edges.copy(),
            degree=template_model.degree,
            coeffs=new_coeffs,
        )

    if isinstance(template_model, IiyamaGaoEphemerisModel):
        if template_model.mode != "cheby_only":
            oe_mid = vals[cursor : cursor + 6].copy()
            cursor += 6
        else:
            oe_mid = None
        n_basis = template_model.coeffs.shape[0]
        coeffs = np.empty((n_basis, 3), dtype=np.float64)
        for axis in range(3):
            coeffs[:, axis] = vals[cursor : cursor + n_basis]
            cursor += n_basis
        return IiyamaGaoEphemerisModel(
            mode=template_model.mode,
            t_start=template_model.t_start,
            t_end=template_model.t_end,
            cheby_order=template_model.cheby_order,
            coeffs=coeffs,
            oe_mid=oe_mid,
            mu_m3s2=template_model.mu_m3s2,
            omega_b_rad_s=template_model.omega_b_rad_s,
            fourier_harmonic=template_model.fourier_harmonic,
            condition_number=template_model.condition_number,
        )

    if isinstance(template_model, AnomalyModulatedEphemerisModel):
        if include_frequencies:
            carrier = EccentricCarrier(
                e_bar=float(vals[cursor]),
                pomega_bar_rad=float(vals[cursor + 1]),
                lam0_bar_rad=float(vals[cursor + 2]),
                n_bar_rad_s=float(vals[cursor + 3]),
                w_slow_rad_s=template_model.carrier.w_slow_rad_s,
            )
            cursor += 4
        else:
            carrier = template_model.carrier

        new_elems: list[AnomalyModulatedElementSeries] = []
        for elem_model in template_model.element_models:
            n_poly = len(elem_model.poly_coeffs)
            poly_coeffs = vals[cursor : cursor + n_poly].copy()
            cursor += n_poly
            cos_coeffs: list[np.ndarray] = []
            sin_coeffs: list[np.ndarray] = []
            for j in range(len(elem_model.amp_orders)):
                width = len(elem_model.cos_coeffs[j])
                pair_slice = vals[cursor : cursor + 2 * width]
                cursor += 2 * width
                cos_coeffs.append(pair_slice[0::2].copy())
                sin_coeffs.append(pair_slice[1::2].copy())
            new_elems.append(
                AnomalyModulatedElementSeries(
                    t_start=elem_model.t_start,
                    t_end=elem_model.t_end,
                    poly_order=elem_model.poly_order,
                    poly_coeffs=poly_coeffs,
                    harmonics_e=elem_model.harmonics_e.copy(),
                    harmonics_slow=elem_model.harmonics_slow.copy(),
                    amp_orders=elem_model.amp_orders.copy(),
                    cos_coeffs=cos_coeffs,
                    sin_coeffs=sin_coeffs,
                    carrier_type=elem_model.carrier_type,
                )
            )
        return AnomalyModulatedEphemerisModel(
            carrier=carrier,
            element_models=tuple(new_elems),
            mu_m3s2=template_model.mu_m3s2,
            max_condition_number=template_model.max_condition_number,
            carrier_type=template_model.carrier_type,
        )

    raise TypeError(f"Unsupported template model type: {type(template_model).__name__}")

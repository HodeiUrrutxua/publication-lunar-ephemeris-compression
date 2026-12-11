"""Frequency extraction (NAFF) and Chebyshev-modulated / Poisson Fourier bases."""

from ephem_comp.basis.modulated import (
    ModulatedFourierSeries,
    PoissonSeries,
    frequency_cheb_to_phase_cheb,
    monomial_basis,
    phase_cheb_to_frequency_cheb,
)
from ephem_comp.basis.naff import naff_extract_frequencies

__all__ = [
    "ModulatedFourierSeries",
    "PoissonSeries",
    "frequency_cheb_to_phase_cheb",
    "monomial_basis",
    "naff_extract_frequencies",
    "phase_cheb_to_frequency_cheb",
]

"""Regression tests for the 2026-12-12 review of ``gwcat/ingest.py``.

Each test reproduces one confirmed finding's failure scenario and fails on the
reviewed commit (28eed85).  Fixtures are synthetic prior reprs copied from the
real release files; no pesummary, bilby or network.
"""
import warnings

import numpy as np
import pytest

import gwcat.ingest as ing
from gwcat.ingest import _parse_analytic_dL

from test_dL_prior_class import REPR_USF_INLINE, _resolve
from test_review_2026_10_20_ingest import _a, _aligned


# ==========================================================================
# An aligned-spin label that also declares DeltaFunction tilt priors
# ==========================================================================
# The real analytic spin priors of
# IGWN-GWTC4p1-18965dda8_5-GW230518_125908-combined_PEDataRelease.hdf5: its two
# NSBH LowSpin labels declare chi_1/chi_2 as bilby AlignedSpin AND
# tilt_1/tilt_2 as DeltaFunction(peak=0).  The tilt keys used to send them
# down the a_1/a_2 branch, where nothing parsed, so both ceilings fell back to
# 0.99 (kind "unrecognized", labelled own_analytic) instead of the declared
# (0.5, 0.05) and (0.9, 0.05).
GW230518_LABELS = ["C00:IMRPhenomNSBH:LowSpin",
                   "C00:IMRPhenomPv2-NRTidalv2:LowSpin",
                   "C00:IMRPhenomXPHM-SpinTaylor",
                   "C00:SEOBNRv4_ROM_NRTidalv2_NSBH:LowSpin"]


def _delta_tilt(i):
    return (f"DeltaFunction(peak=0, name='tilt_{i}', "
            f"latex_label='$\\\\theta_{i}$', unit=None)")


def _sine_tilt(i):
    return (f"Sine(minimum=0, maximum=3.141592653589793, name='tilt_{i}', "
            f"latex_label='$\\\\theta_{i}$', unit=None, boundary=None)")


def _gw230518_priors():
    an = {}
    for lab, (a1, a2) in {"C00:IMRPhenomNSBH:LowSpin": (0.5, 0.05),
                          "C00:SEOBNRv4_ROM_NRTidalv2_NSBH:LowSpin": (0.9, 0.05)
                          }.items():
        an[lab] = {"chi_1": _aligned(a1), "chi_2": _aligned(a2),
                   "tilt_1": _delta_tilt(1), "tilt_2": _delta_tilt(2)}
    for lab, (a1, a2) in {"C00:IMRPhenomPv2-NRTidalv2:LowSpin": (0.99, 0.05),
                          "C00:IMRPhenomXPHM-SpinTaylor": (0.99, 0.99)
                          }.items():
        an[lab] = {"a_1": _a(1, a1), "a_2": _a(2, a2),
                   "tilt_1": _sine_tilt(1), "tilt_2": _sine_tilt(2)}
    return {"analytic": an}


@pytest.mark.parametrize("label, ceilings, kind", [
    ("C00:IMRPhenomNSBH:LowSpin", (0.5, 0.05), "aligned_spin"),
    ("C00:SEOBNRv4_ROM_NRTidalv2_NSBH:LowSpin", (0.9, 0.05), "aligned_spin"),
    # the precessing labels of the same file are unchanged
    ("C00:IMRPhenomPv2-NRTidalv2:LowSpin", (0.99, 0.05),
     "uniform_magnitude_isotropic"),
    ("C00:IMRPhenomXPHM-SpinTaylor", (0.99, 0.99),
     "uniform_magnitude_isotropic"),
])
def test_aligned_spin_label_with_delta_function_tilts_uses_its_own_ceilings(
        label, ceilings, kind):
    rng = np.random.default_rng(5)
    a1 = rng.uniform(0, ceilings[0], 50)
    a2 = rng.uniform(0, ceilings[1], 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp = ing.resolve_spin_prior_full(label, GW230518_LABELS,
                                         _gw230518_priors(), a1, a2)
    assert (sp.amax_1, sp.amax_2) == pytest.approx(ceilings)
    assert sp.kind == kind
    assert sp.source_kind == "own_analytic" and sp.source_label == label


def test_mixed_label_does_not_borrow_from_an_aligned_spin_sibling_with_tilts():
    """Such a label is not a sibling an isotropic prior can be borrowed from
    (it used to count as one, with no ceilings, and the same-variant
    agreement check then refused the Mixed label)."""
    labels = GW230518_LABELS + ["C00:Mixed:LowSpin"]
    sp = ing.resolve_spin_prior_full("C00:Mixed:LowSpin", labels,
                                     _gw230518_priors(), None, None)
    assert (sp.amax_1, sp.amax_2) == pytest.approx((0.99, 0.05))
    assert sp.kind == "uniform_magnitude_isotropic"
    assert sp.source_kind == "sibling_inherited"
    assert sp.source_label == "C00:IMRPhenomPv2-NRTidalv2:LowSpin"


# ==========================================================================
# A cosmology written out in the distance prior gets the named one's refusal
# ==========================================================================
# The written-out spelling only had H0= and Om0= read from it, so a cosmology
# with radiation, curvature or w0 != -1 was evaluated as flat, radiation-free
# LambdaCDM(H0, Om0) and recorded as declared -- while the same cosmology
# given by name ('Planck15', with radiation) is refused.
_USF_LAL_INLINE = REPR_USF_INLINE        # the real GWTC-4.1 spelling (16 rows)


@pytest.mark.parametrize("repr_string", [
    # radiation
    _USF_LAL_INLINE.replace("Tcmb0=0.", "Tcmb0=2.7255"),
    # the astropy-4 repr of Planck15 (radiation, massive neutrinos)
    ("bilby.gw.prior.UniformSourceFrame(minimum=10.0, maximum=4000.0, "
     "cosmology=FlatLambdaCDM(name=\"Planck15\", H0=67.74 km / (Mpc s), "
     "Om0=0.3075, Tcmb0=2.7255 K, Neff=3.046, m_nu=[0.   0.   0.06] eV, "
     "Ob0=0.0486), name='luminosity_distance')"),
    # a radiation temperature that does not read as a number
    _USF_LAL_INLINE.replace("Tcmb0=0.", "Tcmb0=<Quantity 2.7255 K>"),
    # curvature
    _USF_LAL_INLINE.replace("Ode0=0.6935", "Ode0=0.6"),
    # dark energy that is not a cosmological constant
    _USF_LAL_INLINE.replace("LambdaCDM(name=None,",
                            "FlatwCDM(name=None, w0=-0.8,"),
])
def test_written_out_cosmology_that_h0_om0_cannot_describe_is_refused(
        repr_string):
    from gwcat.cosmology import UnrecognisedCosmologyError
    p = _parse_analytic_dL(repr_string)
    assert p.cosmology_recognized is False
    assert p.H0 is None and p.Om0 is None
    with pytest.raises(UnrecognisedCosmologyError, match="written out"):
        _resolve(repr_string, flavour="native", analysis="C00:Mixed",
                 sibling="C00:IMRPhenomXPHM", dL=np.linspace(10.0, 450.0, 50))


@pytest.mark.parametrize("repr_string", [
    _USF_LAL_INLINE,
    _USF_LAL_INLINE.replace("LambdaCDM(name=None,",
                            "FlatLambdaCDM(name=None,").replace(
                                "Ode0=0.6935, ", ""),
    _USF_LAL_INLINE.replace("Tcmb0=0.", "Tcmb0=0.0 K"),
])
def test_written_out_flat_radiation_free_lcdm_is_still_read(repr_string):
    p = _parse_analytic_dL(repr_string)
    assert p.cosmology_recognized is True
    assert (p.H0, p.Om0) == pytest.approx((67.9, 0.3065))
    r = _resolve(repr_string, flavour="native", analysis="C00:Mixed",
                 sibling="C00:IMRPhenomXPHM", dL=np.linspace(10.0, 450.0, 50))
    assert (r.H0, r.Om0) == pytest.approx((67.9, 0.3065))
    assert r.cosmology_source == "analytic_declared"

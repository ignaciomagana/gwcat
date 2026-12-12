"""Regression tests for the 2026-12-12 review of the catalog layer.

Each test reproduces one confirmed finding's failure scenario in
``GWCatalog.select`` or the v1 writer ``to_darksirens`` and fails on the
reviewed commit (28eed85).  Fixtures are the tiny synthetic stores of
``test_review_2026_10_20_catalog`` (one row per ``(event, sample set)``); no
network.
"""
import json

import h5py
import pytest

from gwcat.catalog import GWCatalog

from test_review_2026_10_20_catalog import _COSMO, _attr, _row, _store

A, B, C = "GW900001_000001", "GW900002_000002", "GW900003_000003"


# ==========================================================================
# An explicit waveform_policy="preferred" on an already-resolved view
# ==========================================================================
# "preferred" was also the keyword's default, so an explicit request for it
# could not be told from no request: on a view under "all" it kept every
# sample set (an export wrote each event twice), and on a "mixed-first" view
# it silently returned the Mixed sets.
_MIXED = dict(sample_set_name="C01:Mixed", approximant="Mixed", is_mixed=1.0,
              is_preferred=0.0, priority_rank=1.0)
_XPHM = dict(sample_set_name="C01:IMRPhenomXPHM", approximant="IMRPhenomXPHM",
             is_mixed=0.0, is_preferred=1.0, priority_rank=0.0)


def _mixed_and_preferred(tmp_path):
    return GWCatalog(_store(tmp_path, [_row(A, **_MIXED), _row(A, **_XPHM),
                                       _row(B, **_MIXED), _row(B, **_XPHM)]))


def _sets(cat, view):
    return [str(cat.meta["sample_set_name"][r]) for r in view._sel]


def test_an_explicit_preferred_rechooses_on_an_all_view(tmp_path):
    cat = _mixed_and_preferred(tmp_path)
    va = cat.select(waveform_policy="all")
    assert va.n_events == 4
    sub = va.select(waveform_policy="preferred")
    assert list(sub.event_names) == [A, B]
    assert _sets(cat, sub) == ["C01:IMRPhenomXPHM"] * 2
    assert sub._waveform_policy == "preferred"
    # Asking for no policy still inherits the view's own.
    assert va.select()._waveform_policy == "all"
    assert va.select().n_events == 4

    out = tmp_path / "v1.h5"
    va.to_darksirens(str(out), nsamp=8, seed=0, cosmology=_COSMO,
                     waveform_policy="preferred")
    with h5py.File(out, "r") as f:
        assert int(f.attrs["nobs"]) == 2
        assert _attr(f, "waveform_policy") == "preferred"
        assert bool(f.attrs["homogeneous_sample_sets"]) is True
    out2 = tmp_path / "v2.h5"
    va.export(str(out2), spin_basis="chieff", nsamp=8, seed=0,
              cosmology=_COSMO, waveform_policy="preferred")
    with h5py.File(out2, "r") as f:
        assert int(f.attrs["nobs"]) == 2
        assert _attr(f, "waveform_policy") == "preferred"


def test_an_explicit_preferred_is_refused_on_a_view_another_policy_chose(
        tmp_path):
    cat = _mixed_and_preferred(tmp_path)
    vm = cat.select(waveform_policy="mixed-first")
    with pytest.raises(ValueError, match="already chosen"):
        vm.select(waveform_policy="preferred")
    sub = vm.select()                      # no policy: inherits mixed-first
    assert sub._waveform_policy == "mixed-first"
    assert _sets(cat, sub) == ["C01:Mixed"] * 2


def test_the_v2_summary_records_the_policy_the_view_applied(tmp_path):
    """The gwcat2 sidecar recorded the keyword ('preferred') while the file's
    attrs recorded the view's effective policy."""
    cat = _mixed_and_preferred(tmp_path)
    vm = cat.select(waveform_policy="mixed-first")
    out = tmp_path / "v2.h5"
    vm.export(str(out), spin_basis="chieff", nsamp=8, seed=0,
              cosmology=_COSMO, write_summary=True)
    with h5py.File(out, "r") as f:
        assert _attr(f, "waveform_policy") == "mixed-first"
    with open(str(out) + ".validation_summary.json") as fh:
        summary = json.load(fh)
    assert summary["waveform_policy"] == "mixed-first"
    assert summary["approximant"] is None

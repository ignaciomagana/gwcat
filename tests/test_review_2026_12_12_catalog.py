"""Regression tests for the 2026-12-12 review of the catalog layer.

Each test reproduces one confirmed finding's failure scenario in
``GWCatalog.select`` or the v1 writer ``to_darksirens`` and fails on the
reviewed commit (28eed85).  Fixtures are the tiny synthetic stores of
``test_review_2026_10_20_catalog`` (one row per ``(event, sample set)``); no
network.
"""
import json
import warnings

import h5py
import numpy as np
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


# ==========================================================================
# n_events_missing_far counts EVENTS, after the waveform policy chose
# ==========================================================================
# It was the number of store ROWS without a FAR that passed the other cuts,
# counted before the policy picked one set per event: an event with three
# sample sets counted three times, and an event whose chosen set then failed
# a per-set cut was counted although it is not in the view.
def _no_far_three_sets():
    return [
        _row(A, far=np.nan, sample_set_name="C01:Mixed", approximant="Mixed",
             is_mixed=1.0, is_preferred=1.0, priority_rank=0.0),
        _row(A, far=np.nan, sample_set_name="C01:IMRPhenomXPHM",
             approximant="IMRPhenomXPHM", is_preferred=0.0,
             priority_rank=1.0),
        _row(A, far=np.nan, sample_set_name="C01:SEOBNRv4PHM",
             approximant="SEOBNRv4PHM", is_preferred=0.0, priority_rank=2.0),
        _row(B, far=1e-3),
    ]


def test_missing_far_is_counted_once_per_event(tmp_path):
    cat = GWCatalog(_store(tmp_path, _no_far_three_sets()))
    with pytest.warns(UserWarning, match="allow_missing_far") as rec:
        sub = cat.select(far_max=1.0, allow_missing_far=True)
    assert sorted(sub.event_names) == [A, B]
    assert sub.selection_spec.n_missing_far == 1
    assert sub._n_missing_far == 1
    assert sub.selection_spec.to_attrs()["n_events_missing_far"] == 1
    msg = [str(r.message) for r in rec if "allow_missing_far" in str(r.message)]
    assert msg == [f"allow_missing_far=True: keeping 1 event(s) with missing "
                   f"FAR through the far_max cut: {[A]}"]
    # The exporters' re-select keeps the count.
    assert sub.select().selection_spec.n_missing_far == 1

    with pytest.warns(UserWarning, match=r"dropped 1 event\(s\)"):
        dropped = cat.select(far_max=1.0)
    assert list(dropped.event_names) == [B]
    assert dropped.selection_spec.n_missing_far == 1
    with pytest.raises(ValueError, match=r"but 1 selected event\(s\)"):
        cat.select(far_max=1.0, require_far=True)

    # The same selection on a one-row-per-event store states the same thing.
    one = [r for r in _no_far_three_sets() if r["is_preferred"] == 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one_sub = GWCatalog(_store(tmp_path, one, name="one.h5")).select(
            far_max=1.0, allow_missing_far=True)
    assert one_sub.selection_spec.n_missing_far == 1
    assert one_sub.selection_spec.digest() == sub.selection_spec.digest()


def test_missing_far_counts_only_events_the_view_keeps(tmp_path):
    """The no-FAR event's chosen set is NSBH and its sibling BBH, so a BBH
    selection does not keep it: it must not be counted as kept."""
    rows = [
        _row(A, far=np.nan, source_class="NSBH", sample_set_name="C01:Mixed",
             approximant="Mixed", is_mixed=1.0, is_preferred=1.0,
             priority_rank=0.0),
        _row(A, far=np.nan, source_class="BBH",
             sample_set_name="C01:IMRPhenomXPHM", approximant="IMRPhenomXPHM",
             is_preferred=0.0, priority_rank=1.0),
        _row(B, far=1e-3),
    ]
    cat = GWCatalog(_store(tmp_path, rows))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sub = cat.select(source_class="bbh", far_max=1.0,
                         allow_missing_far=True)
    assert list(sub.event_names) == [B]
    assert sub.selection_spec.n_missing_far == 0
    assert sub.selection_spec.to_attrs()["n_events_missing_far"] == 0
    assert not any("allow_missing_far" in str(r.message) for r in rec)


# ==========================================================================
# The v1 writer: scalar PE cosmology and forced replacement draws
# ==========================================================================
# Both were fixed in the 2.0 builder only.  pe_cosmology_H0/Om0 were set from
# the first SELECTED event before the sampling loop, so a first event that is
# not exported left a scalar describing no event in the file; and a forced
# replace=True draw was recorded as no replacement.
def _set_cosmology(path, rows_cosmo):
    with h5py.File(path, "r+") as f:
        f["meta/dL_prior_H0"][...] = [c[0] for c in rows_cosmo]
        f["meta/dL_prior_Om0"][...] = [c[1] for c in rows_cosmo]
    return path


def test_v1_scalar_pe_cosmology_is_an_exported_events_cosmology(tmp_path):
    # A has too few samples for nsamp under replace=False and is skipped.
    store = _store(tmp_path, [_row(A, n=20), _row(B, n=400),
                              _row(C, n=400)])
    _set_cosmology(store, [(67.74, 0.3089), (70.5, 0.30), (70.5, 0.30)])
    out = tmp_path / "v1.h5"
    with pytest.warns(UserWarning, match="Skipping"):
        GWCatalog(store).to_darksirens(str(out), nsamp=100, seed=0,
                                       replace=False)
    with h5py.File(out, "r") as f:
        assert [x.decode() if isinstance(x, bytes) else str(x)
                for x in f.attrs["event_names"]] == [B, C]
        assert f.attrs["cosmology_H0_per_event"].tolist() == [70.5, 70.5]
        assert bool(f.attrs["cosmology_per_event_varies"]) is False
        assert float(f.attrs["pe_cosmology_H0"]) == 70.5
        assert float(f.attrs["pe_cosmology_Om0"]) == 0.30


def test_v1_forced_replacement_is_recorded(tmp_path):
    store = _store(tmp_path, [_row(A, n=400)])
    out = tmp_path / "v1.h5"
    with pytest.warns(UserWarning, match="WITH replacement"):
        GWCatalog(store).to_darksirens(str(out), nsamp=100, seed=0,
                                       cosmology=_COSMO, replace=True)
    with h5py.File(out, "r") as f:
        assert int(f.attrs["n_unique_samples_per_event"][0]) < 100
        assert bool(f.attrs["resampled_with_replacement"]) is True
        assert int(f.attrs["n_events_resampled_with_replacement"]) == 1
        assert f.attrs["n_samples_available_per_event"].tolist() == [400]
    # replace="auto" on an event with enough samples draws without
    # replacement and records none, as before.
    out2 = tmp_path / "v1_auto.h5"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        GWCatalog(store).to_darksirens(str(out2), nsamp=100, seed=0,
                                       cosmology=_COSMO)
    assert not any("WITH replacement" in str(r.message) for r in rec)
    with h5py.File(out2, "r") as f:
        assert int(f.attrs["n_unique_samples_per_event"][0]) == 100
        assert bool(f.attrs["resampled_with_replacement"]) is False
        assert int(f.attrs["n_events_resampled_with_replacement"]) == 0
        assert "n_samples_available_per_event" not in f.attrs


# ==========================================================================
# names= and allowed_names= in one select() call
# ==========================================================================
# Only allowed_names was applied (and recorded); the names= list was dropped
# without a word, so the view kept events the caller had excluded.
def test_names_and_allowed_names_together_are_refused(tmp_path):
    cat = GWCatalog(_store(tmp_path, [_row(A), _row(B), _row(C)]))
    with pytest.raises(ValueError, match="not both"):
        cat.select(names=[A], allowed_names=[A, B])
    # Either spelling alone, and the two chained, still filter.
    assert list(cat.select(names=[A]).event_names) == [A]
    assert list(cat.select(allowed_names=[A, B]).event_names) == [A, B]
    chained = cat.select(names=[A]).select(allowed_names=[A, B])
    assert list(chained.event_names) == [A]

"""A FAR cut must be a finite, positive number.

``far <= nan`` is False for every event, so ``far_max=nan`` dropped every
event with a published FAR: with ``allow_missing_far`` only the events with NO
FAR survived (the 10 O1/O2 events of the 259 on the production store).  The
file then recorded ``far_max=nan``, the value an uncut product carries, and
``validate --strict`` passed it against a FAR < 1/yr selection.  The CLI took
``--far-max`` as a bare float, and ``GWCatalog.select`` did not check it
either, although the selection side refuses a non-finite or non-positive
detection threshold.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from gwcat.catalog import GWCatalog

from test_source_class_filters import build_mixed_store

# Two BBH with FAR, one BBH with MISSING FAR (np.nan), one NSBH with FAR.
FAR_EVENTS = [
    {"name": "GW910001_000001", "source_class": "BBH", "far": 1e-3},
    {"name": "GW910002_000002", "source_class": "BBH", "far": 5e-2},
    {"name": "GW910003_000003", "source_class": "BBH", "far": np.nan},
    {"name": "GW910004_000004", "source_class": "NSBH", "far": 2e-3},
]

_BAD = ["nan", "NaN", "inf", "-inf", "-1", "0", "0.0"]


@pytest.mark.parametrize("value", _BAD)
@pytest.mark.parametrize("sub", [("export", "pe"), ("export-darksirens",)])
def test_a_bad_far_max_is_refused_at_parse_time(sub, value, capsys):
    from gwcat.cli import build_parser
    with pytest.raises(SystemExit) as ei:
        # "--far-max=VALUE": argparse would read a bare "-inf" as an option
        build_parser().parse_args([*sub, "store.h5", "--out", "x.h5",
                                   f"--far-max={value}", "--allow-missing-far"])
    assert ei.value.code == 2
    assert "must be finite and > 0" in capsys.readouterr().err


@pytest.mark.parametrize("sub", [("export", "pe"), ("export-darksirens",)])
def test_a_good_far_max_still_parses(sub):
    from gwcat.cli import build_parser
    args = build_parser().parse_args([*sub, "store.h5", "--out", "x.h5",
                                      "--far-max", "1.0"])
    assert args.far_max == 1.0
    args = build_parser().parse_args([*sub, "store.h5", "--out", "x.h5"])
    assert args.far_max is None


@pytest.mark.parametrize("far_max", [np.nan, np.inf, -np.inf, -1.0, 0.0,
                                     "nan", "not a number"])
@pytest.mark.parametrize("policy", [{"allow_missing_far": True},
                                    {"require_far": True}, {}])
def test_select_refuses_a_far_cut_that_is_not_finite_and_positive(
        tmp_path, far_max, policy):
    cat = GWCatalog(build_mixed_store(tmp_path, FAR_EVENTS))
    with pytest.raises(ValueError, match="finite and positive"):
        cat.select(far_max=far_max, **policy)


def test_the_nan_cut_no_longer_keeps_only_the_events_without_a_far(tmp_path):
    """What the NaN cut did: with allow_missing_far it kept exactly the
    events that have no FAR."""
    cat = GWCatalog(build_mixed_store(tmp_path, FAR_EVENTS))
    with pytest.raises(ValueError, match="finite and positive"):
        cat.select(far_max=float("nan"), allow_missing_far=True)
    with pytest.warns(UserWarning, match="allow_missing_far=True"):
        sub = cat.select(far_max=1.0, allow_missing_far=True)
    assert sub.n_events == 4


def test_to_darksirens_refuses_a_nan_far_max_and_writes_nothing(tmp_path):
    cat = GWCatalog(build_mixed_store(tmp_path, FAR_EVENTS))
    out = tmp_path / "pe_nan.h5"
    with pytest.raises(ValueError, match="finite and positive"):
        cat.to_darksirens(str(out), far_max=float("nan"),
                          allow_missing_far=True, nsamp=8, seed=0)
    assert not os.path.exists(out)


# A file an older gwcat already wrote with a cut at NaN must not validate.
def _raise(name, msg):
    raise ValueError(msg)


_NAN_CUT = {"far_max": float("nan"), "allow_missing_far": True,
            "n_events_missing_far": 1, "snr_min": float("nan")}


@pytest.mark.parametrize("policy", ["allow_missing", b"allow_missing",
                                    "drop_missing", "require"])
def test_the_validator_refuses_a_file_cut_at_nan(policy):
    from gwcat.export.validate import _xcheck_detection_cut
    pe = dict(_NAN_CUT, far_policy=policy)
    with pytest.raises(ValueError, match="far_max=nan is not a number"):
        _xcheck_detection_cut(_raise, {}, pe, {"far_threshold": 1.0})


def test_an_uncut_file_still_only_warns():
    """far_max=nan with far_policy='none' is the shipped name-whitelist
    product: a cut stated on the selection side only, which warns."""
    from gwcat.export.validate import _xcheck_detection_cut
    for pe in (dict(_NAN_CUT, far_policy="none", allow_missing_far=False,
                    n_events_missing_far=0),
               # before GW-11 a FAR-cut file recorded only far_policy
               {"far_policy": "drop_missing"}):
        results = {}
        with pytest.warns(UserWarning, match="stated on one side only"):
            _xcheck_detection_cut(_raise, results, pe, {"far_threshold": 1.0})
        assert results["xcheck_detection_cut"] is True

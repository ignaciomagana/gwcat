"""Regression tests for the 2026-12-12 review of the selection writers.

Each test reproduces one confirmed finding's failure scenario and fails on the
reviewed commit (28eed85).  Fixtures are the small synthetic injection files
of the existing selection tests; no network.
"""
import h5py
import pytest

from gwcat.cli import main
from gwcat.export.selection_builder import OverlappingCampaignError
from gwcat.observing_runs import EXPOSURE_WINDOWS_GPS
from gwcat.selection import CombinedSelectionSet, SelectionSet

from test_export_v2_selection import _o4_with_times
from test_selection_spin import write_endo3_full


# ==========================================================================
# The v1 combined writer refuses campaigns that share exposure
# ==========================================================================
# The overlap refusal was added to build_selection_product only; the v1
# writer behind `gwcat selection --injections A B` summed the campaigns
# regardless, so the same file twice (or two campaigns over one run) counted
# the shared exposure twice and doubled mu there.
def test_v1_combined_export_refuses_the_same_campaign_twice(tmp_path):
    p = write_endo3_full(tmp_path / "endo3.hdf", n=30, seed=4)
    out = tmp_path / "sel.h5"
    comb = CombinedSelectionSet([SelectionSet(p), SelectionSet(p)])
    with pytest.raises(OverlappingCampaignError, match="appears twice"):
        comb.to_darksirens(str(out), far_threshold=1.0)
    assert not out.exists()


def test_v1_selection_command_refuses_the_same_campaign_twice(tmp_path,
                                                              capsys):
    p = write_endo3_full(tmp_path / "endo3.hdf", n=30, seed=4)
    out = tmp_path / "sel.h5"
    rc = main(["selection", "--injections", p, p, "--out", str(out)])
    assert rc == 1
    assert "appears twice" in capsys.readouterr().err
    assert not out.exists()


def test_v1_combined_export_refuses_campaigns_over_one_run(tmp_path):
    lo, hi = EXPOSURE_WINDOWS_GPS["O4a"]
    p1 = _o4_with_times(tmp_path / "o4a_only.hdf", 30, lo, lo + 1e6, 5)
    p2 = _o4_with_times(tmp_path / "o4ab.hdf", 30, lo + 5e5, hi, 6)
    out = tmp_path / "sel.h5"
    with pytest.raises(OverlappingCampaignError, match="overlapping time"):
        CombinedSelectionSet([SelectionSet(p1), SelectionSet(p2)]
                             ).to_darksirens(str(out), far_threshold=1.0)
    assert not out.exists()
    # Campaigns over disjoint time combine as before.
    p3 = _o4_with_times(tmp_path / "later.hdf", 30, lo + 2e6, hi, 7)
    ok = tmp_path / "ok.h5"
    CombinedSelectionSet([SelectionSet(p1), SelectionSet(p3)]
                         ).to_darksirens(str(ok), far_threshold=1.0)
    with h5py.File(ok, "r") as f:
        assert int(f.attrs["n_campaigns"]) == 2

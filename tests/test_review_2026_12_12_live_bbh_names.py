"""The live GWOSC BBH candidate list, against what GWOSC really returns.

The v2 event-versions endpoint names an event by its common name, which for
the O1/O2 events, GW190412 and GW190521 is the date-only one (``GW150914``,
``GW190412``), while every store row and the curated ``BBH_ALL`` carry the
timestamped release name (``GW150914_095045``).  The live list kept GWOSC's
spelling, so 12 of the 259 curated events matched nothing:
``select(allowed_names=fetch_bbh_list())`` kept 247 of them,
``refresh_bbh_list`` asked for 12 events the files already hold, and
``get_bbh_allowed_names(adopt_live_list=True)`` could never adopt.

``_LIVE_ROWS`` are entries exactly as the endpoint returned them on
2026-12-12 (name, shortName, version, catalog, mass_2_source best).  Every test
is offline: the pages are handed in through the monkeypatched ``_gwosc_json``.
"""
from __future__ import annotations

import re
import warnings

import pytest

import gwcat.fetch as fetch
from gwcat import bbh_allowed_names as ban

_LIVE_ROWS = [
    ("GW150914", "GW150914-v1", 1, "O1_O2-Preliminary", None),
    ("GW150914", "GW150914-v2", 2, "O1_O2-Preliminary", None),
    ("GW150914", "GW150914-v3", 3, "GWTC-1-confident", 30.6),
    ("GW150914", "GW150914-v4", 4, "GWTC-2.1-confident", 30.0),
    ("GW170817", "GW170817-v1", 1, "O1_O2-Preliminary", None),
    ("GW170817", "GW170817-v2", 2, "O1_O2-Preliminary", None),
    ("GW170817", "GW170817-v3", 3, "GWTC-1-confident", 1.27),
    ("GW190412", "GW190412-v1", 1, "O3_Discovery_Papers", None),
    ("GW190412", "GW190412-v2", 2, "O3_Discovery_Papers", 8.3),
    ("GW190412", "GW190412-v3", 3, "GWTC-2", 8.3),
    ("GW190412", "GW190412_053044-v4", 4, "GWTC-2.1-confident", 9.0),
    ("GW190412", "GW190412-v5", 5, "IAS-O3a", 8.0),
    ("GW190425", "GW190425-v1", 1, "O3_Discovery_Papers", 1.56),
    ("GW190425", "GW190425-v2", 2, "GWTC-2", 1.4),
    ("GW190425", "GW190425_081805-v3", 3, "GWTC-2.1-confident", 1.3),
    ("GW190426_152155", "GW190426_152155-v1", 1, "GWTC-2", 1.5),
    ("GW190426_152155", "GW190426_152155-v2", 2, "GWTC-2.1-marginal", None),
    ("GW190426_190642", "GW190426_190642-v1", 1, "GWTC-2.1-confident", 76.0),
    ("GW190521", "GW190521-v1", 1, "O3_Discovery_Papers", None),
    ("GW190521", "GW190521-v2", 2, "O3_Discovery_Papers", 66.0),
    ("GW190521", "GW190521-v3", 3, "GWTC-2", 69.0),
    ("GW190521", "GW190521_030229-v4", 4, "GWTC-2.1-confident", 57.2),
    ("GW190521_074359", "GW190521_074359-v1", 1, "GWTC-2", 32.8),
    ("GW190521_074359", "GW190521_074359-v2", 2, "GWTC-2.1-confident", 33.4),
    ("GW190521_074359", "GW190521_074359-v3", 3, "IAS-O3a", 35.0),
    ("GW190814", "GW190814-v1", 1, "O3_Discovery_Papers", 2.59),
    ("GW190814", "GW190814-v2", 2, "GWTC-2", 2.59),
    ("GW190814", "GW190814_211039-v3", 3, "GWTC-2.1-confident", 2.6),
    ("GW190814_192009", "GW190814_192009-v1", 1, "IAS-O3a", 50.0),
    ("GW200105_162426", "GW200105-v1", 1, "O3_Discovery_Papers", 1.9),
    ("GW200105_162426", "GW200105_162426-v2", 2, "GWTC-3-marginal", 1.91),
    ("GW230529_181500", "GW230529_181500-v1", 1, "O4_Discovery_Papers", 1.4),
    ("GW230529_181500", "GW230529_181500-v2", 2, "GWTC-4.0", 1.42),
    ("GW230529_181500", "GW230529_181500-v3", 3, "GWTC-4.1", 1.42),
]

#: The curated events GWOSC names by a date-only common name (all 12 the live
#: endpoint spelled that way on 2026-12-12), with their store spelling.
_GWOSC_DATE_ONLY = {
    "GW150914_095045": "GW150914", "GW151012_095443": "GW151012",
    "GW151226_033853": "GW151226", "GW170104_101158": "GW170104",
    "GW170608_020116": "GW170608", "GW170729_185629": "GW170729",
    "GW170809_082821": "GW170809", "GW170814_103043": "GW170814",
    "GW170818_022509": "GW170818", "GW170823_131358": "GW170823",
    "GW190412_053044": "GW190412", "GW190521_030229": "GW190521",
}


def _page(rows):
    return {
        "results": [
            {"name": name, "shortName": short, "version": version,
             "catalog": catalog,
             "default_parameters": ([] if m2 is None else
                                    [{"name": "mass_2_source", "best": m2}])}
            for name, short, version, catalog, m2 in rows
        ],
        "next": None,
    }


def _live_names(monkeypatch, rows):
    page = _page(rows)
    monkeypatch.setattr(fetch, "_gwosc_json", lambda url, timeout: page)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # the count guard
        return fetch.fetch_bbh_names_gwosc(verbose=False)


def _curated_as_gwosc_spells_them():
    """Every curated BBH event as one confident GWOSC entry, in GWOSC's
    spelling, plus one genuinely new candidate."""
    rows = [(_GWOSC_DATE_ONLY.get(n, n), f"{n}-v1", 1, "GWTC-2.1-confident",
             30.0) for n in ban.BBH_ALL]
    rows.append(("GW250101_000000", "GW250101_000000-v1", 1, "GWTC-5.0", 30.0))
    return rows


def test_date_only_gwosc_names_come_back_in_the_store_spelling(monkeypatch):
    names = _live_names(monkeypatch, _LIVE_ROWS)
    assert {"GW150914_095045", "GW190412_053044",
            "GW190521_030229"} <= set(names)
    assert [n for n in names if re.fullmatch(r"GW\d{6}", n)] == []
    # the non-BBH events stay out under their mapped names too
    assert not set(names) & {"GW170817_124104", "GW190425_081805",
                             "GW190814_211039", "GW190814_192009",
                             "GW230529_181500"}


def test_every_curated_event_is_in_the_live_list(monkeypatch):
    names = _live_names(monkeypatch, _curated_as_gwosc_spells_them())
    assert sorted(set(ban.BBH_ALL) - set(names)) == []
    assert sorted(set(names) - set(ban.BBH_ALL)) == ["GW250101_000000"]


def test_adopt_live_list_is_not_blocked_by_gwosc_spellings(monkeypatch,
                                                           tmp_path):
    page = _page(_curated_as_gwosc_spells_them())
    monkeypatch.setattr(fetch, "_gwosc_json", lambda url, timeout: page)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = ban.get_bbh_allowed_names(data_dir=tmp_path / "none",
                                        adopt_live_list=True)
    messages = [str(w.message) for w in caught]
    assert not [m for m in messages if "missing" in m and "curated" in m]
    assert out == sorted(ban.BBH_ALL + ["GW250101_000000"])


def test_refresh_lists_only_the_genuinely_new_names(monkeypatch, capsys):
    page = _page(_curated_as_gwosc_spells_them())
    monkeypatch.setattr(fetch, "_gwosc_json", lambda url, timeout: page)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ban.refresh_bbh_list()
    out = capsys.readouterr().out
    assert "bbh_o1o2.txt: 10 live, 0 not in the file yet." in out
    assert re.search(r"bbh_o3a\.txt: \d+ live, 0 not in the file yet\.", out)
    new_lines = [line for line in out.splitlines()
                 if re.fullmatch(r"GW\d{6}(?:_\d{6})?", line)]
    assert new_lines == ["GW250101_000000"]


@pytest.mark.parametrize("short,full", sorted(
    (v, k) for k, v in _GWOSC_DATE_ONLY.items()))
def test_each_gwosc_date_only_bbh_maps_to_its_curated_name(monkeypatch, short,
                                                           full):
    names = _live_names(monkeypatch, [(short, f"{short}-v1", 1,
                                       "GWTC-2.1-confident", 30.0)])
    assert names == [full]
    assert full in ban.BBH_ALL


# ==========================================================================
# A full name is never matched to a non-BBH exclusion by its date alone
# ==========================================================================
def test_a_bbh_sharing_its_date_with_an_excluded_event_is_kept(monkeypatch):
    """GW190426_190642 (GWTC-2.1-confident, m2 = 76 Msun, FAR 4.1/yr) is not
    the NSBH candidate GW190426_152155; the date-stem rule dropped it as a
    spelling of it, and the 272 baseline was measured with that loss."""
    assert not fetch._is_non_bbh_name("GW190426_190642")
    assert sorted(_live_names(monkeypatch, _LIVE_ROWS)) == [
        "GW150914_095045", "GW190412_053044", "GW190426_190642",
        "GW190521_030229", "GW190521_074359"]


@pytest.mark.parametrize("name", [
    # the curated exclusions and their date-only forms
    "GW170817", "GW190425", "GW190425_081805", "GW190426_152155",
    "GW190426", "GW190814", "GW190814_211039", "GW190917_114630",
    "GW190917", "GW200105", "GW200105_162426", "GW200115",
    "GW200115_042309", "GW230518_125908", "GW230518", "GW230529",
    "GW230529_181500",
    # the full name fetch_bbh_names_gwosc maps GWOSC's GW170817 to
    "GW170817_124104",
    # excluded before by the stem rule; an IAS-O3a entry on the live endpoint
    "GW190814_192009",
])
def test_every_known_spelling_of_a_non_bbh_event_is_still_excluded(name):
    assert fetch._is_non_bbh_name(name)


def test_the_expected_count_matches_the_live_endpoint():
    # 2026-12-12: GWTC-5.0 104 + GWTC-4.1 86 + GWTC-2.1-confident 51
    # + GWTC-3-confident 32, the same as the 2026-09-24 cumulative table
    assert fetch._GWOSC_BBH_EXPECTED_NAMES == 273

# gwcat

Fast preprocessing of GWTC-2.1 / 3 / 4.1 / 5 PE files and LVK injection sets
into the formats consumed by [darksirens](https://github.com/ignaciomagana/darksirens),
with automated Zenodo fetching.

Covers O1 through O4b (GWTC-5.0, May 2026): **259 BBH** events with detailed
parameter estimation, all available through the same pipeline.

## Installation

```bash
pip install .                # core: query, export, selection processing
pip install ".[fetch]"       # + Zenodo downloader (requests, tqdm)
pip install ".[ingest]"      # + PESummary/bilby for raw PE file ingest
pip install ".[all]"         # everything
pip install -e ".[dev]"      # editable + pytest
```

For sky-area computation at ingest (optional): `pip install healpy`

## End-to-end: PE samples + selection function → darksirens

The pipeline for an O3+O4 dark-siren BBH analysis: a gwcat-2.0 `chieff` PE
file and a `chieff_reference` selection file, the pair darksirens-core reads.
Steps 1–3 are one-time setup; steps 4–8 are the working loop.

```python
from gwcat import GWCatalog, SelectionSet, CombinedSelectionSet
from gwcat import build_store, validate_export
from gwcat.fetch import fetch_catalog
from gwcat.bbh_allowed_names import BBH_ALL, BBH_O1O2

# ── 1. Download PE files from Zenodo ─────────────────────────
paths_21 = fetch_catalog("GWTC-2.1")
paths_3  = fetch_catalog("GWTC-3")
paths_41 = fetch_catalog("GWTC-4.1")
paths_5  = fetch_catalog("GWTC-5")       # fetches Part 1 + Part 2

# ── 2. Download injection files ──────────────────────────────
fetch_catalog("injections-O3-BBH", data_dir="./injections")   # O3a+O3b BBH (endo3_bbhpop)
fetch_catalog("injections-O4ab",   data_dir="./injections")   # O4a+O4b

# ── 3. Ingest PE files into the store ────────────────────────
all_pe = paths_21 + paths_3 + paths_41 + paths_5
build_store(all_pe, "store.h5")           # FAR/p_astro auto-fetched from GWOSC

# ── 4. The BBH event list ────────────────────────────────────
# BBH_ALL is the curated GWTC-5.0 population sample: 259 BBH from O1-O4b with
# FAR < 1/yr and the non-BBH exclusions applied, bundled (no network).  The
# O3+O4 injections of step 7 hold no O1/O2 exposure, so the 10 O1/O2 events
# are left out; gwcat validate does not catch that mismatch for this pair.
o1o2 = set(BBH_O1O2)
bbh_names = [n for n in BBH_ALL if n not in o1o2]        # 249 O3+O4 BBH

# ── 5. Explore the catalog ───────────────────────────────────
cat = GWCatalog("store.h5")
cat.summary()                             # compact event table
bbh = cat.select(allowed_names=bbh_names) # the whitelist is authoritative
print(f"Selected {bbh.n_events} events")

# ── 6. Export PE samples (gwcat-pe-2.0, chieff basis) ────────
bbh.export("gw_bbh.h5", format="gwcat2", spin_basis="chieff",
           waveform_policy="mixed-first", nsamp=4096, seed=0)

# ── 7. Export the O3+O4 selection function ───────────────────
# chieff_reference keeps each campaign's exact component spin draw and divides
# in the isotropic reference prior the PE side assumes (magnitudes uniform on
# [0, 0.99]).  The legacy chi_eff swap (to_darksirens) refuses rpo4ab, whose
# spins are not drawn uniform-isotropic.
sel_o3 = SelectionSet("injections/injections-O3-BBH/endo3_bbhpop-LIGO-T2100113-v12.hdf5")
sel_o4 = SelectionSet("injections/injections-O4ab/samples-rpo4ab-1366933504-55469568-clipped.hdf")
combined = CombinedSelectionSet([sel_o3, sel_o4])
combined.export("selection_bbh.h5", format="gwcat2",
                spin_basis="chieff_reference", spin_reference_amax=0.99,
                far_threshold=1.0)

# ── 8. Validate before running darksirens ────────────────────
# strict=True raises on every failed check; without it some cross-file checks
# only warn and record the failure in the returned dict.  As written, this
# step RAISES ValueError on a store of the GWTC releases, strict or not, until
# the owner settles two open choices (CHANGES.md, options 2 and 9):
#   - any validate refuses the Mixed-label events that divide out a borrowed
#     spin prior unless a spin-prior allow-list names them (on the production
#     store, 144 of these 249 events; xcheck_reference_spin_prior_source);
#   - strict=True also refuses the PE rows above the 0.99 spin ceiling, which
#     step 6 keeps (there, 1,010 rows in 46 events;
#     xcheck_reference_spin_support).
results = validate_export("gw_bbh.h5", "selection_bbh.h5", strict=True)

# The variant that passes all 120 checks there takes both choices, which the
# owner has NOT approved: step 6 with drop_spin_above_ceiling=True (the rows
# above the ceiling are removed before the draw, so the samples differ) and
# an allow-list of every event whose prior_source_kind_spin_per_event is not
# own_analytic.
# bbh.export("gw_bbh_cut.h5", format="gwcat2", spin_basis="chieff",
#            waveform_policy="mixed-first", nsamp=4096, seed=0,
#            drop_spin_above_ceiling=True)
# results = validate_export("gw_bbh_cut.h5", "selection_bbh.h5", strict=True,
#                           spin_prior_allow_list="spin_prior_allow_list.json")

# ── 9. Run darksirens ────────────────────────────────────────
# darksirens-core reads this gwcat-2.0 pair.  The legacy darksirens reads the
# gwcat-1.0 files of GWCatalog.to_darksirens and SelectionSet.to_darksirens.
```

## BBH event selection

gwcat uses `allowed_names` to gate which events enter the export, bypassing
the need for reliable FAR/p_astro values (which are not in per-event PE files
and can be hard to fetch in bulk).

```python
from gwcat.bbh_allowed_names import fetch_bbh_list, refresh_bbh_list, BBH_ALL

# The population sample: the curated, bundled GWTC-5.0 list -- 259 BBH from
# O1-O4b with FAR < 1/yr, non-BBH exclusions applied.  No network.
bbh_names = BBH_ALL

# A live GWOSC candidate list (network): a mass cut with NO FAR cut, so it is
# not the population sample (about 273 names expected: the 2026-09-24
# cumulative table and the live endpoint on 2026-12-12).
candidates = fetch_bbh_list()

# Maintenance: print, per observing run, the live names the bundled event-list
# files do not hold yet.  Check each against the population Event_list first.
refresh_bbh_list()
```

`fetch_bbh_list()` queries `gwosc.org/api/v2/event-versions` for every version
of every event, without `lastver` and without a server-side mass filter. Only
versions from an LVK GWTC catalog count, and the highest of them decides: the
event is kept when that version is in a confident list and its
`mass_2_source` exceeds `m2_min` (3 M⊙). An event LVK later moved to a
marginal or auxiliary list (GW190424_180648, GW190909_114149) stays out, and
the curated non-BBH exclusions are removed. Names come back as the store
spells them: GWOSC's date-only names of the O1/O2 events, GW190412 and
GW190521 are mapped to their full GWTC names. Offline it falls back to `BBH_ALL`
with a warning; `require_live=True` refuses instead, and
`fetch_bbh_list_with_source()` says which list you got.
`get_bbh_allowed_names()` replaces the curated list with a live one only when
`adopt_live_list=True`.

A name whitelist is not automatically reproducible on the injection side. The
259-event list coincides with a posterior-median m2 >= 3 M⊙ cut, which an
uncut selection file does not apply; `gwcat validate` warns when a
whitelisted PE file meets a selection with no class cut.

`allowed_names` composes with the other `select()` cuts, but a cut on a
per-event point estimate has no injection-side counterpart:

* `m1_src_range` / `m2_src_range` / `sky_area_max` are refused at export
  unless declared (`allow_unpaired_point_estimate_cuts=True` on `select()` or
  the export), and a declared cut is recorded as `point_estimate_cuts`;
* `snr_min` cuts on the posterior-median SNR: it warns about, and records as
  `n_events_missing_snr`, events dropped only because their SNR is unknown,
  and `gwcat validate` refuses any PE file cut on it;
* the FAR cut is inclusive (`far <= far_max`, recorded as `far_cut_operator`)
  while the injection mask is strict, and events sitting on the rounded
  threshold are named.

```python
# The whitelist passed directly to the exporter (skips a separate select()).
# compact_type=None avoids adding a derived compact-type gate on top of the
# authoritative whitelist.
cat.to_darksirens(
    "gw_bbh.h5",
    compact_type=None,
    allowed_names=bbh_names,
    nsamp=4096,
    cosmology=(67.74, 0.3089),
)
```

## Incremental updates with `merge_store`

When a new catalog drops, append without re-ingesting the full set:

```python
from gwcat import merge_store
from gwcat.fetch import fetch_catalog

new_paths = fetch_catalog("GWTC-5", data_dir="./GWTC")
merge_store("store.h5", new_paths)   # rows already stored are skipped, FAR auto-fetched
```

## Quick start (CLI)

One console script, `gwcat`, with a subcommand per pipeline stage:

```bash
gwcat fetch --out store.h5                            # download all PE + build (FAR auto-fetched)
gwcat fetch --out store.h5 --no-event-table           # skip GWOSC FAR/p_astro fetch
gwcat fetch --catalog injections-O3-BBH               # O3 BBH injection set
gwcat fetch --catalog injections-O4ab                 # O4a+b injection set
gwcat fetch --catalog all                             # PE + all injection sets
gwcat fetch --catalog GWTC-5 --dry-run                # preview files
gwcat fetch --no-resolve                              # skip concept DOI resolution

gwcat ingest --glob "./GWTC/GWTC5/*.h5" --out store.h5              # raw PE files -> store.h5
gwcat ingest --glob "./GWTC/GWTC5/*.h5" --out store.h5 \
             --sample-sets all --cache-dir ./cache                   # PR6/PR8 options

gwcat inspect store.h5                                # events, sample sets, params,
                                                       # availability, source classes
gwcat inspect store.h5 --json                         # same, machine-readable

# gwcat-2.0 pair for O3 + O4ab (population.txt: full event names, one per line)
gwcat export pe store.h5 --out gw_bbh.h5 --format gwcat2 --parameter-space chieff \
    --event-list population.txt --waveform-policy mixed-first --nsamp 4096 --seed 0
gwcat export selection endo3_bbhpop-LIGO-T2100113-v12.hdf5 \
    samples-rpo4ab-1366933504-55469568-clipped.hdf --out selection_bbh.h5 \
    --format gwcat2 --parameter-space chieff_reference --spin-reference-amax 0.99 \
    --far-threshold 1.0

# As written this pair is REFUSED (exit 1, with or without --strict) on a store
# of the GWTC releases, until the owner settles two open choices (CHANGES.md,
# options 2 and 9).  Every validate refuses the Mixed-label events that divide
# out a borrowed spin prior unless a spin-prior allow-list names them (154 of
# the 259 production events; xcheck_reference_spin_prior_source), and --strict
# also refuses the PE rows above the 0.99 spin ceiling, which this export keeps
# (1,168 rows in 54 events; xcheck_reference_spin_support).
gwcat validate --strict gw_bbh.h5 selection_bbh.h5    # exit 1 as written, see above

# The variant that passes (120 of 120 checks on the production store) takes
# both choices, which the owner has NOT approved: a PE file exported with
# --drop-spin-above-ceiling (the rows above the ceiling are removed before the
# draw, so the samples differ), and an allow-list of every event whose
# prior_source_kind_spin_per_event is not own_analytic.
gwcat export pe store.h5 --out gw_bbh_cut.h5 --format gwcat2 --parameter-space chieff \
    --event-list population.txt --waveform-policy mixed-first --nsamp 4096 --seed 0 \
    --drop-spin-above-ceiling
gwcat validate --strict gw_bbh_cut.h5 selection_bbh.h5 \
    --spin-prior-allow-list spin_prior_allow_list.json   # list NOT APPROVED (option 9)

# gwcat-1.0 files for the legacy darksirens.  `gwcat selection` is the v1
# chi_eff swap: it needs uniform-isotropic spin draws and refuses O4ab.
gwcat export-darksirens store.h5 --out gw_v1.h5 --event-list population.txt \
    --waveform-policy mixed-first --cosmology 67.74,0.3089 --nsamp 4096 --seed 0
gwcat selection --injections endo3_bbhpop-LIGO-T2100113-v12.hdf5 \
    --out selection_v1.h5 --far-threshold 1.0
```

`--event-list` refuses names the store does not hold (and suggests the store's
spelling for a date-only name); `--allow-missing-events` restores the old skip
and records `event_list_missing_names` in the validation summary. Date-only
names (`GW150914`) resolve only for the 23 historical discovery names in
`gwcat.population_samples.HISTORICAL_DATE_ONLY_NAMES`. No selection command
needs `--H0`/`--Om0`: each campaign's Jacobian uses its own cosmology (the
shipped `dluminosity_distance_dredshift`, else its detected generation
cosmology), and an override that differs from a detectable generation
cosmology warns, since the result is not a valid draw density.

Run `gwcat --help` / `gwcat <subcommand> --help` for the full flag reference.
See `examples/bbh_workflow.md` and `examples/all_cbc_workflow.md` for the
complete full-data command sequences, and `examples/tutorial_fake_data.md` +
`examples/make_fake_store.py` for a fully offline walkthrough on synthetic
data (`make → inspect → export-darksirens → selection → validate`) that
mirrors what `tests/test_cli.py` drives end-to-end.

The standalone `gwcat-fetch` / `gwcat-ingest` scripts still work unchanged
(same flags, same behavior) but are deprecated: they print a one-line pointer
to `gwcat fetch` / `gwcat ingest` on stderr before delegating.

### PE provenance: release cosmology, label maps, spin support (GW-40)

```bash
# Ingest every sample set, no live GWOSC fetch.  The GWTC-2.1/3 `_cosmo`
# (release-reweighted) distance priors take their cosmology from the cited
# per-catalog table gwcat/data/release_reweight_cosmology.yaml (LAL Planck15
# 67.90/0.3065); pass --release-reweight-cosmology-table to use another.
gwcat ingest --glob "$R/GWTC-2p1/*.h5" --glob "$R/GWTC-3/*.h5" \
    --glob "$R/GWTC-4p1/*.hdf5" --glob "$R/GWTC-5/*.hdf5" \
    --out store.h5 --sample-sets all --no-event-table

# Explicit per-event labels, spin support cut to the declared ceiling.
gwcat export pe store.h5 --out pe.h5 --format gwcat2 --parameter-space chieff \
    --event-list population_259.txt \
    --waveform-policy event-map --sample-set-map sample_set_map.json \
    --drop-spin-above-ceiling --nsamp 4096 --seed 0 --amax auto

# A chieff PE + chieff_reference selection pair refuses events whose spin prior
# is not their label's own analytic declaration unless they are allow-listed.
gwcat validate --strict pe.h5 sel.h5 --spin-prior-allow-list allow.txt
```

* **Release-reweight table.** Every store row records `dL_prior_cosmology_name`,
  `dL_prior_cosmology_source` (`documented` / `inferred_from_z(dL)`) and the
  table's sha256.  `meta_data/cosmology` is never read.  A `_cosmo` file of a
  catalog the table lacks is refused.  The pre-GW-40 astropy default is bundled
  as `release_reweight_cosmology_legacy_astropy.yaml`, for regressions only.
  PE exports carry the choice per event (`dL_prior_cosmology_source_per_event`,
  `dL_prior_cosmology_table_sha256_per_event`, and
  `release_reweight_cosmology_table_ids` naming each table), and
  `gwcat validate --require-exact-priors` refuses events evaluated with the
  legacy table (files written before this record pass with a warning).
* **Per-prior provenance.** Each row records `prior_source_{label,kind}_{mass,
  spin,dL}`; kinds are `own_analytic`, `sibling_inherited`,
  `config_file_declared` (LALInference `engine/a_spin{1,2}-max`),
  `assumed_default`, `release_reweighted`, `constituent_mixture`.  gwcat-2.x
  PE exports carry them as `prior_source_kind_*_per_event`; the v1
  `to_darksirens` carries the spin one (`prior_source_kind_spin_per_event`).  **Changed meaning:**
  `chi_eff_amax_source_per_event` now holds the spin prior's source KIND
  (`own_analytic`, `sibling_inherited`, ...) whenever the ceiling came from
  the store; the pre-GW-40 value (`analytic` / `fallback` / `caller`) moved to
  `chi_eff_amax_resolution_per_event`.  A consumer that matched the string
  `analytic` must read the resolution attr instead.  A combined `Mixed` row
  also records what each constituent's config declares
  (`spin_amax_config_per_constituent`; PE attr
  `spin_amax_config_per_constituent_per_event`, JSON
  `{label: [a1_max, a2_max] | null}`).
* **Population resolver.** `population_resolver_inputs` records the resolved
  names under two digest recipes, each labelled: `allowed_names_digest`
  (gwcat's blake2b `event_list_digest`) and `allowed_names_sha256` (sha256 of
  the sorted names one per line, the v1 recipe).  `population_resolver` says
  the exported set EQUALS the bundled resolver's output; it is not a call
  trace.
* **`event-map`.** `sample_set_map.json` is `{event: label, ...,
  "substitutes": {event: reason | {"label": fallback, "reason": ...}}}` (or
  `{"events": {...}, "substitutes": {...}}`), or a popsummary file's
  `events`/`event_sample_IDs`.  A substitute that names a `label` replaces the
  mapped label (recorded as `original_label`) and must be in the store; a
  reason-only substitute marks the mapped label itself as the substitute.  An
  unmapped event, or a mapped label the store lacks with no declared
  substitute, fails.  `--nrsur-q-rule FRAC` refuses an
  NRSur7dq4 label whose `IMRPhenomXPHM-SpinTaylor` posterior has more than FRAC
  of its mass at q < 1/6 (or substitutes it with `--nrsur-q-rule-substitute`)
  and verifies declared `nrsur_q_rule` substitutes.  Substitutes are written
  to the PE file with their reasons.
* **`--drop-spin-above-ceiling`.** Drops raw samples with `a_i > amax_i` before
  resampling (exact rejection to U(0, amax)).  It runs after any `--z-max`
  cut: `n_dropped_spin_above_ceiling_per_event` counts the samples removed
  from the z <= z_max pool, `n_above_spin_ceiling_raw_per_event` the whole raw
  label (counted with or without the cut; -1 where it cannot be counted), and
  `spin_ceiling_cut_order` says which.  `n_exported_above_spin_ceiling_per_event`
  counts the exported rows above the declared ceiling (0 under the cut).  The
  cut is off by default.  Without it a `chieff` PE file keeps rows that a
  `chieff_reference` selection gives zero weight: the PE builder warns, and
  `gwcat validate --strict` refuses the pair (`xcheck_reference_spin_support`).
* **`--constituent-mixture-prior`** (ingest; only for policies that use
  `C00:Mixed`): a mixture of the constituents' own priors, with the mixing
  fractions verified row by row.  Every `Constraint` of a constituent enters
  the support (NRSur7dq4's total-mass cut used to be dropped), and a
  `Constraint` the support cannot implement refuses the mixture.
  `--constituent-mixture-convention {equal_weight,own_prior}` chooses equal
  weights (the default) or each row's own constituent prior, recorded in the
  row's prior sources.  Without the option a Mixed row borrows one
  constituent's prior (the constituents its `meta_data/combined` record names
  first, then its siblings) and records `mixed_constituent_labels` /
  `mixed_constituent_priors`; a mismatch between them warns.
* **Ingest guards (all off by default).**
  `--refuse-mixed-prior-mismatch` (`IngestConfig(mixed_prior_mismatch="raise")`)
  refuses a Mixed row whose constituents declare different analytic priors;
  `--refuse-spin-above-amax` (`spin_exceeds_amax="raise"`) a row whose spin
  samples exceed its resolved ceiling (recorded as `spin_sample_max_1/2`);
  `--refuse-defaulted-cosmology` (`defaulted_cosmology_fatal=True`) a
  cosmology-dependent distance prior that names no cosmology.  The distance-
  prior KS threshold is `max(prior_ks_max, ` the Kolmogorov critical value at
  `prior_ks_alpha` (1e-3) for the row's N`)`, with `dL_prior_ks_threshold`,
  `dL_prior_n_prior_samples`, `dL_prior_frac_mass_uncovered`,
  `dL_prior_frac_samples_outside` and `dL_prior_bounds_pvalue` recorded per
  row (`prior_bounds_pvalue_min`, 1e-3).  An (event, sample set) repeated in one
  build raises `DuplicateSampleSetError`.  The store records its writer
  version and commit, the `IngestConfig`, the release-table sha256 and its
  inputs (`gwcat.ingest.read_store_provenance`).
* **Exact priors (GW-40i).** Both analytic factors of `p_pe` and of a
  chieff-type `pdraw` are evaluated exactly, not interpolated:
  * the isotropic uniform-magnitude `p_iso(chi_eff | q, amax)` by the
    closed-form convolution of `gwcat.chi_eff_exact` (non-cancelling split at
    the two log singularities, `Li2` via `scipy.special.spence`, graded
    Gauss-Legendre at the support edge, double-double geometry): <= 3.1e-14
    relative against an independent mpmath quadrature on 5,365 points spanning
    q = 1e-8 ... 1, chi_eff = 0, every kink and |chi_eff| -> amax; ~3 s for
    3.6M rows.  The legacy 200 x 2000 bilinear table (`ChiEffPrior`) was up to
    ~1e-2 off in ln p (up to 7.0e-3 on the 4096-row 259-event PE);
  * the `UniformSourceFrame` / `UniformComovingVolume` distance prior at the
    row's resolved cosmology, normalised over the declared `[dmin, dmax]`, from
    Gauss-Legendre cosmology integrals and a Newton `z(dL)` (no table):
    <= 1.4e-15 relative against mpmath.  The legacy bilby object interpolates a
    1000-point grid (ln-shape error up to 7.4e-3 on the 4096-row 259-event PE,
    4.4e-2 over GW230814_230901's raw samples).

  Products record `chi_eff_prior_impl` (`exact` / `grid`) with
  `chi_eff_prior_method`, and `dL_prior_impl` per store row (PE attr
  `dL_prior_impl_per_event`); `gwcat validate` refuses a PE/selection pair
  whose `chi_eff_prior_impl` differs.  **`--legacy-grid-priors`** (on `ingest`,
  `export pe`, `export selection`, `export-darksirens`, `selection`) restores
  the pre-GW-40i interpolated evaluations bit for bit, for regressions against
  older products only; in Python, `with gwcat.spin.chi_eff_prior_impl("grid"):`
  and `IngestConfig(dL_prior_impl="auto")`.  A legacy regression needs the
  flag on BOTH the ingest and the export: an exact store exported with the
  flag (or a legacy store exported without it) is a *mixed* product, which the
  PE builder warns about and `gwcat validate --strict` refuses (as it refuses a
  pair where only one file records `chi_eff_prior_impl`).
  **`gwcat validate --require-exact-priors`** refuses anything but an exact
  product: every `dL_prior_impl_per_event` `exact`/`analytic`, and
  `chi_eff_prior_impl == "exact"` on each side that carries a chi_eff factor.

### Mock data

A synthetic campaign run through gwcat's own builders is labelled by its
inputs, not by the exporter, so the label travels with the data:

* **Store.** `build_store(..., mock_data=True)` (or the record writer
  `ingest._write_store_from_records(..., mock_data=True)` a mock bridge calls)
  writes a file-level `mock_data=True` attr. `GWCatalog(...).mock_data` reads
  it, and every view inherits it.  A merge is mock when a row it writes came
  from a mock store (with a warning when a mock and a real store are merged);
  `merge_store(..., mock_data=None)` inherits the existing store's flag, and
  `mock_data=True` marks appended synthetic PE.
* **Injections.** An injection file whose root attrs carry `mock_data=True`
  is synthetic; `SelectionSet(...).mock_data` reads it, and a
  `CombinedSelectionSet` is mock when any campaign is.
* **Exports.** Every PE export (2.x and the v1 `to_darksirens`) writes
  `mock_data` from the store, which is what darksirens reads to announce
  mock data. Selection exports write `mock_data=True` when the injections are
  flagged. `build_pe_product` / `build_selection_product` take
  `mock_data=None` (inherit); `True` adds the label to an input written
  outside gwcat, and `False` asserts a real input (it raises on a flagged one).
* **Real data is untouched.** The attr is written only when True on stores
  and selection exports (absent means real), and a PE export from a real
  store still writes `mock_data=False`, so real-data stores and exports are
  byte-identical to before.
* **Validation.** For gwcat-2.x pairs `gwcat validate` accepts
  `mock_data=True`, requires a boolean on the PE side, and warns (does not
  fail) when only one side of a pair is mock.  The format 1.0 validator does
  not check `mock_data`. The flag is provenance, not a pairing declaration, so it is not in
  the 2.1 `contract` or `contract_hash`.

### Validation summaries

Every `gwcat ingest` / `gwcat export-darksirens` / `gwcat selection` run
writes `<out>.validation_summary.json` and `<out>.validation_summary.md`
next to its output by default (pass `--no-summary` to skip). At the library
level this is opt-in via `write_summary=True` on `build_store`,
`GWCatalog.to_darksirens`, and `SelectionSet`/`CombinedSelectionSet.to_darksirens`
(default `False`, so existing calls are unaffected). The `.md` is a
human-rendering of the exact same dict written to `.json` -- never a separate
computation.  The `.json` is strict JSON (a NaN is written as `null`); both
are written atomically, a gwcat-2.x summary carries the `output_sha256` of the
file it describes, and a re-export removes the previous summary before the
new file is published.

Fields actually reported (never fabricated -- a value not available from the
store/export is simply omitted): `package_version`, `schema_version`,
`n_events`, `event_names`, `stored_parameters`, `missing_required_parameters`,
`missing_optional_parameters`, `partial_availability` (per-parameter count of
events where it is NaN-filled), `source_class_counts`, `waveform_counts`,
`approximant_counts`, `sample_set_counts_per_event`, `far_missing_count`,
`far_available_count`, `p_astro_available_count`, `per_event_cosmology_present`
/ `per_event_cosmology_varies`, plus per-`kind` fields:

* `kind="ingest"` (from `build_store`): `n_files_provided`,
  `n_unique_events_ingested`, `n_rows_ingested`, `sample_sets_mode`,
  `source_file_checksums` (when `file_provenance` was passed).
* `kind="darksirens_export"` (from `GWCatalog.to_darksirens`):
  `n_events_considered`, `n_events_exported`,
  `n_events_skipped_after_selection`, `event_names_exported`,
  `source_class_filter`, `event_list_filter`, `far_policy`,
  `allow_missing_far`, `require_far`, `n_events_missing_far`,
  `spin_prior_mode`, `chi_eff_prior_applied_to_p_pe`, `cosmology_mode`,
  `cosmology_override_used`, `cosmology_per_event_varies`, `waveform_policy`,
  `approximant`, `homogeneous_sample_sets`.
* `kind="selection_export"` (from `SelectionSet`/`CombinedSelectionSet`):
  `n_campaigns`, `n_injections_total`, `n_injections_before_filter`,
  `n_injections_after_filter`, `n_detected`, `ndraw`, `far_threshold`,
  `significance_columns`, `source_class_counts_detected`, `cosmology_H0`,
  `cosmology_Om0`, `p_astro_available` (always `False` -- selection files
  never carry per-injection `p_astro`).

## Modules

### `GWCatalog` — query + explore + export

```python
cat = GWCatalog("store.h5")
cat.summary()                                     # compact event table
cat.event_names                                   # array of GW names

# Metadata-based selection (no I/O, all cuts composable)
bbh = cat.select(
    allowed_names=bbh_names,                      # authoritative BBH list (recommended)
    snr_min=8.0,
    m1_src_range=(5, 100),
    sky_area_max=500,                             # requires healpy at ingest
)

# FAR/pastro cuts still available when event_table was populated at ingest
bbh = cat.select(compact_type="BBH", far_max=1.0, pastro_min=0.9)

# --- Source-class selection (BBH / NSBH / BNS / all-CBC) ---
# Filters on per-event source_class metadata (falls back to compact_type),
# NOT on a static event-name list.  "cbc" = all compact-binary classes.
bbh  = cat.select(source_class="bbh")
nsbh = cat.select(source_class="nsbh")
bns  = cat.select(source_class="bns")
cbc  = cat.select(source_class="cbc")             # everything

# --- User event-list filtering ---
sub = cat.select(event_list="my_events.txt")      # one name per line, # comments ok
sub = cat.select(event_list=["GW150914", "GW170817"])

# --- Missing-FAR policy on far_max cuts ---
# far_max must be finite and > 0 (None = no FAR cut): NaN, inf, 0 or a
# negative value raises, as --far-max refuses them on the command line.
# Public metadata may not expose FAR; far_available=False is a valid state.
sub = cat.select(far_max=1.0, allow_missing_far=True)  # keep, warn, record
sub = cat.select(far_max=1.0, require_far=True)        # fail loudly if any FAR missing
# default: drop missing-FAR events (with a warning).  to_darksirens records the
# choice in output attrs: far_policy, allow_missing_far, require_far,
# n_events_missing_far, source_class_filter, event_list_filter.

# Read posterior samples
d = bbh.get(["mass_1", "luminosity_distance"])    # flat concatenated
d = bbh.get(["mass_1"], per_event=True)           # list of arrays per event

# Derived quantities (computed on demand, not stored)
q   = bbh.mass_ratio()
Mc  = bbh.chirp_mass(frame="source")
chi = bbh.chi_eff()
m1s, m2s = bbh.source_masses(cosmology=(67.74, 0.3089))
```

### `SelectionSet` — injection processing (all CBC)

Reads both LVK injection formats:
- **`events/` format** (O4 sets, Zenodo 19500064): modern format with log-joint draw PDF
- **`injections/` format** (O3 BBH, Zenodo 7890437): legacy format with factored draw PDF components
- **cumulative multi-run mixtures** (GWTC-5.0 O1–O4b, Zenodo 19500052): one
  `events` file whose rows come from six runs. gwcat recognises it
  (`SelectionSet.campaign_kind == "cumulative_mixture"`), assigns each row to a
  run from `time_geocenter` alone (`gwcat.observing_runs`), and applies the
  release's detection rule **per run**: semianalytic SNR on the O1/O2 rows,
  that run's own search FARs on the O3/O4 rows.  Three silent footguns are
  refused rather than exported: a FAR-only cut (it detects no O1/O2 row while
  their draws and exposure stay in the normalisation), the `chieff`
  substitution basis (the spins are not isotropic and a joint density cannot
  prove they are), and combining the mixture with endo3/rpo4ab (double-counted
  exposure).  The production command is

  ```bash
  gwcat export selection mixture-semi_o1_o2-real_o3_o4a_o4b-cartesian_spins_20260410130052UTC-clipped.hdf \
      --out selection.h5 --parameter-space chieff_reference --spin-reference-amax 0.99 \
      --detection-policy lvk-cumulative --far-threshold 1.0 --snr-threshold 10 --sky-marginal
  ```

  and the file records, aligned with `run_labels` (one entry per run),
  `detection_rule_per_run`, `n_detected_per_run` (summing to
  `n_detected_mixture`) and `T_definition_per_run` (O1/O2 coincident
  livetime, O3 endo3 analysis time, O4 monthly wall-clock time); aligned with
  `mixture_components` (O1, O2, O3, O4 -- O3a/O3b and O4a/O4b share one
  exposure each) the derived `N_per_component`/`T_per_component_s` with
  `T_definition_per_component`, mapped by `component_of_run`;
  `detection_policy` (the rule actually applied; the request is in
  `detection_policy_requested`); and `sky_marginalized` (the mixture has no
  sky columns).  A FAR-only cut is refused on ANY injection file with
  semianalytic rows (nonzero semianalytic SNR, no finite FAR), not only on the
  mixture; `--acknowledge-semianalytic-excluded` cannot be combined with
  `--snr-threshold`.

Selection products are **not BBH-only**.  Pass `source_class` to subset the
injections by source class — BBH / NSBH / BNS / MassGap / `cbc` (all
compact-binary classes).  Injections are classified by their *injected*
source-frame component masses using the **same shared mass-threshold classifier**
(`gwcat.source_class.classify_by_mass`, NS/BH split at 3 M⊙) that labels PE
events.  The same threshold is applied to different quantities, though: PE
events are classified from posterior-median masses and injections from their
injected true masses, so a `bbh`/`bbh` pair does not describe one cut, and
`gwcat validate` refuses it (`xcheck_source_class_estimator`).  Prefer no
class cut on either side, with the classes modelled in the population.
`source_class=None` (the default) applies no restriction and is
byte-identical to the pre-existing export.

```python
sel = SelectionSet("injection_file.hdf")          # each campaign's own cosmology
sel.n_injections                                  # total in file
sel.detection_efficiency(far_threshold=1.0)       # fraction detected
sel.source_class_mask("nsbh")                     # boolean mask by injected mass
sel.export("selection.h5", spin_basis="component", far_threshold=1.0)
```

The Jacobian cosmology needs no `H0=`/`Om0=`: a file that ships
`dluminosity_distance_dredshift` uses it, any other uses the generation
cosmology detected from its (z, dL) pairs (a named astropy cosmology with
radiation gets that object's Jacobian).  An override that differs from a
detectable generation cosmology warns, because the draw density is fixed by
the file and the result is not a valid density.

**Source-class filtering is subsetting, not reweighting.** `ndraw`
(`total_generated`) is left unchanged, following the Essick et al. (2023)
multi-campaign estimator; the analyst **must** pair a class-filtered selection
file with a PE export filtered to the *same* class(es).  Every export records
explicit provenance in its attrs:

- `pdraw_state` — what the exported `pdraw` represents after all manipulations
  (draw density in the `(m1det, q, dL)` basis with the 1-D chi_eff prior swapped
  in, normalised by `T_obs` and injection weights);
- `source_class_filter`, `source_class_method`, `nsbh_mass_threshold`,
  `n_injections_before_filter`, `n_injections_after_filter`, and a
  `source_class_filter_note` when a filter was applied;
- search/significance provenance: `significance_columns` (which FAR pipeline
  columns were thresholded), `significance_type`, `significance_far_threshold`,
  `significance_available`, and `p_astro_available=False` (explicit absence —
  no per-injection `p_astro` is used for thresholding), mirroring the FAR
  contract;
- per campaign: the GPS span and its source, the observing runs covered,
  `T_obs_yr`, the injection file's path, size and sha256, the p_astro columns
  carried (`p_astro_used_for_detection=False`), the generation cosmology and
  model, `pdraw_normalisation`, and `injection_draw_domain_per_campaign` (the
  mass and redshift box each campaign declares, with `_mismatch`,
  `_mismatch_detail`, `_policy` and `_applied`).  A campaign drawn past
  another's declared domain (rpo4ab against endo3's mass and redshift bounds)
  warns.  `export(..., draw_domain="intersection")` (Python only) keeps only
  the detected injections inside the domain every campaign declares; `ndraw`
  is unchanged, so the population model and the PE samples must be truncated
  to the same domain.

### `CombinedSelectionSet` — multi-campaign combination

Combines injection sets from different observing runs following
Essick et al. (2023), with proper ndraw reweighting.  `source_class` applies
per campaign (again subsetting only — the `N_k / N_total` fractions are
unchanged):

```python
sel_o3 = SelectionSet("endo3_bbhpop-LIGO-T2100113-v12.hdf5")
sel_o4 = SelectionSet("samples-rpo4ab-1366933504-55469568-clipped.hdf")
combined = CombinedSelectionSet([sel_o3, sel_o4])
combined.export("selection_bbh.h5", spin_basis="chieff_reference",
                spin_reference_amax=0.99, far_threshold=1.0)
```

The same campaign twice (by path or by content) and two campaigns over
overlapping GPS time are refused; the v1 writer `to_darksirens` (the
`gwcat selection --injections A B` command) refuses the same path twice and
overlapping GPS time too.  The scalar `cosmology_H0` / `cosmology_Om0`
is the cosmology every campaign's `pdraw` used, and NaN when they differ or
none was used (as for O3 + O4ab); read `cosmology_*_per_campaign`.

### `validate_export` — pre-flight checks & cross-validation

```python
from gwcat import validate_export
results = validate_export("gw_bbh.h5", "selection_bbh.h5", strict=True)
# Internal checks: array lengths, p_pe/pdraw finite+positive, source≤detector
# masses, format versions.
```

When a selection file is supplied, `validate_export` **cross-validates the PE
export against the selection export** (the point is to stop a file that looks
valid while carrying the wrong prior/cosmology/source class).  With
`strict=True` every failed check raises `ValueError`; without it most
contract mismatches still raise, but some only warn and record the failure in
the returned dict, so read it.  Use `strict=True` whenever the pair gates an
analysis:

- **spin-prior contract** — `spin_prior_mode` must match and the
  `chi_eff_prior_applied_to_p_pe` / `chi_eff_prior_applied_to_pdraw` flags must
  agree, so the chi_eff prior is applied exactly once end-to-end;
- **cosmology** — the selection cosmology must match the PE cosmology; when the
  PE export carries per-event cosmologies (`cosmology_per_event_varies=True`),
  every per-event value is compared against the selection's cosmology.  For
  gwcat-2.x files that is each campaign's recorded cosmology, not the scalar,
  and a varying PE cosmology without per-event arrays is refused;
- **source-class compatibility** — the PE and selection `source_class_filter`
  attrs must resolve to the same canonical class set (the injections must cover
  the same source class(es) as the PE events).

### `merge_store` / `merge_stores` — incremental ingest

```python
from gwcat import merge_store, merge_stores
merge_store("store.h5", new_pe_paths)             # appends PE files in place
merge_store("store.h5", new_paths, out_path="store_v2.h5")  # or to a new file
merge_stores("a.h5", "b.h5", "merged.h5")         # merge two existing stores
```

Row identity is `(event_name, sample_set_name)`: a row of a new sample set
for a known event is added, and a duplicate is skipped with a warning
(`on_duplicate_key="refresh"` replaces it instead).  An event's preferred row
is one key whatever its label, so a re-release whose preferred label changed
replaces, or is skipped against, the old preferred row instead of adding a
second one.  Both merges are **schema-preserving**: the output holds the *union* of parameters across the
inputs.  A parameter present in only some events (e.g. BNS tidal columns absent
from BBH events) is kept as a full column, NaN-filled for the events that lack
it and marked unavailable in the availability mask — never silently dropped by
intersection.  Meta fields merge as a union too, with explicit-absence defaults
(NaN for floats, `""` for strings).

### `fetch_catalog` — Zenodo downloader

Resolves concept DOIs to the latest version by default.

```python
from gwcat.fetch import fetch_catalog, RELEASES, INJECTION_RELEASES

# PE samples
fetch_catalog("GWTC-2.1")                        # → ./GWTC/GWTC-2p1/
fetch_catalog("GWTC-5")                           # both Part 1 + Part 2

# Injection sets
fetch_catalog("injections-O3-BBH")                # O3a+O3b BBH-pop (Zenodo 7890437)
fetch_catalog("injections-O4ab")                  # O4a+b (Zenodo 19500064)
fetch_catalog("injections-O1O2O3O4")              # cumulative O1–O4b (Zenodo 19500052)
```

### Release manifests (`gwcat.manifests`)

Everything `fetch_catalog` needs to know about a release — Zenodo record/concept
IDs, the per-release file-name filter, description, observing run(s) — is
declarative data, not Python: it lives in YAML manifests bundled under
`gwcat/manifests/releases/*.yaml` (PE data releases) and
`gwcat/manifests/injections/*.yaml` (injection/selection sets). `fetch.py`
builds `RELEASES`/`INJECTION_RELEASES` from these manifests at import time; it
contains no per-release data of its own.

```python
from gwcat.manifests import list_releases, get_manifest

list_releases()                    # every bundled release + injection manifest name
manifest = get_manifest("GWTC-5")  # -> ReleaseManifest
manifest.record_ids                # [20348005, 20348006]
manifest.observing_run             # "O4b"
manifest.products["pe_samples"].matches("IGWN-GWTC5-v1-GW240601_000000.hdf5")  # True
```

#### Adding a new release

Adding a new release requires **only a new manifest file** — no changes to
`fetch.py` or any other downloader code:

1. Drop a new YAML file into `gwcat/manifests/releases/` (or `injections/`
   for a selection-function product), following the schema documented in
   `gwcat/manifests/__init__.py` (release, observing_runs, description,
   records, products, metadata, validation).
2. `fetch_catalog("your-new-release")` will pick it up automatically.

`get_manifest()` also accepts a filesystem path to a YAML file directly, so a
manifest can be tried out (or used permanently) without adding it to the
bundled package at all:

```python
get_manifest("/path/to/my_release_manifest.yaml")
```

Manifests are validated on load; `validate_manifest()` raises a
`ManifestValidationError` naming the offending file and field for anything
missing or malformed (required top-level fields, record IDs, product file
filters, metadata/validation blocks).

### `fetch_bbh_list` / `BBH_ALL` — BBH event list

```python
from gwcat.bbh_allowed_names import fetch_bbh_list, refresh_bbh_list, BBH_ALL

BBH_ALL                    # curated population sample: 259 BBH, O1-O4b, FAR < 1/yr
fetch_bbh_list()           # live GWOSC candidates: mass cut, no FAR cut (~273)
refresh_bbh_list()         # print live names the bundled per-run files lack
```

`BBH_ALL` is the union of the bundled per-run files under
`gwcat/data/event_lists/` minus the curated non-BBH exclusions.
`fetch_bbh_list()` is described under "BBH event selection" above; it is a
candidate list for refreshing the curated one, not a population sample.

### Offline mode & metadata provenance

`gwcat.fetch` keeps two concerns separate: **file discovery/download** from
Zenodo (`list_files`, `fetch_catalog`) and **event-metadata discovery** from
GWOSC (`fetch_event_table_gwosc`, `fetch_bbh_names_gwosc`) — see the
`gwcat/fetch.py` module docstring. Both support the same local-cache /
offline-mode contract:

```python
from gwcat.fetch import fetch_catalog, fetch_event_table_gwosc

# Populate the cache while online (writes raw JSON responses, with a fetch
# timestamp, under <cache_dir>/metadata/).
fetch_catalog("GWTC-5", data_dir="./GWTC", cache_dir="./GWTC/.cache")
fetch_event_table_gwosc(cache_dir="./GWTC/.cache")

# Later, fully offline: read ONLY the cache, never touch the network.
fetch_catalog("GWTC-5", data_dir="./GWTC", cache_dir="./GWTC/.cache", offline=True)
fetch_event_table_gwosc(cache_dir="./GWTC/.cache", offline=True)
```

Set `GWCAT_OFFLINE=1` (or `gwcat fetch --offline --cache-dir ...`) to force
offline mode without threading `offline=True` through every call. A cache
miss in offline mode raises `gwcat.fetch_cache.OfflineCacheMissError` naming
the exact missing file — it never silently falls back to a network call.
Omitting `cache_dir`/`offline` entirely (the default) is byte-identical to
pre-existing behavior: no cache is written, nothing changes.

**Metadata assembly + diagnostics** (`gwcat.event_metadata`) layers online
GWOSC metadata, an optional user-override file, and manifest defaults into the
`event_table` dict `build_store` consumes, and records where every field came
from:

```python
from gwcat.event_metadata import (assemble_event_metadata, load_user_overrides,
                                  metadata_diagnostics)
from gwcat.fetch import fetch_event_table_gwosc

online = fetch_event_table_gwosc()
overrides = load_user_overrides("my_overrides.yaml")   # or .csv

event_table, diagnostics = assemble_event_metadata(
    event_names, online_table=online, user_overrides=overrides)
build_store(paths, "store.h5", event_table=event_table)
```

`diagnostics` is a plain, JSON-serializable
`{event_name: {field: {"value": ..., "source": ...}}}` dict — `source` is one
of `"user_override"`, `"online"`, `"manifest"`, or `"absent"` — the raw
ingredient a future validation-summary report can consume. A user-override
YAML/CSV file maps `event_name -> {far, p_astro, source_class, ...}`; override
values win over online metadata, and the store's `metadata_source` column
reflects the mix (e.g. `"online+user_override"`, or `"absent"` when nothing
was found at all). FAR genuinely missing for an event is a fully supported,
non-crashing path end to end: `assemble_event_metadata` records
`far: absent`, and the resulting store has `far_available=False` for that
event.

`fetch_catalog(provenance={})` populates a `{file_name: {record_id,
file_checksum}}` mapping (sha256, computed once per downloaded/verified file)
that `build_store(file_provenance=...)` uses to fill the per-row `record_id` /
`file_checksum` meta columns — both opt-in and both `""` by default, as
before.

## Zenodo records

These tables mirror the bundled manifests under `gwcat/manifests/releases/`
and `gwcat/manifests/injections/` (see "Release manifests" above) — the
manifests are the source of truth; update them first when a record changes.

### PE samples

| Catalog   | Record(s) | Concept | Run |
|-----------|-----------|---------|-----|
| GWTC-2.1  | [6513631](https://zenodo.org/records/6513631)   | 5117702  | O1+O2+O3a |
| GWTC-3    | [8177023](https://zenodo.org/records/8177023)   | 5546662  | O3b |
| GWTC-4.1  | [20275769](https://zenodo.org/records/20275769) | 20275768 | O4a |
| GWTC-5 P1 | [20348005](https://zenodo.org/records/20348005) | 20276105 | O4b |
| GWTC-5 P2 | [20348006](https://zenodo.org/records/20348006) | 20291739 | O4b |

### Injection / selection sets

| Name | Record | Run |
|------|--------|-----|
| injections-O3-BBH    | [7890437](https://zenodo.org/records/7890437)   | O3a+O3b only, BBH-pop (`endo3_bbhpop`) |
| injections-O4ab      | [19500064](https://zenodo.org/records/19500064) | O4a+b only |
| injections-O1O2O3O4  | [19500052](https://zenodo.org/records/19500052) | O1–O4b cumulative mixture (semianalytic O1+O2, real O3+O4) |

Not bundled: [5636816](https://zenodo.org/records/5636816) (GWTC-3, O1+O2+O3
real+semianalytic).  Its BBH file is
`o1+o2+o3_bbhpop_real+semianalytic-LIGO-T2100377-v2.hdf5` (63,149,928 B, md5
`c21337a25b7318fdfd471cce549a547e`); the record's multi-population
`o1+o2+o3_mixture_real+semianalytic-LIGO-T2100377-v2.hdf5` (361,745,836 B) is
a different file.

Two consistent selection recipes:

- **O1–O4b (events from all runs):** the cumulative mixture ALONE, exported
  with `--detection-policy lvk-cumulative --snr-threshold 10 --sky-marginal`
  (see `SelectionSet` above).  Its O3 rows are the endo3 multi-population
  mixture, not `endo3_bbhpop`.  The release ships no sky positions, so this
  product is sky-marginal, and darksirens-core cannot load a sky-marginal or
  NaN-sky selection file (the writer warns); it serves only a sky-independent
  fit in another consumer.  `gwcat validate` refuses a PE event from a run in
  which the mixture detects nothing.
- **O3+O4 only (no O1/O2 events):** `injections-O3-BBH` + `injections-O4ab`
  combined via `CombinedSelectionSet`, or the cumulative mixture with its O1/O2
  rows excluded (`--acknowledge-semianalytic-excluded`; each row's weight
  carries its own run's T_k/N_k, so this is exact).  The PE file must then
  hold no O1/O2 event: the selection records its campaigns' GPS spans and
  runs, but `gwcat validate` does not yet compare them with the PE events for
  the endo3 + rpo4ab pair.

Never combine the cumulative mixture with `injections-O3-BBH` or
`injections-O4ab`: it already holds their exposure, and the export refuses it
(`OverlappingCampaignError`).

## darksirens integration

```
gwcat                              darksirens
─────                              ──────────
 store.h5                              │
   │                                   │
   ├─ to_darksirens()           ──→  load_gw_samples()
   │   allowed_names filter           reads p_pe as-is (do NOT × p_chieff)
   │   p_pe = m1det × p_dL_pe         normalise per event
   │           × p_chieff  ← Mode A   ↓ use PE cosmology
   │   + redshift, m1src, m2src        │
   │   + PE cosmology metadata         │
   │                                   │
   ├─ CombinedSelectionSet        ─→  load_selection_samples()
   │   .to_darksirens()               reads pdraw as-is (do NOT × p_chieff)
   │   O3 + O4 campaigns             no format branching
   │   Essick et al. reweighting      │
   │   6D spin removed,               │
   │   then × p_chieff  ← Mode A      │
   │   Jacobian + time applied        │
   │   FAR cut applied                │
   │                                   ▼
   ├─ validate_export() ───────────  catch mismatches before MCMC
   │                                   │
   └───────────────────────────────  H₀ posterior
```

Source-frame masses and the PE cosmology travel with both export files, so
darksirens never hardcodes a cosmology for the dL→z conversion.

### Prior convention (spin-prior contract)

**Mode A is the default.** gwcat includes the 1-D isotropic chi_eff prior in
*both* exported weights: `p_pe` (PE export) and `pdraw` (selection export).
The convention is the historical one, but the numbers are not byte-for-byte
the old ones: the chi_eff prior is evaluated exactly by default (GW-40i;
the old 200 x 2000 table was off by up to ~1e-2 in ln p), each campaign's
`pdraw` uses its own detected spin ceiling, and the chi_eff swap refuses a
campaign whose spins are measurably not uniform-isotropic.
`--legacy-grid-priors` (with the legacy release-reweight table at ingest)
restores the interpolated priors for regressions against older products.

- **What downstream (darksirens) must do in the default (`include`) mode:**
  read `p_pe` / `pdraw` as-is. **Do NOT** multiply the chi_eff prior again —
  it is already baked in. Doing so double-counts the spin prior.
- **How to get the chi_eff prior OUT of `p_pe`:** pass
  `spin_prior_mode="exclude"` to `GWCatalog.to_darksirens(...)`. The exported
  `p_pe` then carries only the mass Jacobian and distance prior, and downstream
  **must** apply the 1-D chi_eff prior itself (exactly once).
- **`passthrough` is intentionally not offered:** the store keeps a
  spin-prior-agnostic `p_dL_pe`, so "no spin-prior manipulation" is identical to
  `exclude` — there is nothing distinct to pass through.

Every export records the contract in HDF5 attributes so it is impossible to
miss and so PE and selection files can be cross-checked:

| Attribute | PE export | Selection export |
|---|---|---|
| `spin_prior_mode` | `include` / `exclude` | `include` (fixed) |
| `chi_eff_prior_applied_to_p_pe` | ✓ | — |
| `chi_eff_prior_applied_to_pdraw` | — | ✓ |
| `mass_jacobian_applied` | ✓ (`True`) | ✓ (`True`) |
| `distance_prior_removed` | ✓ (`False`) | ✓ (`False`) |
| `cosmology_override_used` | ✓ | ✓ |
| `chi_eff_in_p_pe` (legacy) | ✓ | — |
| `chi_eff_swap_applied` (legacy) | — | ✓ (`True`) |

A downstream consumer verifies the two files agree by checking
`spin_prior_mode` matches and that `chi_eff_prior_applied_to_p_pe` equals
`chi_eff_prior_applied_to_pdraw`.

## Parameter spaces (blocks)

`gwcat.params` is the declarative registry of what a given export fits, what it
merely emits, and what each block assumes. A **space** is an ordered list of
**blocks**; `mass.det_pair`, `distance.dl` and `sky.radec` are in every space.

| space | spin block | fit columns (spin part) | map | exact draw density? | notes |
|---|---|---|---|---|---|
| `component` | `spin.component_polar` | `a1 a2 cost1 cost2` | bijective | **yes** | **Recommended.** Assumes nothing about the campaign |
| `nospin` | `spin.none` | — | bijective | yes | Cosmology-only; the N_eff mitigation |
| `component_6d` | `spin.component_6d` | `+ phi1 phi2` | bijective | yes | Pairing two 6-D files needs an explicit ack |
| `cartesian` | `spin.cartesian` | `s1x…s2z` | bijective | yes | Per-**sample** prior: the `a⁻²` does not cancel |
| `chieff` | `spin.chieff` | `chieff` | **projection** | **no** | Legacy default; invalid for a non-uniform campaign |
| `chieff_chip` | `spin.chieff_chip` | `chieff chip` | **projection** | **no** | Opt-in only (`allow_projection_basis=True`) |
| `aligned` | `spin.aligned_z` | `chi1z chi2z` | projection | no | Needs the `_single_spin_pdf` ½ fix to stand alone |

```python
from gwcat.params import get_space
sp = get_space("component")
sp.fit_columns        # coordinates the exported density COVERS
sp.advisory_columns   # emitted but NOT covered -- fitting on these is wrong
sp.is_exact           # True: no assumed density anywhere in the space
```

### The two rules the registry makes declarative

> **R1 (projection rule).** `chi_eff` and `chi_p` are many-to-one projections of
> the 4-D spin vector. Converting a component draw density into a projected one
> integrates out three degrees of freedom *at fixed coordinate*, and that
> integral has a closed form **only** for a uniform-magnitude/isotropic parent.
> A projection block therefore carries a validity predicate and must **refuse**,
> not approximate, when the parent is something else. A block declaring
> `map_kind="projection"` and `exact_draw_density=True` without a
> `CampaignRequirement` is rejected at construction.

> **R2 (support rule).** A density that appears in a **denominator** may never be
> floored. `clip(ln p, -50, None)` turns "impossible under this prior" into
> "weight ≈ 10²¹". Out-of-support points get a recorded mask (`/in_support`,
> `n_samples_out_of_support`), never a floor. On the *selection* side it is
> stronger: a **detected** injection with zero assumed draw density is a
> contradiction, so the export refuses rather than writing a zero the consumer
> would silently drop.

**Why `component` is the recommendation, measured rather than asserted.** Its
prior is a flat box, so its factor is a per-event *constant* and cancels in the
consumer's per-event `p_pe` normalisation — it adds no weight variance at all.
The `chieff` projection multiplies by a per-sample-varying density and does. On
the same 259 events:

| | `chieff` | `component` |
|---|---|---|
| ESS/nsamp median | 0.589 | **0.861** |
| events below ESS/nsamp 0.1 | 30/259 | **0** |
| `pe_variance_sum` (of a 1.0 budget) | 0.273 | **0.014** |
| implied selection-N_eff requirement | 92,237 | **68,001** (−26%) |

### Format 2.1 (opt-in)

`format="gwcat2.1"` writes `gwcat-pe-2.1` / `gwcat-selection-2.1`, adding
`parameter_space`, `fit_columns`, `advisory_columns`, `block_provenance` and a
16-hex `contract_hash` over the pairing declaration (parameter space and
columns, spin-basis kind and exactness, the sky convention, the canonical
source class and, when set, the source-class cut estimator and threshold and
`z_max`). A hash match is
necessary, not sufficient: the hash leaves out the detection cut, the
cosmology, the spin ceilings, `chi_eff_prior_impl` and `mock_data`, so a
consumer that compares hashes only must also run `gwcat validate`. The 2.1
hash does not yet accept the `chieff` PE plus `chieff_reference` selection
pair. **2.0 remains the default**: a consumer's `format_version` allowlist
is a closed literal tuple, so a 2.1 file is unloadable until that consumer is
patched, and 2.0 carries no `contract_hash` at all.

The 2026-10-20 review changed every 2.1 `contract_hash` (`sky_prior_in_density`
is now `False`, since neither `p_pe` nor `pdraw` contains the `-ln 4π`; the
advisory columns of every space changed; the class-cut and `z_max` keys were
added), so 2.1 files written before it do not pair with files written after:
re-export both halves together. A 2.1 selection with any non-finite row in a
fit column (ra/dec of a campaign that drew no sky) is refused; use
`--sky-marginal`.

## Spin bases and gwcat-2.0 exports

The versioned `gwcat.export` pipeline writes `format_version="gwcat-pe-2.0"` PE
files and `format_version="gwcat-selection-2.0"` selection files in one of three
**spin bases**. A basis fixes *which spin coordinates are exported* and *which
spin prior is divided out of the exported weights* (`p_pe` on the PE side,
`pdraw` on the selection side). Pick a PE basis and its matching selection basis
— they must agree (a `chieff` PE file pairs with a `chieff` or a
`chieff_reference` selection), and `gwcat validate` refuses a mismatched pair.

| Basis | Exported spin columns | Prior divided out | Use when |
|---|---|---|---|
| `chieff` | `chieff` | 1-D isotropic `chi_eff` prior (the legacy swap) | You want a **legacy-compatible** file: `p_pe`/`pdraw` are byte-for-byte identical to `to_darksirens` for the same arguments. |
| `component` | `chieff`, `a1`, `a2`, `cost1`, `cost2`, `chip` | flat component-spin prior `1/(4·amax₁·amax₂)` | You want the **exact** per-injection component spin draw retained for **any** injection format, including cumulative **mixtures**. |
| `chieff_chip` | `chieff`, `chip` (+ `a1`,`a2`,`cost1`,`cost2` when available) | joint analytic `(chi_eff, chi_p)` prior | You want the **2-D analytic** joint prior. Valid **only** for a single uniform-magnitude / isotropic injection draw; a cumulative mixture is refused with `SpinBasisError`. Opt-in (`--allow-projection-basis`). |
| `chieff_reference` (selection only) | `chieff` (fit), `a1`,`a2`,`cost1`,`cost2`,`chip` (advisory) | the campaign's exact component spin draw, then the isotropic reference `p_ref = 1/(4 a_ref²)` divided in | Pairs with a `chieff` PE file on **any** campaign, including those the `chieff` swap refuses (the production O3 + O4ab selection): `pdraw = pdraw_component · p_iso(chieff \| q, a_ref) · 4 a_ref²`, with `a_ref` stated explicitly (`--spin-reference-amax`). Rows with `a1` or `a2` above `a_ref` have zero reference density and are written with `pdraw = spin_reference_excluded_pdraw` (1e300; at least 1e100 is required), i.e. weight zero, counted in `spin_reference_excluded_rows`. The drawn tilts and magnitudes must cover the reference (`spin_reference_coverage_*`). |

### Component-basis draw conversion per injection format

The `component` basis reconstructs the exact per-injection draw density in the
`(m1det, q, dL, a₁, a₂, cosθ₁, cosθ₂)` basis directly from each file's stored
draw quantities. The magnitude/angle conversion depends on how the campaign
recorded its spin draw:

| Format | File contents | log-density conversion applied |
|---|---|---|
| **A — endo3 linear** | `sampling_pdf` (linear), Cartesian spins | `ln p += 2·ln(2π) + 2·ln a₁ + 2·ln a₂`  (i.e. `× (2π)²·a₁²·a₂²`) |
| **B — O4 factored** | `lnpdraw_*` mag + polar-angle densities | `ln p += lnpdraw_mag₁ + lnpdraw_polar₁ − ln sinθ₁ + lnpdraw_mag₂ + lnpdraw_polar₂ − ln sinθ₂` |
| **C — cumulative mixture** | joint `lnpdraw_…` (polar **or** cartesian key) | `ln p += 2·ln(2π) + 2·ln a₁ + 2·ln a₂`  (Cartesian → magnitude/isotropic-angle Jacobian) |

In every case the common mass/redshift/distance factors
(`× m1det / (1+z)² / (ddL/dz) / weights`) are then applied, exactly as the
legacy selection exporter does. The `chieff` basis reuses these same columns for
free, so it also emits `a1/a2/cost1/cost2/chip` whenever the campaign carries
them.

### PE-side priors

- **`component`** — `p_pe = m1det · p_dL_pe / (4·amax₁·amax₂)`, with a flat
  component-spin prior. The per-event `amax₁`/`amax₂` are resolved from the
  store's PE spin-prior metadata (`spin_amax_1`/`spin_amax_2`), falling back to
  `--amax-fallback` (default `0.99`) with a warning for older stores; the
  resolved values are recorded in `spin_amax_1_per_event`/`spin_amax_2_per_event`.
- **`chieff`** — the 1-D isotropic `chi_eff` analytic prior (`gwcat.spin`,
  evaluated exactly since GW-40i) at `--amax` (default `auto`), applied exactly
  as in `to_darksirens`.
- **`chieff_chip`** — the joint `(chi_eff, chi_p)` analytic prior at the event's
  `amax₁`; a per-event `amax₁ ≠ amax₂` is refused unless `amax=` states one
  ceiling or (Python only) `allow_chieff_chip_amax_mismatch=True` keeps the
  `amax₁` evaluation, warned and recorded in `spin_amax_mismatch_events`.

### Example commands

```bash
# PE export (component basis) from a store.h5
gwcat export pe store.h5 --out gw_bbh.h5 --spin-basis component --source-class bbh

# Selection export (component basis) — one or more injection files, combined
gwcat export selection O3.hdf O4.hdf --out selection_bbh.h5 \
      --spin-basis component --source-class bbh --far-threshold 1.0

# chieff_chip is opt-in and needs a single uniform-isotropic draw per campaign;
# a mixture is refused with SpinBasisError (use --spin-basis component instead).
gwcat export pe store.h5 --out gw_cc.h5 --spin-basis chieff_chip --allow-projection-basis

# Validate — auto-detects the format_version and dispatches to the right
# validator (gwcat-2.0 files -> validate_export_v2; gwcat-1.0 files -> the v1
# validator). A mixed v1/v2 pair is rejected with a clear message.
gwcat validate gw_bbh.h5 selection_bbh.h5
```

`gwcat validate` checks each file internally (format version, required datasets
per basis, `p_pe`/`pdraw` finite/positive, `nobs·nsamp` and `ndraw > n_detected`
consistency, physical spin ranges) and **cross-validates the pair**: the two
`spin_basis` values must match (naming both on mismatch), the cosmology and
source-class filters must agree (same tolerances as the v1 validator), and — for
`chieff_chip` — the PE prior `amax` and the injected-draw detected `amax` are
**recorded and warned-about but NOT required to be equal** (they are different
quantities: the PE side divides out its posterior's spin prior, the selection
side swaps the injected draw density; forcing them to match would be wrong).

> **The 1.0 formats keep their layout, not their old numbers.**
> `GWCatalog.to_darksirens()`, the `SelectionSet`/`CombinedSelectionSet`
> `to_darksirens()` exporters, and their `gwcat-1.0` / `gwcat-selection-1.0`
> outputs remain the path for the legacy darksirens. Their values changed
> with the exact chi_eff prior default, the per-campaign spin ceilings and the
> isotropy gate (see "Prior convention" above); `--legacy-grid-priors`
> restores the interpolated priors of older products. darksirens-core reads
> the gwcat-2.0 exports.

### Cosmology convention (per-event cosmology contract)

The cosmology used to infer source-frame masses and redshifts can differ by
release or sample set, so `GWCatalog.to_darksirens` handles it **per event**:

- **`cosmology=None` (default, per-event mode):** each event independently uses
  **its own** stored PE cosmology (`meta/dL_prior_H0` / `meta/dL_prior_Om0`) for
  the dL→z inversion and source-frame masses. This is correct for
  mixed-release selections whose events were analysed under different
  cosmologies. If any selected event has a missing (`NaN`) or absent stored
  cosmology, the export **fails loudly and names the events** — pass an explicit
  override instead.
- **`cosmology=(H0, Om0)` (override mode):** that single cosmology is applied to
  **all** events, `cosmology_override_used=True` is recorded, and the override
  H0/Om0 are written to the output attrs.

```python
cat.to_darksirens("gw.h5")                        # per-event PE cosmology (default)
cat.to_darksirens("gw.h5", cosmology=(67.74, 0.3089))   # one override for all events
```

Cosmology provenance written to every PE export:

| Attribute | Meaning |
|---|---|
| `cosmology_mode` | `per-event` or `override` |
| `cosmology_override_used` | `True` iff a `cosmology=(H0,Om0)` override was passed |
| `cosmology_per_event_varies` | `True` iff the exported events span >1 cosmology |
| `cosmology_H0_per_event` / `cosmology_Om0_per_event` | per-event arrays aligned with `event_names` |
| `pe_cosmology_H0` / `pe_cosmology_Om0` | scalar (override, or the first exported event's) for legacy consumers |
| `source_frame_under_recorded_cosmology` | `True`: source masses/redshift use the recorded cosmology |

The dL→z inverter (`gwcat.cosmology.z_of_dL`) also **never silently clips**
samples beyond its interpolation range: distances past `dL(z=zmax)` extend the
grid (with a warning) instead of being pinned to `zmax`.

> **Migration note.** Earlier versions took the **first** selected event's
> cosmology and applied it to every event. For selections whose events share
> one cosmology (the common case, including all bundled tests) the output is
> byte-identical. For mixed-cosmology selections the numerical output now
> differs — that difference is the bug fix, and it is recorded in the provenance
> attrs above.

### Waveform / sample-set policy (schema 1.2)

A single event can have **multiple posterior sample sets** — e.g. an
`IMRPhenomXPHM` analysis, a `SEOBNRv5PHM` analysis, and a combined `Mixed` set.
gwcat never collapses them without recording what happened.

**Ingest.** `build_store` picks one sample set per event by default
(`sample_sets="preferred"`: the `Mixed`/priority heuristic, unchanged from
before). Pass `sample_sets="all"` to ingest **every** analysis of each PE file
as a separate row, or a list of analysis labels to ingest specific ones. Event
identity stays `event_name`; uniqueness is `(event_name, sample_set_name)`. Each
row records its sample-set provenance in `meta/` columns: `sample_set_name`,
`waveform` (family), `approximant`, `calibration_model`, `is_mixed`,
`is_preferred`, `priority_rank`, `selection_reason`, `file_name`,
`file_checksum`, `record_id`. (`available_parameters`/`sample_count` are **not**
stored — they are already derivable from the availability mask and the offsets
index.)

```python
build_store(paths, "store.h5")                      # one sample set per event
build_store(paths, "store.h5", sample_sets="all")   # every analysis, one row each
```

**Selection / export.** `GWCatalog.select` and `to_darksirens` take a
`waveform_policy=` (and `approximant=`) argument that resolves **which** sample
set represents each event. Except for `all`, the result is guaranteed to hold
exactly one sample set per event.

| `waveform_policy` | Behavior |
|---|---|
| `preferred` (default) | Pick by `is_preferred`, then smallest `priority_rank`. |
| `mixed-first` | Prefer an `is_mixed` set; else fall back to `preferred`. |
| `strict-approximant` | Require `approximant=...` for **every** event; **fail loudly** naming events that lack it. |
| `all` | Keep every sample set; the output is explicitly **not** homogeneous, and `gwcat validate` refuses it. |

```python
cat.to_darksirens("gw.h5")                                   # preferred (default)
cat.to_darksirens("gw.h5", waveform_policy="mixed-first")
cat.to_darksirens("gw.h5", waveform_policy="strict-approximant",
                  approximant="IMRPhenomXPHM")               # fails if any event lacks it
cat.to_darksirens("gw.h5", waveform_policy="all")            # one event × many sample sets
```

The default `preferred` is a **no-op** for a single-sample-set store (one row
per event, no sample-set columns), so existing stores and exports are unchanged.
On a view that `select()` already returned, passing no `waveform_policy` keeps
the view's own policy; an explicit one (`preferred` included) re-chooses on a
view under `all`, and is refused on a view a different policy chose when its
events have other sample sets in the store.
Every resolution records a per-row `selection_reason`, and every export writes
the policy provenance:

| Attribute | Meaning |
|---|---|
| `waveform_policy` | The policy applied. |
| `approximant` | The requested approximant (`""` if none). |
| `homogeneous_sample_sets` | `False` iff any event contributes >1 written sample set (only under `all`). |
| `sample_set_name_per_event` / `sample_set_approximant_per_event` | Per-written-row chosen sets, aligned with `event_names`. |
| `sample_set_selection_reason` | Why each row was kept under the active policy. |

> **Schema 1.2.** A store written with sample-set metadata advertises
> `schema_version = "1.2"`. Older stores (1.0/1.1, no sample-set columns) load as
> single-sample-set-per-event and any waveform policy is a no-op. A store also
> carrying the distance-prior provenance advertises `"1.3"` (see below); every
> one of those columns is read-optional, so older stores still load — they simply
> carry no record of which distance prior was divided out.

## Design

- **Store layout**: concatenated 1-D columns + integer `offsets` index. Each
  row is one `(event, sample_set)` pair; a single-sample-set event is one row,
  exactly as before. Schema versions: 1.0 (no availability mask), 1.1 (adds the
  `avail/mask`), 1.2 (adds the per-row sample-set/waveform meta columns), 1.3
  (adds the distance-prior provenance, below).

### Distance-prior provenance (schema 1.3)

`p_dL_pe` is the density gwcat divides out of every posterior, so *which*
density it is has to be recorded rather than assumed. Schema 1.3 stores:

| meta column | meaning |
|---|---|
| `dL_prior_kind` | the **effective** class actually evaluated into `p_dL_pe` |
| `dL_prior_sampling_kind` | the class the file's `priors/analytic` group **declares** |
| `dL_prior_alpha` / `_sampling_alpha` | the power-law exponent of each (NaN when not a power law) |
| `dL_prior_cosmology_name` | the verbatim cosmology token, e.g. `Planck15_LAL` |
| `dL_prior_release_flavour` | `cosmo` / `nocosmo` / `native` |
| `dL_prior_basis` | why the effective class was chosen: `analytic_declared`, `release_reweighted`, `assumed_default` |
| `dL_prior_ks` | KS of the **declared** class against the file's own prior samples |
| `dL_prior_impl` | which implementation evaluated it: `exact` (default since GW-40i), the legacy `bilby` / `astropy`, or `analytic` (closed-form power law) |
| `n_samples_outside_dL_prior_bounds` | samples outside the recorded `[dL_prior_min, dL_prior_max]` |

Two things this makes explicit that used to be implicit:

- **The declared class is not always the prior in force.** The GWTC-2.1/3
  `*_cosmo.h5` releases gwcat ingests carry posteriors the LVK already
  reweighted to a comoving-volume prior, while `priors/analytic` still records
  the original `PowerLaw(alpha=2)` *sampling* prior — verified on the real files,
  where the prior samples follow dL² (KS 0.012) and not `UniformSourceFrame`
  (KS 0.271). The effective prior is therefore `UniformSourceFrame` and the
  basis is recorded as `release_reweighted`. A `nocosmo` sibling is not
  reweighted: when its label declares an analytic prior, that class is used;
  when no label has one (the GWTC-2.1 `_nocosmo` LALInference events), gwcat
  takes LALInference's dL² prior on the bounds its `config_file/engine`
  declares, or refuses the row.  It used to assume `UniformSourceFrame` there,
  which is the wrong density for those files.  Nothing in gwcat
  read this distinction before 1.3: the correctness of 81 rows rested on an
  undeclared property of the input *filename*.
- **`Planck15_LAL` is not astropy's `Planck15`.** LAL's is (67.90, 0.3065),
  astropy's is (67.74, 0.3075). Cosmology tokens are matched **exactly**; a
  substring test for `"Planck15"` matches both and silently gave 190 O4 rows the
  wrong values. An unrecognised token, a named cosmology with radiation
  (astropy's `Planck15`), or a cosmology written out in the repr that is not a
  flat `LambdaCDM` with `Tcmb0 = 0` (radiation, curvature, `w0 != -1`), is
  refused at ingest, never guessed. A
  cosmology-dependent prior that names no cosmology takes the per-catalog
  default, recorded as `dL_prior_cosmology_source = "catalog_default"`
  (`--refuse-defaulted-cosmology` refuses it).

The KS check compares the **declared sampling** class against the file's own
prior samples, so a failure means the parse, the bounds or the cosmology mapping
is wrong. `IngestConfig(prior_ks_fatal=True)` makes that a hard error (a NaN KS
with prior samples present fails too). It tests the class and the bounds
only, and is insensitive to the cosmology, so it cannot catch a wrong one.
- **Union parameter schema** (schema 1.1): ingest and merge store the *union*
  of parameters across events, not the intersection. A parameter present for
  only some events is kept as a full column, NaN-filled for the events that lack
  it, and a per-event × per-parameter boolean **availability mask** is stored at
  `avail/mask` (rows aligned with `index/event_names`, columns with
  `attrs/param_names`). Legacy stores (schema 1.0, no mask) still load: every
  stored column is treated as available for every event, which is exact because
  the old intersection ingest guaranteed it. See `gwcat.schema` for the
  parameter groups (`core_intrinsic`, `core_extrinsic`, `spin`, `bns_nsbh`,
  `diagnostic`) and the per-export required-parameter lists.
- **Required vs optional parameters**: `GWCatalog.get(params)` raises a clear,
  named `MissingParameterError` (a `KeyError` subclass) when a required
  parameter is absent — pass `required=False` for a NaN-filled column plus
  `param_available(param)` availability. Exports declare their required columns
  (`gwcat.schema.EXPORT_REQUIREMENTS`); `to_darksirens` fails loudly, naming the
  parameter **and** the offending event(s), if a required column is absent from
  the store or NaN-filled for a selected event.
- **Mass-prior-agnostic store**: keeps `p_dL_pe` + its cosmology.
  The mass Jacobian is applied at export, by `to_darksirens` and by the
  gwcat-2.x PE builder (`_to_darksirens_format` is a deprecated alias kept
  for compatibility).
- **BBH selection via `allowed_names`**: the recommended way to select BBH
  events is the curated `BBH_ALL` (the population sample; `fetch_bbh_list()`
  is a live, mass-only candidate list), rather than FAR/p_astro cuts that
  require a separately fetched event table.
  `allowed_names` is treated as authoritative by default, so a derived
  `compact_type="BBH"` metadata cut is not required. If both are supplied,
  gwcat warns about whitelist events that the compact-type cut would exclude.
- **Sky area at ingest** (optional): 90% credible area computed via HEALPix
  at an adaptive `nside` (at least 20 samples per pixel on average, recorded
  as `sky_area_90_nside`; NaN when no `nside` qualifies) and stored as
  `sky_area_90` metadata, enabling `select(sky_area_max=...)`, a point-estimate
  cut that must be declared at export.  Requires `healpy`; NaN if absent.
  `observing_run` comes from the median GPS time and gwcat's run windows
  (`observing_run_source`).
- **Incremental updates**: `merge_store` appends new events without
  re-ingesting the full catalog.

## Configuration (`IngestConfig`)

- `o4_waveform_priority`: fallback order when a GWTC-5 event has no `C00:Mixed`.
- `o3_default_cosmo`: the O1-O3 fallback cosmology for a cosmology-dependent
  distance prior that declares none.  The release-reweighted GWTC-2.1/3
  `_cosmo` rows take theirs from the release-reweight table instead
  (`release_reweight_cosmology_table`), so this has no effect on them.
- `mixed_prior_mismatch` (`"warn"` / `"raise"`), `spin_exceeds_amax`
  (`"warn"` / `"raise"`), `defaulted_cosmology_fatal`, `prior_ks_fatal`: the
  ingest guards above, all off by default.
- `prior_ks_alpha` (1e-3) and `prior_bounds_pvalue_min` (1e-3): the
  distance-prior KS and bounds thresholds.
- `constituent_mixture_prior`, `constituent_mixture_convention`: the opt-in
  Mixed-row prior above.
- `nsbh_mass_threshold`: source-frame mass cut for BBH/NSBH/BNS classification.
- `dL_prior_impl`: `exact` (default, GW-40i); `auto` / `bilby` / `astropy` are
  the legacy interpolated distance priors (`ingest --legacy-grid-priors`).

## Known limitations

- **FAR / p_astro** are not in per-event PE files.  `build_store` auto-fetches
  them from GWOSC (requires network).  Pass `event_table={}` or `--no-event-table`
  to skip.  Use `allowed_names=BBH_ALL` instead of FAR cuts for BBH selection
  (`fetch_bbh_list()` is a candidate list with no FAR cut, not the population
  sample) — this is more robust and does not depend on the event table.

  > **Fixed 2026-08-12 (GW-15a).** The GWOSC parser read a
  > `parameters[<pipeline>]` sub-dict the event API does not return, so **every**
  > event was stored with `far = p_astro = NaN` — 0 of 282 rows in the shipped
  > store had a finite FAR, and any FAR-threshold cut was therefore operating on
  > no FAR information at all.  `far`/`p_astro` are top-level fields; a live
  > fetch now yields 381/391 finite.  The remaining ~10 (including GW150914)
  > genuinely have none in the public API and stay NaN, which is what makes
  > `far_available=False` an honest state rather than a fabricated value.
  > **A store ingested before this fix has no usable FAR** — re-ingest before
  > relying on a FAR cut.
- **The live BBH list is not the population sample**: `fetch_bbh_list()`
  applies a mass cut and no FAR cut (about 273 names expected; 273 on the live
  endpoint on 2026-12-12). The population sample is
  the bundled `BBH_ALL` (259 BBH, O1-O4b, FAR < 1/yr), which needs no network.
- ~~**`mass_prior_kind`** is assumed `uniform_detector_frame`.~~  **Parsed since
  GW-07.**  The real releases put the prior on `(chirp_mass, mass_ratio)` and
  record `mass_1`/`mass_2` only as `Constraint(1, 1000)`; the classes are
  `UniformInComponentsChirpMass` / `UniformInComponentsMassRatio`, which is
  exactly what makes the prior flat in `(m1det, m2det)` — so the exported
  `p_pe = m1det · p_dL_pe` Jacobian **is** correct.  It is now verified per row
  rather than assumed (273 `uniform_detector_frame`, 9 `assumed_default` where
  no analytic prior exists, 0 unrecognised), with the bounds recorded and a loud
  warning if a file ever declares something else.
- **Ingest requires `pesummary`** (`pip install gwcat[ingest]`).
- **healpy** is optional; without it `sky_area_90` is NaN.

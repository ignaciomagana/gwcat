"""Unified gwcat command-line interface (PR 10).

::

    gwcat fetch ...              download PE / injection releases (Zenodo)
    gwcat ingest ...             raw PESummary files -> store.h5
    gwcat inspect store.h5       events, sample sets, params, availability,
                                  source classes
    gwcat export-darksirens ...  GWCatalog.to_darksirens
    gwcat selection ...          SelectionSet/CombinedSelectionSet.to_darksirens
    gwcat validate ...           gwcat.export.validate.validate_export_any
                                  (the format dispatcher behind
                                  ``gwcat.validate_export``)

This module intentionally contains no scientific logic of its own: every
subcommand either (a) delegates argument parsing AND execution wholesale to
an existing function (``fetch``/``ingest``, whose own ``_cli`` stays the
single source of truth for those flags), or (b) is a thin argparse ->
keyword-argument translation over an existing public API
(``GWCatalog.to_darksirens``, ``SelectionSet``/``CombinedSelectionSet``,
``validate_export``).

``fetch``/``ingest`` dispatch: :func:`main` intercepts ``argv[0] in
("fetch", "ingest")`` BEFORE handing anything to this module's own
``argparse`` parser, and passes the rest of argv straight to
``gwcat.fetch._cli`` / ``gwcat.ingest._cli``. This is deliberate, not just
stylistic: ``argparse.REMAINDER`` on a subparser's first positional does not
reliably capture tokens starting with ``-``/``--`` (a long-standing argparse
limitation -- see https://bugs.python.org/issue17050), so composing two
independent ``ArgumentParser`` instances as subparser + delegate does not
actually work for flag-heavy subcommands. Manual argv[0] dispatch sidesteps
the bug entirely and still lets ``gwcat fetch --help`` show fetch's own full
help text (the ``fetch``/``ingest`` entries in :func:`build_parser` exist
only so ``gwcat --help`` lists them).

Rename-friendliness
--------------------
The eventual rename to ``gwrangler`` (see the forward-handoff doc) should only
ever require adding a new ``[project.scripts]`` entry -- nothing in this
module's logic is keyed on the literal string "gwcat".  :data:`PROG` is
derived from ``sys.argv[0]`` (the console-script name actually invoked), so
help/usage text adapts automatically under a renamed entry point.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Optional, Sequence

#: Re-exported for the CLI's help text and for callers that used to read it
#: here.  The single source of truth is :data:`gwcat.params.
#: DEFAULT_PARAMETER_SPACE`, so the CLI and the Python API cannot drift.


def _default_parameter_space() -> str:
    from .params import DEFAULT_PARAMETER_SPACE as _d
    return _d


DEFAULT_PARAMETER_SPACE = _default_parameter_space()


def _add_space_argument(parser, kind) -> None:
    """Add ``--parameter-space`` (with ``--spin-basis`` as the legacy alias).

    The choices are the registry spaces the *builder for this export kind*
    actually implements (its ``SUPPORTED_SPIN_BASES``), in registry order.
    Offering the full registry here advertised spaces (`component_6d`,
    `cartesian`, `aligned`) that then crashed in the builder with a raw
    traceback -- and `nospin`, which only the PE side can build.  A registered
    but not-yet-buildable space stays visible via 'export list-spaces'.
    """
    from .params import list_spaces
    if kind == "pe":
        from .export.pe_builder import SUPPORTED_SPIN_BASES as supported
    elif kind == "selection":
        from .export.selection_builder import (
            SUPPORTED_SPIN_BASES as supported)
    else:
        raise ValueError(f"unknown export kind {kind!r}")

    choices = [s for s in list_spaces() if s in supported]
    parser.add_argument("--parameter-space", "--spin-basis",
                        dest="spin_basis",
                        default=DEFAULT_PARAMETER_SPACE,
                        choices=choices,
                        help=f"Parameter space to export "
                             f"(default: {DEFAULT_PARAMETER_SPACE}). "
                             f"--spin-basis is an accepted alias. "
                             f"Run 'export list-spaces' for every declared "
                             f"space, including ones no builder ships yet.")


def _positive_int(text: str) -> int:
    """argparse type: an integer >= 1 (``--nsamp 0`` wrote an empty product)."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _invoked_program_name() -> str:
    """Return the console entry-point name, with a stable library-call default.

    Normal console scripts still derive their identity from ``sys.argv[0]`` so
    a future renamed entry point remains automatic.  Test runners and
    ``python -m gwcat.cli`` are implementation details, not useful CLI names;
    direct calls to :func:`main` from those surfaces use ``gwcat``.
    """
    name = os.path.basename(sys.argv[0])
    if (not name or name in {"pytest", "py.test", "cli.py", "__main__.py"}
            or name.startswith("python")):
        return "gwcat"
    return name


#: Program name for argparse usage/help text -- derived from how the script
#: was actually invoked (``gwcat``, or a future renamed entry point).
PROG = _invoked_program_name()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="gwcat: CBC posterior-sample and selection-product "
                    "release wrangler.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- fetch / ingest: listed here ONLY so `gwcat --help` shows them. `main`
    #    intercepts these two subcommands by argv[0] before parsing ever
    #    reaches this parser and hands the rest of argv straight to
    #    gwcat.fetch._cli / gwcat.ingest._cli (see the module docstring for
    #    why: argparse.REMAINDER cannot carry flag-style tokens through a
    #    subparser reliably). Every flag those modules define is therefore
    #    automatically available under `gwcat fetch`/`gwcat ingest` without
    #    being duplicated or reimplemented here.
    sub.add_parser(
        "fetch",
        help="Download GWTC PE/injection releases from Zenodo "
             "(see `%s fetch --help`)." % PROG)
    sub.add_parser(
        "ingest",
        help="Ingest raw PESummary cosmo files into a store.h5 "
             "(see `%s ingest --help`)." % PROG)

    # -- annotate-spin-priors ---------------------------------------------
    p_ann = sub.add_parser(
        "annotate-spin-priors",
        help="Copy a store with each combined (Mixed) row's per-sample spin "
             "ceilings added from its release file: every sample is divided "
             "by its own analysis's spin prior in a component-basis export "
             "(not with --drop-spin-above-ceiling, which cuts every sample to "
             "the event's declared ceiling, so its one box is exact). "
             "Exits 2 (the new store still written) when a requested combined "
             "row is left unresolved.")
    p_ann.add_argument("store", help="The store.h5 to read (never modified).")
    p_ann.add_argument("--out", required=True,
                       help="The new store.h5 (must not exist).")
    p_ann.add_argument("--pe-dir", action="append", required=True,
                       help="Directory searched (recursively) for the release "
                            "files named in meta/file_name; repeatable.")
    p_ann.add_argument("--event", action="append", default=None,
                       help="Annotate only these events (repeatable); default "
                            "every combined row.")
    p_ann.add_argument("--summary", default=None,
                       help="Write the per-row result as JSON here.")

    # -- inspect --------------------------------------------------------
    p_inspect = sub.add_parser(
        "inspect",
        help="Inspect a built store.h5: events, sample sets, params, "
             "availability, source classes.")
    p_inspect.add_argument("store", help="Path to a store.h5 written by "
                                        "`%s ingest`." % PROG)
    p_inspect.add_argument("--json", action="store_true",
                           help="Print machine-readable JSON instead of a "
                                "human-readable table.")
    from .export.pe_builder import SUPPORTED_SPIN_BASES as _pe_spaces
    from .params import list_spaces as _list_spaces
    p_inspect.add_argument("--parameter-space", "--spin-basis",
                           dest="spin_basis",
                           default=DEFAULT_PARAMETER_SPACE,
                           choices=[s for s in _list_spaces()
                                    if s in _pe_spaces],
                           help=f"Report missing_required_parameters for a "
                                f"PE export in this space (default: "
                                f"{DEFAULT_PARAMETER_SPACE}, the space "
                                f"'export pe' defaults to).")

    # -- export-darksirens ----------------------------------------------
    from .waveform_policy import WAVEFORM_POLICIES
    p_export = sub.add_parser(
        "export-darksirens",
        help="Export a darksirens-format PE file from a store.h5 "
             "(GWCatalog.to_darksirens).")
    p_export.add_argument("store", help="Path to a store.h5.")
    p_export.add_argument("--out", required=True, metavar="OUT.h5")
    p_export.add_argument("--source-class", default=None,
                          help="bbh / nsbh / bns / massgap / cbc, or a "
                               "canonical class name.")
    p_export.add_argument("--spin-prior-mode", default="include",
                          choices=["include", "exclude"])
    p_export.add_argument("--waveform-policy", default="preferred",
                          choices=list(WAVEFORM_POLICIES))
    p_export.add_argument("--approximant", default=None,
                          help="Required with "
                               "--waveform-policy=strict-approximant.")
    p_export.add_argument("--cosmology", default=None, metavar="H0,Om0",
                          help="Override cosmology applied to every exported "
                               "event. Omit (default) to use each event's own "
                               "stored PE cosmology.")
    p_export.add_argument("--event-list", default=None, metavar="FILE",
                          help="Restrict to a user event-list file (one name "
                               "per line, '#' comments allowed). Every name "
                               "must be in the store, exactly as the store "
                               "spells it; see --allow-missing-events.")
    p_export.add_argument("--allow-missing-events", action="store_true",
                          help="With --event-list: skip listed names the "
                               "store does not hold (with a warning) instead "
                               "of refusing; the skipped names are recorded "
                               "in the validation summary, so this cannot be "
                               "combined with --no-summary.")
    p_export.add_argument("--far-max", type=float, default=None,
                          metavar="FAR_YR")
    far_group = p_export.add_mutually_exclusive_group()
    far_group.add_argument("--allow-missing-far", action="store_true")
    far_group.add_argument("--require-far", action="store_true")
    p_export.add_argument("--nsamp", type=_positive_int, default=4096)
    p_export.add_argument("--seed", type=int, default=0)
    p_export.add_argument("--z-max", type=float, default=None)
    # "auto" like the v2 `export pe` sibling (GW-37): one hardcoded ceiling
    # cannot describe a store that mixes spin priors, and the chi_eff marginal
    # depends on the ceiling in a chi_eff-DEPENDENT way that does not cancel.
    p_export.add_argument("--amax", default="auto", metavar="AMAX",
                          help="Spin-prior ceiling: 'auto' (default) reads each "
                               "event's own spin_amax_1/2 from the store, a "
                               "number forces one ceiling on every event.")
    p_export.add_argument("--amax-fallback", type=float, default=0.99,
                          help="Fallback spin amax for events whose store meta "
                               "lacks spin_amax_1/2 (NaN); default 0.99.")
    p_export.add_argument("--no-summary", action="store_true",
                          help="Skip writing validation_summary.json/.md "
                               "next to --out.")
    p_export.add_argument("--legacy-grid-priors", action="store_true",
                          help="Multiply p_pe by the pre-GW-40i chi_eff prior "
                               "(bilinear interpolation of a 200x2000 table, "
                               "up to 4e-3 off) instead of the exact closed "
                               "form. For reproducing products built before "
                               "GW-40i only (the v1 regression); recorded as "
                               "chi_eff_prior_impl='grid'.")

    # -- export (versioned registry: gwcat2 PE format) -------------------
    p_export2 = sub.add_parser(
        "export",
        help="Export products via the versioned export registry "
             "(gwcat2 'gwcat-pe-2.0' PE format).")
    xsub = p_export2.add_subparsers(dest="export_command", required=True)

    p_pe = xsub.add_parser(
        "pe",
        help="Export a gwcat2 PE file from a store.h5 "
             "(build_pe_product + registered writer).")
    p_pe.add_argument("store", help="Path to a store.h5.")
    p_pe.add_argument("--out", required=True, metavar="OUT.h5")
    p_pe.add_argument("--format", default="gwcat2",
                      help="Registered export format (default: gwcat2).")
    _add_space_argument(p_pe, "pe")
    p_pe.add_argument("--source-class", default=None,
                      help="bbh / nsbh / bns / massgap / cbc, or a "
                           "canonical class name.")
    p_pe.add_argument("--waveform-policy", default="preferred",
                      choices=list(WAVEFORM_POLICIES))
    p_pe.add_argument("--approximant", default=None,
                      help="Required with "
                           "--waveform-policy=strict-approximant.")
    p_pe.add_argument("--sample-set-map", default=None, metavar="FILE",
                      help="Required with --waveform-policy=event-map "
                           "(GW-40e): a JSON {event: label} map (optionally "
                           "with 'substitutes': {event: reason | {label, "
                           "reason}}), or a popsummary file whose "
                           "events/event_sample_IDs give the map. An unmapped "
                           "event, or a mapped label the store lacks without "
                           "a declared substitute, fails.")
    p_pe.add_argument("--nrsur-q-rule", type=float, default=None,
                      metavar="FRAC",
                      help="event-map only: refuse an NRSur7dq4 label whose "
                           "C00:IMRPhenomXPHM-SpinTaylor posterior has more "
                           "than FRAC of its mass at q < 1/6, and verify every "
                           "declared 'nrsur_q_rule' substitute.")
    p_pe.add_argument("--nrsur-q-rule-substitute", action="store_true",
                      help="With --nrsur-q-rule: substitute XPHM-SpinTaylor "
                           "for a violating NRSur label (recorded, reason "
                           "'nrsur_q_rule') instead of refusing.")
    p_pe.add_argument("--cosmology", default=None, metavar="H0,Om0",
                      help="Override cosmology applied to every exported "
                           "event. Omit (default) to use each event's own "
                           "stored PE cosmology.")
    p_pe.add_argument("--event-list", default=None, metavar="FILE",
                      help="Restrict to a user event-list file (one name "
                           "per line, '#' comments allowed). Every name must "
                           "be in the store, exactly as the store spells it; "
                           "see --allow-missing-events.")
    p_pe.add_argument("--allow-missing-events", action="store_true",
                      help="With --event-list: skip listed names the store "
                           "does not hold (with a warning) instead of "
                           "refusing; the skipped names are recorded in the "
                           "validation summary, so this cannot be combined "
                           "with --no-summary.")
    p_pe.add_argument("--far-max", type=float, default=None, metavar="FAR_YR")
    pe_far_group = p_pe.add_mutually_exclusive_group()
    pe_far_group.add_argument("--allow-missing-far", action="store_true")
    pe_far_group.add_argument("--require-far", action="store_true")
    p_pe.add_argument("--pastro-min", type=float, default=None,
                      help="Drop events with p_astro below this. Refused "
                           "unless --allow-unpaired-pastro-min is also given: "
                           "no injection campaign carries p_astro, so no "
                           "selection export reproduces this cut. Cut on "
                           "--far-max or select by --event-list instead.")
    p_pe.add_argument("--allow-unpaired-pastro-min", action="store_true",
                      help="Write the file despite --pastro-min. It is then "
                           "NOT usable with a selection function.")
    p_pe.add_argument("--allow-projection-basis", action="store_true",
                      help="Required by --parameter-space chieff_chip, which "
                           "is opt-in and not a shipped product: a projection "
                           "of the spin vector, definable only against a "
                           "uniform-magnitude isotropic injected draw. Use "
                           "'component' unless you need the projected "
                           "density.")
    p_pe.add_argument("--nsamp", type=_positive_int, default=4096)
    p_pe.add_argument("--seed", type=int, default=0)
    p_pe.add_argument("--z-max", type=float, default=None)
    p_pe.add_argument("--amax", default="auto", metavar="AMAX",
                      help="Spin-prior ceiling: 'auto' (default) reads each "
                           "event's own spin_amax_1/2 from the store, a number "
                           "forces one ceiling on every event.")
    p_pe.add_argument("--amax-fallback", type=float, default=0.99,
                      help="Fallback spin amax for events whose store meta "
                           "lacks spin_amax_1/2 (NaN); default 0.99.")
    p_pe.add_argument("--drop-spin-above-ceiling", action="store_true",
                      help="Before resampling, drop every raw sample with "
                           "a_1 > amax_1 or a_2 > amax_2 at the event's "
                           "resolved ceiling (GW-40c), so the PE spin support "
                           "equals a chieff_reference selection's. Counts are "
                           "written as n_dropped_spin_above_ceiling_per_event. "
                           "Default: off (the historical draw).")
    p_pe.add_argument("--no-summary", action="store_true",
                      help="Skip writing validation_summary.json/.md "
                           "next to --out.")
    p_pe.add_argument("--legacy-grid-priors", action="store_true",
                      help="Multiply p_pe by the pre-GW-40i chi_eff prior "
                           "(bilinear interpolation of a 200x2000 table, up "
                           "to 4e-3 off) instead of the exact closed form. "
                           "For reproducing products built before GW-40i only "
                           "(the v1 regression); recorded as "
                           "chi_eff_prior_impl='grid'. The distance prior is "
                           "fixed at ingest (`ingest --legacy-grid-priors`).")

    p_xsel = xsub.add_parser(
        "selection",
        help="Export a gwcat2 selection file (gwcat-selection-2.0) from one or "
             "more injection files (build_selection_product + writer).")
    p_xsel.add_argument("injections", nargs="+", metavar="INJ",
                        help="One or more LVK injection HDF5 files. More than "
                             "one is combined (Essick et al. fractions).")
    p_xsel.add_argument("--out", required=True, metavar="OUT.h5")
    p_xsel.add_argument("--format", default="gwcat2",
                        help="Registered export format (default: gwcat2).")
    _add_space_argument(p_xsel, "selection")
    p_xsel.add_argument("--far-threshold", type=float, default=1.0,
                        metavar="FAR_YR")
    p_xsel.add_argument("--source-class", default=None,
                        help="bbh / nsbh / bns / massgap / cbc, or a canonical "
                             "class name.")
    p_xsel.add_argument("--amax", default="auto", metavar="AMAX",
                        help="chieff-basis chi_eff-prior spin ceiling: 'auto' "
                             "(default) uses each campaign's own DETECTED "
                             "injected amax, a number forces one ceiling. "
                             "Ignored by 'component'; 'chieff_chip' always "
                             "uses the detected amax.")
    p_xsel.add_argument("--spin-reference-amax", type=float, default=None,
                        metavar="A_REF",
                        help="REQUIRED by (and only accepted by) "
                             "--parameter-space chieff_reference: the ceiling "
                             "of the isotropic uniform-magnitude reference "
                             "spin prior the exported pdraw is expressed "
                             "against. It must equal the ceiling the paired PE "
                             "export divides out (0.99 for the GWTC sampling "
                             "priors); there is no default because it is a "
                             "declaration about that pairing, not a property "
                             "of the campaign.")
    p_xsel.add_argument("--z-max", type=float, default=None, metavar="Z",
                        help="Subset injections to z <= Z, matching the PE "
                             "export's --z-max. Subsetting only (ndraw is "
                             "unchanged). Omit it against a truncated PE "
                             "export and mu covers a redshift range the "
                             "events do not; the validator refuses the pair.")
    p_xsel.add_argument("--snr-threshold", type=float, default=None,
                        metavar="SNR",
                        help="Semianalytic SNR threshold. On a cumulative "
                             "multi-run mixture it is applied to the O1/O2 "
                             "rows only (their FAR is +inf), with the FAR cut "
                             "on the O3/O4 rows only; on any other file it is "
                             "an OR-branch, detection = far-detected OR "
                             "(snr > SNR). Default: FAR cut only.")
    p_xsel.add_argument("--detection-policy", default="far",
                        choices=["far", "lvk-cumulative"],
                        help="'far' (default): the FAR cut (OR-ed with "
                             "--snr-threshold when given). 'lvk-cumulative': "
                             "the per-run rule of the LVK cumulative O1-O4b "
                             "mixture (Zenodo 19500052) -- semianalytic SNR > "
                             "--snr-threshold on O1/O2 rows, min search FAR < "
                             "--far-threshold over each run's own searches on "
                             "O3/O4 rows; requires --snr-threshold and a "
                             "mixture file. A FAR-only cut on such a file is "
                             "refused: it detects no O1/O2 row while their "
                             "draws and exposure stay in the normalisation.")
    p_xsel.add_argument("--acknowledge-semianalytic-excluded",
                        action="store_true",
                        help="Allow a FAR-only cut on a cumulative mixture "
                             "with semianalytic O1/O2 rows, so none of them "
                             "is detected. Correct ONLY for a deliberately "
                             "O3+O4-only analysis whose PE file has no O1/O2 "
                             "events.")
    p_xsel.add_argument("--sky-marginal", action="store_true",
                        help="Omit ra/dec and record sky_marginalized=True: "
                             "pdraw carries no sky density and the population "
                             "is isotropic, so the sky is marginalised. The "
                             "cumulative mixtures ship no sky position at "
                             "all. gwcat2 (2.0) format only.")
    p_xsel.add_argument("--H0", type=float, default=None,
                        help="Override the cosmology of the ddL/dz Jacobian. "
                             "Omit it (default) and each campaign uses its "
                             "own: a file that ships "
                             "dluminosity_distance_dredshift (every O4-era "
                             "events file) reads it and no cosmology enters "
                             "its pdraw; any other uses its generation "
                             "cosmology detected from its (z, dL) pairs, and "
                             "Planck15 only if that fails. An override reaches "
                             "only the second kind, so one that would reach "
                             "only some campaigns of a combined export (O3 + "
                             "O4) is refused: omit it there.")
    p_xsel.add_argument("--Om0", type=float, default=None,
                        help="Matter density of the --H0 override (same "
                             "rules).")
    p_xsel.add_argument("--no-summary", action="store_true",
                        help="Skip writing validation_summary.json/.md "
                             "next to --out.")
    p_xsel.add_argument("--legacy-grid-priors", action="store_true",
                        help="Multiply pdraw (chieff / chieff_reference / "
                             "chieff_chip bases) by the pre-GW-40i chi_eff "
                             "prior (bilinear interpolation of a 200x2000 "
                             "table, up to 4e-3 off) instead of the exact "
                             "closed form. For reproducing products built "
                             "before GW-40i only; recorded as "
                             "chi_eff_prior_impl='grid'.")

    xsub.add_parser(
        "list-formats",
        help="List the registered (format, kind) export writers.")

    xsub.add_parser(
        "list-spaces",
        help="List the registered parameter spaces and what each declares "
             "(columns, projection vs bijection, exactness).")

    # -- selection -------------------------------------------------------
    p_sel = sub.add_parser(
        "selection",
        help="Build a v1 (gwcat-selection-1.0, chi_eff only) selection export "
             "from one or more injection files (SelectionSet / "
             "CombinedSelectionSet.to_darksirens). It replaces each "
             "campaign's spin draw with the isotropic chi_eff prior and "
             "refuses a campaign that did not draw spins that way, such as "
             "O4ab; for O3 + O4ab use `export selection --parameter-space "
             "chieff_reference --spin-reference-amax 0.99` without --H0.")
    p_sel.add_argument("--injections", nargs="+", required=True, metavar="FILE",
                       help="One or more LVK injection HDF5 files. More than "
                            "one is combined via CombinedSelectionSet.")
    p_sel.add_argument("--out", required=True, metavar="OUT.h5")
    p_sel.add_argument("--far-threshold", type=float, default=1.0,
                       metavar="FAR_YR")
    # "auto" like the v2 `export selection` sibling (GW-37): the swap replaces
    # a campaign's OWN injected spin density, so the ceiling must be that
    # campaign's -- endo3 injects 0.998, not 0.99.
    p_sel.add_argument("--amax", default="auto", metavar="AMAX",
                       help="chi_eff-prior spin ceiling: 'auto' (default) uses "
                            "each campaign's own DETECTED injected amax, a "
                            "number forces one ceiling on every campaign.")
    p_sel.add_argument("--source-class", default=None,
                       help="bbh / nsbh / bns / massgap / cbc, or a canonical "
                            "class name.")
    p_sel.add_argument("--H0", type=float, default=None,
                       help="Override the cosmology of the ddL/dz Jacobian. "
                            "Omit it (default) and each campaign uses its "
                            "own: the shipped dluminosity_distance_dredshift "
                            "of an O4-era events file, else the generation "
                            "cosmology detected from its (z, dL) pairs "
                            "(Planck15 only if that fails). An override that "
                            "would reach only some of several --injections "
                            "files is refused.")
    p_sel.add_argument("--Om0", type=float, default=None,
                       help="Matter density of the --H0 override (same "
                            "rules).")
    p_sel.add_argument("--no-summary", action="store_true",
                       help="Skip writing validation_summary.json/.md next "
                            "to --out.")
    p_sel.add_argument("--legacy-grid-priors", action="store_true",
                       help="Multiply pdraw by the pre-GW-40i interpolated "
                            "chi_eff prior instead of the exact closed form "
                            "(reproducing pre-GW-40i products only).")

    # -- validate ---------------------------------------------------------
    p_val = sub.add_parser(
        "validate",
        help="Validate a darksirens PE export (and optionally a selection "
             "export) for internal + cross-file consistency.")
    p_val.add_argument("pe_path", metavar="PE.h5")
    p_val.add_argument("selection_path", nargs="?", default=None,
                       metavar="SELECTION.h5")
    p_val.add_argument("--strict", action="store_true",
                       help="Raise on the first internal-consistency failure. "
                            "Most cross-file contract checks fail with or "
                            "without it, but some only warn unless it is "
                            "given (a chi_eff-prior implementation recorded "
                            "on one side only, e.g. a pre-exact-prior PE file "
                            "with an exact selection; a PE file too old to "
                            "check the chieff_reference spin-prior contract) "
                            "and one only ever warns (a redshift truncation "
                            "stated on one side only). Use it whenever the "
                            "pair gates an analysis, and read the warnings.")
    p_val.add_argument("--spin-prior-allow-list", default=None, metavar="FILE",
                       help="Events a chieff/chieff_reference pair may carry "
                            "whose spin prior is not their label's own "
                            "analytic one (GW-40d): a .json list or "
                            "{event: prior_source_kind} map, or a text file "
                            "of 'NAME [KIND]' lines. Without it every such "
                            "event is refused.")
    p_val.add_argument("--require-exact-priors", action="store_true",
                       help="Refuse unless every analytic prior factor was "
                            "evaluated exactly (GW-40i): the PE's "
                            "dL_prior_impl_per_event all exact/analytic and "
                            "chi_eff_prior_impl='exact' on every side with a "
                            "chi_eff factor. For gating production products; "
                            "a --legacy-grid-priors or mixed product fails.")

    return parser


# ---------------------------------------------------------------------------
# Subcommand implementations (thin argparse -> library-call translation)
# ---------------------------------------------------------------------------
def _cosmology_problems(H0: Optional[float], Om0: Optional[float]) -> list:
    """What is wrong with a command-line cosmology, if anything.

    ``float()`` accepts ``nan`` and ``inf``, so an empty shell variable or a
    typo used to reach the builders as a cosmology: ``--cosmology nan,0.3``
    exited 0 with all-NaN source-frame columns that ``validate --strict``
    passed, and ``70,1.5`` died in astropy with a raw ``TypeError``.
    """
    problems = []
    if H0 is not None and not (math.isfinite(H0) and H0 > 0):
        problems.append(f"H0={H0!r} must be finite and > 0")
    if Om0 is not None and not (math.isfinite(Om0) and 0 < Om0 <= 1):
        problems.append(f"Om0={Om0!r} must be finite with 0 < Om0 <= 1 "
                        f"(flat LCDM)")
    return problems


def _parse_cosmology(spec: Optional[str]):
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise SystemExit(
            f"--cosmology must be 'H0,Om0' (e.g. 67.74,0.3089), got {spec!r}")
    try:
        H0, Om0 = float(parts[0]), float(parts[1])
    except ValueError as e:
        raise SystemExit(f"--cosmology: {e}")
    problems = _cosmology_problems(H0, Om0)
    if problems:
        raise SystemExit(f"--cosmology {spec!r}: " + "; ".join(problems))
    return H0, Om0


def _selection_cosmology_kwargs(args) -> dict:
    """The ``--H0``/``--Om0`` override as SelectionSet kwargs, checked first."""
    problems = _cosmology_problems(args.H0, args.Om0)
    if problems:
        raise SystemExit("--H0/--Om0: " + "; ".join(problems))
    kwargs = {}
    if args.H0 is not None:
        kwargs["H0"] = args.H0
    if args.Om0 is not None:
        kwargs["Om0"] = args.Om0
    return kwargs


def _cmd_annotate_spin_priors(args) -> int:
    import json as _json
    from .mixed_spin_prior import annotate_store
    summ = annotate_store(args.store, args.out, args.pe_dir, names=args.event)
    if args.summary:
        with open(args.summary, "w") as fh:
            _json.dump(summ, fh, indent=1, sort_keys=True)
    rows = summ["rows"]
    stat = {}
    for v in rows.values():
        stat[v.get("status", "?")] = stat.get(v.get("status", "?"), 0) + 1
    print(f"{args.out}: {summ['n_rows_annotated']} combined row(s) carry "
          f"per-sample spin ceilings; statuses {stat}")
    bad = [k for k, v in rows.items() if v.get("status") == "unresolved"]
    for k in bad:
        print(f"  unresolved: {k}: {rows[k].get('reason')}")
    if bad:
        # The store is written (an unresolved row keeps its one box, as
        # before), but the caller asked for every row's own spin prior.
        print(f"{PROG} annotate-spin-priors: {len(bad)} combined row(s) "
              f"unresolved", file=sys.stderr)
        return 2
    return 0


def _cmd_inspect(args) -> int:
    from .catalog import GWCatalog
    from .validation_summary import (summarize_catalog, _json_default,
                                     _json_safe)

    cat = GWCatalog(args.store)
    # Requirements of the space an export would use, not the chi_eff-only
    # legacy list: a store without the component spins reported nothing
    # missing, and the default `export pe` then failed on it.
    info = summarize_catalog(cat, parameter_space=args.spin_basis)
    info["store_path"] = args.store

    if args.json:
        print(json.dumps(_json_safe(info), indent=2, default=_json_default,
                         allow_nan=False))
        return 0

    cat.summary()
    print()
    print(f"schema_version: {info['schema_version']}")
    print(f"package_version: {info['package_version']}")
    print(f"stored_parameters ({len(info['stored_parameters'])}): "
          f"{', '.join(info['stored_parameters'])}")
    if info["missing_required_parameters"]:
        print(f"missing_required_parameters ({args.spin_basis}): "
              f"{info['missing_required_parameters']}")
    if info["missing_optional_parameters"]:
        print(f"missing_optional_parameters: "
              f"{info['missing_optional_parameters']}")
    print(f"source_class_counts: {info['source_class_counts']}")
    if info["waveform_counts"]:
        print(f"waveform_counts: {info['waveform_counts']}")
    if info["approximant_counts"]:
        print(f"approximant_counts: {info['approximant_counts']}")
    if info["n_events_with_multiple_sample_sets"]:
        print(f"events with >1 sample set: "
              f"{info['n_events_with_multiple_sample_sets']}")
    print(f"far_missing_count: {info['far_missing_count']} / {info['n_events']}")
    print(f"p_astro_available_count: {info['p_astro_available_count']} / "
          f"{info['n_events']}")
    if info["per_event_cosmology_present"]:
        print(f"per_event_cosmology_varies: "
              f"{info['per_event_cosmology_varies']}")
    return 0


def _parse_source_class(spec: Optional[str]):
    """A bare CLI string can't express "an iterable of classes" the way the
    Python API does, so accept a comma-separated list as a convenience (e.g.
    ``--source-class nsbh,bns``); a single class/keyword passes through
    unchanged to ``resolve_filter_classes``."""
    if spec is None or "," not in spec:
        return spec
    return [s.strip() for s in spec.split(",") if s.strip()]


def _event_list_preflight(args, cat) -> Optional[dict]:
    """Refuse an ``--event-list`` naming events the store does not hold.

    ``GWCatalog.select`` only warns about such names and drops them, so a short
    alias (``GW150914`` for ``GW150914_095045``) or a typo silently lost that
    event: the export exited 0, recorded ``n_allowed_names`` one above ``nobs``,
    and ``validate --strict`` passed it.  The CLI user asked for those events
    by name, so a name that matches nothing is an error, with the store's
    spelling suggested when the name is a historical date-only GWTC name.
    ``--allow-missing-events`` restores the skip, and the skipped names go into
    the validation summary -- the only place they are recorded, so the opt-out
    is refused together with ``--no-summary``.  Returns the summary fields to
    record (or None).
    """
    if (getattr(args, "allow_missing_events", False)
            and getattr(args, "no_summary", False)):
        raise ValueError(
            "--allow-missing-events cannot be combined with --no-summary: the "
            "validation summary is the only record of which listed events "
            "were skipped, so without it the product would hold fewer events "
            "than the list with nothing saying which. Drop --no-summary, or "
            "fix the event list and drop --allow-missing-events.")
    if args.event_list is None:
        return None
    from .population_samples import resolve_event_name_aliases
    from .source_class import load_event_list

    store_names = [str(n) for n in cat.names]
    store_set = set(store_names)
    missing = [n for n in load_event_list(args.event_list)
               if n not in store_set]
    if not missing:
        return None
    if getattr(args, "allow_missing_events", False):
        return {"event_list_missing_names": missing,
                "event_list_allow_missing_events": True}

    rows = []
    for name in missing:
        try:
            _resolved, alias = resolve_event_name_aliases([name], store_names)
        except ValueError:
            alias = {}
        rows.append(f"{name!r} (the store has {alias[name]!r})"
                    if name in alias else repr(name))
    raise ValueError(
        f"--event-list {args.event_list}: {len(missing)} listed name(s) are "
        f"not in the store, and an export would silently drop them: "
        f"{', '.join(rows)}. List each event exactly as the store spells it "
        f"(`gwcat inspect` shows the names), or pass --allow-missing-events "
        f"to skip them deliberately.")


def _prior_impl_scope(args):
    """The chi_eff-prior implementation this command builds with (GW-40i).

    Exact unless ``--legacy-grid-priors`` asked for the pre-GW-40i table; every
    p_pe / pdraw built inside the scope uses it and records it.
    """
    from .spin import chi_eff_prior_impl
    return chi_eff_prior_impl(
        "grid" if getattr(args, "legacy_grid_priors", False) else "exact")


def _cmd_export_darksirens(args) -> int:
    with _prior_impl_scope(args):
        return _cmd_export_darksirens_impl(args)


def _cmd_export_darksirens_impl(args) -> int:
    from .catalog import GWCatalog

    cosmology = _parse_cosmology(args.cosmology)
    cat = GWCatalog(args.store)
    summary_context = _event_list_preflight(args, cat)
    cat.to_darksirens(
        args.out,
        summary_context=summary_context,
        source_class=_parse_source_class(args.source_class),
        spin_prior_mode=args.spin_prior_mode,
        waveform_policy=args.waveform_policy,
        approximant=args.approximant,
        cosmology=cosmology,
        event_list=args.event_list,
        far_max=args.far_max,
        allow_missing_far=args.allow_missing_far,
        require_far=args.require_far,
        nsamp=args.nsamp,
        seed=args.seed,
        z_max=args.z_max,
        amax=args.amax,
        amax_fallback=args.amax_fallback,
        write_summary=not args.no_summary,
    )
    return 0


def _cmd_export(args) -> int:
    if args.export_command in ("pe", "selection"):
        with _prior_impl_scope(args):
            if args.export_command == "pe":
                return _cmd_export_pe(args)
            return _cmd_export_selection(args)
    if args.export_command == "list-formats":
        return _cmd_export_list_formats(args)
    if args.export_command == "list-spaces":
        return _cmd_export_list_spaces(args)
    return 2  # pragma: no cover -- argparse requires a valid subcommand


def _cmd_export_list_spaces(args) -> int:
    """Print each registered space and the declaration that governs its use.

    ``kind`` is the load-bearing column: a *projection* is definable only
    against a uniform-magnitude/isotropic parent draw and must refuse a campaign
    that is not one (R1), while a *bijection* is always definable and cancels
    exactly in the consumer's per-event renormalisation.
    """
    from .params import get_space, list_spaces

    rows = []
    for name in list_spaces():
        s = get_space(name)
        rows.append((name, s.spin_block.map_kind,
                     "yes" if s.is_exact else "no",
                     ",".join(s.fit_columns),
                     ",".join(s.advisory_columns) or "-"))

    head = ("space", "kind", "exact", "fit_columns", "advisory")
    w = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(head)))
    print("  ".join("-" * w[i] for i in range(len(head))))
    for r in rows:
        print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
    print(f"\ndefault for both 'export pe' and 'export selection': "
          f"{DEFAULT_PARAMETER_SPACE}")
    print("advisory columns are written but NOT covered by the density -- "
          "do not fit them.")
    return 0


def _cmd_export_pe(args) -> int:
    from .catalog import GWCatalog

    cosmology = _parse_cosmology(args.cosmology)
    cat = GWCatalog(args.store)
    summary_context = _event_list_preflight(args, cat)
    cat.export(
        args.out,
        format=args.format,
        spin_basis=args.spin_basis,
        write_summary=not args.no_summary,
        summary_context=summary_context,
        source_class=_parse_source_class(args.source_class),
        waveform_policy=args.waveform_policy,
        approximant=args.approximant,
        cosmology=cosmology,
        event_list=args.event_list,
        far_max=args.far_max,
        allow_missing_far=args.allow_missing_far,
        require_far=args.require_far,
        pastro_min=args.pastro_min,
        nsamp=args.nsamp,
        seed=args.seed,
        z_max=args.z_max,
        amax=args.amax,
        amax_fallback=args.amax_fallback,
        drop_spin_above_ceiling=args.drop_spin_above_ceiling,
        allow_unpaired_pastro_min=args.allow_unpaired_pastro_min,
        allow_projection_basis=args.allow_projection_basis,
        sample_set_map=args.sample_set_map,
        nrsur_q_rule=args.nrsur_q_rule,
        nrsur_q_rule_substitute=args.nrsur_q_rule_substitute,
    )
    return 0


def _cmd_export_selection(args) -> int:
    from .selection import SelectionSet, CombinedSelectionSet

    if args.detection_policy == "lvk-cumulative" and args.snr_threshold is None:
        raise ValueError(
            "--detection-policy lvk-cumulative requires --snr-threshold (10 in "
            "the LVK analyses). The O1/O2 rows of a cumulative mixture are "
            "semianalytic and carry no search FAR, so without an SNR "
            "threshold none of them is detected -- while total_generated and "
            "total_analysis_time still count their draws and their O1/O2 "
            "exposure, which biases the detection probability low and the "
            "inferred rate high.")

    kwargs = _selection_cosmology_kwargs(args)

    sets = [SelectionSet(path, **kwargs) for path in args.injections]
    target = sets[0] if len(sets) == 1 else CombinedSelectionSet(sets)
    target.export(
        args.out,
        format=args.format,
        spin_basis=args.spin_basis,
        write_summary=not args.no_summary,
        far_threshold=args.far_threshold,
        source_class=_parse_source_class(args.source_class),
        amax=args.amax,
        spin_reference_amax=args.spin_reference_amax,
        snr_threshold=args.snr_threshold,
        z_max=args.z_max,
        detection_policy=args.detection_policy,
        acknowledge_semianalytic_excluded=(
            args.acknowledge_semianalytic_excluded),
        sky_marginal=args.sky_marginal,
    )
    return 0


def _cmd_export_list_formats(args) -> int:
    from .export import list_formats

    formats = list_formats()
    if not formats:
        print("(no export formats registered)")
        return 0
    for name, kind in formats:
        print(f"{name}\t{kind}")
    return 0


def _cmd_selection(args) -> int:
    with _prior_impl_scope(args):
        return _cmd_selection_impl(args)


def _cmd_selection_impl(args) -> int:
    from .selection import SelectionSet, CombinedSelectionSet

    kwargs = _selection_cosmology_kwargs(args)

    sets = [SelectionSet(path, **kwargs) for path in args.injections]
    target = sets[0] if len(sets) == 1 else CombinedSelectionSet(sets)
    target.to_darksirens(
        args.out,
        far_threshold=args.far_threshold,
        amax=args.amax,
        source_class=_parse_source_class(args.source_class),
        write_summary=not args.no_summary,
    )
    return 0


def _cmd_validate(args) -> int:
    # One dispatcher, shared with the public `gwcat.validate_export`: v1 files
    # (gwcat-1.0 / gwcat-selection-1.0) go to the frozen
    # gwcat.catalog.validate_export, v2 files (gwcat-pe-2.x /
    # gwcat-selection-2.x) to gwcat.export.validate_export_v2, and a mixed or
    # unrecognised pair is refused. The routing used to live HERE only, so the
    # library entry point validated every file against the v1 contract.
    from .export.validate import validate_export_any

    try:
        results = validate_export_any(
            args.pe_path, args.selection_path, strict=args.strict,
            spin_prior_allow_list=args.spin_prior_allow_list,
            require_exact_priors=args.require_exact_priors)
    except (ValueError, AssertionError) as e:
        print(f"validate: FAILED: {e}", file=sys.stderr)
        return 1
    return 0 if all(results.values()) else 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(argv) if argv is not None else list(sys.argv[1:])

    # Intercept fetch/ingest by argv[0] BEFORE this module's own argparse
    # parser ever sees them -- see the module docstring for why (argparse's
    # REMAINDER does not reliably carry flag-style tokens through a
    # subparser). Everything after "fetch"/"ingest" goes straight to the
    # existing, fully-featured CLI in gwcat.fetch/gwcat.ingest unmodified.
    if argv and argv[0] == "fetch":
        from .fetch import _cli as fetch_cli
        return fetch_cli(argv=argv[1:], _deprecated=False,
                         default_write_summary=True,
                         prog=f"{PROG} fetch") or 0
    if argv and argv[0] == "ingest":
        from .ingest import _cli as ingest_cli
        return ingest_cli(argv=argv[1:], _deprecated=False,
                          default_write_summary=True,
                          prog=f"{PROG} ingest") or 0

    parser = build_parser()
    args = parser.parse_args(argv)

    # A ValueError out of these commands is a *diagnosed refusal* -- an
    # unrecognised --source-class token, a partial cosmology override, a
    # zero-density injection -- whose message already says what to fix.  The
    # user asked on the command line, so answer there, not with a traceback
    # (validate already did; the export commands surfaced raw tracebacks).
    # A SpinBasisError (a RuntimeError; BlockCampaignMismatch is one) is a
    # diagnosed refusal too -- e.g. the chieff basis on a joint-density file.
    # So is a MissingParameterError (a KeyError: the store lacks a column the
    # requested space needs), which escaped as a raw traceback.
    from .export.selection_builder import SpinBasisError
    from .schema import MissingParameterError
    try:
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "annotate-spin-priors":
            return _cmd_annotate_spin_priors(args)
        if args.command == "export-darksirens":
            return _cmd_export_darksirens(args)
        if args.command == "export":
            return _cmd_export(args)
        if args.command == "selection":
            return _cmd_selection(args)
        if args.command == "validate":
            return _cmd_validate(args)
    except (ValueError, SpinBasisError) as e:
        print(f"{PROG} {args.command}: error: {e}", file=sys.stderr)
        return 1
    except MissingParameterError as e:
        print(f"{PROG} {args.command}: error: "
              f"{e.args[0] if e.args else e}", file=sys.stderr)
        return 1

    parser.error(f"unknown command {args.command!r}")  # pragma: no cover
    return 2


if __name__ == "__main__":
    sys.exit(main())

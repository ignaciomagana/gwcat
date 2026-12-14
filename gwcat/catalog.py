"""Stage 2: fast reader over store.h5.

  * select(...)              -> a filtered GWCatalog (view, no copy of samples)
  * get(params)              -> dict of concatenated arrays for current selection
  * event(name)             -> per-event dict
  * derived methods          -> chi_eff, q, chirp_mass, source masses, redshift,
                                computed on demand (NOT stored)
  * to_darksirens()          -> the ONLY place the (m1det,q,dL)-basis mass
                                Jacobian is applied. Writes exactly what
                                darksirens.gw.utils.load_gw_samples reads.
                                (_to_darksirens_format is a deprecated alias.)
"""
from __future__ import annotations

import contextlib
import json
import os
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import h5py

from .cosmology import make_cosmology, z_of_dL
from .spin import AMAX_AUTO
from .source_class import (normalize_source_class, resolve_filter_classes,
                           format_source_class_filter, load_event_list,
                           SOURCE_CLASSES, CUT_ESTIMATOR_ATTR,
                           pe_cut_estimator, assess_cut_estimator_pair,
                           PE_MEDIAN_CUT_WARNING)


#: The attr a PE export carries when it was written with event cuts on point
#: estimates that no injection campaign reproduces (see
#: :attr:`SelectionSpec.point_estimate_cuts`).  Absent when there are none.
POINT_ESTIMATE_CUTS_ATTR = "point_estimate_cuts"


#: How the PE-side ``far_max`` cut compares (``far <= far_max``).  Every
#: injection detection mask is strict (``far < threshold``); recorded with the
#: cut so a consumer can see the two differ at the threshold itself.
FAR_CUT_OPERATOR = "<="


class UnpairableSelectionCut(ValueError):
    """An event cut for which the paired injection campaign has no equivalent.

    Raised by the exporters, not by :meth:`GWCatalog.select`: cutting a view is
    always legal, and the cut only becomes a defect when the resulting event
    list is handed to a selection function that cannot reproduce it.
    """


def _tighter_upper(a, b):
    """The tighter of two upper bounds (``None`` = no bound)."""
    if a is None:
        return None if b is None else float(b)
    return float(a) if b is None else float(min(float(a), float(b)))


def _tighter_lower(a, b):
    """The tighter of two lower bounds (``None`` = no bound)."""
    if a is None:
        return None if b is None else float(b)
    return float(a) if b is None else float(max(float(a), float(b)))


def _intersect_range(a, b):
    """The intersection of two ``(lo, hi)`` windows (``None`` = no window)."""
    if a is None:
        return None if b is None else (float(b[0]), float(b[1]))
    if b is None:
        return (float(a[0]), float(a[1]))
    return (max(float(a[0]), float(b[0])), min(float(a[1]), float(b[1])))


def _compact_class_set(compact_type):
    """The canonical classes every ``compact_type`` gate admits (each gate is
    one class, and gates AND), or ``None`` when there is no gate."""
    if not compact_type:
        return None
    out = None
    for c in compact_type:
        one = {normalize_source_class(c)}
        out = one if out is None else (out & one)
    return out


def sample_set_map_digest(smap) -> str:
    """A content digest of a sample-set map: its labels and substitutes.

    The same map gives the same digest however it was handed over -- a JSON
    file, a mapping, a :class:`gwcat.waveform_policy.SampleSetMap` built in
    code -- which neither the file's byte hash (``map_sha256``) nor the empty
    hash of an in-code map did (review 2026-10-20).  It is the formula
    :func:`gwcat.waveform_policy.sample_set_map_from_mapping` already used for
    a mapping.
    """
    import hashlib
    return hashlib.sha256(json.dumps(
        {"events": dict(smap.labels), "substitutes": dict(smap.substitutes)},
        sort_keys=True).encode()).hexdigest()


def _round(x):
    """A float rounded to the digest's precision, or ``None``."""
    return None if x is None else round(float(x), 10)


@dataclass(frozen=True)
class SelectionSpec:
    """The EFFECTIVE event selection behind a view: every cut, accumulated.

    :meth:`GWCatalog.select` intersects rows correctly -- it always ANDs its
    mask with the view it was called on -- but the provenance it attached used
    to describe only the LAST call's arguments.  Export then calls ``select()``
    once more with its own (defaulted) arguments, so a product built from
    ``cat.select(source_class="bbh")`` kept all 273 BBH rows while recording an
    empty ``source_class_filter``, no cut estimator and no event list: a
    filtered file advertising itself as unfiltered, which a paired selection
    function has no way to contradict.

    The spec is immutable and composable.  :meth:`refine` returns a NEW spec --
    this one intersected with one further ``select()`` call -- so the effective
    cut survives any chain of views:

      * thresholds compose to the TIGHTER value, because that is the cut the
        surviving rows actually reflect (two chained ``far_max`` cuts leave the
        smaller one standing);
      * ``source_class`` composes to the intersection of the resolved class
        sets, and an EMPTY intersection raises rather than serialising to the
        "" that every reader takes as "no restriction";
      * every name filter -- ``allowed_names``, the legacy ``names``, and
        ``event_list`` -- normalises into ONE set of names, also intersected, so
        the three spellings cannot describe three different things.

    Nothing here is a measurement of the resulting rows; it is the declaration
    of what was asked for.  ``n_missing_far`` is the one exception, kept
    alongside the FAR cut it belongs to.
    """

    #: Every ``compact_type`` gate actually applied, in call order.
    compact_type: tuple = ()
    #: Canonical class labels the composed request resolves to, or ``None``.
    source_class: Optional[tuple] = None
    #: Whether a class filter was requested at all (``"cbc"`` resolves to every
    #: class, which is not the same as never having asked).
    source_class_requested: bool = False
    far_max: Optional[float] = None
    snr_min: Optional[float] = None
    pastro_min: Optional[float] = None
    sky_area_max: Optional[float] = None
    m1_src_range: Optional[tuple] = None
    m2_src_range: Optional[tuple] = None
    #: The intersection of every name whitelist, sorted; ``None`` = none given.
    allowed_names: Optional[tuple] = None
    #: Labels of the name filters applied, in call order: ``"allowed_names"``,
    #: ``"names"``, or ``"event_list:<path-or-custom_sequence>"``.
    name_filters: tuple = ()
    allowed_names_authoritative: bool = True
    far_policy: str = "none"
    n_missing_far: int = 0
    allow_missing_far: bool = False
    require_far: bool = False
    waveform_policy: str = "preferred"
    approximant: Optional[str] = None
    #: Whether the caller declared that the point-estimate cuts below may be
    #: written although no injection campaign reproduces them (see
    #: :meth:`check_pairable`).  Sticky across a chain of views.
    point_estimate_cuts_allowed: bool = False
    #: Events the ``snr_min`` cut dropped because their posterior-median SNR
    #: is unknown (NaN), counted by the call that applied the cut.
    n_missing_snr: int = 0
    #: ``waveform_policy="event-map"`` only: the content digest of the map
    #: (:func:`sample_set_map_digest`) and the NRSur q-rule settings, so the
    #: spec -- and its digest -- say WHICH map chose the sample sets.
    sample_set_map_digest: Optional[str] = None
    nrsur_q_rule: Optional[float] = None
    nrsur_q_rule_substitute: bool = False

    # ---- composition ----------------------------------------------------
    def refine(self, *, compact_type=None, source_class=None, far_max=None,
               snr_min=None, pastro_min=None, sky_area_max=None,
               m1_src_range=None, m2_src_range=None, name_filters=(),
               allowed_names_authoritative=True, far_policy="none",
               n_missing_far=0, allow_missing_far=False, require_far=False,
               waveform_policy="preferred", approximant=None,
               allow_point_estimate_cuts=False, n_missing_snr=0,
               sample_set_map_digest=None, nrsur_q_rule=None,
               nrsur_q_rule_substitute=False):
        """This spec intersected with one further ``select()`` call.

        ``name_filters`` is a sequence of ``(label, names)`` pairs -- one per
        name filter the call applied, already resolved to names.
        """
        classes, requested = self.source_class, self.source_class_requested
        if source_class is not None:
            resolved = resolve_filter_classes(source_class)
            new = tuple(c for c in SOURCE_CLASSES if c in resolved)
            if classes is None:
                classes = new
            else:
                merged = tuple(c for c in classes if c in set(new))
                if not merged:
                    raise ValueError(
                        f"source_class={source_class!r} selects "
                        f"{list(new)}, but this view is already restricted to "
                        f"{list(classes)}: the two share no class, so the "
                        f"selection is empty. An empty class restriction "
                        f"serialises identically to 'no restriction', so it "
                        f"would be exported as an UNFILTERED file holding zero "
                        f"events -- refusing instead. Select the classes you "
                        f"mean in one call.")
                classes = merged
            requested = True

        names, labels = self.allowed_names, self.name_filters
        authoritative = self.allowed_names_authoritative
        for label, seq in name_filters:
            new_names = tuple(sorted({str(x) for x in seq}))
            names = (new_names if names is None
                     else tuple(n for n in names if n in set(new_names)))
            labels = labels + (str(label),)
            authoritative = bool(allowed_names_authoritative)

        compact = self.compact_type
        if compact_type is not None and str(compact_type) not in compact:
            compact = compact + (str(compact_type),)
        # compact_type and source_class restrict the same class, so the view
        # holds their INTERSECTION (review 2026-10-20).  An empty one would
        # serialise as "no restriction" over a file of zero events -- the same
        # trap the source_class composition above refuses.
        ct_set = _compact_class_set(compact)
        if ct_set is not None and (
                not ct_set or (requested and classes is not None
                               and not (set(classes) & ct_set))):
            raise ValueError(
                f"compact_type gate(s) {list(compact)} and source_class "
                f"{list(classes) if requested and classes else None} share no "
                f"class, so the selection is empty. An empty class restriction "
                f"serialises identically to 'no restriction'; refusing "
                f"instead. Select the class you mean once.")

        # The FAR policy, the missing-FAR count and the two policy flags belong
        # to the call that actually applied a FAR cut; a later, FAR-less
        # select() must not overwrite them with its own defaults.
        if far_max is not None:
            far, policy = _tighter_upper(self.far_max, far_max), str(far_policy)
            n_miss = int(n_missing_far)
            allow_mf, req_far = bool(allow_missing_far), bool(require_far)
        elif self.far_max is not None:
            far, policy, n_miss = self.far_max, self.far_policy, self.n_missing_far
            allow_mf, req_far = self.allow_missing_far, self.require_far
        else:
            far, policy, n_miss = None, "none", 0
            allow_mf, req_far = bool(allow_missing_far), bool(require_far)

        return SelectionSpec(
            compact_type=compact,
            source_class=classes,
            source_class_requested=requested,
            far_max=far,
            snr_min=_tighter_lower(self.snr_min, snr_min),
            pastro_min=_tighter_lower(self.pastro_min, pastro_min),
            sky_area_max=_tighter_upper(self.sky_area_max, sky_area_max),
            m1_src_range=_intersect_range(self.m1_src_range, m1_src_range),
            m2_src_range=_intersect_range(self.m2_src_range, m2_src_range),
            allowed_names=names,
            name_filters=labels,
            allowed_names_authoritative=authoritative,
            far_policy=policy,
            n_missing_far=n_miss,
            allow_missing_far=allow_mf,
            require_far=req_far,
            waveform_policy=str(waveform_policy),
            approximant=None if approximant is None else str(approximant),
            point_estimate_cuts_allowed=bool(
                self.point_estimate_cuts_allowed or allow_point_estimate_cuts),
            # A later SNR cut sees only rows with a finite SNR, so the counts
            # of chained calls add up to the events the cuts dropped for it.
            n_missing_snr=int(self.n_missing_snr) + int(n_missing_snr),
            # The map identity follows the policy, which the caller passes as
            # the view's effective one (inherited or new).
            sample_set_map_digest=(None if sample_set_map_digest is None
                                   else str(sample_set_map_digest)),
            nrsur_q_rule=(None if nrsur_q_rule is None
                          else float(nrsur_q_rule)),
            nrsur_q_rule_substitute=bool(nrsur_q_rule_substitute),
        )

    # ---- derived views --------------------------------------------------
    @property
    def point_estimate_cuts(self) -> tuple:
        """The cuts on per-event POINT ESTIMATES no injection set reproduces.

        ``m1_src_range`` / ``m2_src_range`` cut on the posterior-median
        source-frame masses and ``sky_area_max`` on the 90% sky area of the
        posterior.  An injection has no posterior, so no injection-side cut
        reproduces either: the injections' true masses scatter across a
        median-mass boundary differently from the events', and an injection has
        no sky area at all.  Exported against an uncut selection function, the
        pair describes two different selections (Essick & Fishbach).  These
        are the cuts :meth:`check_pairable` refuses unless declared.
        """
        return tuple(k for k, v in (("m1_src_range", self.m1_src_range),
                                    ("m2_src_range", self.m2_src_range),
                                    ("sky_area_max", self.sky_area_max))
                     if v is not None)

    @property
    def is_filtered(self) -> bool:
        """Whether ANY event cut is in effect (policies alone do not count)."""
        return bool(self.compact_type or self.source_class_requested
                    or self.name_filters
                    or self.far_max is not None or self.snr_min is not None
                    or self.pastro_min is not None
                    or self.sky_area_max is not None
                    or self.m1_src_range is not None
                    or self.m2_src_range is not None)

    @property
    def source_class_filter(self) -> str:
        """The composed class request, in the round-trippable attr spelling.

        Falls back to the ``compact_type`` gates when no ``source_class=`` was
        given (GW-37): both restrict the same posterior-median class column, so
        a file cut by one must not describe itself as unfiltered because the
        caller reached for the other spelling.

        With both, it is their INTERSECTION (review 2026-10-20): it used to be
        the source_class request alone, so ``compact_type="BBH"`` plus
        ``source_class="cbc"`` wrote BBH events under an empty filter and the
        unfiltered contract hash.
        """
        ct_set = _compact_class_set(self.compact_type)
        if not self.source_class_requested or not self.source_class:
            if ct_set:
                return format_source_class_filter(
                    [c for c in SOURCE_CLASSES if c in ct_set])
            return ""
        return format_source_class_filter(
            [c for c in self.source_class if ct_set is None or c in ct_set])

    @property
    def event_list_filter(self) -> str:
        """The ``event_list=`` sources, in the legacy attr spelling."""
        return ";".join(lab.split(":", 1)[1] for lab in self.name_filters
                        if lab.startswith("event_list:"))

    @property
    def allowed_names_filter(self) -> str:
        """Which direct name-whitelist spellings were used (``""`` if none)."""
        return ";".join(lab for lab in self.name_filters
                        if not lab.startswith("event_list:"))

    @property
    def allowed_names_digest(self) -> str:
        """A deterministic digest of the composed name whitelist."""
        from .export.contract import event_list_digest
        return event_list_digest(self.allowed_names)

    @property
    def cut_estimator(self) -> str:
        """WHICH quantity the class restriction was applied to (GW-12/GW-37).

        Every name filter counts as a whitelist, not only ``event_list=``: an
        ``allowed_names=`` selection is the same "membership in a fixed list"
        the pairing check treats as reproducible, and recording it as ``"none"``
        described a filtered file as unfiltered.

        ``compact_type`` counts as a class cut for exactly the same reason
        ``source_class`` does (GW-37): the store's ``compact_type`` column is
        filled at ingest from ``classify_by_mass`` on the posterior MEDIAN
        source-frame masses, so ``select(compact_type="BBH")`` IS a
        posterior-median class cut.  Omitting it let that spelling route around
        every guard GW-12/GW-33 built -- the file recorded
        ``cut_estimator="none"`` and paired clean against an all-class
        selection function.

        ``m1_src_range`` / ``m2_src_range`` count for the same reason (review
        2026-10-20): they cut on the same posterior-median source-frame masses
        the class column is computed from, so ``m2_src_range=(3, inf)`` is the
        BBH class cut under a third spelling, and it used to be recorded as
        ``"none"`` (or ``"name_whitelist"`` next to a list).
        """
        median_mass_cut = (self.m1_src_range is not None
                           or self.m2_src_range is not None)
        return pe_cut_estimator(
            (self.source_class if self.source_class_requested
             else (self.compact_type or
                   (("median_mass_range",) if median_mass_cut else None))),
            self.allowed_names if self.name_filters else None)

    # ---- serialisation --------------------------------------------------
    def to_dict(self) -> dict:
        """A JSON-able, deterministic record of the effective selection.

        The whitelist itself is summarised by count + digest rather than
        written out: the events actually exported are already listed in
        ``event_names``, and a 259-name list in an HDF5 attr helps nobody.

        Keys added by the 2026-10-20 review are written only when they carry
        something (a cut that is in effect), so the record of a selection that
        uses none of them is unchanged.
        """
        out = {
            "compact_type": list(self.compact_type),
            "source_class": (list(self.source_class)
                             if self.source_class_requested else None),
            "far_max": _round(self.far_max),
            "snr_min": _round(self.snr_min),
            "pastro_min": _round(self.pastro_min),
            "sky_area_max": _round(self.sky_area_max),
            "m1_src_range": (None if self.m1_src_range is None
                             else [_round(v) for v in self.m1_src_range]),
            "m2_src_range": (None if self.m2_src_range is None
                             else [_round(v) for v in self.m2_src_range]),
            "name_filters": list(self.name_filters),
            "n_allowed_names": (-1 if self.allowed_names is None
                                else len(self.allowed_names)),
            "allowed_names_digest": self.allowed_names_digest,
            "allowed_names_authoritative": bool(
                self.allowed_names_authoritative),
            "far_policy": str(self.far_policy),
            "n_events_missing_far": int(self.n_missing_far),
            "allow_missing_far": bool(self.allow_missing_far),
            "require_far": bool(self.require_far),
            "waveform_policy": str(self.waveform_policy),
            "approximant": (None if self.approximant is None
                            else str(self.approximant)),
            "cut_estimator": self.cut_estimator,
        }
        if self.far_max is not None:
            out["far_cut_operator"] = FAR_CUT_OPERATOR
        if self.waveform_policy == "event-map":
            # The map identity (review 2026-10-20): it was absent from the
            # spec, so two exports chosen by different maps shared a digest.
            out["sample_set_map_digest"] = self.sample_set_map_digest or ""
            out["nrsur_q_rule"] = _round(self.nrsur_q_rule)
            out["nrsur_q_rule_substitute"] = bool(self.nrsur_q_rule_substitute)
        if self.snr_min is not None:
            out["n_events_missing_snr"] = int(self.n_missing_snr)
        pe_cuts = self.point_estimate_cuts
        if pe_cuts:
            out["point_estimate_cuts"] = list(pe_cuts)
            out["point_estimate_cuts_allowed"] = bool(
                self.point_estimate_cuts_allowed)
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(",", ":"))

    def digest(self) -> str:
        """A short digest of the whole effective spec.

        Over WHAT was selected, not how it was spelled (review 2026-10-20):
        the name filters enter through the content digest of the composed
        whitelist (``allowed_names_digest``), while ``name_filters`` -- the
        spellings and file paths, kept in the JSON record as provenance -- is
        left out.  The same 259 names passed as ``allowed_names=``,
        ``names=``, a path string, a ``pathlib.Path`` or a sequence used to
        give five different digests.
        """
        from .export.contract import stable_digest
        d = self.to_dict()
        d.pop("name_filters", None)
        return stable_digest(json.dumps(d, sort_keys=True,
                                        separators=(",", ":")))

    def to_attrs(self) -> dict:
        """The provenance attrs both writers stamp on an export.

        Every exporter writes these from the EFFECTIVE spec, never from its own
        keyword arguments, so the file states the selection it actually holds.
        A cut with no value is NaN rather than a missing attr: HDF5 has no null,
        and "no cut on this statistic" has to be distinguishable from "this file
        predates the record".
        """
        def _cut(x):
            return float("nan") if x is None else float(x)

        out = {
            "selection_spec": self.to_json(),
            "selection_spec_digest": self.digest(),
            "selection_filtered": bool(self.is_filtered),
            "compact_type": ",".join(self.compact_type),
            "source_class_filter": self.source_class_filter,
            CUT_ESTIMATOR_ATTR: self.cut_estimator,
            "event_list_filter": self.event_list_filter,
            "allowed_names_filter": self.allowed_names_filter,
            "n_allowed_names": (-1 if self.allowed_names is None
                                else len(self.allowed_names)),
            "allowed_names_digest": self.allowed_names_digest,
            "far_max": _cut(self.far_max),
            "snr_min": _cut(self.snr_min),
            "pastro_min": _cut(self.pastro_min),
            "sky_area_max": _cut(self.sky_area_max),
            "far_policy": str(self.far_policy),
            "n_events_missing_far": int(self.n_missing_far),
            "allow_missing_far": bool(self.allow_missing_far),
            "require_far": bool(self.require_far),
            "waveform_policy": str(self.waveform_policy),
            "approximant": "" if self.approximant is None else str(
                self.approximant),
        }
        if self.far_max is not None:
            out["far_cut_operator"] = FAR_CUT_OPERATOR
        pe_cuts = self.point_estimate_cuts
        if pe_cuts:
            # Written only when such a cut is in effect: the paired-file
            # validator refuses a file that carries it.
            out[POINT_ESTIMATE_CUTS_ATTR] = ",".join(pe_cuts)
        return out

    # ---- pairing ---------------------------------------------------------
    def check_pairable(self, *, allow_unpaired_pastro_min: bool = False,
                       allow_unpaired_point_estimate_cuts=None):
        """Refuse the cuts no injection campaign can reproduce.

        ``pastro_min``: every selection export records
        ``p_astro_available=False``, because the campaigns carry no
        per-injection p_astro at all: there is no injection-side threshold that
        reproduces an event-side p_astro cut, so beta would describe a
        different selection than the one that produced the event list -- the
        Essick & Fishbach failure, and invisible in the files until the cut
        started being recorded.

        ``m1_src_range`` / ``m2_src_range`` / ``sky_area_max`` (review
        2026-10-20): cuts on per-event point estimates (see
        :attr:`point_estimate_cuts`).  They used to pass every guard -- the
        contract records them but neither hashes nor compares them -- so a
        file cut to ``m1_src_range=(20, 70)`` paired cleanly with an uncut
        selection.  Refused unless ``allow_unpaired_point_estimate_cuts`` is
        true here or was declared on the view
        (``select(..., allow_unpaired_point_estimate_cuts=True)``); a file
        written anyway records them in ``point_estimate_cuts`` and the v1
        paired validator refuses it.
        """
        if allow_unpaired_point_estimate_cuts is None:
            allow_unpaired_point_estimate_cuts = self.point_estimate_cuts_allowed
        pe_cuts = self.point_estimate_cuts
        if pe_cuts and not allow_unpaired_point_estimate_cuts:
            raise UnpairableSelectionCut(
                f"{', '.join(pe_cuts)} cut(s) on per-event POINT ESTIMATES "
                f"(posterior-median source-frame masses, the posterior's 90% "
                f"sky area) were applied to the events, but no injection "
                f"campaign reproduces them: an injection has true masses, not "
                f"a posterior median that scatters across the boundary, and no "
                f"sky area at all. The exported beta would describe a "
                f"different selection than the event list it is paired with "
                f"(Essick & Fishbach), and nothing in the pairing contract "
                f"would show it.\n"
                f"\n"
                f"Model the mass range in the population instead of cutting on "
                f"it, or pass allow_unpaired_point_estimate_cuts=True to "
                f"select() (or to to_darksirens) to write the file anyway -- it "
                f"then records point_estimate_cuts and is NOT usable with a "
                f"selection function.")
        if self.pastro_min is None or allow_unpaired_pastro_min:
            return
        raise UnpairableSelectionCut(
            f"pastro_min={self.pastro_min} was applied to the events, but the "
            f"injection side has no equivalent: every selection export records "
            f"p_astro_available=False because the campaigns carry no "
            f"per-injection p_astro, so no injection cut reproduces this one "
            f"and the exported beta would describe a different selection than "
            f"the event list it is paired with (Essick & Fishbach; GW-33).\n"
            f"\n"
            f"Cut on FAR instead (far_max=, CLI --far-max: the statistic the "
            f"campaigns threshold on directly), or select the events by name "
            f"(event_list= / allowed_names=) from a list that was not itself "
            f"built by thresholding p_astro -- such a list is this same cut "
            f"under another spelling. Pass allow_unpaired_pastro_min=True to write "
            f"the file anyway -- it is then NOT usable with a selection "
            f"function.")


class _SampleReader:
    """Per-event, per-row posterior reads against ONE open handle on a store.

    Why this exists (GW-32).  :meth:`GWCatalog.get` is a whole-selection read:
    it returns every row of every selected event, so an exporter that keeps
    ``nsamp`` rows per event had to materialise the entire posterior first --
    6.88M rows read to emit 1.16M on the shipped store.  A reader inverts the
    order: :meth:`counts` answers "how many rows does event ``e`` have?" with no
    sample read at all (the offsets are already in memory), the caller draws its
    indices, and :meth:`read` fetches only those.

    Why a SPAN read and not fancy indexing.  ``d[a + rows]`` (an h5py point
    selection) is the obvious way to read exactly the drawn rows, and it is
    catastrophically slow: on the shipped store, drawing 5000 of ~24k rows for
    30 events took 6.18 s as a point selection versus 0.019 s reading the
    enclosing span and indexing in memory -- HDF5 issues per-point I/O, and the
    span costs no extra chunks anyway (a uniform draw touches them all).  So the
    span is read, indexed, and dropped; what is RETAINED is only the drawn rows,
    which is where the memory goes.
    """

    def __init__(self, cat, f):
        self._cat = cat
        self._f = f
        self._sl = cat._slices()
        # Dataset handles, opened once each.  A per-event loop asks for the same
        # column hundreds of times, and re-resolving "samples/<p>" every time
        # costs more than the reads do.
        self._ds = {}

    def _dataset(self, p):
        d = self._ds.get(p)
        if d is None:
            d = self._ds[p] = self._f[f"samples/{p}"]
        return d

    def counts(self):
        """Rows behind each selected event, without touching the sample data."""
        return np.array([b - a for (a, b) in self._sl], dtype=np.int64)

    def read(self, e, params, rows=None, required=True, fill_value=np.nan):
        """Columns for selected event ``e``, restricted to ``rows``.

        ``rows`` are indices INTO THE EVENT's own slice (as
        :meth:`GWCatalog.get` ``per_event=True`` would return it); they may
        repeat and need not be sorted, and the result is exactly
        ``get(params, per_event=True)[p][e][rows]`` -- negative indices count
        from the end and an out-of-range one raises, as numpy's would.
        ``rows=None`` reads the whole slice.  ``required``/``fill_value``
        follow :meth:`GWCatalog.get`.
        """
        from .schema import MissingParameterError
        cat = self._cat
        params = [params] if isinstance(params, str) else list(params)
        a, b = self._sl[e]
        if rows is None:
            take = None
            n_out = b - a
        else:
            rows = np.asarray(rows, dtype=np.intp)
            n_out = rows.size
            if n_out:
                n_slice = b - a
                if (rows < 0).any():
                    rows = np.where(rows < 0, rows + n_slice, rows)
                lo = int(rows.min())
                hi = int(rows.max())
                if lo < 0 or hi >= n_slice:
                    raise IndexError(
                        f"row index out of range for selected event {e}, "
                        f"which has {n_slice} sample(s)")
                take = (lo, hi, rows - lo)
            else:
                take = (0, -1, rows)
        out = {}
        for p in params:
            if p not in cat._param_index:
                if required:
                    raise MissingParameterError(
                        f"required parameter {p!r} is not in the store; "
                        f"stored parameters are {cat.params}. Pass "
                        f"required=False for a {fill_value}-filled column.")
                out[p] = np.full(n_out, fill_value)
                continue
            d = self._dataset(p)
            if take is None:
                out[p] = d[a:b]
            elif take[1] < take[0]:      # rows is empty
                out[p] = np.empty(0, dtype=d.dtype)
            else:
                lo, hi, local = take
                out[p] = d[a + lo:a + hi + 1][local]
        return out


class GWCatalog:
    def __init__(self, store_path, _sel=None):
        from .ingest import read_store_mock_data
        self.path = store_path
        with h5py.File(store_path, "r") as f:
            self.params = [p.decode() if isinstance(p, bytes) else str(p)
                           for p in f.attrs["param_names"]]
            #: True when the store holds SYNTHETIC samples (written with
            #: ``mock_data=True``; see :data:`gwcat.ingest.STORE_MOCK_DATA_ATTR`).
            #: Every view re-reads it from the same file, and every PE exporter
            #: stamps it as the ``mock_data`` attr darksirens reads.
            self.mock_data = read_store_mock_data(f)
            self.offsets = f["index/offsets"][:]
            self.names = np.array([n for n in f["index/event_names"][:]])
            self.meta = {k: f[f"meta/{k}"][:] for k in f["meta"].keys()}
            # Per-event x per-parameter availability mask (PR 5).  Legacy stores
            # (schema < 1.1) have no mask; treat every stored column as available
            # for every event, which is exact because the old intersection
            # ingest guaranteed it.
            if "avail" in f and "mask" in f["avail"]:
                avail = np.asarray(f["avail/mask"][:], dtype=bool)
            else:
                avail = None
        # decode bytes -> str for string meta
        for k, v in self.meta.items():
            if v.dtype.kind in ("S", "O"):
                self.meta[k] = np.array([x.decode() if isinstance(x, bytes) else x
                                         for x in v])
        self.names = np.array([n.decode() if isinstance(n, bytes) else n
                               for n in self.names])
        #: param name -> column index into ``self.avail`` / ``self.params``.
        self._param_index = {p: j for j, p in enumerate(self.params)}
        self.avail = (avail if avail is not None
                      else np.ones((len(self.names), len(self.params)),
                                   dtype=bool))
        self._sel = np.arange(len(self.names)) if _sel is None else np.asarray(_sel)
        self._source_class_cache = None
        # Provenance of the most recent select() call (defaults for a fresh
        # catalog with no filters applied yet).
        self._far_policy = "none"
        self._n_missing_far = 0
        self._selection_source_class = None
        self._selection_event_list = None
        # The EFFECTIVE selection: every cut this view accumulated, across
        # however many select() calls produced it.  The per-call attributes
        # above describe only the last one, which is what let a filtered export
        # advertise itself as unfiltered (GW-33).
        self._selection_spec = SelectionSpec()
        # Waveform / sample-set policy provenance (PR 6).  Defaults describe a
        # fresh view with no policy applied yet.  NOTE: _homogeneous_sample_sets
        # = True here is a placeholder, not a measurement -- a fresh multi-set
        # store IS inhomogeneous, and the real value is computed by select(),
        # which both exporters go through.  Read it only from a select()ed view.
        self._waveform_policy = "preferred"
        self._waveform_approximant = None
        self._selection_reasons = None
        self._homogeneous_sample_sets = True
        self._sample_set_map_report = None
        #: Content digest of the event-map that chose this view's sample sets
        #: (:func:`sample_set_map_digest`), or None.
        self._sample_set_map_digest = None

    # ---- selection (operates on metadata only; cheap) --------------------
    @property
    def selection_spec(self) -> SelectionSpec:
        """The EFFECTIVE :class:`SelectionSpec` behind this view.

        Composed across every :meth:`select` call that produced it, so it
        describes the events the view actually holds -- not the arguments of
        whichever call came last.  This is what the exporters record.
        """
        return self._selection_spec

    @property
    def n_events(self):
        return len(self._sel)

    @property
    def event_names(self):
        return self.names[self._sel]

    @property
    def source_class(self):
        """Canonical per-event source-class labels for ALL events in the store.

        Prefers the ``meta/source_class`` column; falls back to the legacy
        ``meta/compact_type`` column; otherwise ``Unknown``.  Always returns
        canonical labels (BBH/NSBH/BNS/MassGap/Unknown).
        """
        if self._source_class_cache is None:
            if "source_class" in self.meta:
                raw = self.meta["source_class"]
            elif "compact_type" in self.meta:
                raw = self.meta["compact_type"]
            else:
                raw = ["Unknown"] * len(self.names)
            self._source_class_cache = np.array(
                [normalize_source_class(x) for x in raw])
        return self._source_class_cache

    def _far_available_mask(self):
        """Boolean per-event mask: is a usable FAR present for this event?

        Uses the explicit ``meta/far_available`` column when the store provides
        it; otherwise derives availability from a finite ``meta/far`` value.
        Absent FAR is a valid, non-crashing state.
        """
        if "far_available" in self.meta:
            return np.asarray(self.meta["far_available"], dtype=float) > 0.5
        if "far" in self.meta:
            return np.isfinite(np.asarray(self.meta["far"], dtype=float))
        return np.zeros(len(self.names), dtype=bool)

    def _pastro_column(self):
        """Per-row astrophysical probability, resolved across both spellings.

        ``p_astro`` and ``pastro`` are the same quantity (see
        :data:`gwcat.event_metadata.PASTRO_KEYS`); which column a store
        populated depends on which key its event table used and on when it was
        ingested.  Every consumer of a p_astro reads this, so none of them can
        report "absent" about a value the store holds under the other name.
        """
        from .event_metadata import resolve_pastro_column
        return resolve_pastro_column(self.meta, len(self.names))

    def select(self, compact_type=None, far_max=None, pastro_min=None,
               snr_min=None, z_max=None, m1_src_range=None, m2_src_range=None,
               sky_area_max=None, names=None, allowed_names=None,
               allowed_names_authoritative=True, source_class=None,
               event_list=None, allow_missing_far=False, require_far=False,
               waveform_policy=None, approximant=None,
               sample_set_map=None, nrsur_q_rule=None,
               nrsur_q_rule_substitute=False,
               allow_unpaired_point_estimate_cuts=False):
        """Return a filtered view of the catalog (no sample copy).

        Source-class / event-list / FAR options (PR 2)
        ------------------------------------------------
        source_class : str, iterable, or None
            Filter by canonical source class using the ``bbh``/``nsbh``/``bns``/
            ``cbc`` keywords (``cbc`` = all compact-binary classes) or a
            canonical class name.  Operates on the ``meta/source_class`` column
            (falling back to ``meta/compact_type``), NOT on a static name list.
        event_list : str, path, iterable, or None
            Restrict the selection to a user event-list file (one name per line;
            ``#`` comments allowed) or an in-memory sequence of event names.
        far_max : float or None
            Keep events whose catalog FAR is ``<= far_max`` (per year).  It
            must be finite and > 0 (a NaN, infinite, zero or negative cut
            raises); ``None`` applies no FAR cut.
        allow_missing_far, require_far : bool
            Policy for ``far_max`` when a selected event has no FAR
            (``far_available=False``).  ``require_far=True`` fails loudly;
            ``allow_missing_far=True`` keeps the event, warns, and records the
            absence; the default drops missing-FAR events (legacy behavior).
        pastro_min : float or None
            Threshold on the event's astrophysical probability, read from
            whichever of the ``p_astro`` / ``pastro`` meta columns carries a
            finite value for that row (they are one quantity under two
            spellings).  Events with neither are dropped, with a warning naming
            them; a store where NO candidate event has either raises, because a
            threshold crossed with an all-absent column is a configuration
            error, not a selection (GW-14).
        m1_src_range, m2_src_range, sky_area_max
            Cuts on per-event point estimates (posterior-median source-frame
            masses, the 90% sky area).  Cutting a view is always legal, but no
            injection campaign reproduces these, so the exporters refuse a view
            that carries one (:meth:`SelectionSpec.check_pairable`) unless
            ``allow_unpaired_point_estimate_cuts=True`` declares it here; the
            declaration is recorded and survives chained views.

        Waveform / sample-set policy (PR 6)
        -----------------------------------
        waveform_policy : {"preferred", "mixed-first", "strict-approximant", \
"all", "event-map"} or None
            Resolve which sample set represents each event AFTER the metadata
            cuts above.  Guarantees one sample set per event unless
            ``"all"``.  ``None`` (default) asks for no policy of its own:
            ``"preferred"`` on an unfiltered catalog, the view's own policy on
            a view ``select()`` already returned.  An explicit policy
            re-chooses on a view under ``"all"``, and is refused on a view a
            different policy resolved when its events have other sample sets
            in the store.  ``"preferred"`` uses the ``is_preferred`` /
            ``priority_rank`` meta columns; ``"mixed-first"`` prefers an
            ``is_mixed`` set; ``"strict-approximant"`` requires ``approximant``
            for every event (failing loudly otherwise); ``"all"`` keeps every
            sample set.  For a single-sample-set store (one row per event, no
            sample-set columns) every policy is a no-op.  See
            :mod:`gwcat.waveform_policy`.
        approximant : str or None
            Required approximant for ``waveform_policy="strict-approximant"``;
            matched against each row's ``approximant`` or ``waveform`` family.
        sample_set_map, nrsur_q_rule, nrsur_q_rule_substitute
            ``waveform_policy="event-map"`` only (GW-40e): the explicit
            ``{event: label}`` map (JSON / popsummary path, mapping, or
            :class:`gwcat.waveform_policy.SampleSetMap`) and the optional NRSur
            q-rule threshold, evaluated on this store's
            ``{prefix}:IMRPhenomXPHM-SpinTaylor`` samples.  See
            :func:`gwcat.waveform_policy.resolve_event_map`.  The resolution
            report is kept on the view as ``_sample_set_map_report``.

        Effective selection provenance (GW-33)
        --------------------------------------
        The returned view carries :attr:`selection_spec`, the EFFECTIVE
        :class:`SelectionSpec`: this call composed with the spec of the view it
        was called on, exactly as the rows are composed.  The exporters record
        that spec rather than their own arguments, so a product built from an
        already-filtered view states the filter it actually holds.
        """
        import warnings
        if require_far and allow_missing_far:
            raise ValueError(
                "require_far and allow_missing_far are mutually exclusive")
        if names is not None and allowed_names is not None:
            # Only allowed_names used to be applied, and names= was dropped
            # without a word (review 2026-12-12).
            raise ValueError(
                "select(): pass names= or allowed_names=, not both. They are "
                "two spellings of one filter; to intersect two lists, chain "
                "select() calls or pass the second as event_list=.")

        if z_max is not None:
            raise NotImplementedError(
                "select(z_max=...) is not a per-sample redshift cut and never "
                "was -- the argument was accepted and silently ignored, so an "
                "analysis asking for it shipped uncut. The per-sample cut lives "
                "on the exporters: to_darksirens(z_max=...) / "
                "export(..., z_max=...) / build_pe_product(..., z_max=...), "
                "which drop samples above z_max before resampling.\n"
                "\n"
                "An event-level z_max is deliberately NOT offered in its place. "
                "select()'s other cuts act on posterior medians, and a hard cut "
                "on a noisy point estimate is not reproduced by the same cut on "
                "the injections' true values, so it biases the selection "
                "function exactly at the boundary (Essick & Fishbach; see "
                "GW-12). Cut samples, or cut on something the injection "
                "campaign can reproduce.")

        m = np.ones(len(self.names), dtype=bool)
        # The cuts on quantities stored PER SAMPLE SET (class, posterior-median
        # SNR and masses, sky area), kept apart from the event-level ones
        # (names, FAR, p_astro) so that they can be applied to the sample set
        # the waveform policy chooses rather than to every row before it
        # chooses (review 2026-10-20; see the policy resolution below).  `m`
        # stays the AND of everything, for the in-scope bookkeeping.
        m_row = np.ones(len(self.names), dtype=bool)
        m_evt = np.ones(len(self.names), dtype=bool)
        # The per-sample-set cuts other than snr_min, so that the missing-SNR
        # accounting below counts only rows every OTHER cut keeps.
        m_row_nosnr = np.ones(len(self.names), dtype=bool)
        # What this call actually applies, for the effective spec below: a
        # compact_type that allowed_names overrules is NOT a cut this view made.
        applied_compact_type = None
        name_filters = []
        ct_column = None
        if compact_type is not None:
            # One canonical class, matched against the normalised column
            # (review 2026-10-20).  The match used to be exact and
            # case-sensitive: compact_type="bbh" selected nothing while the
            # provenance recorded "BBH", and the v1 exporter wrote an empty
            # file.  A token that names no single class, and a store without
            # the column, are configuration errors.
            ct_classes = resolve_filter_classes(compact_type)
            if len(ct_classes) != 1:
                raise ValueError(
                    f"compact_type={compact_type!r} names {sorted(ct_classes)}; "
                    f"compact_type is ONE class (BBH, NSBH, BNS, MassGap or "
                    f"Unknown). Use source_class= for a set of classes.")
            compact_type = next(iter(ct_classes))
            if "compact_type" not in self.meta:
                raise ValueError(
                    f"select(compact_type={compact_type!r}) needs the "
                    f"'compact_type' meta column and this store has none "
                    f"(columns: {sorted(self.meta)}); use source_class=.")
            ct_column = np.array([normalize_source_class(x)
                                  for x in self.meta["compact_type"]])
            apply_compact_type = (allowed_names is None or
                                  not allowed_names_authoritative)
            if apply_compact_type:
                c = (ct_column == compact_type)
                m &= c
                m_row &= c
                m_row_nosnr &= c
                applied_compact_type = compact_type
        if source_class is not None:
            allowed_classes = resolve_filter_classes(source_class)
            c = np.isin(self.source_class, list(allowed_classes))
            m &= c
            m_row &= c
            m_row_nosnr &= c
        if pastro_min is not None:
            # Read the RESOLVED value, not one spelling of it: a store whose
            # event table used `p_astro` (the documented override key) holds a
            # NaN `pastro` column, and reading only that turned a populated
            # catalog into an empty selection (GW-14).
            pa = self._pastro_column()
            in_scope = m & np.isin(np.arange(len(self.names)), self._sel)
            nan_pa = np.isnan(pa)
            if in_scope.any() and nan_pa[in_scope].all():
                raise ValueError(
                    f"select(pastro_min={pastro_min}) would exclude all "
                    f"{int(in_scope.sum())} candidate event(s) because this "
                    f"store carries no p_astro at all: both the 'p_astro' and "
                    f"the 'pastro' meta columns are NaN for every one of them. "
                    f"A threshold crossed with an all-absent column is a "
                    f"configuration error, not a selection -- populate "
                    f"p_astro via the event_table/override file at ingest (see "
                    f"gwcat.event_metadata.assemble_event_metadata), or drop "
                    f"pastro_min.")
            n_nan = int(nan_pa[in_scope].sum())
            if n_nan:
                warnings.warn(
                    f"pastro_min={pastro_min} drops {n_nan} event(s) with no "
                    f"p_astro under either spelling: "
                    f"{sorted(self.names[in_scope & nan_pa].tolist())}. "
                    f"Populate p_astro via event_table at ingest to use this "
                    f"cut on them.")
            c = np.where(nan_pa, False, pa >= pastro_min)
            m &= c
            m_evt &= c
        n_missing_snr = 0
        snr_nan_rows = None
        if snr_min is not None:
            # The same rules as pastro_min / sky_area_max (review 2026-10-20).
            # snr_med is the median of network_optimal_snr, which no
            # GWTC-2.1/3 C01:Mixed set carries, so 57 of the 259 production BBH
            # events (GW150914 among them) are NaN -- and the cut dropped them
            # without a word, even at snr_min=0.
            if "snr_med" not in self.meta:
                raise ValueError(
                    f"select(snr_min={snr_min}) needs the 'snr_med' meta "
                    f"column and this store has none (columns: "
                    f"{sorted(self.meta)}).")
            snr = np.asarray(self.meta["snr_med"], dtype=float)
            nan_snr = np.isnan(snr)
            # The all-NaN refusal and the names are decided once EVERY other
            # cut has run (below): the name-list and FAR cuts come after this
            # one, and counting here blamed events an event_list, allowed_names
            # or far_max in the same call removed anyway -- 73 named instead of
            # 57 for the population list on the production store.  They are
            # also named after the waveform policy has chosen: on a store
            # holding several sample sets per event, an event whose CHOSEN set
            # has an SNR is not dropped for a sibling set that lacks one.
            snr_nan_rows = nan_snr
            c = np.where(nan_snr, False, snr >= snr_min)
            m &= c
            m_row &= c
        if m1_src_range is not None:
            lo, hi = m1_src_range
            c = (self.meta["m1_src_med"] >= lo) & (self.meta["m1_src_med"] <= hi)
            m &= c
            m_row &= c
            m_row_nosnr &= c
        if m2_src_range is not None:
            lo, hi = m2_src_range
            c = (self.meta["m2_src_med"] >= lo) & (self.meta["m2_src_med"] <= hi)
            m &= c
            m_row &= c
            m_row_nosnr &= c
        if sky_area_max is not None:
            # No presence guard (GW-37).  It used to skip the cut when the store
            # carried no sky_area_90 while `refine()` recorded the threshold
            # regardless, so the file advertised a cut it never applied -- and a
            # paired injection product built to the same criterion compared
            # EQUAL on that contract field.
            if "sky_area_90" not in self.meta:
                raise ValueError(
                    f"select(sky_area_max={sky_area_max}) needs the "
                    f"'sky_area_90' meta column and this store has none "
                    f"(columns: {sorted(self.meta)}). Silently skipping the cut "
                    f"would record a filter the file does not hold; re-ingest "
                    f"with sky areas (healpy is required to compute them), or "
                    f"drop sky_area_max.")
            sa = self.meta["sky_area_90"]
            in_scope = m & np.isin(np.arange(len(self.names)), self._sel)
            nan_sa = np.isnan(sa)
            # Same rule the sibling pastro_min cut applies (GW-14): a threshold
            # crossed with an all-absent column is a configuration error, not a
            # selection that legitimately keeps nothing.
            if in_scope.any() and nan_sa[in_scope].all():
                raise ValueError(
                    f"select(sky_area_max={sky_area_max}) would exclude all "
                    f"{int(in_scope.sum())} candidate event(s) because "
                    f"'sky_area_90' is NaN for every one of them (gwcat writes "
                    f"NaN when healpy is unavailable at ingest). Re-ingest with "
                    f"healpy installed, or drop sky_area_max.")
            n_nan = int(nan_sa[in_scope].sum())
            if n_nan:
                warnings.warn(
                    f"sky_area_max={sky_area_max} drops {n_nan} event(s) with "
                    f"no sky_area_90: "
                    f"{sorted(self.names[in_scope & nan_sa].tolist())}.")
            c = np.where(nan_sa, False, sa <= sky_area_max)
            m &= c
            m_row &= c
            m_row_nosnr &= c
        _whitelist = allowed_names if allowed_names is not None else names
        if _whitelist is not None:
            _whitelist_arr = np.asarray(_whitelist)
            missing = set(_whitelist_arr) - set(self.names)
            if missing:
                warnings.warn(
                    f"allowed_names: {len(missing)} name(s) not found in store "
                    f"and will be skipped: {sorted(missing)}"
                )
            if compact_type is not None and allowed_names is not None:
                present = np.isin(self.names, _whitelist_arr)
                dropped = self.names[present &
                                     (ct_column != compact_type)]
                if len(dropped):
                    action = ("will not be dropped because allowed_names is "
                              "authoritative" if allowed_names_authoritative
                              else "will be dropped")
                    warnings.warn(
                        f"compact_type={compact_type!r} excludes {len(dropped)} "
                        f"allowed_names event(s); they {action}: "
                        f"{sorted(dropped.tolist())}"
                    )
            c = np.isin(self.names, _whitelist_arr)
            m &= c
            m_evt &= c
            # Both spellings are the same filter -- membership in a fixed list
            # of names -- and normalise into the one whitelist the spec keeps.
            name_filters.append(
                ("allowed_names" if allowed_names is not None else "names",
                 [str(x) for x in _whitelist_arr.tolist()]))

        # User event-list file / sequence (additional intersection gate).
        if event_list is not None:
            listed = load_event_list(event_list)
            listed_arr = np.asarray(listed)
            name_filters.append(
                ("event_list:" + (os.fsdecode(event_list)
                                  if isinstance(event_list,
                                                (str, bytes, os.PathLike))
                                  else "custom_sequence"),
                 [str(x) for x in listed]))
            missing_ev = set(listed_arr) - set(self.names)
            if missing_ev:
                warnings.warn(
                    f"event_list: {len(missing_ev)} name(s) not found in store "
                    f"and will be skipped: {sorted(missing_ev)}"
                )
            c = np.isin(self.names, listed_arr)
            m &= c
            m_evt &= c

        # ── FAR handling with explicit missing-FAR policy ─────────────────
        far_policy = "none"
        n_missing_far = 0
        if far_max is not None:
            # `far <= nan` is False for every event, so a NaN cut kept only
            # the events with NO FAR under allow_missing_far, and the file
            # recorded far_max=nan -- the value an uncut product carries.
            # Same rule as the selection side's detection threshold.
            try:
                _far_max = float(far_max)
            except (TypeError, ValueError):
                _far_max = float("nan")
            if not (np.isfinite(_far_max) and _far_max > 0.0):
                raise ValueError(
                    f"far_max={far_max!r}: a FAR cut must be finite and "
                    f"positive; pass far_max=None for no FAR cut.")
            far = (np.asarray(self.meta["far"], dtype=float)
                   if "far" in self.meta else np.full(len(self.names), np.nan))
            fa = self._far_available_mask()
            in_scope = np.isin(np.arange(len(self.names)), self._sel)
            # Events passing every other filter and in the current selection.
            candidates = m & in_scope
            missing_mask = candidates & ~fa
            # EVENTS, not store rows: an event holds one row per sample set
            # (review 2026-12-12).  Under allow_missing the count is redone
            # below, on the events the view keeps.
            missing_names = sorted({str(n) for n in
                                    self.names[missing_mask].tolist()})
            n_missing_far = len(missing_names)
            below = np.zeros(len(self.names), dtype=bool)
            below[fa] = far[fa] <= far_max
            # The PE cut is inclusive while every injection mask is strict
            # (far < threshold), and the catalog FAR is GWOSC's value rounded to
            # two significant figures, so real events sit exactly on round
            # thresholds (0.25, 0.5; GW231002_143916 is published at 1.0).
            # The operator is recorded (far_cut_operator) and the events whose
            # published FAR equals far_max to that precision -- whose true FAR
            # may lie on either side -- are named (review 2026-10-20).  The
            # cut itself is unchanged.
            at_thr = np.zeros(len(self.names), dtype=bool)
            pos = fa & (far > 0) & np.isfinite(far)
            unit = np.zeros(len(self.names))
            unit[pos] = 10.0 ** (np.floor(np.log10(far[pos])) - 1)
            at_thr[pos] = np.abs(far[pos] - far_max) <= 0.5 * unit[pos]
            at_thr &= candidates
            if at_thr.any():
                warnings.warn(
                    f"far_max={far_max}: {int(at_thr.sum())} event(s) have a "
                    f"catalog FAR equal to the threshold at the two significant "
                    f"figures GWOSC publishes, so their true FAR may lie on "
                    f"either side of it: "
                    f"{sorted(set(self.names[at_thr].tolist()))}. This cut "
                    f"keeps them (far <= far_max) while every injection mask "
                    f"is strict (far < threshold); recorded as "
                    f"far_cut_operator='<='.")
            if require_far:
                if n_missing_far > 0:
                    raise ValueError(
                        f"require_far=True but {n_missing_far} selected event(s) "
                        f"have no FAR (far_available=False): "
                        f"{missing_names}. "
                        f"Pass allow_missing_far=True to keep them instead.")
                m &= below
                m_evt &= below
                far_policy = "require"
            elif allow_missing_far:
                m &= (below | ~fa)
                m_evt &= (below | ~fa)
                far_policy = "allow_missing"
            else:
                if n_missing_far > 0:
                    warnings.warn(
                        f"far_max cut dropped {n_missing_far} event(s) with "
                        f"missing FAR (far_available=False); pass "
                        f"allow_missing_far=True to keep them or require_far=True "
                        f"to fail loudly: {missing_names}")
                m &= below
                m_evt &= below
                far_policy = "drop_missing"

        # (The p_astro-absence warning used to live here, after the cut it was
        # meant to describe had already removed every NaN row from `m` -- so it
        # could never fire.  It is issued at the cut itself now.)
        in_view = np.isin(np.arange(len(self.names)), self._sel)

        if snr_nan_rows is not None:
            # The rows snr_min decides: in the view and kept by every other
            # cut, event-level (names, FAR, p_astro) and per-sample-set alike.
            snr_scope = m_evt & m_row_nosnr & in_view
            if snr_scope.any() and snr_nan_rows[snr_scope].all():
                raise ValueError(
                    f"select(snr_min={snr_min}) would exclude all "
                    f"{int(snr_scope.sum())} candidate event(s) because "
                    f"'snr_med' is NaN for every one of them (it is the median "
                    f"of network_optimal_snr, which many releases do not "
                    f"carry). A threshold crossed with an all-absent column is "
                    f"a configuration error, not a selection; drop snr_min.")
            snr_nan_rows = snr_nan_rows & snr_scope

        # ── Waveform / sample-set policy resolution (PR 6) ────────────────────
        # Collapse the metadata-selected rows to one sample set per event
        # (unless waveform_policy="all").  A no-op for single-sample-set stores.
        #
        # The policy chooses FIRST and the per-sample-set cuts then apply to the
        # set it chose (review 2026-10-20).  They used to run before it, so on a
        # store holding every sample set an event cut meant "keep the event if
        # ANY of its sets passes" and the policy then picked whichever survived:
        # snr_min=8 with mixed-first quietly switched 54 O3 events from
        # C01:Mixed (no SNR recorded) to C01:IMRPhenomXPHM with its own priors,
        # the reason claimed a fallback, the event-map route said the store did
        # not hold C01:Mixed, and a one-row-per-event store dropped the same
        # events under the same selection_spec_digest.  The candidates are every
        # row of each event that has at least one row passing every cut, so an
        # event no set of which passes never reaches the policy (and cannot make
        # strict-approximant fail); an event whose CHOSEN set fails a cut is
        # dropped -- a cut never substitutes a different waveform.
        passing = m & in_view
        pass_names = set(self.names[passing].tolist())
        cand = m_evt & in_view
        cand &= np.isin(self.names, list(pass_names))
        sel = np.nonzero(cand)[0]
        from .waveform_policy import (resolve_policy, resolve_event_map,
                                      load_sample_set_map, WAVEFORM_POLICIES)
        # None = no policy requested.  It used to be spelled "preferred", the
        # most common explicit policy, so an explicit "preferred" on a view
        # under "all" kept every sample set (review 2026-12-12).
        inherit = waveform_policy is None
        if inherit:
            waveform_policy = "preferred"
        map_report = None
        map_digest = None
        if sample_set_map is not None and waveform_policy == "event-map":
            sample_set_map = load_sample_set_map(sample_set_map)
            map_digest = sample_set_map_digest(sample_set_map)

        # ── A chained view keeps the sample sets its policy chose ────────────
        # (review 2026-10-20).  The exporters re-select with their own default
        # waveform_policy (then "preferred", now None), and a second select()
        # used to overwrite the view's policy with whatever it was passed: the
        # rows stayed the ones the first policy chose, while the file recorded
        # waveform_policy='preferred', an empty map hash, no substitutions and
        # reasons 'preferred:single_sample_set'.  Now a call that asks for no
        # policy of its own (or for the view's own) inherits the view's
        # choice, reasons and event-map report; a call asking for a DIFFERENT
        # policy is refused when the view's events have other sample sets in
        # the store, because those sets are no longer in the view to choose
        # from.  A view under "all" still holds every set, so any policy may
        # choose among them.
        # A request resolve_policy itself rejects (an unknown policy, a map or
        # q-rule without event-map) goes straight to it, for its own error.
        well_formed = (waveform_policy in WAVEFORM_POLICIES and (
            waveform_policy == "event-map"
            or (sample_set_map is None and nrsur_q_rule is None)))
        view_resolved = (self._selection_reasons is not None) and well_formed
        view_policy = self._waveform_policy
        default_call = (inherit and approximant is None
                        and sample_set_map is None and nrsur_q_rule is None
                        and not nrsur_q_rule_substitute)
        same_as_view = (
            waveform_policy == view_policy
            # resolve_policy reads approximant under strict-approximant only
            and (waveform_policy != "strict-approximant"
                 or approximant in (None, self._waveform_approximant))
            and (map_digest is None
                 or map_digest == self._sample_set_map_digest)
            and (nrsur_q_rule is None
                 or self._sample_set_map_report is not None
                 and nrsur_q_rule == self._sample_set_map_report.get(
                     "nrsur_q_rule"))
            and (not nrsur_q_rule_substitute
                 or self._sample_set_map_report is not None
                 and self._sample_set_map_report.get(
                     "nrsur_q_rule_substitute")))
        if view_resolved and (default_call or same_as_view):
            eff_policy = view_policy
            eff_approximant = self._waveform_approximant
            map_report = self._sample_set_map_report
            map_digest = self._sample_set_map_digest
            view_reason = dict(zip(np.asarray(self._sel).tolist(),
                                   list(self._selection_reasons)))
            kept = np.asarray(sel, dtype=int)
            reasons = [str(view_reason.get(int(r), "")) for r in kept]
            kept_names_all = self.names[kept] if kept.size else self.names[:0]
            homogeneous = len(set(kept_names_all.tolist())) == kept.size
        else:
            if view_resolved and view_policy != "all":
                counts = {}
                for nm in self.names.tolist():
                    counts[nm] = counts.get(nm, 0) + 1
                multi = sorted({str(nm) for nm in self.names[sel].tolist()
                                if counts.get(nm, 0) > 1})
                if multi:
                    raise ValueError(
                        f"this view's sample sets were already chosen by "
                        f"waveform_policy={view_policy!r}, and {len(multi)} of "
                        f"its events have other sample sets in the store that "
                        f"are no longer in the view (e.g. {multi[:5]}), so "
                        f"waveform_policy={waveform_policy!r} cannot re-choose "
                        f"them; the file would record a policy that did not "
                        f"make the choice. Pass the policy to the FIRST "
                        f"select() (or export from the unfiltered catalog).")
            eff_policy = waveform_policy
            eff_approximant = approximant
            if waveform_policy == "event-map":
                kept, reasons, homogeneous, map_report = resolve_event_map(
                    self.names, sel, self.meta, sample_set_map,
                    q_frac_fn=self._q_below_nrsur_floor_frac,
                    nrsur_q_rule=nrsur_q_rule,
                    nrsur_q_rule_substitute=nrsur_q_rule_substitute)
                # A map built in code carries no file hash; record its content
                # digest rather than an empty identity (review 2026-10-20).
                map_report = dict(map_report)
                map_report["map_content_sha256"] = map_digest
                if not map_report.get("map_sha256"):
                    map_report["map_sha256"] = map_digest
            else:
                kept, reasons, homogeneous = resolve_policy(
                    self.names, sel, self.meta, policy=waveform_policy,
                    approximant=approximant, sample_set_map=sample_set_map,
                    nrsur_q_rule=nrsur_q_rule,
                    nrsur_q_rule_substitute=nrsur_q_rule_substitute)
        kept = np.asarray(kept, dtype=int)
        kept_chosen = kept.copy()
        chosen_ok = m_row[kept] if kept.size else np.zeros(0, dtype=bool)
        if not chosen_ok.all():
            lost = sorted({str(self.names[r]) for r in kept[~chosen_ok]})
            kept_names_ok = {str(self.names[r]) for r in kept[chosen_ok]}
            lost = [n for n in lost if n not in kept_names_ok]
            if lost and eff_policy != "all":
                warnings.warn(
                    f"{len(lost)} event(s) dropped because the sample set "
                    f"waveform_policy={eff_policy!r} chose for them fails "
                    f"a per-sample-set cut (source_class/compact_type/snr_min/"
                    f"m1_src_range/m2_src_range/sky_area_max), although another "
                    f"of their sample sets passes: {lost[:10]}"
                    + ("" if len(lost) <= 10 else f" (+{len(lost) - 10} more)")
                    + ". The cuts apply to the chosen sample set; a cut never "
                      "switches an event to a different waveform.")
            reasons = [r for r, ok in zip(reasons, chosen_ok) if ok]
            kept = kept[chosen_ok]
            kept_names = self.names[kept] if kept.size else self.names[:0]
            homogeneous = bool(homogeneous) or (
                len(set(kept_names.tolist())) == kept.size)

        if far_policy == "allow_missing":
            # The events this view KEEPS without a FAR, counted after the
            # waveform policy chose and the per-sample-set cuts ran (review
            # 2026-12-12): counting candidate rows before the policy counted an
            # event once per sample set, and counted one whose chosen set a
            # per-set cut then dropped.
            fa_k = self._far_available_mask()[kept]
            missing_names = sorted({str(n) for n in
                                    self.names[kept[~fa_k]].tolist()})
            n_missing_far = len(missing_names)
            if n_missing_far:
                warnings.warn(
                    f"allow_missing_far=True: keeping {n_missing_far} "
                    f"event(s) with missing FAR through the far_max cut: "
                    f"{missing_names}")

        if snr_nan_rows is not None and snr_nan_rows.any():
            # Events the SNR cut dropped because the SNR of the set that
            # decides them is unknown: the chosen set when the event reached
            # the policy, any of its sets when none of them passed.
            final = set(self.names[kept].tolist()) if kept.size else set()
            chosen_nan = {str(self.names[r]) for r in kept_chosen
                          if snr_nan_rows[r]}
            missing = sorted(
                str(n) for n in set(self.names[snr_nan_rows].tolist())
                if n not in final
                and (n not in pass_names or n in chosen_nan))
            n_missing_snr = len(missing)
            if missing:
                warnings.warn(
                    f"snr_min={snr_min} drops {n_missing_snr} event(s) whose "
                    f"posterior-median SNR is unknown (snr_med NaN: the sample "
                    f"set carries no network_optimal_snr) -- not because their "
                    f"SNR is low: {missing}. No injection cut reproduces "
                    f"dropping events for missing metadata; recorded as "
                    f"n_events_missing_snr.")

        # ── The EFFECTIVE selection (GW-33) ───────────────────────────────────
        # Composed with the spec of the view this call was made on, because the
        # ROWS are composed the same way (`m` is ANDed with self._sel above).
        # Recording only this call's arguments is what let an export from
        # cat.select(source_class="bbh") keep every BBH row while writing an
        # empty source_class_filter.
        spec = self._selection_spec.refine(
            compact_type=applied_compact_type,
            source_class=source_class,
            far_max=far_max, snr_min=snr_min, pastro_min=pastro_min,
            sky_area_max=sky_area_max,
            m1_src_range=m1_src_range, m2_src_range=m2_src_range,
            name_filters=name_filters,
            allowed_names_authoritative=allowed_names_authoritative,
            far_policy=far_policy, n_missing_far=n_missing_far,
            allow_missing_far=allow_missing_far, require_far=require_far,
            waveform_policy=eff_policy, approximant=eff_approximant,
            allow_point_estimate_cuts=allow_unpaired_point_estimate_cuts,
            n_missing_snr=n_missing_snr,
            sample_set_map_digest=map_digest,
            nrsur_q_rule=(map_report or {}).get("nrsur_q_rule"),
            nrsur_q_rule_substitute=bool(
                (map_report or {}).get("nrsur_q_rule_substitute", False)))

        result = GWCatalog(self.path, _sel=kept)
        result._selection_spec = spec
        result._far_policy = far_policy
        result._n_missing_far = n_missing_far
        # The detection cut, numerically.  Essick & Fishbach require the EVENT
        # cut and the INJECTION detection cut to be the same statistic at the
        # same threshold; the exports recorded only the qualitative far_policy,
        # so there was nothing for the paired-file check to compare against.
        result._far_max = far_max
        result._snr_min = snr_min
        result._selection_source_class = source_class
        result._selection_event_list = event_list
        result._waveform_policy = eff_policy
        result._waveform_approximant = eff_approximant
        result._selection_reasons = np.asarray(reasons, dtype=object)
        result._homogeneous_sample_sets = bool(homogeneous)
        result._sample_set_map_report = map_report
        result._sample_set_map_digest = map_digest
        return result

    def _q_below_nrsur_floor_frac(self, event, label):
        """Fraction of ``label``'s posterior samples for ``event`` with
        ``m2/m1 < 1/6`` (the NRSur7dq4 prior floor), or None when the store has
        no such row (GW-40e).  Reads the whole STORE, not only this view: the
        reference set is a different sample set of the same event."""
        from .waveform_policy import NRSUR_Q_FLOOR
        ss = self.meta.get("sample_set_name")
        if ss is None:
            return None
        rows = np.nonzero((self.names == event)
                          & (np.asarray(ss) == label))[0]
        if rows.size == 0:
            return None
        r = int(rows[0])
        lo, hi = int(self.offsets[r]), int(self.offsets[r + 1])
        if hi <= lo:
            return None
        with h5py.File(self.path, "r") as f:
            m1 = np.asarray(f["samples/mass_1"][lo:hi], dtype=float)
            m2 = np.asarray(f["samples/mass_2"][lo:hi], dtype=float)
        return float(np.mean((m2 / m1) < NRSUR_Q_FLOOR))

    # ---- sample access ---------------------------------------------------
    def _slices(self):
        return [(self.offsets[i], self.offsets[i + 1]) for i in self._sel]

    def get(self, params, per_event=False, required=True, fill_value=np.nan):
        """Read columns for the current selection.

        per_event=False -> dict of flat concatenated arrays.
        per_event=True  -> dict of lists (one array per event).

        Required vs optional access (PR 5)
        ----------------------------------
        required : bool, default True
            When True (the default, preserving the historical contract), a
            requested parameter that is not in the store raises a clear
            :class:`gwcat.schema.MissingParameterError` (a ``KeyError`` subclass)
            naming the parameter and the stored set -- never a bare ``KeyError``.
        fill_value : float, default NaN
            When ``required=False``, a parameter absent from the store is
            returned as a ``fill_value``-filled column shaped like the current
            selection instead of raising.  Parameters present in the store but
            NaN-filled for some events at ingest return their stored values
            as-is; use :meth:`param_available` to learn which events had them.
        """
        from .schema import MissingParameterError
        params = [params] if isinstance(params, str) else list(params)
        out = {p: [] for p in params}
        sl = self._slices()
        with h5py.File(self.path, "r") as f:
            for p in params:
                if p not in self._param_index:
                    if required:
                        raise MissingParameterError(
                            f"required parameter {p!r} is not in the store; "
                            f"stored parameters are {self.params}. Pass "
                            f"required=False for a {fill_value}-filled column.")
                    out[p] = [np.full(b - a, fill_value) for (a, b) in sl]
                    continue
                d = f[f"samples/{p}"]
                out[p] = [d[a:b] for (a, b) in sl]
        if per_event:
            return out
        return {p: np.concatenate(v) if v else np.array([]) for p, v in out.items()}

    @contextlib.contextmanager
    def sample_reader(self):
        """One open handle on the store, for per-event / per-row sample reads.

        The counterpart to :meth:`get` for a consumer that decides WHICH rows it
        will keep before it wants their values -- the downsampling exporters.
        ``get`` must read every selected slice in full, so the PE export
        materialised 6.88M rows to emit 1.16M and peaked at 1.20 GiB; a reader
        streams one event at a time and retains only the drawn rows.

        Usage::

            with cat.sample_reader() as rd:
                n = rd.counts()                      # no sample read at all
                rows = rng.choice(n[0], size=5000)
                d = rd.read(0, ["mass_1"], rows=rows)
        """
        with h5py.File(self.path, "r") as f:
            yield _SampleReader(self, f)

    def param_available(self, param):
        """Boolean per-event availability of ``param`` for the current selection.

        True where the event actually provided the parameter at ingest, False
        where its slice is NaN-filled.  A parameter not in the store returns an
        all-False array (its column is entirely absent).
        """
        sel = np.asarray(self._sel)
        if param not in self._param_index:
            return np.zeros(sel.size, dtype=bool)
        return self.avail[sel, self._param_index[param]]

    def _require_params(self, need, export="export"):
        """Fail loudly if any ``need`` parameter is absent from the store or
        unavailable (NaN-filled) for a selected event, naming param + events."""
        from .schema import check_required
        check_required(need, self.params, self.avail, self.names,
                       np.asarray(self._sel), self._param_index, export=export)

    def _require_alternatives(self, alternative_groups, export="export"):
        """Fail loudly if, for any alternative group, no alternative is
        present+available for a selected event (the "any-of" companion to
        :meth:`_require_params`); naming the alternatives + events."""
        from .schema import check_required_alternatives
        check_required_alternatives(alternative_groups, self.params, self.avail,
                                    self.names, np.asarray(self._sel),
                                    self._param_index, export=export)

    def event(self, name, params=None):
        """Posterior samples for one event, as this view sees it.

        Respects the current selection and waveform policy, so inspecting an
        event agrees with what an export from the same view wrote.  It used to
        index the *whole* store and ignore both, which meant a per-event check
        could silently disagree with the file it was checking.

        Raises :class:`KeyError` for a name this view does not contain, naming
        whether the event exists in the store but was filtered out -- the two
        cases need different fixes, and a bare ``IndexError`` distinguished
        neither.
        """
        rows = np.nonzero(np.asarray(self.names) == name)[0]
        sel = np.asarray(self._sel)
        visible = [int(i) for i in rows if i in set(sel.tolist())]

        if not visible:
            if rows.size:
                raise KeyError(
                    f"event {name!r} is in the store but not in this view: it "
                    f"was removed by select() or by the waveform policy "
                    f"({getattr(self, '_waveform_policy', 'preferred')!r}). "
                    f"Call .event() on the unfiltered catalog to inspect it.")
            raise KeyError(
                f"event {name!r} is not in {self.path}. This view has "
                f"{len(sel)} event row(s).")
        if len(visible) > 1:
            raise KeyError(
                f"event {name!r} matches {len(visible)} sample-set rows in this "
                f"view (waveform_policy="
                f"{getattr(self, '_waveform_policy', 'preferred')!r}); "
                f".event() returns one row. Re-select with a policy that "
                f"resolves to a single sample set.")

        i = visible[0]
        a, b = self.offsets[i], self.offsets[i + 1]
        params = params or self.params
        with h5py.File(self.path, "r") as f:
            return {p: f[f"samples/{p}"][a:b] for p in params if p in self.params}

    # ---- derived quantities (computed, not stored) -----------------------
    def mass_ratio(self, per_event=False):
        d = self.get(["mass_1", "mass_2"], per_event=per_event)
        if per_event:
            return [m2 / m1 for m1, m2 in zip(d["mass_1"], d["mass_2"])]
        return d["mass_2"] / d["mass_1"]

    def chirp_mass(self, frame="detector", per_event=False):
        m1, m2 = ("mass_1", "mass_2") if frame == "detector" else \
                 ("mass_1_source", "mass_2_source")
        d = self.get([m1, m2], per_event=per_event)
        f = lambda a, b: (a * b) ** 0.6 / (a + b) ** 0.2
        if per_event:
            return [f(x, y) for x, y in zip(d[m1], d[m2])]
        return f(d[m1], d[m2])

    def chi_eff(self, per_event=False):
        if "chi_eff" in self.params:
            return self.get("chi_eff", per_event=per_event)["chi_eff"] \
                if not per_event else self.get("chi_eff", per_event=True)["chi_eff"]
        # derive from z-components
        d = self.get(["mass_1", "mass_2", "spin_1z", "spin_2z"], per_event=per_event)
        f = lambda m1, m2, s1, s2: (m1 * s1 + m2 * s2) / (m1 + m2)
        if per_event:
            return [f(*x) for x in zip(d["mass_1"], d["mass_2"], d["spin_1z"], d["spin_2z"])]
        return f(d["mass_1"], d["mass_2"], d["spin_1z"], d["spin_2z"])

    def source_masses(self, cosmology=None):
        """Return (m1_src, m2_src). cosmology=None uses stored redshift;
        otherwise recompute z from dL under the given (H0, Om0)."""
        if cosmology is None:
            if "redshift" in self.params:
                d = self.get(["mass_1", "mass_2", "redshift"])
                z = d["redshift"]
            else:
                raise ValueError("no stored redshift; pass cosmology=(H0,Om0)")
        else:
            d = self.get(["mass_1", "mass_2", "luminosity_distance"])
            z = z_of_dL(d["luminosity_distance"], make_cosmology(*cosmology))
        return d["mass_1"] / (1 + z), d["mass_2"] / (1 + z)

    # ---- v1 darksirens export (Jacobian here and in the gwcat2 PE builder) --
    def to_darksirens(self, out_path, compact_type=None, nsamp=4096,
                      far_max=None, pastro_min=None, z_max=None,
                      seed=0, replace="auto", cosmology=None, amax=AMAX_AUTO,
                      amax_fallback=0.99,
                      spin_prior_mode="include",
                      allowed_names=None,
                      allowed_names_authoritative=True,
                      source_class=None, event_list=None,
                      allow_missing_far=False, require_far=False,
                      waveform_policy=None, approximant=None,
                      sample_set_map=None, nrsur_q_rule=None,
                      nrsur_q_rule_substitute=False,
                      write_summary: bool = False,
                      summary_context: Optional[dict] = None,
                      allow_zero_p_pe: bool = False,
                      allow_unpaired_pastro_min: bool = False,
                      allow_unpaired_point_estimate_cuts: bool = False,
                      max_out_of_support_frac: float = 0.0,
                      allow_out_of_support: bool = False):
        """Write an HDF5 consumable by darksirens.gw.utils.load_gw_samples.

        p_pe convention (spin-prior contract)
        -------------------------------------
        p_pe is the PE prior in the (m1det, q, dL[, chi_eff]) basis that
        darksirens.gw.utils.load_gw_samples divides out per event.

        For a uniform detector-frame component-mass prior the (m1det, q)-basis
        density carries a Jacobian |dm2det/dq| = m1det, so the mass-Jacobian
        contribution is:

            p_pe = m1det * p_dL_pe

        The mass Jacobian is applied at export only: here and, for gwcat2
        products, in gwcat.export.build_pe_product. The store keeps the
        mass-prior-agnostic p_dL_pe, and the distance prior p_dL_pe remains a
        FACTOR of p_pe (it is not divided out).

        The 1-D chi_eff prior is governed by ``spin_prior_mode`` (Mode A is the
        default):

        * ``"include"`` (default): the 1-D isotropic chi_eff prior is multiplied
          into p_pe here, so the exported p_pe already contains it.  Downstream
          (darksirens) MUST NOT multiply the chi_eff prior again — doing so
          double-counts it.  Recorded as ``chi_eff_prior_applied_to_p_pe=True``
          and the legacy ``chi_eff_in_p_pe=True``.
        * ``"exclude"``: p_pe carries NO chi_eff prior factor (only the mass
          Jacobian and the distance prior).  Downstream MUST apply the 1-D
          chi_eff prior itself.  Recorded as
          ``chi_eff_prior_applied_to_p_pe=False``.

        ``"passthrough"`` is intentionally NOT offered: the store never bakes a
        spin prior into p_dL_pe, so "no spin-prior manipulation" is byte-for-byte
        identical to ``"exclude"`` (there is nothing distinct to pass through).

        Parameters
        ----------
        spin_prior_mode : {"include", "exclude"}
            Whether the exported p_pe contains the 1-D chi_eff prior factor.
            Default ``"include"`` (Mode A) is byte-identical to prior behavior.
            Any other value raises ``ValueError``.
        amax : float or ``"auto"``, default ``"auto"``
            Ceiling of the spin-magnitude prior the 1-D chi_eff prior is
            evaluated at.  ``"auto"`` (GW-37, matching ``export(...)`` and
            ``gwcat export pe``) reads EACH event's own ``meta/spin_amax_1`` /
            ``spin_amax_2``; a number forces one ceiling on every event, which
            is what the pre-GW-37 default of ``0.99`` did.  One scalar cannot
            describe a store that mixes spin priors -- a restricted-spin
            analysis ingests at ``amax=0.05``, where the density ratio against
            0.99 runs 2.41 at chi_eff = 0 -- and the marginal's dependence on
            the ceiling is chi_eff-dependent, so the error does not cancel.
        amax_fallback : float, default 0.99
            Ceiling used for an event whose store meta carries no spin amax
            (NaN), warned about and recorded per event in
            ``chi_eff_amax_source_per_event``.
        cosmology : tuple (H0, Om0) or None
            Cosmology used for the z_max cut, the dL→z inversion, and the
            stored source masses / redshift.

            * ``None`` (default, "per-event" mode): EACH event independently
              uses its OWN stored PE cosmology (``meta/dL_prior_H0`` /
              ``meta/dL_prior_Om0``).  This is the scientifically correct
              behavior for mixed-release selections whose events were analysed
              under different cosmologies.  If any selected event has a missing
              (NaN) or absent per-event cosmology, the export fails loudly and
              names the offending events; pass an explicit override instead.
            * ``(H0, Om0)`` ("override" mode): that single cosmology is applied
              to ALL events, ``cosmology_override_used=True`` is recorded, and
              the override parameters are written into the output attrs.

            .. note:: Migration.  Earlier versions took the FIRST selected
               event's cosmology and applied it to every event's z_of_dL and
               source-frame masses.  For selections whose events share one
               cosmology (the common case, including all bundled tests) the
               output is byte-identical.  For mixed-cosmology selections the
               numerical output now differs -- that difference is the bug fix.
               Provenance is recorded in the output attrs ``cosmology_mode``,
               ``cosmology_per_event_varies``, ``cosmology_H0_per_event`` and
               ``cosmology_Om0_per_event``.
        z_max : float or None
            Per-sample redshift cut.  Samples above z_max are dropped BEFORE
            resampling to nsamp.  Requires cosmology or stored redshift.
        compact_type : str or None
            Optional metadata compact-type cut.  The default None means no
            derived compact-type gate is applied; use compact_type="BBH" only
            when that additional metadata cut is desired.
        allowed_names_authoritative : bool
            If True, allowed_names is treated as authoritative and compact_type
            is not applied as an additional gate.  A warning is still emitted
            when compact_type would exclude allowed names.
        source_class : str, iterable, or None
            Source-class filter (``bbh``/``nsbh``/``bns``/``cbc`` or a canonical
            class).  ``cbc`` selects all compact-binary classes.  See
            :meth:`select`.
        event_list : str, path, iterable, or None
            User event-list filter (file path or in-memory sequence).
        allow_missing_far, require_far : bool
            Missing-FAR policy for the ``far_max`` cut; recorded in the output
            HDF5 provenance attributes ``far_policy``, ``allow_missing_far``,
            ``require_far``, and ``n_events_missing_far``.
        waveform_policy : {"preferred", "mixed-first", "strict-approximant", \
"all", "event-map"} or None
            Which sample set represents each event (PR 6).  Guarantees one
            sample set per event unless ``"all"``.  Default ``None``:
            ``"preferred"`` on an unfiltered catalog, the exported view's own
            policy on a ``select()``ed view (see :meth:`select`).
            ``"preferred"`` is a no-op for single-sample-set stores, so
            existing exports are unchanged.  ``"strict-approximant"`` fails loudly (naming the events)
            when ``approximant`` is unavailable for one.  See :meth:`select` and
            :mod:`gwcat.waveform_policy`.  The chosen policy, the per-event
            chosen ``sample_set_name`` / ``approximant`` arrays, and a
            ``homogeneous_sample_sets`` boolean are written to the output attrs
            so a multi-waveform (``"all"``) file is never presented as
            homogeneous.
        approximant : str or None
            Required approximant for ``waveform_policy="strict-approximant"``.
        sample_set_map, nrsur_q_rule, nrsur_q_rule_substitute
            ``waveform_policy="event-map"`` only, as in :meth:`select`.  This
            path used to offer the policy without taking a map, so it could
            never succeed (review 2026-10-20).  The ``gwcat export-darksirens``
            command still has no option for a map: use ``gwcat export pe
            --waveform-policy event-map --sample-set-map MAP`` there.
        write_summary : bool, default False
            (PR 10) When True, write ``<out_path>.validation_summary.json`` and
            ``.md`` next to ``out_path`` (see :mod:`gwcat.validation_summary`).
            Opt-in at the library level; the unified ``gwcat export-darksirens``
            CLI turns this on by default (``--no-summary`` to disable).
        summary_context : dict, optional
            Extra fields merged into the written summary. Never populated
            automatically.
        allow_unpaired_pastro_min : bool, default False
            Write the file even though a ``pastro_min`` cut is in effect.  The
            campaigns carry no per-injection p_astro (every selection export
            records ``p_astro_available=False``), so no injection-side cut
            reproduces it and the pair is not usable; see
            :meth:`SelectionSpec.check_pairable`.
        allow_unpaired_point_estimate_cuts : bool, default False
            Write the file even though the exported view carries a cut on
            per-event point estimates (``m1_src_range`` / ``m2_src_range`` /
            ``sky_area_max``), which no injection campaign reproduces.  The
            file then records ``point_estimate_cuts`` and the paired
            validator refuses it; see :meth:`SelectionSpec.check_pairable`.
        max_out_of_support_frac, allow_out_of_support
            The 2.0 builder's spin-support gate: a sample outside the chi_eff
            prior's support (a forced ``amax`` below the samples) gets an
            exactly-zero p_pe, and the export refuses when the fraction of such
            samples exceeds ``max_out_of_support_frac`` (default 0) unless
            ``allow_out_of_support=True``.  The counts are recorded either way
            (``n_samples_out_of_support``, ``n_out_of_support_per_event``).

        Provenance (GW-33)
        ------------------
        The selection attrs are written from the EFFECTIVE
        :attr:`selection_spec` of the exported view -- this call's filters
        composed with those of the view it was called on -- so exporting from
        ``cat.select(source_class="bbh")`` records the BBH filter instead of
        this call's defaults.  ``event_list_digest`` identifies the events
        written, independently of how they were spelled.
        """
        valid_spin_modes = ("include", "exclude")
        if spin_prior_mode not in valid_spin_modes:
            raise ValueError(
                f"spin_prior_mode={spin_prior_mode!r} is invalid; choose one "
                f"of {valid_spin_modes}. 'passthrough' is not offered because "
                f"the store keeps a spin-prior-agnostic p_dL_pe, so 'exclude' "
                f"already means 'no chi_eff prior applied'.")
        if (waveform_policy == "event-map" and sample_set_map is None
                and self._waveform_policy != "event-map"):
            from .waveform_policy import SampleSetMapError
            raise SampleSetMapError(
                "waveform_policy='event-map' needs a sample-set map: pass "
                "sample_set_map= to to_darksirens (a JSON file, a popsummary "
                "file, a mapping or a SampleSetMap), or export a view already "
                "selected with one. The `gwcat export-darksirens` command has "
                "no option for a map; use `gwcat export pe --waveform-policy "
                "event-map --sample-set-map MAP` instead.")
        sub = self.select(compact_type=compact_type, far_max=far_max,
                          pastro_min=pastro_min, allowed_names=allowed_names,
                          allowed_names_authoritative=allowed_names_authoritative,
                          source_class=source_class, event_list=event_list,
                          allow_missing_far=allow_missing_far,
                          require_far=require_far,
                          waveform_policy=waveform_policy,
                          approximant=approximant,
                          sample_set_map=sample_set_map,
                          nrsur_q_rule=nrsur_q_rule,
                          nrsur_q_rule_substitute=nrsur_q_rule_substitute,
                          allow_unpaired_point_estimate_cuts=(
                              allow_unpaired_point_estimate_cuts))
        # The EFFECTIVE selection: this call's filters composed with those the
        # exported view already carried (GW-33).  Everything this exporter
        # records about the selection comes from here, and the cut no injection
        # campaign can reproduce is refused before any samples are read.
        spec = sub.selection_spec
        spec.check_pairable(
            allow_unpaired_pastro_min=allow_unpaired_pastro_min)
        # ── The class cut the paired selection file cannot reproduce (GW-12) ─
        # Warned here, at export time, rather than only by the validator that
        # will refuse the finished pair: the cheap alternative (event_list=) is
        # a choice about how to build THIS product.  Asked of the EFFECTIVE
        # spec, so a view that was already class-filtered warns too -- that is
        # the case where nothing else would have said it (GW-33).
        if spec.source_class_requested:
            warnings.warn(PE_MEDIAN_CUT_WARNING)
        from .schema import DARKSIRENS_REQUIRED
        need = list(DARKSIRENS_REQUIRED)
        # Required-parameter contract (PR 5): fail loudly -- naming the missing
        # parameter(s) and event(s) -- if a required export column is absent
        # from the store or NaN-filled for any selected event, rather than
        # producing a silently-wrong export.
        sub._require_params(need, export="darksirens export")
        per = sub.get(need, per_event=True)
        rng = np.random.default_rng(seed)

        # ── Resolve cosmology: per-event (default) or a single override ─────
        # cosmology=None  -> each event uses ITS OWN stored PE cosmology
        #                    (meta/dL_prior_H0, meta/dL_prior_Om0).
        # cosmology=(H0,Om0) -> that single override is applied to EVERY event.
        # The first EXPORTED event's cosmology is kept as the scalar
        # pe_cosmology_H0/Om0 for backward compatibility (set after the
        # sampling loop), but the authoritative record in per-event mode is the
        # per-event array written to attrs.
        sel_idx = np.asarray(sub._sel)
        have_cosmo_cols = ("dL_prior_H0" in sub.meta
                           and "dL_prior_Om0" in sub.meta)
        if cosmology is not None:
            cosmology_mode = "override"
            override_H0, override_Om0 = float(cosmology[0]), float(cosmology[1])
            per_event_H0 = np.full(sub.n_events, override_H0, dtype=float)
            per_event_Om0 = np.full(sub.n_events, override_Om0, dtype=float)
            pe_H0, pe_Om0 = override_H0, override_Om0
        else:
            cosmology_mode = "per-event"
            if not have_cosmo_cols:
                raise ValueError(
                    "cosmology=None requires a per-event PE cosmology in the "
                    "store (meta/dL_prior_H0 and meta/dL_prior_Om0), but those "
                    "columns are absent. Pass an explicit cosmology=(H0, Om0) "
                    "override to apply one cosmology to all events.")
            per_event_H0 = np.asarray(sub.meta["dL_prior_H0"],
                                      dtype=float)[sel_idx]
            per_event_Om0 = np.asarray(sub.meta["dL_prior_Om0"],
                                       dtype=float)[sel_idx]
            bad = ~(np.isfinite(per_event_H0) & np.isfinite(per_event_Om0))
            if bad.any():
                bad_names = sorted(np.asarray(sub.event_names)[bad].tolist())
                raise ValueError(
                    f"cosmology=None but {int(bad.sum())} selected event(s) "
                    f"have no stored PE cosmology (dL_prior_H0/dL_prior_Om0 is "
                    f"NaN): {bad_names}. Pass an explicit cosmology=(H0, Om0) "
                    f"override to apply one cosmology to all events.")

        # Per-event cosmology objects, built once per unique (H0, Om0) pair.
        _cosmo_cache: dict = {}

        def _cosmo_for(e):
            key = (per_event_H0[e], per_event_Om0[e])
            c = _cosmo_cache.get(key)
            if c is None:
                c = make_cosmology(*key)
                _cosmo_cache[key] = c
            return c

        cols = {k: [] for k in ["m1det", "m2det", "dL", "ra", "dec",
                                "chieff", "p_pe", "redshift", "m1src", "m2src"]}
        kept = []
        kept_H0, kept_Om0 = [], []
        # Per-written-row sample-set provenance (PR 6), aligned with ``kept``.
        kept_ss_name, kept_ss_approx, kept_ss_reason = [], [], []
        # Resampling provenance (GW-13), aligned with ``kept``.
        n_unique_per_event, upsampled_events = [], []
        #: Posterior samples available to each kept event's draw (after the
        #: z_max cut).  A bootstrapped event's per-event Monte Carlo variance
        #: is understated by about 1 + nsamp / n_available when its repeated
        #: rows are treated as independent (review 2026-10-20); recorded so a
        #: consumer can correct it.
        n_available_per_event = []

        def _ss_meta(row, field):
            v = sub.meta.get(field)
            if v is None:
                return ""
            x = v[int(row)]
            return x.decode() if isinstance(x, (bytes, bytearray)) else str(x)

        sel_rows = np.asarray(sub._sel)
        reasons_arr = getattr(sub, "_selection_reasons", None)

        # ── The ingested mass-prior class, per selected event (GW-34/GW-37) ──
        # GW-34 routed the m1det Jacobian through mass.det_pair's gate in
        # build_pe_product only, so this writer kept multiplying it in blind and
        # stamping mass_prior_basis="uniform_detector_frame" as a literal -- the
        # 9 of 282 shipped rows whose prior was never parsed were exported as
        # verified uniform priors.  Same block, same classifier, same gate here.
        from .params.blocks.mass import (UNSTATED_MASS_PRIOR,
                                         classify_mass_prior)
        from .params.compose import block_prior_factor_pe
        from .params.context import PEContext
        from .params import get_space, DEFAULT_PARAMETER_SPACE
        mass_block = get_space(DEFAULT_PARAMETER_SPACE).mass_block
        raw_mass_kind = sub.meta.get("mass_prior_kind")

        def _mass_kind(e):
            """The parsed mass-prior class of selected event ``e``."""
            if raw_mass_kind is None:
                return UNSTATED_MASS_PRIOR
            v = raw_mass_kind[int(sel_rows[e])]
            v = v.decode() if isinstance(v, (bytes, bytearray)) else str(v)
            return v or UNSTATED_MASS_PRIOR

        unsupported_mass = [(str(sub.event_names[e]), _mass_kind(e))
                            for e in range(sub.n_events)
                            if classify_mass_prior(_mass_kind(e))
                            == "unsupported"]
        if unsupported_mass:
            listed = ", ".join(f"{n}: {k!r}" for n, k in unsupported_mass[:10])
            raise ValueError(
                f"{len(unsupported_mass)} selected event(s) were sampled under "
                f"a mass prior that is NOT uniform in the detector-frame "
                f"component masses, so the exported m1det Jacobian does not "
                f"describe them: {listed}"
                + ("" if len(unsupported_mass) <= 10
                   else f", ... (+{len(unsupported_mass) - 10} more)")
                + ". Exclude them or re-ingest; see gwcat.params.blocks.mass.")
        kept_mass_kind = []

        # ── Per-event chi_eff ceilings (GW-31/GW-37) ─────────────────────────
        # One scalar amax forced on every event is wrong the moment a store
        # mixes spin priors (a LowSpin analysis ingests at amax=0.05), and the
        # store has carried meta/spin_amax_1/2 since GW-04.  "auto" reads them.
        from .spin import check_amax_value, parse_amax_option
        forced_amax = parse_amax_option(amax, what="amax")
        amax_fallback = check_amax_value(amax_fallback, what="amax_fallback")

        def _event_amax(e):
            """``(amax_1, amax_2, source)`` for selected event ``e``."""
            if forced_amax is not None:
                return float(forced_amax), float(forced_amax), "caller"
            out, src = [], "analytic"
            for name in ("spin_amax_1", "spin_amax_2"):
                v = sub.meta.get(name)
                a = (None if v is None
                     else float(np.asarray(v, dtype=float)[int(sel_rows[e])]))
                if a is None or not np.isfinite(a):
                    a, src = float(amax_fallback), "fallback"
                out.append(a)
            return out[0], out[1], src

        kept_amax1, kept_amax2, kept_amax_src = [], [], []
        # WHERE each event's spin prior came from (the store's GW-40b
        # provenance), carried onto the v1 file under the 2.0 builder's names
        # and with its legacy fallback (review 2026-10-20).  The v1 file
        # labels a store-resolved ceiling "analytic" by design, so without
        # this it could not show that an event's ceiling was ASSUMED (an event
        # with no spin prior of its own, such as GW190425, gets 0.99).
        def _meta_strs(name):
            v = sub.meta.get(name)
            if v is None:
                return None
            return [x.decode() if isinstance(x, (bytes, bytearray)) else str(x)
                    for x in np.asarray(v)[sel_rows]]
        spin_kinds = _meta_strs("prior_source_kind_spin")
        if spin_kinds is None or not any(spin_kinds):
            legacy = _meta_strs("spin_prior_kind")
            spin_kinds = ["assumed_default" if k == "assumed_default"
                          else "release_reweighted" if k == "release_reweighted"
                          else "unrecorded"
                          for k in (legacy or [""] * sub.n_events)]
        spin_kinds = [k or "unrecorded" for k in spin_kinds]
        kept_spin_kind = []
        amax_fallback_events = []
        # The z_max truncation, recorded (review 2026-10-20) as the 2.0
        # builder records it: per kept event, the samples the cut removed, and
        # the events it removed entirely.  It used to leave no trace, so a
        # truncated v1 file paired with an untruncated selection.
        n_cut_by_z_max, z_max_dropped_events = [], []

        for e in range(sub.n_events):
            n = len(per["luminosity_distance"][e])
            if n == 0:
                continue

            # This event's own PE cosmology (or the single override).
            cosmo_e = _cosmo_for(e)

            dL_e = per["luminosity_distance"][e]
            m1_e = per["mass_1"][e]
            m2_e = per["mass_2"][e]

            # Per-sample z_max cut
            n_cut_e = 0
            if z_max is not None:
                z_e = z_of_dL(dL_e, cosmo_e)
                keep = z_e <= z_max
                n_cut_e = int(np.sum(~keep))
                if not keep.any():
                    z_max_dropped_events.append(str(sub.event_names[e]))
                    continue
                dL_e = dL_e[keep]
                m1_e = m1_e[keep]
                m2_e = m2_e[keep]
                idx_map = np.nonzero(keep)[0]
            else:
                idx_map = np.arange(n)

            n_kept = len(idx_map)
            rep = (n_kept < nsamp) if replace == "auto" else bool(replace)
            if n_kept < nsamp and not rep:
                warnings.warn(f"Event {sub.event_names[e]}: only {n_kept} samples "
                              f"after z_max cut, but replace=False and nsamp={nsamp}. "
                              f"Skipping.")
                continue
            idx_local = rng.choice(n_kept, size=nsamp, replace=rep)
            idx_orig = idx_map[idx_local]
            # How many DISTINCT posterior samples back this event's nsamp rows.
            # Bootstrapping an under-sampled event up to nsamp used to leave no
            # trace, and every downstream per-event MC ESS is then overestimated
            # by the duplication factor -- which is precisely the diagnostic
            # meant to flag the event as unusable.
            n_unique_per_event.append(int(np.unique(idx_orig).size))
            n_available_per_event.append(int(n_kept))
            # Every draw WITH replacement, not only an undersampled one: a
            # forced replace=True bootstraps an event that has enough samples
            # too, and its rows repeat just the same (review 2026-12-12; the
            # 2.0 builder's Low 64).
            if rep:
                upsampled_events.append(str(sub.event_names[e]))

            m1 = per["mass_1"][e][idx_orig]
            m2 = per["mass_2"][e][idx_orig]
            dL = per["luminosity_distance"][e][idx_orig]
            p_dL = per["p_dL_pe"][e][idx_orig]

            # Jacobian: uniform detector-frame component-mass prior.  COMPOSED
            # through mass.det_pair (GW-34/GW-37) rather than written out here,
            # so the block's gate on THIS event's ingested prior class is what
            # decides whether the m1det factor may be applied to it.  The value
            # is identical (`prior_pe_factor` returns m1det) for every event the
            # gate admits, so verified rows export bit-for-bit as before.
            mass_kind_e = _mass_kind(e)
            ctx_e = PEContext(event_name=str(sub.event_names[e]),
                              m1det=m1, m2det=m2, dL=dL, cosmology=cosmo_e,
                              mass_prior_kind=mass_kind_e)
            p_pe = block_prior_factor_pe(
                mass_block, {"m1det": m1, "m2det": m2, "q": m2 / m1},
                ctx_e) * p_dL

            # Redshift and source masses under THIS event's PE cosmology
            z = z_of_dL(dL, cosmo_e)

            cols["m1det"].append(m1)
            cols["m2det"].append(m2)
            cols["dL"].append(dL)
            cols["ra"].append(per["ra"][e][idx_orig])
            cols["dec"].append(per["dec"][e][idx_orig])
            cols["chieff"].append(per["chi_eff"][e][idx_orig])
            cols["p_pe"].append(p_pe)
            cols["redshift"].append(z)
            cols["m1src"].append(m1 / (1 + z))
            cols["m2src"].append(m2 / (1 + z))
            kept.append(sub.event_names[e])
            kept_mass_kind.append(mass_kind_e)
            n_cut_by_z_max.append(n_cut_e)
            a1_e, a2_e, asrc_e = _event_amax(e)
            kept_amax1.append(a1_e)
            kept_amax2.append(a2_e)
            kept_amax_src.append(asrc_e)
            kept_spin_kind.append(spin_kinds[e])
            if asrc_e == "fallback":
                amax_fallback_events.append(str(sub.event_names[e]))
            kept_H0.append(float(per_event_H0[e]))
            kept_Om0.append(float(per_event_Om0[e]))
            row = sel_rows[e]
            kept_ss_name.append(_ss_meta(row, "sample_set_name"))
            kept_ss_approx.append(_ss_meta(row, "approximant"))
            kept_ss_reason.append(
                str(reasons_arr[e]) if reasons_arr is not None
                and e < len(reasons_arr) else "")

        nobs = len(kept)
        if nobs == 0:
            # The 2.0 builder's guard (review 2026-10-20): a zero-event file
            # passes every length check (0 == 0 * nsamp) and validated, so an
            # empty selection -- a mistyped class, a FAR outage -- exported
            # "successfully".  Core refuses nobs = 0 anyway.
            raise ValueError(
                f"the export's cuts left 0 of {sub.n_events} selected "
                f"event(s), so there is no PE file to write. Effective "
                f"selection: {spec.to_json()}. Check the class, FAR and z_max "
                f"cuts, and whether the store's FARs were populated at ingest.")
        data = {k: np.concatenate(v) if v else np.array([])
                for k, v in cols.items()}

        # Whether the events actually written span more than one cosmology.
        kept_H0_arr = np.asarray(kept_H0, dtype=float)
        kept_Om0_arr = np.asarray(kept_Om0, dtype=float)
        cosmology_per_event_varies = bool(
            nobs > 1 and (np.ptp(kept_H0_arr) > 0 or np.ptp(kept_Om0_arr) > 0))
        # The scalar PE cosmology (review 2026-12-12; the 2.0 builder's Medium
        # 7): the first EXPORTED event's, not the first selected one's, which
        # describes no event in the file when that event was not exported (no
        # rows, all above z_max, too few samples with replace=False).
        if cosmology is None:
            pe_H0, pe_Om0 = float(kept_H0_arr[0]), float(kept_Om0_arr[0])

        # Apply the 1-D chi_eff prior to p_pe (Mode A default: "include").
        # In "exclude" mode the exported p_pe carries no chi_eff prior factor
        # and darksirens must apply it downstream.
        # Everything is in support unless the chi_eff prior says otherwise, which
        # only the "include" branch evaluates (GW-03).
        in_support_v1 = np.ones(np.shape(data["p_pe"]), dtype=bool)
        if spin_prior_mode == "include" and data["chieff"].size > 0:
            from .spin import chi_eff_prior_logprob_in_support
            # Per EVENT, at that event's own ceiling (GW-31/GW-37).  One scalar
            # for the whole file cannot describe a store that mixes spin priors,
            # and the marginal depends on the ceiling in a chi_eff-dependent way.
            logp_parts, sup_parts = [], []
            for i in range(nobs):
                sl = slice(i * nsamp, (i + 1) * nsamp)
                lp, sp = chi_eff_prior_logprob_in_support(
                    data["chieff"][sl], data["m1src"][sl], data["m2src"][sl],
                    amax=kept_amax1[i], amax_2=kept_amax2[i])
                logp_parts.append(np.asarray(lp, dtype=float))
                sup_parts.append(np.asarray(sp, dtype=bool))
            logp_chi = np.concatenate(logp_parts)
            # No -50 floor (GW-03): out of support is zero density, not 2e-22
            # in a denominator.  The v1 exporter keeps the zeros (the GW-01
            # positivity check below exempts them) and reports the count.
            # The predicate is the prior's OWN support(), not isfinite(logprob):
            # past the ceiling the 1-D grid clamp returns a finite ~1e-12
            # density, so the finiteness test admitted excluded samples with a
            # p_pe ~1e12 too small -- an inverse weight ~1e12 too LARGE (GW-31).
            in_support_v1 = np.concatenate(sup_parts) & np.isfinite(logp_chi)
            with np.errstate(over="ignore"):
                data["p_pe"] = data["p_pe"] * np.where(
                    in_support_v1, np.exp(logp_chi), 0.0)

        # ── The out-of-support gate (review 2026-10-20) ─────────────────────
        # The 2.0 builder's gate, under its names.  This writer used to warn
        # and write the zeros for ANY fraction of out-of-support samples, with
        # no record, and its validator then failed the file and blamed the
        # distance prior: `--amax 0.3` wrote 19% zero-weight samples that the
        # consumer masks, truncating the posterior.
        n_out_v1 = int(np.sum(~in_support_v1))
        frac_out_v1 = (n_out_v1 / in_support_v1.size
                       if in_support_v1.size else 0.0)
        n_out_per_event_v1 = (
            (~in_support_v1.reshape(nobs, nsamp)).sum(axis=1).astype(np.int64)
            if nobs and nsamp and in_support_v1.size == nobs * nsamp
            else np.zeros(nobs, dtype=np.int64))
        if (n_out_v1 and frac_out_v1 > max_out_of_support_frac
                and not allow_out_of_support):
            from .export.pe_builder import OutOfSupportError
            hit = np.nonzero(n_out_per_event_v1)[0]
            listed = ", ".join(f"{kept[i]}: {int(n_out_per_event_v1[i])}/{nsamp}"
                               for i in hit[:10])
            more = "" if hit.size <= 10 else f", ... (+{hit.size - 10} more)"
            raise OutOfSupportError(
                f"to_darksirens: {n_out_v1} of {in_support_v1.size} samples "
                f"({100 * frac_out_v1:.3f}%) fall outside the chi_eff prior's "
                f"support (per-event amax_1 in [{min(kept_amax1):g}, "
                f"{max(kept_amax1):g}]), above max_out_of_support_frac="
                f"{max_out_of_support_frac:g}. Affected event(s) [{hit.size} "
                f"of {nobs}]: {listed}{more}. Their p_pe would be exactly zero "
                f"-- the prior assigns them no density -- which means the "
                f"ceiling does not cover the samples; the consumer would mask "
                f"them, truncating the posterior. Use the events' own ceilings "
                f"(amax='auto'), or pass allow_out_of_support=True to export "
                f"anyway (recorded).")
        if n_out_v1:
            warnings.warn(
                f"to_darksirens: exporting with {n_out_v1} of "
                f"{in_support_v1.size} samples ({100 * frac_out_v1:.3f}%) "
                f"outside the chi_eff prior's support (allow_out_of_support="
                f"{bool(allow_out_of_support)}); their p_pe is exactly zero, "
                f"which the consumer masks while still counting them in n for "
                f"the per-event MC variance. Recorded as "
                f"n_samples_out_of_support.")

        # ── Mass-prior basis, from the rows written (GW-34/GW-37) ───────────
        mass_kinds = [str(k) for k in kept_mass_kind]
        uniq_mass_kinds = sorted(set(mass_kinds))
        mass_prior_basis = (uniq_mass_kinds[0] if len(uniq_mass_kinds) == 1
                            else ("mixed" if uniq_mass_kinds
                                  else UNSTATED_MASS_PRIOR))
        mass_unverified = [str(n) for n, k in zip(kept, mass_kinds)
                           if classify_mass_prior(k) != "verified"]
        mass_prior_verified = bool(mass_kinds) and not mass_unverified
        if mass_unverified:
            warnings.warn(
                f"{len(mass_unverified)} of {nobs} exported event(s) carry no "
                f"VERIFIED uniform detector-frame mass prior (classes "
                f"{uniq_mass_kinds}), so the m1det Jacobian is assumed for them "
                f"rather than parsed from the release: "
                f"{mass_unverified[:10]}"
                + ("" if len(mass_unverified) <= 10
                   else f", ... (+{len(mass_unverified) - 10} more)")
                + f". The file records mass_prior_basis={mass_prior_basis!r} "
                  f"and mass_prior_verified=False; it is NOT stamped as a "
                  f"verified uniform prior.")
        if amax_fallback_events:
            warnings.warn(
                f"{len(amax_fallback_events)} exported event(s) have no stored "
                f"spin amax (meta/spin_amax_1/2 NaN); the chi_eff prior used "
                f"amax_fallback={amax_fallback} for them, recorded in "
                f"chi_eff_amax_source_per_event: {amax_fallback_events[:10]}")
        spin_assumed_events = [str(n) for n, k in zip(kept, kept_spin_kind)
                               if k == "assumed_default"]
        if spin_assumed_events and forced_amax is None:
            warnings.warn(
                f"{len(spin_assumed_events)} exported event(s) carry no spin "
                f"prior of their own; the store ASSUMED one at ingest, so the "
                f"chi_eff prior was evaluated at an assumed ceiling, not a "
                f"released one: {spin_assumed_events[:10]}. Recorded in "
                f"spin_prior_assumed_events.")

        # ── Exported-weight support contract (GW-01) ────────────────────────
        from .schema import check_p_pe_positive
        check_p_pe_positive(
            data["p_pe"], event_names=kept, nsamp=nsamp,
            allow_zero=allow_zero_p_pe, expected_zero=~in_support_v1,
            context="gwcat-1.0 export (to_darksirens)",
            remedy=("A zero p_pe comes from a store whose p_dL_pe was truncated "
                    "at the recorded distance-prior bounds; re-ingest the store "
                    "so the distance prior is evaluated over the full sample "
                    "range, or pass allow_zero_p_pe=True to write it anyway."))

        # Rectangularity.  A raise, not an assert: `python -O` strips asserts,
        # and this one guards the invariant every consumer reshapes on.
        expected = nobs * nsamp
        if data["m1det"].size != expected:
            raise RuntimeError(
                f"internal error: assembled {data['m1det'].size} rows but "
                f"nobs*nsamp = {nobs}*{nsamp} = {expected}. The export would "
                f"not be reshapeable by any consumer; refusing to write it.")

        if upsampled_events:
            warnings.warn(
                f"{len(upsampled_events)} event(s) were bootstrapped WITH "
                f"replacement (fewer than nsamp={nsamp} samples, or "
                f"replace=True), so their rows repeat: {upsampled_events[:5]}"
                + (" ..." if len(upsampled_events) > 5 else "")
                + ". Any per-event effective-sample-size computed from these "
                  "rows is overestimated by the duplication factor -- read "
                  "n_unique_samples_per_event, which records how many distinct "
                  "posterior samples actually back each event.")

        if z_max is not None and (any(n_cut_by_z_max) or z_max_dropped_events):
            warnings.warn(
                f"z_max={z_max} dropped {sum(n_cut_by_z_max)} posterior "
                f"sample(s) across {sum(1 for n in n_cut_by_z_max if n)} of "
                f"{nobs} exported event(s)"
                + (f", and removed {len(z_max_dropped_events)} event(s) whose "
                   f"every sample lies above it: {z_max_dropped_events[:10]}"
                   if z_max_dropped_events else "")
                + ". The paired selection must be truncated at the SAME z_max "
                  "or mu integrates over redshifts the events do not cover; a "
                  "gwcat-selection-1.0 file cannot state one, so validate_export "
                  "refuses this file against it. Recorded as z_max, "
                  "n_samples_cut_by_z_max and events_dropped_by_z_max.")

        with h5py.File(out_path, "w") as f:
            # --- Attributes darksirens reads ---
            f.attrs["nsamp"] = int(nsamp)
            f.attrs["nobs"] = int(nobs)
            # From the store (GW mock-data provenance), not a constant: a mock
            # campaign written through gwcat's store writer is not real data.
            f.attrs["mock_data"] = bool(getattr(sub, "mock_data", False))
            # --- Provenance (gwcat-specific) ---
            f.attrs["format_version"] = "gwcat-1.0"

            # Which gwcat wrote this file (DS-10 provenance; also on the v2
            # writers).  Commit, not version: an editable install moves per
            # commit while the version string stands still.
            from .validation_summary import gwcat_commit, package_version as _pkg_version
            f.attrs["writer_commit"] = gwcat_commit()
            f.attrs["writer_version"] = _pkg_version()
            # From the rows the file actually holds, never as a literal
            # (GW-34/GW-37): "uniform_detector_frame" is a claim only a file
            # whose every row carries that parsed class may make.
            f.attrs["mass_prior_basis"] = mass_prior_basis
            f.attrs["mass_prior_verified"] = bool(mass_prior_verified)
            f.attrs["mass_prior_kind_per_event"] = np.array(
                mass_kinds, dtype=h5py.string_dtype())
            f.attrs["mass_prior_unverified_events"] = np.array(
                mass_unverified, dtype=h5py.string_dtype())
            # ── Spin-prior contract provenance (PR 3) ──────────────────────
            chi_eff_included = (spin_prior_mode == "include")
            f.attrs["spin_prior_mode"] = spin_prior_mode
            f.attrs["chi_eff_prior_applied_to_p_pe"] = bool(chi_eff_included)
            if chi_eff_included:
                # WHICH chi_eff density (GW-40i): exact unless scoped to the
                # legacy grid (--legacy-grid-priors).
                from .spin import (CHI_EFF_PRIOR_METHODS,
                                   current_chi_eff_prior_impl)
                _chi_impl = current_chi_eff_prior_impl()
                f.attrs["chi_eff_prior_impl"] = _chi_impl
                f.attrs["chi_eff_prior_method"] = CHI_EFF_PRIOR_METHODS[
                    _chi_impl]
            f.attrs["mass_jacobian_applied"] = True
            # The distance prior p_dL_pe is a FACTOR of p_pe, not removed.
            f.attrs["distance_prior_removed"] = False
            # ── Cosmology contract provenance (PR 4) ───────────────────────
            # cosmology_mode: "per-event" (each event's own stored PE cosmology)
            #                 or "override" (one user cosmology applied to all).
            f.attrs["cosmology_mode"] = cosmology_mode
            f.attrs["cosmology_override_used"] = bool(cosmology is not None)
            # Source-frame masses / redshift were computed under the cosmology
            # recorded here (per-event array below, or the override scalars).
            f.attrs["source_frame_under_recorded_cosmology"] = True
            f.attrs["cosmology_per_event_varies"] = bool(
                cosmology_per_event_varies)
            # Per-event cosmology actually used, aligned with event_names.
            f.attrs["cosmology_H0_per_event"] = kept_H0_arr
            f.attrs["cosmology_Om0_per_event"] = kept_Om0_arr
            # Legacy flag, kept for backward compat; consistent with the mode.
            f.attrs["chi_eff_in_p_pe"] = bool(chi_eff_included)
            # The ceilings the chi_eff prior was ACTUALLY evaluated at, per
            # event (GW-31/GW-37).  The scalar stays for backward compatibility
            # when every kept event agreed, and is NaN otherwise rather than
            # letting one event's ceiling stand for the file's.
            _a1 = np.asarray(kept_amax1, dtype=float)
            _a2 = np.asarray(kept_amax2, dtype=float)
            # One scalar names ONE ceiling for BOTH spins (review 2026-10-20):
            # in "exclude" mode the consumer evaluates the chi_eff prior at
            # this value for both components, so writing amax_1 when amax_2
            # differs (a (0.99, 0.05) event evaluated at (0.99, 0.99)) was a
            # silently wrong prior.  NaN unless every event has the same
            # ceiling on both spins.
            _uniform_amax = (_a1.size > 0 and np.ptp(_a1) == 0
                             and np.ptp(_a2) == 0
                             and float(_a1[0]) == float(_a2[0]))
            f.attrs["chi_eff_amax"] = (float(_a1[0]) if _uniform_amax
                                       else float("nan"))
            if not chi_eff_included and not _uniform_amax and _a1.size:
                warnings.warn(
                    f"spin_prior_mode='exclude': the exported events do not "
                    f"share one spin ceiling on both spins (amax_1 in "
                    f"[{_a1.min():g}, {_a1.max():g}], amax_2 in "
                    f"[{_a2.min():g}, {_a2.max():g}]), so chi_eff_amax is NaN. "
                    f"A consumer that applies the chi_eff prior from that one "
                    f"scalar cannot evaluate it for this file; it must read "
                    f"chi_eff_amax_1_per_event / chi_eff_amax_2_per_event, or "
                    f"export with spin_prior_mode='include'.")
            f.attrs["chi_eff_amax_1_per_event"] = _a1
            f.attrs["chi_eff_amax_2_per_event"] = _a2
            f.attrs["chi_eff_amax_source_per_event"] = np.array(
                kept_amax_src, dtype=h5py.string_dtype())
            f.attrs["chi_eff_amax_mode"] = ("fixed" if forced_amax is not None
                                            else "per_event")
            f.attrs["spin_amax_fallback"] = float(amax_fallback)
            f.attrs["spin_amax_fallback_events"] = np.array(
                amax_fallback_events, dtype=h5py.string_dtype())
            f.attrs["prior_source_kind_spin_per_event"] = np.array(
                kept_spin_kind, dtype=h5py.string_dtype())
            f.attrs["spin_prior_assumed_events"] = np.array(
                spin_assumed_events, dtype=h5py.string_dtype())
            # Spin-support accounting (review 2026-10-20), under the 2.0
            # builder's names; the v1 validator reads it to tell recorded
            # spin-support zeros from a truncated distance prior.
            f.attrs["n_samples_out_of_support"] = int(n_out_v1)
            f.attrs["frac_samples_out_of_support"] = float(frac_out_v1)
            f.attrs["n_out_of_support_per_event"] = n_out_per_event_v1
            f.attrs["max_out_of_support_frac"] = float(max_out_of_support_frac)
            f.attrs["out_of_support_allowed"] = bool(allow_out_of_support)
            # Scalar PE cosmology: the override, or the first kept event's
            # cosmology in per-event mode (authoritative record is the
            # per-event array above when cosmology_per_event_varies=True).
            f.attrs["pe_cosmology_H0"] = pe_H0
            f.attrs["pe_cosmology_Om0"] = pe_Om0
            # --- Effective event selection (PR 2, GW-12, GW-33) ---
            # From the EFFECTIVE spec of the exported view, never from this
            # call's arguments: the rows are the intersection of every select()
            # that produced `sub`, so the provenance has to be too. Includes the
            # composed source_class_filter, every numeric cut (NaN = no cut on
            # that statistic), the name-filter digest, the FAR policy, and
            # CUT_ESTIMATOR_ATTR -- WHICH masses the class threshold was applied
            # to (GW-12): the store's source_class column is classify_by_mass()
            # of the POSTERIOR MEDIAN source-frame masses, while the paired
            # selection file cuts its injections on injected truth. Recording it
            # is what lets the paired-file validator refuse that combination
            # instead of shipping a beta that describes a cut nobody applied.
            for _k, _v in spec.to_attrs().items():
                f.attrs[_k] = _v
            # WHICH events this file holds, independent of how they were
            # spelled: a sorted, de-duplicated digest of the written names.
            from .export.contract import event_list_digest
            f.attrs["event_list_digest"] = event_list_digest(kept)
            # --- Waveform / sample-set provenance (PR 6) ---
            # homogeneous_sample_sets describes the SELECTED VIEW: False iff it
            # holds more than one sample set of one event (only possible under
            # waveform_policy="all").  A multi-waveform export is thus never
            # advertised as homogeneous, even if a duplicate row was later
            # skipped by z_max/undersampling and the written file happens to be
            # one-row-per-event.
            # The view's EFFECTIVE policy (review 2026-10-20), as the spec
            # attrs above already state it -- not this call's keyword, which
            # is None (no policy requested) for an export of an
            # already-resolved view.
            f.attrs["waveform_policy"] = str(sub._waveform_policy)
            f.attrs["approximant"] = ("" if sub._waveform_approximant is None
                                      else str(sub._waveform_approximant))
            # Derived from the policy resolution, not re-inferred from name
            # uniqueness: `kept` holds store ROW indices, so two sample sets of
            # one event are two distinct rows and the old test called that
            # homogeneous. Under waveform_policy="all" the same physical event
            # is written N times and the hierarchical likelihood counts each as
            # an independent detection, which is exactly what this flag exists
            # to warn about.
            f.attrs["homogeneous_sample_sets"] = bool(
                getattr(sub, "_homogeneous_sample_sets", True))
            # Resampling provenance (GW-13).
            f.attrs["n_unique_samples_per_event"] = np.asarray(
                n_unique_per_event, dtype=np.int64)
            f.attrs["resampled_with_replacement"] = bool(upsampled_events)
            f.attrs["n_events_resampled_with_replacement"] = int(
                len(upsampled_events))
            if upsampled_events:
                # Only when an event was bootstrapped (the case it corrects);
                # the 2.0 builder does not write it yet.
                f.attrs["n_samples_available_per_event"] = np.asarray(
                    n_available_per_event, dtype=np.int64)
            # The per-sample redshift truncation (review 2026-10-20), under the
            # 2.0 builder's names: NaN = no truncation.
            f.attrs["z_max"] = (float("nan") if z_max is None
                                else float(z_max))
            f.attrs["n_samples_cut_by_z_max"] = np.asarray(
                n_cut_by_z_max, dtype=np.int64)
            if z_max is not None:
                # Only under a truncation: the 2.0 builder does not write this
                # attr yet, and the v2 file must stay a superset of the v1 one.
                f.attrs["events_dropped_by_z_max"] = np.array(
                    z_max_dropped_events, dtype=h5py.string_dtype())
            f.attrs.create("sample_set_name_per_event",
                           np.array([str(x) for x in kept_ss_name],
                                    dtype=h5py.string_dtype()))
            f.attrs.create("sample_set_approximant_per_event",
                           np.array([str(x) for x in kept_ss_approx],
                                    dtype=h5py.string_dtype()))
            f.attrs.create("sample_set_selection_reason",
                           np.array([str(x) for x in kept_ss_reason],
                                    dtype=h5py.string_dtype()))
            f.attrs.create("event_names",
                           np.array([str(k) for k in kept],
                                    dtype=h5py.string_dtype()))
            # The event-map provenance, as the 2.0 builder writes it -- only
            # when a map chose the sample sets, so other v1 files are
            # unchanged.
            if getattr(sub, "_sample_set_map_report", None) is not None:
                from .export.pe_builder import _sample_set_map_attrs
                for _k, _v in _sample_set_map_attrs(
                        sub._sample_set_map_report, kept).items():
                    f.attrs[_k] = _v
            # --- Datasets ---
            for k in ["ra", "dec", "m1det", "m2det", "chieff", "dL", "p_pe",
                       "redshift", "m1src", "m2src"]:
                f.create_dataset(k, data=data[k], compression="gzip",
                                 shuffle=False)

        if write_summary:
            # Generic diagnostics over the post-select() population (`sub`,
            # i.e. events considered for export after metadata + waveform-policy
            # cuts) via the same honest counting logic `gwcat inspect` and
            # ingest's write_summary use, overlaid with export-specific
            # provenance already computed above. `n_events_exported`/`nobs` can
            # be slightly smaller than `n_events_considered` when the per-event
            # z_max cut or replace=False drops an event entirely inside the
            # sampling loop above.
            from .validation_summary import summarize_catalog, write_validation_summary
            summary = summarize_catalog(sub)
            summary.update({
                "kind": "darksirens_export",
                "output_path": str(out_path),
                "n_events_considered": int(sub.n_events),
                "n_events_exported": int(nobs),
                "n_events_skipped_after_selection": int(sub.n_events - nobs),
                "event_names_exported": [str(k) for k in kept],
                "nsamp_per_event": int(nsamp),
                "z_max": None if z_max is None else float(z_max),
                "events_dropped_by_z_max": list(z_max_dropped_events),
                # The EFFECTIVE selection (GW-33), the same record the file's
                # attrs carry.
                "selection_spec": spec.to_dict(),
                "selection_spec_digest": spec.digest(),
                "event_list_digest": event_list_digest(kept),
                "source_class_filter": spec.source_class_filter or None,
                CUT_ESTIMATOR_ATTR: spec.cut_estimator,
                "event_list_filter": spec.event_list_filter or None,
                "far_policy": spec.far_policy,
                "allow_missing_far": bool(spec.allow_missing_far),
                "require_far": bool(spec.require_far),
                "n_events_missing_far": int(spec.n_missing_far),
                "spin_prior_mode": spin_prior_mode,
                "chi_eff_prior_applied_to_p_pe": bool(chi_eff_included),
                "cosmology_mode": cosmology_mode,
                "cosmology_override_used": bool(cosmology is not None),
                "cosmology_per_event_varies": bool(cosmology_per_event_varies),
                "waveform_policy": str(sub._waveform_policy),
                "approximant": (None if sub._waveform_approximant is None
                                else str(sub._waveform_approximant)),
                # The SAME policy-derived value the HDF5 attr carries (GW-37),
                # not a re-inference from name uniqueness: the two disagreed
                # whenever a duplicate row was later dropped by z_max or by
                # undersampling, and the sidecar exists to spare the reader
                # from opening the file -- so it must not contradict it.
                "homogeneous_sample_sets": bool(
                    getattr(sub, "_homogeneous_sample_sets", True)),
            })
            if summary_context:
                summary.update(summary_context)
            write_validation_summary(out_path, summary)

        if cosmology_mode == "per-event" and cosmology_per_event_varies:
            cosmo_desc = "cosmology=per-event (varies across events)"
        else:
            cosmo_desc = f"H0={pe_H0}, Om0={pe_Om0} ({cosmology_mode})"
        print(f"Wrote {out_path}: nobs={nobs}, nsamp={nsamp}, "
              f"{cosmo_desc}, compact_type={compact_type}")
        return out_path

    def _to_darksirens_format(self, *args, **kwargs):
        """Deprecated alias for :meth:`to_darksirens`.

        Kept for backward compatibility with existing scripts/notebooks.
        Will be removed in a future release; migrate to ``to_darksirens``.
        """
        warnings.warn(
            "GWCatalog._to_darksirens_format is deprecated and will be "
            "removed in a future release; use GWCatalog.to_darksirens "
            "instead (identical signature and behavior).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.to_darksirens(*args, **kwargs)

    # ---- versioned export (PR 3): build a product, look up a writer ----------
    def export(self, out_path, format="gwcat2", spin_basis=None,
               write_summary=False, summary_context=None, **builder_kwargs):
        """Export via the versioned :mod:`gwcat.export` pipeline.

        Thin dispatch: build a PE :class:`~gwcat.export.product.ExportProduct`
        (which owns ALL the physics -- selection, cosmology, resampling, the
        mass Jacobian and spin prior), look up the ``(format, "pe")`` writer,
        and serialize.  For ``format="gwcat2", spin_basis="chieff"`` the arrays
        are byte-identical to :meth:`to_darksirens` with the same kwargs; the
        file carries ``format_version="gwcat-pe-2.0"``.  Unlike
        :meth:`to_darksirens`, the mass Jacobian is applied in the builder, not
        here -- this method never touches sample arrays.

        ``spin_basis=None`` means :data:`gwcat.params.DEFAULT_PARAMETER_SPACE`
        (``component``), the same value the CLI uses, so a no-argument PE export
        and a no-argument selection export pair.  It used to default to
        ``chieff`` here while the selection side defaulted to ``component``, so
        the no-argument Python pair failed the cross-file basis check by
        construction -- the same defect as the CLI's, one layer down.  Pass
        ``spin_basis="chieff"`` for the legacy behaviour; :meth:`to_darksirens`
        (frozen v1) is unaffected either way.

        ``**builder_kwargs`` are forwarded to
        :func:`gwcat.export.build_pe_product` (``nsamp``, ``seed``, ``far_max``,
        ``pastro_min``, ``z_max``, ``replace``, ``cosmology``, ``amax``,
        ``allowed_names``, ``source_class``, ``event_list``, ``far`` policy
        flags, ``waveform_policy``, ``approximant``).
        """
        from .export import build_pe_product, get_exporter
        from .params import DEFAULT_PARAMETER_SPACE
        if spin_basis is None:
            spin_basis = DEFAULT_PARAMETER_SPACE
        product = build_pe_product(self, spin_basis=spin_basis,
                                   **builder_kwargs)
        writer = get_exporter(format, "pe")
        return writer(product, out_path, write_summary=write_summary,
                      summary_context=summary_context)

    # ---- diagnostics ---------------------------------------------------------
    @property
    def nsamp_per_event(self):
        """Number of posterior samples per event (array)."""
        return np.diff(self.offsets)[self._sel]

    def summary(self):
        """Print a compact event table for the current selection.

        Columns: name, catalog, analysis, nsamp, m1_src_med, m2_src_med,
        dL_med (from stored medians), compact_type, FAR, p_astro.
        """
        hdr = (f"{'name':<22} {'cat':<10} {'analysis':<22} {'nsamp':>6} "
               f"{'m1s':>6} {'m2s':>6} {'type':<5} "
               f"{'FAR':>10} {'p_astro':>7}")
        print(hdr)
        print("-" * len(hdr))
        ns = self.nsamp_per_event
        pastro_col = self._pastro_column()
        for j, i in enumerate(self._sel):
            name = self.names[i]
            cat = self.meta["catalog"][i] if "catalog" in self.meta else "?"
            ana = self.meta["analysis_used"][i] if "analysis_used" in self.meta else "?"
            m1 = self.meta["m1_src_med"][i] if "m1_src_med" in self.meta else np.nan
            m2 = self.meta["m2_src_med"][i] if "m2_src_med" in self.meta else np.nan
            ct = self.meta["compact_type"][i] if "compact_type" in self.meta else "?"
            far = self.meta["far"][i] if "far" in self.meta else np.nan
            pa = pastro_col[i]

            far_s = f"{far:.2e}" if np.isfinite(far) else "NaN"
            pa_s = f"{pa:.3f}" if np.isfinite(pa) else "NaN"
            m1_s = f"{m1:.1f}" if np.isfinite(m1) else "?"
            m2_s = f"{m2:.1f}" if np.isfinite(m2) else "?"

            print(f"{name:<22} {str(cat):<10} {str(ana):<22} {ns[j]:>6} "
                  f"{m1_s:>6} {m2_s:>6} {str(ct):<5} "
                  f"{far_s:>10} {pa_s:>7}")
        print(f"\n{self.n_events} events, "
              f"{int(ns.sum())} total samples")


#: Datasets the ``gwcat-1.0`` PE schema MANDATES -- exactly what
#: :meth:`GWCatalog.to_darksirens` writes and what darksirens' loader reads.
#: Their presence is checked, not assumed: the loop below used to say
#: ``if ds in f`` and skip the check when the dataset was absent, so a file
#: missing p_pe / the masses / the sky produced no failure at all.
V1_PE_REQUIRED = ("ra", "dec", "m1det", "m2det", "chieff", "dL", "p_pe",
                  "redshift", "m1src", "m2src")

def _recorded_point_estimate_cuts(attrs) -> list:
    """The point-estimate cuts a PE file records (see
    :attr:`SelectionSpec.point_estimate_cuts`), from its
    ``point_estimate_cuts`` attr or, for a file written before that attr, from
    the ``selection_spec`` JSON it carries.  ``[]`` when there are none."""
    raw = attrs.get(POINT_ESTIMATE_CUTS_ATTR)
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode()
    cuts = [c for c in str(raw or "").split(",") if c.strip()]
    spec_raw = attrs.get("selection_spec")
    if isinstance(spec_raw, (bytes, bytearray)):
        spec_raw = spec_raw.decode()
    try:
        spec = json.loads(spec_raw) if spec_raw else {}
    except (TypeError, ValueError):
        spec = {}
    for k in ("m1_src_range", "m2_src_range", "sky_area_max"):
        if isinstance(spec, dict) and spec.get(k) is not None \
                and k not in cuts:
            cuts.append(k)
    return cuts


#: Datasets the ``gwcat-selection-1.0`` schema MANDATES (what
#: ``SelectionSet``/``CombinedSelectionSet.to_darksirens`` write).
V1_SELECTION_REQUIRED = ("m1det", "m2det", "dL", "chieff", "ra", "dec",
                         "m1src", "m2src", "redshift", "pdraw")


def validate_export(gw_path: str, selection_path: str = None, strict: bool = False):
    """Check a darksirens PE export (and optionally a selection export) for
    internal consistency.

    This is the FROZEN v1 validator, and it validates the ``gwcat-1.0`` /
    ``gwcat-selection-1.0`` contract only.  The public entry point is
    :func:`gwcat.validate_export` (i.e.
    :func:`gwcat.export.validate.validate_export_any`), which dispatches on
    each file's ``format_version`` and sends v2 files to
    :func:`gwcat.export.validate_export_v2`.

    Checks:
      * every dataset the gwcat-1.0 schema mandates is PRESENT
        (:data:`V1_PE_REQUIRED`, :data:`V1_SELECTION_REQUIRED`) -- an absent
        one is a failed check, not a skipped one
      * array lengths == nobs * nsamp
      * p_pe finite and STRICTLY positive -- an exact zero is a hard failure
        (GW-01), not a documented "distance-prior tail"
      * source masses <= detector masses
      * redshift non-negative
      * format_version present and a v1 one
      * if selection_path: cosmology consistent, pdraw finite/positive,
        ndraw > n_detected, chi_eff_swap_applied flag present

    Cross-validation (PR 9).  When ``selection_path`` is given, the PE export and
    the selection export are checked for *contract* agreement and any mismatch
    raises ``ValueError`` with a specific message (independent of ``strict`` --
    a contract mismatch is always a hard error, since the whole point is to stop
    a file that looks valid while carrying the wrong prior/cosmology/source
    class):

      (a) spin-prior contract: ``spin_prior_mode`` must match and the
          ``chi_eff_prior_applied_to_p_pe`` / ``chi_eff_prior_applied_to_pdraw``
          flags must agree (else the chi_eff prior is double-counted / omitted);
      (b) cosmology: the selection cosmology must match the PE cosmology.  When
          the PE export carries per-event cosmologies
          (``cosmology_per_event_varies=True``, PR 4), every per-event value is
          compared against the single selection cosmology rather than the legacy
          scalar;
      (c) source-class compatibility: the PE ``source_class_filter`` and the
          selection ``source_class_filter`` must resolve to the same canonical
          class set (the injections must cover the same source class(es) as the
          PE events), and their ``source_class_cut_estimator`` must agree when
          both sides really do carry a class filter -- a median-based event cut
          paired with a truth-based injection cut is the same threshold on a
          different quantity, and biases beta at the class boundary (GW-12).

    Returns a dict of {check_name: passed_bool}.  If strict=True, raises on
    the first internal-consistency failure; the cross-validation contract
    checks above always raise on mismatch.
    """
    results = {}

    def _check(name, cond, msg=""):
        results[name] = bool(cond)
        if not cond and strict:
            raise AssertionError(f"validate_export FAILED: {name}. {msg}")
        if not cond:
            print(f"  FAIL: {name}  {msg}")
        return cond

    # --- PE file ---
    print(f"Validating PE export: {gw_path}")
    with h5py.File(gw_path, "r") as f:
        nobs = int(f.attrs.get("nobs", 0))
        nsamp = int(f.attrs.get("nsamp", 0))
        expected = nobs * nsamp

        pe_version = f.attrs.get("format_version")
        pe_version = (pe_version.decode()
                      if isinstance(pe_version, (bytes, bytearray))
                      else pe_version)
        _check("pe_format_version", pe_version == "gwcat-1.0",
               f"format_version={pe_version!r} is not 'gwcat-1.0'; this is the "
               f"frozen v1 validator. Call gwcat.validate_export, which "
               f"dispatches on format_version.")
        _check("pe_mock_data_attr", "mock_data" in f.attrs)
        _check("pe_cosmology_H0", "pe_cosmology_H0" in f.attrs)

        # Presence FIRST: a mandated dataset that is absent is a failure, not a
        # check that quietly does not run.
        for ds in V1_PE_REQUIRED:
            _check(f"pe_has_{ds}", ds in f,
                   f"dataset {ds!r} missing; the gwcat-1.0 PE schema mandates "
                   f"{list(V1_PE_REQUIRED)}")

        for ds in V1_PE_REQUIRED:
            if ds in f:
                _check(f"pe_{ds}_length", f[ds].shape[0] == expected,
                       f"{f[ds].shape[0]} != {expected}")

        if "p_pe" in f:
            p = np.array(f["p_pe"])
            if p.size > 0:
                _check("pe_p_pe_finite", np.all(np.isfinite(p)))
                # Strictly positive (GW-01).  An exact zero was previously
                # tolerated as a "distance-prior tail", but that state only ever
                # came from the truncated distance prior, and darksirens turns a
                # zero weight into a -inf log-weight that still counts in n.
                n_zero = int(np.sum(p == 0))
                n_neg = int(np.sum(p < 0))
                # Zeros the writer RECORDED as spin-support zeros (written on
                # purpose under allow_out_of_support) are not the distance-
                # prior failure this check exists for, and blaming the distance
                # prior for them sent the user to re-ingest a correct store
                # (review 2026-10-20).  They are counted against the record;
                # any zero beyond it still fails.
                n_oos = 0
                if bool(f.attrs.get("out_of_support_allowed", False)):
                    try:
                        n_oos = int(f.attrs.get("n_samples_out_of_support", 0))
                    except (TypeError, ValueError):
                        n_oos = 0
                n_unexplained = max(n_zero - n_oos, 0)
                if n_oos and n_zero >= n_oos:
                    cause = (f"{n_oos} of the zeros are recorded spin-support "
                             f"zeros (n_samples_out_of_support, written under "
                             f"allow_out_of_support=True); the other "
                             f"{n_unexplained} are not, and a zero at an "
                             f"in-support sample means the store's p_dL_pe was "
                             f"truncated at the recorded distance-prior bounds "
                             f"-- re-ingest so the distance prior is evaluated "
                             f"over the full sample range.")
                elif n_oos:
                    cause = (f"the file records {n_oos} spin-support zeros but "
                             f"holds only {n_zero}; the record does not "
                             f"describe the data.")
                else:
                    cause = ("A zero p_pe means the store's p_dL_pe was "
                             "truncated at the recorded distance-prior bounds "
                             "-- re-ingest so the distance prior is evaluated "
                             "over the full sample range -- or the samples lie "
                             "outside the spin prior's support (a forced amax "
                             "below them), which the writer refuses unless "
                             "allow_out_of_support=True.")
                _check("pe_p_pe_positive",
                       n_unexplained == 0 and n_neg == 0 and n_zero >= n_oos,
                       f"{n_zero} zero ({100 * n_zero / p.size:.2f}%) and "
                       f"{n_neg} negative of {p.size} samples; "
                       f"min={np.nanmin(p):.3e}. " + cause)
                # Check no event is entirely zero-weight.  A ragged file is the
                # exact condition this function exists to report, so record it
                # as a failed check -- reshape would raise and take the whole
                # report down with it, on the one file that most needs a report.
                rect = (nobs > 0 and nsamp > 0 and p.size == nobs * nsamp)
                _check("pe_rectangular", rect,
                       f"p_pe has {p.size} samples but nobs*nsamp = {nobs}*"
                       f"{nsamp} = {nobs * nsamp}; the file is not reshapeable "
                       f"and no consumer can read it")
                p_ev = p.reshape(nobs, nsamp) if rect else p
                if p_ev.ndim == 2:
                    all_zero_events = np.sum(p_ev, axis=1) == 0
                    _check("pe_no_allzero_events", not np.any(all_zero_events),
                           f"{int(all_zero_events.sum())} event(s) have ALL p_pe=0")
            else:
                _check("pe_p_pe_nonempty", False, "p_pe is empty")

        # One row per event.  waveform_policy="all" writes one physical event
        # as several blocks, which the consumer counts as independent
        # detections; the writer flags it (homogeneous_sample_sets=False) but
        # nothing checked the flag (review 2026-10-20; the August finding on
        # "all" exports).
        ev_names = [x.decode() if isinstance(x, (bytes, bytearray)) else str(x)
                    for x in np.atleast_1d(f.attrs.get("event_names", []))]
        dup = sorted({n for n in ev_names if ev_names.count(n) > 1})
        homog = bool(f.attrs.get("homogeneous_sample_sets", True))
        _check("pe_one_row_per_event", not dup and homog,
               f"the file holds {len(dup)} event(s) more than once "
               f"({dup[:5]}) or records homogeneous_sample_sets=False "
               f"(waveform_policy={f.attrs.get('waveform_policy', '?')!r}); "
               f"a consumer counts every block as an independent detection. "
               f"Re-export with a policy that keeps one sample set per event.")

        # One spin ceiling in "exclude" mode.  The consumer applies the
        # chi_eff prior at the single chi_eff_amax for both spins, so the file
        # is only usable when that scalar is finite and is every event's
        # ceiling on both spins.  The writer writes NaN (and warns) when the
        # events' ceilings differ or are asymmetric, and a consumer reading
        # the NaN masks every sample (ln Z = -inf); a file written before
        # that fix states amax_1 for a (0.99, 0.05) event (review 2026-10-20).
        spin_mode = f.attrs.get("spin_prior_mode")
        spin_mode = (spin_mode.decode()
                     if isinstance(spin_mode, (bytes, bytearray))
                     else spin_mode)
        if spin_mode == "exclude":
            try:
                amax = float(f.attrs.get("chi_eff_amax", np.nan))
            except (TypeError, ValueError):
                amax = float("nan")
            per_event = [np.asarray(f.attrs[k], dtype=float).ravel()
                         for k in ("chi_eff_amax_1_per_event",
                                   "chi_eff_amax_2_per_event")
                         if k in f.attrs]
            ok = np.isfinite(amax) and all(np.all(a == amax)
                                           for a in per_event)
            _check("pe_exclude_one_spin_ceiling", ok,
                   f"spin_prior_mode='exclude' with chi_eff_amax={amax!r}, "
                   f"but the per-event ceilings are "
                   + ", ".join(f"[{a.min():g}, {a.max():g}]" if a.size
                               else "[]" for a in per_event)
                   + " (amax_1, amax_2). A consumer that applies the chi_eff "
                     "prior from the one scalar evaluates a wrong prior, or "
                     "none at all when it is NaN. Re-export with "
                     "spin_prior_mode='include', or read the per-event "
                     "arrays in the consumer.")

        if "m1src" in f and "m1det" in f:
            _check("pe_m1src_le_m1det",
                   np.all(np.array(f["m1src"]) <= np.array(f["m1det"]) + 1e-10))

        if "redshift" in f:
            _check("pe_redshift_nonneg", np.all(np.array(f["redshift"]) >= -1e-10))

    # --- Selection file ---
    if selection_path is not None:
        print(f"Validating selection export: {selection_path}")
        with h5py.File(selection_path, "r") as f:
            sel_version = f.attrs.get("format_version")
            sel_version = (sel_version.decode()
                           if isinstance(sel_version, (bytes, bytearray))
                           else sel_version)
            _check("sel_format_version",
                   sel_version == "gwcat-selection-1.0",
                   f"format_version={sel_version!r} is not "
                   f"'gwcat-selection-1.0'; this is the frozen v1 validator. "
                   f"Call gwcat.validate_export, which dispatches on "
                   f"format_version.")
            _check("sel_chi_eff_swap_flag", "chi_eff_swap_applied" in f.attrs)

            for ds in V1_SELECTION_REQUIRED:
                _check(f"sel_has_{ds}", ds in f,
                       f"dataset {ds!r} missing; the gwcat-selection-1.0 "
                       f"schema mandates {list(V1_SELECTION_REQUIRED)}")

            ndraw = int(f.attrs.get("ndraw", 0))
            n_det = int(f.attrs.get("n_detected", 0))
            _check("sel_ndraw_gt_ndet", ndraw > n_det,
                   f"ndraw={ndraw} <= n_detected={n_det}")

            if "pdraw" in f:
                pd = np.array(f["pdraw"])
                _check("sel_pdraw_length", pd.shape[0] == n_det)
                if pd.size > 0:
                    _check("sel_pdraw_finite", np.all(np.isfinite(pd)))
                    _check("sel_pdraw_positive", np.all(pd > 0),
                           f"min={pd.min():.3e}")
                else:
                    _check("sel_pdraw_nonempty", False, "pdraw is empty")

        # ── Cross-validation: PE export <-> selection export contract ──────
        # Contract mismatches ALWAYS raise (a "looks-valid" file with the wrong
        # prior/cosmology/source-class is exactly what we must stop).
        with h5py.File(gw_path, "r") as fg, h5py.File(selection_path, "r") as fs:
            def _sattr(fobj, name, default=None):
                v = fobj.attrs.get(name, default)
                return v.decode() if isinstance(v, bytes) else v

            def _fail(name, msg):
                results[name] = False
                raise ValueError(f"validate_export FAILED: {name}. {msg}")

            # (a) Spin-prior contract agreement -----------------------------
            pe_mode = _sattr(fg, "spin_prior_mode")
            sel_mode = _sattr(fs, "spin_prior_mode")
            if pe_mode is not None and sel_mode is not None:
                if pe_mode != sel_mode:
                    _fail("xcheck_spin_prior_mode",
                          f"PE spin_prior_mode={pe_mode!r} but selection "
                          f"spin_prior_mode={sel_mode!r}. Both must match or the "
                          f"chi_eff prior is double-counted / omitted.")
                results["xcheck_spin_prior_mode"] = True
            if ("chi_eff_prior_applied_to_p_pe" in fg.attrs
                    and "chi_eff_prior_applied_to_pdraw" in fs.attrs):
                pe_chi = bool(fg.attrs["chi_eff_prior_applied_to_p_pe"])
                sel_chi = bool(fs.attrs["chi_eff_prior_applied_to_pdraw"])
                if pe_chi != sel_chi:
                    _fail("xcheck_chi_eff_flag",
                          f"PE chi_eff_prior_applied_to_p_pe={pe_chi} but "
                          f"selection chi_eff_prior_applied_to_pdraw={sel_chi}. "
                          f"The chi_eff prior must be applied to both or neither.")
                results["xcheck_chi_eff_flag"] = True

            # (b) Cosmology agreement (PR 4 per-event arrays) ---------------
            sel_H0 = _sattr(fs, "cosmology_H0")
            sel_Om = _sattr(fs, "cosmology_Om0")
            if sel_H0 is not None and sel_Om is not None:
                varies = bool(fg.attrs.get("cosmology_per_event_varies", False))
                if varies:
                    pe_H0_arr = np.asarray(
                        fg.attrs.get("cosmology_H0_per_event", []), dtype=float)
                    pe_Om_arr = np.asarray(
                        fg.attrs.get("cosmology_Om0_per_event", []), dtype=float)
                    bad = ((np.abs(pe_H0_arr - float(sel_H0)) >= 1.0).any()
                           or (np.abs(pe_Om_arr - float(sel_Om)) >= 0.05).any())
                    if bad:
                        h0rng = ((pe_H0_arr.min(), pe_H0_arr.max())
                                 if pe_H0_arr.size else ("?", "?"))
                        omrng = ((pe_Om_arr.min(), pe_Om_arr.max())
                                 if pe_Om_arr.size else ("?", "?"))
                        _fail("xcheck_cosmology",
                              f"PE export uses per-event cosmologies "
                              f"(cosmology_per_event_varies=True) with H0 in "
                              f"{h0rng} and Om0 in {omrng} that do not all match "
                              f"the single selection cosmology (H0={sel_H0}, "
                              f"Om0={sel_Om}). Re-export the selection under a "
                              f"matching cosmology, or use a single-cosmology PE "
                              f"export.")
                    results["xcheck_cosmology"] = True
                else:
                    pe_H0 = fg.attrs.get("pe_cosmology_H0")
                    pe_Om = fg.attrs.get("pe_cosmology_Om0")
                    if pe_H0 is not None and abs(float(pe_H0) - float(sel_H0)) >= 1.0:
                        _fail("xcheck_cosmology",
                              f"PE cosmology H0={pe_H0} disagrees with selection "
                              f"H0={sel_H0} (|Δ| >= 1.0).")
                    if pe_Om is not None and abs(float(pe_Om) - float(sel_Om)) >= 0.05:
                        _fail("xcheck_cosmology",
                              f"PE cosmology Om0={pe_Om} disagrees with selection "
                              f"Om0={sel_Om} (|Δ| >= 0.05).")
                    results["xcheck_cosmology"] = True

            # (c) Source-class compatibility --------------------------------
            def _sc_classes(raw):
                s = "" if raw is None else str(raw)
                if s == "":
                    return set(SOURCE_CLASSES)
                from .source_class import parse_source_class_filter
                return set(parse_source_class_filter(s))

            pe_scf = _sattr(fg, "source_class_filter", "")
            sel_scf = _sattr(fs, "source_class_filter", "")
            try:
                pe_classes = _sc_classes(pe_scf)
                sel_classes = _sc_classes(sel_scf)
            except ValueError as exc:
                # Mirrors the v2 validator: a pre-canonical-form file recorded
                # a Python repr that was never checkable.  Report it as this
                # check's failure instead of raising an unexplained parse
                # error out of the middle of validation.
                _fail("xcheck_source_class",
                      f"unparseable source_class_filter (PE={pe_scf!r}, "
                      f"selection={sel_scf!r}): {exc} Files written before "
                      f"the canonical form record a Python repr that was "
                      f"never checkable; re-export to make the pairing "
                      f"verifiable.")  # _fail raises; nothing runs below
            if pe_classes != sel_classes:
                _fail("xcheck_source_class",
                      f"PE source_class_filter={pe_scf!r} -> {sorted(pe_classes)} "
                      f"but selection source_class_filter={sel_scf!r} -> "
                      f"{sorted(sel_classes)}. The selection injections must "
                      f"cover the same source class(es) as the PE events.")
            results["xcheck_source_class"] = True

            # (c2) The class cut's ESTIMATOR (GW-12).  The check above proves
            # the two sides asked for the same CLASSES; it cannot see that they
            # asked different questions to get them -- PE events are classified
            # from posterior median source-frame masses, injections from
            # injected truth.  Same threshold, different quantity, and the
            # exported selection function then describes a cut nobody applied.
            # Kept in lockstep with gwcat.export.validate's v2 twin: fixing
            # only the v2 path is the recurring failure mode here (GW-25).
            def _filtered(raw):
                from .source_class import parse_source_class_filter
                try:
                    return bool(parse_source_class_filter(raw))
                except ValueError:
                    return False

            verdict, msg = assess_cut_estimator_pair(
                _sattr(fg, CUT_ESTIMATOR_ATTR, None),
                _sattr(fs, CUT_ESTIMATOR_ATTR, None),
                _filtered(pe_scf), _filtered(sel_scf))
            if verdict == "fail":
                _fail("xcheck_source_class_estimator", msg)
            if verdict == "warn":
                warnings.warn(msg)
            results["xcheck_source_class_estimator"] = True

            # (d) The DETECTION cut (GW-37).  The v1 block checked the spin
            # prior, the cosmology, the class set and the class estimator -- and
            # never the one number beta is computed at.  Both files already
            # export it (`far_max`/`snr_min` on the PE side since GW-33,
            # `far_threshold` on the selection side since v1.0); the check was
            # simply never written, so a PE file cut at FAR<2/yr paired clean
            # with injections detected at FAR<1/yr.  Shares the v2
            # implementation outright so the two cannot drift (GW-25).
            from .export.validate import _xcheck_detection_cut
            _xcheck_detection_cut(_fail, results, dict(fg.attrs),
                                  dict(fs.attrs))

            # (d2) The redshift truncation (review 2026-10-20).  The shared
            # check above warns when only one side states a z_max, because a
            # 2.x file without the attr may predate it.  A gwcat-selection-1.0
            # file can never state one -- no v1 selection writer truncates --
            # so a truncated v1 PE file against it is a known mismatch: the
            # events cover z <= z_max while mu covers every redshift.
            def _zmax(attrs):
                try:
                    v = float(attrs.get("z_max", float("nan")))
                except (TypeError, ValueError):
                    return float("nan")
                return v
            pe_zmax, sel_zmax = _zmax(fg.attrs), _zmax(fs.attrs)
            if np.isfinite(pe_zmax) and not (
                    np.isfinite(sel_zmax) and sel_zmax == pe_zmax):
                _fail("xcheck_z_max",
                      f"the PE file truncates its posteriors at z_max="
                      f"{pe_zmax:g} but the selection file states "
                      f"z_max={sel_zmax:g}; a gwcat-selection-1.0 file covers "
                      f"every redshift, so mu would integrate over a range the "
                      f"events do not cover. Re-export the PE file without "
                      f"z_max, or build a 2.x pair with the same z_max on both "
                      f"sides (gwcat export pe/selection --z-max).")
            results["xcheck_z_max"] = True

            # (e) Cuts on per-event point estimates (review 2026-10-20).  A
            # file cut on posterior-median masses or on sky area describes an
            # event list no injection set reproduces; the exporters refuse to
            # write one unless told to, and a file written anyway must not
            # pass as a valid pair.  Read from the recorded spec as well as
            # the attr, so a file written before the attr existed is caught.
            pe_cuts = _recorded_point_estimate_cuts(fg.attrs)
            if pe_cuts:
                _fail("xcheck_point_estimate_cuts",
                      f"the PE file was cut on per-event point estimates "
                      f"({', '.join(pe_cuts)}), which no injection campaign "
                      f"reproduces, so this selection file cannot describe "
                      f"its event list. Re-export the PE file without them "
                      f"and model the range in the population instead.")
            results["xcheck_point_estimate_cuts"] = True

    n_pass = sum(results.values())
    n_total = len(results)
    status = "ALL PASSED" if n_pass == n_total else f"{n_total - n_pass} FAILED"
    print(f"  {n_pass}/{n_total} checks: {status}")
    return results
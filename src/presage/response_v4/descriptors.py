"""Catalog recipes: matched observations -> one value per (root, variant).

Aggregation rules inside one root (one facet / composition / layout):

* representatives: equal weight per representative inside a class; which
  representatives enter is fixed by the arm and the variant
  (clean: primary = reps 0-2 pooled; probe/energy: primary = rep 0);
* classes: equal weight per class, and EVERY class a descriptor names must
  be present -- a class that was not constructible or failed makes the
  descriptor unavailable at that root rather than silently changing which
  classes the value averages;
* water packings: equal weight per packing, >= MIN_WATER_PACKS of 3, and an
  ordered-minus-parent water contrast pairs packings index by index;
* ordered-minus-parent adsorbate contrasts require the same adsorption-site
  class/representative (or Volmer site pair), and O / water contrasts the
  same non-metal stoichiometry; otherwise `refused`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from presage.response_v4.contract import (
    ARMS,
    MIN_FLAT_ENERGY_FOR_RATIO_EV,
    MIN_SOURCE_SIGMA_FOR_STIFFNESS_A,
    MIN_WATER_PACKS,
    OXYGEN_COVERAGE_ML,
    DescriptorSpec,
    all_specs,
)
from presage.response_v4.observations import Refused, Unavailable

NAN = float("nan")
WATER_PACKS = (0, 1, 2)


@dataclass
class Val:
    value: float
    components: list[str]


class RootView:
    """All observations of one root, indexed for the recipes."""

    def __init__(
        self,
        root_key: str,
        *,
        state_metrics: pd.DataFrame,
        ordering: pd.DataFrame,
        context: pd.DataFrame,
        energy: pd.DataFrame,
    ) -> None:
        self.root_key = root_key
        self.metrics = {
            (r["state_id"], r["context_id"], float(r["amplitude"])): r
            for r in state_metrics.to_dict("records")
        }
        self.ordering = {r["state_id"]: r for r in ordering.to_dict("records")}
        self.context = {
            (r["state_id"], r["context_id"]): r for r in context.to_dict("records")
        }
        self.energy = {
            (r["state_id"], r["context_id"], float(r["amplitude"])): r
            for r in energy.to_dict("records")
        }

    # -- clean ordering --------------------------------------------------------
    def class_states(self, cls: str, reps: tuple[int, ...]) -> list[dict[str, Any]]:
        return [
            r
            for sid, r in sorted(self.ordering.items())
            if r["ordering"] == "swap"
            and r["swap_class"] == cls
            and int(r["representative"]) in reps
        ]

    def parent_metric(self, metric: str) -> Val:
        r = self.metrics.get(("parent", "clean", 1.0))
        if r is None:
            raise Unavailable("parent clean state not planned")
        if r["status"] != "computed":
            raise Unavailable(f"parent: {r['reason']}")
        v = float(r.get(metric, NAN))
        if not np.isfinite(v):
            raise Unavailable(f"parent {metric} undefined")
        return Val(v, [str(r["state_key"])])

    # -- contexts ---------------------------------------------------------------
    def ctx(
        self, state_id: str, context_id: str, metric: str
    ) -> tuple[float, dict[str, Any]]:
        r = self.context.get((state_id, context_id))
        if r is None:
            raise Unavailable(f"{state_id}/{context_id} not planned")
        if r["status"] == "refused":
            raise Refused(f"{state_id}/{context_id}: {r['reason']}")
        if r["status"] != "computed":
            raise Unavailable(f"{state_id}/{context_id}: {r['reason']}")
        v = float(r.get(metric, NAN))
        if not np.isfinite(v):
            raise Unavailable(f"{state_id}/{context_id}: {metric} undefined")
        return v, r

    # -- energies ---------------------------------------------------------------
    def f(
        self, state_id: str, context_id: str, amplitude: float
    ) -> tuple[float, dict[str, Any]]:
        r = self.energy.get((state_id, context_id, amplitude))
        if r is None:
            raise Unavailable(f"f({state_id}, {context_id}, a={amplitude}) not planned")
        if r["status"] == "refused":
            raise Refused(f"f({state_id}, {context_id}, a={amplitude}): {r['reason']}")
        if r["status"] != "computed":
            raise Unavailable(
                f"f({state_id}, {context_id}, a={amplitude}): {r['reason']}"
            )
        return float(r["f_eV"]), r


# --- representative selection ----------------------------------------------------


def _reps(arm: str, variant: str) -> tuple[int, ...]:
    if arm == "clean_core":
        return {"primary": (0, 1, 2), "rep0": (0,), "rep12": (1, 2)}[variant]
    return (1,) if variant == "rep1" else (0,)


def _pair(variant: str) -> int:
    return 1 if variant == "pair1" else 0


# --- generic helpers -------------------------------------------------------------


def _combine(per_class: dict[str, float], spec: DescriptorSpec) -> float:
    combine = spec.params["combine"]
    if combine in ("mean", "abs_mean"):
        return float(np.mean(list(per_class.values())))
    if combine == "range":
        vals = list(per_class.values())
        return float(max(vals) - min(vals))
    if combine in ("group_diff", "group_diff_abs"):
        a = [per_class[c] for c in spec.params["group_a"]]
        b = [per_class[c] for c in spec.params["group_b"]]
        return float(np.mean(a) - np.mean(b))
    raise ValueError(f"unknown combine {combine!r}")


def _classes(spec: DescriptorSpec) -> list[str]:
    if "classes" in spec.params:
        return list(spec.params["classes"])
    return list(spec.params["group_a"]) + list(spec.params["group_b"])


def _absolute(spec: DescriptorSpec) -> bool:
    return spec.params["combine"] in ("abs_mean", "group_diff_abs")


# --- recipes ---------------------------------------------------------------------


def clean_class(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    metric = spec.params["metric"]
    reps = _reps(spec.arm, variant)
    per_class: dict[str, float] = {}
    comps: list[str] = []
    for cls in _classes(spec):
        states = view.class_states(cls, reps)
        if not states:
            raise Unavailable(
                f"class {cls} reps {list(reps)} not planned at this parent"
            )
        vals: list[float] = []
        problems: list[str] = []
        for r in states:
            if r["status"] != "computed":
                problems.append(f"{r['state_id']}: {r['status']} ({r['reason']})")
                continue
            v = float(r.get(metric, NAN))
            if not np.isfinite(v):
                problems.append(f"{r['state_id']}: {metric} undefined")
                continue
            vals.append(abs(v) if _absolute(spec) else v)
            comps.append(str(r["state_key"]))
        if not vals:
            if any(r["status"] == "refused" for r in states):
                raise Refused(f"class {cls}: " + "; ".join(problems))
            raise Unavailable(f"class {cls}: " + "; ".join(problems))
        per_class[cls] = float(np.mean(vals))
    return Val(_combine(per_class, spec), comps)


def parent_state(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    return view.parent_metric(spec.params["metric"])


def _derived_context(
    view: RootView, state_id: str, context: str, metric: str
) -> tuple[float, list[str], list[tuple[Any, ...]]]:
    """(value, components, matching signature) of a possibly derived context."""
    if context.startswith("volmer_step#p"):
        pair = context.rsplit("#p", 1)[1]
        vf, rf = view.ctx(state_id, f"volmer_final#p{pair}", metric)
        vi, ri = view.ctx(state_id, f"volmer_initial#p{pair}", metric)
        return (
            vf - vi,
            [rf["state_key"], ri["state_key"]],
            [("site", rf["site_signature"]), ("site", ri["site_signature"])],
        )
    if context == "O_slope":
        vh, rh = view.ctx(state_id, "O_high", metric)
        vl, rl = view.ctx(state_id, "O_low", metric)
        span = OXYGEN_COVERAGE_ML["O_high"] - OXYGEN_COVERAGE_ML["O_low"]
        return (
            (vh - vl) / span,
            [rh["state_key"], rl["state_key"]],
            [("O", rh["nonmetal_formula"]), ("O", rl["nonmetal_formula"])],
        )
    if context in ("water_clean", "water_volmer_step", "solvation_final"):
        raise ValueError("water contexts are pack-resolved; use _pack_values")
    v, r = view.ctx(state_id, context, metric)
    sig_kind = "site" if r["site_signature"] else "formula"
    sig = r["site_signature"] if r["site_signature"] else r["nonmetal_formula"]
    return v, [r["state_key"]], [(sig_kind, sig)]


def _pack_values(
    view: RootView, state_id: str, context: str, metric: str
) -> dict[int, tuple[float, list[str], str]]:
    """Per-packing values of a water context: {pack: (value, comps, signature)}."""
    out: dict[int, tuple[float, list[str], str]] = {}
    for k in WATER_PACKS:
        try:
            if context == "water_clean":
                v, r = view.ctx(state_id, f"water_clean#k{k}", metric)
                out[k] = (v, [r["state_key"]], str(r["nonmetal_formula"]))
            elif context == "water_volmer_step":
                vf, rf = view.ctx(state_id, f"water_volmer_final#p0#k{k}", metric)
                vi, ri = view.ctx(state_id, f"water_volmer_initial#p0#k{k}", metric)
                out[k] = (
                    vf - vi,
                    [rf["state_key"], ri["state_key"]],
                    f"{rf['nonmetal_formula']}|{ri['nonmetal_formula']}",
                )
            elif context == "solvation_final":
                vw, rw = view.ctx(state_id, f"water_volmer_final#p0#k{k}", metric)
                vd, rd = view.ctx(state_id, "volmer_final#p0", metric)
                out[k] = (
                    vw - vd,
                    [rw["state_key"], rd["state_key"]],
                    f"{rw['nonmetal_formula']}|{rw['site_signature']}",
                )
            else:
                raise ValueError(context)
        except (Unavailable, Refused):
            continue
    return out


def _water_mean(packs: dict[int, tuple[float, list[str], str]], label: str) -> Val:
    if len(packs) < MIN_WATER_PACKS:
        raise Unavailable(
            f"{label}: {len(packs)} of {len(WATER_PACKS)} water packings available "
            f"(>= {MIN_WATER_PACKS} required)"
        )
    vals = [packs[k][0] for k in sorted(packs)]
    comps = [c for k in sorted(packs) for c in packs[k][1]]
    return Val(float(np.mean(vals)), comps)


def parent_context(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    context = str(spec.params["context"]).format(pair=_pair(variant))
    metric = spec.params["metric"]
    if context in ("water_clean", "water_volmer_step", "solvation_final"):
        return _water_mean(_pack_values(view, "parent", context, metric), context)
    v, comps, _ = _derived_context(view, "parent", context, metric)
    return Val(v, comps)


def ordering_context(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    context = str(spec.params["context"]).format(pair=_pair(variant))
    metric = spec.params["metric"]
    rep = _reps(spec.arm, variant)[0]
    per_class: dict[str, float] = {}
    comps: list[str] = []
    for cls in spec.params["classes"]:
        sid = f"{cls}#r{rep}"
        if context in ("water_clean", "water_volmer_step", "solvation_final"):
            ps = _pack_values(view, "parent", context, metric)
            ss = _pack_values(view, sid, context, metric)
            common = sorted(set(ps) & set(ss))
            mismatched = [k for k in common if ps[k][2] != ss[k][2]]
            if mismatched:
                raise Refused(
                    f"class {cls}: water stoichiometry differs from the parent "
                    f"in packing(s) {mismatched}"
                )
            if len(common) < MIN_WATER_PACKS:
                raise Unavailable(
                    f"class {cls}: {len(common)} packing(s) shared with the parent "
                    f"(>= {MIN_WATER_PACKS} required)"
                )
            diffs = [ss[k][0] - ps[k][0] for k in common]
            comps += [c for k in common for c in ss[k][1] + ps[k][1]]
            value = float(np.mean(diffs))
        else:
            vs, cs, sig_s = _derived_context(view, sid, context, metric)
            vp, cp, sig_p = _derived_context(view, "parent", context, metric)
            if sig_s != sig_p:
                raise Refused(
                    f"class {cls}: {context} not matched to the parent "
                    f"({sig_s} vs {sig_p})"
                )
            value = vs - vp
            comps += cs + cp
        per_class[cls] = abs(value) if _absolute(spec) else value
    return Val(_combine(per_class, spec), comps)


def _n_top(r: dict[str, Any]) -> int:
    return int(r["n_top"])


def energy_f(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    f, r = view.f(
        spec.params["state"], spec.params["context"], float(spec.params["amplitude"])
    )
    return Val(f / _n_top(r), [r["state_key"]])


def energy_anharmonicity(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    f0, r0 = view.f(spec.params["state"], spec.params["context"], 0.0)
    f5, r5 = view.f(spec.params["state"], spec.params["context"], 0.5)
    if f0 < MIN_FLAT_ENERGY_FOR_RATIO_EV:
        raise Unavailable(
            f"f(0) = {f0:.4f} eV below {MIN_FLAT_ENERGY_FOR_RATIO_EV} eV; "
            "ratio undefined"
        )
    return Val(4.0 * f5 / f0 - 1.0, [r0["state_key"], r5["state_key"]])


def energy_stiffness(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    f5, r5 = view.f(spec.params["state"], spec.params["context"], 0.5)
    sigma = float(r5["sigma_source_A"])
    if sigma < MIN_SOURCE_SIGMA_FOR_STIFFNESS_A:
        raise Unavailable(
            f"source sigma_top {sigma:.4f} A below {MIN_SOURCE_SIGMA_FOR_STIFFNESS_A} A"
        )
    return Val(8.0 * f5 / (_n_top(r5) * sigma**2), [r5["state_key"]])


def energy_ordering_delta(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    rep = _reps(spec.arm, variant)[0]
    ctx = spec.params["context"]
    fp, rp = view.f("parent", ctx, 0.0)
    vals: list[float] = []
    comps = [rp["state_key"]]
    for cls in spec.params["classes"]:
        fs, rs = view.f(f"{cls}#r{rep}", ctx, 0.0)
        vals.append(fs / _n_top(rs))
        comps.append(rs["state_key"])
    return Val(float(np.mean(vals)) - fp / _n_top(rp), comps)


def energy_context_delta(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    state = spec.params["state"]
    fa, ra = view.f(state, spec.params["context_a"], 0.0)
    fb, rb = view.f(state, spec.params["context_b"], 0.0)
    return Val(fa / _n_top(ra) - fb / _n_top(rb), [ra["state_key"], rb["state_key"]])


def energy_ordering_context_delta(
    view: RootView, spec: DescriptorSpec, variant: str
) -> Val:
    rep = _reps(spec.arm, variant)[0]
    a, b = spec.params["context_a"], spec.params["context_b"]

    def step(state: str) -> tuple[float, list[str]]:
        fa, ra = view.f(state, a, 0.0)
        fb, rb = view.f(state, b, 0.0)
        return fa / _n_top(ra) - fb / _n_top(rb), [ra["state_key"], rb["state_key"]]

    vp, comps = step("parent")
    vals: list[float] = []
    for cls in spec.params["classes"]:
        vs, cs = step(f"{cls}#r{rep}")
        vals.append(vs)
        comps += cs
    return Val(float(np.mean(vals)) - vp, comps)


def _deep_value(
    view: RootView,
    direction: str,
    shallow: int,
    deep: int,
    variant: str,
    metric: str = "field_rms_top",
) -> Val:
    reps = {"primary": (0, 1), "near": (0,), "far": (1,)}[variant]
    vals: list[float] = []
    comps: list[str] = []
    problems: list[str] = []
    planned = 0
    for rep in reps:
        sid = f"depth:d{shallow}-d{deep}:{direction}#r{rep}"
        r = view.ordering.get(sid)
        if r is None:
            continue
        planned += 1
        if r["status"] != "computed" or not np.isfinite(float(r.get(metric, NAN))):
            problems.append(f"{sid}: {r['status']} {r['reason']}")
            continue
        vals.append(float(r[metric]))
        comps.append(str(r["state_key"]))
    if not planned:
        raise Unavailable(f"depth d{shallow}-d{deep} {direction} not planned")
    if not vals:
        raise Unavailable("; ".join(problems))
    return Val(float(np.mean(vals)), comps)


def deep_field(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    p = spec.params
    return _deep_value(view, p["direction"], int(p["shallow"]), int(p["deep"]), variant)


def deep_response_depth(view: RootView, spec: DescriptorSpec, variant: str) -> Val:
    num = 0.0
    den = 0.0
    comps: list[str] = []
    for d in spec.params["depths"]:
        v = _deep_value(view, spec.params["direction"], int(d), int(d), variant)
        num += d * v.value
        den += v.value
        comps += v.components
    if den <= 0:
        raise Unavailable("no surface response at any depth")
    return Val(num / den, comps)


RECIPES: dict[str, Callable[[RootView, DescriptorSpec, str], Val]] = {
    "clean_class": clean_class,
    "parent_state": parent_state,
    "parent_context": parent_context,
    "ordering_context": ordering_context,
    "energy_f": energy_f,
    "energy_anharmonicity": energy_anharmonicity,
    "energy_stiffness": energy_stiffness,
    "energy_ordering_delta": energy_ordering_delta,
    "energy_context_delta": energy_context_delta,
    "energy_ordering_context_delta": energy_ordering_context_delta,
    "deep_field": deep_field,
    "deep_response_depth": deep_response_depth,
}


def _in_arm(
    root: dict[str, Any], spec: DescriptorSpec, *, generalization: bool
) -> bool:
    arm = ARMS[spec.arm]
    tiers = ("cross_facet",) if generalization else arm.tiers
    if root["tier"] not in tiers:
        return False
    if generalization:
        return True
    if int(root["layout"]) not in arm.design_layouts:
        return False
    return round(float(root["x_Mo"]), 4) in arm.x_grid


def layout_values(
    roots: pd.DataFrame,
    obs: dict[str, pd.DataFrame],
    state_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """One row per (descriptor, variant, root in the descriptor's arm)."""

    def by_root(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
        if frame.empty:
            return {}
        return {str(k): g for k, g in frame.groupby("root_key", sort=True)}

    empty = pd.DataFrame(
        columns=[
            "state_id",
            "context_id",
            "amplitude",
            "ordering",
            "swap_class",
            "representative",
        ]
    )
    sm, od, cx, en = (
        by_root(state_metrics),
        by_root(obs["ordering"]),
        by_root(obs["context"]),
        by_root(obs["energy"]),
    )
    rows: list[dict[str, Any]] = []
    for root in roots.to_dict("records"):
        key = str(root["root_key"])
        view = RootView(
            key,
            state_metrics=sm.get(key, empty),
            ordering=od.get(key, empty),
            context=cx.get(key, empty),
            energy=en.get(key, empty),
        )
        for spec in all_specs():
            general = spec.arm == "clean_core" and root["tier"] == "cross_facet"
            if not _in_arm(root, spec, generalization=general):
                continue
            recipe = RECIPES[spec.recipe]
            for variant in spec.variants:
                base = {
                    "descriptor": spec.name,
                    "variant": variant,
                    "root_key": key,
                    "tier": root["tier"],
                    "facet_label": root["facet_label"],
                    "x_Mo": round(float(root["x_Mo"]), 4),
                    "layout": int(root["layout"]),
                }
                try:
                    v = recipe(view, spec, variant)
                    status, reason, value, comps = "computed", "", v.value, v.components
                    if not np.isfinite(value):
                        status, reason, value = "unavailable", "non-finite value", NAN
                except Refused as exc:
                    status, reason, value, comps = "refused", str(exc), NAN, []
                except Unavailable as exc:
                    status, reason, value, comps = "unavailable", str(exc), NAN, []
                rows.append(
                    {
                        **base,
                        "status": status,
                        "value": value,
                        "reason": reason,
                        "n_components": len(comps),
                        "components": "|".join(sorted(set(map(str, comps)))),
                    }
                )
    return pd.DataFrame(rows)

"""Equal-weight composition curves, coverage and reproducibility.

Curve point (descriptor, variant, layout set, tier, facet, x_Mo):
    mean over the layouts of the set with a computed value -- one weight per
    layout, never per row. The point is SUPPORTED only when every layout of
    the set that the arm planned is present (`n_layouts == n_expected`);
    an unsupported point keeps its partial mean in `value_partial` for
    transparency but is NaN in `value` and therefore in the library.

Facet-balanced point (core tier only): unweighted mean of the two core
facets' supported points (both required) -- the same convention as the
existing composition basis's `facet_balanced_mean`.

Reproducibility (descriptor-descriptor and replicate-replicate only; no
outcome is involved and no permutation test is run):
    split-half      correlation over x of the two disjoint layout halves;
    variant         correlation over (facet, x) of the primary curve and each
                    robustness variant (independent reps / Volmer pair 1);
    composition eta^2 between-composition share of the layout-level variance.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from presage.response_v4.contract import (
    ARMS,
    CORE_FACETS,
    MIN_LIBRARY_COVERAGE,
    all_specs,
)

NAN = float("nan")


def layout_sets(arm_name: str) -> dict[str, tuple[int, ...]]:
    arm = ARMS[arm_name]
    out: dict[str, tuple[int, ...]] = {"primary": arm.primary_layouts}
    if arm.independent_layouts:
        out["independent"] = arm.independent_layouts
    if arm.design_layouts != arm.primary_layouts:
        out["all"] = arm.design_layouts
    if arm.split_halves is not None:
        a, b = arm.split_halves
        out.setdefault(f"half_{'_'.join(map(str, a))}", a)
        out.setdefault(f"half_{'_'.join(map(str, b))}", b)
    return out


def _planned_layouts(roots: pd.DataFrame) -> dict[tuple[str, str, float], set[int]]:
    out: dict[tuple[str, str, float], set[int]] = {}
    for r in roots.to_dict("records"):
        key = (str(r["tier"]), str(r["facet_label"]), round(float(r["x_Mo"]), 4))
        out.setdefault(key, set()).add(int(r["layout"]))
    return out


BALANCED_TIERS = ("core", "depth_arm")


def build_curves(values: pd.DataFrame, roots: pd.DataFrame) -> pd.DataFrame:
    """Facet-resolved and facet-balanced curves for every layout set."""
    if values.empty:
        return pd.DataFrame()
    spec_by = {s.name: s for s in all_specs()}
    planned = _planned_layouts(roots)
    v = values.copy()
    v["arm"] = v["descriptor"].map(lambda n: spec_by[n].arm)
    v["ok"] = (v["status"] == "computed") & np.isfinite(v["value"].astype(float))
    v["ref"] = v["status"] == "refused"
    v["una"] = v["status"] == "unavailable"
    keys = ["descriptor", "variant", "tier", "facet_label", "x_Mo"]
    frames: list[pd.DataFrame] = []
    for arm_name, va in v.groupby("arm", sort=True):
        arm = ARMS[str(arm_name)]
        for set_name, layouts in layout_sets(str(arm_name)).items():
            cross = va["tier"] == "cross_facet"
            if set_name != "primary":
                va_set = va[~cross & va["layout"].isin(layouts)]
            else:
                va_set = va[(~cross & va["layout"].isin(layouts)) | cross]
            if va_set.empty:
                continue
            okv = va_set[va_set["ok"]]
            agg = va_set.groupby(keys, sort=True).agg(
                n_refused=("ref", "sum"), n_unavailable=("una", "sum")
            )
            stats = okv.groupby(keys, sort=True)["value"].agg(
                value_partial="mean",
                n_layouts="size",
                layout_sd=lambda s: float(np.std(s, ddof=1)) if len(s) >= 2 else NAN,
            )
            g = agg.join(stats, how="left").reset_index()
            g["n_layouts"] = g["n_layouts"].fillna(0).astype(int)

            def expected(
                r: Any,
                layouts: tuple[int, ...] = layouts,
                design: tuple[int, ...] = arm.design_layouts,
            ) -> int:
                here = planned.get(
                    (str(r.tier), str(r.facet_label), round(float(r.x_Mo), 4)), set()
                )
                if r.tier == "cross_facet":
                    return len(here)
                return len(here & set(layouts) & set(design))

            g["n_expected"] = [expected(r) for r in g.itertuples(index=False)]
            g["supported"] = (g["n_expected"] > 0) & (g["n_layouts"] == g["n_expected"])
            g["value"] = np.where(g["supported"], g["value_partial"], NAN)
            g["layout_dispersion_defined"] = g["n_layouts"] >= 3
            g["layout_set"] = set_name
            frames.append(g)
    curves = pd.concat(frames, ignore_index=True)
    for col in ("n_refused", "n_unavailable"):
        curves[col] = curves[col].astype(int)

    sub = curves[
        curves["tier"].isin(BALANCED_TIERS) & curves["facet_label"].isin(CORE_FACETS)
    ]
    bkeys = ["descriptor", "variant", "layout_set", "tier", "x_Mo"]
    piv = sub.pivot_table(
        index=bkeys,
        columns="facet_label",
        values=[
            "value",
            "value_partial",
            "n_layouts",
            "n_expected",
            "n_refused",
            "n_unavailable",
        ],
        aggfunc="first",
    )
    bal = pd.DataFrame(index=piv.index)
    vals = np.column_stack(
        [
            piv[("value", f)].to_numpy(dtype=float)
            if ("value", f) in piv.columns
            else np.full(len(piv), NAN)
            for f in CORE_FACETS
        ]
    )
    parts = np.column_stack(
        [
            piv[("value_partial", f)].to_numpy(dtype=float)
            if ("value_partial", f) in piv.columns
            else np.full(len(piv), NAN)
            for f in CORE_FACETS
        ]
    )
    ok = np.isfinite(vals).all(axis=1)
    with np.errstate(all="ignore"):
        bal["value"] = np.where(ok, vals.mean(axis=1), NAN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bal["value_partial"] = np.nanmean(parts, axis=1)
    for col in ("n_layouts", "n_expected", "n_refused", "n_unavailable"):
        bal[col] = piv[col].fillna(0).sum(axis=1).astype(int).to_numpy()
    bal["supported"] = ok
    bal["layout_sd"] = NAN
    bal["layout_dispersion_defined"] = False
    bal = bal.reset_index()
    bal["facet_label"] = "facet_balanced"
    out = pd.concat([curves, bal], ignore_index=True)
    cols = [
        "descriptor",
        "variant",
        "layout_set",
        "tier",
        "facet_label",
        "x_Mo",
        "value",
        "value_partial",
        "n_layouts",
        "n_expected",
        "supported",
        "layout_sd",
        "layout_dispersion_defined",
        "n_refused",
        "n_unavailable",
    ]
    return (
        out[cols]
        .sort_values(
            ["descriptor", "variant", "layout_set", "tier", "facet_label", "x_Mo"]
        )
        .reset_index(drop=True)
    )


def library_tables(curves: pd.DataFrame) -> dict[str, pd.DataFrame]:
    spec_by = {s.name: s for s in all_specs()}
    home_tier = {s.name: ARMS[s.arm].tiers[0] for s in all_specs()}
    prim = curves[
        (curves["variant"] == "primary") & (curves["layout_set"] == "primary")
    ]
    prim = prim[prim["tier"] == prim["descriptor"].map(home_tier)]
    cand = [s.name for s in all_specs() if s.candidate]
    long = prim[prim["descriptor"].isin(cand)].copy()
    long["library_tier"] = long["descriptor"].map(lambda n: spec_by[n].library_tier)
    long["quantity_kind"] = long["descriptor"].map(lambda n: spec_by[n].quantity_kind)
    long["units"] = long["descriptor"].map(lambda n: spec_by[n].units)
    bal = long[long["facet_label"] == "facet_balanced"]
    wide = bal.pivot(index="x_Mo", columns="descriptor", values="value")
    wide = wide.reindex(columns=[c for c in cand if c in wide.columns]).sort_index()
    facet_wide = long[long["facet_label"] != "facet_balanced"].pivot_table(
        index="x_Mo",
        columns=["descriptor", "facet_label"],
        values="value",
        aggfunc="first",
        dropna=False,
    )
    facet_wide.columns = [f"{d}@{f}" for d, f in facet_wide.columns]
    facet_wide = facet_wide.reindex(
        columns=[
            f"{d}@{f}"
            for d in cand
            for f in CORE_FACETS
            if f"{d}@{f}" in facet_wide.columns
        ]
    ).sort_index()
    ref = prim[
        ~prim["descriptor"].isin(cand) & (prim["facet_label"] == "facet_balanced")
    ]
    ref_wide = ref.pivot(
        index="x_Mo", columns="descriptor", values="value"
    ).sort_index()
    return {
        "long": long.reset_index(drop=True),
        "wide": wide.reset_index(),
        "facet_wide": facet_wide.reset_index(),
        "reference_wide": ref_wide.reset_index(),
    }


def disjoint_variant_pairs(variants: tuple[str, ...]) -> list[tuple[str, str]]:
    """Variant pairs that share no representative / realization.

    clean: rep0 vs rep1+2 (primary pools all three); deep: near vs far
    (primary pools both); otherwise primary (rep0, pair 0) vs each variant.
    """
    if "rep0" in variants and "rep12" in variants:
        return [("rep0", "rep12")]
    if "near" in variants and "far" in variants:
        return [("near", "far")]
    return [("primary", v) for v in variants[1:]]


def _corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return NAN, NAN
    pear = float(np.corrcoef(a, b)[0, 1])
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    spear = float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) and np.std(rb) else NAN
    return pear, spear


def reproducibility(curves: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    spec_by = {s.name: s for s in all_specs()}
    for spec in all_specs():
        arm = ARMS[spec.arm]
        c = curves[
            (curves["descriptor"] == spec.name) & (curves["tier"].isin(arm.tiers))
        ]
        prim = c[(c["variant"] == "primary")]
        facets = [f for f in sorted(prim["facet_label"].unique())]
        for facet in facets:
            base = {
                "descriptor": spec.name,
                "facet_label": facet,
                "library_tier": spec_by[spec.name].library_tier,
            }
            # split halves
            if arm.split_halves is not None:
                a_set = f"half_{'_'.join(map(str, arm.split_halves[0]))}"
                b_set = f"half_{'_'.join(map(str, arm.split_halves[1]))}"
                ca = prim[
                    (prim["layout_set"] == a_set) & (prim["facet_label"] == facet)
                ]
                cb = prim[
                    (prim["layout_set"] == b_set) & (prim["facet_label"] == facet)
                ]
                m = ca.merge(cb, on="x_Mo", suffixes=("_a", "_b"))
                m = m[np.isfinite(m["value_a"]) & np.isfinite(m["value_b"])]
                p, s = _corr(m["value_a"].to_numpy(), m["value_b"].to_numpy())
                rows.append(
                    {
                        **base,
                        "check": "split_half_layouts",
                        "comparison": f"{a_set} vs {b_set}",
                        "n_points": len(m),
                        "pearson": p,
                        "spearman": s,
                        "mean_abs_diff": float(
                            np.mean(np.abs(m["value_a"] - m["value_b"]))
                        )
                        if len(m)
                        else NAN,
                        "curve_sd": float(
                            np.std(pd.concat([m["value_a"], m["value_b"]]))
                        )
                        if len(m)
                        else NAN,
                    }
                )
            # variants: compare DISJOINT representative / realization sets only
            for left, right in disjoint_variant_pairs(spec.variants):
                pv = c[
                    (c["variant"] == left)
                    & (c["layout_set"] == "primary")
                    & (c["facet_label"] == facet)
                ]
                cv = c[
                    (c["variant"] == right)
                    & (c["layout_set"] == "primary")
                    & (c["facet_label"] == facet)
                ]
                m = pv.merge(cv, on="x_Mo", suffixes=("_a", "_b"))
                m = m[np.isfinite(m["value_a"]) & np.isfinite(m["value_b"])]
                p, s = _corr(m["value_a"].to_numpy(), m["value_b"].to_numpy())
                rows.append(
                    {
                        **base,
                        "check": "variant",
                        "comparison": f"{left} vs {right}",
                        "n_points": len(m),
                        "pearson": p,
                        "spearman": s,
                        "mean_abs_diff": float(
                            np.mean(np.abs(m["value_a"] - m["value_b"]))
                        )
                        if len(m)
                        else NAN,
                        "curve_sd": float(np.std(m["value_a"])) if len(m) else NAN,
                    }
                )
        # composition eta^2 over all design layouts, per core facet
        v = values[
            (values["descriptor"] == spec.name)
            & (values["variant"] == "primary")
            & (values["tier"].isin(arm.tiers))
            & (values["status"] == "computed")
        ]
        for facet, g in v.groupby("facet_label"):
            g = g[np.isfinite(g["value"])]
            counts = g.groupby("x_Mo")["value"].transform("size")
            g = g[counts >= 2]
            if g["x_Mo"].nunique() < 3:
                eta2 = NAN
                within_sd = NAN
            else:
                grand = g["value"].mean()
                ss_tot = float(((g["value"] - grand) ** 2).sum())
                means = g.groupby("x_Mo")["value"].transform("mean")
                ss_within = float(((g["value"] - means) ** 2).sum())
                eta2 = 1.0 - ss_within / ss_tot if ss_tot > 0 else NAN
                within_sd = float(g.groupby("x_Mo")["value"].std(ddof=1).mean())
            rows.append(
                {
                    "descriptor": spec.name,
                    "facet_label": facet,
                    "library_tier": spec.library_tier,
                    "check": "composition_eta2_all_design_layouts",
                    "comparison": "between-x share of layout-level variance",
                    "n_points": int(g["x_Mo"].nunique()),
                    "pearson": NAN,
                    "spearman": NAN,
                    "eta2": eta2,
                    "mean_within_x_layout_sd": within_sd,
                }
            )
    return pd.DataFrame(rows)


def coverage(values: pd.DataFrame, curves: pd.DataFrame) -> dict[str, pd.DataFrame]:
    spec_by = {s.name: s for s in all_specs()}
    prim = values[(values["variant"] == "primary")]
    rows: list[dict[str, Any]] = []
    reasons: list[dict[str, Any]] = []
    for name, g in prim.groupby("descriptor", sort=True):
        spec = spec_by[str(name)]
        arm = ARMS[spec.arm]
        for tier, gt in g.groupby("tier"):
            in_primary = (
                gt[gt["layout"].isin(arm.primary_layouts)]
                if tier != "cross_facet"
                else gt
            )
            cv = curves[
                (curves["descriptor"] == name)
                & (curves["variant"] == "primary")
                & (curves["layout_set"] == "primary")
                & (curves["tier"] == tier)
            ]
            row: dict[str, Any] = {
                "descriptor": name,
                "family": spec.family,
                "quantity_kind": spec.quantity_kind,
                "library_tier": spec.library_tier,
                "candidate": spec.candidate,
                "tier": tier,
                "n_roots_all_design_layouts": len(gt),
                "n_computed_all_design_layouts": int(
                    (gt["status"] == "computed").sum()
                ),
                "n_roots_primary_layouts": len(in_primary),
                "n_computed_primary_layouts": int(
                    (in_primary["status"] == "computed").sum()
                ),
                "n_unavailable_primary_layouts": int(
                    (in_primary["status"] == "unavailable").sum()
                ),
                "n_refused_primary_layouts": int(
                    (in_primary["status"] == "refused").sum()
                ),
            }
            for facet, gf in cv.groupby("facet_label"):
                row[f"supported_points@{facet}"] = int(gf["supported"].sum())
                row[f"grid_points@{facet}"] = len(gf)
            rows.append(row)
            bad = in_primary[in_primary["status"] != "computed"]
            if not bad.empty:
                norm = bad["reason"].str.replace(r"surface/[^ ']*", "<key>", regex=True)
                norm = norm.str.replace(r"[-+]?\d+\.\d+(e[-+]?\d+)?", "#", regex=True)
                for (status, reason), n in (
                    bad.assign(r=norm).groupby(["status", "r"]).size().items()
                ):
                    reasons.append(
                        {
                            "descriptor": name,
                            "tier": tier,
                            "status": status,
                            "reason": reason,
                            "n": int(n),
                        }
                    )
    return {
        "coverage": pd.DataFrame(rows),
        "reasons": pd.DataFrame(reasons).sort_values(
            ["descriptor", "n"], ascending=[True, False]
        )
        if reasons
        else pd.DataFrame(columns=["descriptor", "tier", "status", "reason", "n"]),
    }


def library_metadata(curves: pd.DataFrame, repro: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate: definition pointers, coverage, reproducibility.

    Descriptive only. `coverage_ok` is a pre-declared, outcome-blind flag;
    nothing is removed from the library because of it.
    """
    rows: list[dict[str, Any]] = []
    for spec in all_specs():
        if not spec.candidate:
            continue
        arm = ARMS[spec.arm]
        home = arm.tiers[0]
        c = curves[
            (curves["descriptor"] == spec.name)
            & (curves["variant"] == "primary")
            & (curves["layout_set"] == "primary")
            & (curves["tier"] == home)
        ]
        grid = len(arm.x_grid)
        row: dict[str, Any] = {
            "descriptor": spec.name,
            "family": spec.family,
            "quantity_kind": spec.quantity_kind,
            "units": spec.units,
            "arm": spec.arm,
            "library_tier": spec.library_tier,
            "grid_points": grid,
        }
        for facet in (*CORE_FACETS, "facet_balanced"):
            n = int(c.loc[c["facet_label"] == facet, "supported"].sum())
            row[f"supported@{facet}"] = n
        row["coverage_fraction"] = row["supported@facet_balanced"] / grid
        row["coverage_ok"] = bool(row["coverage_fraction"] >= MIN_LIBRARY_COVERAGE)
        r = repro[repro["descriptor"] == spec.name]
        for facet in (*CORE_FACETS, "facet_balanced"):
            rf = r[r["facet_label"] == facet]
            split = rf[rf["check"] == "split_half_layouts"]
            row[f"split_half_pearson@{facet}"] = (
                float(split["pearson"].iloc[0]) if len(split) else NAN
            )
            var = rf[rf["check"] == "variant"]
            row[f"disjoint_variant_min_pearson@{facet}"] = (
                float(var["pearson"].min()) if len(var) else NAN
            )
        for facet in CORE_FACETS:
            eta = r[
                (r["facet_label"] == facet)
                & (r["check"] == "composition_eta2_all_design_layouts")
            ]
            row[f"eta2@{facet}"] = (
                float(eta["eta2"].iloc[0]) if len(eta) and "eta2" in eta else NAN
            )
        rows.append(row)
    return pd.DataFrame(rows)

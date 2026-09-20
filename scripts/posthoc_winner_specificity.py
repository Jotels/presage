from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(".presage_runtime/evaluation_v1")
DESC = Path(".presage_runtime/production_v2/analysis/recipe_descriptors")
OUT = ROOT / "posthoc_winner_specificity"
OUT.mkdir(parents=True, exist_ok=True)

MATRIX = DESC / "experiment_descriptors.csv"
BASIS = DESC / "atomistic_composition_basis.parquet"
OUTCOMES = ROOT / "outcomes/outcomes.csv"

WINNER = "atom__oc25_segregation_energy__spread__k_a1_s0p05__x_abs_charge_C"
ATOM = "atom__oc25_segregation_energy__spread__k_a1_s0p05"
CHARGE = "recipe__abs_charge_C"
BATH = "recipe__bath_x_Mo"
CURVE = "oc25_segregation_energy__spread"

EXPECTED_MATRIX_SHA = "ed809928c2bca58bbe55a33111d52bb13fe526d71cc9ee0ba691b4aa0ba7cea0"
EXPECTED_OUTCOME_SHA = "ec32b1e5f5c1b265cb8523e6c38ea2a671e00acdd4867bdb0ccb04db0c10549c"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

assert sha256(MATRIX) == EXPECTED_MATRIX_SHA
assert sha256(OUTCOMES) == EXPECTED_OUTCOME_SHA

matrix = pd.read_csv(MATRIX)
outcomes = pd.read_csv(OUTCOMES)
basis = pd.read_parquet(BASIS)

frame = matrix[
    ["experiment_id", "campaign", WINNER, ATOM, CHARGE, BATH]
].merge(
    outcomes[["experiment_id", "eta100_mV"]],
    on="experiment_id",
    how="left",
    validate="one_to_one",
)

frame = frame[
    np.isfinite(frame[WINNER])
    & np.isfinite(frame[ATOM])
    & np.isfinite(frame[CHARGE])
    & np.isfinite(frame[BATH])
    & np.isfinite(frame["eta100_mV"])
].copy()

assert len(frame) == 127

def rho(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[mask], y[mask]).statistic)

def partial_rank(y, x, control):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    control = np.asarray(control, float)
    mask = np.isfinite(y) & np.isfinite(x) & np.isfinite(control)
    ry = rankdata(y[mask], method="average")
    rx = rankdata(x[mask], method="average")
    rc = rankdata(control[mask], method="average")
    X = np.column_stack([np.ones(len(rc)), rc])
    by = np.linalg.lstsq(X, ry, rcond=None)[0]
    bx = np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ by
    ex = rx - X @ bx
    return float(np.corrcoef(ey, ex)[0, 1])

support = basis["x_Mo"].to_numpy(float)
curve = basis[CURVE].to_numpy(float)
finite_curve = np.isfinite(curve)

def weighted_curve_for_baths(curve_values):
    out = []
    for b in frame[BATH].to_numpy(float):
        w = np.exp(-0.5 * ((support - b) / 0.05) ** 2)
        w /= w.sum()
        finite = np.isfinite(curve_values)
        coverage = w[finite].sum()
        if coverage < 0.5:
            out.append(np.nan)
        else:
            out.append(np.sum(w[finite] * curve_values[finite]) / coverage)
    return np.asarray(out)

y = frame["eta100_mV"].to_numpy(float)
q = frame[CHARGE].to_numpy(float)
b = frame[BATH].to_numpy(float)
a = frame[ATOM].to_numpy(float)
winner = frame[WINNER].to_numpy(float)

effective_x = weighted_curve_for_baths(support)
constant_curve = np.full_like(curve, np.nan)
constant_curve[finite_curve] = np.nanmean(curve[finite_curve])
constant_weight = weighted_curve_for_baths(constant_curve)

controls = {
    "charge": q,
    "atomistic_component": a,
    "actual_product": winner,
    "charge_x_bath_xMo": q * b,
    "charge_x_effective_xMo": q * effective_x,
    "charge_x_bath_centrality": q * (b * (1.0 - b)),
    "charge_x_constant_atomistic_curve": q * constant_weight,
}

control_rows = []
for name, values in controls.items():
    control_rows.append({
        "descriptor": name,
        "rho_eta100": rho(values, y),
    })

pd.DataFrame(control_rows).to_csv(
    OUT / "matched_control_correlations.csv", index=False
)

partial_atom_given_charge = partial_rank(y, a, q)
partial_charge_given_atom = partial_rank(y, q, a)

campaign_rows = []
for campaign, g in frame.groupby("campaign", sort=True):
    for name, col in [
        ("charge", CHARGE),
        ("atomistic_component", ATOM),
        ("actual_product", WINNER),
    ]:
        campaign_rows.append({
            "campaign": campaign,
            "component": name,
            "n": len(g),
            "rho_eta100": rho(g[col], g["eta100_mV"]),
        })

pd.DataFrame(campaign_rows).to_csv(
    OUT / "per_campaign_correlations.csv", index=False
)

rng = np.random.default_rng(20260932)
finite_positions = np.flatnonzero(finite_curve)
original_values = curve[finite_positions].copy()

n_perm = 10000
null_rhos = np.empty(n_perm)

for i in range(n_perm):
    shuffled = curve.copy()
    shuffled[finite_positions] = rng.permutation(original_values)
    shuffled_atom = weighted_curve_for_baths(shuffled)
    null_rhos[i] = abs(rho(q * shuffled_atom, y))

actual_abs_rho = abs(rho(winner, y))
exceed = int(np.sum(null_rhos >= actual_abs_rho))
descriptive_tail = (1 + exceed) / (n_perm + 1)

np.savez_compressed(
    OUT / "curve_permutation_null.npz",
    abs_rho=null_rhos,
    seed=20260932,
)

control_df = pd.DataFrame(control_rows)

lines = [
    "# Winner specificity analysis",
    "",
    "POST-HOC exploratory diagnostic. The winning descriptor was already selected",
    "before this analysis, so the curve-permutation tail fraction is descriptive",
    "and is NOT a valid confirmatory p-value.",
    "",
    f"Common rows: {len(frame)}",
    "",
    "## Matched controls",
    "",
]

for row in control_rows:
    lines.append(
        f"- {row['descriptor']}: rho_eta100={row['rho_eta100']:+.4f}"
    )

lines += [
    "",
    "## Incremental rank information",
    "",
    f"- partial rho(atomistic component, eta100 | charge) = {partial_atom_given_charge:+.4f}",
    f"- partial rho(charge, eta100 | atomistic component) = {partial_charge_given_atom:+.4f}",
    "",
    "## Atomistic-curve specificity",
    "",
    f"- actual |rho(product, eta100)| = {actual_abs_rho:.4f}",
    f"- shuffled-curve null median = {np.median(null_rhos):.4f}",
    f"- shuffled-curve null 95th percentile = {np.quantile(null_rhos, 0.95):.4f}",
    f"- shuffled-curve null 99th percentile = {np.quantile(null_rhos, 0.99):.4f}",
    f"- shuffled curves >= actual = {exceed} / {n_perm}",
    f"- descriptive tail fraction = {descriptive_tail:.6f}",
    "",
    "## Interpretation guard",
    "",
    "The permutation diagnostic asks whether assigning the SAME ten segregation-",
    "spread values to composition in arbitrary order usually produces an equally",
    "strong charge-modulated association. It does not undo the fact that this",
    "atomistic feature was selected from the larger frozen descriptor library.",
]

(OUT / "winner_specificity_summary.md").write_text("\n".join(lines) + "\n")

print("PRESAGE winner specificity")
print("==========================")
for row in control_rows:
    print(f"{row['descriptor']:36s} {row['rho_eta100']:+.4f}")
print()
print(f"partial rho(atomistic | charge): {partial_atom_given_charge:+.4f}")
print(f"partial rho(charge | atomistic): {partial_charge_given_atom:+.4f}")
print()
print(f"curve-null median |rho|:         {np.median(null_rhos):.4f}")
print(f"curve-null 95% |rho|:            {np.quantile(null_rhos, 0.95):.4f}")
print(f"curve-null 99% |rho|:            {np.quantile(null_rhos, 0.99):.4f}")
print(f"actual |rho|:                    {actual_abs_rho:.4f}")
print(f"shuffled >= actual:              {exceed}/{n_perm}")
print(f"descriptive tail fraction:       {descriptive_tail:.6f}")
print()
print("Per-campaign:")
for row in campaign_rows:
    print(
        f"{row['campaign']:24s} {row['component']:20s} "
        f"n={row['n']:3d} rho={row['rho_eta100']:+.4f}"
    )
print()
print(f"output: {OUT}")

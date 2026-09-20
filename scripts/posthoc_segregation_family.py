from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(".presage_runtime/evaluation_v1")
DESC = Path(".presage_runtime/production_v2/analysis/recipe_descriptors")

matrix = pd.read_csv(DESC / "experiment_descriptors.csv")
assoc = pd.read_csv(ROOT / "evaluation/descriptor_associations.csv")
outcomes = pd.read_csv(ROOT / "outcomes/outcomes.csv")
basis = pd.read_parquet(DESC / "atomistic_composition_basis.parquet")

aggs = ["facet_balanced_mean", "median", "spread", "min", "softmin"]
kernel = "a1_s0p05"
charge = "recipe__abs_charge_C"

frame = matrix.merge(
    outcomes[["experiment_id", "eta100_mV"]],
    on="experiment_id",
    how="left",
    validate="one_to_one",
)

winner = "atom__oc25_segregation_energy__spread__k_a1_s0p05__x_abs_charge_C"
common = np.isfinite(frame[winner]) & np.isfinite(frame["eta100_mV"])
f = frame.loc[common].copy()

def rho(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[m], y[m]).statistic), int(m.sum())

def partial_rank(y, x, control):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    c = np.asarray(control, float)
    m = np.isfinite(y) & np.isfinite(x) & np.isfinite(c)
    ry = rankdata(y[m], method="average")
    rx = rankdata(x[m], method="average")
    rc = rankdata(c[m], method="average")
    X = np.column_stack([np.ones(len(rc)), rc])
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    return float(np.corrcoef(ey, ex)[0, 1]), int(m.sum())

rows = []

for agg in aggs:
    atom = f"atom__oc25_segregation_energy__{agg}__k_{kernel}"
    product = f"{atom}__x_abs_charge_C"

    if atom not in matrix.columns:
        continue

    atom_rho, atom_n = rho(f[atom], f["eta100_mV"])
    atom_charge_rho, _ = rho(f[atom], f[charge])
    partial, partial_n = partial_rank(f["eta100_mV"], f[atom], f[charge])

    product_rho = np.nan
    product_n = 0
    if product in matrix.columns:
        product_rho, product_n = rho(f[product], f["eta100_mV"])

    frozen_atom = assoc.loc[assoc["column_name"] == atom]
    frozen_product = assoc.loc[assoc["column_name"] == product]

    rows.append({
        "aggregation": agg,
        "atom_same127_rho_eta": atom_rho,
        "atom_same127_n": atom_n,
        "atom_rho_charge": atom_charge_rho,
        "partial_atom_given_charge": partial,
        "partial_n": partial_n,
        "product_same127_rho_eta": product_rho,
        "product_same127_n": product_n,
        "frozen_atom_rho_eta": (
            float(frozen_atom["spearman_rho"].iloc[0])
            if len(frozen_atom) else np.nan
        ),
        "frozen_product_rho_eta": (
            float(frozen_product["spearman_rho"].iloc[0])
            if len(frozen_product) else np.nan
        ),
    })

result = pd.DataFrame(rows)
print("SEGREGATION FAMILY")
print("==================")
print(result.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

print()
print("PURE ATOMISTIC CURVES")
print("=====================")

curve_cols = [
    f"oc25_segregation_energy__{agg}"
    for agg in aggs
    if f"oc25_segregation_energy__{agg}" in basis.columns
]

print(
    basis[["x_Mo"] + curve_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:+.4f}"
    )
)

print()
print("BATH-CONDITIONED VALUES AT HISTORICAL QUANTILES")
print("===============================================")

support = basis["x_Mo"].to_numpy(float)
bath = f["recipe__bath_x_Mo"].dropna().to_numpy(float)
qs = np.quantile(bath, [0.10, 0.25, 0.50, 0.75, 0.90])

def weighted(curve, b):
    w = np.exp(-0.5 * ((support - b) / 0.05) ** 2)
    w /= w.sum()
    ok = np.isfinite(curve)
    coverage = w[ok].sum()
    if coverage < 0.5:
        return np.nan
    return float(np.sum(w[ok] * curve[ok]) / coverage)

for b in qs:
    vals = []
    for col in curve_cols:
        vals.append(weighted(basis[col].to_numpy(float), b))
    print(
        f"bath_xMo={b:.4f}  "
        + "  ".join(
            f"{col.split('__')[-1]}={v:+.4f}"
            for col, v in zip(curve_cols, vals)
        )
    )

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(".presage_runtime/evaluation_v1")
DESC = Path(".presage_runtime/production_v2/analysis/recipe_descriptors")
OUT = ROOT / "posthoc_winner_anatomy"
OUT.mkdir(parents=True, exist_ok=True)

MATRIX = DESC / "experiment_descriptors.csv"
BASIS = DESC / "atomistic_composition_basis.parquet"
MANIFEST = DESC / "recipe_descriptor_manifest.json"
OUTCOMES = ROOT / "outcomes/outcomes.csv"

WINNER = "atom__oc25_segregation_energy__spread__k_a1_s0p05__x_abs_charge_C"
ATOM = "atom__oc25_segregation_energy__spread__k_a1_s0p05"
CHARGE = "recipe__abs_charge_C"
BATH = "recipe__bath_x_Mo"
CURRENT = "recipe__current_density_mA_cm2"
TIME = "recipe__deposition_time_s"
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

manifest = json.loads(MANIFEST.read_text())
expected_basis_sha = manifest["output_sha256"]["atomistic_composition_basis.parquet"]
actual_basis_sha = sha256(BASIS)
assert actual_basis_sha == expected_basis_sha, (actual_basis_sha, expected_basis_sha)

matrix = pd.read_csv(MATRIX)
outcomes = pd.read_csv(OUTCOMES)
basis = pd.read_parquet(BASIS)

required = ["experiment_id", "campaign", WINNER, ATOM, CHARGE, BATH, CURRENT, TIME]
missing = [c for c in required if c not in matrix.columns]
assert not missing, missing
assert CURVE in basis.columns
assert "x_Mo" in basis.columns

frame = matrix[required].merge(
    outcomes[["experiment_id", "eta100_mV", "status"]],
    on="experiment_id",
    how="left",
    validate="one_to_one",
)

common = frame[np.isfinite(frame[WINNER]) & np.isfinite(frame["eta100_mV"])].copy()
assert len(common) == 127, len(common)

support = basis["x_Mo"].to_numpy(float)
curve = basis[CURVE].to_numpy(float)

def reconstruct_atom(b):
    if not np.isfinite(b):
        return np.nan
    b = float(np.clip(b, 1e-6, 1 - 1e-6))
    mu = b
    w = np.exp(-0.5 * ((support - mu) / 0.05) ** 2)
    w = w / w.sum()
    finite = np.isfinite(curve)
    coverage = w[finite].sum()
    if coverage < 0.5:
        return np.nan
    return float(np.sum(w[finite] * curve[finite]) / coverage)

common["atom_reconstructed"] = common[BATH].map(reconstruct_atom)
common["winner_reconstructed"] = common["atom_reconstructed"] * common[CHARGE]

atom_err = np.nanmax(np.abs(common["atom_reconstructed"] - common[ATOM]))
winner_err = np.nanmax(np.abs(common["winner_reconstructed"] - common[WINNER]))

def rho(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    r = spearmanr(np.asarray(x)[mask], np.asarray(y)[mask]).statistic
    return float(r), int(mask.sum())

components = {
    "bath_x_Mo": BATH,
    "abs_charge_C": CHARGE,
    "current_density": CURRENT,
    "deposition_time": TIME,
    "weighted_segregation_spread": ATOM,
    "full_winner": WINNER,
}

rows = []
for label, col in components.items():
    r, n = rho(common[col].to_numpy(float), common["eta100_mV"].to_numpy(float))
    rows.append({"component": label, "column": col, "rho_eta100": r, "n": n})

component_stats = pd.DataFrame(rows)
component_stats.to_csv(OUT / "component_eta100_correlations.csv", index=False)

corr_cols = [BATH, CHARGE, CURRENT, TIME, ATOM, WINNER, "eta100_mV"]
corr = common[corr_cols].corr(method="spearman")
corr.to_csv(OUT / "component_spearman_matrix.csv")

r_atom_charge, n_atom_charge = rho(common[ATOM], common[CHARGE])
r_product_atom, _ = rho(common[WINNER], common[ATOM])
r_product_charge, _ = rho(common[WINNER], common[CHARGE])

rho_atom = float(component_stats.loc[component_stats.component == "weighted_segregation_spread", "rho_eta100"].iloc[0])
rho_charge = float(component_stats.loc[component_stats.component == "abs_charge_C", "rho_eta100"].iloc[0])
rho_winner = float(component_stats.loc[component_stats.component == "full_winner", "rho_eta100"].iloc[0])
uplift = abs(rho_winner) - max(abs(rho_atom), abs(rho_charge))

points = common[
    ["experiment_id", "campaign", BATH, CHARGE, CURRENT, TIME, ATOM, WINNER, "eta100_mV"]
].copy()
points.to_csv(OUT / "winner_anatomy_points.csv", index=False)

basis[["x_Mo", CURVE]].to_csv(OUT / "segregation_spread_composition_curve.csv", index=False)

def scatter(col, xlabel, filename):
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for campaign, g in common.groupby("campaign", sort=True):
        ax.scatter(g[col], g["eta100_mV"], s=32, alpha=0.75, label=campaign)
    r, n = rho(common[col], common["eta100_mV"])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("eta100 (mV)")
    ax.set_title(f"Spearman rho = {r:.3f}, n = {n}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"{filename}.png", dpi=220)
    fig.savefig(OUT / f"{filename}.pdf")
    plt.close(fig)

scatter(CHARGE, "|Q| deposited charge (C)", "charge_vs_eta100")
scatter(ATOM, "Bath-conditioned OC25 segregation-energy spread (eV)", "weighted_segspread_vs_eta100")
scatter(BATH, "Bath Mo fraction", "bath_xMo_vs_eta100")
scatter(WINNER, "Segregation spread × |Q| (eV·C)", "winner_vs_eta100")

fig, ax = plt.subplots(figsize=(6.2, 4.8))
finite_curve = np.isfinite(curve)
ax.plot(support[finite_curve], curve[finite_curve], marker="o")
ax.set_xlabel("Nominal atomistic x_Mo")
ax.set_ylabel("OC25 segregation-energy spread (eV)")
ax.set_title("Pure atomistic curve underlying the winning descriptor")
fig.tight_layout()
fig.savefig(OUT / "segregation_spread_vs_composition.png", dpi=220)
fig.savefig(OUT / "segregation_spread_vs_composition.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 5.0))
sc = ax.scatter(
    common[CHARGE],
    common[ATOM],
    c=common["eta100_mV"],
    s=38,
    alpha=0.8,
)
ax.set_xlabel("|Q| deposited charge (C)")
ax.set_ylabel("Bath-conditioned segregation-energy spread (eV)")
ax.set_title("Two factors of the winning descriptor")
cb = fig.colorbar(sc, ax=ax)
cb.set_label("eta100 (mV)")
fig.tight_layout()
fig.savefig(OUT / "charge_x_atomistic_colored_by_eta100.png", dpi=220)
fig.savefig(OUT / "charge_x_atomistic_colored_by_eta100.pdf")
plt.close(fig)

finite_values = basis.loc[np.isfinite(basis[CURVE]), ["x_Mo", CURVE]]
curve_min = finite_values.loc[finite_values[CURVE].idxmin()]
curve_max = finite_values.loc[finite_values[CURVE].idxmax()]

lines = [
    "# PRESAGE winner anatomy",
    "",
    "POST-HOC exploratory analysis. No new descriptor was constructed or tested.",
    "",
    f"Common winner/outcome rows: {len(common)}",
    f"Atom-component reconstruction max abs error: {atom_err:.3e}",
    f"Winner product reconstruction max abs error: {winner_err:.3e}",
    "",
    "## Same-row Spearman correlations with eta100",
    "",
]
for row in rows:
    lines.append(f"- {row['component']}: rho={row['rho_eta100']:+.4f}, n={row['n']}")

lines += [
    "",
    "## Decomposition",
    "",
    f"- rho(atomistic component, charge) = {r_atom_charge:+.4f} (n={n_atom_charge})",
    f"- rho(product, atomistic component) = {r_product_atom:+.4f}",
    f"- rho(product, charge) = {r_product_charge:+.4f}",
    f"- |rho| uplift of product over stronger individual factor = {uplift:+.4f}",
    "",
    "## Pure atomistic composition curve",
    "",
    f"- finite support points: {len(finite_values)}",
    f"- minimum spread: {curve_min[CURVE]:.6g} eV at x_Mo={curve_min['x_Mo']:.3f}",
    f"- maximum spread: {curve_max[CURVE]:.6g} eV at x_Mo={curve_max['x_Mo']:.3f}",
    "",
    "The experiment-level atomistic component is the alpha=1, sigma=0.05",
    "Gaussian-weighted average of this fixed composition curve, centered on",
    "each experiment's bath Mo fraction. The final winner multiplies that",
    "quantity by absolute deposited charge.",
]

(OUT / "winner_anatomy_summary.md").write_text("\n".join(lines) + "\n")

print("PRESAGE winner anatomy")
print("======================")
print(f"common rows:                    {len(common)}")
print(f"rho(atomistic, eta100):         {rho_atom:+.4f}")
print(f"rho(charge, eta100):            {rho_charge:+.4f}")
print(f"rho(product, eta100):           {rho_winner:+.4f}")
print(f"product |rho| uplift:           {uplift:+.4f}")
print(f"rho(atomistic, charge):         {r_atom_charge:+.4f}")
print(f"rho(product, atomistic):        {r_product_atom:+.4f}")
print(f"rho(product, charge):           {r_product_charge:+.4f}")
print(f"atom reconstruction max error:  {atom_err:.3e}")
print(f"product reconstruction error:   {winner_err:.3e}")
print(f"curve support points:           {len(finite_values)}")
print(f"curve min: {curve_min[CURVE]:.6g} eV at x_Mo={curve_min['x_Mo']:.3f}")
print(f"curve max: {curve_max[CURVE]:.6g} eV at x_Mo={curve_max['x_Mo']:.3f}")
print(f"output: {OUT}")

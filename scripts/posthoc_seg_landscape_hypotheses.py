from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(".presage_runtime/evaluation_v1")
DESC = Path(".presage_runtime/production_v2")
OUT = ROOT / "posthoc_seg_landscape_hypotheses"
OUT.mkdir(parents=True, exist_ok=True)

SF = DESC / "results/descriptors/descriptors.csv"
MATRIX = DESC / "analysis/recipe_descriptors/experiment_descriptors.csv"
OUTCOMES = ROOT / "outcomes/outcomes.csv"

WINNER = "atom__oc25_segregation_energy__spread__k_a1_s0p05__x_abs_charge_C"
ATOM_OLD = "atom__oc25_segregation_energy__spread__k_a1_s0p05"
CHARGE = "recipe__abs_charge_C"
BATH = "recipe__bath_x_Mo"

assert hashlib.sha256(SF.read_bytes()).hexdigest() == \
    "b6bcfd4b123bd648eaa0a3c33a83931bba7047713d686d048838939b89173b57"
assert hashlib.sha256(MATRIX.read_bytes()).hexdigest() == \
    "ed809928c2bca58bbe55a33111d52bb13fe526d71cc9ee0ba691b4aa0ba7cea0"
assert hashlib.sha256(OUTCOMES.read_bytes()).hexdigest() == \
    "ec32b1e5f5c1b265cb8523e6c38ea2a671e00acdd4867bdb0ccb04db0c10549c"

sf = pd.read_csv(SF)
m = pd.read_csv(MATRIX)
y = pd.read_csv(OUTCOMES)[["experiment_id", "eta100_mV"]]

seg = sf[
    (sf.descriptor_name == "oc25_segregation_energy_eV")
    & (sf.status == "computed")
].copy()

seg["value"] = pd.to_numeric(seg["value"], errors="coerce")
seg["nominal_x_Mo"] = pd.to_numeric(seg["nominal_x_Mo"], errors="coerce")
seg = seg[np.isfinite(seg.value) & np.isfinite(seg.nominal_x_Mo)]

support = np.arange(0.0, 0.5001, 0.05)

def composition_stats(x):
    g = seg[seg.nominal_x_Mo == x]
    if g.empty:
        return [np.nan] * 4

    v = g.value.to_numpy(float)

    within = []
    if "facet_label" in g.columns:
        for _, fg in g.groupby("facet_label"):
            fv = fg.value.to_numpy(float)
            if len(fv) >= 2:
                within.append(np.std(fv, ddof=0))

    return [
        np.max(v),
        np.max(v) - np.min(v),
        np.mean(within) if within else np.nan,
        np.mean(v > 0),
    ]

curve = pd.DataFrame(
    [composition_stats(float(x)) for x in support],
    index=support,
    columns=[
        "upper_penalty",
        "energetic_span",
        "within_facet_dispersion",
        "uphill_fraction",
    ],
)

curve.index.name = "x_Mo"
curve.to_csv(OUT / "v2_atomistic_hypothesis_curves.csv")

frame = m[
    ["experiment_id", "campaign", WINNER, ATOM_OLD, CHARGE, BATH]
].merge(y, on="experiment_id", validate="one_to_one")

common = (
    np.isfinite(frame[WINNER])
    & np.isfinite(frame[CHARGE])
    & np.isfinite(frame[BATH])
    & np.isfinite(frame.eta100_mV)
)
frame = frame.loc[common].copy()
assert len(frame) == 127

def weighted(values, bath):
    w = np.exp(-0.5 * ((support - bath) / 0.05) ** 2)
    w /= w.sum()
    ok = np.isfinite(values)
    coverage = w[ok].sum()
    if coverage < 0.5:
        return np.nan
    return float(np.sum(w[ok] * values[ok]) / coverage)

def rho(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic), int(ok.sum())

def partial_rank(yv, xv, control):
    yv = np.asarray(yv, float)
    xv = np.asarray(xv, float)
    control = np.asarray(control, float)
    ok = np.isfinite(yv) & np.isfinite(xv) & np.isfinite(control)

    ry = rankdata(yv[ok], method="average")
    rx = rankdata(xv[ok], method="average")
    rc = rankdata(control[ok], method="average")

    X = np.column_stack([np.ones(len(rc)), rc])
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]

    return float(np.corrcoef(ey, ex)[0, 1])

results = []

for name in curve.columns:
    values = curve[name].to_numpy(float)

    atom = np.array([
        weighted(values, b)
        for b in frame[BATH].to_numpy(float)
    ])

    product = atom * frame[CHARGE].to_numpy(float)

    ra, n = rho(atom, frame.eta100_mV)
    rp, _ = rho(product, frame.eta100_mV)
    rq, _ = rho(atom, frame[CHARGE])
    partial = partial_rank(frame.eta100_mV, atom, frame[CHARGE])
    rw, _ = rho(product, frame[WINNER])

    results.append({
        "hypothesis": name,
        "rho_atom_eta": ra,
        "rho_atom_charge": rq,
        "partial_atom_eta_given_charge": partial,
        "rho_product_eta": rp,
        "rho_product_original_winner": rw,
        "n": n,
    })

old_atom_rho, _ = rho(frame[ATOM_OLD], frame.eta100_mV)
old_product_rho, _ = rho(frame[WINNER], frame.eta100_mV)
old_partial = partial_rank(
    frame.eta100_mV, frame[ATOM_OLD], frame[CHARGE]
)

result = pd.DataFrame(results)
result.to_csv(OUT / "v2_hypothesis_results.csv", index=False)

print("SEGREGATION-LANDSCAPE V2 HYPOTHESES")
print("====================================")
print(f"original spread atom rho:        {old_atom_rho:+.4f}")
print(f"original spread partial|charge:  {old_partial:+.4f}")
print(f"original spread x charge rho:    {old_product_rho:+.4f}")
print()
print(result.to_string(index=False, float_format=lambda z: f"{z:+.4f}"))
print()
print("IMPORTANT: all v2 quantities are outcome-inspired post-hoc hypotheses.")
print("Their correlations on these 127 experiments are development diagnostics,")
print("not validation and not new confirmatory evidence.")
print(f"output: {OUT}")

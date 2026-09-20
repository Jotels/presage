from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(".presage_runtime/evaluation_v1")
OUT = ROOT / "final_figures"
OUT.mkdir(parents=True, exist_ok=True)

ANATOMY = ROOT / "posthoc_winner_anatomy"
CV = ROOT / "posthoc_nested_cv_common_ab"

points = pd.read_csv(ANATOMY / "winner_anatomy_points.csv")
curve = pd.read_csv(ANATOMY / "segregation_spread_composition_curve.csv")
cv = pd.read_csv(CV / "nested_cv_repeat_summary.csv")

ATOM = "atom__oc25_segregation_energy__spread__k_a1_s0p05"
CHARGE = "recipe__abs_charge_C"
WINNER = "atom__oc25_segregation_energy__spread__k_a1_s0p05__x_abs_charge_C"
Y = "eta100_mV"

def rho(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok]).statistic), int(ok.sum())

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
})

fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6), constrained_layout=True)

ax = axes[0, 0]
ax.plot(
    curve["x_Mo"],
    curve["oc25_segregation_energy__spread"],
    marker="o",
)
ax.axvspan(0.25, 0.35, alpha=0.10)
ax.text(
    0.30,
    3.30,
    "peak segregation-\nenergy dispersion",
    ha="center",
    va="center",
)
ax.set_xlabel(r"Nominal atomistic $x_{\mathrm{Mo}}$")
ax.set_ylabel("Segregation-energy dispersion (eV)")
ax.set_title("A. Atomistic segregation-energy landscape")

campaigns = sorted(points["campaign"].dropna().unique())

def campaign_scatter(ax, xcol, xlabel, title):
    for campaign in campaigns:
        g = points[points["campaign"] == campaign]
        ax.scatter(
            g[xcol],
            g[Y],
            s=28,
            alpha=0.75,
            label=campaign,
        )
    r, n = rho(points[xcol], points[Y])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\eta_{100}$ (mV)")
    ax.set_title(f"{title}\nSpearman $\\rho={r:+.3f}$, n={n}")

campaign_scatter(
    axes[0, 1],
    CHARGE,
    r"Deposited charge $|Q|$ (C)",
    "B. Recipe dose alone",
)

campaign_scatter(
    axes[1, 0],
    ATOM,
    "Bath-conditioned segregation-energy dispersion (eV)",
    "C. Atomistic surface-ordering signal alone",
)

campaign_scatter(
    axes[1, 1],
    WINNER,
    r"Segregation-energy dispersion $\times |Q|$ (eV C)",
    "D. Combined atomistic × recipe descriptor",
)

axes[0, 1].legend(frameon=False)

fig.savefig(OUT / "figure1_winner_anatomy.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure1_winner_anatomy.png", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), constrained_layout=True)

YLIM = (0.70, 0.84)

ax = axes[0]
for _, row in cv.iterrows():
    ax.plot(
        [0, 1],
        [row["rho_a_common_ab"], row["rho_b_common_ab"]],
        marker="o",
        alpha=0.55,
    )

ax.set_xticks([0, 1])
ax.set_xticklabels([
    "Recipe-only\nsingle descriptor",
    "Unrestricted\nsingle descriptor",
])
ax.set_ylim(*YLIM)
ax.set_ylabel(r"Held-out Spearman $\rho$")
ax.set_title("A. Unrestricted selection vs recipe-only")
ax.text(
    0.5,
    0.035,
    f"median Δ = {cv['delta_b_minus_a_common'].median():+.3f}\n"
    f"B > A in {(cv['delta_b_minus_a_common'] > 0).sum()}/{len(cv)} repeats\n"
    "atomistic winner selected in 46/50 folds",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
)

ax = axes[1]
for _, row in cv.iterrows():
    ax.plot(
        [0, 1],
        [row["rho_b_common"], row["rho_c_common"]],
        marker="o",
        alpha=0.55,
    )

ax.set_xticks([0, 1])
ax.set_xticklabels([
    "Single descriptor",
    "+ second descriptor",
])
ax.set_ylim(*YLIM)
ax.set_ylabel(r"Held-out Spearman $\rho$")
ax.set_title("B. Does a second descriptor add information?")
ax.text(
    0.5,
    0.035,
    f"median Δ = {cv['delta_b_c_common'].median():+.3f}\n"
    f"C > B in {(cv['delta_b_c_common'] > 0).sum()}/{len(cv)} repeats",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
)

fig.savefig(OUT / "figure2_nested_cv.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure2_nested_cv.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("FINAL FIGURES")
print("=============")
for p in sorted(OUT.iterdir()):
    print(p)

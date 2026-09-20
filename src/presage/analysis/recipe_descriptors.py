"""The label-blind recipe-physics descriptor factory.

    atomistic basis d_k(s)
        -> composition aggregation A_k(x_Mo)
        -> bath accessibility     A_k(r)
        -> recipe operators       D_kq(r)
        -> a frozen experiments x descriptors matrix

THIS IS A DESCRIPTOR FACTORY, NOT A PREDICTOR. No coefficient is fitted, no
model is trained, no column is selected, and no experimental outcome is read
-- the factory is frozen BEFORE `eta_100` is unsealed, which is the only
reason the evaluation stage that follows can mean anything.

THE COMPOSITION PROBLEM, STATED HONESTLY. There is no measured deposited-film
composition for any of the 185 historical runs. Bath chemistry is the only
bridge, and bath Mo fraction is NOT film Mo fraction. So no single film
composition is ever assumed: every atomistic quantity is integrated over the
candidate deposited-film support under a declared FAMILY of accessibility
kernels -- suppressed, direct and enhanced Mo incorporation, at four widths,
plus a uniform negative control. The spread across that family is the
uncertainty, made explicit instead of hidden in a point estimate.

BREADTH WITHOUT A CARTESIAN EXPLOSION. Every operator here is predeclared and
carries a registry entry with its formula and rationale. There are no
arbitrary powers, no all-pairs products, and no generic polynomial
expansion: interactions are restricted to the process scalars that are
physically plausible for each atomistic group, and joint scores exist only
where both factors have a named physical role.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from presage.analysis.atomistic_basis import (
    SOFTMIN_T_K,
    CompositionBasis,
    THERMONEUTRAL_TAU_eV,
    atomistic_base_features,
    build_composition_basis,
)
from presage.analysis.recipe_inputs import (
    RECIPE_COLUMN_ALLOWLIST,
    TEMPERATURE_PREFERENCE,
    TIME_PREFERENCE,
    ARRHENIUS_BARRIERS_eV,
    BOLTZMANN_eV_per_K,
    RecipeVariables,
    load_recipe_table,
    resolve_recipe_variables,
)
from presage.ingest.hashing import sha256_file

RECIPE_DESCRIPTOR_SCHEMA_VERSION = 1

# --- FIXED, PREDECLARED PHYSICS GRIDS -------------------------------------
# None of these is fitted. They are hypothesis probes, chosen before any
# outcome was available and frozen here so the evaluation stage inherits a
# fixed multiple-comparison burden rather than a negotiable one.

# Mo incorporation odds multiplier. 1.0 is the direct bath-centred case.
ALPHA_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
# Accessibility widths over the candidate film composition support.
SIGMA_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.35)
SIGMA_MEANING = {
    0.05: "relatively strong composition linkage",
    0.10: "moderate linkage",
    0.20: "weak linkage",
    0.35: "very weak linkage",
}

# A kernel that puts most of its mass on compositions where the atomistic
# quantity was never computed does not describe those compositions. Below
# this covered weight the descriptor is null rather than silently standing
# for a distant composition.
MIN_KERNEL_COVERAGE = 0.5

# Keeps odds() finite at b = 0 and b = 1.
BATH_ODDS_CLIP = 1e-6

# Interactions do not need the full kernel family: asking "does the process
# modulate this atomistic quantity" under all 21 composition hypotheses
# multiplies the search burden without adding physics. This declared subset
# keeps the uniform control, the whole direct-bath width ladder, and the two
# extreme incorporation hypotheses at the moderate width.
INTERACTION_KERNEL_RULE = (
    "uniform control + alpha=1.0 at every sigma + alpha in {0.25, 4.0} at "
    "sigma=0.10"
)

HARD_DESCRIPTOR_CAP = 20_000

IDENTITY_COLUMNS = ("experiment_id", "campaign")


class DescriptorContractError(RuntimeError):
    """A declared contract rule was violated. Never continued through."""


# --- Composition accessibility kernels ------------------------------------


@dataclass(frozen=True)
class CompositionKernel:
    key: str
    family: str
    alpha: float | None
    sigma: float | None
    is_control: bool
    rationale: str


def _tag(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def composition_kernels() -> tuple[CompositionKernel, ...]:
    """The declared accessibility hypotheses. None is claimed to be right."""
    kernels = [
        CompositionKernel(
            key="uniform",
            family="uniform",
            alpha=None,
            sigma=None,
            is_control=True,
            rationale=(
                "NEGATIVE CONTROL: every candidate film composition weighted "
                "equally, so the descriptor carries no bath information at "
                "all. Anything that only works here is not composition physics"
            ),
        )
    ]
    for alpha in ALPHA_GRID:
        if alpha < 1.0:
            family = "mo_suppressed_incorporation"
        elif alpha > 1.0:
            family = "mo_enhanced_incorporation"
        else:
            family = "bath_centered"
        for sigma in SIGMA_GRID:
            kernels.append(
                CompositionKernel(
                    key=f"a{_tag(alpha)}_s{_tag(sigma)}",
                    family=family,
                    alpha=alpha,
                    sigma=sigma,
                    is_control=False,
                    rationale=(
                        f"Gaussian accessibility of width {sigma} "
                        f"({SIGMA_MEANING[sigma]}) about the film composition "
                        f"whose odds are {alpha}x the bath Mo odds"
                    ),
                )
            )
    return tuple(kernels)


def interaction_kernels() -> tuple[CompositionKernel, ...]:
    """The reduced kernel set interactions are formed over."""
    chosen = []
    for kernel in composition_kernels():
        if kernel.family == "uniform":
            chosen.append(kernel)
        elif kernel.alpha == 1.0:
            chosen.append(kernel)
        elif kernel.alpha in (0.25, 4.0) and kernel.sigma == 0.10:
            chosen.append(kernel)
    return tuple(chosen)


def incorporation_centre(bath_x_mo: float, alpha: float) -> float:
    """Film composition whose Mo odds are `alpha` times the bath's.

        odds(mu) = alpha * odds(b),  odds(p) = p / (1 - p)

    `b` is clipped away from 0 and 1 so the odds stay finite; alpha = 1
    returns the bath fraction itself.
    """
    if not np.isfinite(bath_x_mo):
        return float("nan")
    b = float(np.clip(bath_x_mo, BATH_ODDS_CLIP, 1.0 - BATH_ODDS_CLIP))
    odds = alpha * (b / (1.0 - b))
    return float(odds / (1.0 + odds))


def kernel_weights(
    kernel: CompositionKernel, bath_x_mo: float, support: np.ndarray
) -> np.ndarray:
    """Normalized accessibility weights over the candidate support."""
    if kernel.family == "uniform":
        return np.full(support.shape, 1.0 / support.size)
    if not np.isfinite(bath_x_mo):
        return np.full(support.shape, np.nan)
    assert kernel.alpha is not None and kernel.sigma is not None
    mu = incorporation_centre(bath_x_mo, kernel.alpha)
    exponent = -0.5 * ((support - mu) / kernel.sigma) ** 2
    # Shift before exponentiating so a centre far outside the support does
    # not underflow the whole vector to zero.
    weights = np.exp(exponent - exponent.max())
    total = weights.sum()
    if not np.isfinite(total) or total <= 0.0:
        return np.full(support.shape, np.nan)
    return np.asarray(weights / total, dtype=float)


# --- Recipe scalars and process composites --------------------------------


@dataclass(frozen=True)
class RecipeScalar:
    key: str
    values: pd.Series
    units: str
    formula: str
    rationale: str
    group: str


def _safe_log(values: pd.Series) -> pd.Series:
    """Natural log, defined only where the argument is strictly positive."""
    positive = values.where(values > 0.0)
    return np.log(positive)


def recipe_scalars(variables: pd.DataFrame) -> dict[str, RecipeScalar]:
    """Transparent recipe-only physical scalars. Also the control family."""
    out: dict[str, RecipeScalar] = {}

    def add(
        key: str,
        values: pd.Series,
        units: str,
        formula: str,
        rationale: str,
        group: str,
    ) -> None:
        out[key] = RecipeScalar(
            key=key,
            values=pd.Series(values, index=variables.index, dtype=float),
            units=units,
            formula=formula,
            rationale=rationale,
            group=group,
        )

    temperature = variables["deposition_T_K"]
    current = variables["current_density_mA_cm2"]
    voltage = variables["deposition_voltage_V"]
    time_s = variables["deposition_time_s"]
    charge = variables["applied_charge_C"].abs()

    add("bath_x_Mo", variables["bath_x_Mo"], "fraction",
        "n_Mo_precursor / (n_Ni_precursor + n_Mo_precursor)",
        "bath Mo fraction; a PRECURSOR ratio, not a measured film composition",
        "bath")
    add("bath_total_metal_mol_L", variables["bath_total_metal_mol_L"], "mol/L",
        "c(NiSO4) + c(Na2MoO4)", "total metal precursor availability", "bath")
    add("bath_H2SO4_mol_L", variables["bath_H2SO4_mol_L"], "mol/L",
        "c(H2SO4)", "bath acidity; competes with metal reduction", "bath")

    add("deposition_T_K", temperature, "K", "T", "realized deposition "
        "temperature; see the manifest for the source/fallback rule", "thermal")
    add("inverse_temperature_1_per_K", 1.0 / temperature.where(temperature > 0),
        "1/K", "1 / T", "the natural Arrhenius abscissa", "thermal")
    kt = BOLTZMANN_eV_per_K * temperature.where(temperature > 0)
    for barrier in ARRHENIUS_BARRIERS_eV:
        add(
            f"arrhenius_mobility_Ea{_tag(barrier)}",
            np.exp(-barrier / kt),
            "dimensionless",
            f"exp(-{barrier} eV / (k_B T))",
            f"adatom mobility probe at a FIXED {barrier} eV barrier; a "
            "hypothesis probe, never a fitted activation energy",
            "thermal",
        )

    add("current_density_mA_cm2", current, "mA/cm^2", "j",
        "galvanostatic arrival rate of reducing charge", "drive")
    add("log_current_density", _safe_log(current), "ln(mA/cm^2)", "ln(j)",
        "log arrival rate, defined only for j > 0", "drive")

    add("deposition_voltage_V", voltage, "V", "median cell voltage",
        "realized deposition cell voltage in the LEGACY PROCESS sign "
        "convention. NOT a catalytic operating potential and never inserted "
        "into an OC25 energy", "drive")
    add("abs_deposition_voltage_V", voltage.abs(), "V", "|U|",
        "voltage magnitude, sign convention removed", "drive")
    add("deposition_voltage_drift_V_per_s",
        variables["deposition_voltage_drift_V_per_s"], "V/s", "dU/dt",
        "monotonic drift over the deposition: electrode evolution", "drive")
    add("abs_deposition_voltage_drift_V_per_s",
        variables["deposition_voltage_drift_V_per_s"].abs(), "V/s", "|dU/dt|",
        "drift magnitude", "drive")
    add("deposition_voltage_excursion_V",
        variables["deposition_voltage_excursion_V"], "V", "std(U)",
        "voltage instability, distinct from monotonic drift", "drive")

    add("deposition_time_s", time_s, "s", "t", "deposition duration", "dose")
    add("log_deposition_time_s", _safe_log(time_s), "ln(s)", "ln(t)",
        "log duration", "dose")
    add("abs_charge_C", charge, "C", "|Q|", "integrated deposition charge",
        "dose")
    add("log_abs_charge_C", _safe_log(charge), "ln(C)", "ln|Q|",
        "log charge", "dose")

    # --- process composites ------------------------------------------
    for barrier in ARRHENIUS_BARRIERS_eV:
        mobility = out[f"arrhenius_mobility_Ea{_tag(barrier)}"].values
        add(f"mobility_dose_proxy_Ea{_tag(barrier)}", time_s * mobility,
            "s", f"t * exp(-{barrier} eV / k_B T)",
            "how much thermally activated rearrangement the film had time "
            "for; a literal product, not a mechanism", "composite")
        add(f"charge_weighted_mobility_proxy_Ea{_tag(barrier)}",
            charge * mobility, "C", f"|Q| * exp(-{barrier} eV / k_B T)",
            "rearrangement opportunity per unit deposited charge", "composite")
        add(f"mobility_to_arrival_proxy_Ea{_tag(barrier)}",
            mobility / current.where(current > 0), "cm^2/mA",
            f"exp(-{barrier} eV / k_B T) / j",
            "rearrangement rate relative to arrival rate", "composite")
        add(f"burial_to_mobility_proxy_Ea{_tag(barrier)}",
            current.where(current > 0) / mobility, "mA/cm^2",
            f"j / exp(-{barrier} eV / k_B T)",
            "arrival rate relative to rearrangement rate: how fast an atom "
            "is buried before it can move", "composite")

    add("electrical_throughput_proxy", current * time_s, "mA*s/cm^2", "j * t",
        "areal charge throughput", "composite")
    add("charge_voltage_throughput_proxy", charge * voltage.abs(), "C*V",
        "|Q| * |U|", "electrical work scale of the deposition", "composite")
    add("power_density_proxy", current * voltage.abs(), "mA*V/cm^2", "j * |U|",
        "areal electrical power scale", "composite")
    return out


# --- Which process scalars may touch which atomistic group ----------------
# Declared per physical group. `abs_deposition_voltage_V` appears ONLY for a
# purely geometric group: multiplying a distance by a cell voltage is a
# process-scaled geometry, but multiplying an OC25 reaction energy by one
# would be the start of a fake CHE term.

GROUP_INTERACTION_SCALARS: dict[str, tuple[str, ...]] = {
    "packing": (
        "arrhenius_mobility_Ea0p25", "arrhenius_mobility_Ea1",
        "burial_to_mobility_proxy_Ea0p25", "abs_charge_C", "deposition_time_s",
    ),
    "local_chemistry": (
        "arrhenius_mobility_Ea0p25", "arrhenius_mobility_Ea1",
        "burial_to_mobility_proxy_Ea0p25", "abs_charge_C", "deposition_time_s",
    ),
    "metastability": (
        "arrhenius_mobility_Ea0p25", "arrhenius_mobility_Ea1",
        "mobility_dose_proxy_Ea0p25", "burial_to_mobility_proxy_Ea0p25",
        "burial_to_mobility_proxy_Ea1",
    ),
    "bulk_stability": (
        "arrhenius_mobility_Ea0p25", "arrhenius_mobility_Ea1",
        "mobility_dose_proxy_Ea1",
    ),
    "surface_composition": (
        "arrhenius_mobility_Ea0p25", "arrhenius_mobility_Ea1",
        "current_density_mA_cm2", "abs_charge_C",
    ),
    "surface_morphology": (
        "arrhenius_mobility_Ea0p25", "arrhenius_mobility_Ea1",
        "current_density_mA_cm2", "abs_charge_C",
    ),
    "surface_energetics": (
        "arrhenius_mobility_Ea0p25", "arrhenius_mobility_Ea1",
        "current_density_mA_cm2", "abs_charge_C",
    ),
    "reconstruction": (
        "arrhenius_mobility_Ea0p25", "burial_to_mobility_proxy_Ea0p25",
        "abs_charge_C", "deposition_time_s",
    ),
    "her_reaction": (
        "arrhenius_mobility_Ea0p25", "current_density_mA_cm2",
        "deposition_time_s",
    ),
    "adsorbate_geometry": (
        "arrhenius_mobility_Ea0p25", "current_density_mA_cm2",
        "abs_deposition_voltage_V",
    ),
}

GROUP_INTERACTION_RATIONALE: dict[str, str] = {
    "packing": "packing is set by how far an arriving atom can move before "
    "the next layer buries it",
    "local_chemistry": "local ordering needs the same mobility-vs-burial "
    "competition",
    "metastability": "trapped metastability is precisely what fast burial "
    "and low mobility preserve",
    "bulk_stability": "thermodynamic preference only expresses itself if "
    "the film had thermal budget to reach it",
    "surface_composition": "surface enrichment is a diffusion process "
    "competing with deposition flux",
    "surface_morphology": "corrugation is set by the same competition",
    "surface_energetics": "which surface wins depends on mobility and flux",
    "reconstruction": "reconstruction amplitude scales with thermal budget "
    "and with how much material was laid down",
    "her_reaction": "how much catalytic surface of this kind the process "
    "produced; the deposition voltage is deliberately excluded so no OC25 "
    "energy ever meets an applied potential",
    "adsorbate_geometry": "adsorbate geometry is a distance, so scaling it "
    "by an electrical process scalar stays dimensionally a geometry",
}

# --- Which atomistic quantities may be MULTIPLIED at all -------------------

# Safety classes whose value carries an unknown ADDITIVE reference offset.
#
#     A(r) = A_physical(r) + C,   C unknown but constant within the group
#
# That constant is harmless under direct comparison or ranking, and harmless
# under translation-equivariant aggregation within one group -- which is why
# these descriptors are perfectly usable on their own. It stops being
# harmless the moment the value is MULTIPLIED by anything that varies across
# experiments:
#
#     A(r) * g(r) = A_physical(r) * g(r)  +  C * g(r)
#
# The second term is pure unknown reference masquerading as recipe physics,
# and it moves from experiment to experiment because g(r) does. So a
# relative-only curve is allowed to stand alone and nothing more.
#
# Keyed by SAFETY CLASS rather than by feature name, so any base feature
# added later inherits the protection automatically.
MULTIPLICATION_UNSAFE_SAFETY_CLASSES: frozenset[str] = frozenset({"relative_only"})

MULTIPLICATION_EXCLUSION_REASON = (
    "an unknown additive reference offset is invariant under comparison and "
    "under translation-equivariant aggregation, but multiplying by a "
    "recipe-dependent factor turns that constant into a spurious "
    "experiment-dependent term"
)


def multiplication_safe(safety_class: str | None) -> bool:
    """May this quantity be multiplied by a recipe-dependent factor?"""
    return str(safety_class) not in MULTIPLICATION_UNSAFE_SAFETY_CLASSES


# Excess energies above a same-composition reference, where exp(-E/kT) is a
# legitimate relative accessibility rather than a dressed-up total energy.
BOLTZMANN_ACCESSIBLE_FEATURES: dict[str, str] = {
    "omat_distortion_penalty": (
        "excess above the best crystalline reference at the same "
        "composition, so exp(-E/kT_dep) reads as relative accessibility"
    ),
    "omat_melt_quench_excess": (
        "excess of a melt-quenched candidate above the crystalline "
        "reference at the same composition"
    ),
}


# --- Joint scores ----------------------------------------------------------
# Bounded products only, and only where BOTH factors have a named physical
# role. There is no all-pairs multiplication anywhere in this module.


@dataclass(frozen=True)
class JointScore:
    key: str
    atomistic_curve: str
    second_curve: str | None
    recipe_scalar: str | None
    boltzmann_curve: str | None
    formula: str
    rationale: str


def joint_score_templates() -> tuple[JointScore, ...]:
    """The declared physics-connected products."""
    scores: list[JointScore] = []
    for tau in THERMONEUTRAL_TAU_eV:
        closeness = (
            f"oc25_dry_volmer_thermoneutral_closeness_tau"
            f"{f'{tau:.2f}'.replace('.', 'p')}__facet_balanced_mean"
        )
        for accessible, label in (
            ("omat_melt_quench_excess__family_balanced_mean", "melt_quench"),
            ("omat_distortion_penalty__family_balanced_mean", "distortion"),
        ):
            scores.append(
                JointScore(
                    key=f"{label}_accessibility_x_volmer_closeness_tau{_tag(tau)}",
                    atomistic_curve=closeness,
                    second_curve=None,
                    recipe_scalar=None,
                    boltzmann_curve=accessible,
                    formula=(
                        f"exp(-{label}_excess / (k_B T_dep)) * "
                        f"exp(-|E_dry_volmer| / {tau} eV)"
                    ),
                    rationale=(
                        "a structure only helps if the deposition could "
                        "actually reach it AND its Volmer step sits near "
                        "thermoneutral. Both factors are dimensionless and in "
                        "[0, 1], so the product is a bounded joint plausibility"
                    ),
                )
            )
        scores.append(
            JointScore(
                key=f"segregation_accessibility_x_volmer_closeness_tau{_tag(tau)}",
                atomistic_curve=closeness,
                second_curve=None,
                recipe_scalar=None,
                boltzmann_curve="oc25_segregation_energy__facet_balanced_mean",
                formula=(
                    "exp(-max(0, E_seg) / (k_B T_dep)) * "
                    f"exp(-|E_dry_volmer| / {tau} eV)"
                ),
                rationale=(
                    "the segregated surface has to be thermally reachable at "
                    "the deposition temperature before its Volmer chemistry "
                    "matters"
                ),
            )
        )
    for barrier in (0.25, 1.00):
        scores.append(
            JointScore(
                key=f"mobility_dose_x_surface_rumpling_Ea{_tag(barrier)}",
                atomistic_curve="geom_top_layer_rumpling_std_A_is__facet_balanced_mean",
                second_curve=None,
                recipe_scalar=f"mobility_dose_proxy_Ea{_tag(barrier)}",
                boltzmann_curve=None,
                formula=f"(t * exp(-{barrier} eV / k_B T)) * rumpling_std",
                rationale=(
                    "corrugation that the process had thermal budget to "
                    "smooth or to lock in"
                ),
            )
        )
        scores.append(
            JointScore(
                key=f"burial_x_melt_quench_excess_Ea{_tag(barrier)}",
                atomistic_curve="omat_melt_quench_excess__family_balanced_mean",
                second_curve=None,
                recipe_scalar=f"burial_to_mobility_proxy_Ea{_tag(barrier)}",
                boltzmann_curve=None,
                formula=f"(j / exp(-{barrier} eV / k_B T)) * melt_quench_excess",
                rationale=(
                    "disorder is retained when burial outruns rearrangement, "
                    "so the trapping proxy multiplies the amount of disorder "
                    "energy available to trap"
                ),
            )
        )
        scores.append(
            JointScore(
                key=f"mobility_x_surface_Mo_enrichment_Ea{_tag(barrier)}",
                atomistic_curve="geom_top_minus_total_x_Mo_is__facet_balanced_mean",
                second_curve=None,
                recipe_scalar=f"arrhenius_mobility_Ea{_tag(barrier)}",
                boltzmann_curve=None,
                formula=f"exp(-{barrier} eV / k_B T) * (x_Mo_top - x_Mo_total)",
                rationale=(
                    "surface enrichment is a diffusive rearrangement, so the "
                    "structural driving force is scaled by whether the "
                    "process allowed diffusion at all"
                ),
            )
        )
    return tuple(scores)


# --- Building the matrix ---------------------------------------------------


@dataclass
class DescriptorRecord:
    """One registry row. `descriptor_id` hashes the DEFINITION, not position."""

    column_name: str
    descriptor_family: str
    atomistic_source: str | None = None
    atomistic_base_feature: str | None = None
    atomistic_group: str | None = None
    source_task: str | None = None
    safety_class: str | None = None
    aggregation: str | None = None
    composition_kernel: str | None = None
    composition_kernel_family: str | None = None
    alpha: float | None = None
    sigma: float | None = None
    recipe_operator: str | None = None
    formula: str = ""
    units: str = ""
    physical_rationale: str = ""
    missingness_rule: str = ""
    is_control: bool = False
    is_joint_score: bool = False
    aliases: tuple[str, ...] = ()

    def definition(self) -> dict[str, Any]:
        payload = {
            key: value
            for key, value in self.__dict__.items()
            if key not in ("aliases", "column_name")
        }
        payload["canonical_column"] = self.column_name
        return payload

    @property
    def descriptor_id(self) -> str:
        blob = json.dumps(self.definition(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass
class FactoryResult:
    matrix: pd.DataFrame
    registry: pd.DataFrame
    manifest: dict[str, Any]
    issues: pd.DataFrame
    basis: CompositionBasis


def _weight_matrix(
    kernel: CompositionKernel, bath: np.ndarray, support: np.ndarray
) -> np.ndarray:
    return np.vstack(
        [kernel_weights(kernel, float(value), support) for value in bath]
    )


def _weighted_curves(
    weights: np.ndarray, curves: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """`(values, covered weight)` for every experiment x curve."""
    values = curves.to_numpy(dtype=float)
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    numerator = weights @ filled
    coverage = weights @ finite.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        weighted = numerator / coverage
    weighted[coverage < MIN_KERNEL_COVERAGE] = np.nan
    return weighted, coverage


def build_recipe_descriptors(
    *,
    experiments_path: Path,
    descriptors_path: Path,
    geometry_path: Path,
    composition_support_path: Path,
    provisional_pending_layer_repair: bool,
    stage_f_manifest_path: Path | None = None,
    geometry_manifest_path: Path | None = None,
) -> FactoryResult:
    """Build the frozen experiment x descriptor matrix. Reads no outcome."""
    table = load_recipe_table(experiments_path)
    variables = resolve_recipe_variables(table)
    frame = variables.frame
    issues: list[dict[str, str]] = list(variables.issues)

    support_table = pd.read_csv(composition_support_path)
    candidates = support_table[support_table["is_deposit_candidate"]]
    support = sorted(float(x) for x in candidates["x_Mo"].unique())
    if not support:
        raise DescriptorContractError(
            "the composition-hypothesis table declares no deposited-film "
            "candidate; there is nothing to integrate over"
        )
    support_array = np.asarray(support, dtype=float)

    descriptors = pd.read_csv(descriptors_path)
    geometry = pd.read_csv(geometry_path)
    basis = build_composition_basis(
        descriptors=descriptors, geometry=geometry, support=support
    )
    issues.extend(basis.issues)

    scalars = recipe_scalars(frame)
    bath = frame["bath_x_Mo"].to_numpy(dtype=float)

    columns: dict[str, np.ndarray] = {}
    records: list[DescriptorRecord] = []

    def emit(values: np.ndarray, record: DescriptorRecord) -> None:
        columns[record.column_name] = np.asarray(values, dtype=float)
        records.append(record)

    # --- 1. recipe-only controls -------------------------------------
    for scalar in scalars.values():
        emit(
            scalar.values.to_numpy(dtype=float),
            DescriptorRecord(
                column_name=f"recipe__{scalar.key}",
                descriptor_family="recipe_scalar",
                recipe_operator=scalar.key,
                formula=scalar.formula,
                units=scalar.units,
                physical_rationale=scalar.rationale,
                missingness_rule="null where the source recipe value is absent "
                "or outside the transform's domain",
                is_control=True,
            ),
        )

    # --- 2. kernel shape controls ------------------------------------
    kernels = composition_kernels()
    weight_cache: dict[str, np.ndarray] = {}
    for kernel in kernels:
        weights = _weight_matrix(kernel, bath, support_array)
        weight_cache[kernel.key] = weights
        mean = weights @ support_array
        variance = weights @ (support_array**2) - mean**2
        std = np.sqrt(np.clip(variance, 0.0, None))
        for label, values, note in (
            ("effective_x_Mo_mean", mean, "weighted mean candidate film Mo"),
            ("effective_x_Mo_std", std, "weighted spread of candidate film Mo"),
        ):
            emit(
                values,
                DescriptorRecord(
                    column_name=f"kernel__{kernel.key}__{label}",
                    descriptor_family="composition_kernel_shape",
                    composition_kernel=kernel.key,
                    composition_kernel_family=kernel.family,
                    alpha=kernel.alpha,
                    sigma=kernel.sigma,
                    formula="sum_x w(x) x  /  sqrt(sum_x w(x) x^2 - mean^2)",
                    units="fraction",
                    physical_rationale=(
                        f"{note}. Recorded as a column so every "
                        "composition-weighted descriptor's effective "
                        "composition is inspectable per experiment"
                    ),
                    missingness_rule="null where the bath Mo fraction is absent",
                    is_control=True,
                ),
            )

    # --- 3. composition-weighted atomistic descriptors ----------------
    curve_keys = list(basis.curves.columns)
    for kernel in kernels:
        weighted, _coverage = _weighted_curves(weight_cache[kernel.key], basis.curves)
        for position, curve in enumerate(curve_keys):
            meta = basis.curve_meta[curve]
            emit(
                weighted[:, position],
                DescriptorRecord(
                    column_name=f"atom__{curve}__k_{kernel.key}",
                    descriptor_family="composition_weighted_atomistic",
                    atomistic_source=meta["atomistic_source"],
                    atomistic_base_feature=meta["base_feature"],
                    atomistic_group=meta["atomistic_group"],
                    source_task=meta["source_task"],
                    safety_class=meta["safety_class"],
                    aggregation=meta["aggregation"],
                    composition_kernel=kernel.key,
                    composition_kernel_family=kernel.family,
                    alpha=kernel.alpha,
                    sigma=kernel.sigma,
                    formula=(
                        "sum_x w(x) A_k(x) / sum_x w(x), over candidate film "
                        "compositions where A_k is defined"
                    ),
                    units=meta["units"],
                    physical_rationale=meta["rationale"],
                    missingness_rule=(
                        "null when the kernel's covered weight falls below "
                        f"{MIN_KERNEL_COVERAGE}; never zero-filled"
                    ),
                    is_control=kernel.is_control,
                ),
            )

    # --- 4. atomistic x recipe interactions ---------------------------
    for kernel in interaction_kernels():
        weighted, _coverage = _weighted_curves(weight_cache[kernel.key], basis.curves)
        for position, curve in enumerate(curve_keys):
            meta = basis.curve_meta[curve]
            group = str(meta["atomistic_group"])
            if not multiplication_safe(meta["safety_class"]):
                # Standalone only: see MULTIPLICATION_UNSAFE_SAFETY_CLASSES.
                continue
            for scalar_key in GROUP_INTERACTION_SCALARS.get(group, ()):
                scalar = scalars[scalar_key]
                emit(
                    weighted[:, position] * scalar.values.to_numpy(dtype=float),
                    DescriptorRecord(
                        column_name=(
                            f"atom__{curve}__k_{kernel.key}__x_{scalar_key}"
                        ),
                        descriptor_family="atomistic_recipe_interaction",
                        atomistic_source=meta["atomistic_source"],
                        atomistic_base_feature=meta["base_feature"],
                        atomistic_group=group,
                        source_task=meta["source_task"],
                        safety_class=meta["safety_class"],
                        aggregation=meta["aggregation"],
                        composition_kernel=kernel.key,
                        composition_kernel_family=kernel.family,
                        alpha=kernel.alpha,
                        sigma=kernel.sigma,
                        recipe_operator=scalar_key,
                        formula=f"A_k(r) * ({scalar.formula})",
                        units=f"({meta['units']}) * ({scalar.units})",
                        physical_rationale=(
                            f"{GROUP_INTERACTION_RATIONALE[group]}; scaled by "
                            f"{scalar.rationale}"
                        ),
                        missingness_rule=(
                            "null when either factor is null; no imputation"
                        ),
                    ),
                )

    # --- 5. thermodynamic accessibility (atomistic x T_dep) -----------
    kt_dep = (BOLTZMANN_eV_per_K * frame["deposition_T_K"]).to_numpy(dtype=float)
    accessibility: dict[tuple[str, str], np.ndarray] = {}
    for kernel in interaction_kernels():
        weighted, _coverage = _weighted_curves(weight_cache[kernel.key], basis.curves)
        for position, curve in enumerate(curve_keys):
            meta = basis.curve_meta[curve]
            base = str(meta["base_feature"])
            if base not in BOLTZMANN_ACCESSIBLE_FEATURES:
                continue
            if not multiplication_safe(meta["safety_class"]):
                # exp(-(E + C)/kT) = exp(-C/kT) * exp(-E/kT): the unknown
                # reference becomes a multiplicative, temperature-dependent
                # factor. Same defect, different disguise.
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                values = np.exp(-np.clip(weighted[:, position], 0.0, None) / kt_dep)
            accessibility[(curve, kernel.key)] = values
            emit(
                values,
                DescriptorRecord(
                    column_name=f"access__{curve}__k_{kernel.key}",
                    descriptor_family="thermodynamic_accessibility",
                    atomistic_source=meta["atomistic_source"],
                    atomistic_base_feature=base,
                    atomistic_group=str(meta["atomistic_group"]),
                    source_task=meta["source_task"],
                    safety_class=meta["safety_class"],
                    aggregation=meta["aggregation"],
                    composition_kernel=kernel.key,
                    composition_kernel_family=kernel.family,
                    alpha=kernel.alpha,
                    sigma=kernel.sigma,
                    recipe_operator="deposition_T_K",
                    formula="exp(-max(0, A_k(r)) / (k_B T_dep))",
                    units="dimensionless",
                    physical_rationale=(
                        BOLTZMANN_ACCESSIBLE_FEATURES[base]
                        + ". A RELATIVE accessibility per atom, not a "
                        "population and not a probability"
                    ),
                    missingness_rule="null when the excess or T_dep is null",
                ),
            )

    # --- 6. bounded joint scores --------------------------------------
    for kernel in interaction_kernels():
        weighted, _coverage = _weighted_curves(weight_cache[kernel.key], basis.curves)
        position_of = {curve: i for i, curve in enumerate(curve_keys)}
        for template in joint_score_templates():
            if template.atomistic_curve not in position_of:
                issues.append(
                    {
                        "issue_code": "joint_score_factor_missing",
                        "severity": "error",
                        "experiment_id": "",
                        "message": (
                            f"{template.key}: curve "
                            f"{template.atomistic_curve!r} is not in the basis"
                        ),
                    }
                )
                continue
            unsafe = [
                curve
                for curve in (template.atomistic_curve, template.boltzmann_curve)
                if curve is not None
                and curve in basis.curve_meta
                and not multiplication_safe(basis.curve_meta[curve]["safety_class"])
            ]
            if unsafe:
                issues.append(
                    {
                        "issue_code": "joint_score_factor_not_multiplication_safe",
                        "severity": "error",
                        "experiment_id": "",
                        "message": (
                            f"{template.key}: factor(s) {sorted(unsafe)} "
                            "carry an unknown additive reference. "
                            + MULTIPLICATION_EXCLUSION_REASON
                        ),
                    }
                )
                continue
            values = weighted[:, position_of[template.atomistic_curve]]
            if template.boltzmann_curve is not None:
                if template.boltzmann_curve not in position_of:
                    issues.append(
                        {
                            "issue_code": "joint_score_factor_missing",
                            "severity": "error",
                            "experiment_id": "",
                            "message": (
                                f"{template.key}: curve "
                                f"{template.boltzmann_curve!r} is missing"
                            ),
                        }
                    )
                    continue
                energy = weighted[:, position_of[template.boltzmann_curve]]
                with np.errstate(over="ignore", invalid="ignore"):
                    factor = np.exp(-np.clip(energy, 0.0, None) / kt_dep)
                values = values * factor
            if template.recipe_scalar is not None:
                values = values * scalars[template.recipe_scalar].values.to_numpy(
                    dtype=float
                )
            emit(
                values,
                DescriptorRecord(
                    column_name=f"joint__{template.key}__k_{kernel.key}",
                    descriptor_family="joint_score",
                    composition_kernel=kernel.key,
                    composition_kernel_family=kernel.family,
                    alpha=kernel.alpha,
                    sigma=kernel.sigma,
                    recipe_operator=template.recipe_scalar,
                    formula=template.formula,
                    units="dimensionless_or_scalar_scaled",
                    physical_rationale=template.rationale,
                    missingness_rule="null when any factor is null",
                    is_joint_score=True,
                ),
            )

    if len(records) > HARD_DESCRIPTOR_CAP:
        raise DescriptorContractError(
            f"the declared grammar produced {len(records)} descriptors, above "
            f"the hard cap of {HARD_DESCRIPTOR_CAP}. Reduce redundant operator "
            "combinations in the grammar; never truncate by column order."
        )

    matrix = pd.DataFrame(
        {name: frame[name] for name in IDENTITY_COLUMNS}
        | {record.column_name: columns[record.column_name] for record in records}
    )
    n_before = len(records)
    matrix, records, alias_map = _deduplicate(matrix, records)
    proportional = _proportional_groups(matrix, [r.column_name for r in records])

    registry = _registry_frame(records, alias_map)
    quality = _quality(matrix, [r.column_name for r in records])
    manifest = _manifest(
        experiments_path=experiments_path,
        descriptors_path=descriptors_path,
        geometry_path=geometry_path,
        composition_support_path=composition_support_path,
        stage_f_manifest_path=stage_f_manifest_path,
        geometry_manifest_path=geometry_manifest_path,
        table=table,
        variables=variables,
        support=support,
        records=records,
        n_before=n_before,
        alias_map=alias_map,
        proportional=proportional,
        quality=quality,
        provisional=provisional_pending_layer_repair,
        n_rows=len(matrix),
    )
    issue_frame = pd.DataFrame(
        issues, columns=["issue_code", "severity", "experiment_id", "message"]
    )
    return FactoryResult(
        matrix=matrix,
        registry=registry,
        manifest=manifest,
        issues=issue_frame,
        basis=basis,
    )


# --- Deduplication and QC --------------------------------------------------
# Exact duplicates are collapsed. Nothing else is removed: no variance
# filter, no correlation filter, no PCA, and above all nothing that looks at
# an outcome, because the whole point is that the column set was fixed before
# any outcome existed.


def _value_signature(values: np.ndarray) -> str:
    finite = np.isfinite(values)
    payload = np.where(finite, values, 0.0)
    digest = hashlib.sha256()
    digest.update(finite.tobytes())
    digest.update(np.ascontiguousarray(payload, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _deduplicate(
    matrix: pd.DataFrame, records: list[DescriptorRecord]
) -> tuple[pd.DataFrame, list[DescriptorRecord], dict[str, list[str]]]:
    """Collapse columns that are identical across every experiment."""
    seen: dict[str, str] = {}
    aliases: dict[str, list[str]] = {}
    keep: list[DescriptorRecord] = []
    drop: list[str] = []
    for record in records:
        signature = _value_signature(matrix[record.column_name].to_numpy(dtype=float))
        canonical = seen.get(signature)
        if canonical is None:
            seen[signature] = record.column_name
            keep.append(record)
            continue
        aliases.setdefault(canonical, []).append(record.column_name)
        drop.append(record.column_name)
    if drop:
        matrix = matrix.drop(columns=drop)
    keep = [
        DescriptorRecord(
            **{
                **record.__dict__,
                "aliases": tuple(sorted(aliases.get(record.column_name, ()))),
            }
        )
        for record in keep
    ]
    return matrix, keep, aliases


def _proportional_groups(
    matrix: pd.DataFrame, columns: list[str]
) -> dict[str, list[str]]:
    """Columns that are exact nonzero scalar multiples of one another.

    The normalization divides by each column's first finite nonzero value,
    so a SIGN REVERSAL groups with its partner: `x` and `-2x` land together.
    That is deliberate -- a sign flip carries the same information and is
    the same statistical test -- but it means these are not "positive"
    multiples, and the manifest must not say they are.

    Recorded, NOT removed: dropping one would be a selection decision. Each
    group is ONE information-equivalent test family, which the evaluation
    stage should count once when it accounts for multiplicity.
    """
    buckets: dict[str, list[str]] = {}
    for column in columns:
        values = matrix[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        nonzero = finite & (values != 0.0)
        if not nonzero.any():
            continue
        scale = values[np.argmax(nonzero)]
        normalized = np.where(finite, values / scale, np.nan)
        buckets.setdefault(_value_signature(normalized), []).append(column)
    return {
        members[0]: members[1:]
        for members in buckets.values()
        if len(members) > 1
    }


def _quality(matrix: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    values = matrix[columns]
    finite = values.map(lambda x: bool(np.isfinite(x)) if x is not None else False)
    n_finite = finite.sum(axis=0)
    missing_fraction = 1.0 - (n_finite / max(len(matrix), 1))
    constant = []
    all_null = []
    for column in columns:
        column_values = values[column].to_numpy(dtype=float)
        good = column_values[np.isfinite(column_values)]
        if good.size == 0:
            all_null.append(column)
        elif good.size > 1 and float(np.nanmax(good) - np.nanmin(good)) == 0.0:
            constant.append(column)
    return {
        "n_finite_by_descriptor": {c: int(n_finite[c]) for c in columns},
        "missing_fraction_by_descriptor": {
            c: float(missing_fraction[c]) for c in columns
        },
        "constant_descriptors": sorted(constant),
        "all_null_descriptors": sorted(all_null),
        "n_constant": len(constant),
        "n_all_null": len(all_null),
        "median_missing_fraction": float(np.median(missing_fraction.to_numpy())),
        "max_missing_fraction": float(np.max(missing_fraction.to_numpy())),
    }


def _registry_frame(
    records: list[DescriptorRecord], aliases: dict[str, list[str]]
) -> pd.DataFrame:
    rows = []
    for record in records:
        payload = dict(record.__dict__)
        payload["aliases"] = json.dumps(sorted(aliases.get(record.column_name, [])))
        payload["descriptor_id"] = record.descriptor_id
        rows.append(payload)
    frame = pd.DataFrame(rows)
    ordered = [
        "descriptor_id",
        "column_name",
        "descriptor_family",
        "atomistic_source",
        "atomistic_base_feature",
        "atomistic_group",
        "source_task",
        "safety_class",
        "aggregation",
        "composition_kernel",
        "composition_kernel_family",
        "alpha",
        "sigma",
        "recipe_operator",
        "formula",
        "units",
        "physical_rationale",
        "missingness_rule",
        "is_control",
        "is_joint_score",
        "aliases",
    ]
    return frame[ordered].sort_values("column_name", kind="stable").reset_index(
        drop=True
    )


def _optional_hash(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    return sha256_file(path)


def _manifest(
    *,
    experiments_path: Path,
    descriptors_path: Path,
    geometry_path: Path,
    composition_support_path: Path,
    stage_f_manifest_path: Path | None,
    geometry_manifest_path: Path | None,
    table: Any,
    variables: RecipeVariables,
    support: list[float],
    records: list[DescriptorRecord],
    n_before: int,
    alias_map: dict[str, list[str]],
    proportional: dict[str, list[str]],
    quality: dict[str, Any],
    provisional: bool,
    n_rows: int,
) -> dict[str, Any]:
    by_family = Counter(record.descriptor_family for record in records)
    by_safety = Counter(str(record.safety_class) for record in records)
    by_group = Counter(
        str(record.atomistic_group)
        for record in records
        if record.atomistic_group is not None
    )
    by_kernel_family = Counter(
        str(record.composition_kernel_family)
        for record in records
        if record.composition_kernel_family is not None
    )
    source_counts = {
        name: dict(sorted(Counter(resolved.source).items()))
        for name, resolved in variables.sources.items()
    }
    return {
        "recipe_descriptor_schema_version": RECIPE_DESCRIPTOR_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        # --- LOAD-BEARING ANTI-LEAKAGE FLAGS ---
        "experiment_outcomes_read": False,
        "her_performance_labels_used": False,
        "descriptor_selection_used_outcomes": False,
        "models_fitted": False,
        "uma_calculations_performed": False,
        "provisional_due_to_pending_layer_repair": provisional,
        "policy": (
            "A descriptor FACTORY, frozen before any outcome is unsealed. No "
            "coefficient is fitted, no column is selected, no correlation is "
            "computed. Bath chemistry is a composition PRIOR over candidate "
            "deposited-film compositions, never a measured film composition."
        ),
        # --- inputs ---
        "experiment_table": experiments_path.name,
        "experiment_table_sha256": sha256_file(experiments_path),
        "stage_f_descriptors_sha256": sha256_file(descriptors_path),
        "stage_f_manifest_sha256": _optional_hash(stage_f_manifest_path),
        "geometry_features_sha256": sha256_file(geometry_path),
        "geometry_manifest_sha256": _optional_hash(geometry_manifest_path),
        "composition_support_sha256": sha256_file(composition_support_path),
        # --- the anti-leakage gate ---
        "recipe_columns_read": list(table.columns_read),
        "n_source_columns_available": table.n_source_columns,
        "n_source_columns_read": len(table.columns_read),
        "outcome_like_columns_in_source": list(table.outcome_columns_in_source),
        "testing_stage_columns_excluded": list(table.excluded_by_prefix),
        "allowlist": [
            {"column": column.name, "role": column.role, "why": column.why}
            for column in RECIPE_COLUMN_ALLOWLIST
        ],
        # --- canonical resolution ---
        "temperature_source_policy": list(TEMPERATURE_PREFERENCE),
        "time_source_policy": list(TIME_PREFERENCE),
        "resolved_source_counts": source_counts,
        # --- frozen physics grids ---
        "candidate_x_Mo_support": support,
        "alpha_grid": list(ALPHA_GRID),
        "sigma_grid": list(SIGMA_GRID),
        "arrhenius_barriers_eV": list(ARRHENIUS_BARRIERS_eV),
        "thermoneutral_tau_eV": list(THERMONEUTRAL_TAU_eV),
        "softmin_reference_T_K": SOFTMIN_T_K,
        "min_kernel_coverage": MIN_KERNEL_COVERAGE,
        "bath_odds_clip": BATH_ODDS_CLIP,
        "interaction_kernel_rule": INTERACTION_KERNEL_RULE,
        "multiplication_unsafe_safety_classes": sorted(
            MULTIPLICATION_UNSAFE_SAFETY_CLASSES
        ),
        "multiplication_exclusion_reason": MULTIPLICATION_EXCLUSION_REASON,
        "group_interaction_scalars": {
            group: list(scalars)
            for group, scalars in sorted(GROUP_INTERACTION_SCALARS.items())
        },
        # --- scale ---
        "n_experiments": n_rows,
        "n_descriptors_before_dedup": n_before,
        "n_descriptors_after_dedup": len(records),
        "n_exact_duplicate_aliases_collapsed": sum(
            len(values) for values in alias_map.values()
        ),
        "n_alias_groups": len(alias_map),
        "hard_descriptor_cap": HARD_DESCRIPTOR_CAP,
        "descriptors_by_family": dict(sorted(by_family.items())),
        "descriptors_by_safety_class": dict(sorted(by_safety.items())),
        "descriptors_by_atomistic_group": dict(sorted(by_group.items())),
        "descriptors_by_kernel_family": dict(sorted(by_kernel_family.items())),
        "n_atomistic_base_features": len(atomistic_base_features()),
        "n_atomistic_curves": len(
            [k for f in atomistic_base_features() for k in f.curve_keys()]
        ),
        # --- QC ---
        "n_constant_descriptors": quality["n_constant"],
        "n_all_null_descriptors": quality["n_all_null"],
        "median_missing_fraction": quality["median_missing_fraction"],
        "max_missing_fraction": quality["max_missing_fraction"],
        "constant_descriptors": quality["constant_descriptors"][:200],
        "all_null_descriptors": quality["all_null_descriptors"][:200],
        "n_proportional_groups": len(proportional),
        "proportional_groups_note": (
            "columns that are exact nonzero scalar multiples of one another, "
            "INCLUDING sign reversals (x and -2x group together, because a "
            "sign flip carries the same information and is the same test). "
            "They are RETAINED -- removing one would be a selection decision "
            "-- but each group is ONE information-equivalent test family, and "
            "the evaluation stage should count it once when accounting for "
            "multiplicity."
        ),
        "proportional_groups": {
            canonical: members
            for canonical, members in list(sorted(proportional.items()))[:200]
        },
        "selection_performed": "none",
        "dimensionality_reduction_performed": "none",
    }


# --- Writing ---------------------------------------------------------------

MATRIX_PARQUET = "experiment_descriptors.parquet"
MATRIX_CSV = "experiment_descriptors.csv"
REGISTRY_PARQUET = "descriptor_registry.parquet"
REGISTRY_CSV = "descriptor_registry.csv"
REGISTRY_JSON = "descriptor_registry.json"
MANIFEST_JSON = "recipe_descriptor_manifest.json"
ISSUES_CSV = "recipe_descriptor_issues.csv"
BASIS_PARQUET = "atomistic_composition_basis.parquet"
SUMMARY_MD = "README.md"


def write_recipe_descriptors(
    result: FactoryResult, output_root: Path
) -> dict[str, Any]:
    """Write the frozen matrix, its registry and its manifest.

    The manifest is the completion marker, so a stale one is removed before
    any artifact is replaced: an interrupted rewrite must not leave a
    half-written matrix vouched for by the previous run's manifest.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / MANIFEST_JSON).unlink(missing_ok=True)

    result.matrix.to_parquet(output_root / MATRIX_PARQUET, index=False)
    result.matrix.to_csv(output_root / MATRIX_CSV, index=False)
    result.registry.to_parquet(output_root / REGISTRY_PARQUET, index=False)
    result.registry.to_csv(output_root / REGISTRY_CSV, index=False)
    (output_root / REGISTRY_JSON).write_text(
        json.dumps(result.registry.to_dict("records"), indent=2, sort_keys=True)
    )
    result.issues.to_csv(output_root / ISSUES_CSV, index=False)
    basis = result.basis.curves.reset_index()
    basis.to_parquet(output_root / BASIS_PARQUET, index=False)

    manifest = dict(result.manifest)
    manifest["output_sha256"] = {
        name: sha256_file(output_root / name)
        for name in (
            MATRIX_PARQUET,
            MATRIX_CSV,
            REGISTRY_PARQUET,
            REGISTRY_CSV,
            REGISTRY_JSON,
            ISSUES_CSV,
            BASIS_PARQUET,
        )
    }
    (output_root / SUMMARY_MD).write_text(_summary(manifest))
    (output_root / MANIFEST_JSON).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str)
    )
    return manifest


def _summary(manifest: dict[str, Any]) -> str:
    lines = [
        "# PRESAGE recipe-physics descriptor matrix",
        "",
        "Frozen BEFORE any experimental outcome was opened. No model was",
        "fitted, no descriptor was selected, no correlation was computed.",
        "",
        f"experiments:                {manifest['n_experiments']}",
        f"descriptors before dedup:   {manifest['n_descriptors_before_dedup']}",
        f"descriptors after dedup:    {manifest['n_descriptors_after_dedup']}",
        f"exact aliases collapsed:    "
        f"{manifest['n_exact_duplicate_aliases_collapsed']}",
        f"provisional (layer repair): "
        f"{manifest['provisional_due_to_pending_layer_repair']}",
        "",
        "## by family",
    ]
    for key, value in manifest["descriptors_by_family"].items():
        lines.append(f"  {key:36s} {value}")
    lines += ["", "## by atomistic group"]
    for key, value in manifest["descriptors_by_atomistic_group"].items():
        lines.append(f"  {key:36s} {value}")
    lines += ["", "## quality"]
    missing = manifest["median_missing_fraction"]
    lines.append(f"  median missing fraction  {missing:.4f}")
    lines.append(f"  constant descriptors     {manifest['n_constant_descriptors']}")
    lines.append(f"  all-null descriptors     {manifest['n_all_null_descriptors']}")
    lines.append(f"  proportional groups      {manifest['n_proportional_groups']}")
    lines += [
        "",
        "See docs/recipe_descriptor_contract.md. Nothing here is claimed to",
        "work: the multiplicity above is a search burden the evaluation stage",
        "must pay for explicitly.",
    ]
    return "\n".join(lines) + "\n"

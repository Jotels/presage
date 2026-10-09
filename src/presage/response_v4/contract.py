"""Frozen contract of the v4 response-descriptor library.

Everything a reviewer needs to audit the library BEFORE any model is fit:
analysis arms (which roots, layouts and representatives feed a descriptor),
numerical thresholds, aggregation rules and the descriptor catalog itself.

The catalog was written from the campaign design and physical reasoning
only. No historical HER outcome, association or evaluation artifact was
read to choose, define, threshold or order any entry. Catalog order is
family order, not a ranking.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

LIBRARY_NAME = "rumpling_response_v4_descriptor_library"
LIBRARY_VERSION = 1
DESCRIPTOR_PREFIX = "v4r_"

# --- anti-leakage ------------------------------------------------------------

# Any input path containing one of these fragments is refused before it is
# opened. The list is deliberately broader than the v4 planner's: descriptor
# generation must never see experimental outcomes, outcome-derived rankings,
# the legacy experiment tables, the recipe/experiment descriptor matrices or
# evaluation artifacts. (The planner additionally refused `/results/` and
# `descriptors.csv`; descriptor generation must read the v4 results.)
FORBIDDEN_INPUT_FRAGMENTS: tuple[str, ...] = (
    "outcome",
    "association",
    "evaluation",
    "legacy_experiments",
    "legacy_file_inventory",
    "legacy_ingest",
    "catbot_legacy",
    "posthoc",
    "experiment_descriptors",
    "recipe_descriptors",
    "data/processed",
    "her_performance",
)

# --- geometry / matching tolerances ------------------------------------------

METAL_SYMBOLS: tuple[str, ...] = ("Ni", "Mo")
METAL_NUMBERS: tuple[int, ...] = (28, 42)
NI_NUMBER = 28
MO_NUMBER = 42

# Same tolerance as the v3 extractor's cell matching (`_axis_problem`).
CELL_ATOL_A = 1e-4
# A z-constrained top-metal coordinate must sit at its imposed height to
# within this tolerance in the final constrained structure.
CONSTRAINED_Z_ATOL_A = 1e-4
# In-plane first-shell radius around a perturbation / adsorbate locus, as a
# multiple of the structure's nearest metal-metal distance. Equal to the
# frozen v4 `single_swaps.coordination_cutoff_factor`; verified at run time.
SHELL_FACTOR = 1.2

# --- definedness thresholds (pre-declared, outcome-blind) --------------------

# A displacement field whose total |dz| is below this carries no direction
# or radius: response radius / local fraction are undefined.
FIELD_EPS_A = 1e-4
# Denominator floor for RMS-ratio (transmission) proxies.
MIN_RATIO_DENOMINATOR_A = 0.005
# Harmonic stiffness k = 8 f(0.5) / (N_top sigma_1^2) is undefined for an
# almost planar source state.
MIN_SOURCE_SIGMA_FOR_STIFFNESS_A = 0.02
# Anharmonicity 4 f(0.5)/f(0) - 1 is undefined when the planarisation
# energy of the whole slab is below this.
MIN_FLAT_ENERGY_FOR_RATIO_EV = 0.01
# Explicit-water responses average packings with equal weight; at least this
# many of the three planned packings must be available.
MIN_WATER_PACKS = 2
# A constrained reference is the SAME chemical state with its top-metal z
# fixed. If any non-metal anchor atom (every O; every H not within
# ANCHOR_OH_BOND_A of an O, i.e. H*) moved laterally (in-plane minimum
# image) by more than this between the unconstrained source and the
# constrained reference, the adsorbate / solvent configuration changed and
# f(a) would mix a site-change energy into the rumpling energy: refused.
# 0.5 A ~ d_nn/5 sits in the trough between in-site relaxation (< 0.3 A) and
# site hops (1.0-1.5 A), well below any ontop/bridge/hollow separation.
MAX_ANCHOR_LATERAL_SHIFT_A = 0.5
ANCHOR_OH_BOND_A = 1.2
# Library metadata flag (never a filter): a candidate whose facet-balanced
# primary curve covers less than this fraction of its arm's composition grid
# is flagged `coverage_ok = False`. Same value as the recipe layer's
# MIN_KERNEL_COVERAGE.
MIN_LIBRARY_COVERAGE = 0.5

# --- composition grid ---------------------------------------------------------

CORE_FACETS: tuple[str, ...] = ("fcc(111)", "bcc(110)")
DENSE_CORE_X: tuple[float, ...] = tuple(round(0.05 + 0.025 * i, 4) for i in range(35))
ENV_ENERGY_X: tuple[float, ...] = tuple(round(0.1 * i, 4) for i in range(1, 10))
DEEP_X: tuple[float, ...] = ENV_ENERGY_X
OXYGEN_COVERAGE_ML: dict[str, float] = {"O_low": 0.0625, "O_high": 0.25}

SWAP_CLASSES: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")


@dataclass(frozen=True)
class Arm:
    """Which roots, layouts and representatives a descriptor is built on.

    `primary_layouts` are the CORE layouts of the arm: the layout set every
    dense v4 arm shares ({0, 1}; the constrained-rumpling energy arm has no
    others). `independent_layouts` are reserved for robustness only and never
    enter a primary curve. Representatives follow the campaign's declared
    intent: the clean landscape was planned with three representatives per
    class to sample structure, so they are pooled with equal weight; the
    probe and energy arms planned representative 0 as THE canonical state and
    representative 1 of E/H explicitly as a robustness check.
    """

    name: str
    tiers: tuple[str, ...]
    design_layouts: tuple[int, ...]
    primary_layouts: tuple[int, ...]
    independent_layouts: tuple[int, ...]
    split_halves: tuple[tuple[int, ...], tuple[int, ...]] | None
    x_grid: tuple[float, ...]
    description: str


ARMS: dict[str, Arm] = {
    "clean_core": Arm(
        name="clean_core",
        tiers=("core",),
        design_layouts=(0, 1, 2, 3),
        primary_layouts=(0, 1),
        independent_layouts=(2, 3),
        split_halves=((0, 1), (2, 3)),
        x_grid=DENSE_CORE_X,
        description=(
            "clean relaxed single-swap landscape on the dense core grid; "
            "three energy-blind structural representatives per class"
        ),
    ),
    "probe_core": Arm(
        name="probe_core",
        tiers=("core",),
        design_layouts=(0, 1, 2, 3),
        primary_layouts=(0, 1),
        independent_layouts=(2, 3),
        split_halves=((0, 1), (2, 3)),
        x_grid=DENSE_CORE_X,
        description=(
            "adsorbate / oxygen / explicit-water probes on parent + A-H rep0 "
            "(+ E/H rep1 robustness) on the dense core grid"
        ),
    ),
    "energy_dense": Arm(
        name="energy_dense",
        tiers=("core",),
        design_layouts=(0, 1),
        primary_layouts=(0, 1),
        independent_layouts=(),
        split_halves=((0,), (1,)),
        x_grid=DENSE_CORE_X,
        description=(
            "constrained top-metal-z rumpling references (a=0, 0.5) for "
            "parent + E/H rep0/rep1, dry contexts, layouts 0-1"
        ),
    ),
    "energy_env": Arm(
        name="energy_env",
        tiers=("core",),
        design_layouts=(0,),
        primary_layouts=(0,),
        independent_layouts=(),
        split_halves=None,
        x_grid=ENV_ENERGY_X,
        description=(
            "planar (a=0) references in O-covered and explicit-water contexts; "
            "layout 0 only, x_Mo = 0.1..0.9; no independent replication"
        ),
    ),
    "deep": Arm(
        name="deep",
        tiers=("depth_arm",),
        design_layouts=(0,),
        primary_layouts=(0,),
        independent_layouts=(),
        split_halves=None,
        x_grid=DEEP_X,
        description=(
            "10-layer slabs with every mobile depth pair swapped "
            "(near/far realizations); layout 0 only"
        ),
    ),
}

QUANTITY_KINDS: dict[str, str] = {
    "energy_difference": (
        "difference of two same-task, same-composition, same-cell UMA "
        "energies, or a difference/ratio of such matched differences"
    ),
    "energy_geometry_ratio": (
        "matched energy difference divided by a geometric amplitude "
        "(harmonic-stiffness proxy)"
    ),
    "geometry_change": (
        "difference of a geometric quantity between two matched relaxed "
        "structures (same root, same metal indexing)"
    ),
    "geometric_state": "geometric property of one relaxed state",
    "geometric_proxy": (
        "dimensionless or derived spatial summary of a displacement field; a "
        "proxy for a physical property that is not itself computed"
    ),
}


@dataclass(frozen=True)
class DescriptorSpec:
    name: str
    family: str
    quantity_kind: str
    units: str
    arm: str
    recipe: str
    params: dict[str, Any]
    variants: tuple[str, ...]
    definition: str
    rationale: str
    sign_convention: str
    caveats: str = ""
    library_tier: str = "primary"
    candidate: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        out = asdict(self)
        out["variants"] = list(self.variants)
        arm = ARMS[self.arm]
        out["arm_detail"] = {
            "tiers": list(arm.tiers),
            "design_layouts": list(arm.design_layouts),
            "primary_layouts": list(arm.primary_layouts),
            "independent_layouts": list(arm.independent_layouts),
            "x_grid": list(arm.x_grid),
            "description": arm.description,
        }
        out["quantity_kind_meaning"] = QUANTITY_KINDS[self.quantity_kind]
        return out


CLEAN_VARIANTS = ("primary", "rep0", "rep12")
EH_VARIANTS = ("primary", "rep1")
VOLMER_VARIANTS = ("primary", "pair1")
EH_VOLMER_VARIANTS = ("primary", "rep1", "pair1")
DEEP_VARIANTS = ("primary", "near", "far")
SINGLE = ("primary",)

_SIGMA_DEF = (
    "sigma_top(X) = population standard deviation of the Cartesian z of the "
    "root-tracked top-layer metal atoms of relaxed structure X (layers "
    "resolved once on the pristine root slab, never re-detected)"
)
_FIELD_DEF = (
    "dz~_i = (z_i(X) - <z>_L(X)) - (z_i(Y) - <z>_L(Y)) for atoms i of layer L "
    "in two index-matched structures X, Y (layer-mean height removed)"
)


def _clean(cls: str) -> DescriptorSpec:
    return DescriptorSpec(
        name=f"v4r_clean_dsigma_top_class{cls}_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "dsigma_top", "classes": [cls], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition=(
            f"sigma_top(S_{cls}) - sigma_top(P) for each class-{cls} single-swap "
            f"state S and its matched clean parent P; {_SIGMA_DEF}"
        ),
        rationale=(
            f"Top-layer corrugation susceptibility to the class-{cls} Ni/Mo "
            "ordering perturbation, resolved per class."
        ),
        sign_convention="positive = ordering increases top-layer rumpling",
    )


CATALOG: tuple[DescriptorSpec, ...] = (
    # ------------------------------------------------------------------ F1
    *(_clean(c) for c in SWAP_CLASSES),
    DescriptorSpec(
        name="v4r_clean_abs_dsigma_top_allclass_mean_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "dsigma_top",
            "classes": list(SWAP_CLASSES),
            "combine": "abs_mean",
        },
        variants=CLEAN_VARIANTS,
        definition=(
            "mean over classes A-H (equal weight per class) of the per-class mean "
            "|sigma_top(S) - sigma_top(P)|"
        ),
        rationale=(
            "Sign-agnostic magnitude of the surface-corrugation susceptibility "
            "to any single chemical-ordering event."
        ),
        sign_convention="non-negative",
        caveats="requires all eight classes at a parent",
    ),
    DescriptorSpec(
        name="v4r_clean_dsigma_top_vertical_minus_lateral_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "dsigma_top",
            "combine": "group_diff_abs",
            "group_a": ["A", "B", "C", "D", "E", "F"],
            "group_b": ["G", "H"],
        },
        variants=CLEAN_VARIANTS,
        definition=(
            "mean_{c in A-F} |dsigma_top(c)| - mean_{c in G,H} |dsigma_top(c)| "
            "(class means, equal weight per class)"
        ),
        rationale=(
            "Whether corrugation responds more to vertical (inter-layer) than to "
            "lateral (in-layer) Ni/Mo reordering."
        ),
        sign_convention="positive = vertical ordering perturbs rumpling more",
    ),
    DescriptorSpec(
        name="v4r_clean_dsigma_top_EH_mean_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "dsigma_top", "classes": ["E", "H"], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition="mean of the class-E and class-H dsigma_top (equal weight)",
        rationale=(
            "Top-layer rumpling response to purely SUBSURFACE ordering "
            "(E: second/deeper vertical; H: second-layer lateral), where the "
            "top-layer chemistry itself is unchanged."
        ),
        sign_convention="positive = subsurface ordering increases rumpling",
    ),
    DescriptorSpec(
        name="v4r_clean_dsigma_top_enrich_minus_deplete_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "dsigma_top",
            "combine": "group_diff",
            "group_a": ["A", "B"],
            "group_b": ["C", "D"],
        },
        variants=CLEAN_VARIANTS,
        definition=(
            "mean_{A,B} dsigma_top - mean_{C,D} dsigma_top (top-layer Mo "
            "enrichment minus top-layer Mo depletion)"
        ),
        rationale=(
            "Asymmetry of the corrugation response to adding versus removing a "
            "top-layer Mo atom."
        ),
        sign_convention="positive = enrichment roughens more than depletion",
    ),
    DescriptorSpec(
        name="v4r_clean_dsigma_top_class_range_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "dsigma_top",
            "classes": list(SWAP_CLASSES),
            "combine": "range",
        },
        variants=CLEAN_VARIANTS,
        definition="max_c dsigma_top(c) - min_c dsigma_top(c) over class means A-H",
        rationale=(
            "Anisotropy of the corrugation susceptibility across ordering channels."
        ),
        sign_convention="non-negative",
        caveats="requires all eight classes at a parent",
    ),
    DescriptorSpec(
        name="v4r_clean_dprot_top_EH_mean_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "dprot_top", "classes": ["E", "H"], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition=(
            "change, under class E/H ordering, of the species-resolved top-layer "
            "height contrast prot = <z>_Mo,top - <z>_Ni,top"
        ),
        rationale=(
            "Species-resolved rumpling: whether subsurface ordering changes how "
            "far surface Mo protrudes above surface Ni."
        ),
        sign_convention="positive = surface Mo protrudes more after ordering",
        caveats="undefined where the top layer lacks Ni or Mo",
    ),
    DescriptorSpec(
        name="v4r_clean_dd12_EH_mean_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "dd12", "classes": ["E", "H"], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition=(
            "change, under class E/H ordering, of the top interlayer spacing "
            "d12 = <z>_top - <z>_second (root-tracked layers)"
        ),
        rationale="Out-of-plane relaxation of the outermost interlayer spacing.",
        sign_convention="positive = top layer moves outward",
    ),
    DescriptorSpec(
        name="v4r_clean_parent_prot_top_A",
        family="F1_clean_differential_rumpling",
        quantity_kind="geometric_state",
        units="A",
        arm="clean_core",
        recipe="parent_state",
        params={"metric": "prot_top"},
        variants=SINGLE,
        definition="<z>_Mo,top - <z>_Ni,top of the relaxed clean parent",
        rationale=(
            "Species-resolved decomposition of the parent rumpling: mean height "
            "of surface Mo relative to surface Ni."
        ),
        sign_convention="positive = surface Mo sits above surface Ni",
        caveats="undefined where the top layer lacks Ni or Mo",
    ),
    DescriptorSpec(
        name="v4r_clean_parent_sigma_second_A",
        family="F4_spatial_depth_response",
        quantity_kind="geometric_state",
        units="A",
        arm="clean_core",
        recipe="parent_state",
        params={"metric": "sigma_L1"},
        variants=SINGLE,
        definition=(
            "population std of z over the root-tracked SECOND metal layer of "
            "the relaxed clean parent"
        ),
        rationale="Subsurface corrugation that the top-layer metric cannot see.",
        sign_convention="non-negative",
    ),
    # ------------------------------------------------------------------ F4
    DescriptorSpec(
        name="v4r_clean_subsurface_top_field_rms_A",
        family="F4_spatial_depth_response",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "field_rms_top",
            "classes": ["E", "F", "H"],
            "combine": "mean",
        },
        variants=CLEAN_VARIANTS,
        definition=(
            "mean over E, F, H of RMS_i dz~_i over top-layer metals (state vs "
            f"matched parent); {_FIELD_DEF}"
        ),
        rationale=(
            "Magnitude of the corrugation REARRANGEMENT propagated to the surface "
            "by a purely subsurface ordering event; nonzero even when "
            "sigma_top is unchanged."
        ),
        sign_convention="non-negative",
    ),
    DescriptorSpec(
        name="v4r_clean_subsurface_response_radius_A",
        family="F4_spatial_depth_response",
        quantity_kind="geometric_proxy",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "response_radius_top",
            "classes": ["E", "F", "H"],
            "combine": "mean",
        },
        variants=CLEAN_VARIANTS,
        definition=(
            "xi = sum_i |dz~_i| r_i / sum_i |dz~_i| over top-layer metals, r_i "
            "the in-plane minimum-image distance from the swapped-pair centroid; "
            "mean over E, F, H"
        ),
        rationale=(
            "Lateral localization length of the surface response to subsurface "
            "ordering (elastic screening proxy)."
        ),
        sign_convention="larger = more delocalized response",
        caveats=(
            "bounded above by the in-plane half-period of the 4x4 cell; "
            "undefined when sum |dz~| < FIELD_EPS_A"
        ),
    ),
    DescriptorSpec(
        name="v4r_clean_subsurface_local_fraction",
        family="F4_spatial_depth_response",
        quantity_kind="geometric_proxy",
        units="1",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "local_fraction_top",
            "classes": ["E", "F", "H"],
            "combine": "mean",
        },
        variants=CLEAN_VARIANTS,
        definition=(
            "sum_{r_i <= r_shell} dz~_i^2 / sum_i dz~_i^2 over top-layer metals, "
            "r_shell = 1.2 x nearest metal-metal distance; mean over E, F, H"
        ),
        rationale="Local versus global character of the propagated response.",
        sign_convention="1 = fully local, 0 = fully nonlocal",
    ),
    DescriptorSpec(
        name="v4r_clean_H_upward_transmission",
        family="F4_spatial_depth_response",
        quantity_kind="geometric_proxy",
        units="1",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "transmission_up", "classes": ["H"], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition=(
            "RMS dz~ (top layer) / RMS dz~ (second layer, swapped atoms "
            "excluded) for class-H states"
        ),
        rationale=(
            "How strongly a second-layer lateral reordering is transmitted to "
            "the surface corrugation."
        ),
        sign_convention="larger = stronger upward transmission",
        caveats="per-state ratio undefined when the denominator < 0.005 A",
    ),
    DescriptorSpec(
        name="v4r_clean_E_upward_transmission",
        family="F4_spatial_depth_response",
        quantity_kind="geometric_proxy",
        units="1",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "transmission_up", "classes": ["E"], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition=(
            "RMS dz~ (top layer) / RMS dz~ (second layer, swapped atoms "
            "excluded) for class-E states"
        ),
        rationale="Upward transmission of a second/deeper vertical exchange.",
        sign_convention="larger = stronger upward transmission",
        caveats="per-state ratio undefined when the denominator < 0.005 A",
    ),
    DescriptorSpec(
        name="v4r_clean_G_downward_transmission",
        family="F4_spatial_depth_response",
        quantity_kind="geometric_proxy",
        units="1",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "transmission_down", "classes": ["G"], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition=(
            "RMS dz~ (second layer) / RMS dz~ (top layer, swapped atoms "
            "excluded) for class-G states"
        ),
        rationale="Propagation of a surface lateral reordering into the subsurface.",
        sign_convention="larger = stronger downward propagation",
        caveats="per-state ratio undefined when the denominator < 0.005 A",
    ),
    DescriptorSpec(
        name="v4r_clean_top_site_Mo_lift_AB_A",
        family="F4_spatial_depth_response",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={"metric": "self_lift_top", "classes": ["A", "B"], "combine": "mean"},
        variants=CLEAN_VARIANTS,
        definition=(
            "dz~ at the top-layer site that changes Ni -> Mo in class A/B states "
            "(height of the new surface Mo relative to the Ni it replaced, "
            "layer-mean removed)"
        ),
        rationale="Local species-resolved height response at the perturbed site.",
        sign_convention="positive = incoming surface Mo sits higher",
    ),
    # deep arm (sparse)
    DescriptorSpec(
        name="v4r_deep_top_field_rms_lateral_d1_A",
        family="F4_spatial_depth_response",
        quantity_kind="geometry_change",
        units="A",
        arm="deep",
        recipe="deep_field",
        params={"direction": "lateral", "shallow": 1, "deep": 1},
        variants=DEEP_VARIANTS,
        definition=(
            "RMS dz~ over top-layer metals for a lateral Ni/Mo exchange at depth "
            "1 of the 10-layer slab (near/far realizations pooled)"
        ),
        rationale="Surface response to second-layer lateral ordering in a thick slab.",
        sign_convention="non-negative",
        library_tier="sparse",
        caveats="layout 0 only, x_Mo = 0.1..0.9; no independent replication",
    ),
    DescriptorSpec(
        name="v4r_deep_top_field_rms_lateral_d2_A",
        family="F4_spatial_depth_response",
        quantity_kind="geometry_change",
        units="A",
        arm="deep",
        recipe="deep_field",
        params={"direction": "lateral", "shallow": 2, "deep": 2},
        variants=DEEP_VARIANTS,
        definition="as d1, for a lateral exchange at depth 2",
        rationale="Surface response to third-layer lateral ordering.",
        sign_convention="non-negative",
        library_tier="sparse",
        caveats="layout 0 only, x_Mo = 0.1..0.9; no independent replication",
    ),
    DescriptorSpec(
        name="v4r_deep_top_field_rms_MoUp_d1d2_A",
        family="F4_spatial_depth_response",
        quantity_kind="geometry_change",
        units="A",
        arm="deep",
        recipe="deep_field",
        params={"direction": "Mo_up", "shallow": 1, "deep": 2},
        variants=DEEP_VARIANTS,
        definition=(
            "RMS dz~ over top-layer metals when Mo moves from depth 2 to depth 1"
        ),
        rationale="Surface response to subsurface vertical Mo enrichment.",
        sign_convention="non-negative",
        library_tier="sparse",
        caveats="layout 0 only, x_Mo = 0.1..0.9; no independent replication",
    ),
    DescriptorSpec(
        name="v4r_deep_lateral_response_depth_layers",
        family="F4_spatial_depth_response",
        quantity_kind="geometric_proxy",
        units="layers",
        arm="deep",
        recipe="deep_response_depth",
        params={"direction": "lateral", "depths": [0, 1, 2, 3, 4, 5, 6, 7]},
        variants=DEEP_VARIANTS,
        definition=(
            "sum_d d T(d) / sum_d T(d), T(d) = RMS top-layer dz~ for a lateral "
            "exchange at depth d (d = 0..7; at d = 0 the two swapped atoms are "
            "excluded from the field)"
        ),
        rationale=(
            "Depth from which lateral ordering still shapes surface corrugation."
        ),
        sign_convention="larger = deeper ordering still matters",
        library_tier="sparse",
        caveats="requires all eight depths; layout 0 only",
    ),
    # ------------------------------------------------------------------ F2
    DescriptorSpec(
        name="v4r_E_flat_clean_parent_eV_per_top_atom",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_f",
        params={"state": "parent", "context": "clean", "amplitude": 0.0},
        variants=SINGLE,
        definition=(
            "f(0)/N_top with f(a) = E[a] - E[1]; E[1] = unconstrained relaxed "
            "clean parent; E[a] = same structure with tracked top-metal z "
            "deviations scaled by a about their mean plane and FIXED (z only), "
            "everything else (top x/y, subsurface, adsorbates) relaxed. Same "
            "task, checkpoint, composition and cell verified; refused if any "
            "non-metal anchor atom moved > 0.5 A laterally (configuration change)."
        ),
        rationale=(
            "Energetic stabilization the surface gains by being allowed to "
            "rumple (constrained-relaxation semantics, not a frozen-lattice "
            "planarization energy)."
        ),
        sign_convention="positive = rumpling stabilizes the surface",
        caveats=(
            "negative values (constrained state lower than the unconstrained "
            "source: multi-basin source) are kept and counted"
        ),
    ),
    DescriptorSpec(
        name="v4r_rumpling_anharmonicity_clean_parent",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="1",
        arm="energy_dense",
        recipe="energy_anharmonicity",
        params={"state": "parent", "context": "clean"},
        variants=SINGLE,
        definition=(
            "eta = 4 f(0.5) / f(0) - 1 for the clean parent (0 for a harmonic "
            "energy in the scaled amplitude)"
        ),
        rationale="Shape of the rumpling energy surface between flat and relaxed.",
        sign_convention="positive = energy rises faster near the relaxed state",
        caveats="undefined when f(0) < 0.01 eV",
    ),
    DescriptorSpec(
        name="v4r_rumpling_stiffness_clean_parent_eV_per_A2",
        family="F2_rumpling_energetics",
        quantity_kind="energy_geometry_ratio",
        units="eV/A^2",
        arm="energy_dense",
        recipe="energy_stiffness",
        params={"state": "parent", "context": "clean"},
        variants=SINGLE,
        definition=(
            "k = 8 f(0.5) / (N_top sigma_1^2), sigma_1 = sigma_top of the "
            "unconstrained source (harmonic estimate from the half-amplitude "
            "point, since sum_i (dz_i)^2 = (1-a)^2 N_top sigma_1^2)"
        ),
        rationale="Effective restoring stiffness of the surface corrugation mode.",
        sign_convention="positive = stiff corrugation",
        caveats="undefined when sigma_1 < 0.02 A",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_clean_EH_minus_parent_eV_per_top_atom",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_ordering_delta",
        params={"classes": ["E", "H"], "context": "clean"},
        variants=EH_VARIANTS,
        definition=(
            "mean_{c in E,H} f_c(0)/N_top - f_P(0)/N_top (each f a matched "
            "within-state difference; the outer subtraction compares response "
            "magnitudes, never raw energies of different states)"
        ),
        rationale=(
            "Whether subsurface ordering changes how much the surface gains "
            "from rumpling."
        ),
        sign_convention="positive = ordering makes rumpling more stabilizing",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_H2O_minus_clean_parent_eV_per_top_atom",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_context_delta",
        params={
            "state": "parent",
            "context_a": "volmer_initial#p0",
            "context_b": "clean",
        },
        variants=SINGLE,
        definition="[f_P,H2O*(0) - f_P,clean(0)] / N_top (dry Volmer initial, pair 0)",
        rationale="Adsorbed water's effect on the rumpling stabilization.",
        sign_convention="positive = rumpling matters more with H2O*",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_H_minus_clean_parent_eV_per_top_atom",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_context_delta",
        params={"state": "parent", "context_a": "single_H", "context_b": "clean"},
        variants=SINGLE,
        definition="[f_P,H*(0) - f_P,clean(0)] / N_top (isolated H* at pair-0 H site)",
        rationale="Adsorbed hydrogen's effect on the rumpling stabilization.",
        sign_convention="positive = rumpling matters more with H*",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_OH_minus_clean_parent_eV_per_top_atom",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_context_delta",
        params={"state": "parent", "context_a": "single_OH", "context_b": "clean"},
        variants=SINGLE,
        definition=(
            "[f_P,OH*(0) - f_P,clean(0)] / N_top (isolated OH* at pair-0 water site)"
        ),
        rationale="Adsorbed hydroxyl's effect on the rumpling stabilization.",
        sign_convention="positive = rumpling matters more with OH*",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_volmer_step_parent_eV_per_top_atom",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_context_delta",
        params={
            "state": "parent",
            "context_a": "volmer_final#p0",
            "context_b": "volmer_initial#p0",
        },
        variants=SINGLE,
        definition=(
            "[f_P,H*+OH*(0) - f_P,H2O*(0)] / N_top: change of the rumpling "
            "stabilization across the dry Volmer step (pair 0)"
        ),
        rationale=(
            "Does surface corrugation stabilize the dissociated Volmer endpoint "
            "more than the intact one."
        ),
        sign_convention="positive = rumpling favours the dissociated endpoint",
    ),
    DescriptorSpec(
        name="v4r_ddE_flat_volmer_step_EH_ordering_eV_per_top_atom",
        family="F2_rumpling_energetics",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_ordering_context_delta",
        params={
            "classes": ["E", "H"],
            "context_a": "volmer_final#p0",
            "context_b": "volmer_initial#p0",
        },
        variants=EH_VARIANTS,
        definition=(
            "mean_{c in E,H} [f_c,final(0) - f_c,initial(0)] - [f_P,final(0) - "
            "f_P,initial(0)], all / N_top"
        ),
        rationale=(
            "Ordering-induced change of the corrugation contribution to the "
            "Volmer step."
        ),
        sign_convention="positive = ordering strengthens that contribution",
        caveats="difference of four matched differences; noisier than its parts",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_Ohigh_minus_clean_parent_eV_per_top_atom",
        family="F5_environment_response",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_env",
        recipe="energy_context_delta",
        params={"state": "parent", "context_a": "O_high", "context_b": "clean"},
        variants=SINGLE,
        definition="[f_P,O_high(0) - f_P,clean(0)] / N_top (0.25 ML O)",
        rationale="Oxygen-coverage dependence of the rumpling stabilization.",
        sign_convention="positive = rumpling matters more under O",
        library_tier="sparse",
        caveats="layout 0 only, x_Mo = 0.1..0.9; no independent replication",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_Olow_minus_clean_parent_eV_per_top_atom",
        family="F5_environment_response",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_env",
        recipe="energy_context_delta",
        params={"state": "parent", "context_a": "O_low", "context_b": "clean"},
        variants=SINGLE,
        definition="[f_P,O_low(0) - f_P,clean(0)] / N_top (0.0625 ML O)",
        rationale="Low-coverage oxygen dependence of the rumpling stabilization.",
        sign_convention="positive = rumpling matters more under O",
        library_tier="sparse",
        caveats="layout 0 only, x_Mo = 0.1..0.9; no independent replication",
    ),
    DescriptorSpec(
        name="v4r_dE_flat_water_minus_clean_parent_eV_per_top_atom",
        family="F5_environment_response",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_env",
        recipe="energy_context_delta",
        params={"state": "parent", "context_a": "water_clean#k0", "context_b": "clean"},
        variants=SINGLE,
        definition=(
            "[f_P,water(0) - f_P,clean(0)] / N_top; the water f is formed only "
            "within its own packing-0 cell (constrained copy of the same cell)"
        ),
        rationale="Explicit-solvent dependence of the rumpling stabilization.",
        sign_convention="positive = rumpling matters more under water",
        library_tier="sparse",
        caveats=(
            "layout 0 only; ordered-vs-parent water energies are never "
            "differenced (their cells differ)"
        ),
    ),
    DescriptorSpec(
        name="v4r_dE_flat_solvated_volmer_step_parent_eV_per_top_atom",
        family="F5_environment_response",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_env",
        recipe="energy_context_delta",
        params={
            "state": "parent",
            "context_a": "water_volmer_final#p0#k0",
            "context_b": "water_volmer_initial#p0#k0",
        },
        variants=SINGLE,
        definition=(
            "[f_P,solv-final(0) - f_P,solv-initial(0)] / N_top (packing 0, pair 0)"
        ),
        rationale="Corrugation contribution to the solvated Volmer step.",
        sign_convention="positive = rumpling favours the dissociated endpoint",
        library_tier="sparse",
        caveats="layout 0 only, x_Mo = 0.1..0.9; no independent replication",
    ),
    # ------------------------------------------------------------------ F3
    DescriptorSpec(
        name="v4r_ads_dsigma_H_parent_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "single_H", "metric": "dsigma_top"},
        variants=SINGLE,
        definition=(
            "sigma_top(P + H*) - sigma_top(P clean), isolated H* at the pair-0 H site"
        ),
        rationale="Hydrogen-induced change of surface corrugation.",
        sign_convention="positive = H* roughens the surface",
    ),
    DescriptorSpec(
        name="v4r_ads_dsigma_OH_parent_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "single_OH", "metric": "dsigma_top"},
        variants=SINGLE,
        definition=(
            "sigma_top(P + OH*) - sigma_top(P clean), isolated OH* at the pair-0 "
            "water site"
        ),
        rationale="Hydroxyl-induced change of surface corrugation.",
        sign_convention="positive = OH* roughens the surface",
    ),
    DescriptorSpec(
        name="v4r_ads_dsigma_H2O_parent_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "volmer_initial#p{pair}", "metric": "dsigma_top"},
        variants=VOLMER_VARIANTS,
        definition="sigma_top(P + H2O*) - sigma_top(P clean) (dry Volmer initial)",
        rationale="Water-adsorption-induced change of surface corrugation.",
        sign_convention="positive = H2O* roughens the surface",
    ),
    DescriptorSpec(
        name="v4r_ads_dsigma_volmer_step_parent_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "volmer_step#p{pair}", "metric": "dsigma_top"},
        variants=VOLMER_VARIANTS,
        definition=(
            "sigma_top(P + H*+OH*) - sigma_top(P + H2O*) (dry Volmer final minus "
            "initial, same pair)"
        ),
        rationale="Structural response of the surface along the dry Volmer step.",
        sign_convention="positive = dissociation roughens the surface",
    ),
    DescriptorSpec(
        name="v4r_ads_local_lift_H_parent_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "single_H", "metric": "local_lift"},
        variants=SINGLE,
        definition=(
            "mean dz~ (H* state vs clean) over top-layer metals within the "
            "in-plane first shell (1.2 x nearest metal-metal distance) of H"
        ),
        rationale="Local pull-out / push-in of the metals binding H*.",
        sign_convention="positive = binding metals lifted",
    ),
    DescriptorSpec(
        name="v4r_ads_local_lift_OH_parent_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "single_OH", "metric": "local_lift"},
        variants=SINGLE,
        definition=(
            "mean dz~ (OH* state vs clean) over top-layer metals within the "
            "in-plane first shell of the OH oxygen"
        ),
        rationale="Local pull-out of the metals binding OH*.",
        sign_convention="positive = binding metals lifted",
    ),
    DescriptorSpec(
        name="v4r_ads_ddsigma_H_EH_ordering_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="ordering_context",
        params={
            "context": "single_H",
            "metric": "dsigma_top",
            "classes": ["E", "H"],
            "combine": "mean",
        },
        variants=EH_VARIANTS,
        definition=(
            "mean_{c in E,H} [R_H(S_c) - R_H(P)], R_H(X) = sigma_top(X+H*) - "
            "sigma_top(X); adsorption-site class and index must match"
        ),
        rationale="Ordering-induced change of the H*-induced corrugation response.",
        sign_convention="positive = ordering amplifies the H* response",
    ),
    DescriptorSpec(
        name="v4r_ads_ddsigma_OH_EH_ordering_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="ordering_context",
        params={
            "context": "single_OH",
            "metric": "dsigma_top",
            "classes": ["E", "H"],
            "combine": "mean",
        },
        variants=EH_VARIANTS,
        definition="as the H* version, for isolated OH*",
        rationale="Ordering-induced change of the OH*-induced corrugation response.",
        sign_convention="positive = ordering amplifies the OH* response",
    ),
    DescriptorSpec(
        name="v4r_ads_ddsigma_volmer_step_EH_ordering_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="ordering_context",
        params={
            "context": "volmer_step#p{pair}",
            "metric": "dsigma_top",
            "classes": ["E", "H"],
            "combine": "mean",
        },
        variants=EH_VOLMER_VARIANTS,
        definition=(
            "mean_{c in E,H} [V(S_c) - V(P)], V(X) = sigma_top(X+H*+OH*) - "
            "sigma_top(X+H2O*) (dry, same pair; site classes must match)"
        ),
        rationale="Ordering-induced change of the Volmer-step structural response.",
        sign_convention="positive = ordering amplifies the step response",
    ),
    DescriptorSpec(
        name="v4r_ads_abs_ddsigma_OH_allclass_A",
        family="F3_adsorbate_structural_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="ordering_context",
        params={
            "context": "single_OH",
            "metric": "dsigma_top",
            "classes": list(SWAP_CLASSES),
            "combine": "abs_mean",
        },
        variants=SINGLE,
        definition="mean over A-H of |R_OH(S_c) - R_OH(P)| (rep0, site-matched)",
        rationale="Sensitivity of the OH* structural response to any ordering event.",
        sign_convention="non-negative",
        caveats="requires all eight classes with matching OH sites",
    ),
    # ------------------------------------------------------------------ F5
    DescriptorSpec(
        name="v4r_env_dsigma_Olow_parent_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "O_low", "metric": "dsigma_top"},
        variants=SINGLE,
        definition="sigma_top(P + O, 0.0625 ML) - sigma_top(P clean)",
        rationale="Low oxygen coverage effect on surface corrugation.",
        sign_convention="positive = O roughens the surface",
    ),
    DescriptorSpec(
        name="v4r_env_dsigma_Ohigh_parent_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "O_high", "metric": "dsigma_top"},
        variants=SINGLE,
        definition="sigma_top(P + O, 0.25 ML) - sigma_top(P clean)",
        rationale="High oxygen coverage effect on surface corrugation.",
        sign_convention="positive = O roughens the surface",
    ),
    DescriptorSpec(
        name="v4r_env_Ocov_slope_parent_A_per_ML",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A/ML",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "O_slope", "metric": "dsigma_top"},
        variants=SINGLE,
        definition=("[sigma_top(P+O_high) - sigma_top(P+O_low)] / (0.25 - 0.0625 ML)"),
        rationale="Coverage dependence of the oxygen-induced corrugation.",
        sign_convention="positive = rumpling grows with O coverage",
    ),
    DescriptorSpec(
        name="v4r_env_dsigma_water_parent_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "water_clean", "metric": "dsigma_top"},
        variants=SINGLE,
        definition=(
            "mean over water packings (equal weight, >= 2 of 3) of "
            "sigma_top(P + water_k) - sigma_top(P clean)"
        ),
        rationale="Explicit-solvent effect on surface corrugation.",
        sign_convention="positive = water roughens the surface",
    ),
    DescriptorSpec(
        name="v4r_env_dsigma_water_volmer_step_parent_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "water_volmer_step", "metric": "dsigma_top"},
        variants=SINGLE,
        definition=(
            "mean over packings of sigma_top(solvated final_k) - "
            "sigma_top(solvated initial_k)"
        ),
        rationale="Structural response along the solvated Volmer step.",
        sign_convention="positive = dissociation roughens the solvated surface",
    ),
    DescriptorSpec(
        name="v4r_env_dsigma_solvation_volmer_final_parent_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="parent_context",
        params={"context": "solvation_final", "metric": "dsigma_top"},
        variants=SINGLE,
        definition=(
            "mean over packings of sigma_top(solvated final_k) - "
            "sigma_top(dry final, pair 0)"
        ),
        rationale="Solvent effect on the corrugation of the H*+OH* endpoint.",
        sign_convention="positive = solvent roughens the endpoint",
    ),
    DescriptorSpec(
        name="v4r_env_ddsigma_Ohigh_EH_ordering_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="ordering_context",
        params={
            "context": "O_high",
            "metric": "dsigma_top",
            "classes": ["E", "H"],
            "combine": "mean",
        },
        variants=EH_VARIANTS,
        definition=(
            "mean_{c in E,H} [R_Oh(S_c) - R_Oh(P)], R_Oh(X) = sigma_top(X+O_high) "
            "- sigma_top(X); equal O stoichiometry required"
        ),
        rationale="Ordering-induced change of the O-induced corrugation response.",
        sign_convention="positive = ordering amplifies the O response",
    ),
    DescriptorSpec(
        name="v4r_env_ddsigma_water_EH_ordering_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="ordering_context",
        params={
            "context": "water_clean",
            "metric": "dsigma_top",
            "classes": ["E", "H"],
            "combine": "mean",
        },
        variants=EH_VARIANTS,
        definition=(
            "mean_{c in E,H} [W(S_c) - W(P)], W(X) = pack-mean sigma_top(X+water) "
            "- sigma_top(X); geometry only (no energy across water cells)"
        ),
        rationale="Ordering-induced change of the solvent-induced corrugation.",
        sign_convention="positive = ordering amplifies the water response",
    ),
    DescriptorSpec(
        name="v4r_env_abs_ddsigma_Ohigh_allclass_A",
        family="F5_environment_response",
        quantity_kind="geometry_change",
        units="A",
        arm="probe_core",
        recipe="ordering_context",
        params={
            "context": "O_high",
            "metric": "dsigma_top",
            "classes": list(SWAP_CLASSES),
            "combine": "abs_mean",
        },
        variants=SINGLE,
        definition="mean over A-H of |R_Oh(S_c) - R_Oh(P)| (rep0)",
        rationale="Sensitivity of the O-induced corrugation to any ordering event.",
        sign_convention="non-negative",
        caveats="requires all eight classes",
    ),
)


# Reference curves: existing-concept quantities recomputed for collinearity
# checks in the next milestone. They are NOT candidates.
REFERENCE: tuple[DescriptorSpec, ...] = (
    DescriptorSpec(
        name="ref_clean_parent_sigma_top_A",
        family="R_reference",
        quantity_kind="geometric_state",
        units="A",
        arm="clean_core",
        recipe="parent_state",
        params={"metric": "sigma_top"},
        variants=SINGLE,
        definition="sigma_top of the relaxed clean parent (= v3 rumpling std)",
        rationale="Baseline absolute rumpling; collinearity reference only.",
        sign_convention="non-negative",
        candidate=False,
    ),
    DescriptorSpec(
        name="ref_clean_dsigma_top_allclass_mean_A",
        family="R_reference",
        quantity_kind="geometry_change",
        units="A",
        arm="clean_core",
        recipe="clean_class",
        params={
            "metric": "dsigma_top",
            "classes": list(SWAP_CLASSES),
            "combine": "mean",
        },
        variants=CLEAN_VARIANTS,
        definition="signed mean over A-H of dsigma_top",
        rationale="Signed pooled susceptibility; collinearity reference only.",
        sign_convention="positive = ordering roughens on average",
        candidate=False,
    ),
    DescriptorSpec(
        name="ref_E_half_clean_parent_eV_per_top_atom",
        family="R_reference",
        quantity_kind="energy_difference",
        units="eV/top_atom",
        arm="energy_dense",
        recipe="energy_f",
        params={"state": "parent", "context": "clean", "amplitude": 0.5},
        variants=SINGLE,
        definition="f(0.5)/N_top for the clean parent",
        rationale="Half-amplitude point behind the stiffness/anharmonicity.",
        sign_convention="positive = rumpling stabilizes",
        candidate=False,
    ),
)


def all_specs() -> tuple[DescriptorSpec, ...]:
    return CATALOG + REFERENCE


def catalog_payload() -> list[dict[str, Any]]:
    return [spec.payload() for spec in all_specs()]


def catalog_sha256() -> str:
    text = json.dumps(
        {
            "library": LIBRARY_NAME,
            "version": LIBRARY_VERSION,
            "catalog": catalog_payload(),
            "thresholds": thresholds_payload(),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def thresholds_payload() -> dict[str, Any]:
    return {
        "CELL_ATOL_A": CELL_ATOL_A,
        "CONSTRAINED_Z_ATOL_A": CONSTRAINED_Z_ATOL_A,
        "SHELL_FACTOR": SHELL_FACTOR,
        "FIELD_EPS_A": FIELD_EPS_A,
        "MIN_RATIO_DENOMINATOR_A": MIN_RATIO_DENOMINATOR_A,
        "MIN_SOURCE_SIGMA_FOR_STIFFNESS_A": MIN_SOURCE_SIGMA_FOR_STIFFNESS_A,
        "MIN_FLAT_ENERGY_FOR_RATIO_EV": MIN_FLAT_ENERGY_FOR_RATIO_EV,
        "MIN_WATER_PACKS": MIN_WATER_PACKS,
        "MIN_LIBRARY_COVERAGE": MIN_LIBRARY_COVERAGE,
        "MAX_ANCHOR_LATERAL_SHIFT_A": MAX_ANCHOR_LATERAL_SHIFT_A,
        "ANCHOR_OH_BOND_A": ANCHOR_OH_BOND_A,
        "OXYGEN_COVERAGE_ML": OXYGEN_COVERAGE_ML,
    }


def validate_catalog() -> None:
    names = [s.name for s in all_specs()]
    if len(names) != len(set(names)):
        raise ValueError("duplicate descriptor names in the v4 catalog")
    for spec in all_specs():
        if spec.arm not in ARMS:
            raise ValueError(f"{spec.name}: unknown arm {spec.arm!r}")
        if spec.quantity_kind not in QUANTITY_KINDS:
            raise ValueError(f"{spec.name}: unknown quantity kind")
        if not spec.variants or spec.variants[0] != "primary":
            raise ValueError(f"{spec.name}: first variant must be 'primary'")
        if spec.candidate and not spec.name.startswith(DESCRIPTOR_PREFIX):
            raise ValueError(f"{spec.name}: candidates must start with v4r_")

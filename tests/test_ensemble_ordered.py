from __future__ import annotations

import json
from importlib import metadata as importlib_metadata

import pytest

from presage.ensemble.config import OrderedPhaseConfig
from presage.ensemble.ordered import (
    find_prototype_entry,
    recover_ordered_phase,
    recover_ordered_phases,
)

from .ensemble_helpers import production_config

_EXPECTED_PYMATGEN_VERSION = importlib_metadata.version("pymatgen")
_EXPECTED_PYMATGEN_CORE_VERSION = importlib_metadata.version("pymatgen-core")


def _phase(config, name):
    return next(p for p in config.ordered_phases if p.name == name)


def test_required_phases_are_configured():
    names = [p.name for p in production_config().ordered_phases]
    assert names == ["Ni4Mo", "Ni3Mo", "NiMo"]


def test_ni4mo_uses_the_expected_aflow_prototype_label():
    phase = _phase(production_config(), "Ni4Mo")
    assert phase.aflow_label == "AB4_tI10_87_a_h"
    assert phase.strukturbericht == "D1_a"
    assert phase.expected_x_Mo == 0.20
    assert phase.species_map == {}
    assert find_prototype_entry(phase.aflow_label) is not None


def test_ni4mo_is_recovered_with_correct_stoichiometry_and_symmetry():
    config = production_config()
    generated, issues = recover_ordered_phase(_phase(config, "Ni4Mo"), config)
    assert issues == []
    assert generated is not None
    symbols = generated.atoms.get_chemical_symbols()
    assert len(generated.atoms) == 5
    assert symbols.count("Ni") == 4
    assert symbols.count("Mo") == 1
    assert generated.target_x_Mo == 0.20
    assert generated.extra_fields["aflow_label"] == "AB4_tI10_87_a_h"
    assert generated.extra_fields["space_group_number"] == 87
    assert generated.extra_fields["prototype_volume_rescaled"] is False
    assert generated.extra_fields["pymatgen_version"] == _EXPECTED_PYMATGEN_VERSION
    assert (
        generated.extra_fields["pymatgen_core_version"]
        == _EXPECTED_PYMATGEN_CORE_VERSION
    )
    assert generated.source_metadata is not None
    assert generated.source_metadata["pymatgen_version"] == _EXPECTED_PYMATGEN_VERSION
    assert (
        generated.source_metadata["pymatgen_core_version"]
        == _EXPECTED_PYMATGEN_CORE_VERSION
    )


def test_ni3mo_is_recovered_via_documented_species_substitution():
    config = production_config()
    generated, issues = recover_ordered_phase(_phase(config, "Ni3Mo"), config)
    assert issues == []
    assert generated is not None
    symbols = generated.atoms.get_chemical_symbols()
    assert len(generated.atoms) == 8
    assert symbols.count("Ni") == 6
    assert symbols.count("Mo") == 2
    assert generated.target_x_Mo == 0.25
    assert generated.extra_fields["aflow_label"] == "A3B_oP8_59_bf_a"
    assert generated.extra_fields["space_group_number"] == 59
    substitution = json.loads(generated.extra_fields["species_substitution_json"])
    assert substitution == {"Cu": "Ni", "Ti": "Mo"}
    assert generated.extra_fields["prototype_volume_rescaled"] is True
    assert generated.extra_fields["pymatgen_version"] == _EXPECTED_PYMATGEN_VERSION
    assert (
        generated.extra_fields["pymatgen_core_version"]
        == _EXPECTED_PYMATGEN_CORE_VERSION
    )


def test_ni3mo_volume_is_rescaled_to_the_interpolated_ni_mo_atomic_volume():
    from presage.ensemble.composition import interpolated_atomic_volume_A3

    config = production_config()
    generated, _ = recover_ordered_phase(_phase(config, "Ni3Mo"), config)
    assert generated is not None
    volume_per_atom = generated.atoms.get_volume() / len(generated.atoms)
    expected = interpolated_atomic_volume_A3(0.25, config.elemental)
    assert volume_per_atom == pytest.approx(expected, rel=1e-9)


def test_missing_nimo_delta_creates_an_explicit_issue_and_no_fallback_structure():
    config = production_config()
    generated, issues = recover_ordered_phase(_phase(config, "NiMo"), config)
    assert generated is None, "PRESAGE must never fabricate a NiMo delta structure"
    assert len(issues) == 1
    assert issues[0].issue_code == "ordered_phase_prototype_unavailable"
    assert issues[0].severity == "warning"
    assert "invent" in issues[0].message.lower()

    details = json.loads(issues[0].details_json)
    assert details["pymatgen_version"] == _EXPECTED_PYMATGEN_VERSION
    assert details["pymatgen_core_version"] == _EXPECTED_PYMATGEN_CORE_VERSION


def test_recover_ordered_phases_continues_past_a_missing_phase():
    structures, issues = recover_ordered_phases(production_config())
    assert sorted(s.subtype for s in structures) == ["Ni3Mo", "Ni4Mo"]
    assert [i.issue_code for i in issues] == ["ordered_phase_prototype_unavailable"]


def test_unknown_prototype_label_is_reported_not_fabricated():
    config = production_config()
    bogus = OrderedPhaseConfig(
        name="NotAPhase",
        aflow_label="ZZ_does_not_exist",
        expected_x_Mo=0.50,
        expected_reduced_formula="NiMo",
    )
    generated, issues = recover_ordered_phase(bogus, config)
    assert generated is None
    assert issues[0].issue_code == "ordered_phase_prototype_not_found"
    assert issues[0].severity == "error"


def test_composition_mismatch_is_rejected_rather_than_accepted():
    config = production_config()
    wrong = OrderedPhaseConfig(
        name="Ni4Mo",
        aflow_label="AB4_tI10_87_a_h",
        expected_x_Mo=0.20,
        expected_reduced_formula="Ni3Mo",  # deliberately wrong
    )
    generated, issues = recover_ordered_phase(wrong, config)
    assert generated is None
    assert issues[0].issue_code == "ordered_phase_composition_mismatch"


def test_symmetry_mismatch_is_rejected_rather_than_accepted():
    config = production_config()
    wrong = OrderedPhaseConfig(
        name="Ni4Mo",
        aflow_label="AB4_tI10_87_a_h",
        expected_x_Mo=0.20,
        expected_reduced_formula="Ni4Mo",
        expected_space_group_number=225,  # deliberately wrong
    )
    generated, issues = recover_ordered_phase(wrong, config)
    assert generated is None
    assert issues[0].issue_code == "ordered_phase_symmetry_mismatch"


def test_ordered_structures_are_unconstrained_and_periodic():
    structures, _ = recover_ordered_phases(production_config())
    for generated in structures:
        assert all(generated.atoms.get_pbc())
        assert list(generated.atoms.constraints) == []

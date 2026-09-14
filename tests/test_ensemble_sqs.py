from __future__ import annotations

import pytest

from presage.ensemble.sqs import generate_one_sqs, generate_sqs_ensemble
from presage.structures.model import portable_from_ase

from .ensemble_helpers import production_config, small_config

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _tiny(tmp_path, **overrides):
    return small_config(tmp_path, **overrides)


def test_small_sqs_is_deterministic_for_the_same_seed(tmp_path):
    config = _tiny(tmp_path)
    first = generate_one_sqs(x_Mo=0.25, lattice="fcc", replicate=0, config=config)
    second = generate_one_sqs(x_Mo=0.25, lattice="fcc", replicate=0, config=config)
    assert first.seed == second.seed
    assert (
        portable_from_ase(first.atoms).structure_id
        == portable_from_ase(second.atoms).structure_id
    )


def test_sqs_has_exact_target_composition_and_atom_count(tmp_path):
    config = _tiny(tmp_path)
    generated = generate_one_sqs(x_Mo=0.25, lattice="fcc", replicate=0, config=config)
    symbols = generated.atoms.get_chemical_symbols()
    assert len(generated.atoms) == config.sqs.n_atoms == 8
    assert symbols.count("Mo") == 2
    assert symbols.count("Ni") == 6


def test_sqs_is_fully_periodic_and_unconstrained(tmp_path):
    generated = generate_one_sqs(
        x_Mo=0.25, lattice="fcc", replicate=0, config=_tiny(tmp_path)
    )
    assert all(generated.atoms.get_pbc())
    assert list(generated.atoms.constraints) == []


def test_replicate_seeds_differ_and_can_produce_distinct_structures(tmp_path):
    # A larger, better-annealed cell than the minimal test config so that
    # independent replicates genuinely explore different realizations.
    config = _tiny(tmp_path, sqs={"n_atoms": 16, "n_steps": 400})
    first = generate_one_sqs(x_Mo=0.25, lattice="fcc", replicate=0, config=config)
    second = generate_one_sqs(x_Mo=0.25, lattice="fcc", replicate=1, config=config)
    assert first.seed != second.seed
    assert (
        portable_from_ase(first.atoms).structure_id
        != portable_from_ase(second.atoms).structure_id
    )


def test_sqs_records_provenance(tmp_path):
    config = _tiny(tmp_path)
    generated = generate_one_sqs(x_Mo=0.25, lattice="fcc", replicate=0, config=config)
    extra = generated.extra_fields
    assert extra["lattice_family"] == "fcc"
    assert extra["sqs_replicate"] == 0
    assert extra["sqs_pair_cutoff_A"] == config.sqs.pair_cutoff_A
    assert extra["sqs_triplet_cutoff_A"] == config.sqs.triplet_cutoff_A
    assert extra["sqs_n_steps"] == config.sqs.n_steps
    assert extra["sqs_cluster_vector_length"] >= 1
    assert extra["icet_version"]
    assert extra["starting_lattice_constant_A"] > 0
    assert generated.family == "sqs"
    assert generated.subtype == "fcc_sqs"


def test_bcc_sqs_uses_the_bcc_starting_lattice(tmp_path):
    config = _tiny(tmp_path)
    generated = generate_one_sqs(x_Mo=0.50, lattice="bcc", replicate=0, config=config)
    assert generated.subtype == "bcc_sqs"
    assert generated.extra_fields["lattice_family"] == "bcc"
    symbols = generated.atoms.get_chemical_symbols()
    assert symbols.count("Mo") == symbols.count("Ni") == 4


def test_small_ensemble_covers_every_configured_lattice_and_replicate(tmp_path):
    config = _tiny(tmp_path)
    generated = list(generate_sqs_ensemble(config))
    assert (
        len(generated)
        == (len(config.sqs.fcc_x_Mo) + len(config.sqs.bcc_x_Mo)) * config.sqs.replicates
    )
    assert {g.subtype for g in generated} == {"fcc_sqs", "bcc_sqs"}


def test_sqs_rejects_a_composition_that_is_not_exactly_representable(tmp_path):
    config = _tiny(tmp_path)
    with pytest.raises(ValueError):
        generate_one_sqs(x_Mo=0.07, lattice="fcc", replicate=0, config=config)


# --- Production configuration guard ---------------------------------------


def test_production_config_requests_40_atoms_and_30000_steps():
    sqs = production_config().sqs
    assert sqs.n_atoms == 40
    assert sqs.n_steps == 30000
    assert sqs.replicates == 2
    assert sqs.include_smaller_cells is False
    assert sqs.pair_cutoff_A == 5.0
    assert sqs.triplet_cutoff_A == 3.5
    assert sqs.fcc_x_Mo == [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    assert sqs.bcc_x_Mo == [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def test_production_sqs_compositions_are_exactly_representable_in_40_atoms():
    from presage.ensemble.composition import exact_atom_counts

    sqs = production_config().sqs
    for x_Mo in [*sqs.fcc_x_Mo, *sqs.bcc_x_Mo]:
        n_ni, n_mo = exact_atom_counts(x_Mo, sqs.n_atoms)
        assert n_ni + n_mo == 40

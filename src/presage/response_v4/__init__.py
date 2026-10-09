"""Outcome-blind response-descriptor library for the rumpling-response v4
campaign.

This package READS the completed, signed-off v4 runtime (frozen plan,
per-node results and the already-aggregated v3-contract descriptor table)
and WRITES a new, append-only analysis directory. It never modifies the v4
plan or results, never launches a calculation, and never reads historical
experimental outcomes, descriptor associations or evaluation artifacts:
every input path goes through `presage.response_v4.guard.ResponseLedger`.

Layout of the package:

    contract.py      constants, analysis arms, thresholds, descriptor catalog
    guard.py         anti-leakage input ledger (forbidden path fragments)
    keys.py          v4 hypothesis-key grammar (parse, never guess)
    index.py         plan loading, node selection, node_result/spec reading
    structures.py    compact structure cache + root-tracked layer membership
    metrics.py       pure numpy geometry (rumpling, species, fields)
    observations.py  matched contrasts and constrained-rumpling energies
    descriptors.py   catalog recipes -> per-layout descriptor values
    aggregate.py     equal-weight curves, coverage and reproducibility
    pipeline.py      staged, append-only orchestration and frozen manifest
"""

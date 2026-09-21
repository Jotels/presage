"""PRESAGE v3: the Ni-Mo surface chemical-ordering landscape campaign.

Planning and hypothesis generation (`plan`, `keys`, `swaps`, `doubles`,
`probes`, `migration`, `contract`, `recipe_bridge`, `caps`, `store`,
`audit`), and the execution layer that runs the FROZEN plan
(`materialize`, `execution`, `runtime_reuse`, `extract`, `slurm`,
`execution_audit`).

The planning half loads no model and submits nothing. The execution half
loads UMA in `run-bundle --execute` and calls `sbatch` in
`launch --submit`, and nowhere else: `slurm-render` is always a dry run.

NOTHING in this package -- planning or execution -- reads any HER outcome,
eta100 value, experiment ranking, descriptor association, evaluation
artifact or post-hoc result, and nothing here ever writes to the frozen
production_v2 tree.
"""

"""Experiment collection: generate and submit SLURM experiment grids, build
probe shards, and gather runtime/energy logs into the CSVs under data/.

Runs on the cluster, in the data-curation pipeline's own environment
(install with `pip install --no-deps -e .` there plus the [collect] extra's
packages). Nothing here imports JAX.
"""

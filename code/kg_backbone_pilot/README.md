# Alternative KG backbone qualification

This isolated pilot implements the six representation families in LMPNN Appendix D:
ComplEx, RESCAL, TransE, DistMult, ConvE and RotatE. It reuses the frozen CLMPT
shared encoder, full13 sampler, candidate pools, validation evaluator, own-LOO
calibration and separate raw/calibrated checkpoint selector. It trains backbone
parameters during the query stage. Production source files remain separate.

These are fixed-budget implementation qualifications, not reported experimental
results or reproductions of each family's published training recipe. Each entity
has 800 real coordinates; relation parameter counts differ. ConvE uses a 20×40
embedding grid, 32 filters, a separate output bias, and an explicitly resolved
reciprocal relation for reverse messages. Query training holds its pretrained
batch-normalization statistics fixed because query arity buckets may contain one
row; affine parameters and dropout remain trainable/active. The output bias is
used for ConvE pretraining, while query scoring retains the shared cosine readout.

## Setup and mathematical checks

Create a dedicated environment with `uv venv .venv-backbone-pilot` and install
`uv pip install --python .venv-backbone-pilot/bin/python -r code/kg_backbone_pilot/requirements.txt`.
Select a PyTorch wheel appropriate to the CUDA runtime if needed. Run from the
repository root:

```bash
python code/kg_backbone_pilot/check_operators.py --output operator-checks.json
python code/kg_backbone_pilot/check_query.py --output query-checks.json
python code/kg_backbone_pilot/check_resume.py --output resume-checks.json
```

These use synthetic CPU tensors, including both message directions, score
consistency, gradients, singleton ConvE execution, strict weight reload, chunked
cross-entropy and an exact optimizer/RNG continuation. They do not load benchmark
examples. The query check also compares ComplEx scores exactly with the pinned
query implementation.

## Prepare and run qualifications

Pass the existing frozen input root and its production query protocol. The
preparer reads graph vocabularies and completion records; it creates no graphs,
folds, queries or materialized phenotype links. The default is six matched PFS,
fold-0, seed-0 cells, each with 50 pretraining updates and 10 query updates.
`--scope all` prepares 60 cells: seven main modalities and three excluded-cohort
modalities for each backbone. The excluded cohort retains its existing split.

```bash
python code/kg_backbone_pilot/make_configs.py \
  --inputs INPUT_ROOT --query-protocol FROZEN_QUERY_PROTOCOL \
  --output CONFIG_ROOT --run-root RUN_ROOT
```

Configurations initially refuse execution: the backbone-specific pretraining
learning rate, regularizer and weight are deliberately unset. A reviewed recipe
file can be supplied through `--reviewed-recipes recipes.json`, with one entry per
backbone, for example the existing ComplEx recipe:

```json
{"complex":{"reviewed":true,"learning_rate":0.2,"regularizer":"n3","regularization_weight":0.05,"provenance":"Frozen ComplEx recipe; qualification uses a shorter matched budget"}}
```

The adapter supports exact one-versus-all cross-entropy with Adagrad and explicit
`none`, `l2` or `n3` penalties. The N3 penalty uses complex magnitudes for ComplEx.
Using this objective for another family is an experimental adaptation and requires
a reviewed recipe. It is not the LMPNN training reproduction: that paper used
externally pretrained, model-specific LibKGE checkpoints. No HPO or TEST access is
implemented.

On an allocated CUDA device, use the same command again to resume after a pause:

```bash
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python code/kg_backbone_pilot/run.py --config CELL/pretrain.json --output RUN/pretrain
python code/kg_backbone_pilot/make_configs.py \
  --bind-initializer RUN/pretrain/initializer.pt --query-config CELL/query.json
PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python code/kg_backbone_pilot/run.py --config CELL/query.json --output RUN/query
```

`--pause-at-step N` provides an intentional resume boundary. Exit 75 means a full
state was saved for continuation; a completed run exits 0. Keep source and config
bytes unchanged between continuations. Recreate configs after moving the source
and data to a different path, before starting a trajectory.

Each run writes an identity, fsynced update log with timing and CUDA peak memory,
immutable full checkpoints, an atomic progress pointer and a completion receipt.
Query runs retain every evaluated model and its raw per-case validation score
matrix under `fits/`, with both readouts and the existing selector recorded.
Interrupted log tails are preserved in recovery files. Checkpoints are retained;
plan storage accordingly. Pretraining scores distance models in small candidate
blocks with activation recomputation to bound peak memory. Actual throughput,
CUDA determinism and full-bank memory fit still require allocated qualification.

The pretraining regularizer can optionally receive separate entity/relation
coefficients through `factor_regularization_weights`. `regularization_mode` is
`batch_occurrence` by default, or `whole_table`; whole-table mode counts the
shared entity table twice and the relation table once. These fields are part of
the configuration identity. Coefficients must already include any source-specific
normalization such as division by the regularizer power.

## Source-informed five-model exploratory pilot

Use `make_source_configs.py` for the fixed source-informed five-alternative PFS pilot; no new ComplEx run is enabled. Default budgets are10,000 pretraining updates and2,500 query updates, eval500 and pretraining checkpoint5000. This supports model-specific Adam/Adagrad, sampled KL/BCE or one-versus-all CE, initializer/dropout/regularizer settings and phase normalization. It retains the existing frozen graph and query protocol. See `notes/backbone-comparison-20261216/implementation/source-specific-v2/LAUNCH-PACKET.md` for reviewed recipes, accepted adaptations, resource measurements and resume commands. `check_source_objectives.py` checks source loss reductions/gradients and DistMult batch-negative dropout masks with synthetic data.

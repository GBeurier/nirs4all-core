# Catalog runner protocol v1

From the Core checkout, select the same Methods library as for native
qualification via `NIRS4ALL_METHODS_LIB` and `N4M_EXPECTED_LIBRARY_SHA256`.
Use Cargo source patches for unpublished owner crates as in the other Rust tests.

```sh
python ../nirs4all-methods/catalog/scripts/render_profile_crosswalk.py --output "$TMPDIR/profiles.json"
cargo build -p nirs4all --example catalog_runner
runner="${CARGO_TARGET_DIR:-target}/debug/examples/catalog_runner"
python tests/parity/catalog/run.py "$TMPDIR/profiles.json" "$runner" "$TMPDIR/catalog" --baseline
python tests/parity/catalog/guards.py "$runner"
```

The owner crosswalk reads the YAML and generated manifest specifications.
The runner's `--manifest` returns the loaded manifest and build identity.
The driver checks ABI, IDs and roles, joins the remaining dedicated and
composed entries, and records a row per method and role. A dual-role method
counts once in the ID denominator and twice in the role denominator.

Each process reads one JSON object with `schema_version: 1`, a `fixture`
ID, the public `request` and a `direct` array of independent native fits.
For these cases the array contains the authorized refit, odd-indexed training
rows with even-indexed probes, then even-indexed training rows with odd-indexed
probes. Each fit supplies its own matrix, responses, probe IDs and applicable
operands. The runner returns the same version and ID with `cli` (direct Rust
binding) and `n4a` (public Core workflow) cells. Each cell has `status`,
`elapsed_ns` and either typed output or a failure reason.

Compare ordered sample IDs and one-column predictions exactly. The direct
cell emits three prediction blocks. The SDK emits refit and concatenated
out-of-fold predictions. Transform and selector cases compare downstream
predictions. For each fold, change one excluded spectrum and response, skip
the direct fits, and compare the other eleven fixed validation predictions
with the original run. The guard script checks refusal reasons, paired feature
order, repetitions, group identity and retained-test isolation.

`inventory.tsv` is the current Rust snapshot. The driver writes a fresh copy,
`index.json`, `records.jsonl` and an extra conditional EPO case in
`conditional.json`. Records include the build, defaults, required parameters,
executed inputs, actual results and outstanding routes. Pending means
unmeasured, including methods with existing APIs. Omit `--baseline` for the
complete coverage gate, which fails on pending fixtures as well as comparison
failures. Only measured operations contribute passes. Archive replay, complete
intermediate matrices and independent scientific oracles need separate evidence.

## Declaring inputs for a native step

`operands.json` contains executable examples. Keep numerical `params` separate
from `fit_inputs`. On the public request, put provider data in `operands` alongside
`dataset` and `pipeline`. For example, the following step selects the response
and reads a measured weight from `operands.metadata.weight` by sample identity.

```json
{
  "method_id": "models.regularized.weighted_pls",
  "role": "regressor",
  "fit_inputs": {
    "y": {"target": "response"},
    "sample_weight": {"metadata": "weight"}
  }
}
```

- Use `{"target":"response"}` for a named response or classification label.
  Required supervised fits exclude masked rows before gathering operands.
- Weights, external measurements, groups and internal fold IDs can reference
  a metadata column or a `values` map keyed by sample ID. Groups also accept
  `{"relations":true}` and weights accept `{"influence":true}`.
- Internal folds accept `{"folds":{"7":["a","b"],"9":["c","d"]}}` when the
  restricted partition is valid, or a DAG `inner_cv` specification to generate
  folds inside the effective training view.
- Use `{"source":true}` for feature groups, blocks or the source axis. Axis
  references can require a unit. Explicit axis coordinates are keyed by
  feature ID with a unit. Blocks and groups also accept a `features` map or
  the existing ordered array form.
- `target_domain` (alias `X_target`) names an entry in `operands.domains`.
  Each domain has `mode` (`paired` or `independent`), ordered `feature_ids`,
  ID-keyed `rows` and optional `origins`. Independent identities must be
  disjoint from the complete population, including retained rows.
- `draws` is a list of recorded scopes. Each has a node ID, phase, fold ID,
  explicit candidate parameters, ordered sample IDs and call records. See
  `materialize` in `run.py` for the precise JSON spelling and fold order.
- A step retaining training rows requires explicit
  `"allow_training_rows_in_artifact": true`. The recipe refuses permission
  flags in numerical parameters or candidate overrides.

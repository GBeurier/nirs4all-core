# Catalog runner protocol v1

From the Core checkout, select the same Methods library as for native
qualification via NIRS4ALL_METHODS_LIB and N4M_EXPECTED_LIBRARY_SHA256.
Use Cargo source patches for unpublished owner crates as in the other Rust tests.

```sh
python ../nirs4all-methods/catalog/scripts/render_profile_crosswalk.py --output "$TMPDIR/profiles.json"
cargo build -p nirs4all --example catalog_runner
python tests/parity/catalog/run.py "$TMPDIR/profiles.json" "${CARGO_TARGET_DIR:-target}/debug/examples/catalog_runner" "$TMPDIR/catalog" --baseline
```

The owner crosswalk reads the YAML and generated manifest specifications.
The runner's `--manifest` returns the actual loaded JSON. The driver joins
them by ID and checks role coverage before issuing one JSON request per
process on stdin. The request has schema_version 1, a fixture ID and a
public request object. Return one JSON object with the same version and ID,
plus cli (direct binding) and n4a (public SDK) cells. Each cell has status,
elapsed_ns and either typed output or a failure reason. Here output is the
ordered final sample_ids and one-column values. Transform cases compare
their downstream predictions. Input rows are the whole authorized refit
cohort in ID order, with two interleaved CV folds and one candidate.
No archive, independent scientific reference or fold-locality verdict is
implied by refit agreement.

The output index counts method-role cells. records.jsonl includes the
inventory, resolved defaults, required parameters, executable requests,
actual results and missing routes. inventory.tsv is the initial Rust
snapshot. Pending means unmeasured, including methods with existing APIs.
Omit --baseline for the complete coverage gate, which fails on pending
fixtures as well as comparison failures. Additional operations need their
own typed comparisons before they can contribute passing cells.

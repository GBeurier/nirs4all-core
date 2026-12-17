# Native project history

This experimental local CPU profile provides one project per new directory.
Use it for explicit retention of complete `nirs4all.native-multimodal.v1`
exports, including fitted state and training evidence. Treat the directory
as private. Work on a trusted local filesystem. No worker, interpreter
selection, package installation or Methods library is required for inspection.
The existing [Python snapshot bridge](workspace-session-bridge.md) and SDK
SQLite v5 readers remain separate. No migration or export of either store
is implicit.

## A round trip

Use an installed Core build with the `workspace` command. Start with the
[public multimodal inputs](native_multimodal_contract.md) and an explicit
run ID. Each call opens and closes the catalog.

```python
from nirs4all_core import native_workspace, run_multimodal

native_workspace("fruit", "create", project_id="fruit")
native_workspace("fruit", "save_recipe", recipe_id="ridge.1",
                 pipeline=pipeline, source_policies=policies)
model = run_multimodal(data, pipeline, policies, run_id="batch.1")
model.export("first.json")
native_workspace("fruit", "append", recipe_id="ridge.1",
                 run_id="batch.1", artifact="first.json")
```

In R, use `nirs4all_native_workspace("fruit", "list", read_only = TRUE)`.
For a second append use `nirs4all_run_multimodal` with a distinct run ID and
`nirs4all_native_multimodal_export` followed by the same fields in a named
list. In Octave, use the installed ZIP and CLI.

```matlab
[view, raw] = nirs4all.nativeWorkspace('fruit', 'query', ...
    struct('run_id', 'batch.1'), 'readOnly', true);
disp(view.result.targets(1).score_set)
```

The [Node reader](../examples/adapters/read-workspace.mjs) and
[Go reader](../examples/adapters/read-workspace.go) use only the CLI
and their standard libraries. Set `NIRS4ALL_CORE_CLI` to the executable
or put it on PATH. The optional second argument selects one run.

```sh
node examples/adapters/read-workspace.mjs fruit
node examples/adapters/read-workspace.mjs fruit batch.1
go run examples/adapters/read-workspace.go fruit batch.1
```

Keep the original JSON for lossless exchange. R exposes it as
`attr(response, "native_json")`. Octave exposes the second output. Re-encoding
decoded host arrays can change singleton dimensions and integer precision.

## Command contract

Run `nirs4all-core-archive workspace --workspace DIR --input request.json`.
An optional `--output` names a new file. A successful response contains
`schema`, stable `workspace_id`, `project_id`, integer `revision` and `result`.
Failure returns a nonzero exit and a diagnostic on stderr. A missing reply
does not establish rollback. Retry the identical append or list the catalog.

```json
{"schema":"nirs4all.native-workspace.v1","read_only":true,"operation":{"name":"list"}}
```

| Operation | Fields and semantics |
| --- | --- |
| create | `project_id`. Requires an absent directory under an existing parent. Starts at revision zero. |
| save_recipe | `recipe_id`, `pipeline`, `source_policies`. Save an immutable typed draft. A new revision needs a new ID. Scientific admission happens in the native run. |
| append | `run_id`, `recipe_id`, local `artifact` path. Core checks the package, DAG outcomes, ordered per-target run IDs and recipe. The original bytes are copied by SHA-256. |
| list | Read a consistent catalog revision including recipes, run references and unavailable host requirements. Does not scan artifact bytes or certify their current availability. |
| query | `run_id`. Verify the stored digest and return source projection provenance and per-target DAG evidence including folds, training influence, OOF predictions, truth masks and score sets. |
| register | `artifact_id`, `controller`, `requirements`. Record an unavailable external prediction dependency. Each node has a unique `node`, a `runtime` identifier and a lowercase `lock_sha256` reference. Optionally retain opaque state as described below. |
| backup | `destination`. Copy the committed revision to a new directory outside the project. |
| export_state | `artifact_id`, `destination`. Extract verified opaque bytes into a new file outside the project. |
| predict | `artifact_id` (the native run ID or external identifier), `prediction_id`, target-free `dataset`. External dependencies refuse with `unavailable_controller` before dispatch. Native replay requires explicit local `--methods-library` and passes through the usual native validator. |

All catalog entry IDs share one namespace. Use ASCII letters, digits,
period, underscore, colon and hyphen. Repeating an identical write returns
the original revision. A different entry at that ID fails with
`identity_conflict`. Reusing a different run's export fails with
`run_identity_mismatch`. Reads use a read-only SQLite connection.
`read_only` additionally rejects mutation before opening a directory.

The SQLite catalog indexes immutable files under `objects/`. Publication
flushes the validated bytes and directory before committing the reference.
An interrupted writer can leave an unreferenced file. No automatic cleanup
policy is implied. Move the entire closed directory together. Scores and
prediction order come directly from DAG. Join each truth and prediction
by unit ID and respect `validity_masks`. The dense native results V2 row
does not carry these masks, so this profile keeps the complete original
envelope. No SQL score table or reconstructed metric is involved.

This is a local pilot. It does not import untrusted catalogs, run external
controllers, recover missing dependencies, support concurrent network
storage, or provide general cross-run ranking, migration or incremental backups.

## Private backup and opaque state

Use a new local directory with an existing parent. The backup has the same
workspace ID and revision. Open the copy directly to restore it. Keep one
active copy per identity. There is no reconciliation of divergent writes.

```python
native_workspace("fruit", "backup", destination="saved", read_only=True)
native_workspace("saved", "list", read_only=True)
```

SQLite copies the catalog at one committed revision. Core then releases
the read transaction and streams only referenced immutable objects, checking
their SHA-256 before publication. A missing or corrupt object fails the
copy. Writers may stage or append while the backup copies objects.
A backup is private, including retained fitted states. This operation
does not create an exchange bundle, capture local installations, or grant
execution rights.

To retain an unavailable controller's original bytes, supply this optional
`state` field to `register` alongside the requirements. Use the actual
expected digest from the producer. The input path is local to this request.

```python
state = {"artifact": "refit.bin", "codec": "example.v1", "sha256": expected_digest}
native_workspace("fruit", "register", artifact_id="custom",
                 controller="lab.regressor", requirements=requirements, state=state)
native_workspace("fruit", "export_state", artifact_id="custom",
                 destination="restored.bin", read_only=True)
```

The catalog carries just the codec identifier and digest for the state.
Core never decodes these bytes, even if a matching runtime is installed.
Only the originating host can decide whether to trust and load them.
The two copy operations permit a read-only source and refuse existing
destinations. An external reference without retained state returns
`missing_state` on extraction.

## Qualification

Use the [shared installed journey](../tests/parity/workflows/README.md).
The separate Python tests in `bindings/python/tests/test_native_workspace.py`
exercise interruption, idempotency, forged scores and damaged objects.

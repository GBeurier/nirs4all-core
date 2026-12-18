# Go process adapter

[read-workspace.go](read-workspace.go) uses the Go standard library and an
installed Core CLI. Set `NIRS4ALL_CORE_CLI` to the trusted executable or put
`nirs4all-core-archive` on PATH. The workspace operations are read-only.
Native execution also requires a compatible `N4M_LIBRARY_PATH`.

```sh
go build -o ./client examples/adapters/read-workspace.go
./client PROJECT
./client PROJECT RUN_ID
./client PROJECT RUN_ID --plan

./client --portable tests/parity/fixtures/portable_methods_pipeline.json dense.json
./client --fit run:go train.json pipeline.json policies.json model.json
./client --load model.json
./client --predict run:cold model.json predict.json
./client --retrain run:new model.json train.json retrained.json
```

The portable command takes a JSON recipe and a dense JSON dataset with
`X`, `y` and optional sample IDs. The multimodal commands use IO dataset
records, the native pipeline and source policies. Fit and retrain export to
a **new** file. Load validates a saved model without fitting. Predict takes
target-free data and returns the owner JSON, including prediction identities
and lineage. Errors go to stderr with nonzero status.

Run `python tests/parity/workflows/go_native.py` from the Core root with Go,
the installed Python parity dependencies, and absolute paths in both
environment variables. The [test](../../tests/parity/workflows/go_native.py)
prepares the existing dense and ragged cases, checks the independent oracles
and exercises refusals. Each Go process runs with an empty tool directory on
PATH. Python supplies the test harness only.

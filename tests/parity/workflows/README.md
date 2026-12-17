# Shared CPU workflow tests

Run from the Core checkout on Linux with the candidate Core wheel, IO,
Methods, NumPy, sklearn, pytest and R package installed. Unpack the Core
Octave ZIP. Set `NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH` to absolute files
and `N4M_EXPECTED_LIBRARY_SHA256` to the verified Methods digest.
Set `NIRS4ALL_MATLAB` to the unpacked directory containing `+nirs4all`.
Use `R_LIBS_USER`, `RSCRIPT`, `OCTAVE` and `OCTAVE_HOME` as needed.

```sh
python tests/parity/workflows/workspace.py
python -m pytest -q -rs bindings/python/tests/test_native_workspace.py
```

The runner uses the existing synthetic two-target ragged fixture with distinct
origin IDs. Python creates the project, R appends and Octave reads the relocated
history without the original exports. R and Octave run with an allowlist of
shell utilities and check that Python is absent from PATH. The Python harness
verifies the raw responses, including fold membership, score populations,
masks and sample order. The independent StandardScaler and Ridge reference
uses full precision and the original mixed tolerance of 2e-8. A separate
assertion retains the rounded feature witness. This tests a local process
boundary and CPU replay, without claiming isolation from the host filesystem.

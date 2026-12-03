# Pipeline import adaptation

Tracking note for a future Core capability. The opening workflow should report
whether each node of an imported YAML, JSON or `.n4a` recipe can execute in the
selected Core instance. When that runtime offers a qualified equivalent, the
workflow can propose a replacement. The user's explicit choices produce a
separate recipe with the original identity and accepted changes attached.

The [execution profile registry](../EXECUTION_PROFILES.md) describes the runtime
surface. Owner-neutral container inspection and the DAG recipe compiler supply
the respective archive and graph capabilities. The report should contain the
original node and operation, effective parameters, failure reason, and eligible
replacements with target runtime, proof profile and version. Core should return
the same report to each SDK. The host displays the proposal, collects consent and
presents the diff. DAG validates the accepted recipe. A replacement can select
any qualified implementation available to that runtime.

A recipe replacement and a fitted-state conversion have separate contracts.
An accepted replacement with no qualified fitted-state route requires a new
fit. Where an affine predictor conversion is qualified, the source SDK extracts
and validates coefficients, intercept and feature order. Methods exposes
`n4m_model_import_linear_predictor` for standard affine prediction and its
native state export. Replaying a transform or latent representation requires
additional state and separate evidence.

Methods owns the declarations and proofs of substitutions it has qualified.
Each declaration identifies a direction, reference implementation and versions,
parameter domain, operation, checked output and qualified runtime/build. Use
those declarations when validating alternatives and grouping benchmark results.

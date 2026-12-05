# Changelog

## Unreleased

- Route Methods input roles in the Rust procedure-chart host:
  `run_procedure_charts_with_roles` binds the target `y` and the row-paired
  signed int64 `labels`/`groups` of chart procedures (`ProcedureChartTargets`,
  `ProcedureChartPairedSource`, `ProcedureChartRoleInputs`). Role ports come
  from the compiled recipe and admission from DAG-ML's role derivation of the
  executing Methods manifest (target and row-paired roles only); the DAG-ML
  role inputs are supplied by requirement key and must hold exactly the
  training rows in order. The host joins values by sample ID, refuses a row
  without a value or a role view that differs from the procedure rows, and
  passes the exact int64 operands to `n4m::roles::run_procedure`. X-only charts
  keep their manifest and API. Sealing a chart with role inputs is refused
  until DAG-ML declares results-only content types for role inputs. New
  qualification example `nirs4all-procedure-chart-roles`; the archived
  `adjusted_rand_index-crossing` scope (int64 extremes) is a test fixture.
- Add the Rust procedure-chart host (`nirs4all::procedure_charts`), the native
  sibling of the JS/WASM `runProcedureCharts` family, in both `methods-dynamic`
  and `methods-linked` builds. A recipe of DAG-ML `chart` steps declaring
  X-only Methods generic procedures runs through DAG-ML's explicit REFIT plan
  and initial full refit; the host joins each task view to the caller's raw
  rows by sample ID and calls the public n4m typed procedure
  (`n4m::roles::run_procedure`), returning the native entries in native order
  and kind (double matrices with their shape, scalars, int32, int64 and string
  vectors, `-0.0` and NaN kept). The controller signs the executing Methods
  runtime (`n4m-abi-<abi>+methods-<version>+rev.<revision>+lib-sha256.<file>`)
  and refuses a task signed for another runtime, a fit phase, a role input,
  an unknown sample ID or an unadmitted procedure. `run_procedure_charts`,
  `replay_procedure_charts` (self-referenced PREDICT), `seal_procedure_chart_results`
  / `open_procedure_chart_results` (results-only `.n4a` under the DAG-ML
  content types: record and recipe, input references, no package or state)
  and `reproduce_procedure_chart_results` (cold re-fit validated by DAG-ML as
  a reproduction) mirror the JS functions. The archive binds the effective
  input of the run (`n4a.procedure-chart.effective-input.v1`: dimensions,
  training sample IDs in declared order and the binary64 bytes every chart sent
  to Methods), and a cold re-fit refuses rows with another digest before it
  runs, even when their outputs would be identical; the same rows in another
  source order reproduce. The `nirs4all-procedure-charts` qualification
  example (not an installed executable) runs a batch request of such cases
  (schema `n4m.core-rust-procedure-charts-request.v1`, the case form of the
  Core WASM qualification driver) and reports each case as measured or refused
  in the owner's words.

- Fix: a `methods-dynamic` process no longer leaves its private libn4m
  snapshot (`nirs4all-core-libn4m-*`, one copy of the attested library) in the
  temporary directory. The snapshot stays loaded and on disk for the whole
  process, because the runtime re-resolves and re-reads it by path; on Unix the
  process that wrote it now removes exactly that file and its private directory
  when it exits, after a successful or a refused load. A forked child never
  removes its parent's snapshot, the attested source is never touched, and
  linked builds are unchanged. Windows cannot delete a loaded DLL: there the
  snapshot remains and a supervising parent (as `nirs4all-core-archive` does)
  removes its private temporary root.
- Add per-sample row inputs and component scores to typed role recipes
  (Methods ABI 2.28). JavaScript `fitSpectra` / `transformSpectra` and Rust
  `fit_spectra_with_rows` / `transform_spectra_with_rows` accept
  `rowInputs.externalParameter` / `RowInputs::external_parameter`: the
  measured D of EPO as `{sampleIds, values}` / `RowValues`. Its sample IDs
  must equal the spectra sample IDs in order; any other order, a missing ID
  or a Methods build older than ABI 2.28 is refused, never reordered or
  ignored. Methods receives the fit rows' D at fit and the transformed rows'
  D at transform. JavaScript `componentScores(spectra)` and Rust
  `N4mRolePipeline::component_scores()` (`ComponentScores`) return the
  output of a last non-column-aligned transformer (LVSE, GCU) as the
  `component_scores` result: the sample IDs, one row per sample and the
  one-based component axis (`component index`). In JavaScript such a fit
  declares `fitSpectra(..., {output: 'component_scores'})`, which skips the
  spectral axis plan; the spectra output keeps its plan and refusals.
  Augmentation with row inputs is refused. Existing fits, the derived-D EPO
  and the standalone encoders are unchanged.
- Add calibration retention to typed role recipes: JavaScript
  `N4mRolePipeline.calibrationRetention()` and Rust
  `N4mRolePipeline::calibration_retention()` (`CalibrationRetention`) return
  the `calibration-keep-mask` result of a `fitSpectra` / `fit_spectra` fit,
  input partition `fit`: the fit sample IDs in fit order, one flag per ID and
  the retained IDs. The flags are the Methods role-pipeline fit keep mask
  (Methods ABI 2.27) of that very fit, mapped to the caller's IDs by row; the
  mask covers the fit rows only. A recipe of sample filters only (a retention
  recipe) fits with no model; its envelope, input width and predictions are
  refused. Calibration retention is refused after an untyped fit, an envelope
  restore (no fit sample IDs; N4ME states do not hold the mask) and with
  `sample_augmentation`, and in JavaScript with a Methods build without
  `RolePipeline.fitKeepMask`. Recipes with a model are unchanged.
- Add `nirs4all::methods_split::run`, the native Rust sibling of the browser
  Methods splitter pipelines. A manifest-declared Methods splitter becomes a signed
  DAG-ML FoldSet. One fold runs DAG-ML's single holdout bank for one fixed
  candidate, then a train-only initial REFIT. Several folds run DAG-ML FIT_CV,
  OOF selection and REFIT. DAG-ML Archive V2 persistence of the native
  `pipeline_steps_v1` node is not available yet.

- Add the supervised two-parent mixture profile to training-only sample
  augmentation in JavaScript (`fitSpectra`) and Rust (`fit_spectra`) role
  recipes. An augmenter whose Methods manifest declares the fit inputs `X` and a
  required `y` only, with `seed` and `return_lineage` parameters (Mixup,
  LocalMixup), runs as one Methods call with the training targets and
  `return_lineage`. Each generated row keeps its origin (primary parent), the
  owner's partner row (possibly the origin itself), primary weight and mixed
  target: JavaScript lineage `profile: 'supervised_mixture'`, `parentIds`,
  `parentIndices`, `primaryWeights`; Rust `AugmentationProfile`,
  `GeneratedSample::mixture` (`MixturePartner`) and `parent_ids()`. The profile
  is the only step, explicit `count` 1, `selection` `all`, `variation_scope`
  `batch`, an explicit seed, finite numeric targets and no classifier step;
  `return_lineage` in the recipe, the `sample` scope, class labels and per-row
  fit inputs are refused. Single-parent recipes and their outputs are unchanged.
- Add training-only sample augmentation to JavaScript role recipes:
  `sample_augmentation` in `N4mRolePipeline.fitSpectra` recipes, and
  `augmentedTraining()`. Each single-parent n4m augmenter step appends one
  Methods-generated row per training row, with origin lineage
  (`<origin>::augmentation:<step>`), inherited targets, an explicit seed and a
  `batch`/`sample` variation scope. The spectra axis is forwarded in nm to
  augmenters whose manifest declares it. Prediction never augments.
- `loadPipelineDefinition` keeps and validates `sample_augmentation`.
- Refused: augmenters taking `y` (see the supervised mixture entry above for
  Mixup and LocalMixup), `count` other than 1, `selection` other than
  `all`, per-row fit inputs, untyped `fit`/`retrain`, and the v8 envelope
  (`toJSON`/`fromJSON`). This change is additive: existing recipes, envelopes and
  outputs are unchanged.
- Add training-only sample augmentation to Rust typed spectral role recipes:
  a recipe's single `sample_augmentation` step (`n4m:<augmenter>`, `count` 1,
  `selection` `all`, `variation_scope` `batch` or `sample`, explicit seed)
  makes `N4mRolePipeline::fit_spectra` append one Methods-generated row per
  calibration row (`<origin>::augmentation:1`, inherited target) before the
  role pipeline is fitted. Methods computes the rows
  (`n4m::roles::run_procedure`); admission comes from its manifest (joint
  X/y augmenters follow the supervised mixture entry above), and axis-taking
  augmenters need an `nm` axis. `N4mRolePipeline::sample_augmentation` returns the
  lineage; untyped fits, version 8 envelopes and their export refuse such
  recipes. Prediction never augments.
- Add model-free Methods procedures on raw input for JavaScript/WASM:
  `runProcedureCharts`, `replayProcedureCharts`, `validateProcedureChartRecord`,
  `sealProcedureChartResults`, `openProcedureChartResults`,
  `reproduceProcedureChartResults`.
- The results-only `.n4a` uses the content types that DAG-ML declares in
  `dag-ml-wasm/procedure-results` (`PROCEDURE_RESULTS_CONTENT_TYPES`), which
  replaces Core's provisional `PROCEDURE_CHART_CONTENT_TYPES`. The five IDs are
  unchanged. The DSL, controller manifests, training envelope and training
  sample IDs are now `recipe` artifacts instead of `attachment`, because the
  DAG-ML facet relations refuse an `attachment` as the source of `recipe_of`.
  `openProcedureChartResults` finds members by content type and refuses another
  version, kind, identity or owner; the training envelope must be version 1.
  Archives sealed earlier are refused and must be sealed again.
- These functions compose DAG-ML's procedure-only charts: the exact-text plan
  (`build_explicit_phase_plan_json`), the initial full refit and its
  results-only record. They also use the DAG-ML WASM chart host
  (`dag-ml-wasm/n4m-procedure-chart`) and Methods WASM. They keep the owners'
  exact record and package texts and seal a results-only `.n4a` with a recipe
  and input references.
- `tests/procedure-charts.test.js` reproduces the `result_fingerprint` of six
  Python DAG-ML raw-input diagnostic records exactly.
- These functions need a DAG-ML WASM build with `build_explicit_phase_plan_json`,
  `procedure_record_json`, `n4m-procedure-chart` and `procedure-results`
  (DAG-ML 0.8.0, unreleased).
  The `dag-ml-wasm` peer range (`^0.5.0`) and the `@nirs4all/methods` peer range
  (`~1.5.0`, while the parity was run on 1.6.0) are unchanged; aligning them
  belongs to the release. This change is additive.
- Add Methods splitter folds to the browser pipeline: `runBrowserPipeline(dataset,
  {pipeline, splitter: {method_id, params}})` and the lower-level
  `n4mSplitterFoldSet`. Methods computes every fold through its generic procedure
  binding, resolved from its manifest; Core maps the row indices to sample IDs in
  native order and hands DAG-ML a precomputed FoldSet. Multi-column targets reach
  the multi-target SPXY kinds; group labels stay in the FoldSet for DAG-ML's group
  leakage check; a single train/test split becomes one `resampled` fold, which
  DAG-ML 0.5 CV selection refuses to rank.
- Add `runBrowserHoldout`, `BrowserHoldoutResult` and `predictBrowserHoldout`: an
  explicit one-shot evaluation of ONE fixed native regressor candidate on a one-fold
  Methods split, through DAG-ML's `single_resampled_holdout_bank.v1` and its
  train-only initial REFIT. It never ranks candidates on the retained test rows and is
  never used as a fallback. One target declares DAG-ML's scalar
  `regression_report.population_rmse_ratios.v1`. Several targets forward the IO target
  names in order and declare `regression_report.population_rmse_ratios.per_target.v1`.
  That profile is scheduled for DAG-ML 0.8.0, outside the current `dag-ml-wasm` peer
  range. Runtimes without it refuse the request and Core fails closed.
- The splitter declaration is signed in the campaign metadata and reused by
  `retrain`. The envelope, the DAG-ML recipe and every wire format are unchanged,
  so this change is additive.
- Add typed spectra to the JavaScript role recipes: `N4mRolePipeline.fitSpectra`
  and `transformSpectra` take `{sampleIds, X, axis, axisUnit}`. They return the
  input sample IDs in order, with the output axis and unit stated by Methods. That
  statement is either the `columnAligned` step trait or the fitted state's `axis`,
  `axis_unit`, `fit_axis`, `fit_axis_columns` and `fit_axis_unit` fit results.
- Inputs must be exact binary64 values. Holes in sparse arrays are refused rather
  than filled. Spectra on another axis or unit than the fit are refused, and so
  are steps without a Methods axis fact.
- `axisSteps[].fitAxisCoverage` reports partial `fit_axis_columns` coverage, such
  as a resampler crop. A column-aligned step proves the axis it passes through
  only with full coverage.
- A restored pipeline is refused unless Methods state proves every output axis
  value and the output unit. It never relabels output with the caller's axis or
  unit.
- Core reads one state per step through `RolePipeline.exportState`. It detects
  that API and `fit_axis` at run time. The existing envelope transport already
  exports every state at fit and import.
- The published Methods peer floor is unchanged (`~1.5.0`). Steps that take or
  change the axis need an unreleased Methods package with the coordinate
  contract and `exportState`.
- This change is additive: the envelope, wire and ABI are unchanged.
- Add typed spectra to the Rust role recipes. `N4mRolePipeline::fit_spectra`
  and `transform_spectra` take and return `Spectra` (sample IDs, values, axis,
  unit). The output axis comes only from Methods: a manifest that declares
  `column_aligned`, or the `axis` fit result of the step's fitted state (with
  its `axis_unit` when the unit changes). A step that takes the axis fit input
  is checked against the `fit_axis` and `fit_axis_columns` that its fitted
  state publishes, after `fit_spectra` and after restoring an envelope alike.
  Under a crop, these columns are the kept source columns only. Its unit must
  match the published `fit_axis_unit`. Without one, only the unit that
  `fit_spectra` keeps in memory proves it, so a restored resampler or splice
  correction is refused for typed replay. Envelopes persist no unit, and
  untyped transforms are unchanged. Core reads only the states it needs, one
  at a time. Core refuses other steps, such
  as the discretizers, and spectra on another axis or unit than the fit. This
  change is additive: the envelope, wire and ABI are unchanged. It needs a
  Methods library that publishes these fit-result entries (unreleased); older
  libraries are refused for steps that change or take the axis.
- Select the Methods runtime of a Rust build with two exclusive features of the
  `nirs4all` crate: `methods-dynamic` (default, today's behaviour) and
  `methods-linked` (libn4m mapped by the loader; Core opens, copies and
  configures no library file and accepts only the mapped image, refusing even a
  byte-identical copy). One root `N4mRolePipeline` and one process-wide runtime
  container serve both. `methods_runtime_attestation()` and
  `METHODS_RUNTIME_LINKAGE` report the linkage, file, SHA-256, ABI, version and
  revision. See `docs/METHODS_RUNTIME.md`.
- A `methods-linked` build refuses by name the three exported-model portable PLS
  routes and the `PortableSession` methods that call them, because they open
  libn4m by path through Core's raw C-ABI table. They remain available, unchanged,
  with `methods-dynamic`.
- Require n4m 0.6 (Methods ABI >= 2.26) and DAG-ML 0.8 in the Rust crates.
  Neither is published at this commit: `Cargo.lock` keeps its published entries,
  so `--locked` builds fail until both owners are released. Core 0.8.0 will move
  the remaining constraints to the same cohort.
- Role-pipeline outputs, fitted-envelope hashes and effective inputs are
  identical in both modes over the Python SDK's regression, predictive-registry
  and classification operands with the frozen Methods (216 operands).

## 0.7.0

- Admit Formats 0.3, IO 0.4 and the optional Datasets 0.4 integration. The reader treats zero-coded WinISI and ISIscan constituents as missing and correctly rounds numbers in supported JSON readers (Siware API and Allotrope ASM). The container schema and the Methods ABI retain their current versions.

## 0.6.1

- Add the lazy JavaScript `loadIoAssembledWire()` loader for IO's
  `@nirs4all/io-wasm/assembled-wire` entry. The owner performs native assembled
  schema 3 decoding; Core adds no parser or numerical code and does not initialize
  WASM for this operation. The optional npm IO peer now requires `^0.3.8`.
- Existing APIs, numerical outputs, schemas and byte contracts are unchanged.
  Rust/Python IO requirements and the qualified native owner lock remain on their
  existing 0.3 series because this additive entry is JavaScript-only.

## 0.6.0

- Adopt the Methods 1.5 package series (`>=1.5.0,<1.6`, npm `~1.5.0`)
  and its n4m 0.5 Rust binding, which requires native Methods ABI >= 2.24
  (previously >= 2.22).
- **Numeric change:** moving from the previously selected Methods 1.3.18
  cohort includes the Methods 1.4 autoscaling correction. Standard deviations
  below `10 * DBL_EPSILON` are treated as 1, and mirror-mode Savitzky-Golay
  odd derivatives have exact-zero endpoints. Core's existing standardization,
  Ridge and PLS paths can consequently produce different fitted predictions
  on rounding-noise columns. This requires a Core minor release. The additional
  Methods 1.5 Preflight PCA score correction belongs to the upstream release;
  Core's execution paths do not call that PCA operation. Core schemas
  and container byte contracts are unchanged.
- Adopt DAG-ML 0.5 (`>=0.5,<0.6` in Python, `^0.5.0` in npm) as the
  owner execution cohort, and refresh parity source refs. Topology checks
  accept a required patch floor within one tested series and refuse broad
  1.x npm carets.
- Align release documentation with the Core 0.5.0 retirement of historical
  machine-specific publication receipts; preserve those original receipts
  and their verifier as historical evidence.
- Export the native uncalibrated robustness report from the workflow fixture
  generator, as required by the existing cross-language audit tests.
- Adapt browser-to-CPU tuning transport to the selected DAG owner's V2 HPO
  checkpoint wrapper, preserving exact journal validation and Methods optimizer
  configuration/history checks. Uncommitted journals and V1 wrappers are refused.

## 0.5.2

- `createMlJsEstimator` random-forest classifiers gain `predictProba(X, classes)`:
  tree-vote shares in the order of the caller's declared class labels (rows sum
  to 1). ml.js `predictProbability()` is not used because its vote reduction
  drops the first tree. Additive; existing outputs and artifacts are unchanged.

## 0.5.1

- Compile the Rust, Python-native and WASM-native aggregate with the published
  DAG-ML 0.4.3, Data 0.2.17, Formats 0.2.17 and IO 0.3.6 crates (npm:
  `dag-ml-wasm` 0.4.3, `@nirs4all/io-wasm` 0.3.6). IO now declares Formats
  at minor granularity; Core's lock keeps Formats 0.2.17. The re-exported IO
  owner matches missing-value tokens case-insensitively,
  selects a subset of target columns, and scopes missing-value removal to the
  selected columns. Rust n4m stays 0.4.2: it negotiates Methods ABI 2.22 and
  accepts later 2.x libraries, including Methods 1.3.18 (ABI 2.23).
- Depend on every owner at minor granularity instead of exact pins: Rust
  `dag-ml*` "0.4", `dag-ml-data*` "0.2", `n4m` "0.4", `nirs4all-formats` "0.2",
  `nirs4all-io*` "0.3"; Python extras `>=0.4,<0.5`-style ranges (Methods
  `>=1.3,<2`, Datasets `>=0.3,<0.4`); npm owner peers and dev dependencies
  `^0.x.0`/`^1.3.0` (the optional Datasets WASM peer moves from `*` to
  `^0.3.0`). `Cargo.lock`, `bindings/wasm/package-lock.json` and the release
  order keep the exact cohort above (DAG-ML 0.4.3, Data 0.2.17, Formats
  0.2.17, IO 0.3.6, Methods 1.3.18, Datasets 0.3.19), so later owner patches
  need no Core release. A topology test refuses requirements more precise than
  the minor.
- Train records whose targets are observed on different rows again. IO 0.3.6
  serves such a record as one scalar target per column with explicit
  validity; the native provider reads it with
  `PackageProvider::multi_target_block`, requires that validity to match the
  record's target mask cell by cell, and stores unobserved cells only under a
  false `y_validity_masks` bit, so DAG-ML fits each target on its own observed
  training rows. Complete-target records keep their previous projection.
  This needs IO 0.3.6; multimodal classifier exports with current Methods
  need DAG-ML 0.4.3, which accepts the `standard_scale` `ddof` state.
- Pin the release parity upstream refs to the published owner tags.
- Python `load_pipeline_definition` again refuses an `n4m:<method id>` token
  that the Methods manifest does not resolve, as the Rust and JavaScript
  loaders do. Other class names remain display data admitted or refused by the
  native owner at execution.
- The `workflow-run` response reports the numeric storage IO selected for the
  trained feature source (`float64` for a float64 record) instead of a fixed
  `float32`, which had been wrong since IO 0.3.0 kept f64-backed matrices.
  `workflow-load` no longer restates a storage it cannot read from the archive.
- The `.n4a` container, owner schemas and byte contracts are unchanged.

## 0.5.0

- Retire the obsolete local-machine receipt as a mandatory prerequisite for
  all five publication channels. Historical policy, receipt, verifier and logs
  remain evidence for their original source/cohort. The release decision reuses
  the accepted Core 108 / DAG 921 suites, targeted E1/F1 and class/graph,
  augmentation/combination WORK evidence, and the bounded phase-6 installed
  training/replay results. Hosted CI retains source, package, ABI and smoke
  checks; it does not reproduce full science, Windows parity or performance.
  Tag/version, immutable repair, artifact and authentication guards remain.

- Replace Rust portable-session export v1/v2 with `nirs4all-core.portable-session.v1` and explicit preprocessing ownership; replace public `PORTABLE_SESSION_EXPORT_SCHEMA`/`PORTABLE_SESSION_EXPORT_SCHEMA_V2` with `PORTABLE_SESSION_SCHEMA`, refuse retired tags before native loading, and remove intrinsic session/model size ceilings.
- Replace the public physical Archive V1/V2/V3 builders/readers with native
  package admission and the Core V1 container. Owner predictor/refit schemas,
  Methods fitted-state formats and recipe versions remain unchanged.
- Target DAG-ML 0.4.0, IO 0.3.0 and Formats 0.2.15 in the native aggregate.
  Host Formats integrations retain their >=0.2.14 floor. Keep Data 0.2.16,
  Rust n4m 0.4.1, host Methods 1.3.13 and Methods ABI 2.20 unchanged.
- Require IO >=0.3.0 and DAG-ML >=0.4.0,<0.5 in Python extras; update
  Core-owned npm floors without making optional upstreams mandatory.
- Qualification, registry lock resolution and publication remain separate gates.

## 0.4.7

- Compile the Rust and Python-native aggregate with the published DAG-ML
  0.3.44, Data 0.2.16, Formats 0.2.14 and IO 0.2.14 crates, and WASM-native
  with DAG-ML core 0.3.44. The re-exported DAG-ML fold sets can declare
  target-missing samples, Data providers validate target values at
  construction, and IO keeps missing targets lossless and reads XLSX natively.
  Core workflows keep their existing target requirements; for example the
  JavaScript estimator adapter still requires finite targets.
- Require DAG-ML 0.3.44, Data 0.2.16, Formats 0.2.14, IO 0.2.14 and Methods
  1.3.13 in the optional Python and JavaScript host integrations, and Datasets
  0.3.17 in the optional Python `datasets` extra. The Methods ABI stays 2.20.
- Pin the release parity upstream refs to the published owner tags.

## 0.4.5

- Compile the Rust, Python-native and WASM-native aggregate with DAG-ML 0.3.41,
  including its production fix for redundant immutable metric validation.
- Require DAG-ML 0.3.41 in the optional Python and JavaScript host integrations.
- Run complete parity and end-to-end qualification locally on Linux/WSL and
  Windows; require source-bound evidence before release packaging and publication.
  GitHub remains responsible for portable builds, package smokes and provenance.

## 0.4.4

- Add generic native estimator pipelines and native multimodal campaigns with
  explicit source policies, ragged summaries and per-target observation masks.
- Train and replay the supported estimator pipelines in WASM; share exact native
  state with CPU facades, and retain native JSON fragments without integer loss.
- Replay browser tuning state on CPU and calibrate native CPU archives in the
  browser. Reject unsupported profiles before training or state import.
- Open, query, predict, export and import modern SDK workspace snapshots through
  validated Python, R and MATLAB/Octave commands with bounded process lifetime.
- Require DAG-ML 0.3.39, IO 0.2.6 and Methods 1.3.4; preserve Data 0.2.13,
  Formats 0.2.11 and the Methods ABI 2.17.

See [native pipeline](docs/native_pipeline_contract.md),
[native multimodal](docs/native_multimodal_contract.md),
[browser pipeline](docs/browser-native-pipeline.md) and
[workspace transport](docs/WORKSPACE_BROWSER_TRANSPORT.md) for the finite
supported profiles and explicit refusals.

## 0.4.3

- Preserve the MATLAB/Octave native CLI through workflow prediction, retraining,
  tuning resume, exports and calibrated replay. Honor the configured CLI when
  constructing a dataset and inherit the dataset's runtime for new campaigns.
- Gate MATLAB/Octave releases on native workflow, tuning, conformal, robustness,
  result-view and runtime-path tests as well as strict Python-oracle parity.
- Include executable source tests and their synthetic dense fixture in the
  reproducible MATLAB/Octave ZIP distribution.
- Rebuild MATLAB/Octave ZIPs from a fresh staging archive so obsolete members
  cannot survive a rebuild into an existing output path.

## 0.4.2

- Align the aggregate with DAG-ML 0.3.37, DAG-ML Data 0.2.13, IO 0.2.5 and Formats 0.2.11 across Rust, Python and npm.
- Ship the shared archive/workflow dispatcher in the Python native extension so installed wheels can execute public workflows without an external Core CLI.
- Route native tuning winners through their RolePipeline controller for calibration, calibrated prediction and frozen robustness. Calibrated tuning predictions use the existing scalar native presentation contract, with the validated interval block.
- Stage tuning exports and clean failed calibrated copies without overwriting existing destinations; use Core's exclusive directory publisher for MATLAB exports.
- Generate Rust results/HPO qualification fixtures in the tests and validate the extended WASM public export surface.

## 0.4.1

- Store and replay the closed native RolePipeline/N4ME Archive V3 profiles alongside existing V2 routes, retaining genuine parent/refit identities.
- Require DAG 0.3.34, IO 0.2.4 and n4m 0.4.0 in Rust; align documented Python/npm extras with Methods 1.3.2 and ABI 2.17.
- Keep orchestration and numerics in their owning upstreams; Python Torch sidecars remain trusted host content rather than portable weights.


All notable changes to **nirs4all-core** are documented here. The project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). The Rust
crate `[package]` version in `bindings/rust/nirs4all/Cargo.toml` is the
single source of truth; `scripts/bump_version.sh` propagates it to every other
binding manifest.

## [Unreleased]

## [0.4.0] - 2026-09-27

Requires Methods 1.2.1 (ABI 2.14, crate `n4m` 0.3.0) and DAG-ML 0.3.30. Minor
bump: the Rust `RolePredictions::Labels` now holds `ClassLabel` values
(breaking for Rust callers matching on it).

### Fixed

Core side of the 2026-09-27 n4m re-audit (R04, R05, R14, R16), following the
shared label/input contract.

- JS/WASM: nested `X` rows (`flattenMatrix`, used by `N4mRolePipeline` and the
  portable execution) and nested `y` rows of `N4mRolePipeline.fit` are
  checked before flattening: the row count must match the declared `rows` (and
  X), and every row must have the declared width (`y`: the width of row 0,
  at least one target). A ragged `y` that kept the `n*q` total, or X rows with
  extra columns, used to be accepted and silently realigned (R04). The JS
  estimator controller refuses nested X whose width contradicts a declared
  `cols`.
- `class_names` of a v8 envelope is checked on import in Python, JS/WASM and
  Rust: a non-empty list of unique labels, all strings or all finite numbers
  (no null, NaN, ±Inf, boolean or mix of both; an integral number beyond
  ±2^53 is refused rather than rounded into another label) that labels every native class id of the fitted
  classifier (`0 <= id < len`; a longer table keeps labels a filter removed),
  and only on a final classifier. `[]`, `["only"]` and duplicated names used
  to import, then fail or merge at predict (R05). Python also refuses a
  missing or non-finite label at fit. Column names holding NUL are refused on
  import, fit and predict (Python, JS/WASM) before any C string is built.
- Rust: `class_names` may hold finite numbers, as the Python writer produces;
  classifier predictions are `RolePredictions::Labels(Vec<ClassLabel>)` with
  the new `ClassLabel::{Name, Number}`.
- `n_features` must be a positive JSON integer (not a boolean, string or
  fractional number) and equal the native width exactly, in Python, JS/WASM and
  Rust; Python used to truncate `6.9` to `6` (R16). Python also requires a
  boolean `contains_training_rows`.
- Python and JS/WASM `N4mRolePipeline` snapshot a deep copy of the recipe at
  fit and import, export and retrain from it, and return a copy from `recipe`:
  editing the caller's dict (or `recipe`) after fit no longer produces an
  envelope whose recipe contradicts its states (R14).

## [0.3.37] - 2026-09-27

Requires Methods 1.2.0 (ABI 2.14, crate `n4m` 0.3.0) and DAG-ML 0.3.29, so the
Rust build links a single `n4m`.

### Changed

- `N4mRolePipeline` (Python, Rust, JS/WASM) is a thin wrapper over the native
  Methods role pipeline (`n4m.roles.RolePipeline`, `n4m::roles::RolePipeline`,
  `RolePipeline`, Methods ABI 2.14): recipe validation, fit routing, feature
  identity and recipe/state consistency are native, the three bindings keep
  only the v8 envelope JSON. This fixes, on the Core side, the 2026-09-27
  integration audit findings F03 (column identity: names are stored and a
  renamed or reordered column is refused), F05 (an envelope whose recipe
  contradicts its states, or an empty pipeline, is refused on import), F06
  (WASM passes every target column to supervised intermediate steps) and F10
  (exporting a state that embeds training rows needs an explicit opt-in:
  Python `to_json(allow_training_rows=True)`, JS
  `toJSON({ allowTrainingRows: true })`, Rust `to_json(true)`).
- The `nirs4all.n4m.trained_pipeline.v8` envelope gains two additive fields:
  top-level `feature_names` (written when the fit had column names) and
  per-state `contains_training_rows`. Envelopes without them still load.
- Rust API: `N4mRolePipeline::fit_recipe` and `predict` take optional feature
  names, `to_json` takes the training-row opt-in; `feature_names()` and
  `pipeline()` are new. JS: datasets take `featureNames`; `featureNames` and
  `pipeline` are new. Python: `feature_names` and `pipeline` are new;
  `estimators` is gone.
- Requires Methods 1.2.0 (`nirs4all-methods>=1.2.0,<2`, npm
  `@nirs4all/methods ^1.2.0`, crate `n4m =0.3.0`).

### Added

- Parity fixtures `n4m_role_pipeline_methods.json` (the Methods shared
  role-pipeline fixture) and `n4m_roles_v8_python_named.json` (a
  Python-trained envelope with `feature_names` and a kernel PLS state
  exported with the training-row opt-in), replayed with the same negative
  cases by the Python, Rust and JS/WASM suites.

## [0.3.36] - 2026-09-27

### Added

- Generic n4m role recipes. The Python, Rust and JS/WASM bindings accept the
  language-neutral step token `"n4m:<catalog method id>"` wherever the
  portable whitelist is consulted, resolving it through the Methods manifest
  (`n4m.roles.method_class`, `n4m::roles::method_info`, `methodClass`) rather
  than a hand-maintained list; `n4m_role_capabilities()` /
  `n4mRoleCapabilities()` list the usable steps from that manifest.
- `N4mRolePipeline` in the three bindings fits role recipes (sample filters,
  transformers/selectors, one regressor or classifier) through the Methods
  estimator roles and reads/writes the cross-language trained envelope
  `nirs4all.n4m.trained_pipeline.v8` (per-step N4ME states). The npm package
  replays Python- and R-trained envelopes in the browser (level L2); the gates
  replay the shared fixtures within 1e-12 and round-trip their own fits.
- JS/WASM portable recipes execute one train-only native X augmentation step
  (`train_augmentation` with class `n4m.NativeXAugmentation`, the closed
  22-kind R contract with positional values and a seed) through the Methods
  `augmentNative` kernel. It transforms only the split training rows, is
  recorded in the run result and is never replayed at prediction; it must
  precede every preprocessing step and the model.

### Changed

- Require the Methods release carrying ABI 2.13 estimator roles (Methods
  1.1.0): Rust `n4m =0.2.0`, npm peer `@nirs4all/methods ^1.1.0`, and the
  Python `methods`/`all` extras `nirs4all-methods>=1.1.0,<2`.
- Move the Rust coordinator pins to DAG-ML 0.3.28 (`dag-ml`/`dag-ml-core`
  `=0.3.28`, also in the WASM-native bridge), the release that links the same
  `n4m` 0.2.0 binding, so the Rust graph carries exactly one `n4m`/libn4m
  loader; the npm test harness resolves `dag-ml-wasm` 0.3.28. The Python
  `dag-ml` extra keeps its `>=0.3.27,<0.4` floor.
- Archive V2 replay takes its libn4m ABI verdict from DAG-ML's
  `MethodsRuntime::configure` preflight instead of a second n4m instance. A
  Rust process therefore fixes one libn4m file for role recipes and Archive V2
  replay; select it with `preflight_methods_archive_v2_library` when a process
  does both.
- `compat/upstreams.toml` pins DAG-ML v0.3.28, Methods v1.1.0 and
  nirs4all-formats v0.2.9 (the version the manifests require).

## [0.3.31] - 2026-09-24

### Changed

- Align the portable aggregate with DAG-ML 0.3.27 and DAG-ML Data 0.2.12.
  Rust pins and Python dependency floors now select the parity-qualified
  coordinator and the same unchanged data contracts across bindings.

## [0.3.30] - 2026-09-23

### Changed

- Bumped the aggregate to 0.3.30 and repaired atomic Archive V1/V2 publication
  on Windows. Core now opens the parent directory with write access and
  `FILE_FLAG_BACKUP_SEMANTICS` before flushing its metadata, instead of using
  the read-only directory handle that made `FlushFileBuffers` fail with
  `ERROR_ACCESS_DENIED` after the archive had already become visible. Cleanup
  and durability errors remain fail-closed, and CI now exercises both archive
  writers on a real Windows runner.
- Bumped the aggregate to 0.3.29 and pinned the corrected V1 release train:
  DAG-ML 0.3.25, dag-ml-data 0.2.11, nirs4all-io 0.1.18, and
  nirs4all-methods/pls4all 1.0.18. The immutable upstream revisions and every
  Python/Rust/WASM dependency floor now describe the same qualified stack.
- Bumped the aggregate to 0.3.28 and made the libn4m canonical-path check
  accept the ordinary absolute spelling returned by Windows applications when
  it differs from `std::fs::canonicalize` only by the verbatim `\\?\` or
  `\\?\UNC\` prefix. Other lexical aliases and symlink-resolved paths remain
  refused.
- Repinned the native aggregate to `nirs4all-formats` 0.2.9 and the coherent
  `nirs4all-io` / `nirs4all-io-dagml` 0.1.14 family. The Python Formats and IO
  extras now carry the same security-release floors. Upgraded the native
  Python bridge to PyO3/pythonize 0.29 to remove the two RustSec advisories in
  the prior PyO3 0.22 dependency.
- Canonicalized the private libn4m snapshot path before storing, comparing,
  and returning it. This keeps macOS `/var` and `/private/var` aliases from
  being mistaken for two different process-wide Methods library identities.
- Bumped the aggregate to 0.3.26 and repinned both `nirs4all-io` and
  `nirs4all-io-dagml` to 0.1.13 so downstream products resolve the restored
  bounded `RoleTaggedReadLimits` API from one coherent IO family. The Python
  IO extra now carries the same 0.1.13 minimum.
- Repaired the 0.3.25 post-tag qualification path: the release topology now
  includes the native predictor inspection export, CI installs wasm-pack
  0.15.0 explicitly, and Rust integration tests build libn4m from the exact
  published n4m 0.1.4 source tag. The wheel validator accepts Windows CRLF
  source files, and a PyPI repair rebuilds the immutable 0.3.25 source while
  loading its corrected validator from the descendant repair commit. Manual
  repair runs are restricted to a 0.3.25 descendant so the release tag is
  never moved.
- Advanced the native release candidate from Core 0.3.25 with exact Rust pins
  on DAG-ML 0.3.23, dag-ml-data 0.2.10, nirs4all-formats 0.2.8,
  nirs4all-io 0.1.12, and n4m 0.1.4. The release lock now resolves those
  published crates directly from crates.io, with no checkout-local patches.
  Product replay preflights the Methods ABI 2.5 contract; published Python
  extras retain their existing compatibility floors.
- Added dual-read support for capability-derived `abi_min_minor` on native
  Methods archive references. Historical references without the field retain
  their payload-family floors (ABI 2.0 for PLS N4MM and 2.2 for N4MOPT);
  current Rust and WASM replay refuse a payload whose declared minimum is newer
  than the selected runtime before native import.

### Added

- Added Rust, Python, and JavaScript/WASM access to DAG-ML's typed
  `NativePredictorDescriptorV1`. Descriptor fields come only from complete
  Methods N4MM inspection, are checked at load/predict boundaries, and remain
  optional for immutable historical Archive V2 packages.
- Added native N4MM format 2 replay for the exact embedded
  `SNV(ddof=0) -> Savitzky-Golay(mode=interp) -> PLS` pipeline. Raw PLS remains
  N4MM format 1; the format 2 descriptor and ABI 2.5 semantics fail closed
  rather than falling back to Python preprocessing.
- Added the Rust `DatasetPackage` training composition: IO owns the selected
  dense source and target buffers, DAG-ML owns folds/training/refit, Methods
  owns numerics, and Core persists the resulting portable Archive V2. A second
  Rust entry point calibrates against an explicitly disjoint package and
  persists the calibrated archive.
- Added the closed Rust `Archive V2` matrix-prediction entry point for product
  hosts. It derives the signed PREDICT replay from one X-only external data
  requirement, preserves sample/target order, and loads libn4m from a private
  content-attested snapshot whose canonical source path and SHA-256 identity
  cannot change during the process. Product hosts can run the same closed
  attestation and ABI 2.5 verification as a preflight without receiving an
  injectable runtime path or native handle.
- Added bounded Archive V2 replay to the JavaScript/WASM binding. The existing
  Core Rust reader now exposes its same byte-oriented validation path to WASM,
  closing the stored-ZIP inventory and raw digests before DAG-ML validates the
  package and Methods artifact binding. The JavaScript ownership layer invokes
  one multi-target prediction through the public Methods C ABI; there is no
  JavaScript estimator or fallback fit.
- Added the `Archive V2 → DAG-ML → Methods` replay facade for portable native
  prediction. Core validates and opens the archive, then delegates Package V2
  parsing and N4MM execution to the published DAG-ML 0.3.15 runtime; it does
  not duplicate package parsing or numerical execution.
- Added the `Archive V3 → DAG-ML → Methods` target-bound full-refit replay
  facade. Core exposes only validated archive bytes and attested current-cohort
  inputs; DAG-ML remains the owner of Package V3 validation, scheduling and
  invocation-local N4MM hydration through the published 0.3.15 runtime.
- Added closed conformal presentation replay for calibrated Archive V2
  packages. Rust and Python bindings now return DAG-ML's self-validating,
  identity-bound `ConformalPresentationV1` without recalculating intervals or
  accepting a Python model callback.
- Added the additive `ConformalPresentationV2` Rust and Python replay surface
  for named multi-target outputs. V1 remains available for scalar consumers;
  V2 transports DAG-ML-validated evidence without host-side recalibration.

- Exposed the DAG-ML process-local loss and metric registry through the Python,
  R, Rust, MATLAB/Octave, and WASM aggregate bindings, pinned to the verified
  DAG-ML `0.3.23` release contract.

## [0.3.10] - 2026-07-10

### Fixed

- Removed unpublished legacy WASM upstream aliases from the `nirs4all` npm
  package peer dependencies and runtime loader. The aggregate now exposes only
  the canonical `@nirs4all/*-wasm` upstream package names plus the published
  `dag-ml-wasm` and `dag-ml-data-wasm` packages.

## [0.3.9] - 2026-07-10

### Changed

- Bumped the portable aggregate release train to the published upstream stack:
  `dag-ml-data 0.2.9`, `nirs4all-formats 0.2.7`,
  `nirs4all-io 0.1.11`, and `nirs4all-methods 1.0.9`.
- Updated Python dependency floors, Rust `dag-ml-data` dependency metadata,
  and the machine-readable upstream checkout lock used by release parity jobs.

## [0.3.1] - 2026-07-08

### Fixed

- Removed remaining documentation wording that implied a maintained
  `nirs4all-lite` public alias. The V1 target has no legacy alias release.

## [0.3.0] - 2026-07-07

### Changed

- Made `nirs4all_core` the canonical Python implementation package for
  `nirs4all-core`.
- Kept `n4a` as the additive brand facade over `nirs4all_core`.
- Removed public legacy alias rows from the release topology and wheel package
  list.
- Standardized strict parity gates on `NIRS4ALL_CORE_*` environment variables.

## [0.2.12] - 2026-07-07

RC16 runtime-contract honesty release.

### Added

- Added `runtime_contracts` / `runtimeContracts` across Python, R, Rust,
  MATLAB/Octave, and JavaScript/WASM capability manifests.
- Declared portable pipeline execution and standalone serialized-model
  prediction as separate custom-host contracts.
- Guarded the manifest so only JavaScript/WASM currently claims
  `predictPortablePipeline()` parity for serialized selected-model replay.

## [0.2.11] - 2026-07-07

RC15 changelog catch-up release.

### Fixed

- Added the missing changelog entries for the `0.2.9` and `0.2.10` release
  candidates so source releases document the custom-host and lockfile fixes.

## [0.2.10] - 2026-07-07

RC14 lockfile consistency release.

### Fixed

- Bumped the tracked root `Cargo.lock` package entry alongside the Rust crate
  version after the `0.2.9` source tree still reported `nirs4all = 0.2.8` in
  the lockfile.
- Extended `scripts/bump_version.sh --check` so future release bumps also
  validate the root Cargo lockfile's local `nirs4all` package version.

## [0.2.9] - 2026-07-07

RC13 custom-host capability manifest release.

### Added

- Added the cross-language V1 capability manifest for custom app hosts across
  Python, WASM/JavaScript, R, Rust, and MATLAB/Octave bindings.
- Exposed stable controller capability IDs for Kennard-Stone splitting, SNV,
  Savitzky-Golay, PLS regression, and the portable methods pipeline.
- Documented runtime surfaces and the custom-host manifest contract.

### Changed

- Synchronized `nirs4all-web` with the vendored core WASM custom-host surface.

## [0.2.8] - 2026-07-07

RC12 methods package-name alignment.

### Changed

- Updated JavaScript/WASM upstream metadata from `@nirs4all/methods-wasm` to
  the V1 package `@nirs4all/methods`.
- Advertised MATLAB/Octave methods as `+n4m` with `+pls4all` compatibility.

### Fixed

- Republished the core aggregate surface after `0.2.7` was tagged against the
  older methods WASM package name.

## [0.2.7] - 2026-07-06

RC11 core aggregate release head.

### Fixed

- Normalized the Python package license expression to the canonical SPDX
  casing `CECILL-2.1 OR AGPL-3.0-or-later`.

### Added

- Custom-host composition documentation for using the `nirs4all` WASM package
  with host-provided UI/runtime layers.

### Fixed

- Stabilized the R multimodal roundtrip E2E environment checks without changing
  the runtime contract.

## [0.2.6] - 2026-07-06

RC V1 package-name and upstream compatibility hardening.

### Changed

- Locked core Rust dependencies and merged the core main gates into the RC
  release train.
- Accepted the published/scoped WASM upstream package-name variants used by the
  release train.

## [0.2.5] - 2026-07-06

RC V1 topology: this historical train combined the first `LOCK-GOV` facade
slice (additive) with the Python distribution rename from the retired
`nirs4all-lite` name to `nirs4all-core` (Phase R1 of `docs/CORE_RENAME.md`,
executed by RC-A on the RC V1 control-board decision).

### Changed (RC V1 rename)

- Python distribution renamed from the retired `nirs4all-lite` name to
  **`nirs4all-core`** (`bindings/python/pyproject.toml`). This 0.2.x train
  briefly kept transitional Python import compatibility; that compatibility
  surface is superseded by the 0.3.0 canonical `nirs4all_core` + `n4a` package.
  Rust/npm/R/MATLAB names are unaffected (already the bare `nirs4all`).
- `release_topology_manifest()` schema bumped to
  `nirs4all-core.release-topology.v2`: `aggregate.id = "nirs4all-core"`,
  `python.distribution = "nirs4all-core"`, install rows flipped, and the
  source/SBOM artifact renamed `nirs4all-core-source-sbom`.
- Release workflows build/validate/publish under the new name
  (`nirs4all_core-*` wheel, `nirs4all-core-<version>-src.*` source prefix,
  PyPI project `nirs4all-core`). The V1 RC target does not publish or maintain
  a public `nirs4all-lite` compatibility release.
- User-facing diagnostics across the five bindings now say
  "nirs4all-core portable subset".

First safe `LOCK-GOV` slice — **additive only**, no legacy import removed.

### Added

- Python `n4a` import facade — a brand-aligned root (`import n4a`) that
  re-exports the aggregate public surface and adds no behavior.
- Python `nirs4all_core` import root for the `nirs4all-core` aggregate.
  (Introduced additively; it became canonical in the 0.3.0 naming cleanup.)
- `docs/NAMING.md` documenting the per-language aggregate names, the lite→core
  direction, the facades, and the `n4a` token disambiguation (`n4a` import vs
  `.n4a` bundle extension vs `n4a-datasets` CLI) for `GOV-004`.
- `bindings/python/tests/test_facade.py` proving surface parity, object
  identity, `__getattr__` passthrough, and full-`nirs4all` coexistence.

### Fixed

- Removed the stale `License :: OSI Approved :: MIT License` trove classifier
  from the Python `pyproject.toml`; the SPDX `License-Expression`
  (`CECILL-2.1 OR AGPL-3.0-or-later`) is authoritative (PEP 639). The wheel
  metadata is no longer self-contradictory.

## [0.2.0] - 2026-06-14

**Breaking** (pre-1.0 minor bump, 0.1.0 → 0.2.0) — coordinated with the breaking
**nirs4all-methods 1.0.0** (C ABI 2.0 + the `n4m.<role>` namespace). The
then-current aggregate re-exported the methods surface, so consumers had to move
to the methods 1.0.0 / ABI-2 surface.

### Changed (breaking)

- Re-exports the ABI-2 `nirs4all-methods` surface. The Python aggregate now
  imports methods through the new `n4m.<role>` namespace
  (e.g. `n4m.transform.scatter`, `n4m.transform.smoothing`,
  `n4m.model_selection.splitters`) instead of the old flat `n4m.sklearn.*`
  layout.
- The Rust/WASM bindings load the ABI-2 C symbols: `n4m_pp_*` preprocessing
  entry points are now `n4m_transform_*`, and `n4m_split_*` selection entry
  points are now `n4m_model_selection_*`.
- Pinned `nirs4all-methods >= 1.0.0` (was `>= 0.99.0`) in the Python
  `methods`, `all`, and bundled-aggregate extras.

### Versioning

- Bumped the then-named lite project version `0.1.0` → `0.2.0` across every packaging
  manifest: the Rust crate (source of truth), the WASM `package.json` /
  `package-lock.json`, the Python `pyproject.toml`, and the R `DESCRIPTION`.
  The MATLAB/Octave archive version derives from the Rust crate version at
  build time.

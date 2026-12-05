# Catalog-native browser pipelines

`runBrowserPipeline` executes a linear native Methods recipe through DAG-ML's
WASM training service. Each transform is fitted inside its own training fold;
DAG validates the folds, selects the OOF candidate and orchestrates the full-data
refit. Core does not implement fitting, selection or prediction numerics.

```javascript
import { runBrowserPipeline, loadBrowserPipeline } from 'nirs4all';

const pipeline = {
  steps: [
    { method_id: 'preprocessing.scaling.standard_scale', role: 'transformer', params: {} },
    { method_id: 'models.regularized.ridge', role: 'regressor', params: {} },
  ],
  candidates: [{ alpha: 0.1 }, { alpha: 1 }],
};
const model = await runBrowserPipeline(trainingDataset, { pipeline, sourceId: 'spectra' });
const exportedText = model.export();
const restored = await loadBrowserPipeline(exportedText);
const prediction = await restored.predict(targetFreePredictionDataset);
```

IO's public dataset owns row alignment and target shape. Numeric feature/target buffers use float32 storage at the Core boundary, matching CPU DatasetPackage storage; native Methods owns the subsequent matrix arithmetic. This profile accepts one
complete numeric source, one or more fully observed regression targets, or one
integer classification target. The last step is a native regressor/classifier;
preceding steps are catalog-native transformers/selectors. Parameters are checked
against the live Methods manifest before any FIT. Browser integer parameters must be exactly representable safe JavaScript integers; CPU recipes with larger int64 parameters are refused by this profile. Training-row retention and
additional fit inputs (weights, blocks, domain, groups as model inputs) are refused.

Groups require explicit fold IDs or a Methods splitter. Native leakage validation
checks their split; repetition and independent-unit overrides require a different
qualified profile.

## Methods splitter folds

`options.splitter = {method_id, params}` names a catalog method that the live
Methods manifest declares with the `splitter` role, for example
`{method_id: 'splitters.spxy_g_fold', params: {n_splits: 3}}`. It replaces the
default K-fold and is refused together with declared fold IDs or `folds`.

```javascript
const model = await runBrowserPipeline(groupedTwoTargetDataset, {
  pipeline, splitter: { method_id: 'splitters.spxy_g_fold', params: { n_splits: 3 } },
});
model.outcome.effective_plan.fold_set; // the signed DAG-ML FoldSet
model.splitter;                         // {method_id, params, methods_abi}
```

- Methods runs the split through its generic procedure binding (`methodClass`)
  and returns every fold in native order. Core adds no split arithmetic and no
  per-method table: parameter names and the `y`/`groups` inputs come from the
  manifest. Inputs the manifest does not declare are not passed.
- `y` is the complete IO target matrix, so several target columns reach the
  multi-target SPXY kinds unchanged; Methods refuses them for single-target kinds.
- Group labels reach Methods as first-seen integer codes. The FoldSet keeps the
  original labels (or origin IDs) in `sample_groups`, so DAG-ML refuses any fold
  that puts one group on both sides, including folds from an ungrouped splitter.
- Each Methods fold becomes one FoldSet fold (`n4m.fold.<i>`). Train and
  validation sample IDs keep the native order. When a sample is not validated
  exactly once, such as a single train/test split, the FoldSet uses DAG-ML's
  `resampled` partition mode. DAG-ML 0.5 CV selection refuses to rank candidates
  on a single fold (`need >=2 folds or an explicit score target`); one-shot
  splitters use the explicit holdout below, never an automatic fallback.
- The declaration is signed into the campaign metadata (`native_splitter`) and
  `retrain` reuses it. The exported `nirs4all.native-pipeline.v1` envelope and
  the DAG-ML recipe are unchanged: the splitter is a run option, not a recipe
  step, because the DAG-ML `NativePipelineRecipe` admits only
  transformer/selector steps and a final regressor/classifier.

## One-shot Methods splits: explicit holdout of one fixed learner

`runBrowserHoldout(dataset, {pipeline, splitter})` evaluates ONE fixed candidate
on a one-fold Methods split (Kennard-Stone, SPXY, KMeans, ...). It is a parity
check of a fixed learner, not a model search: the retained test rows never rank
alternatives.

```javascript
const result = await runBrowserHoldout(dataset, {
  pipeline: { steps, candidates: [{ alpha: 1 }] },          // exactly one candidate
  splitter: { method_id: 'splitters.kennard_stone', params: { test_size: 0.25 } },
});
result.bank;          // DAG-ML single_resampled_holdout_bank.v1 evidence (test predictions, targets, RMSE)
result.packageJson;   // DAG-ML InitialFullRefitPackage, fitted on the train rows only
await result.predict(targetFreeRows); // PREDICT replay, no FIT
```

- The Methods fold is signed as the plan's precomputed `resampled` FoldSet. DAG-ML
  `execute_single_holdout_bank` (WASM `execute_single_holdout_bank_json`,
  `pipeline_steps_v1` controller 1.1.0) fits on the train rows and reports native
  RMSE on the actual test fold. Its Cartesian chain/model-parameter axes hold one
  value each, so there is nothing to rank.
- Core checks that the bank's train/validation cohorts equal the Methods fold in
  order, then runs DAG-ML's no-splitter `execute_initial_full_refit` on a
  train-only envelope. Held-out rows never reach that REFIT.
- Target identity: Core forwards the IO dataset's target names, which must be
  explicit, unique and nonblank, in target-column order, to the controller, the
  graph metadata and DAG-ML. It declares the report profile per request: one target
  uses `regression_report.population_rmse_ratios.v1` (`variants[0].report`, bytes
  unchanged); several targets use DAG-ML's
  `regression_report.population_rmse_ratios.per_target.v1`. Then `report` is null and
  `target_reports` holds one scalar v1 report per target in that order. Each target
  RMSE stays in its own unit, and the bank `rmse` is DAG-ML's native unweighted mean
  of the per-target RMSE values. Core refuses a result whose report shape or target
  order differs from the declared profile.
- Runtime support: the per-target profile is scheduled for DAG-ML 0.8.0 (unreleased),
  outside Core's qualified `dag-ml-wasm` peer range. A runtime without it, such as
  dag-ml-wasm 0.5, refuses the request (`unknown variant`). Core then fails closed
  and names the missing profile. Scalar holdouts are unaffected.
- Core refuses several candidates, `folds`, a missing splitter and a non-regressor
  final step before any FIT. DAG-ML refuses a multi-fold splitter (`holdout bank
  requires exactly one Resampled fold`) and, under the per-target profile, more than
  one candidate. No refusal falls back to another route.

## Native Rust sibling: `nirs4all::methods_split::run`

The Rust crate runs the same composition natively from a JSON request:
`{schema_version: 1, cohort: {sample_ids, x, y, target_names, groups?},
splitter: {method_id, params}, pipeline: {steps, candidates}, seed}`, with the
`libn4m` path of the selected linked or dynamic runtime.

- The splitter goes through `n4m::roles::run_procedure` with the manifest-declared
  `y`/`groups` inputs and first-seen group codes, as above. The result carries the
  signed declaration, the DAG-ML FoldSet and `mode`.
- One fold (`single_holdout`): exactly one candidate,
  `execute_single_holdout_bank` on the `pipeline_steps_v1` node, the same cohort
  check, then `execute_initial_full_refit` on a train-only IO package. The result
  holds the bank and the REFIT training IDs and package digest.
- Several folds (`cv`): DAG-ML FIT_CV over the FoldSet, OOF RMSE selection and
  `refit_one` through `execute_dataset_package_methods_training`. The result holds
  the TrainingOutcome, whose `training_influence` records each `fit_cv:<fold>` and
  `refit:full` fit scope.
- Limit: DAG-ML Archive V2 does not yet admit the native `pipeline_steps_v1`
  RolePipeline codec or per-step `n4m_estimator` artifacts. This route therefore
  returns evaluation evidence only and does not persist a predictable archive.

The browser qualification covers StandardScale → Ridge with multiple targets and
grouped folds, and binary PLS-LDA label prediction. It does not establish parity
for every method in the catalog or every classifier probability surface.

Every refitted node retains its own opaque N4ME state and native descriptor in
`nirs4all.native-pipeline.v1`. The exact JSON string is the transport: do not parse
and stringify it, because native uint64 seeds can exceed JavaScript's exact range.
The shared Rust envelope validator checks package/outcome closure before loading.
Native Methods import checks method identity, capabilities and planned parameters
again before prediction. Hydrated state is released even when replay fails.

The CPU and browser consumers use the same pipeline envelope and N4ME states.
`NativePipeline.load(exportedText, {cli})` exposes the native CPU CLI transport in
Node; Python/R/MATLAB use the native CPU facade. Prediction performs no FIT.
This envelope is not an Archive V2 `.n4a`; its artifact kind is `n4m_estimator`.
The existing bounded workflow `.n4a` remains a separate documented format.

This API needs the matching Core, DAG WASM and IO matrix-projection distribution
cohort. A source checkout qualified with local upstream patches is development
evidence, not proof that an earlier public version exposes the new API.

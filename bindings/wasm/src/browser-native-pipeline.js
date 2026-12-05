// Product orchestration only: IO owns alignment, DAG owns CV/selection/replay,
// Methods owns each estimator and its opaque N4ME state.
import { workflowDependencies, workflowHashes } from './workflow.js';
import { loadArchiveV2Native } from './archive-v2.js';
import { trainingResultView } from './result-view.js';
import { n4mSplitterFoldSet, n4mSplitterSpec } from './n4m-fold-set.js';
const json = JSON.stringify;
const requireValue = (value, message) => { if (!value) throw new TypeError(message); };
const models = new WeakMap();
function boundedRecipe(recipe) {
  requireValue(recipe && typeof recipe === 'object' && Object.keys(recipe).sort().join() === 'candidates,steps'
    && Array.isArray(recipe.steps) && recipe.steps.length >= 1 && recipe.steps.length <= 32
    && Array.isArray(recipe.candidates) && recipe.candidates.length >= 1 && recipe.candidates.length <= 32, 'Expected 1..32 native steps/candidates');
  for (const [i, step] of recipe.steps.entries()) {
    requireValue(step && Object.keys(step).every(key => ['method_id', 'role', 'params'].includes(key)) && typeof step.method_id === 'string'
      && step.method_id.trim() && (i === recipe.steps.length - 1 ? ['regressor', 'classifier'] : ['transformer', 'selector']).includes(step.role), 'Invalid native pipeline step');
    requireValue(step.params === undefined || step.params && typeof step.params === 'object' && !Array.isArray(step.params), 'Native params must be a map');
  }
  for (const params of [...recipe.steps.map(step => step.params ?? {}), ...recipe.candidates]) {
    requireValue(params && typeof params === 'object' && !Array.isArray(params)
      && !Object.hasOwn(params, 'method_id') && !Object.hasOwn(params, 'unsafe_flags'), 'Parameter map cannot override method identity/safety');
  }
  return structuredClone(recipe);
}
async function dependencies(options) {
  const [deps, native, adapter] = await Promise.all([workflowDependencies(options), loadArchiveV2Native(),
    options.estimatorAdapter ?? import('dag-ml-wasm/n4m-estimator-controller')]);
  requireValue(typeof native.native_pipeline_fragments_json === 'function' && typeof deps.dag.native_estimator_descriptor_json === 'function', 'Native pipeline requires the matching Core/DAG browser cohort');
  return {...deps, native, Controller: adapter.N4mWasmEstimatorControllers};
}
// Match IO's CPU DatasetPackage storage at the host boundary. Methods still
// receives/owns its native matrix arithmetic; this is a dtype conversion only.
function matrixStorage(dense) {
  if (dense.task_type === 'classification' && dense.y) requireValue(dense.y.flat().every(label => Number.isSafeInteger(label) && Math.fround(label) === label), 'Classification IDs must be exactly representable integers before storage conversion');
  const f32 = value => { const number = Math.fround(value); requireValue(Number.isFinite(number), 'Native dataset value exceeds finite float32 storage'); return number; };
  return {...dense, X:dense.X.map(row => row.map(f32)), y:dense.y?.map(row => row.map(f32)) ?? null};
}
function registration(deps, dense, sourceId, targetNames) {
  const positions = new Map(dense.sample_ids.map((id, i) => [id, i]));
  const select = ids => ids.map(id => { const index = positions.get(id); requireValue(index !== undefined, 'Unknown native task sample'); return index; });
  const matrix = values => ({data: Float64Array.from(values.flat()), rows: values.length, cols: values[0].length});
  return new deps.Controller({methods: deps.methods, dagMl: deps.dag, digest: deps.digest, targetNames,
    resolveFeatures: ({view}) => {
      requireValue(view.source_ids.length === 1 && view.source_ids[0] === sourceId, 'Native source mismatch');
      return {sampleIds: [...view.sample_ids], matrix: matrix(select(view.sample_ids).map(index => dense.X[index]))};
    },
    resolveTargets: ({sampleIds}) => { requireValue(dense.y, 'Target-free replay cannot request fitting labels');
      return {sampleIds: [...sampleIds], matrix: matrix(select(sampleIds).map(index => dense.y[index]))}; },
  });
}
function envelope(deps, dense, raw, sourceId, sourceSchema) {
  const hash = workflowHashes(deps.digest);
  const plan = {id:'io:native-pipeline', output_representation:'tabular_numeric', issues:[], steps:[{
    kind:'materialize', source_id:sourceId, adapter_id:null, input_representation:null, output_representation:'tabular_numeric',
    fit_scope:'stateless', requires_user_choice:false, metadata:{output:'port:X'}}]};
  const relations = {records:dense.sample_ids.map((id, i) => ({observation_id:`obs:${id}`, sample_id:id, target_id:dense.y ? `target:${id}` : null,
    source_id:sourceId, group_id:dense.groups?.[i] != null ? String(dense.groups[i]) : null, origin_sample_id:dense.origin_ids?.[i] !== id ? dense.origin_ids?.[i] ?? null : null, is_augmented:false}))};
  return {schema_version:1, schema_fingerprint:hash(sourceSchema), plan_fingerprint:hash(plan),
    relation_fingerprint:deps.dag.sample_relation_set_fingerprint_json(json(relations)), plan, coordinator_relations:relations,
    data_content_fingerprint:hash(dense.X), target_content_fingerprint:dense.y ? hash(dense.y) : null, metadata:{}};
}
function foldSet(deps, dense, options) {
  const dependent = dense.groups !== null || dense.origin_ids.some((origin, i) => origin !== dense.sample_ids[i]);
  const declared = dense.fold_ids.some(id => id !== null);
  const sampleGroups = dependent ? Object.fromEntries(dense.sample_ids.map((id, i) => [id, String(dense.groups?.[i] ?? dense.origin_ids[i])])) : null;
  if (options.splitter !== undefined) {
    // Methods computes the folds; DAG validates them against the sample groups/origins.
    requireValue(!declared && options.folds === undefined, 'A Methods splitter cannot be combined with declared fold IDs or a fold count');
    return n4mSplitterFoldSet(deps.methods, options.splitter, {sampleIds:dense.sample_ids, X:dense.X, Y:dense.y, groups:dense.groups, sampleGroups});
  }
  requireValue(!dependent || declared, 'Grouped/dependent samples require declared leakage-safe fold IDs or a Methods splitter');
  if (!declared) return {foldSet:JSON.parse(deps.dag.kfold_split_json(json({n_splits:options.folds ?? 2, shuffle:false, seed:options.seed ?? 91}), json(dense.sample_ids), 'native:folds')), splitter:null};
  requireValue(dense.fold_ids.every(id => id !== null), 'Every training row requires a declared fold ID');
  const unique = [...new Set(dense.fold_ids)];
  requireValue(unique.length >= 2, 'At least two declared folds required');
  return {foldSet:{id:'native:declared-folds', sample_ids:dense.sample_ids, sample_groups:sampleGroups ?? {},
    folds:unique.map((fold, i) => ({fold_id:`native.fold.${i}`, train_sample_ids:dense.sample_ids.filter((_, j) => dense.fold_ids[j] !== fold),
      validation_sample_ids:dense.sample_ids.filter((_, j) => dense.fold_ids[j] === fold), metadata:{}}))}, splitter:null};
}
/** Generic catalog-resolved native CV/OOF/refit, executed entirely in WASM. */
export async function runBrowserPipeline(value, options = {}) {
  const recipe = boundedRecipe(options.pipeline), sourceId = options.sourceId ?? 'spectra', seed = options.seed ?? 91;
  if (options.splitter !== undefined) n4mSplitterSpec(options.splitter);
  requireValue(Number.isSafeInteger(seed) && seed >= 0 && Number.isSafeInteger(options.folds ?? 2) && (options.folds ?? 2) >= 2, 'Safe nonnegative seed and at least two folds required');
  const deps = await dependencies(options), ds = deps.io.dataset(value), record = ds.toJSON(), dense = matrixStorage(ds.toMatrixRegression(sourceId)), raw = record.dataset;
  requireValue(!dense.independent_unit_ids && !dense.repetition_ids, 'This browser profile requires sample/group identity, without repetition or independent-unit overrides');
  requireValue(dense.y && dense.partitions.every(partition => partition === 'train'), 'Native training requires observed targets and train rows');
  const classification = recipe.steps.at(-1).role === 'classifier';
  requireValue((dense.task_type === 'classification') === classification, 'Native recipe role differs from the IO target task');
  requireValue(!classification || dense.target_names.length === 1 && dense.y.flat().every(label => Number.isSafeInteger(label) && Math.fround(label) === label), 'Classification requires one exactly representable integer target');
  const sourceSchema = deps.io.publicSourceSchema(record, sourceId), env = envelope(deps, dense, raw, sourceId, sourceSchema);
  const firstId = recipe.steps.length === 1 ? 'model:pls' : 'transform:0';
  const binding = {node_id:firstId, input_name:'x', request_id:env.plan.id, schema_fingerprint:env.schema_fingerprint, plan_fingerprint:env.plan_fingerprint,
    relation_fingerprint:env.relation_fingerprint, output_representation:'tabular_numeric', feature_set_id:'x', source_ids:[sourceId], require_relations:true,
    view_policy:{fit_partition:'fold_train', predict_partition:'fold_validation', include_augmented_train:false, include_augmented_validation:false, include_excluded:false, require_sample_ids:true}, metadata:{}};
  const controller = registration(deps, dense, sourceId, dense.target_names);
  try {
    const policy = {split_unit:dense.groups !== null ? 'group' : 'sample', forbid_origin_cross_fold:true, allow_observation_split_with_shared_target:false,
      require_group_ids:dense.groups !== null, unsafe_flags:[]};
    const folds = foldSet(deps, dense, options);
    const splitParams = folds.splitter ? {kind:'precomputed', producer:'n4m', method_id:folds.splitter.method_id} : {};
    const steps = recipe.steps.map((step, i) => ({kind:i === recipe.steps.length - 1 ? 'model' : 'transform', id:i === recipe.steps.length - 1 ? 'model:pls' : `transform:${i}`,
      operator:`n4m:${step.method_id}`, params:{...(step.params ?? {}), method_id:step.method_id}}));
    const compiled = JSON.parse(deps.dag.compile_pipeline_dsl_artifact_with_controllers_json(json({id:'dsl:native-pipeline', input:{name:'x', representation:'tabular_numeric'},
      campaign_id:'campaign:native-pipeline', root_seed:seed, leakage_policy:policy, data_bindings:[binding],
      split_invocation:{id:'native:split', controller_id:null, leakage_policy:policy, params:splitParams, fold_set:folds.foldSet}, steps}), json(controller.manifests)));
    // Resolve every role and every parameter candidate before any fit callback.
    for (let i = 0; i < recipe.steps.length; ++i) {
      const step = recipe.steps[i], owner = `controller:n4m.${step.role}`, node = {controller_id:owner, operator_ref:`n4m:${step.method_id}`, params:{method_id:step.method_id, ...(step.params ?? {})}};
      controller.planned(node);
      if (i === recipe.steps.length - 1) for (const params of recipe.candidates) controller.planned({...node, params:{...node.params, ...params}});
    }
    compiled.campaign_template.metadata = {...compiled.campaign_template.metadata, native_pipeline_recipe:recipe, raw_source_schema:sourceSchema,
      native_training_relations:env.coordinator_relations, input_sample_ids:[...dense.sample_ids], ...(folds.splitter && {native_splitter:folds.splitter})};
    compiled.campaign_template.generation = {strategy:'cartesian', max_variants:recipe.candidates.length, dimensions:[{name:'native_model_params', choices:recipe.candidates.map((params, i) => ({
      label:`candidate_${i}`, value:i, param_overrides:Object.keys(params).length ? [{node_id:'model:pls', params}] : [], active_subsequence:null}))}]};
    const request = {schema_version:1, request_id:'training:native-pipeline', plan_id:'plan:native-pipeline', graph:compiled.graph, campaign:compiled.campaign_template,
      controller_manifests:controller.manifests, data_identities:[JSON.parse(deps.dag.training_data_identity_json(json(binding), json(env)))], parameter_patches:[], patch_policies:[],
      influence_requirements:[], training_losses:[], request_fingerprint:'0'.repeat(64), options:{refit:true, refit_strategy:'refit_one', seed,
        selection:{id:'selection:native-pipeline', metric:{name:classification ? 'balanced_accuracy' : 'rmse', objective:classification ? 'maximize' : 'minimize'}, required_metric_level:'sample', require_finite:true, evaluation_scope:'oof'},
        selection_output_id:'output:prediction', outputs:[{output_id:'output:prediction', node_id:'model:pls', port_name:'oof', prediction_level:'sample', unit_level:'physical_sample',
          prediction_kind:classification ? 'class_label' : 'regression_point', target_names:dense.target_names, target_units:dense.target_names.map(() => null), class_labels:dense.target_names.map(() => []), output_order:'target_order', target_space:'raw'}],
        scheduler:{kind:'sequential', backend:null, workers:1}, resources:{cpu_threads:1, memory_bytes:null, gpu_devices:[], wall_time_ms:null},
        artifacts:{cv_artifacts:'discard', prediction_caches:'retain', fitted_artifacts:'portable_required'}}};
    const runId = options.runId ?? `run:browser-native:${globalThis.crypto.randomUUID()}`;
    const capture = JSON.parse(deps.dag.execute_training_json(deps.dag.sign_training_request_json(json(request)), json({[`${firstId}.x`]:env}), json(env.coordinator_relations),
      `package:${runId}`, `outcome:${runId}`, runId, `bundle:${runId}`, controller.callback));
    // Native fragments are deliberately embedded unchanged, including uint64 seeds.
    const text = `{"schema":"nirs4all.native-pipeline.v1","schema_version":1,"config":${json({source_id:sourceId, pipeline:recipe})},"training_outcome":${capture.training_outcome_json},"package":${capture.portable_predictor_package_json}}`;
    return loadBrowserPipeline(text, options);
  } finally { controller.close(); }
}
export class BrowserNativePipeline {
  constructor(token, text, fragments) {
    requireValue(token === models, 'Use runBrowserPipeline/loadBrowserPipeline');
    models.set(this, {text, fragments});
  }
  get config() { return JSON.parse(models.get(this).fragments.config_json); }
  get outcome() { return JSON.parse(models.get(this).fragments.training_outcome_json); }
  /** The signed Methods splitter declaration that produced the CV folds, or null. */
  get splitter() { return JSON.parse(models.get(this).fragments.package_json).template.campaign.metadata?.native_splitter ?? null; }
  export() { return models.get(this).text; }
  predict(value, options = {}) { return predictBrowserPipeline(this, value, options); }
  retrain(value, options = {}) {
    const signed = this.splitter, splitter = signed && {method_id:signed.method_id, params:signed.params};
    return runBrowserPipeline(value, {...(splitter && {splitter}), ...options, sourceId:this.config.source_id, pipeline:this.config.pipeline});
  }
  compare(query = {}) { return trainingResultView(this.outcome, this.outcome.effective_plan.fold_set.sample_ids).compare(query); }
}
/** Load CPU/browser N4ME state without fitting; exact JSON text is required. */
export async function loadBrowserPipeline(text, options = {}) {
  requireValue(typeof text === 'string', 'Native pipeline loading requires exact JSON text to preserve uint64 values');
  const native = await loadArchiveV2Native(), fragments = JSON.parse(native.native_pipeline_fragments_json(text));
  const config = JSON.parse(fragments.config_json); boundedRecipe(config.pipeline);
  return new BrowserNativePipeline(models, text, fragments);
}
export async function predictBrowserPipeline(model, value, options = {}) {
  requireValue(models.has(model), 'Expected a BrowserNativePipeline');
  const deps = await dependencies(options), {fragments} = models.get(model), pkg = JSON.parse(fragments.package_json), config = JSON.parse(fragments.config_json);
  const ds = deps.io.dataset(value), record = ds.toJSON(), dense = matrixStorage(ds.toMatrixRegression(config.source_id)), raw = record.dataset;
  requireValue(dense.y === null && dense.partitions.every(partition => partition === 'predict'), 'Prediction requires target-free predict rows');
  const sourceSchema = deps.io.publicSourceSchema(record, config.source_id);
  if (pkg.template.campaign.metadata.raw_source_schema) requireValue(workflowHashes(deps.digest)(sourceSchema) === workflowHashes(deps.digest)(pkg.template.campaign.metadata.raw_source_schema), 'Prediction source schema differs from training');
  const env = envelope(deps, dense, raw, config.source_id, sourceSchema), identity = pkg.data_identities[0], binding = Object.values(pkg.template.campaign.data_bindings).flat()[0];
  const savedRelations = pkg.template.campaign.metadata.native_training_relations ?? {records:pkg.effective_plan.fold_set.sample_ids.map(id => ({
    observation_id:`obs:${id}`, sample_id:id, target_id:`target:${id}`, source_id:config.source_id, group_id:pkg.effective_plan.fold_set.sample_groups[id] ?? null, origin_sample_id:null, is_augmented:false}))};
  const trainingEnvelope = {...env, schema_fingerprint:identity.schema_fingerprint, plan_fingerprint:identity.plan_fingerprint, relation_fingerprint:identity.relation_fingerprint,
    data_content_fingerprint:identity.data_content_fingerprint, target_content_fingerprint:identity.target_content_fingerprint, coordinator_relations:savedRelations};
  const predictEnvelope = JSON.parse(deps.dag.attach_predict_cohort_to_envelope_json(json(trainingEnvelope), json({role:'inference', target_names:pkg.output_bindings[0].target_names,
    data_content_fingerprint:env.data_content_fingerprint, target_content_fingerprint:null, relations:env.coordinator_relations})));
  const key = `${binding.node_id}.${binding.input_name}`, controller = registration(deps, dense, config.source_id, pkg.output_bindings[0].target_names);
  try {
    const request = deps.dag.sign_training_replay_request_json(json({schema_version:1, request_id:'predict:browser-native', source_outcome_fingerprint:pkg.training_outcome.outcome_fingerprint,
      phase:'PREDICT', data_envelope_keys:[key], output_binding_ids:pkg.output_bindings.map(output => output.binding_id), request_fingerprint:'0'.repeat(64)}));
    return JSON.parse(deps.dag.replay_training_package_json(fragments.package_json, request, json({[key]:predictEnvelope}), json(controller.manifests),
      'outcome:browser-native:predict', 'run:browser-native:predict', controller.callback));
  } finally { controller.close(); }
}

// One-shot Methods splits use DAG-ML's explicit single-resampled-holdout bank: FIT_CV on the
// split's train rows, the RMSE report on its actual test fold (never a synthetic `avg`), then
// DAG's no-splitter initial REFIT on the train-only cohort. The bank is restricted to ONE fixed
// candidate, so the retained test rows score a fixed learner and never rank alternatives.
const HOLDOUT_NODE = 'model:holdout';
const HOLDOUT_PROFILE = 'single_resampled_holdout_bank.v1';
// DAG-ML report profiles, declared explicitly per request. One target: the scalar v1 report (dag-ml-wasm
// 0.5, unchanged bytes). Several targets: DAG-ML's per-target report set (scheduled for DAG-ML 0.8.0, outside
// Core's qualified `dag-ml-wasm` peer range); a runtime without it refuses the request and Core fails closed.
const HOLDOUT_SCALAR_REPORT = 'regression_report.population_rmse_ratios.v1';
const HOLDOUT_PER_TARGET_REPORT = 'regression_report.population_rmse_ratios.per_target.v1';
const holdoutResults = new WeakMap();
function holdoutTargetNames(dense) {
  const names = dense.target_names;
  requireValue(Array.isArray(names) && names.length >= 1 && names.length === dense.y[0].length
    && names.every(name => typeof name === 'string' && name.trim() === name && name) && new Set(names).size === names.length,
  'Holdout targets need explicit, unique, nonblank names in target-column order');
  return [...names];
}
function holdoutBank(deps, profile, args) {
  try { return JSON.parse(deps.dag.execute_single_holdout_bank_json(...args)); } catch (error) {
    // Only the owner's refusal of the declared profile itself means "this runtime lacks it"; anything else propagates.
    if (profile !== HOLDOUT_PER_TARGET_REPORT || !String(error?.message ?? error).includes(HOLDOUT_PER_TARGET_REPORT)) throw error;
    const version = typeof deps.dag.dag_ml_version === 'function' ? deps.dag.dag_ml_version() : 'unknown';
    throw new TypeError(`The loaded DAG-ML WASM runtime (${version}) refused the multi-target holdout request; `
      + `it requires DAG-ML's ${HOLDOUT_PER_TARGET_REPORT} report profile. No fallback is used. Owner error: ${error?.message ?? error}`);
  }
}
// The report shape must match the declared profile and the forwarded target order, or Core refuses the result.
function checkHoldoutReports(variant, profile, names) {
  requireValue(json(variant.validation_predictions?.target_names) === json(names), 'DAG-ML holdout predictions lost the declared target order');
  if (profile === HOLDOUT_SCALAR_REPORT) {
    requireValue(variant.report && variant.target_reports === undefined, 'DAG-ML holdout bank returned no scalar report');
    return;
  }
  requireValue(variant.report === null && Array.isArray(variant.target_reports) && variant.target_reports.length === names.length
    && variant.target_reports.every((report, i) => json(report.target_names) === json([names[i]]) && report.target_width === 1
      && report.metric_profile === HOLDOUT_SCALAR_REPORT),
  `DAG-ML holdout bank returned no ${HOLDOUT_PER_TARGET_REPORT} report set in the declared target order`);
}
function holdoutRows(dense, ids) {
  const positions = new Map(dense.sample_ids.map((id, i) => [id, i]));
  const rows = ids.map(id => { const index = positions.get(id); requireValue(index !== undefined, 'Holdout sample is outside the IO cohort'); return index; });
  return {...dense, sample_ids:[...ids], X:rows.map(i => dense.X[i]), y:dense.y && rows.map(i => dense.y[i]),
    groups:dense.groups && rows.map(i => dense.groups[i]), origin_ids:rows.map(i => dense.origin_ids[i]), partitions:rows.map(i => dense.partitions[i]), fold_ids:rows.map(() => null)};
}
async function holdoutDependencies(options) {
  const [deps, adapter] = await Promise.all([dependencies(options), options.pipelineStepsAdapter ?? import('dag-ml-wasm/n4m-controller')]);
  requireValue(typeof deps.dag.execute_single_holdout_bank_json === 'function' && typeof deps.dag.execute_initial_full_refit_json === 'function'
    && adapter.N4M_PIPELINE_STEPS_CONTROLLER_VERSION, 'Single holdout requires the DAG-ML WASM holdout bank, initial REFIT and pipeline_steps_v1 controller');
  return {...deps, PipelineController:adapter.N4mWasmRegressionController, pipelineStepsVersion:adapter.N4M_PIPELINE_STEPS_CONTROLLER_VERSION};
}
function holdoutController(deps, dense, sourceId, targetNames) {
  const positions = new Map(dense.sample_ids.map((id, i) => [id, i]));
  const select = ids => ids.map(id => { const index = positions.get(id); requireValue(index !== undefined, 'Unknown holdout task sample'); return index; });
  const matrix = values => ({data:Float64Array.from(values.flat()), rows:values.length, cols:values[0].length});
  return new deps.PipelineController({methods:deps.methods, operators:{[HOLDOUT_NODE]:{type:'N4mRolePipeline'}}, targetNames, digest:deps.digest,
    controllerVersion:deps.pipelineStepsVersion,
    resolveFeatures:({view}) => { requireValue(view.source_ids.length === 1 && view.source_ids[0] === sourceId, 'Holdout source mismatch');
      return {sampleIds:[...view.sample_ids], matrix:matrix(select(view.sample_ids).map(i => dense.X[i]))}; },
    resolveTargets:({sampleIds}) => { requireValue(dense.y, 'Target-free replay cannot request fitting labels');
      return {sampleIds:[...sampleIds], matrix:matrix(select(sampleIds).map(i => dense.y[i]))}; }});
}
function holdoutBinding(env, sourceId) {
  return {node_id:HOLDOUT_NODE, input_name:'x', request_id:env.plan.id, schema_fingerprint:env.schema_fingerprint, plan_fingerprint:env.plan_fingerprint,
    relation_fingerprint:env.relation_fingerprint, output_representation:'tabular_numeric', feature_set_id:'x', source_ids:[sourceId], require_relations:true,
    view_policy:{fit_partition:'fold_train', predict_partition:'fold_validation', include_augmented_train:false, include_augmented_validation:false, include_excluded:false, require_sample_ids:true}, metadata:{}};
}
/** Explicit one-shot evaluation of one fixed native recipe on a Methods train/test split (no ranking, no fallback). */
export async function runBrowserHoldout(value, options = {}) {
  const recipe = boundedRecipe(options.pipeline), sourceId = options.sourceId ?? 'spectra', seed = options.seed ?? 91;
  requireValue(options.splitter !== undefined, 'Single holdout requires a Methods splitter');
  n4mSplitterSpec(options.splitter);
  requireValue(options.folds === undefined, 'Single holdout takes its split from the Methods splitter only');
  requireValue(recipe.candidates.length === 1, 'Single holdout evaluates exactly one fixed candidate; the retained test fold cannot rank candidates');
  requireValue(recipe.steps.at(-1).role === 'regressor', 'The DAG-ML WASM holdout bank scores native regressors (RMSE)');
  requireValue(Number.isSafeInteger(seed) && seed >= 0, 'Safe nonnegative seed required');
  const deps = await holdoutDependencies(options), ds = deps.io.dataset(value), record = ds.toJSON(), dense = matrixStorage(ds.toMatrixRegression(sourceId)), raw = record.dataset;
  requireValue(!dense.independent_unit_ids && !dense.repetition_ids, 'This browser profile requires sample/group identity, without repetition or independent-unit overrides');
  requireValue(dense.y && dense.partitions.every(partition => partition === 'train'), 'Holdout evaluation requires observed targets and train rows');
  requireValue(dense.task_type !== 'classification', 'The DAG-ML WASM holdout bank scores regression targets');
  const folds = foldSet(deps, dense, options);
  const sourceSchema = deps.io.publicSourceSchema(record, sourceId), env = envelope(deps, dense, raw, sourceId, sourceSchema);
  const steps = recipe.steps.map(step => ({methodId:step.method_id, params:{...(step.params ?? {})}}));
  const targetNames = holdoutTargetNames(dense), reportProfile = targetNames.length === 1 ? HOLDOUT_SCALAR_REPORT : HOLDOUT_PER_TARGET_REPORT;
  const controller = holdoutController(deps, dense, sourceId, targetNames);
  try {
    const manifest = controller.manifest(deps.dag), runId = options.runId ?? `run:holdout:${globalThis.crypto.randomUUID().replaceAll("-", "")}`;
    const policy = {split_unit:dense.groups !== null ? 'group' : 'sample', forbid_origin_cross_fold:true, allow_observation_split_with_shared_target:false,
      require_group_ids:dense.groups !== null, unsafe_flags:[]};
    const dsl = (binding, splitInvocation, generation) => ({id:'dsl:browser-holdout', campaign_id:'campaign:browser-holdout', root_seed:seed,
      input:{name:'x', representation:'tabular_numeric'}, leakage_policy:policy, data_bindings:[binding], ...generation,
      ...(splitInvocation && {split_invocation:splitInvocation}),
      steps:[{kind:'model', id:HOLDOUT_NODE, operator:{type:'N4mRolePipeline'}, params:{pipeline_steps_v1:steps, ...generation.fixed}}]});
    const plan = (spec, id, metadata) => {
      const {fixed, ...owner} = spec; void fixed;
      const compiled = JSON.parse(deps.dag.compile_pipeline_dsl_artifact_with_controllers_json(json(owner), json([manifest])));
      compiled.graph.metadata = {...compiled.graph.metadata, target_names:targetNames};
      compiled.campaign_template.metadata = {...compiled.campaign_template.metadata, ...metadata};
      return deps.dag.build_execution_plan_json(id, json(compiled.graph), json(compiled.campaign_template), json([manifest]));
    };
    const metadata = {native_pipeline_recipe:recipe, raw_source_schema:sourceSchema, native_splitter:folds.splitter, input_sample_ids:[...dense.sample_ids]};
    // Same DSL shape as DAG's portable linear compiler: chain axis, then the fixed model parameters.
    const bankPlan = plan({...dsl(holdoutBinding(env, sourceId), {id:'native:split', controller_id:null, leakage_policy:policy,
      params:{kind:'precomputed', producer:'n4m', method_id:folds.splitter.method_id}, fold_set:folds.foldSet},
    {generation_strategy:'cartesian', max_variants:1, generation_dimensions:[
      {name:'chain', choices:[{label:'chain:0', value:0, param_overrides:[{node_id:HOLDOUT_NODE, params:{pipeline_steps_v1:steps}}]}]},
      {name:'model_parameters', choices:[{label:'candidate:0', value:0, param_overrides:[{node_id:HOLDOUT_NODE, params:recipe.candidates[0]}]}]}], fixed:{}})}, 'plan:browser-holdout', metadata);
    const bank = holdoutBank(deps, reportProfile, [bankPlan, json([manifest]), json(env), json({schema_version:1, profile:HOLDOUT_PROFILE,
      report_profile:reportProfile, failure_group_dimension:'chain', target_node:HOLDOUT_NODE}), runId, String(seed), controller.callback]);
    requireValue(bank.status === 'selected' && bank.selected && bank.variants.length === 1 && bank.variants[0].eligible,
      `DAG-ML holdout bank refused: ${bank.refusal ?? ''} ${json(bank.chain_issues)} ${json(bank.variants.map(variant => variant.failure))}`);
    checkHoldoutReports(bank.variants[0], reportProfile, targetNames);
    const winner = bank.selected, fold = folds.foldSet.folds[0];
    requireValue(json(winner.training_sample_ids) === json(fold.train_sample_ids) && json(winner.validation_sample_ids) === json(fold.validation_sample_ids),
      'DAG-ML holdout cohorts differ from the Methods split');
    // DAG's no-splitter initial REFIT on the train-only cohort; held-out rows never reach it.
    const train = holdoutRows(dense, winner.training_sample_ids), trainEnv = envelope(deps, train, raw, sourceId, sourceSchema);
    const refitPlan = plan(dsl(holdoutBinding(trainEnv, sourceId), null, {fixed:recipe.candidates[0]}), 'plan:browser-holdout:refit', metadata);
    const refitParams = JSON.parse(refitPlan).node_plans[HOLDOUT_NODE].params;
    requireValue(json(Object.fromEntries(Object.entries(refitParams).sort())) === json(Object.fromEntries(Object.entries(winner.params_by_node[HOLDOUT_NODE]).sort())),
      'Initial REFIT parameters differ from the DAG-ML holdout identity');
    const refit = JSON.parse(deps.dag.execute_initial_full_refit_json(refitPlan, json([manifest]), json(trainEnv), json(winner.training_sample_ids),
      `package:${runId}`, `${runId}:refit`, String(seed), controller.callback));
    const result = new BrowserHoldoutResult(holdoutResults, refit.initial_full_refit_package_json, bank, folds, {source_id:sourceId, pipeline:recipe, seed, target_names:targetNames, report_profile:reportProfile});
    return result;
  } finally { controller.close(); }
}
export class BrowserHoldoutResult {
  constructor(token, packageJson, bank, folds, config) {
    requireValue(token === holdoutResults, 'Use runBrowserHoldout');
    holdoutResults.set(this, {packageJson, bank, foldSet:folds.foldSet, splitter:folds.splitter, config});
  }
  /** Exact DAG-ML `InitialFullRefitPackage` JSON text (train rows only); replay it with `predict`. */
  get packageJson() { return holdoutResults.get(this).packageJson; }
  /** DAG-ML single-holdout bank evidence: test-fold predictions, targets and RMSE report. */
  get bank() { return structuredClone(holdoutResults.get(this).bank); }
  get foldSet() { return structuredClone(holdoutResults.get(this).foldSet); }
  get splitter() { return structuredClone(holdoutResults.get(this).splitter); }
  get config() { return structuredClone(holdoutResults.get(this).config); }
  predict(value, options = {}) { return predictBrowserHoldout(this.packageJson, value, {...options, sourceId:this.config.source_id}); }
}
/** Replay a DAG-ML initial-REFIT package from `runBrowserHoldout` on target-free rows; no FIT. */
export async function predictBrowserHoldout(packageJson, value, options = {}) {
  requireValue(typeof packageJson === 'string', 'Holdout replay requires the exact DAG-ML package JSON text');
  const deps = await holdoutDependencies(options), sourceId = options.sourceId ?? 'spectra';
  deps.dag.validate_initial_full_refit_package_json(packageJson);
  const pkg = JSON.parse(packageJson), targetNames = pkg.effective_plan.graph_plan.graph.metadata.target_names;
  const ds = deps.io.dataset(value), record = ds.toJSON(), dense = matrixStorage(ds.toMatrixRegression(sourceId)), raw = record.dataset;
  requireValue(dense.y === null && dense.partitions.every(partition => partition === 'predict'), 'Prediction requires target-free predict rows');
  const sourceSchema = deps.io.publicSourceSchema(record, sourceId);
  requireValue(workflowHashes(deps.digest)(sourceSchema) === pkg.training_envelope.schema_fingerprint, 'Prediction source schema differs from training');
  const current = envelope(deps, dense, raw, sourceId, sourceSchema), controller = holdoutController(deps, dense, sourceId, targetNames);
  try {
    const predictEnvelope = deps.dag.initial_full_refit_predict_envelope_json(packageJson, json({role:'inference', target_names:targetNames,
      data_content_fingerprint:current.data_content_fingerprint, target_content_fingerprint:null, relations:current.coordinator_relations}));
    return JSON.parse(deps.dag.replay_initial_full_refit_json(packageJson, predictEnvelope, json(pkg.outputs.map(output => output.output_id)), '{}',
      options.runId ?? `run:browser-holdout:predict:${globalThis.crypto.randomUUID()}`, controller.callback));
  } finally { controller.close(); }
}

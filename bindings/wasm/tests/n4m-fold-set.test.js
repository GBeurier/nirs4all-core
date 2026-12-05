import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import test from 'node:test';
import {runBrowserPipeline, loadBrowserPipeline, runBrowserHoldout, predictBrowserHoldout} from '../src/browser-native-pipeline.js';
import {n4mSplitterFoldSet} from '../src/n4m-fold-set.js';
const paths = ['NIRS4ALL_METHODS_JS', 'NIRS4ALL_IO_JS', 'NIRS4ALL_DAG_JS', 'NIRS4ALL_ESTIMATOR_ADAPTER_JS'];
const qualified = paths.every(key => process.env[key]);
// Declares that NIRS4ALL_DAG_JS is a DAG-ML runtime with the per-target holdout report profile.
const perTarget = process.env.NIRS4ALL_DAG_PER_TARGET_HOLDOUT === '1';
async function dependencies() {
  const [methods, io, dagMl, estimatorAdapter] = await Promise.all(paths.map(key => import(pathToFileURL(process.env[key]))));
  await dagMl.default({module_or_path: await readFile(new URL('dag_ml_wasm_bg.wasm', pathToFileURL(process.env.NIRS4ALL_DAG_JS)))});
  // The DAG runtime's own pipeline_steps_v1 controller, when the runtime is not the installed dag-ml-wasm.
  const pipelineStepsAdapter = process.env.NIRS4ALL_DAG_CONTROLLER_JS ? await import(pathToFileURL(process.env.NIRS4ALL_DAG_CONTROLLER_JS)) : undefined;
  await methods.loadModule(); return {methods, io, dagMl, estimatorAdapter, ...(pipelineStepsAdapter && {pipelineStepsAdapter})};
}
const n = 24;
const X = Array.from({length: n}, (_, i) => Array.from({length: 6}, (_, j) => Math.fround(Math.sin(i * 0.9 + j * 0.4) + i * 0.05 + j * 0.2)));
const Y = X.map((row, i) => [Math.fround(row[0] * 2 - row[2] + 0.7), Math.fround(Math.cos(i * 1.7) * 3 + row[4])]);
const ids = X.map((_, i) => `id:${i}`), groups = X.map((_, i) => `group:${Math.floor(i / 3)}`);
const pipeline = {steps: [{method_id: 'preprocessing.scaling.standard_scale', role: 'transformer', params: {}},
  {method_id: 'models.regularized.ridge', role: 'regressor', params: {}}], candidates: [{alpha: 0.1}, {alpha: 1}]};
const flat = rows => ({data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length});
// splitNative is an independent Methods route (typed n4m_wasm_splitter_indices); fold index loops are its contract.
function splitNative(methods, kind, options, folds, withY = true) {
  return Array.from({length: folds}, (_, foldIndex) => {
    const split = methods.splitNative(kind, flat(X), withY ? flat(Y) : null, folds > 1 ? {...options, foldIndex} : options);
    return {train: Array.from(split.trainIndices, i => ids[i]), test: Array.from(split.testIndices, i => ids[i])};
  });
}
const sides = foldSet => foldSet.folds.map(fold => ({train: fold.train_sample_ids, test: fold.validation_sample_ids}));

test('two-target SPXY folds keep native order through DAG CV, refit, export and replay', {skip: !qualified}, async () => {
  const deps = await dependencies(), splitter = {method_id: 'splitters.spxy_fold', params: {n_splits: 3, y_metric: 'euclidean'}};
  const expected = splitNative(deps.methods, 'SPXYFold', {nSplits: 3, yMetric: 1}, 3);
  const direct = n4mSplitterFoldSet(deps.methods, splitter, {sampleIds: ids, X, Y});
  assert.deepEqual(sides(direct.foldSet), expected);
  const firstColumn = n4mSplitterFoldSet(deps.methods, splitter, {sampleIds: ids, X, Y: Y.map(row => [row[0]])});
  assert.notDeepEqual(sides(firstColumn.foldSet), expected, 'the second target column must reach Methods');
  const input = deps.io.Dataset.fromSources({spectra: X}, {sampleIds: ids, y: Y, targetNames: ['a', 'b']});
  const model = await runBrowserPipeline(input.toJSON(), {...deps, pipeline, splitter});
  const signed = model.outcome.effective_plan.fold_set;
  assert.equal(signed.id, 'folds:n4m:splitters.spxy_fold');
  assert.deepEqual(signed.sample_ids, ids);
  assert.deepEqual(sides(signed), expected);
  assert.equal(signed.partition_mode, undefined);
  assert.equal(model.splitter.method_id, 'splitters.spxy_fold');
  assert.equal(model.outcome.execution_bundle.refit_artifacts.length, 2);
  const restored = await loadBrowserPipeline(model.export(), deps);
  assert.deepEqual(restored.splitter, model.splitter);
  const inference = deps.io.Dataset.fromSources({spectra: X.slice(0, 2)}, {sampleIds: ['new:0', 'new:1'], targetNames: ['a', 'b'], partitions: ['predict', 'predict']});
  const out = await restored.predict(inference.toJSON(), deps);
  assert.ok(out.lineage.every(row => row.phase === 'PREDICT'));
  assert.ok(out.outputs[0].predictions[0].values.every(row => row.length === 2 && row.every(Number.isFinite)));
  const again = await restored.retrain(input.toJSON(), deps);
  assert.deepEqual(sides(again.outcome.effective_plan.fold_set), expected);
});

test('grouped SPXY folds pass DAG group checks; an ungrouped splitter that leaks is refused by DAG', {skip: !qualified}, async () => {
  const deps = await dependencies();
  const codes = groups.map(label => Number(label.split(':')[1]) + 1);
  const expected = Array.from({length: 3}, (_, foldIndex) => {
    const split = deps.methods.splitNative('SPXYGroupFold', flat(X), flat(Y), {nSplits: 3, groups: codes, foldIndex});
    return {train: Array.from(split.trainIndices, i => ids[i]), test: Array.from(split.testIndices, i => ids[i])};
  });
  const input = deps.io.Dataset.fromSources({spectra: X}, {sampleIds: ids, y: Y, targetNames: ['a', 'b'], groups});
  const model = await runBrowserPipeline(input.toJSON(), {...deps, pipeline, splitter: {method_id: 'splitters.spxy_g_fold', params: {n_splits: 3}}});
  const signed = model.outcome.effective_plan.fold_set;
  assert.deepEqual(sides(signed), expected);
  assert.deepEqual(signed.sample_groups, Object.fromEntries(ids.map((id, i) => [id, groups[i]])));
  for (const fold of signed.folds) {
    const train = new Set(fold.train_sample_ids.map(id => signed.sample_groups[id]));
    assert.ok(fold.validation_sample_ids.every(id => !train.has(signed.sample_groups[id])));
  }
  await assert.rejects(runBrowserPipeline(input.toJSON(), {...deps, pipeline, splitter: {method_id: 'splitters.spxy_fold', params: {n_splits: 3}}}),
    /leaks group/);
  await assert.rejects(runBrowserPipeline(input.toJSON(), {...deps, pipeline}), /declared leakage-safe fold IDs or a Methods splitter/);
});

test('a single train/test split is one resampled FoldSet fold, which DAG-ML CV selection cannot rank', {skip: !qualified}, async () => {
  const deps = await dependencies(), splitter = {method_id: 'splitters.kennard_stone', params: {test_size: 0.25}};
  const expected = splitNative(deps.methods, 'KennardStone', {testSize: 0.25}, 1, false);
  const {foldSet} = n4mSplitterFoldSet(deps.methods, splitter, {sampleIds: ids, X, Y});
  assert.equal(foldSet.partition_mode, 'resampled');
  assert.deepEqual(sides(foldSet), expected);
  // DAG-ML owns selection: one fold has no cross-fold OOF average, so it refuses to rank.
  const input = deps.io.Dataset.fromSources({spectra: X}, {sampleIds: ids, y: Y, targetNames: ['a', 'b']});
  await assert.rejects(runBrowserPipeline(input.toJSON(), {...deps, pipeline, splitter}), /need >=2 folds or an explicit score target/);
});

test('splitter declarations are refused before any FIT unless Methods declares them', {skip: !qualified}, async () => {
  const deps = await dependencies();
  const input = deps.io.Dataset.fromSources({spectra: X}, {sampleIds: ids, y: Y, targetNames: ['a', 'b']});
  const fit = deps.methods.NativeEstimator.prototype.fit;
  deps.methods.NativeEstimator.prototype.fit = () => { throw Error('FIT before splitter validation'); };
  try {
    const run = splitter => runBrowserPipeline(input.toJSON(), {...deps, pipeline, splitter});
    await assert.rejects(run({method_id: 'splitters.unknown'}), /not in the manifest/);
    await assert.rejects(run({method_id: 'models.regularized.ridge'}), /not as a splitter/);
    await assert.rejects(run({method_id: 'splitters.spxy_fold', params: {folds: 3}}), /no parameter 'folds'/);
    await assert.rejects(run({method_id: 'splitters.spxy_fold', params: {method_id: 'x'}}), /cannot override/);
    await assert.rejects(run({method_id: 'splitters.spxy_g_fold'}), /requires groups/);
    await assert.rejects(run({method_id: 'splitters.kbins_stratified'}), /procedure failed/);
    await assert.rejects(runBrowserPipeline(input.toJSON(), {...deps, pipeline, folds: 3, splitter: {method_id: 'splitters.spxy_fold'}}), /cannot be combined/);
  } finally { deps.methods.NativeEstimator.prototype.fit = fit; }
});

const fixed = {steps: pipeline.steps, candidates: [{alpha: 1}]};
const holdoutData = (deps, targets) => deps.io.Dataset.fromSources({spectra: X}, {sampleIds: ids, y: targets.y, targetNames: targets.names});
const bits = value => { const view = new DataView(new ArrayBuffer(8)); view.setFloat64(0, value); return view.getBigUint64(0); };

test('a one-shot Methods split runs DAG-ML single holdout of one fixed learner, then a train-only REFIT', {skip: !qualified}, async () => {
  const deps = await dependencies(), splitter = {method_id: 'splitters.kennard_stone', params: {test_size: 0.25}};
  const [expected] = splitNative(deps.methods, 'KennardStone', {testSize: 0.25}, 1, false);
  const input = holdoutData(deps, {y: Y.map(row => [row[0]]), names: ['a']});
  const model = await runBrowserHoldout(input.toJSON(), {...deps, pipeline: fixed, splitter});
  const bank = model.bank, [variant] = bank.variants;
  assert.equal(bank.status, 'selected');
  assert.equal(bank.profile, 'single_resampled_holdout_bank.v1');
  assert.equal(bank.variants.length, 1);
  assert.equal(model.foldSet.partition_mode, 'resampled');
  assert.deepEqual({train: bank.selected.training_sample_ids, test: bank.selected.validation_sample_ids}, expected);
  assert.deepEqual(variant.validation_predictions.sample_ids, expected.test);
  assert.ok(Number.isFinite(variant.selection_report.metrics.rmse));
  const pkg = JSON.parse(model.packageJson);
  assert.deepEqual(pkg.training_sample_ids, expected.train);
  assert.ok(expected.test.every(id => !pkg.training_sample_ids.includes(id)));
  // The train-only package must reproduce the bank's test-fold predictions bit for bit: no test row reached a FIT.
  const rows = expected.test.map(id => X[ids.indexOf(id)]);
  const unseen = deps.io.Dataset.fromSources({spectra: rows}, {sampleIds: expected.test, targetNames: ['a'], partitions: expected.test.map(() => 'predict')});
  const replay = await predictBrowserHoldout(model.packageJson, unseen.toJSON(), deps);
  assert.ok(replay.node_results.every(result => result.lineage.phase === 'PREDICT'));
  const [{prediction}] = replay.replay_outcome.outputs, at = (block, id) => block.values[block.sample_ids.indexOf(id)][0];
  for (const id of expected.test) assert.equal(bits(at(prediction, id)), bits(at(variant.validation_predictions, id)));
  const again = await model.predict(unseen.toJSON(), deps);
  assert.deepEqual(again.replay_outcome.outputs[0].prediction.values, prediction.values);
});

test('single holdout refuses ranking, multi-fold splits and multi-target RMSE reports without fallback', {skip: !qualified}, async () => {
  const deps = await dependencies(), splitter = {method_id: 'splitters.kennard_stone', params: {test_size: 0.25}};
  const one = holdoutData(deps, {y: Y.map(row => [row[0]]), names: ['a']}).toJSON();
  const fit = deps.methods.NativeEstimator.prototype.fit;
  deps.methods.NativeEstimator.prototype.fit = () => { throw Error('FIT before holdout validation'); };
  try {
    await assert.rejects(runBrowserHoldout(one, {...deps, pipeline, splitter}), /exactly one fixed candidate/);
    await assert.rejects(runBrowserHoldout(one, {...deps, pipeline: fixed}), /requires a Methods splitter/);
    await assert.rejects(runBrowserHoldout(one, {...deps, pipeline: fixed, splitter, folds: 3}), /from the Methods splitter only/);
  } finally { deps.methods.NativeEstimator.prototype.fit = fit; }
  // DAG-ML owns these refusals: a K-fold partition is not one Resampled fold, and its v1 report is scalar-only.
  await assert.rejects(runBrowserHoldout(one, {...deps, pipeline: fixed, splitter: {method_id: 'splitters.spxy_fold', params: {n_splits: 3}}}),
    /holdout bank requires exactly one Resampled fold/);
  if (!perTarget) {
    // A DAG-ML runtime without the per-target report profile refuses the explicit request before any FIT: fail closed.
    const two = holdoutData(deps, {y: Y, names: ['a', 'b']}).toJSON();
    deps.methods.NativeEstimator.prototype.fit = () => { throw Error('FIT before the report profile was admitted'); };
    try {
      await assert.rejects(runBrowserHoldout(two, {...deps, pipeline: fixed, splitter: {method_id: 'splitters.spxy', params: {test_size: 0.25}}}),
        /refused the multi-target holdout request; it requires DAG-ML's regression_report\.population_rmse_ratios\.per_target\.v1 report profile\. No fallback/);
    } finally { deps.methods.NativeEstimator.prototype.fit = fit; }
  }
});

const rmse = (block, truth, column) => {
  const errors = block.sample_ids.map((id, i) => block.values[i][column] - truth[ids.indexOf(id)][column]);
  return Math.sqrt(errors.reduce((acc, e) => acc + e * e, 0) / errors.length);
};
test('two-target one-shot SPXY: one fixed learner, per-target DAG-ML reports in the forwarded target order', {skip: !qualified || !perTarget}, async () => {
  const deps = await dependencies(), splitter = {method_id: 'splitters.spxy', params: {test_size: 0.25}};
  const {foldSet} = n4mSplitterFoldSet(deps.methods, splitter, {sampleIds: ids, X, Y});
  const [expected] = sides(foldSet);
  assert.notDeepEqual(sides(n4mSplitterFoldSet(deps.methods, splitter, {sampleIds: ids, X, Y: Y.map(row => [row[0]])}).foldSet)[0], expected);
  const model = await runBrowserHoldout(holdoutData(deps, {y: Y, names: ['protein', 'moisture']}).toJSON(), {...deps, pipeline: fixed, splitter});
  const {bank, config} = model, [variant] = bank.variants;
  assert.deepEqual([bank.status, bank.variants.length, config.report_profile], ['selected', 1, 'regression_report.population_rmse_ratios.per_target.v1']);
  assert.deepEqual({train: bank.selected.training_sample_ids, test: bank.selected.validation_sample_ids}, expected);
  assert.equal(variant.report, null);
  assert.deepEqual(variant.target_reports.map(report => report.target_names), [['protein'], ['moisture']]);
  variant.target_reports.forEach((report, j) => assert.equal(bits(report.metrics.rmse), bits(rmse(variant.validation_predictions, Y, j))));
  assert.equal(bits(variant.selection_report.metrics.rmse), bits((variant.target_reports[0].metrics.rmse + variant.target_reports[1].metrics.rmse) / 2));
  const pkg = JSON.parse(model.packageJson);
  assert.deepEqual(pkg.training_sample_ids, expected.train);
  const rows = expected.test.map(id => X[ids.indexOf(id)]);
  const unseen = deps.io.Dataset.fromSources({spectra: rows}, {sampleIds: expected.test, targetNames: ['protein', 'moisture'], partitions: expected.test.map(() => 'predict')});
  const replay = await model.predict(unseen.toJSON(), deps);
  const [{prediction}] = replay.replay_outcome.outputs, at = (block, id) => block.values[block.sample_ids.indexOf(id)];
  assert.deepEqual(prediction.target_names, ['protein', 'moisture']);
  for (const id of expected.test) assert.deepEqual(at(prediction, id).map(bits), at(variant.validation_predictions, id).map(bits));
  // Swapping the columns and their names swaps the reports; each target keeps its own result.
  const swapped = await runBrowserHoldout(holdoutData(deps, {y: Y.map(([a, b]) => [b, a]), names: ['moisture', 'protein']}).toJSON(), {...deps, pipeline: fixed, splitter});
  assert.deepEqual(swapped.bank.variants[0].target_reports.map(report => report.target_names[0]), ['moisture', 'protein']);
  assert.deepEqual(swapped.bank.selected.validation_sample_ids, expected.test);
  assert.equal(bits(swapped.bank.variants[0].target_reports[1].metrics.rmse), bits(variant.target_reports[0].metrics.rmse));
  await assert.rejects(runBrowserHoldout(holdoutData(deps, {y: Y, names: ['protein', 'moisture']}).toJSON(), {...deps, pipeline, splitter}), /exactly one fixed candidate/);
  // Group identity still reaches DAG-ML: an ungrouped one-shot split that separates a group is refused.
  const grouped = deps.io.Dataset.fromSources({spectra: X}, {sampleIds: ids, y: Y, targetNames: ['protein', 'moisture'], groups});
  await assert.rejects(runBrowserHoldout(grouped.toJSON(), {...deps, pipeline: fixed, splitter}), /leaks group/);
});

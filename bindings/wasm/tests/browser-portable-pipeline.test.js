import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { parse as parseYaml } from 'yaml';

import { loadPipelineDefinition, runBrowserPortablePipeline } from '../src/index.js';
import { requireMethodsArtifact } from './methods-artifact.js';

const read = path => readFileSync(new URL('../../../tests/parity/' + path, import.meta.url), 'utf8');
const oracle = JSON.parse(read('expected/portable_python_oracle.json'));

test('duplicate split keys are refused before loading a Methods runtime', async () => {
  for (const source of [
    '{"pipeline":[{"class":"n4m.KennardStone","params":{"test_size":0,"test_\\u0073ize":0.25}}]}',
    'pipeline:\n  - class: n4m.KennardStone\n    params: {test_size: 0, test_size: 0.25}',
  ]) {
    assert.throws(() => loadPipelineDefinition(source), /keys must be unique/);
    await assert.rejects(runBrowserPortablePipeline(source, oracle.dataset), /keys must be unique/);
  }
});

function close(actual, expected, tolerance) {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => assert.ok(Number.isFinite(value) && Math.abs(value - expected[i]) <= tolerance,
    `row ${i} expected ${expected[i]}, got ${value}`));
}

test('Core WASM executes the paired dense recipes against the full SDK oracle', async t => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href);
  const { dataset, cases, metadata: { tolerances } } = oracle;
  const ids = Array.from({ length: dataset.rows }, (_, i) => 'position_' + i);
  assert.ok(new Set(cases.map(item => item.name)).size >= 4);
  const orders = JSON.parse(read('expected/portable_split_order.json'));
  assert.equal(orders.length, 3);
  for (const expected of [...cases, ...orders]) {
    const run = extension => {
      const source = read('fixtures/' + expected.name + extension);
      if (!expected.prefix_length) return runBrowserPortablePipeline(source, dataset, { methods });
      const definition = parseYaml(source);
      const steps = definition.pipeline;
      steps.splice(expected.prefix_length, 0, steps.shift());
      return runBrowserPortablePipeline(definition, dataset, { methods });
    };
    const actual = await run('.json');
    assert.deepEqual(await run('.yaml'), actual);
    assert.equal(actual.profile, 'portable_linear_regression.v1');
    assert.equal(actual.owner_profile, 'pipeline_steps.v1');
    assert.equal(actual.name, expected.name);
    assert.deepEqual(actual.split, expected.split);
    assert.deepEqual(actual.identities.sample_ids, ids);
    assert.deepEqual(actual.identities.training_sample_ids, expected.split.trainIndices.map(i => ids[i]));
    assert.deepEqual(actual.identities.evaluation_sample_ids, expected.split.testIndices.map(i => ids[i]));
    close(actual.targets, expected.targets, tolerances.targets_abs);
    assert.equal(actual.variants.length, expected.variants.length);
    actual.variants.forEach((variant, i) => {
      const reference = expected.variants[i];
      assert.equal(variant.n_components, reference.n_components);
      close(variant.predictions, reference.predictions, tolerances.predictions_abs);
      close([variant.rmse], [reference.rmse], tolerances.rmse_abs);
    });
    assert.equal(actual.selected.n_components, expected.selected.n_components);
    assert.deepEqual(actual.selected, actual.variants.find(v => v.ordinal === actual.owner.decision.selected_candidate_id));
    assert.equal(actual.selected.rmse, actual.owner.decision.selected_score);
  }
  const fixture = JSON.parse(read('fixtures/portable_snv_pls.json'));
  await assert.rejects(runBrowserPortablePipeline(fixture, dataset, { methods, folds: 3 }), /Unsupported portable option/);
  fixture.pipeline[0].class = 'unknown.role';
  await assert.rejects(runBrowserPortablePipeline(fixture, dataset, { methods }), /unknown|unsupported|not admitted/i);
});

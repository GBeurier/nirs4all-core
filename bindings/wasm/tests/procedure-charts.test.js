// Model-free Methods procedures on raw input (DAG-ML procedure-only charts) in WASM.
//
// The cases are the Core procedure-chart fixture that the Rust host also runs
// (bindings/rust/nirs4all/tests/fixtures/procedure_charts_v1/cases.json): the
// same DSL text, training envelope and binary64 rows must give the fixture's
// outputs and result fingerprint in WASM. The real path needs dag-ml-wasm with
// `build_explicit_phase_plan_json` and Core's `n4m-procedure-chart` host, plus
// `@nirs4all/methods`. Without them these tests skip, unless
// NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 makes them fail.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { loadDagMlWasm, loadMethodsWasm } from '../src/index.js';
import { openN4aContainer, writeN4aContainer } from '../src/n4a.js';
import {
  openProcedureChartResults, reproduceProcedureChartResults, runProcedureCharts, sealProcedureChartResults,
} from '../src/procedure-charts.js';

const fixture = JSON.parse(readFileSync(new URL('../../rust/nirs4all/tests/fixtures/procedure_charts_v1/cases.json',
  import.meta.url), 'utf8'));
const current = JSON.parse(readFileSync(new URL('../../rust/nirs4all/tests/fixtures/procedure_charts_v1/methods110.json',
  import.meta.url), 'utf8'));
const WASM_CONTROLLER = 'controller:methods.wasm.diagnostic-chart';
const SEALED_CASE = 'utilities.finite_column_quantiles/finite_column_quantiles-finite-and-missing';

async function unavailable() {
  try {
    const dag = await loadDagMlWasm();
    if (typeof dag.build_explicit_phase_plan_json !== 'function') return 'dag-ml-wasm lacks build_explicit_phase_plan_json';
    await import('../src/methods/n4m_procedure_chart.mjs');
    await loadMethodsWasm();
    return null;
  } catch (error) {
    return `procedure-chart owners are unavailable: ${String(error?.message ?? error).split('\n')[0]}`;
  }
}

async function requireOwners(t) {
  const reason = await unavailable();
  if (reason === null) return true;
  if (process.env.NIRS4ALL_CORE_REQUIRE_METHODS_PARITY === '1') throw new Error(reason);
  t.skip(reason);
  return false;
}

// The exact fixture DSL text with only its controller id replaced: a JavaScript
// object round trip would retype the double parameters 0.0 and 1.0.
function recipe(item, packageId) {
  const reference = JSON.stringify(JSON.parse(item.dsl_text).steps[0].metadata.controller_id);
  const parts = item.dsl_text.split(reference);
  assert.equal(parts.length, 2, `${item.id}: the DSL names its controller once`);
  return { dsl: parts.join(JSON.stringify(WASM_CONTROLLER)), trainingEnvelope: item.envelope_text,
    trainingSampleIds: item.sample_ids, packageId };
}

function source(item) {
  const bytes = Buffer.from(item.x_f64le_hex, 'hex');
  const X = Float64Array.from({ length: bytes.length / 8 }, (_, i) => bytes.readDoubleLE(i * 8));
  assert.equal(X.length, item.x_shape[0] * item.x_shape[1]);
  return { sampleIds: item.sample_ids, X, cols: item.x_shape[1] };
}

const sealedCase = () => fixture.cases.find((c) => c.id === SEALED_CASE);

test('a procedure-chart recipe holds chart steps on one raw source only', async () => {
  const [item] = fixture.cases;
  const model = JSON.parse(item.dsl_text);
  model.steps[0].kind = 'model';
  await assert.rejects(runProcedureCharts({ ...recipe(item, 'package:test.model'), dsl: model }, source(item)), /chart steps only/);
  await assert.rejects(runProcedureCharts({ ...recipe(item, 'package:test.ids'), trainingSampleIds: [] }, source(item)),
    /trainingSampleIds/);
  await assert.rejects(runProcedureCharts({ ...recipe(item, ''), packageId: '' }, source(item)), /packageId/);
});

test('Core WASM procedure charts give the Core fixture outputs exactly', async (t) => {
  if (!(await requireOwners(t))) return;
  for (const item of fixture.cases) {
    const run = await runProcedureCharts(recipe(item, `package:test.${item.method}`), source(item));
    const [result] = run.record.procedure_results;
    const expected = current.cases[item.id] ?? item;
    assert.deepEqual(result.outputs, expected.expected_outputs, `${item.id}: outputs`);
    assert.equal(result.result_fingerprint, expected.expected_result_fingerprint, `${item.id}: result_fingerprint`);
    assert.deepEqual(run.calls.map((c) => [c.phase, c.sample_ids]), [['REFIT', item.sample_ids]]);
  }
});

test('Core WASM procedure charts preserve the exact named role input identities', async (t) => {
  if (!(await requireOwners(t))) return;
  const item = JSON.parse(readFileSync(new URL(
    '../../rust/nirs4all/tests/fixtures/procedure_charts_v1/paired_roles_ari.json',
    import.meta.url,
  )));
  const dsl = item.dsl_text.replace('controller:methods.rust.diagnostic-chart', WASM_CONTROLLER);
  const chart = { dsl, trainingEnvelope: item.envelope_text, trainingSampleIds: item.sample_ids,
    packageId: 'package:test.ari-paired', procedureReferences: item.procedure_references_text };
  const bytes = Buffer.from(item.x_f64le_hex, 'hex');
  const X = Float64Array.from({ length: item.sample_ids.length }, (_, i) => bytes.readDoubleLE(i * 8));
  const paired = Object.fromEntries(Object.entries(item.paired).map(([port, rows]) =>
    [port, { sampleIds: rows.sample_ids, values: BigInt64Array.from(rows.values, BigInt) }]));
  const input = { X, sampleIds: item.sample_ids, cols: item.x_shape[1], roles: { paired } };
  const run = await runProcedureCharts(chart, input);
  assert.equal(run.procedureReferencesJson, item.procedure_references_text);
  const [result] = run.record.procedure_results;
  assert.deepEqual(result.outputs, item.expected_outputs);
  assert.equal(result.result_fingerprint, item.expected_result_fingerprint);
  const reordered = structuredClone(input);
  reordered.roles.paired.x_labels.sampleIds.reverse();
  reordered.roles.paired.x_labels.values.reverse();
  const joined = await runProcedureCharts(chart, reordered);
  assert.equal(joined.record.procedure_results[0].result_fingerprint, result.result_fingerprint);
  reordered.roles.paired.x_labels.sampleIds[0] = 'unregistered-sample';
  await assert.rejects(runProcedureCharts(chart, reordered), /No row-paired value/);
  // The archive would drop the role inputs: sealing refuses the run, as in Rust.
  const identity = { owner: 'test', schema: 'test.x', schema_version: 1, fingerprint_profile: 'sha256.raw.v1',
    fingerprint: run.record.input_data_identities[0].data_content_fingerprint };
  await assert.rejects(sealProcedureChartResults(run, { inputs: [{ id: 'x', identity }] }), /procedure role inputs/);
});

test('a sealed results-only .n4a reproduces cold and refuses another input', async (t) => {
  if (!(await requireOwners(t))) return;
  const item = sealedCase();
  const rows = source(item);
  const run = await runProcedureCharts(recipe(item, 'package:test.sealed'), rows);
  const { archiveBytes } = await sealProcedureChartResults(run,
    { inputs: [{ id: 'x', identity: item.dataset_identity }] });
  const opened = await openProcedureChartResults(archiveBytes);
  assert.equal(opened.recordJson, run.recordJson);
  assert.equal(opened.dslJson, run.dslJson);
  assert.deepEqual(opened.inputs, [{ id: 'x', identity: item.dataset_identity }]);
  const { fresh } = await reproduceProcedureChartResults(archiveBytes, rows);
  assert.equal(fresh.record.procedure_results[0].result_fingerprint, item.expected_result_fingerprint);
  const X = Float64Array.from(rows.X);
  X[0] = Number.isFinite(X[0]) ? X[0] * 2 + 1 : 1;
  await assert.rejects(reproduceProcedureChartResults(archiveBytes, { ...rows, X }), /re-fit differs/);
});

test('a results-only .n4a stores the DAG-ML content types and refuses any other declaration', async (t) => {
  if (!(await requireOwners(t))) return;
  const { PROCEDURE_RESULTS_CONTENT_TYPES: types } = await import('dag-ml-wasm/procedure-results');
  const item = sealedCase();
  const run = await runProcedureCharts(recipe(item, 'package:test.content-types'), source(item));
  const inputs = [{ id: 'x', identity: item.dataset_identity }];
  const { archiveBytes } = await sealProcedureChartResults(run, { inputs });
  const container = await openN4aContainer(archiveBytes);
  const manifest = JSON.parse(new TextDecoder().decode(container.manifestBytes()));
  const members = manifest.members.map(({ path }) => ({ path, bytes: container.member(path).slice() }));
  container.close();
  const declared = (member) => [types[member].kind, types[member].id, types[member].version, types[member].fingerprint_profile];
  assert.deepEqual(manifest.artifacts.filter((a) => a.owner === 'dag-ml')
    .map((a) => [a.id, a.kind, a.content_type.id, a.content_type.version, a.identity.fingerprint_profile]), [
    ['result', ...declared('record')], ['dsl', ...declared('dsl')], ['controllers', ...declared('controller_manifests')],
    ['envelope', ...declared('training_envelope')], ['training_sample_ids', ...declared('training_sample_ids')]]);
  assert.deepEqual(manifest.artifacts.slice(1, 5).map((a) => a.kind), ['recipe', 'recipe', 'recipe', 'recipe']);
  assert.deepEqual(manifest.links.map((l) => [l.relation, l.source_artifact, l.target_artifact]), [
    ['recipe_of', 'dsl', 'result'], ['recipe_of', 'controllers', 'result'], ['recipe_of', 'envelope', 'result'],
    ['recipe_of', 'training_sample_ids', 'result'], ['dataset_of', 'input.x', 'result']]);

  const resealed = async (edit) => {
    const changed = structuredClone(manifest);
    edit(changed);
    return (await writeN4aContainer(changed, members)).archiveBytes;
  };
  const refused = async (edit, pattern) => assert.rejects(openProcedureChartResults(await resealed(edit)), pattern);
  // The provisional layout stored three recipe parts as attachments.
  await refused((m) => { m.artifacts[2].kind = 'attachment'; },
    /`controllers` \(dagml.controller_manifests\) is stored as attachment; DAG-ML declares it a recipe/);
  await refused((m) => { m.artifacts[0].content_type.version = 2; m.artifacts[0].identity.schema_version = 2; },
    /declares dagml.initial_refit_procedure_record version 2 of owner dag-ml; DAG-ML declares dag-ml version 1/);
  await refused((m) => { m.artifacts[3].identity.fingerprint_profile = 'dagml_tcv1'; },
    /`envelope` does not carry the DAG-ML dagml.external_data_plan_envelope identity/);
  await refused((m) => { m.artifacts[1].identity.fingerprint = 'b'.repeat(64); },
    /`dsl` bytes differ from its sha256.raw.v1 identity/);
  await refused((m) => { m.artifacts[0].identity.fingerprint = 'c'.repeat(64); }, /another record identity/);
  await refused((m) => { m.artifacts[4].content_type.id = 'dagml.training_ids'; },
    /exactly one dagml.training_sample_ids artifact; it holds 0/);
  // No Core copy of the content types: without the DAG-ML declaration there is no seal and no read.
  await assert.rejects(openProcedureChartResults(archiveBytes, { procedureResults: {} }), /declares no results-only/);
  await assert.rejects(sealProcedureChartResults(run, { inputs }, { procedureResults: {} }), /declares no results-only/);
  const v2 = { ...run, trainingEnvelopeJson: JSON.stringify({ ...JSON.parse(run.trainingEnvelopeJson), schema_version: 2 }) };
  await assert.rejects(sealProcedureChartResults(v2, { inputs }),
    /declares schema_version 2; a results-only archive stores the dagml.external_data_plan_envelope version 1/);
});

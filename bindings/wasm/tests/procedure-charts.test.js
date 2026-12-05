// Model-free Methods procedures on raw input (DAG-ML procedure-only charts) in WASM.
//
// The six raw-input diagnostics frozen from the Python DAG-ML procedure-chart host
// (tests/parity/expected/procedure_charts_python_dag_records.json) run through Core
// with the same DSL text and binary64 rows; each result_fingerprint must be equal.
// The real path needs dag-ml-wasm with `build_explicit_phase_plan_json` and its
// `n4m-procedure-chart` host, plus `@nirs4all/methods`. Without them the parity
// test skips, unless NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 makes it fail.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { loadDagMlWasm, loadMethodsWasm } from '../src/index.js';
import {
  openProcedureChartResults, reproduceProcedureChartResults, runProcedureCharts, sealProcedureChartResults,
} from '../src/procedure-charts.js';

const fixture = JSON.parse(readFileSync(new URL('../../../tests/parity/expected/procedure_charts_python_dag_records.json',
  import.meta.url), 'utf8'));
const WASM_CONTROLLER = 'controller:methods.wasm.diagnostic-chart';

async function unavailable() {
  try {
    const dag = await loadDagMlWasm();
    if (typeof dag.build_explicit_phase_plan_json !== 'function') return 'dag-ml-wasm lacks build_explicit_phase_plan_json';
    await import('dag-ml-wasm/n4m-procedure-chart');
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

// The exact Python DSL text with only its controller id replaced: a JavaScript
// object round trip would retype the double parameters 0.0 and 1.0.
function recipe(item, packageId) {
  const python = JSON.stringify(fixture.reference.python_controller_id);
  const parts = item.dsl_json.split(python);
  assert.equal(parts.length, 2, `${item.case}: the DSL names its controller once`);
  return { dsl: parts.join(JSON.stringify(WASM_CONTROLLER)), trainingEnvelope: item.training_envelope_json,
    trainingSampleIds: item.training_sample_ids, packageId };
}

function source(item) {
  const bytes = Buffer.from(item.source.x_float64_le_base64, 'base64');
  const X = new Float64Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  assert.equal(X.length, item.source.rows * item.source.cols);
  return { sampleIds: item.source.sample_ids, X, cols: item.source.cols };
}

test('a procedure-chart recipe holds chart steps on one raw source only', async () => {
  const [item] = fixture.cases;
  const model = JSON.parse(item.dsl_json);
  model.steps[0].kind = 'model';
  await assert.rejects(runProcedureCharts({ ...recipe(item, 'package:test.model'), dsl: model }, source(item)), /chart steps only/);
  await assert.rejects(runProcedureCharts({ ...recipe(item, 'package:test.ids'), trainingSampleIds: [] }, source(item)),
    /trainingSampleIds/);
  await assert.rejects(runProcedureCharts({ ...recipe(item, ''), packageId: '' }, source(item)), /packageId/);
});

test('Core WASM procedure charts reproduce the Python DAG-ML records exactly', async (t) => {
  if (!(await requireOwners(t))) return;
  assert.equal(fixture.comparison, 'exact');
  for (const item of fixture.cases) {
    const run = await runProcedureCharts(recipe(item, `package:test.${item.case}`), source(item));
    const [result] = run.record.procedure_results;
    assert.deepEqual(result.outputs.map((o) => ({ name: o.name, kind: o.kind,
      ...(o.kind === 'double_matrix' ? { rows: o.rows, cols: o.cols } : {}) })), item.python.outputs, `${item.case}: outputs`);
    assert.equal(result.result_fingerprint, item.python.result_fingerprint, `${item.case}: result_fingerprint`);
    assert.deepEqual(run.record.input_data_identities.map((i) => i.data_content_fingerprint),
      [item.python.input_data_content_fingerprint], `${item.case}: input identity`);
    assert.deepEqual(run.calls.map((c) => [c.phase, c.sample_ids]), [['REFIT', item.training_sample_ids]]);
  }
});

test('a sealed results-only .n4a reproduces cold and refuses another input', async (t) => {
  if (!(await requireOwners(t))) return;
  const item = fixture.cases.find((c) => c.case === 'finite_column_quantiles-finite-and-missing');
  const rows = source(item);
  const run = await runProcedureCharts(recipe(item, 'package:test.sealed'), rows);
  const { archiveBytes } = await sealProcedureChartResults(run,
    { inputs: [{ id: 'x', identity: item.provenance.archived_dataset_identity }] });
  const opened = await openProcedureChartResults(archiveBytes);
  assert.equal(opened.recordJson, run.recordJson);
  assert.equal(opened.dslJson, run.dslJson);
  assert.deepEqual(opened.inputs, [{ id: 'x', identity: item.provenance.archived_dataset_identity }]);
  const { fresh } = await reproduceProcedureChartResults(archiveBytes, rows);
  assert.equal(fresh.record.procedure_results[0].result_fingerprint, item.python.result_fingerprint);
  const X = Float64Array.from(rows.X);
  X[0] = Number.isFinite(X[0]) ? X[0] * 2 + 1 : 1;
  await assert.rejects(reproduceProcedureChartResults(archiveBytes, { ...rows, X }), /re-fit differs/);
});

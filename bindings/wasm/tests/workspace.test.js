import assert from 'node:assert/strict';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import test from 'node:test';
import { openWorkspace } from '../src/workspace.js';
import { nativeWorkspace } from '../src/native-workspace.js';
import { openExperiment } from '../src/result-view.js';
const fixture = process.env.NIRS4ALL_WORKSPACE_FIXTURE;

test('SDK SQLite/Parquet workspace snapshot queries native results and exports fit-free lifecycle', { skip: !fixture }, async () => {
  const indexBytes = fs.readFileSync(path.join(fixture, 'workspace.json'));
  const index = JSON.parse(indexBytes);
  const members = Object.fromEntries(Object.keys(index.files).map(name => [name, fs.readFileSync(path.join(fixture, name))]));
  const workspace = await openWorkspace(indexBytes, members);
  const run = workspace.runs()[0].runId;
  const view = JSON.parse(fs.readFileSync(path.join(fixture, index.runs[run].path, 'result_view.json')));
  assert.deepEqual(workspace.predictions(run), view.predictions);
  assert.equal(workspace.compare(run).length, view.score_set.reports.length);
  if (process.env.NIRS4ALL_METHODS_JS && process.env.NIRS4ALL_WORKSPACE_PREDICT_DATA) {
    const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
    const data = JSON.parse(fs.readFileSync(process.env.NIRS4ALL_WORKSPACE_PREDICT_DATA));
    await methods.loadModule();
    const module = methods.getModule(), original = module.ccall;
    module.ccall = function(name, ...args) {
      if (/^n4m_(model|role_pipeline|estimator)_fit/.test(name)) throw Error('Workspace replay FIT forbidden');
      return original.call(this, name, ...args);
    };
    try {
      const result = await workspace.predictMethods(run, { X: data.x, rows: data.x.length,
        cols: data.x[0].length, sampleIds: data.sample_ids }, { methods });
      assert.deepEqual(result.sampleIds, data.sample_ids);
      assert.equal(result.rows, data.x.length);
      if (process.env.NIRS4ALL_WORKSPACE_PREDICT_ORACLE) {
        const expected = JSON.parse(fs.readFileSync(process.env.NIRS4ALL_WORKSPACE_PREDICT_ORACLE)).y_pred.flat();
        assert.equal(result.data.length, expected.length);
        result.data.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) <= 1e-8));
      }
    } finally { module.ccall = original; }
  }
  const snapshot = workspace.export();
  members['store.sqlite'][0] ^= 1;
  await assert.rejects(openWorkspace(indexBytes, members), /integrity/);
  const loaded = await openWorkspace(snapshot.indexBytes, snapshot.members);
  assert.deepEqual(loaded.predictions(run), workspace.predictions(run));
  workspace.close();
  assert.equal(workspace.closed, true);
  assert.throws(() => workspace.predictions(run), /closed/);
  assert.throws(() => workspace.export(), /closed/);
  const bad = JSON.parse(indexBytes); bad.files['../escape'] = bad.files['store.sqlite'];
  await assert.rejects(openWorkspace(new TextEncoder().encode(JSON.stringify(bad)), snapshot.members), /member path/);
});

test('a relocated native project exports the same closed experiment for WASM', {
  skip: !fixture || !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const dir = fs.mkdtempSync(path.join(tmpdir(), 'experiment-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const source = path.join(dir, 'project'), backup = path.join(dir, 'backup'), output = path.join(dir, 'export');
  const index = JSON.parse(fs.readFileSync(path.join(fixture, 'workspace.json')));
  const [run] = Object.keys(index.runs);
  const prefix = index.runs[run].path + '/';
  const artifact = path.join(fixture, prefix);
  const created = await nativeWorkspace(source, { name: 'create', project_id: 'orchard' }, { readOnly: false });
  await nativeWorkspace(source, { name: 'import_experiment', artifact }, { readOnly: false, expectedRevision: created.revision });
  const catalog = await nativeWorkspace(source, { name: 'list' });
  const pinned = { expectedRevision: catalog.revision };
  await nativeWorkspace(source, { name: 'backup', destination: backup }, pinned);
  fs.rmSync(source, { recursive: true });
  const query = await nativeWorkspace(backup, { name: 'query', run_id: run }, pinned);
  assert.equal(query.workspace_id, created.workspace_id);
  await nativeWorkspace(backup, { name: 'export_run', run_id: run, destination: output }, pinned);
  const members = {};
  for (const name of Object.keys(index.files).filter(key => key.startsWith(prefix))) {
    const file = name.slice(prefix.length);
    members[file] = fs.readFileSync(path.join(output, file));
    assert.deepEqual(members[file], fs.readFileSync(path.join(fixture, name)));
  }
  const opened = await openExperiment(members['experiment.json'], members);
  assert.equal(opened.runId, run);
  assert.deepEqual(opened.predictions(), query.result.predictions);
  assert.deepEqual(opened.compare().map(({ isWinner, ...row }) => row), query.result.score_set.reports);
});

test('workspace retains __proto__ member bytes and rejects unlisted journals', { skip: !fixture }, async () => {
  const { createHash } = await import('node:crypto');
  const index = JSON.parse(fs.readFileSync(path.join(fixture, 'workspace.json')));
  const members = Object.fromEntries(Object.keys(index.files).map(name => [name, fs.readFileSync(path.join(fixture, name))]));
  const extra = new TextEncoder().encode('safe exact member');
  Object.defineProperty(members, '__proto__', { value: extra, enumerable: true });
  Object.defineProperty(index.files, '__proto__', { value: createHash('sha256').update(extra).digest('hex'), enumerable: true });
  const workspace = await openWorkspace(new TextEncoder().encode(JSON.stringify(index)), members);
  const snapshot = workspace.export();
  assert.deepEqual(snapshot.members.__proto__, extra);
  const reopened = await openWorkspace(snapshot.indexBytes, snapshot.members);
  reopened.close();
  workspace.close();
  await assert.rejects(openWorkspace(snapshot.indexBytes, { ...snapshot.members, 'store.sqlite-wal': extra }), /unlisted/);
});

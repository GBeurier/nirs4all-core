import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { nativeWorkspace, nativeWorkspaceCapabilities } from '../src/native-workspace.js';

test('workspace refuses ambiguous local operations before dispatch', async () => {
  const operation = { name: 'list' };
  const path = 'unused';
  await assert.rejects(nativeWorkspace(path, operation, { expectedRevision: 2 ** 53 }), RangeError);
  await assert.rejects(nativeWorkspace(path, operation, { readOnly: null }), TypeError);
  await assert.rejects(nativeWorkspace(path, '{"name":"list"},"read_only":false'), SyntaxError);
  await assert.rejects(nativeWorkspace(path, '[]'), TypeError);
});

test('native project access pins revisions and preserves exact recipes', {
  skip: !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'native workspace-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, 'project');
  const capabilities = await nativeWorkspaceCapabilities();
  assert.equal(capabilities.operations.list.read_only, true);
  assert.equal(capabilities.operations.save_recipe.read_only, false);
  const create = { name: 'create', project_id: 'orchard' };
  await assert.rejects(nativeWorkspace(path, create), /read_only/);
  const initial = await nativeWorkspace(path, create, { readOnly: false });
  assert.equal(initial.schema, capabilities.request_schema);
  const recipe = `{"name":"save_recipe","recipe_id":"one","pipeline":{
    "steps":[{"method_id":"models.ridge","role":"regressor","params":{"alpha":1.0}}],
    "candidates":[{}]},"source_policies":[]}`;
  const saved = await nativeWorkspace(path, recipe, { readOnly: false, expectedRevision: initial.revision });
  await assert.rejects(nativeWorkspace(path, recipe, {
    readOnly: false, expectedRevision: initial.revision,
  }), /revision_conflict/);
  const current = await nativeWorkspace(path, { name: 'list' }, { expectedRevision: saved.revision });
  assert.equal(current.workspace_id, initial.workspace_id);
  assert.equal(current.result.recipes.length, 1);
  assert.match(current.toNativeJSON(), /"alpha":\s*1\.0\b/);
  await assert.rejects(nativeWorkspace(path, { name: 'query', run_id: 'absent' }), /unknown_entry/);
});

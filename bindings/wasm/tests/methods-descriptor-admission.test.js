import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { loadBrowserPipeline } from 'nirs4all';

test('browser load and export respect signed native estimator descriptors', async () => {
  const fixtures = new URL('../../rust/nirs4all/tests/fixtures/methods/', import.meta.url);
  const pipeline = await readFile(new URL('estimator_pipeline.json', fixtures), 'utf8');
  const changes = JSON.parse(await readFile(new URL('estimator_mutations.json', fixtures), 'utf8'));
  assert.equal((await loadBrowserPipeline(pipeline)).export(), pipeline);
  for (const [mutation, message] of [
    ['role', /cannot be owned/],
    ['format', /unsupported native estimator descriptor/],
    ['missing', /must carry a native estimator descriptor/],
  ]) {
    // Rust verifies these exact substitutions against freshly signed artifacts.
    let edited = pipeline;
    for (const [before, after] of changes[mutation]) edited = edited.replaceAll(before, after);
    await assert.rejects(loadBrowserPipeline(edited), message);
  }
});

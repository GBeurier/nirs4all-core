import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { N4mRolePipeline } from '../src/index.js';
import { requireMethodsArtifact } from './methods-artifact.js';

const current = JSON.parse(readFileSync(new URL('../../../tests/parity/expected/n4m_roles_methods110.json', import.meta.url), 'utf8'));

function fixture(cols) {
  const rows = 21;
  const X = Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) =>
    Math.sin((i + 1) * (j + 1) / 9) + Math.cos((i + 1) + (j + 1) / 7) + (i + 1) * (j + 1) / 100));
  const y = X.map((x) => 1.3 + 0.7 * x[1] - 0.4 * x[5]);
  const heldout = [1, 7, 16].map((row) => X[row].map((value) => value + 0.031));
  return { train: { X, y, rows, cols }, test: { X: heldout, rows: heldout.length, cols } };
}

const cases = [
  { id: 'mbpls', cols: 12, method: 'models.multiblock.mb_pls',
    params: { n_components: 2 }, fitInputs: { blocks: [4, 4, 4] } },
  { id: 'group_sparse_regression', cols: 8, method: 'models.sparse.group_sparse_pls',
    params: { n_components: 2, keep_groups: [2], mode: 'regression' },
    fitInputs: { featureGroups: [0, 0, 1, 1, 2, 2, 3, 3] } },
  { id: 'group_sparse_canonical', cols: 8, method: 'models.sparse.group_sparse_pls',
    params: { n_components: 1, keep_groups: [3], mode: 'canonical' },
    fitInputs: { featureGroups: [0, 0, 1, 1, 2, 2, 3, 3] } },
];

for (const item of cases) {
  test(`Methods 1.10 WASM ${item.id} matches the native owner prediction`, async (t) => {
    const artifact = requireMethodsArtifact(t);
    if (!artifact) return;
    const methods = await import(artifact.indexUrl.href);
    const data = fixture(item.cols);
    const fitted = await N4mRolePipeline.fit({ pipeline: [{ class: `n4m:${item.method}`, params: item.params }] },
      { ...data.train, fitInputs: item.fitInputs }, { methods });
    try {
      const expected = current[item.id].predict;
      const predicted = fitted.predict(data.test).data;
      assert.equal(predicted.length, expected.length);
      predicted.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-10));
    } finally {
      fitted.dispose();
    }
  });
}

import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const modulePath = process.env.NIRS4ALL_RAGGED_NODE;
const { nativeWorkspace } = await import(modulePath
  ? pathToFileURL(modulePath).href
  : '../../../bindings/wasm/src/native-workspace.js');
for (const { key, fields } of JSON.parse(readFileSync('requests.json', 'utf8'))) {
  const { expected_revision: expectedRevision, ...selectors } = fields;
  let raw;
  try {
    const view = await nativeWorkspace('backup', { name: 'query_observations', ...selectors },
      { readOnly: true, expectedRevision });
    raw = view.toNativeJSON();
  } catch (error) {
    if (!error.message.includes('revision_conflict')) throw error;
    raw = '"revision_conflict"';
  }
  writeFileSync(`node-${key}.json`, raw);
}

// Cold Node replay of the R run exported by Octave.
import { readFileSync, writeFileSync } from 'node:fs';
import { NativeMultimodal } from '../../../bindings/wasm/src/native-multimodal.js';

const io = await import(process.env.NIRS4ALL_IO_JS);
const model = await NativeMultimodal.load(readFileSync('selected.json', 'utf8'));
for (const suffix of ['', '-fresh']) {
  const data = JSON.parse(readFileSync(`predict${suffix}.json`, 'utf8'));
  const result = await model.predict(data, { io, runId: `cold${suffix}` });
  writeFileSync(`node-predictions${suffix}.json`, JSON.stringify(result));
}

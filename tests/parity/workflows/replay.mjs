// Cold Node replay of the R run exported by Octave.
import { readFileSync, writeFileSync } from 'node:fs';
import { NativeMultimodal } from '../../../bindings/wasm/src/native-multimodal.js';

const io = await import(process.env.NIRS4ALL_IO_JS);
const model = await NativeMultimodal.load(readFileSync('selected.json', 'utf8'));
const data = JSON.parse(readFileSync('predict.json', 'utf8'));
const result = await model.predict(data, { io, runId: 'cold' });
writeFileSync('node-predictions.json', JSON.stringify(result));

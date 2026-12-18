import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const entry = process.env.NIRS4ALL_RAGGED_NODE;
if (entry !== undefined && !path.isAbsolute(entry)) {
  throw new Error('NIRS4ALL_RAGGED_NODE must be an absolute module path');
}
const {MultimodalPredictor} = await import(
  entry === undefined ? '../../../bindings/wasm/src/multimodal.js' : pathToFileURL(entry).href
);
if (typeof MultimodalPredictor?.load !== 'function') throw new Error('Core module lacks MultimodalPredictor.load');
const io = await import(process.env.NIRS4ALL_IO_JS);
const methods = await import(process.env.NIRS4ALL_METHODS_JS);
await methods.loadModule();
const results = [];
for (const name of fs.readFileSync('cases.txt', 'utf8').trim().split('\n')) {
  let model;
  try {
    model = await MultimodalPredictor.load(fs.readFileSync(name + '.json', 'utf8'), {io, methods});
  } catch (error) {
    if (!error.message.includes('Invalid multimodal predictor')) throw error;
    results.push('refused');
    continue;
  }
  try {
    const data = path.join(process.env.NIRS4ALL_MULTIMODAL_FIXTURE, 'predict.json');
    const predictions = model.predict(JSON.parse(fs.readFileSync(data, 'utf8')));
    fs.writeFileSync('js-' + name + '.json', JSON.stringify(predictions));
    results.push(model.targetNames[0]);
  } finally {
    model.close();
  }
}
fs.writeFileSync('js.txt', results.join('\n') + '\n');

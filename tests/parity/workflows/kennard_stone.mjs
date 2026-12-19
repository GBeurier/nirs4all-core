import fs from 'node:fs';
import {pathToFileURL} from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE));
const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
const source = fs.readFileSync(process.argv[2] ?? 'recipe.json', 'utf8');
const dataset = JSON.parse(fs.readFileSync('dataset.json', 'utf8'));
const result = await core.runBrowserPortablePipeline(source, dataset, {methods});
fs.writeFileSync('js.json', JSON.stringify(result));

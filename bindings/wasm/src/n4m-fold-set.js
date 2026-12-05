// Product adapter only: Methods owns the split arithmetic and the fold order,
// DAG-ML owns the FoldSet contract, its leakage checks and every later use.
// Core resolves the splitter from the live Methods manifest, passes the inputs
// that manifest declares and maps the returned row indices to sample IDs.
const requireValue = (value, message) => { if (!value) throw new TypeError(message); };
const plainObject = value => value !== null && typeof value === 'object' && !Array.isArray(value)
  && Object.getPrototypeOf(value) === Object.prototype;

/** Validate a `{method_id, params}` splitter declaration and return a detached copy. */
export function n4mSplitterSpec(splitter) {
  requireValue(plainObject(splitter) && Object.keys(splitter).every(key => key === 'method_id' || key === 'params')
    && typeof splitter.method_id === 'string' && splitter.method_id.trim() === splitter.method_id && splitter.method_id,
  'A Methods splitter is declared as {method_id, params}');
  const params = splitter.params ?? {};
  requireValue(plainObject(params) && !Object.hasOwn(params, 'method_id') && !Object.hasOwn(params, 'unsafe_flags'),
    'Splitter params must be a map that cannot override method identity/safety');
  return structuredClone({ method_id: splitter.method_id, params });
}

function manifestEntry(methods, methodId) {
  requireValue(typeof methods?.manifest === 'function' && typeof methods?.methodClass === 'function',
    'This Methods build has no generic procedure binding (manifest, methodClass)');
  const manifest = methods.manifest();
  const entry = manifest.methods.find(method => method.method_id === methodId);
  requireValue(entry, `Splitter '${methodId}' is not in the manifest of this Methods build (ABI ${manifest.abi})`);
  requireValue(Array.isArray(entry.roles) && entry.roles.includes('splitter'),
    `Methods declares '${methodId}' with roles [${entry.roles}], not as a splitter`);
  const names = new Set(entry.params.map(param => param.name));
  return { entry, names, abi: manifest.abi };
}

function inputDemand(entry, name, supplied) {
  const demand = entry.inputs?.[name] ?? 'none';
  requireValue(['none', 'optional', 'required'].includes(demand), `Unknown Methods input demand '${demand}' for ${name}`);
  requireValue(demand !== 'required' || supplied, `Splitter '${entry.method_id}' requires ${name}`);
  return demand !== 'none' && supplied;
}

const matrix = rows => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });

/**
 * Run one manifest-declared Methods splitter and return its DAG-ML FoldSet.
 *
 * `X` and `Y` are row-major arrays (one row per sample); `Y` may have several
 * target columns and reaches Methods unchanged. `groups` holds one label per
 * sample; Methods receives first-seen integer codes (the native group splitters
 * compare labels for equality only) while the FoldSet keeps the labels, so
 * DAG-ML refuses a fold that puts one group on both sides. Train and validation
 * IDs keep the native order. Every fold becomes one FoldSet fold; the set is a
 * partition when each sample is validated exactly once, otherwise DAG-ML's
 * `resampled` mode (for example a single train/test split).
 */
export function n4mSplitterFoldSet(methods, splitter, { sampleIds, X, Y = null, groups = null, sampleGroups = null, id } = {}) {
  const spec = n4mSplitterSpec(splitter);
  const { entry, names, abi } = manifestEntry(methods, spec.method_id);
  for (const name of Object.keys(spec.params)) {
    requireValue(names.has(name), `Splitter '${spec.method_id}' has no parameter '${name}' in this Methods build`);
  }
  requireValue(Array.isArray(sampleIds) && sampleIds.length >= 2 && sampleIds.every(sample => typeof sample === 'string' && sample)
    && new Set(sampleIds).size === sampleIds.length, 'Splitter sample IDs must be unique non-empty strings');
  const n = sampleIds.length;
  const rectangular = (rows, label) => requireValue(Array.isArray(rows) && rows.length === n && rows[0]?.length >= 1
    && rows.every(row => row.length === rows[0].length && row.every(Number.isFinite)), `${label} must be finite and aligned to the sample IDs`);
  rectangular(X, 'Splitter X');
  const useY = inputDemand(entry, 'y', Y !== null);
  if (useY) rectangular(Y, 'Splitter Y');
  const useGroups = inputDemand(entry, 'groups', groups !== null);
  for (const [name, demand] of Object.entries(entry.inputs ?? {})) {
    requireValue(['y', 'groups'].includes(name) || demand !== 'required', `Splitter '${spec.method_id}' requires input ${name}, which this adapter does not supply`);
  }
  let codes;
  if (useGroups) {
    requireValue(Array.isArray(groups) && groups.length === n && groups.every(label => label !== null && label !== undefined && String(label)),
      'Splitter groups must hold one label per sample');
    const seen = new Map();
    codes = groups.map(label => { const key = String(label); if (!seen.has(key)) seen.set(key, seen.size + 1); return seen.get(key); });
  }
  const Procedure = methods.methodClass(spec.method_id);
  const procedure = new Procedure();
  procedure.params = { ...spec.params };
  requireValue(typeof procedure.split === 'function', `Methods class of '${spec.method_id}' has no split()`);
  // The generic procedure route returns every fold, in native order.
  const native = procedure.split(matrix(X), useY ? matrix(Y) : undefined, useGroups ? codes : undefined);
  requireValue(Array.isArray(native) && native.length >= 1, `Splitter '${spec.method_id}' returned no fold`);
  const counts = new Array(n).fill(0);
  const ids = (indices, label) => {
    requireValue(Array.isArray(indices) && indices.every(index => Number.isSafeInteger(Number(index)) && Number(index) >= 0 && Number(index) < n)
      && new Set(indices.map(Number)).size === indices.length, `Splitter '${spec.method_id}' returned invalid ${label} rows`);
    return indices.map(index => sampleIds[Number(index)]);
  };
  const folds = native.map((fold, i) => {
    const train = ids(fold.train, 'train'), validation = ids(fold.test, 'test');
    requireValue(validation.length >= 1 && train.length >= 1, `Splitter '${spec.method_id}' returned an empty fold side`);
    for (const index of fold.test) counts[Number(index)] += 1;
    return { fold_id: `n4m.fold.${i}`, train_sample_ids: train, validation_sample_ids: validation, metadata: {} };
  });
  const foldSet = { id: id ?? `folds:n4m:${spec.method_id}`, sample_ids: [...sampleIds], folds,
    sample_groups: sampleGroups ? { ...sampleGroups } : {} };
  if (!counts.every(count => count === 1)) foldSet.partition_mode = 'resampled';
  return { foldSet, splitter: { ...spec, methods_abi: abi } };
}

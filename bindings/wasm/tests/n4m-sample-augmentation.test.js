import assert from 'node:assert/strict';
import test from 'node:test';

import { loadPipelineDefinition, N4mRolePipeline } from '../src/index.js';
import { sampleAugmentationSteps } from '../src/n4m-sample-augmentation.js';
import { requireMethodsArtifact } from './methods-artifact.js';

// Methods builds without the single-parent augmenter roles predate this contract.
async function loadMethods(t) {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return null;
  const methods = await import(artifact.indexUrl.href);
  await methods.loadModule();
  if (typeof methods.manifest !== 'function'
      || !methods.manifest().methods.some((entry) => entry.method_id === 'augmentation.noise.gaussian_noise')) {
    t.skip('local Methods artifact has no n4m augmenter roles');
    return null;
  }
  return methods;
}

const ROWS = 8;
const COLS = 16;
const PLS = { class: 'n4m:models.pls.pls_regression', params: { n_components: 2 } };
const NOISE = 'n4m:augmentation.noise.gaussian_noise';

function spectra(axisUnit = 'nm') {
  const X = Array.from({ length: ROWS }, (_, r) => Array.from({ length: COLS },
    (_, c) => 0.4 + 0.3 * Math.exp(-((c - 6 - r / 3) ** 2) / 8) + 0.01 * r + 0.002 * c));
  return {
    sampleIds: Array.from({ length: ROWS }, (_, r) => `s${r + 1}`),
    X,
    axis: Array.from({ length: COLS }, (_, c) => 1000 + 20 * c),
    axisUnit,
    y: Array.from({ length: ROWS }, (_, r) => 1 + 0.5 * r - 0.03 * r * r),
  };
}

const flat = (rows) => Float64Array.from(rows.flat());
const bits = (values) => Array.from(values, (v) => (Object.is(v, -0) ? '-0' : String(v)));

function recipe(step, extra = {}) {
  return { sample_augmentation: [{ variation_scope: 'batch', count: 1, selection: 'all', ...step }], pipeline: [PLS], ...extra };
}

function augment(methods, methodId, params, data, rows, axis) {
  const Augmenter = methods.methodClass(methodId);
  return new Augmenter({ ...params }).augment({ data, rows, cols: COLS }, axis).data;
}

test('batch augmentation appends one Methods-generated row per training row with origin lineage', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const input = spectra();
  const before = structuredClone(input);
  const fitted = await N4mRolePipeline.fitSpectra(recipe({ class: NOISE, params: { sigma: 0.05, seed: 107 } }), input, { methods });
  try {
    assert.deepEqual(input, before, 'the caller rows are not modified');
    const view = fitted.augmentedTraining();
    assert.equal(view.rows, 2 * ROWS);
    assert.deepEqual(view.sampleIds, [...input.sampleIds, ...input.sampleIds.map((id) => `${id}::augmentation:1`)]);
    assert.deepEqual(bits(view.X.subarray(0, ROWS * COLS)), bits(flat(input.X)), 'base rows first and unchanged');
    const direct = augment(methods, 'augmentation.noise.gaussian_noise', { sigma: 0.05, seed: 107 }, flat(input.X), ROWS);
    assert.deepEqual(bits(view.X.subarray(ROWS * COLS)), bits(direct), 'one Methods call over the batch with the seed');
    assert.deepEqual(view.y, [...input.y, ...input.y], 'generated rows inherit their origin targets');
    const [lineage] = view.lineage;
    assert.deepEqual(lineage.originIds, input.sampleIds);
    assert.deepEqual(lineage.originIndices, [...Array(ROWS).keys()]);
    assert.deepEqual(lineage.seeds, Array(ROWS).fill(107));
    assert.equal(lineage.axisForwarded, false, 'an augmenter without the axis input receives none');
    assert.equal(lineage.variationScope, 'batch');

    // Held-out rows are never augmented: the prediction is the owner's fit on the training view.
    const heldout = { X: flat(input.X).map((v) => v * 1.01), rows: ROWS, cols: COLS };
    const predicted = fitted.predict(heldout);
    const owner = methods.RolePipeline.fromSteps([PLS]);
    const plain = methods.RolePipeline.fromSteps([PLS]);
    try {
      owner.fit({ data: view.X, rows: view.rows, cols: COLS }, view.y);
      assert.deepEqual(bits(predicted.data), bits(owner.predict({ data: heldout.X, rows: ROWS, cols: COLS }).data));
      plain.fit({ data: flat(input.X), rows: ROWS, cols: COLS }, input.y);
      const unaugmented = plain.predict({ data: heldout.X, rows: ROWS, cols: COLS }).data;
      assert.ok(predicted.data.some((v, i) => v !== unaugmented[i]), 'the appended rows reach the learner');
    } finally {
      owner.dispose();
      plain.dispose();
    }

    // Replay: the same recipe and rows give the same bits.
    const again = await N4mRolePipeline.fitSpectra(recipe({ class: NOISE, params: { sigma: 0.05, seed: 107 } }), spectra(), { methods });
    try {
      assert.deepEqual(bits(again.augmentedTraining().X), bits(view.X));
      assert.deepEqual(bits(again.predict(heldout).data), bits(predicted.data));
    } finally {
      again.dispose();
    }
  } finally {
    fitted.dispose();
  }
});

test('sample scope augments row i alone with seed + i, which differs from the batch draw', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const input = spectra();
  const fitted = await N4mRolePipeline.fitSpectra(recipe({ class: NOISE, params: { sigma: 0.05, seed: 40 }, variation_scope: 'sample' }),
    input, { methods });
  try {
    const view = fitted.augmentedTraining();
    const X = flat(input.X);
    const expected = new Float64Array(ROWS * COLS);
    for (let i = 0; i < ROWS; i += 1) {
      expected.set(augment(methods, 'augmentation.noise.gaussian_noise', { sigma: 0.05, seed: 40 + i },
        X.slice(i * COLS, (i + 1) * COLS), 1), i * COLS);
    }
    assert.deepEqual(bits(view.X.subarray(ROWS * COLS)), bits(expected));
    assert.deepEqual(view.lineage[0].seeds, Array.from({ length: ROWS }, (_, i) => 40 + i));
    const batch = augment(methods, 'augmentation.noise.gaussian_noise', { sigma: 0.05, seed: 40 }, X, ROWS);
    assert.notDeepEqual(bits(expected), bits(batch), 'the two scopes are different recipes');
  } finally {
    fitted.dispose();
  }
});

test('the axis reaches the augmenters whose manifest declares it, in nanometres only', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const input = spectra('nm');
  const shift = { class: 'n4m:augmentation.wavelength.wavelength_shift', params: { shift_lo: -3, shift_hi: 3, seed: 619 } };
  const fitted = await N4mRolePipeline.fitSpectra(recipe(shift), input, { methods });
  try {
    const view = fitted.augmentedTraining();
    assert.equal(view.lineage[0].axisForwarded, true);
    const direct = augment(methods, 'augmentation.wavelength.wavelength_shift', shift.params, flat(input.X), ROWS,
      Float64Array.from(input.axis));
    assert.deepEqual(bits(view.X.subarray(ROWS * COLS)), bits(direct));
    assert.deepEqual(Array.from(view.axis), input.axis);
    assert.equal(view.axisUnit, 'nm');
  } finally {
    fitted.dispose();
  }
  await assert.rejects(N4mRolePipeline.fitSpectra(recipe(shift), spectra('cm-1'), { methods }),
    /nanometres.*"cm-1".*converts no unit/);
  const curvature = { class: 'n4m:augmentation.edge_artifacts.edge_curvature', params: { seed: 1 } };
  await assert.rejects(N4mRolePipeline.fitSpectra(recipe(curvature), spectra('cm-1'), { methods }), /nanometres/);
});

test('a deterministic augmenter gives the same rows for any seed', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const rows = [];
  for (const seed of [1, 2]) {
    const fitted = await N4mRolePipeline.fitSpectra(
      recipe({ class: 'n4m:augmentation.splines.spline_smoothing', params: { seed } }), spectra(), { methods });
    try {
      rows.push(bits(fitted.augmentedTraining().X));
    } finally {
      fitted.dispose();
    }
  }
  assert.deepEqual(rows[0], rows[1]);
  assert.notDeepEqual(rows[0].slice(ROWS * COLS), rows[0].slice(0, ROWS * COLS));
});

test('every step augments the training rows, and multi-target rows are inherited whole', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const input = { ...spectra(), y: Array.from({ length: ROWS }, (_, r) => [r, 2 * r + 1]) };
  const steps = {
    sample_augmentation: [
      { class: NOISE, params: { sigma: 0.05, seed: 3 }, variation_scope: 'batch' },
      { class: 'n4m:augmentation.noise.multiplicative_noise', params: { sigma_gain: 0.02, seed: 4 }, variation_scope: 'batch' },
    ],
    pipeline: [PLS],
  };
  const fitted = await N4mRolePipeline.fitSpectra(steps, input, { methods });
  try {
    const view = fitted.augmentedTraining();
    assert.equal(view.rows, 3 * ROWS);
    assert.deepEqual(view.sampleIds.slice(2 * ROWS), input.sampleIds.map((id) => `${id}::augmentation:2`));
    const second = augment(methods, 'augmentation.noise.multiplicative_noise', { sigma_gain: 0.02, seed: 4 }, flat(input.X), ROWS);
    assert.deepEqual(bits(view.X.subarray(2 * ROWS * COLS)), bits(second), 'step 2 sees the caller rows, not step 1 rows');
    assert.deepEqual(view.y, [...input.y, ...input.y, ...input.y]);
    assert.equal(fitted.predict({ X: flat(input.X), rows: ROWS, cols: COLS }).cols, 2);
  } finally {
    fitted.dispose();
  }
});

test('sample augmentation refuses what it cannot represent', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const fit = (r, s = spectra()) => N4mRolePipeline.fitSpectra(r, s, { methods });
  const noise = (step) => recipe({ class: NOISE, params: { sigma: 0.05, seed: 1 }, ...step });
  await assert.rejects(fit(recipe({ class: NOISE, params: { sigma: 0.05 } })), /explicit seed/);
  await assert.rejects(fit(recipe({ class: NOISE, params: { sigma: 0.05, seed: -1 } })), /explicit seed/);
  await assert.rejects(fit(recipe({ class: NOISE, params: { sigma: 0.05, seed: 1.5 } })), /explicit seed/);
  await assert.rejects(fit(recipe({ class: NOISE, params: { sigma: 0.05, seed: 1, scale: 2 } })), /unknown .* parameter: scale/);
  await assert.rejects(fit(noise({ variation_scope: undefined })), /variation_scope must be "batch" or "sample"/);
  await assert.rejects(fit(noise({ variation_scope: 'fold' })), /variation_scope/);
  await assert.rejects(fit(noise({ count: 2 })), /only count = 1/);
  await assert.rejects(fit(noise({ selection: 'random' })), /only selection = "all"/);
  await assert.rejects(fit(noise({ repeat: 2 })), /does not support 'repeat'/);
  await assert.rejects(fit(recipe({ class: 'n4m:models.pls.cppls', params: {} })), /not an n4m augmenter/);
  await assert.rejects(fit(recipe({ class: 'n4m:augmentation.not.a_method', params: {} })), /unknown n4m method/);
  await assert.rejects(fit(recipe({ class: 'augmentation.noise.gaussian_noise', params: {} })), /n4m:<method id>/);
  await assert.rejects(fit({ sample_augmentation: [], pipeline: [PLS] }), /non-empty list/);
  await assert.rejects(fit({ sample_augmentation: null, pipeline: [PLS] }), /non-empty list/);
  await assert.rejects(fit(noise({ variation_scope: 'sample', params: { sigma: 0.05, seed: 2 ** 53 - 4 } })), /exceeds 2\^53 - 1/);
  await assert.rejects(fit(noise(), { ...spectra(), fitInputs: { sampleWeight: Array(ROWS).fill(1) } }), /per-row fit inputs \(sampleWeight\)/);
  const colliding = spectra();
  colliding.sampleIds[1] = 's1::augmentation:1';
  await assert.rejects(fit(noise(), colliding), /collides/);
  await assert.rejects(fit(noise(), { ...spectra(), y: spectra().y.slice(1) }), /y has 7 rows/);
  // Untyped fits have no sample IDs for generated rows; retrain goes through fit.
  await assert.rejects(N4mRolePipeline.fit(noise(), { X: flat(spectra().X), rows: ROWS, cols: COLS, y: spectra().y }, { methods }),
    /needs typed spectra/);
  const fitted = await fit(noise());
  try {
    assert.throws(() => fitted.toJSON(), /no v8 envelope/);
    assert.throws(() => JSON.stringify(fitted), /no v8 envelope/);
    await assert.rejects(fitted.retrain({ X: flat(spectra().X), rows: ROWS, cols: COLS, y: spectra().y }, { methods }), /needs typed spectra/);
  } finally {
    fitted.dispose();
  }
  const plain = await N4mRolePipeline.fitSpectra({ pipeline: [PLS] }, spectra(), { methods });
  try {
    assert.equal(plain.augmentedTraining(), undefined);
    const envelope = plain.toJSON();
    await assert.rejects(N4mRolePipeline.fromJSON({ ...envelope, recipe: { ...envelope.recipe, sample_augmentation: noise().sample_augmentation } },
      { methods }), /cannot carry a sample_augmentation/);
  } finally {
    plain.dispose();
  }
});

test('loadPipelineDefinition keeps a validated sample_augmentation from JSON and YAML', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const source = recipe({ class: NOISE, params: { sigma: 0.05, seed: 107 } });
  const fromJson = loadPipelineDefinition(JSON.stringify(source), { methods });
  const fromYaml = loadPipelineDefinition(`sample_augmentation:
  - class: ${NOISE}
    params: {sigma: 0.05, seed: 107}
    variation_scope: batch
    count: 1
    selection: all
pipeline:
  - class: n4m:models.pls.pls_regression
    params: {n_components: 2}
`, { methods });
  assert.deepEqual(fromJson, fromYaml);
  assert.deepEqual(fromJson.sample_augmentation, source.sample_augmentation);
  const fitted = await N4mRolePipeline.fitSpectra(fromYaml, spectra(), { methods });
  fitted.dispose();
  assert.throws(() => loadPipelineDefinition({ ...source, sample_augmentation: [{ class: 'n4m:augmentation.mixup.mixup',
    params: { seed: 1 }, variation_scope: 'batch' }] }, { methods }), /explicit count 1, selection "all"/);
  const mixture = recipe({ class: MIXUP, params: { alpha: 0.65, seed: 107 } });
  assert.deepEqual(loadPipelineDefinition(JSON.stringify(mixture), { methods }).sample_augmentation, mixture.sample_augmentation);
  assert.throws(() => loadPipelineDefinition(source, { methods: { methodClass: methods.methodClass } }),
    /resolve through the Methods manifest/);
});

// Supervised two-parent mixture (Mixup, LocalMixup): one owner call with y and return_lineage.
const MIXUP = 'n4m:augmentation.mixup.mixup';
const LOCAL_MIXUP = 'n4m:augmentation.mixup.local_mixup';

function ownerMixture(methods, methodId, params, X, Y, ycols = 1) {
  const Mixer = methods.methodClass(methodId);
  return new Mixer({ ...params, return_lineage: true }).augment({ data: X, rows: ROWS, cols: COLS },
    { data: Float64Array.from(Y), rows: ROWS, cols: ycols });
}

test('a supervised mixture appends the owner rows with both parents, weights and mixed targets', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const input = spectra();
  const before = structuredClone(input);
  const params = { alpha: 0.65, seed: 107 };
  const fitted = await N4mRolePipeline.fitSpectra(recipe({ class: MIXUP, params }), input, { methods });
  try {
    assert.deepEqual(input, before, 'the caller rows are not modified');
    const view = fitted.augmentedTraining();
    const owner = ownerMixture(methods, 'augmentation.mixup.mixup', params, flat(input.X), input.y);
    assert.equal(view.rows, 2 * ROWS);
    assert.deepEqual(view.sampleIds, [...input.sampleIds, ...input.sampleIds.map((id) => `${id}::augmentation:1`)]);
    assert.deepEqual(bits(view.X.subarray(0, ROWS * COLS)), bits(flat(input.X)), 'base rows first and unchanged');
    assert.deepEqual(bits(view.X.subarray(ROWS * COLS)), bits(owner.X.data), 'one owner call over the batch');
    assert.deepEqual(bits(view.y), bits([...input.y, ...owner.Y.data]), 'generated rows carry the owner mixed targets');
    const [lineage] = view.lineage;
    assert.equal(lineage.profile, 'supervised_mixture');
    assert.deepEqual(lineage.params, params, 'the recipe parameters, without the lineage flag Core sets');
    assert.deepEqual(lineage.originIds, input.sampleIds);
    assert.deepEqual(lineage.seeds, Array(ROWS).fill(107));
    assert.deepEqual(lineage.parentIndices, owner.lineage.partnerIndices.map((p, i) => [i, Number(p)]));
    assert.deepEqual(lineage.parentIds, owner.lineage.partnerIndices.map((p, i) => [input.sampleIds[i], input.sampleIds[Number(p)]]));
    assert.deepEqual(bits(lineage.primaryWeights), bits(owner.lineage.primaryWeights));
    assert.ok(lineage.parentIds.every(([a, b]) => input.sampleIds.includes(a) && input.sampleIds.includes(b)));

    // Held-out rows never reach the augmenter: the prediction is the owner's fit on the training view.
    const heldout = { X: flat(input.X).map((v) => v * 1.01), rows: ROWS, cols: COLS };
    const predicted = fitted.predict(heldout);
    const refit = methods.RolePipeline.fromSteps([PLS]);
    const plain = methods.RolePipeline.fromSteps([PLS]);
    try {
      refit.fit({ data: view.X, rows: view.rows, cols: COLS }, view.y);
      assert.deepEqual(bits(predicted.data), bits(refit.predict({ data: heldout.X, rows: ROWS, cols: COLS }).data));
      plain.fit({ data: flat(input.X), rows: ROWS, cols: COLS }, input.y);
      const unaugmented = plain.predict({ data: heldout.X, rows: ROWS, cols: COLS }).data;
      assert.ok(predicted.data.some((v, i) => v !== unaugmented[i]), 'the mixed rows reach the learner');
    } finally {
      refit.dispose();
      plain.dispose();
    }
    assert.throws(() => fitted.toJSON(), /no v8 envelope/);
  } finally {
    fitted.dispose();
  }
});

test('a same-parent draw keeps both (equal) parents, and LocalMixup and multi-target rows follow the owner', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const input = spectra();
  // The first seed whose global draw pairs some row with itself (found through the owner, not assumed).
  let seed = 0;
  while (!ownerMixture(methods, 'augmentation.mixup.mixup', { alpha: 0.65, seed }, flat(input.X), input.y)
    .lineage.partnerIndices.some((p, i) => Number(p) === i)) seed += 1;
  const fitted = await N4mRolePipeline.fitSpectra(recipe({ class: MIXUP, params: { alpha: 0.65, seed } }), input, { methods });
  try {
    const { lineage: [lineage] } = fitted.augmentedTraining();
    const self = lineage.parentIndices.findIndex(([a, b]) => a === b);
    assert.ok(self >= 0, `seed ${seed} draws a same-parent row`);
    assert.deepEqual(lineage.parentIds[self], [input.sampleIds[self], input.sampleIds[self]]);
  } finally {
    fitted.dispose();
  }

  const local = { alpha: 0.65, k_neighbors: 2, seed: 1 };
  const two = { ...input, y: input.y.map((v, r) => [v, 2 * r - 1]) };
  const mixed = await N4mRolePipeline.fitSpectra(recipe({ class: LOCAL_MIXUP, params: local }), two, { methods });
  try {
    const view = mixed.augmentedTraining();
    const owner = ownerMixture(methods, 'augmentation.mixup.local_mixup', local, flat(two.X), two.y.flat(), 2);
    assert.deepEqual(bits(view.X.subarray(ROWS * COLS)), bits(owner.X.data));
    assert.deepEqual(view.y.slice(ROWS).flat().map(String), bits(owner.Y.data), 'mixed target rows, whole');
    assert.deepEqual(view.y.slice(0, ROWS), two.y);
    assert.ok(view.lineage[0].parentIndices.every(([a, b]) => a !== b), 'LocalMixup draws a neighbour, never the row');
    assert.equal(mixed.predict({ X: flat(two.X), rows: ROWS, cols: COLS }).cols, 2);
  } finally {
    mixed.dispose();
  }
});

test('a supervised mixture refuses what this scheduler cannot prove safe', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const fit = (r, s = spectra()) => N4mRolePipeline.fitSpectra(r, s, { methods });
  const mix = (step = {}, extra = {}) => recipe({ class: MIXUP, params: { alpha: 0.4, seed: 1 }, ...step }, extra);
  const control = /explicit count 1, selection "all" and variation_scope "batch"/;
  await assert.rejects(fit(mix({ variation_scope: 'sample' })), control);
  await assert.rejects(fit(mix({ count: undefined })), control);
  await assert.rejects(fit(mix({ selection: undefined })), control);
  await assert.rejects(fit(mix({ count: 2 })), /only count = 1/);
  await assert.rejects(fit(mix({ params: { alpha: 0.4 } })), /explicit seed/);
  await assert.rejects(fit(mix({ params: { alpha: 0.4, seed: 1, return_lineage: true } })), /no 'return_lineage'/);
  await assert.rejects(fit({ sample_augmentation: [...mix().sample_augmentation, ...recipe({ class: NOISE,
    params: { sigma: 0.05, seed: 1 } }).sample_augmentation], pipeline: [PLS] }), /must be the only augmentation step/);
  await assert.rejects(fit(mix({}, { pipeline: [{ class: 'n4m:models.classification.pls_lda', params: { n_components: 2 } }] })),
    /takes class labels; mixed targets are not class labels/);
  await assert.rejects(fit(mix(), { ...spectra(), y: spectra().y.map((v) => `c${Math.round(v)}`) }), /class labels are refused/);
  await assert.rejects(fit(mix(), { ...spectra(), y: [Number.NaN, ...spectra().y.slice(1)] }), /finite numeric/);
  await assert.rejects(fit(mix(), { ...spectra(), y: spectra().y.slice(1) }), /y has 7 rows/);
  await assert.rejects(fit(mix(), { ...spectra(), fitInputs: { foldIds: Array(ROWS).fill(0) } }), /per-row fit inputs \(foldIds\)/);
  await assert.rejects(N4mRolePipeline.fit(mix(), { X: flat(spectra().X), rows: ROWS, cols: COLS, y: spectra().y }, { methods }),
    /needs typed spectra/);

  // Admission is the manifest's: an augmenter taking y without the declared mixture profile is refused.
  const entry = methods.manifest().methods.find((item) => item.method_id === 'augmentation.mixup.mixup');
  const variants = [
    { ...entry, inputs: { ...entry.inputs, axis: 'optional' } },
    { ...entry, inputs: { ...entry.inputs, y: 'optional' } },
    { ...entry, params: entry.params.filter((param) => param.name !== 'return_lineage') },
    { ...entry, params: entry.params.filter((param) => param.name !== 'seed') },
  ];
  for (const variant of variants) {
    assert.throws(() => sampleAugmentationSteps(mix(), new Map([['augmentation.mixup.mixup', variant]])),
      /does not declare the supervised two-parent mixture profile/);
  }
});

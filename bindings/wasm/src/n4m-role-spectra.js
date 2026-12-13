// Typed spectra through an n4m role recipe (N4mRolePipeline.fitSpectra and
// transformSpectra).
//
// Spectra are {sampleIds, X, axis, axisUnit}: one unique sample ID per row,
// binary64 values, one finite binary64 axis value per column and a unit
// label. Core never computes an axis. For every transformer or selector, in
// order, the output axis comes from Methods:
//
// - the fitted step info reports columnAligned (ABI 2.24, equal fitted
//   widths): output column j keeps input axis position j; or
// - the step's own fitted state publishes the fit-result entry `axis`, the
//   coordinate of each output column, in its `axis_unit` when it publishes
//   one and else in the unit of its fit axis. It must also publish the
//   `fit_axis` that the held-out axis is verified against.
//
// A step that declares the `axis` fit input in the Methods manifest is
// checked against the `fit_axis` values at the `fit_axis_columns` that its
// fitted state keeps, and against its `fit_axis_unit` when it publishes one.
// A state without `fit_axis` (a Methods build older than this contract) is
// refused. Any other step is refused by name (for example a discretizer,
// whose outputs are bin codes). Sample filters are identity at transform time.
//
// Provenance. fitSpectra keeps the fit axis and unit in memory, and the
// held-out spectra must repeat them exactly. The trained envelope does not
// store them, so a pipeline restored from N4ME states (or fitted untyped)
// labels its output only when Methods state proves both the output axis (an
// owner-published `axis`, or a `fit_axis` that covers every passed-through
// column; see spectralAxis) and the output unit (a verified `fit_axis_unit` or
// a published `axis_unit`). Otherwise transformSpectra refuses instead of
// relabelling the output with the caller's unit or unverified columns;
// untyped transform and predict are unchanged.

const AXIS = 'axis';
const AXIS_UNIT = 'axis_unit';
const FIT_AXIS = 'fit_axis';
const FIT_AXIS_COLUMNS = 'fit_axis_columns';
const FIT_AXIS_UNIT = 'fit_axis_unit';

/** Checks typed spectra and returns them as binary64 arrays (copies of the caller's values). */
export function checkSpectra(spectra) {
  if (!spectra || typeof spectra !== 'object') {
    throw new TypeError('Typed spectra are {sampleIds, X, axis, axisUnit}.');
  }
  const { sampleIds, axisUnit } = spectra;
  if (!Array.isArray(sampleIds) || sampleIds.length === 0) {
    throw new TypeError('spectra need sampleIds: one ID per row.');
  }
  const seen = new Set();
  for (const id of sampleIds) {
    if (typeof id !== 'string' || id.length === 0) {
      throw new TypeError(`sample ID ${JSON.stringify(id)} is not a non-empty string.`);
    }
    if (seen.has(id)) throw new TypeError(`sample ID ${JSON.stringify(id)} is duplicated.`);
    seen.add(id);
  }
  if (typeof axisUnit !== 'string' || axisUnit.length === 0) {
    throw new TypeError('spectra need an axisUnit label.');
  }
  const axis = binary64Vector(spectra.axis, 'axis');
  if (axis.length === 0 || !axis.every(Number.isFinite)) {
    throw new RangeError('spectra need one finite axis value per column.');
  }
  const rows = sampleIds.length;
  const cols = axis.length;
  return { sampleIds: [...sampleIds], X: binary64Matrix(spectra.X, rows, cols), rows, cols, axis, axisUnit };
}

// Binary64 only: a Float64Array, or JS numbers. Strings, booleans, BigInt, other typed arrays
// and the holes of a sparse array are refused rather than coerced (the untyped role dataset path
// is unchanged). Indexed loops visit holes, which forEach and map skip.
function binary64Vector(value, label) {
  if (value instanceof Float64Array) return Float64Array.from(value);
  if (!Array.isArray(value)) throw new TypeError(`spectra ${label} must be a Float64Array or an array of numbers.`);
  const out = new Float64Array(value.length);
  for (let i = 0; i < value.length; i += 1) {
    const item = value[i];
    if (typeof item !== 'number') throw new TypeError(`spectra ${label}[${i}] is not a number (got ${describe(value, i)}).`);
    out[i] = item;
  }
  return out;
}

export function binary64Matrix(value, rows, cols) {
  if (Array.isArray(value) && value.some(Array.isArray)) {
    if (value.length !== rows) throw new RangeError(`spectra X has ${value.length} rows for ${rows} sample IDs.`);
    const out = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r += 1) {
      const row = value[r];
      if (!Array.isArray(row)) throw new TypeError(`spectra X row ${r} is not an array of numbers (got ${describe(value, r)}).`);
      if (row.length !== cols) throw new RangeError(`spectra X row ${r} has ${row.length} values for ${cols} axis values.`);
      for (let c = 0; c < cols; c += 1) {
        const item = row[c];
        if (typeof item !== 'number') throw new TypeError(`spectra X[${r}][${c}] is not a number (got ${describe(row, c)}).`);
        out[r * cols + c] = item;
      }
    }
    return out;
  }
  const flat = binary64Vector(value, 'X');
  if (flat.length !== rows * cols) {
    throw new RangeError(`spectra X has ${flat.length} values for ${rows} sample IDs x ${cols} axis values.`);
  }
  return flat;
}

function describe(array, index) {
  if (!(index in array)) return 'a hole of a sparse array';
  const item = array[index];
  return item === null ? 'null' : typeof item;
}

/** True when the manifest entry of `methodId` declares the `axis` fit input. */
export function declaresAxisInput(manifest, methodId) {
  const requirement = manifest.get(methodId)?.inputs?.[AXIS];
  return requirement !== undefined && requirement !== 'none';
}

/** The Methods manifest entries by method id (cached per Methods module). */
const manifests = new WeakMap();
export function manifestOf(methods) {
  let entries = manifests.get(methods);
  if (entries === undefined) {
    entries = new Map(methods.manifest().methods.map((entry) => [entry.method_id, entry]));
    manifests.set(methods, entries);
  }
  return entries;
}

/** The coordinate entries of one fitted state's fit result, checked for shape. */
export function ownerCoordinates(result, label, nIn) {
  const coordinates = {};
  if (result === null || result === undefined) return coordinates;
  const row = (name) => {
    const entry = result[name];
    if (entry === undefined) return undefined;
    const data = entry?.data;
    if (entry?.rows !== 1 || !(data?.length > 0) || entry.cols !== data.length) {
      throw new Error(`${label}: the fit-result entry ${name} is not one row of values.`);
    }
    const values = Float64Array.from(data);
    if (!values.every(Number.isFinite)) throw new Error(`${label}: the fit-result entry ${name} is not finite.`);
    return values;
  };
  const unit = (name) => {
    const entry = result[name];
    if (entry === undefined) return undefined;
    if (!Array.isArray(entry) || entry.length !== 1 || typeof entry[0] !== 'string' || entry[0] === '') {
      throw new Error(`${label}: the fit-result entry ${name} is not one unit.`);
    }
    return entry[0];
  };
  coordinates.axis = row(AXIS);
  coordinates.axisUnit = unit(AXIS_UNIT);
  coordinates.fitAxisUnit = unit(FIT_AXIS_UNIT);
  const fitAxis = row(FIT_AXIS);
  if (fitAxis !== undefined) {
    const columns = Array.from(result[FIT_AXIS_COLUMNS] ?? [], Number);
    if (columns.length !== fitAxis.length || !columns.every((c) => Number.isInteger(c) && c >= 0 && c < nIn)) {
      throw new Error(`${label}: ${FIT_AXIS_COLUMNS} does not name one of the ${nIn} input columns per ${FIT_AXIS} value.`);
    }
    coordinates.fitAxis = { values: fitAxis, columns };
  }
  return coordinates;
}

/**
 * Walks the transformers and selectors of a fitted RolePipeline from the
 * input axis and unit. `owner(step, label)` returns the coordinates of the
 * step's own fitted state. Returns the output axis and unit, the provenance
 * of each step, and whether Methods state proves the output axis
 * (`axisProven`) and the output unit (`unitProven`).
 *
 * Partial fit axes. `fit_axis_columns` may name a subset of the input
 * columns: the resampler keeps only the columns inside its crop. Those
 * columns are verified exactly and the others are not checked, which keeps
 * the crop valid. A step that publishes its output `axis` states every output
 * coordinate itself, from the fit-axis columns it keeps, so its output axis
 * is proven even after a crop. A column-aligned step passes its input axis
 * through: that axis counts as proven only when `fit_axis_columns` covers
 * every input column. A unit that the state requires (`fit_axis_unit`)
 * labels the whole axis, so it is proven by a partial match as well. A
 * restored pipeline therefore never labels caller columns that Methods
 * did not verify, even if a future owner declares a unit on a subset.
 */
export function spectralAxis(steps, manifest, owner, axis, unit) {
  let axisProven = false;
  let unitProven = false;
  const axisSteps = [];
  // The terminal step's input is the transform output.
  steps.slice(0, -1).forEach((step, index) => {
    if (step.role === 'sample_filter') return;
    const label = `step ${index} (${step.methodId})`;
    if (step.nFeaturesIn !== axis.length) {
      throw new RangeError(`${label}: fitted on ${step.nFeaturesIn} columns, the axis has ${axis.length} values.`);
    }
    const declaresAxis = declaresAxisInput(manifest, step.methodId);
    const aligned = step.columnAligned === true && step.nFeaturesOut === axis.length;
    const coordinates = declaresAxis || !aligned ? owner(step, label) : undefined;
    let fitAxisCoverage = null;
    if (declaresAxis) {
      const fitAxis = coordinates.fitAxis;
      if (fitAxis === undefined) {
        throw new Error(`${label}: takes the axis fit input but its fitted state publishes no ${FIT_AXIS}, `
          + 'so the held-out axis cannot be verified (Methods build predates the spectral coordinate contract).');
      }
      if (!fitAxis.columns.every((column, i) => axis[column] === fitAxis.values[i])) {
        throw new RangeError(`${label}: the held-out axis differs from the ${FIT_AXIS} that the fitted state keeps.`);
      }
      if (coordinates.fitAxisUnit !== undefined) {
        if (coordinates.fitAxisUnit !== unit) {
          throw new RangeError(`${label}: the fitted state requires axis unit ${coordinates.fitAxisUnit}, the axis is in ${unit}.`);
        }
        unitProven = true;
      }
      fitAxisCoverage = new Set(fitAxis.columns).size === axis.length ? 'all_columns' : 'partial';
      if (fitAxisCoverage === 'all_columns') axisProven = true;
    }
    let basis = 'column_aligned';
    if (!aligned) {
      if (coordinates.axis === undefined) {
        throw new Error(`${label}: Methods neither reports column_aligned nor publishes the output ${AXIS}, `
          + 'so its output columns have no axis.');
      }
      // Without axis_unit the output is in the fit axis unit: that fit axis must be verified.
      if (fitAxisCoverage === null) {
        throw new Error(`${label}: publishes an output ${AXIS} without a ${FIT_AXIS} that the input axis was verified against.`);
      }
      if (coordinates.axis.length !== step.nFeaturesOut) {
        throw new RangeError(`${label}: the published ${AXIS} has ${coordinates.axis.length} values for ${step.nFeaturesOut} output columns.`);
      }
      axis = coordinates.axis;
      axisProven = true;
      if (coordinates.axisUnit !== undefined) {
        unit = coordinates.axisUnit;
        unitProven = true;
      }
      basis = 'owner_fit_result';
    }
    axisSteps.push({ step: index, methodId: step.methodId, basis, fitAxisVerified: fitAxisCoverage !== null, fitAxisCoverage });
  });
  return { axis, unit, axisSteps, axisProven, unitProven };
}

/** Exact binary64 equality of two axes. */
export function sameAxis(left, right) {
  return left.length === right.length && left.every((value, i) => value === right[i]);
}

//! Training-only sample augmentation of a typed spectral role recipe.
//!
//! A recipe may hold, next to its `pipeline`, one `sample_augmentation` step:
//!
//! ```json
//! {"sample_augmentation": [{"class": "n4m:augmentation.noise.gaussian_noise",
//!                           "params": {"sigma": 0.19, "seed": 107},
//!                           "count": 1, "selection": "all", "variation_scope": "batch"}],
//!  "pipeline": ["..."]}
//! ```
//!
//! [`N4mRolePipeline::fit_spectra`] then appends one generated row per
//! calibration row before the native role pipeline is fitted. Methods
//! computes every generated row (`n4m::roles::run_procedure`, output `X`);
//! Core only routes rows, sample IDs, origins, seeds and targets:
//!
//! - Admission comes from the Methods manifest: a procedure with the
//!   augmenter role whose only fit inputs are `X` and, optionally, the axis.
//!   An augmenter that takes `y` or any other input (Mixup, LocalMixup:
//!   joint X/y mixing with two parents per row) is refused.
//! - `count` must be 1 and `selection` must be `all`. `variation_scope` has
//!   no default: `batch` is one call over all calibration rows with the
//!   step seed; `sample` augments row `i` (0-based) alone with seed `+ i`.
//! - A method whose manifest has a `seed` parameter needs an explicit
//!   integer seed; Core never derives one.
//! - A method that takes the axis fit input (required or optional) receives
//!   the calibration axis, which must be declared in `nm` (the wavelength
//!   axis the Python SDK gives these augmenters). Core converts no unit.
//! - Generated row `i` gets the sample ID `<origin>::augmentation:1`, the
//!   origin's target, and comes after every calibration row. Calibration
//!   rows, their IDs and targets are unchanged. Prediction and transforms
//!   never augment.
//!
//! Limits: the lineage lives in the fitted host object
//! ([`N4mRolePipeline::sample_augmentation`]); it is not registered with
//! DAG-ML or dag-ml-data. A pipeline fitted with augmentation is refused by
//! the version 8 envelope (`to_json`), and envelopes or untyped fits whose
//! recipe holds `sample_augmentation` are refused.

use super::{native, recipe_step, resolve_n4m_role, roles, Context, RoleTarget, Spectra, Value};
use n4m::roles::{FitInput, FitInputs, InputRequirement, MethodKind, ParamType, ParamValue};
use n4m::MatrixRef;

/// Recipe key of the training-only sample augmentation step.
pub const SAMPLE_AUGMENTATION_KEY: &str = "sample_augmentation";
const STEP_KEYS: &[&str] = &["class", "params", "count", "selection", "variation_scope"];
const SEED: &str = "seed";
const AXIS_UNIT: &str = "nm";
/// Fit inputs that a single-parent augmenter must not take (all but `X` and the axis).
const OTHER_INPUTS: &[(FitInput, &str)] = &[
    (FitInput::Y, "y"),
    (FitInput::Labels, "labels"),
    (FitInput::SampleWeight, "sample_weight"),
    (FitInput::Groups, "groups"),
    (FitInput::FeatureGroups, "feature_groups"),
    (FitInput::Blocks, "blocks"),
    (FitInput::TargetDomain, "target_domain"),
    (FitInput::FoldIds, "fold_ids"),
];

/// How the seed of a sample augmentation step varies over the rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariationScope {
    /// One augmenter call over all calibration rows, with the step seed.
    Batch,
    /// One call per calibration row `i` (0-based), with the step seed `+ i`.
    Sample,
}

impl VariationScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Batch => "batch",
            Self::Sample => "sample",
        }
    }
}

/// One generated calibration row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedSample {
    pub sample_id: String,
    pub origin_id: String,
    /// Row of the origin among the calibration rows (0-based).
    pub origin_index: usize,
    /// Seed of the augmenter call that produced the row (`None` when the
    /// method has no seed parameter).
    pub seed: Option<i64>,
}

/// What a sample augmentation step appended to the calibration rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleAugmentation {
    pub method_id: String,
    pub variation_scope: VariationScope,
    /// The augmenter received the calibration axis.
    pub axis_input: bool,
    /// One entry per generated row, in row order (after the calibration rows).
    pub generated: Vec<GeneratedSample>,
    /// Row-major generated rows, `generated.len()` x the spectra width.
    pub values: Vec<f64>,
    /// Targets of the generated rows, each its origin's target.
    pub target: RoleTarget,
}

/// The calibration rows the role pipeline is fitted on.
pub(super) struct AugmentedTraining {
    pub values: Vec<f64>,
    pub rows: usize,
    pub target: RoleTarget,
    pub record: SampleAugmentation,
}

/// Whether `recipe` declares a sample augmentation step.
pub(super) fn declared(recipe: &Value) -> bool {
    recipe.get(SAMPLE_AUGMENTATION_KEY).is_some()
}

/// Refusal for entries that cannot carry the lineage of generated rows.
pub(super) fn refuse_declared(recipe: &Value, entry: &str) -> Result<(), String> {
    if declared(recipe) {
        return Err(format!(
            "{entry} does not run '{SAMPLE_AUGMENTATION_KEY}': generated rows need sample IDs \
             and an axis; fit typed spectra with N4mRolePipeline::fit_spectra"
        ));
    }
    Ok(())
}

/// The single step of `recipe["sample_augmentation"]`, validated against
/// the Methods manifest.
struct Step {
    method_id: String,
    params: n4m::roles::Params,
    seed: Option<i64>,
    scope: VariationScope,
    takes_axis: bool,
}

fn step(ctx: &Context, recipe: &Value) -> Result<Option<Step>, String> {
    let Some(steps) = recipe.get(SAMPLE_AUGMENTATION_KEY) else {
        return Ok(None);
    };
    let token = match steps.as_array().map(Vec::as_slice) {
        Some([token]) => token,
        _ => {
            return Err(format!(
                "'{SAMPLE_AUGMENTATION_KEY}' must be a list of exactly one step"
            ))
        }
    };
    let map = token
        .as_object()
        .ok_or_else(|| format!("a sample augmentation step must be a mapping: {token}"))?;
    if let Some(key) = map.keys().find(|key| !STEP_KEYS.contains(&key.as_str())) {
        return Err(format!("sample augmentation step: unknown key '{key}'"));
    }
    let class_name = map
        .get("class")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("a sample augmentation step needs a string 'class': {token}"))?;
    let info = resolve_n4m_role(class_name)?;
    let method_id = info.method_id.clone();
    if info.kind != MethodKind::Procedure || info.roles & roles::ROLE_AUGMENTER == 0 {
        return Err(format!("{method_id} is not an n4m augmenter"));
    }
    if let Some((_, name)) = OTHER_INPUTS
        .iter()
        .find(|(input, _)| info.input(*input) != InputRequirement::None)
    {
        return Err(format!(
            "{method_id} takes the '{name}' fit input: only single-parent augmenters (X and an \
             optional axis) append rows; joint X/y augmentation such as Mixup needs a \
             multiple-parent lineage that this route does not have"
        ));
    }
    let (_, params) = recipe_step(ctx, token)?;
    if map.get("count").and_then(Value::as_u64) != Some(1) {
        return Err(format!(
            "{method_id}: sample augmentation supports count 1 only"
        ));
    }
    if map.get("selection").and_then(Value::as_str) != Some("all") {
        return Err(format!(
            "{method_id}: sample augmentation supports selection 'all' only"
        ));
    }
    let scope = match map.get("variation_scope").and_then(Value::as_str) {
        Some("batch") => VariationScope::Batch,
        Some("sample") => VariationScope::Sample,
        _ => {
            return Err(format!(
                "{method_id}: variation_scope must be 'batch' or 'sample' (no default)"
            ))
        }
    };
    let seeded = info
        .params
        .iter()
        .any(|param| param.name == SEED && param.param_type == ParamType::Int);
    let seed = if seeded {
        let value = map
            .get("params")
            .and_then(|params| params.get(SEED))
            .and_then(Value::as_i64)
            .ok_or_else(|| format!("{method_id}: an explicit integer '{SEED}' is required"))?;
        Some(value)
    } else {
        None
    };
    Ok(Some(Step {
        method_id,
        params,
        seed,
        scope,
        takes_axis: info.input(FitInput::Axis) != InputRequirement::None,
    }))
}

/// Target rows of the calibration rows followed by their generated rows.
fn inherit(target: &RoleTarget, rows: usize, origins: &[usize]) -> Result<RoleTarget, String> {
    let mismatch = || format!("the target must have one row per calibration row ({rows})");
    Ok(match target {
        RoleTarget::Values { data, cols } => {
            if *cols == 0 || data.len() != rows * cols {
                return Err(mismatch());
            }
            let mut out = data.clone();
            for &origin in origins {
                out.extend_from_slice(&data[origin * cols..(origin + 1) * cols]);
            }
            RoleTarget::Values {
                data: out,
                cols: *cols,
            }
        }
        RoleTarget::Labels(labels) => {
            if labels.len() != rows {
                return Err(mismatch());
            }
            let mut out = labels.clone();
            out.extend(origins.iter().map(|&origin| labels[origin].clone()));
            RoleTarget::Labels(out)
        }
        RoleTarget::ClassIds(ids) => {
            if ids.len() != rows {
                return Err(mismatch());
            }
            let mut out = ids.clone();
            out.extend(origins.iter().map(|&origin| ids[origin]));
            RoleTarget::ClassIds(out)
        }
    })
}

/// Run the augmenter of `recipe` (if any) on the calibration `spectra`.
pub(super) fn augment(
    ctx: &Context,
    recipe: &Value,
    spectra: &Spectra,
    target: &RoleTarget,
) -> Result<Option<AugmentedTraining>, String> {
    let Some(mut step) = step(ctx, recipe)? else {
        return Ok(None);
    };
    let (rows, cols) = (spectra.rows(), spectra.cols());
    let label = &step.method_id;
    if step.takes_axis && spectra.axis_unit != AXIS_UNIT {
        return Err(format!(
            "{label} takes the wavelength axis in {AXIS_UNIT}; the spectra are on '{}' and Core \
             converts no unit",
            spectra.axis_unit
        ));
    }
    let axis = step.takes_axis.then_some(spectra.axis.as_slice());
    let mut call = |values: &[f64], n: usize, seed: Option<i64>| -> Result<Vec<f64>, String> {
        if let Some(seed) = seed {
            step.params
                .set(SEED, &ParamValue::Int(seed))
                .map_err(native)?;
        }
        let x = MatrixRef::row_major(values, n, cols).map_err(native)?;
        let inputs = match axis {
            Some(axis) => FitInputs::new(x).axis(axis),
            None => FitInputs::new(x),
        };
        let result = roles::run_procedure(ctx, &step.method_id, Some(&step.params), &inputs)
            .map_err(native)?;
        let out = result.double_matrix("X").map_err(native)?;
        if out.rows != n || out.cols != cols {
            return Err(format!(
                "{label}: the augmenter returned {} x {} rows for {n} x {cols}",
                out.rows, out.cols
            ));
        }
        Ok(out.data)
    };
    let mut generated_values = Vec::with_capacity(rows * cols);
    let mut seeds = Vec::with_capacity(rows);
    match step.scope {
        VariationScope::Batch => {
            generated_values = call(&spectra.values, rows, step.seed)?;
            seeds.resize(rows, step.seed);
        }
        VariationScope::Sample => {
            for row in 0..rows {
                let seed = match step.seed {
                    Some(seed) => Some(
                        i64::try_from(row)
                            .ok()
                            .and_then(|offset| seed.checked_add(offset))
                            .ok_or_else(|| format!("{label}: the per-row seed overflows"))?,
                    ),
                    None => None,
                };
                let values = &spectra.values[row * cols..(row + 1) * cols];
                generated_values.extend(call(values, 1, seed)?);
                seeds.push(seed);
            }
        }
    }
    let generated: Vec<GeneratedSample> = spectra
        .sample_ids
        .iter()
        .zip(seeds)
        .enumerate()
        .map(|(origin_index, (origin, seed))| GeneratedSample {
            sample_id: format!("{origin}::augmentation:1"),
            origin_id: origin.clone(),
            origin_index,
            seed,
        })
        .collect();
    if let Some(clash) = generated
        .iter()
        .find(|row| spectra.sample_ids.contains(&row.sample_id))
    {
        return Err(format!(
            "generated sample ID '{}' already names a calibration row",
            clash.sample_id
        ));
    }
    let origins: Vec<usize> = generated.iter().map(|row| row.origin_index).collect();
    let target = inherit(target, rows, &origins)?;
    let generated_target = match &target {
        RoleTarget::Values { data, cols } => RoleTarget::Values {
            data: data[rows * cols..].to_vec(),
            cols: *cols,
        },
        RoleTarget::Labels(labels) => RoleTarget::Labels(labels[rows..].to_vec()),
        RoleTarget::ClassIds(ids) => RoleTarget::ClassIds(ids[rows..].to_vec()),
    };
    let mut values = Vec::with_capacity(2 * rows * cols);
    values.extend_from_slice(&spectra.values);
    values.extend_from_slice(&generated_values);
    Ok(Some(AugmentedTraining {
        values,
        rows: 2 * rows,
        target,
        record: SampleAugmentation {
            method_id: step.method_id.clone(),
            variation_scope: step.scope,
            axis_input: axis.is_some(),
            generated,
            values: generated_values,
            target: generated_target,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::super::tests::configured;
    use super::super::{N4mRolePipeline, RolePredictions, N4M_TRAINED_PIPELINE_SCHEMA};
    use super::*;
    use n4m::roles::Params;
    use serde_json::json;

    const ROWS: usize = 6;
    const COLS: usize = 8;
    const GAUSSIAN: &str = "augmentation.noise.gaussian_noise";

    fn spectra(unit: &str) -> Spectra {
        Spectra {
            sample_ids: (0..ROWS).map(|row| format!("cal-{row}")).collect(),
            values: (0..ROWS * COLS)
                .map(|k| 1.0 + (k as f64 * 0.37).sin())
                .collect(),
            axis: (0..COLS).map(|col| 1000.0 + 10.0 * col as f64).collect(),
            axis_unit: unit.into(),
        }
    }

    fn target() -> RoleTarget {
        RoleTarget::Values {
            data: (0..ROWS).map(|row| row as f64 * 1.5 - 2.0).collect(),
            cols: 1,
        }
    }

    fn terminal() -> Value {
        json!([{"class": "n4m:models.regularized.ridge",
                "params": {"alpha": 0.125, "center_x": true, "center_y": true, "scale_x": false}}])
    }

    fn recipe(step: Value) -> Value {
        json!({"sample_augmentation": [step], "pipeline": terminal()})
    }

    fn gaussian(scope: &str) -> Value {
        json!({"class": format!("n4m:{GAUSSIAN}"), "params": {"sigma": 0.19, "seed": 107},
               "count": 1, "selection": "all", "variation_scope": scope})
    }

    /// The Methods owner call on `x`, for comparison.
    fn owner(x: &[f64], rows: usize, seed: i64) -> Vec<f64> {
        let ctx = Context::new().unwrap();
        let mut params = Params::new(&ctx, GAUSSIAN).unwrap();
        params.set("sigma", &ParamValue::Double(0.19)).unwrap();
        params.set(SEED, &ParamValue::Int(seed)).unwrap();
        let x = MatrixRef::row_major(x, rows, COLS).unwrap();
        roles::run_procedure(&ctx, GAUSSIAN, Some(&params), &FitInputs::new(x))
            .unwrap()
            .double_matrix("X")
            .unwrap()
            .data
    }

    fn values(predictions: RolePredictions) -> Vec<f64> {
        match predictions {
            RolePredictions::Values { data, .. } => data,
            other => panic!("expected values, got {other:?}"),
        }
    }

    fn refusal(recipe: &Value, spectra: &Spectra) -> String {
        N4mRolePipeline::fit_spectra(recipe, spectra, &target(), None)
            .err()
            .expect("the recipe must be refused")
    }

    #[test]
    fn batch_scope_appends_owner_rows_with_lineage_and_fits_them() {
        if !configured() {
            return;
        }
        let calibration = spectra("cm-1");
        let fitted =
            N4mRolePipeline::fit_spectra(&recipe(gaussian("batch")), &calibration, &target(), None)
                .unwrap();
        let record = fitted.sample_augmentation().unwrap();
        assert_eq!(record.variation_scope, VariationScope::Batch);
        assert!(!record.axis_input);
        assert_eq!(record.values, owner(&calibration.values, ROWS, 107));
        assert_eq!(record.target, target());
        assert_ne!(record.values, calibration.values);
        for (row, generated) in record.generated.iter().enumerate() {
            assert_eq!(generated.sample_id, format!("cal-{row}::augmentation:1"));
            assert_eq!(generated.origin_id, format!("cal-{row}"));
            assert_eq!(generated.origin_index, row);
            assert_eq!(generated.seed, Some(107));
        }

        // The terminal step was fitted on the calibration rows followed by the
        // generated rows and their inherited targets, nothing else.
        let RoleTarget::Values { data: y, .. } = target() else {
            unreachable!()
        };
        let plain = json!({"pipeline": terminal()});
        let held_out = &calibration.values[..2 * COLS];
        let mut rows = calibration.values.clone();
        rows.extend_from_slice(&record.values);
        let both = RoleTarget::Values {
            data: [y.clone(), y.clone()].concat(),
            cols: 1,
        };
        let expected =
            N4mRolePipeline::fit_recipe(&plain, &rows, 2 * ROWS, COLS, None, &both).unwrap();
        let unaugmented = N4mRolePipeline::fit_recipe(
            &plain,
            &calibration.values,
            ROWS,
            COLS,
            None,
            &RoleTarget::Values { data: y, cols: 1 },
        )
        .unwrap();
        let actual = values(fitted.predict(held_out, 2, None).unwrap());
        assert_eq!(actual, values(expected.predict(held_out, 2, None).unwrap()));
        assert_ne!(
            actual,
            values(unaugmented.predict(held_out, 2, None).unwrap())
        );
        assert!(fitted
            .to_json(false)
            .unwrap_err()
            .contains("has no version 8 envelope"));
    }

    #[test]
    fn sample_scope_augments_each_row_with_its_own_seed() {
        if !configured() {
            return;
        }
        let calibration = spectra("cm-1");
        let fitted = N4mRolePipeline::fit_spectra(
            &recipe(gaussian("sample")),
            &calibration,
            &target(),
            None,
        )
        .unwrap();
        let record = fitted.sample_augmentation().unwrap();
        for row in 0..ROWS {
            let source = &calibration.values[row * COLS..(row + 1) * COLS];
            assert_eq!(
                record.values[row * COLS..(row + 1) * COLS],
                owner(source, 1, 107 + row as i64)
            );
            assert_eq!(record.generated[row].seed, Some(107 + row as i64));
        }
    }

    #[test]
    fn refuses_what_the_profile_does_not_cover() {
        if !configured() {
            return;
        }
        let cm = spectra("cm-1");
        let with = |key: &str, value: Value| {
            let mut step = gaussian("batch");
            step[key] = value;
            recipe(step)
        };
        for (recipe, message) in [
            (with("count", json!(2)), "count 1 only"),
            (with("selection", json!("random")), "selection 'all' only"),
            (with("variation_scope", Value::Null), "no default"),
            (with("random_state", json!(3)), "unknown key 'random_state'"),
            (
                with("params", json!({"sigma": 0.19})),
                "explicit integer 'seed'",
            ),
            (
                with("class", json!("n4m:models.regularized.ridge")),
                "is not an n4m augmenter",
            ),
            (
                with("class", json!("n4m:augmentation.mixup.mixup")),
                "takes the 'y' fit input",
            ),
            (
                json!({"sample_augmentation": [{
                           "class": "n4m:augmentation.scattering.particle_size",
                           "params": {"seed": 107}, "count": 1, "selection": "all",
                           "variation_scope": "batch"}],
                       "pipeline": terminal()}),
                "converts no unit",
            ),
            (
                json!({"sample_augmentation": [gaussian("batch"), gaussian("batch")],
                       "pipeline": terminal()}),
                "exactly one step",
            ),
        ] {
            let error = refusal(&recipe, &cm);
            assert!(error.contains(message), "expected '{message}' in '{error}'");
        }
        let augmenting = recipe(gaussian("batch"));
        let error =
            N4mRolePipeline::fit_recipe(&augmenting, &cm.values, ROWS, COLS, None, &target())
                .err()
                .unwrap();
        assert!(error.contains("fit_spectra"), "{error}");
        let envelope = json!({"schema": N4M_TRAINED_PIPELINE_SCHEMA, "recipe": augmenting,
                              "n_features": COLS, "states": []});
        let error = N4mRolePipeline::from_json(&envelope.to_string())
            .err()
            .unwrap();
        assert!(error.contains(SAMPLE_AUGMENTATION_KEY), "{error}");
    }
}

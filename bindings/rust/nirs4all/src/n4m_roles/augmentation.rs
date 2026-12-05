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
//! computes every generated row (`n4m::roles::run_procedure`); Core only
//! routes rows, sample IDs, parents, seeds and targets. The Methods manifest
//! selects one of two profiles ([`AugmentationProfile`]):
//!
//! - **Single parent**: a procedure with the augmenter role whose only fit
//!   inputs are `X` and, optionally, the axis. `variation_scope` has no
//!   default: `batch` is one call over all calibration rows with the step
//!   seed; `sample` augments row `i` (0-based) alone with seed `+ i`. A method
//!   that takes the axis fit input (required or optional) receives the
//!   calibration axis, which must be declared in `nm` (the wavelength axis the
//!   Python SDK gives these augmenters); Core converts no unit. Generated row
//!   `i` inherits its origin's target.
//! - **Supervised two-parent mixture**: an augmenter whose only fit inputs
//!   are `X` and a required `y`, with `seed` and `return_lineage` parameters
//!   (Mixup, LocalMixup). One call with the calibration rows, their targets
//!   and `return_lineage` mixes the whole batch (`variation_scope` must be
//!   `batch`). Generated row `i` has calibration row `i` as origin (primary
//!   parent), the partner row the owner drew (possibly row `i` itself), the
//!   owner's primary weight (the partner has `1 - weight`) and the owner's
//!   mixed target; a row is kept only with both parents. The target must be
//!   finite [`RoleTarget::Values`] and no recipe step may take class labels
//!   (mixed targets are not class labels). The recipe gives no
//!   `return_lineage`: Core sets it.
//!
//! In both profiles `count` must be 1 and `selection` must be `all`; a method
//! whose manifest has a `seed` parameter needs an explicit integer seed (Core
//! never derives one). Generated row `i` gets the sample ID
//! `<origin>::augmentation:1` and comes after every calibration row.
//! Calibration rows, their IDs and targets are unchanged. Prediction and
//! transforms never augment. Other augmenters taking `y` are refused.
//!
//! Limits: the lineage lives in the fitted host object
//! ([`N4mRolePipeline::sample_augmentation`]); it is not registered with
//! DAG-ML or dag-ml-data, and this route has no fold or cross-validation
//! scheduling. A pipeline fitted with augmentation is refused by the version
//! 8 envelope (`to_json`), and envelopes or untyped fits whose recipe holds
//! `sample_augmentation` are refused.

use super::{native, recipe_step, resolve_n4m_role, roles, Context, RoleTarget, Spectra, Value};
use n4m::roles::{FitInput, FitInputs, InputRequirement, MethodKind, ParamType, ParamValue};
use n4m::MatrixRef;

/// Recipe key of the training-only sample augmentation step.
pub const SAMPLE_AUGMENTATION_KEY: &str = "sample_augmentation";
const STEP_KEYS: &[&str] = &["class", "params", "count", "selection", "variation_scope"];
const SEED: &str = "seed";
const RETURN_LINEAGE: &str = "return_lineage";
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

/// The augmentation profile the Methods manifest declares for a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AugmentationProfile {
    /// One origin per generated row, which inherits the origin's target.
    SingleParent,
    /// Two parents per generated row, with the owner's primary weight and
    /// mixed target (Mixup, LocalMixup).
    SupervisedMixture,
}

impl AugmentationProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SingleParent => "single_parent",
            Self::SupervisedMixture => "supervised_mixture",
        }
    }
}

/// The second parent of a supervised mixture row.
#[derive(Debug, Clone, PartialEq)]
pub struct MixturePartner {
    pub partner_id: String,
    /// Row of the partner among the calibration rows (0-based); it may be
    /// the origin's own row.
    pub partner_index: usize,
    /// The owner's weight of the origin (primary parent); the partner has
    /// `1 - primary_weight`.
    pub primary_weight: f64,
}

/// One generated calibration row.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedSample {
    pub sample_id: String,
    /// The origin (for a mixture, the primary parent).
    pub origin_id: String,
    /// Row of the origin among the calibration rows (0-based).
    pub origin_index: usize,
    /// Seed of the augmenter call that produced the row (`None` when the
    /// method has no seed parameter).
    pub seed: Option<i64>,
    /// The second parent ([`AugmentationProfile::SupervisedMixture`] only).
    pub mixture: Option<MixturePartner>,
}

impl GeneratedSample {
    /// The parent sample IDs: the origin, then the mixture partner if any.
    pub fn parent_ids(&self) -> Vec<&str> {
        let mut ids = vec![self.origin_id.as_str()];
        ids.extend(self.mixture.as_ref().map(|m| m.partner_id.as_str()));
        ids
    }
}

/// What a sample augmentation step appended to the calibration rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleAugmentation {
    pub method_id: String,
    pub profile: AugmentationProfile,
    pub variation_scope: VariationScope,
    /// The augmenter received the calibration axis.
    pub axis_input: bool,
    /// One entry per generated row, in row order (after the calibration rows).
    pub generated: Vec<GeneratedSample>,
    /// Row-major generated rows, `generated.len()` x the spectra width.
    pub values: Vec<f64>,
    /// Targets of the generated rows: each its origin's target, or for a
    /// mixture the owner's mixed target.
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
    profile: AugmentationProfile,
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
    let profile = profile(&info)?;
    if profile == AugmentationProfile::SupervisedMixture
        && map
            .get("params")
            .and_then(Value::as_object)
            .is_some_and(|params| params.contains_key(RETURN_LINEAGE))
    {
        return Err(format!(
            "{method_id}: the recipe gives no '{RETURN_LINEAGE}'; Core always requests the lineage"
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
    if profile == AugmentationProfile::SupervisedMixture && scope != VariationScope::Batch {
        return Err(format!(
            "{method_id}: a supervised mixture needs variation_scope 'batch' (one draw mixes \
             the whole calibration batch)"
        ));
    }
    let seeded = has_param(&info, SEED, ParamType::Int);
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
        profile,
        params,
        seed,
        scope,
        takes_axis: info.input(FitInput::Axis) != InputRequirement::None,
    }))
}

fn has_param(info: &n4m::roles::MethodInfo, name: &str, param_type: ParamType) -> bool {
    info.params
        .iter()
        .any(|param| param.name == name && param.param_type == param_type)
}

/// The profile the manifest declares for an augmenter, or a refusal.
fn profile(info: &n4m::roles::MethodInfo) -> Result<AugmentationProfile, String> {
    let method_id = &info.method_id;
    let other = |skip_y: bool| {
        OTHER_INPUTS
            .iter()
            .filter(|(input, _)| !(skip_y && *input == FitInput::Y))
            .find(|(input, _)| info.input(*input) != InputRequirement::None)
            .map(|(_, name)| *name)
    };
    if info.input(FitInput::Y) == InputRequirement::None {
        return match other(false) {
            None => Ok(AugmentationProfile::SingleParent),
            Some(name) => Err(format!(
                "{method_id} takes the '{name}' fit input: only single-parent augmenters (X \
                 and an optional axis) and supervised two-parent mixtures append rows"
            )),
        };
    }
    if info.input(FitInput::Y) == InputRequirement::Required
        && other(true).is_none()
        && info.input(FitInput::Axis) == InputRequirement::None
        && has_param(info, SEED, ParamType::Int)
        && has_param(info, RETURN_LINEAGE, ParamType::Bool)
    {
        return Ok(AugmentationProfile::SupervisedMixture);
    }
    Err(format!(
        "{method_id} takes the 'y' fit input but its manifest does not declare the supervised \
         two-parent mixture profile (fit inputs X and y only, '{SEED}' and '{RETURN_LINEAGE}' \
         parameters); this route has no lineage for it"
    ))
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
    if step.profile == AugmentationProfile::SupervisedMixture {
        return mix(ctx, recipe, step, spectra, target).map(Some);
    }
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
            mixture: None,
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
            profile: AugmentationProfile::SingleParent,
            variation_scope: step.scope,
            axis_input: axis.is_some(),
            generated,
            values: generated_values,
            target: generated_target,
        },
    }))
}

/// The supervised two-parent mixture: one Methods call with the calibration
/// rows, their targets and `return_lineage`. The owner returns the mixed rows
/// (`X`), the mixed targets (`Y`), the partner row of each generated row
/// (`partner_indices`) and the weight of its origin (`primary_weights`).
fn mix(
    ctx: &Context,
    recipe: &Value,
    mut step: Step,
    spectra: &Spectra,
    target: &RoleTarget,
) -> Result<AugmentedTraining, String> {
    let (rows, cols) = (spectra.rows(), spectra.cols());
    let label = step.method_id.clone();
    for token in recipe
        .get("pipeline")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let (method_id, _) = recipe_step(ctx, token)?;
        let info = roles::method_info(&method_id).map_err(native)?;
        if info.input(FitInput::Labels) != InputRequirement::None {
            return Err(format!(
                "{label} mixes numeric targets, but {method_id} takes class labels; mixed \
                 targets are not class labels"
            ));
        }
    }
    let (y, y_cols) = match target {
        RoleTarget::Values { data, cols: y_cols }
            if *y_cols > 0 && data.len() == rows * y_cols && data.iter().all(|v| v.is_finite()) =>
        {
            (data, *y_cols)
        }
        RoleTarget::Values { .. } => {
            return Err(format!(
                "{label} mixes finite numeric targets: the target must have one finite row per \
                 calibration row ({rows})"
            ))
        }
        _ => {
            return Err(format!(
                "{label} mixes numeric regression targets; class labels and ids are refused"
            ))
        }
    };
    let seed = step
        .seed
        .ok_or_else(|| format!("{label}: an explicit integer '{SEED}' is required"))?;
    step.params
        .set(SEED, &ParamValue::Int(seed))
        .map_err(native)?;
    step.params
        .set(RETURN_LINEAGE, &ParamValue::Bool(true))
        .map_err(native)?;
    let x = MatrixRef::row_major(&spectra.values, rows, cols).map_err(native)?;
    let y_matrix = MatrixRef::row_major(y, rows, y_cols).map_err(native)?;
    let result = roles::run_procedure(
        ctx,
        &step.method_id,
        Some(&step.params),
        &FitInputs::new(x).y(y_matrix),
    )
    .map_err(native)?;
    let mixed = result.double_matrix("X").map_err(native)?;
    let mixed_y = result.double_matrix("Y").map_err(native)?;
    let partners = result.int64_vector("partner_indices").map_err(native)?;
    let weights = result.double_matrix("primary_weights").map_err(native)?;
    if mixed.rows != rows
        || mixed.cols != cols
        || mixed_y.rows != rows
        || mixed_y.cols != y_cols
        || partners.len() != rows
        || weights.data.len() != rows
    {
        return Err(format!(
            "{label} did not return mixed rows, mixed targets, partners and weights for its \
             {rows} calibration rows"
        ));
    }
    if mixed
        .data
        .iter()
        .chain(&mixed_y.data)
        .chain(&weights.data)
        .any(|v| !v.is_finite())
    {
        return Err(format!("{label} returned a non-finite value"));
    }
    let mut generated = Vec::with_capacity(rows);
    for (row, (&partner, &weight)) in partners.iter().zip(&weights.data).enumerate() {
        let partner_index = usize::try_from(partner)
            .ok()
            .filter(|&index| index < rows)
            .ok_or_else(|| {
                format!("{label} returned a partner outside the {rows} calibration rows")
            })?;
        let origin = &spectra.sample_ids[row];
        generated.push(GeneratedSample {
            sample_id: format!("{origin}::augmentation:1"),
            origin_id: origin.clone(),
            origin_index: row,
            seed: Some(seed),
            mixture: Some(MixturePartner {
                partner_id: spectra.sample_ids[partner_index].clone(),
                partner_index,
                primary_weight: weight,
            }),
        });
    }
    if let Some(clash) = generated
        .iter()
        .find(|row| spectra.sample_ids.contains(&row.sample_id))
    {
        return Err(format!(
            "generated sample ID '{}' already names a calibration row",
            clash.sample_id
        ));
    }
    let mut values = Vec::with_capacity(2 * rows * cols);
    values.extend_from_slice(&spectra.values);
    values.extend_from_slice(&mixed.data);
    let mut targets = y.clone();
    targets.extend_from_slice(&mixed_y.data);
    Ok(AugmentedTraining {
        values,
        rows: 2 * rows,
        target: RoleTarget::Values {
            data: targets,
            cols: y_cols,
        },
        record: SampleAugmentation {
            method_id: step.method_id,
            profile: AugmentationProfile::SupervisedMixture,
            variation_scope: VariationScope::Batch,
            axis_input: false,
            generated,
            values: mixed.data,
            target: RoleTarget::Values {
                data: mixed_y.data,
                cols: y_cols,
            },
        },
    })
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

    // Supervised two-parent mixture (Mixup, LocalMixup).
    const MIXUP: &str = "augmentation.mixup.mixup";
    const LOCAL_MIXUP: &str = "augmentation.mixup.local_mixup";

    fn mixture(class: &str, params: Value) -> Value {
        recipe(json!({"class": format!("n4m:{class}"), "params": params,
                      "count": 1, "selection": "all", "variation_scope": "batch"}))
    }

    struct Owner {
        x: Vec<f64>,
        y: Vec<f64>,
        partners: Vec<i64>,
        weights: Vec<f64>,
    }

    /// The Methods owner call with `y` and `return_lineage`, for comparison.
    fn owner_mixture(
        method: &str,
        params: &[(&str, ParamValue)],
        y: &[f64],
        y_cols: usize,
    ) -> Owner {
        let ctx = Context::new().unwrap();
        let mut p = Params::new(&ctx, method).unwrap();
        for (name, value) in params {
            p.set(name, value).unwrap();
        }
        p.set(RETURN_LINEAGE, &ParamValue::Bool(true)).unwrap();
        let calibration = spectra("cm-1");
        let x = MatrixRef::row_major(&calibration.values, ROWS, COLS).unwrap();
        let ym = MatrixRef::row_major(y, ROWS, y_cols).unwrap();
        let result =
            roles::run_procedure(&ctx, method, Some(&p), &FitInputs::new(x).y(ym)).unwrap();
        Owner {
            x: result.double_matrix("X").unwrap().data,
            y: result.double_matrix("Y").unwrap().data,
            partners: result.int64_vector("partner_indices").unwrap(),
            weights: result.double_matrix("primary_weights").unwrap().data,
        }
    }

    fn mixup_params(seed: i64) -> [(&'static str, ParamValue); 2] {
        [
            ("alpha", ParamValue::Double(0.65)),
            (SEED, ParamValue::Int(seed)),
        ]
    }

    #[test]
    fn supervised_mixture_appends_owner_rows_with_both_parents_and_mixed_targets() {
        if !configured() {
            return;
        }
        let calibration = spectra("cm-1");
        let RoleTarget::Values { data: y, .. } = target() else {
            unreachable!()
        };
        let fitted = N4mRolePipeline::fit_spectra(
            &mixture(MIXUP, json!({"alpha": 0.65, "seed": 107})),
            &calibration,
            &target(),
            None,
        )
        .unwrap();
        let record = fitted.sample_augmentation().unwrap();
        let owner = owner_mixture(MIXUP, &mixup_params(107), &y, 1);
        assert_eq!(record.profile, AugmentationProfile::SupervisedMixture);
        assert_eq!(record.variation_scope, VariationScope::Batch);
        assert_eq!(record.values, owner.x);
        assert_eq!(
            record.target,
            RoleTarget::Values {
                data: owner.y.clone(),
                cols: 1
            }
        );
        for (row, generated) in record.generated.iter().enumerate() {
            let partner = usize::try_from(owner.partners[row]).unwrap();
            let mixture = generated.mixture.as_ref().unwrap();
            assert_eq!(generated.sample_id, format!("cal-{row}::augmentation:1"));
            assert_eq!(generated.origin_index, row);
            assert_eq!(generated.seed, Some(107));
            assert_eq!(mixture.partner_index, partner);
            assert_eq!(mixture.partner_id, format!("cal-{partner}"));
            assert_eq!(
                mixture.primary_weight.to_bits(),
                owner.weights[row].to_bits()
            );
            assert_eq!(
                generated.parent_ids(),
                vec![format!("cal-{row}"), format!("cal-{partner}")]
            );
        }

        // Held-out rows never reach the augmenter: the terminal step was fitted
        // on the calibration rows then the mixed rows and mixed targets.
        let plain = json!({"pipeline": terminal()});
        let held_out = &calibration.values[..2 * COLS];
        let mut rows = calibration.values.clone();
        rows.extend_from_slice(&owner.x);
        let both = RoleTarget::Values {
            data: [y.clone(), owner.y.clone()].concat(),
            cols: 1,
        };
        let expected =
            N4mRolePipeline::fit_recipe(&plain, &rows, 2 * ROWS, COLS, None, &both).unwrap();
        let unaugmented =
            N4mRolePipeline::fit_recipe(&plain, &calibration.values, ROWS, COLS, None, &target())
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
    fn supervised_mixture_keeps_same_parent_draws_and_follows_local_mixup_and_multi_targets() {
        if !configured() {
            return;
        }
        let RoleTarget::Values { data: y, .. } = target() else {
            unreachable!()
        };
        // The first seed whose global draw pairs a row with itself, found
        // through the owner rather than assumed.
        let seed = (0..)
            .find(|&seed| {
                owner_mixture(MIXUP, &mixup_params(seed), &y, 1)
                    .partners
                    .iter()
                    .enumerate()
                    .any(|(row, &p)| p as usize == row)
            })
            .unwrap();
        let fitted = N4mRolePipeline::fit_spectra(
            &mixture(MIXUP, json!({"alpha": 0.65, "seed": seed})),
            &spectra("cm-1"),
            &target(),
            None,
        )
        .unwrap();
        let record = fitted.sample_augmentation().unwrap();
        let same = record
            .generated
            .iter()
            .find(|row| row.mixture.as_ref().unwrap().partner_index == row.origin_index)
            .expect("a same-parent row");
        assert_eq!(same.parent_ids(), vec![same.origin_id.as_str(); 2]);

        let two: Vec<f64> = (0..ROWS)
            .flat_map(|row| [row as f64 * 1.5 - 2.0, 2.0 * row as f64 - 1.0])
            .collect();
        let local = [
            ("alpha", ParamValue::Double(0.65)),
            ("k_neighbors", ParamValue::Int(2)),
            (SEED, ParamValue::Int(1)),
        ];
        let fitted = N4mRolePipeline::fit_spectra(
            &mixture(
                LOCAL_MIXUP,
                json!({"alpha": 0.65, "k_neighbors": 2, "seed": 1}),
            ),
            &spectra("cm-1"),
            &RoleTarget::Values {
                data: two.clone(),
                cols: 2,
            },
            None,
        )
        .unwrap();
        let record = fitted.sample_augmentation().unwrap();
        let owner = owner_mixture(LOCAL_MIXUP, &local, &two, 2);
        assert_eq!(record.values, owner.x);
        assert_eq!(
            record.target,
            RoleTarget::Values {
                data: owner.y,
                cols: 2
            }
        );
        assert!(record
            .generated
            .iter()
            .all(|row| row.mixture.as_ref().unwrap().partner_index != row.origin_index));
    }

    #[test]
    fn supervised_mixture_refuses_what_this_route_cannot_prove_safe() {
        if !configured() {
            return;
        }
        let cm = spectra("cm-1");
        let base = || {
            json!({"class": format!("n4m:{MIXUP}"), "params": {"alpha": 0.4, "seed": 1},
                   "count": 1, "selection": "all", "variation_scope": "batch"})
        };
        let with = |key: &str, value: Value| {
            let mut step = base();
            step[key] = value;
            recipe(step)
        };
        for (recipe, message) in [
            (
                with("variation_scope", json!("sample")),
                "variation_scope 'batch'",
            ),
            (with("count", json!(2)), "count 1 only"),
            (with("selection", json!("random")), "selection 'all' only"),
            (
                with("params", json!({"alpha": 0.4})),
                "explicit integer 'seed'",
            ),
            (
                with(
                    "params",
                    json!({"alpha": 0.4, "seed": 1, "return_lineage": true}),
                ),
                "gives no 'return_lineage'",
            ),
            (
                json!({"sample_augmentation": [base()],
                       "pipeline": [{"class": "n4m:models.classification.pls_lda",
                                     "params": {"n_components": 2}}]}),
                "mixed targets are not class labels",
            ),
        ] {
            let error = refusal(&recipe, &cm);
            assert!(error.contains(message), "expected '{message}' in '{error}'");
        }
        let mix = recipe(base());
        for (target, message) in [
            (
                RoleTarget::Labels((0..ROWS).map(|row| format!("c{row}")).collect()),
                "class labels and ids are refused",
            ),
            (
                RoleTarget::ClassIds((0..ROWS as i64).collect()),
                "class labels and ids are refused",
            ),
            (
                RoleTarget::Values {
                    data: [vec![f64::NAN], vec![1.0; ROWS - 1]].concat(),
                    cols: 1,
                },
                "finite numeric targets",
            ),
        ] {
            let error = N4mRolePipeline::fit_spectra(&mix, &cm, &target, None)
                .err()
                .expect("the target must be refused");
            assert!(error.contains(message), "expected '{message}' in '{error}'");
        }
        let error = N4mRolePipeline::fit_recipe(&mix, &cm.values, ROWS, COLS, None, &target())
            .err()
            .unwrap();
        assert!(error.contains("fit_spectra"), "{error}");
    }
}

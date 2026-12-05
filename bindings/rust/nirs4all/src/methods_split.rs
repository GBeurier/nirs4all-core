//! Methods splitter folds executed through DAG-ML: the native sibling of the
//! Core JS `n4mSplitterFoldSet` + `runBrowserPipeline` / `runBrowserHoldout`.
//!
//! Methods computes every split from the inputs its live manifest declares.
//! DAG-ML owns the FoldSet contract, its leakage validation, the holdout bank
//! or FIT_CV, SELECT and REFIT. IO materializes the cohort. Core maps row
//! indices to sample IDs and composes the owner operations; it adds no split
//! arithmetic, no fit and no score.
use std::collections::BTreeMap;
use std::path::Path;

use dag_ml_core as dag;
use n4m::roles::{self, FitInput, InputRequirement};
use serde_json::{json, Value};

use crate::portable_execution::PortableProvider;
use crate::DatasetPackageMethodsProvider;

const SCHEMA: &str = "nirs4all.methods-split-pipeline.v1";
const MODEL: &str = "model:methods-split";
const SINGLE_FOLD_REPORT: dag::RegressionReportProfile =
    dag::RegressionReportProfile::PopulationRmseRatiosV1;

/// Dense training cohort supplied by the host, one row per sample.
struct Cohort {
    ids: Vec<String>,
    x: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    target_names: Vec<String>,
    groups: Option<Vec<i64>>,
}

fn rows(value: &Value, label: &str, n: Option<usize>) -> Result<Vec<Vec<f64>>, String> {
    let rows: Vec<Vec<f64>> = serde_json::from_value(value.clone())
        .map_err(|_| format!("{label} must be a row matrix of finite numbers"))?;
    let width = rows.first().map_or(0, Vec::len);
    if rows.is_empty() || width == 0 || rows.iter().any(|row| row.len() != width) {
        return Err(format!("{label} must be a nonempty rectangular matrix"));
    }
    if n.is_some_and(|n| n != rows.len()) {
        return Err(format!("{label} rows disagree with the sample IDs"));
    }
    Ok(rows)
}

fn cohort(value: &Value) -> Result<Cohort, String> {
    let object = value.as_object().ok_or("cohort must be an object")?;
    for key in object.keys() {
        if !["sample_ids", "x", "y", "target_names", "groups"].contains(&key.as_str()) {
            return Err(format!("cohort.{key}: unsupported field"));
        }
    }
    let ids: Vec<String> = serde_json::from_value(value["sample_ids"].clone())
        .map_err(|_| "cohort.sample_ids must be strings")?;
    let unique: std::collections::BTreeSet<_> = ids.iter().collect();
    if ids.len() < 2 || unique.len() != ids.len() || ids.iter().any(String::is_empty) {
        return Err("cohort sample IDs must be at least two unique nonempty strings".into());
    }
    let x = rows(&value["x"], "cohort.x", Some(ids.len()))?;
    let y = rows(&value["y"], "cohort.y", Some(ids.len()))?;
    let target_names: Vec<String> = serde_json::from_value(value["target_names"].clone())
        .map_err(|_| "cohort.target_names must be strings")?;
    if target_names.len() != y[0].len() {
        return Err("cohort.target_names must name every target column".into());
    }
    let groups = match value.get("groups") {
        None | Some(Value::Null) => None,
        Some(groups) => {
            let groups: Vec<i64> = serde_json::from_value(groups.clone())
                .map_err(|_| "cohort.groups must be integer labels")?;
            if groups.len() != ids.len() {
                return Err("cohort.groups must hold one label per sample".into());
            }
            Some(groups)
        }
    };
    Ok(Cohort {
        ids,
        x,
        y,
        target_names,
        groups,
    })
}

impl Cohort {
    /// IO public record of the rows `keep` (all train partition, observed targets).
    fn record(&self, keep: &[usize]) -> Value {
        let ids: Vec<&String> = keep.iter().map(|i| &self.ids[*i]).collect();
        let n = ids.len();
        let x: Vec<&Vec<f64>> = keep.iter().map(|i| &self.x[*i]).collect();
        let y: Vec<&Vec<f64>> = keep.iter().map(|i| &self.y[*i]).collect();
        let groups = self.groups.as_ref().map(|groups| {
            json!({"dtype":"int64","shape":[n],"values":keep.iter().map(|i| groups[*i]).collect::<Vec<_>>()})
        });
        json!({"schema":"nirs4all.dataset.v1","schema_version":1,"origin_ids":ids,"fold_ids":vec![Value::Null; n],
            "dataset":{"schema":"nirs4all.multimodal-dataset","schema_version":1,"name":"methods-split","sample_ids":ids,
            "sources":[{"name":"spectra","sample_ids":ids,"representation_id":"tabular_numeric","axes":["sample","feature"],
                "feature_names":null,"axis_units":{},"axis_coordinates":{},
                "array":{"dtype":"float64","shape":[n,self.x[0].len()],"values":x}}],
            "y":{"dtype":"float64","shape":[n,self.target_names.len()],"values":y},"groups":groups,
            "partitions":{"dtype":"<U5","shape":[n],"values":vec!["train"; n]},
            "target_names":self.target_names,"task_type":"regression"}})
    }
}

type Package = crate::DatasetPackage;

fn provider(record: &Value) -> Result<(Package, DatasetPackageMethodsProvider), String> {
    let package =
        nirs4all_io_crate::core::public_dataset::matrix_dataset_package(record, "spectra")?;
    let provider = DatasetPackageMethodsProvider::new(&package, "spectra")?;
    Ok((package, provider))
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

/// Run one manifest-declared Methods splitter and return its DAG-ML FoldSet
/// with the signed `{method_id, params, methods_abi}` declaration.
fn splitter_fold_set(
    spec: &Value,
    ids: &[String],
    x: &dag::MethodsPlsMatrix,
    y: &dag::MethodsPlsMatrix,
    groups: Option<&[i64]>,
    sample_groups: &BTreeMap<String, String>,
) -> Result<(dag::FoldSet, Value), String> {
    let object = spec.as_object().filter(|o| {
        o.keys().all(|k| k == "method_id" || k == "params") && o.contains_key("method_id")
    });
    let object = object.ok_or("a Methods splitter is declared as {method_id, params}")?;
    let method_id = object["method_id"]
        .as_str()
        .filter(|id| !id.is_empty() && id.trim() == *id)
        .ok_or("splitter method_id must be a nonblank string")?;
    let values = object.get("params").cloned().unwrap_or_else(|| json!({}));
    let values = values.as_object().ok_or("splitter params must be a map")?;
    if values.contains_key("method_id") || values.contains_key("unsafe_flags") {
        return Err("splitter params cannot override method identity/safety".into());
    }
    let info = roles::method_info(method_id).map_err(|e| {
        format!("splitter '{method_id}' is not in the manifest of this Methods build: {e}")
    })?;
    if info.roles & roles::ROLE_SPLITTER == 0 {
        return Err(format!(
            "Methods does not declare '{method_id}' as a splitter"
        ));
    }
    let context = n4m::Context::new().map_err(|e| e.to_string())?;
    let params = crate::n4m_roles::n4m_params(&context, &info, values)?;
    // Manifest input demand only: undeclared inputs never reach Methods.
    let demand = |input: FitInput, supplied: bool, name: &str| match info.input(input) {
        InputRequirement::Required if !supplied => {
            Err(format!("splitter '{method_id}' requires {name}"))
        }
        InputRequirement::None => Ok(false),
        _ => Ok(supplied),
    };
    let use_y = demand(FitInput::Y, true, "y")?;
    let use_groups = demand(FitInput::Groups, groups.is_some(), "groups")?;
    for input in [
        FitInput::Labels,
        FitInput::SampleWeight,
        FitInput::FeatureGroups,
        FitInput::Blocks,
        FitInput::Axis,
        FitInput::TargetDomain,
        FitInput::FoldIds,
    ] {
        if info.input(input) == InputRequirement::Required {
            return Err(format!(
                "splitter '{method_id}' requires an input this route does not supply"
            ));
        }
    }
    // First-seen integer codes: native group splitters compare labels for equality only.
    let codes: Option<Vec<i64>> = groups.filter(|_| use_groups).map(|groups| {
        let mut seen = BTreeMap::new();
        groups
            .iter()
            .map(|label| {
                let next = seen.len() as i64 + 1;
                *seen.entry(*label).or_insert(next)
            })
            .collect()
    });
    let x_ref = n4m::MatrixRef::row_major(&x.values, x.rows, x.cols).map_err(|e| e.to_string())?;
    let mut inputs = roles::FitInputs::new(x_ref);
    if use_y {
        inputs = inputs
            .y(n4m::MatrixRef::row_major(&y.values, y.rows, y.cols).map_err(|e| e.to_string())?);
    }
    if let Some(codes) = &codes {
        inputs = inputs.groups(codes);
    }
    let native = roles::run_procedure(&context, method_id, Some(&params), &inputs)
        .map_err(|e| e.to_string())?
        .folds()
        .map_err(|e| e.to_string())?;
    if native.is_empty() {
        return Err(format!("splitter '{method_id}' returned no fold"));
    }
    let mut counts = vec![0usize; ids.len()];
    let side = |indexes: &[i64], label: &str| -> Result<Vec<String>, String> {
        let mut seen = std::collections::BTreeSet::new();
        indexes
            .iter()
            .map(|i| {
                usize::try_from(*i)
                    .ok()
                    .filter(|i| *i < ids.len() && seen.insert(*i))
                    .map(|i| ids[i].clone())
                    .ok_or_else(|| format!("splitter '{method_id}' returned invalid {label} rows"))
            })
            .collect()
    };
    let mut folds = Vec::new();
    for (index, fold) in native.iter().enumerate() {
        let train = side(&fold.train, "train")?;
        let validation = side(&fold.test, "test")?;
        if train.is_empty() || validation.is_empty() {
            return Err(format!(
                "splitter '{method_id}' returned an empty fold side"
            ));
        }
        for i in &fold.test {
            counts[*i as usize] += 1;
        }
        folds.push(
            json!({"fold_id":format!("n4m.fold.{index}"),"train_sample_ids":train,
            "validation_sample_ids":validation,"metadata":{}}),
        );
    }
    let mut fold_set = json!({"id":format!("folds:n4m:{method_id}"),"sample_ids":ids,"folds":folds,
        "sample_groups":sample_groups});
    if !counts.iter().all(|count| *count == 1) {
        fold_set["partition_mode"] = json!("resampled");
    }
    let fold_set: dag::FoldSet = serde_json::from_value(fold_set).map_err(|e| e.to_string())?;
    let (major, minor, patch) = n4m::runtime_abi_version().map_err(|e| e.to_string())?;
    let declaration = json!({"method_id":method_id,"params":values,
        "methods_abi":format!("{major}.{minor}.{patch}")});
    Ok((fold_set, declaration))
}

fn binding(provider: &DatasetPackageMethodsProvider) -> Result<dag::DataBinding, String> {
    let envelope = provider.external_envelope();
    serde_json::from_value(json!({"node_id":MODEL,"input_name":"x","request_id":"io:methods-split",
        "schema_fingerprint":envelope.schema_fingerprint,"plan_fingerprint":envelope.plan_fingerprint,
        "relation_fingerprint":envelope.relation_fingerprint,
        "output_representation":provider.provider.envelope().plan.output_representation,
        "feature_set_id":provider.provider.feature_set_id(),"source_ids":["spectra"],"require_relations":true,
        "view_policy":{"fit_partition":"fold_train","predict_partition":"fold_validation","include_augmented_train":false,
            "include_augmented_validation":false,"include_excluded":false,"require_sample_ids":true},"metadata":{}}))
    .map_err(|e| e.to_string())
}

/// Execute one Methods splitter pipeline request: `{schema_version: 1, cohort: {sample_ids, x, y,
/// target_names, groups?}, splitter: {method_id, params}, pipeline: {steps, candidates}, seed}`.
///
/// One fold: DAG-ML's single resampled holdout bank scores ONE fixed candidate
/// on the actual test fold, then DAG's initial REFIT fits the train-only
/// cohort. Several folds: DAG-ML FIT_CV over the Methods FoldSet, OOF SELECT
/// and REFIT on the cohort. Both run the `pipeline_steps_v1` node of the
/// portable route. Leakage, group and non-finite refusals are the owners'
/// errors, returned unchanged.
pub fn run(value: &Value, library: &Path) -> Result<Value, String> {
    let object = value.as_object().ok_or("request must be an object")?;
    for key in object.keys() {
        if !["schema_version", "cohort", "splitter", "pipeline", "seed"].contains(&key.as_str()) {
            return Err(format!("request.{key}: unsupported field"));
        }
    }
    if value["schema_version"] != 1 {
        return Err("unsupported methods split request schema".into());
    }
    let seed = value["seed"]
        .as_u64()
        .ok_or("request.seed must be a nonnegative integer")?;
    let pipeline = &value["pipeline"];
    let steps = pipeline["steps"]
        .as_array()
        .filter(|s| !s.is_empty())
        .ok_or("pipeline.steps required")?;
    let candidates = pipeline["candidates"]
        .as_array()
        .filter(|c| !c.is_empty() && c.iter().all(Value::is_object))
        .ok_or("pipeline.candidates must be parameter maps")?;
    for (i, step) in steps.iter().enumerate() {
        let role = step["role"].as_str().unwrap_or_default();
        let terminal = i + 1 == steps.len();
        if step["method_id"].as_str().is_none()
            || (terminal && role != "regressor")
            || (!terminal && !["transformer", "selector"].contains(&role))
        {
            return Err("pipeline steps are transformers/selectors then one regressor".into());
        }
    }
    let data = cohort(&value["cohort"])?;
    let all: Vec<usize> = (0..data.ids.len()).collect();
    let (_package, full) = provider(&data.record(&all))?;
    let matrices = full.training_matrices("methods-split:materialize", &data.ids)?;
    let runtime = crate::native_methods_replay::configure_methods_runtime_for_source(library)
        .map_err(|e| e.to_string())?;
    let sample_groups: BTreeMap<String, String> = data
        .groups
        .as_ref()
        .map(|groups| {
            data.ids
                .iter()
                .zip(groups)
                .map(|(id, g)| (id.clone(), g.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let (fold_set, splitter) = splitter_fold_set(
        &value["splitter"],
        &data.ids,
        &matrices.x,
        &matrices.y,
        data.groups.as_deref(),
        &sample_groups,
    )?;
    let grouped = data.groups.is_some();
    let policy = json!({"split_unit":if grouped {"group"} else {"sample"},"forbid_origin_cross_fold":true,
        "allow_observation_split_with_shared_target":false,"require_group_ids":grouped,"unsafe_flags":[]});
    let split = json!({"id":"methods:split","controller_id":null,"leakage_policy":policy,
        "params":{"kind":"precomputed","producer":"n4m","method_id":splitter["method_id"]},"fold_set":fold_set});
    let mut result = json!({"schema":SCHEMA,"schema_version":1,"splitter":splitter,"fold_set":fold_set,
        "target_names":data.target_names});
    if fold_set.folds.len() == 1 {
        if candidates.len() != 1 {
            return Err("a one-fold split evaluates exactly one fixed candidate; the retained test fold cannot rank candidates".into());
        }
        holdout(
            &mut result,
            &data,
            &full,
            steps,
            &candidates[0],
            split,
            policy,
            seed,
            runtime,
        )?;
    } else {
        cross_validate(
            &mut result,
            &data,
            &full,
            steps,
            candidates,
            split,
            policy,
            seed,
            library,
        )?;
    }
    full.release_all();
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn holdout(
    result: &mut Value,
    data: &Cohort,
    full: &DatasetPackageMethodsProvider,
    steps: &[Value],
    candidate: &Value,
    split: Value,
    policy: Value,
    seed: u64,
    runtime: dag::MethodsRuntime,
) -> Result<(), String> {
    let recipe = recipe(steps);
    let registry = crate::portable_execution::registry(false)?;
    let compile = |binding: dag::DataBinding,
                   split: Option<Value>,
                   fixed: bool|
     -> Result<dag::CompiledPipelineDsl, String> {
        let mut params = json!({"pipeline_steps_v1":recipe});
        let mut spec = json!({"id":"dsl:methods-split-holdout","campaign_id":"campaign:methods-split-holdout",
            "root_seed":seed,"input":{"name":"x","representation":"tabular_numeric"},"leakage_policy":policy,
            "data_bindings":[binding]});
        if fixed {
            params
                .as_object_mut()
                .unwrap()
                .extend(candidate.as_object().unwrap().clone());
        } else {
            spec["generation_strategy"] = json!("cartesian");
            spec["max_variants"] = json!(1);
            spec["generation_dimensions"] = json!([
                {"name":"chain","choices":[{"label":"chain:0","value":0,"param_overrides":[{"node_id":MODEL,"params":{"pipeline_steps_v1":recipe}}]}]},
                {"name":"model_parameters","choices":[{"label":"candidate:0","value":0,"param_overrides":[{"node_id":MODEL,"params":candidate}]}]}]);
            spec["split_invocation"] = split.unwrap();
        }
        spec["steps"] = json!([{"kind":"model","id":MODEL,"operator":{"type":"N4mRolePipeline"},"params":params}]);
        let spec: dag::PipelineDslSpec = serde_json::from_value(spec).map_err(|e| e.to_string())?;
        let mut compiled =
            dag::compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)
                .map_err(|e| e.to_string())?;
        compiled
            .graph
            .metadata
            .insert("target_names".into(), json!(data.target_names));
        Ok(compiled)
    };
    let compiled = compile(binding(full)?, Some(split), false)?;
    let plan = dag::build_execution_plan(
        "plan:methods-split-holdout",
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .map_err(|e| e.to_string())?;
    let mut controllers = dag::RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(
            dag::MethodsNativeRegressionController::pipeline_steps_v1(runtime),
        ))
        .map_err(|e| e.to_string())?;
    let report_profile = if data.target_names.len() == 1 {
        SINGLE_FOLD_REPORT
    } else {
        dag::RegressionReportProfile::PopulationRmseRatiosPerTargetV1
    };
    let bank = dag::execute_single_holdout_bank(
        &plan,
        &dag::SingleHoldoutBankRequest {
            schema_version: 1,
            profile: dag::SINGLE_HOLDOUT_BANK_PROFILE.into(),
            report_profile,
            failure_group_dimension: "chain".into(),
            target_node: dag::NodeId::new(MODEL).map_err(|e| e.to_string())?,
        },
        &dag::RunId::new("run:methods-split-holdout").map_err(|e| e.to_string())?,
        Some(seed),
        &controllers,
        full,
    )
    .map_err(|e| e.to_string())?;
    let winner = match (&bank.status, &bank.selected, bank.variants.as_slice()) {
        (dag::HoldoutBankStatus::Selected, Some(winner), [variant]) if variant.eligible => winner,
        _ => {
            return Err(format!(
                "DAG-ML holdout bank refused: {} {}",
                bank.refusal.clone().unwrap_or_default(),
                serde_json::to_string(&bank.chain_issues).unwrap_or_default()
            ))
        }
    };
    let fold = &plan_fold(result)?;
    if winner.training_sample_ids != fold.train_sample_ids
        || winner.validation_sample_ids != fold.validation_sample_ids
    {
        return Err("DAG-ML holdout cohorts differ from the Methods split".into());
    }
    // DAG's no-splitter initial REFIT on the train-only cohort; held-out rows never reach it.
    let positions: BTreeMap<&str, usize> = data
        .ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let keep: Vec<usize> = winner
        .training_sample_ids
        .iter()
        .map(|id| positions[id.as_str()])
        .collect();
    let (_train_package, train) = provider(&data.record(&keep))?;
    let compiled = compile(binding(&train)?, None, true)?;
    let refit_plan = dag::build_execution_plan(
        "plan:methods-split-holdout:refit",
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .map_err(|e| e.to_string())?;
    let node = dag::NodeId::new(MODEL).map_err(|e| e.to_string())?;
    let sorted = |map: &BTreeMap<String, Value>| serde_json::to_string(map).unwrap_or_default();
    if sorted(&refit_plan.node_plans[&node].params) != sorted(&winner.params_by_node[&node]) {
        return Err("initial REFIT parameters differ from the DAG-ML holdout identity".into());
    }
    let scoped = PortableProvider {
        inner: &train,
        ordered_ids: winner.training_sample_ids.clone(),
        row_annotations: BTreeMap::new(),
    };
    let refit = dag::execute_initial_full_refit(dag::InitialFullRefitExecutionInput {
        package_id: "package:methods-split-holdout".into(),
        run_id: dag::RunId::new("run:methods-split-holdout:refit").map_err(|e| e.to_string())?,
        plan: &refit_plan,
        training_envelope: train.external_envelope(),
        training_sample_ids: &winner.training_sample_ids,
        controllers: &controllers,
        data_provider: &scoped,
        root_seed: Some(seed),
        resource_limits: None,
        scheduler: dag::InitialRefitScheduler::Sequential,
    })
    .map_err(|e| e.to_string())?;
    train.release_all();
    result["mode"] = json!("single_holdout");
    result["bank"] = serde_json::to_value(&bank).map_err(|e| e.to_string())?;
    result["refit"] = json!({"training_sample_ids":refit.package.training_sample_ids,
        "package_fingerprint":refit.package.package_fingerprint,
        "package_sha256":sha256_hex(&serde_json::to_vec(&refit.package).map_err(|e| e.to_string())?)});
    Ok(())
}

/// The `pipeline_steps_v1` recipe of the declared steps (DAG's portable controller contract).
fn recipe(steps: &[Value]) -> Vec<Value> {
    steps
        .iter()
        .map(|s| json!({"methodId":s["method_id"],"params":s.get("params").cloned().unwrap_or_else(|| json!({}))}))
        .collect()
}

fn plan_fold(result: &Value) -> Result<dag::FoldAssignment, String> {
    serde_json::from_value(result["fold_set"]["folds"][0].clone()).map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn cross_validate(
    result: &mut Value,
    data: &Cohort,
    full: &DatasetPackageMethodsProvider,
    steps: &[Value],
    candidates: &[Value],
    split: Value,
    policy: Value,
    seed: u64,
    library: &Path,
) -> Result<(), String> {
    let registry = crate::portable_execution::registry(false)?;
    let binding = binding(full)?;
    let recipe = recipe(steps);
    let choices: Vec<Value> = candidates
        .iter()
        .enumerate()
        .map(|(i, params)| {
            json!({"label":format!("candidate:{i}"),"value":i,
        "param_overrides":[{"node_id":MODEL,"params":params}]})
        })
        .collect();
    let spec: dag::PipelineDslSpec = serde_json::from_value(json!({"id":"dsl:methods-split-cv","campaign_id":"campaign:methods-split-cv",
        "root_seed":seed,"input":{"name":"x","representation":"tabular_numeric"},"leakage_policy":policy,"data_bindings":[binding],
        "generation_strategy":"cartesian","max_variants":candidates.len(),
        "generation_dimensions":[
            {"name":"chain","choices":[{"label":"chain:0","value":0,"param_overrides":[{"node_id":MODEL,"params":{"pipeline_steps_v1":recipe}}]}]},
            {"name":"model_parameters","choices":choices}],
        "split_invocation":split,
        "steps":[{"kind":"model","id":MODEL,"operator":{"type":"N4mRolePipeline"},"params":{"pipeline_steps_v1":recipe}}]}))
        .map_err(|e| e.to_string())?;
    let mut compiled =
        dag::compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)
            .map_err(|e| e.to_string())?;
    compiled
        .graph
        .metadata
        .insert("target_names".into(), json!(data.target_names));
    let identity =
        dag::TrainingDataIdentity::from_binding_envelope(&binding, full.external_envelope())
            .map_err(|e| e.to_string())?;
    let n = data.target_names.len();
    let options = serde_json::from_value(json!({"refit":true,"refit_strategy":"refit_one","seed":seed,
        "selection":{"id":"selection:methods-split","metric":{"name":"rmse","objective":"minimize"},"required_metric_level":"sample","require_finite":true,"evaluation_scope":"oof"},
        "selection_output_id":"output:prediction","outputs":[{"output_id":"output:prediction","node_id":MODEL,"port_name":"oof",
            "prediction_level":"sample","unit_level":"physical_sample","prediction_kind":"regression_point","target_names":data.target_names,
            "target_units":vec![Value::Null; n],"class_labels":vec![json!([]); n],"output_order":"target_order","target_space":"raw"}],
        "scheduler":{"kind":"sequential","backend":null,"workers":1},"resources":{"cpu_threads":1,"memory_bytes":null,"gpu_devices":[],"wall_time_ms":null},
        "artifacts":{"cv_artifacts":"discard","prediction_caches":"retain","fitted_artifacts":"portable_required"}})).map_err(|e| e.to_string())?;
    let mut request = dag::TrainingRequest {
        schema_version: dag::TRAINING_REQUEST_SCHEMA_VERSION,
        request_id: "training:methods-split".into(),
        plan_id: "plan:methods-split".into(),
        graph: compiled.graph,
        campaign: compiled.campaign_template,
        controller_manifests: registry.manifests().cloned().collect(),
        data_identities: vec![identity],
        parameter_patches: vec![],
        patch_policies: vec![],
        influence_requirements: vec![],
        training_losses: vec![],
        options,
        request_fingerprint: "0".repeat(64),
    };
    request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
    request.validate().map_err(|e| e.to_string())?;
    let mut artifacts = dag::InMemoryArtifactStore::new();
    let training = crate::io_training::execute_dataset_package_methods_training(
        full,
        &request,
        "outcome:methods-split",
        dag::RunId::new("run:methods-split").map_err(|e| e.to_string())?,
        dag::BundleId::new("bundle:methods-split").map_err(|e| e.to_string())?,
        library,
        &mut artifacts,
    )?;
    result["mode"] = json!("cv");
    result["training"] = serde_json::to_value(&training).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn library() -> Option<std::path::PathBuf> {
        crate::n4m_roles::tests::configured()
            .then(|| std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into())
    }

    fn request(splitter: Value, groups: Option<Vec<i64>>, candidates: Value) -> Value {
        let n = 18;
        let ids: Vec<String> = (0..n).map(|i| format!("s{i:02}")).collect();
        let x: Vec<Vec<f64>> = (0..n)
            .map(|r| {
                (0..5)
                    .map(|c| ((r * 7 + c * 3) as f64 * 0.37).sin() + r as f64 * 0.05)
                    .collect()
            })
            .collect();
        let y: Vec<Vec<f64>> = x.iter().map(|row| vec![2.0 * row[0] - row[3]]).collect();
        let mut cohort = json!({"sample_ids": ids, "x": x, "y": y, "target_names": ["y"]});
        if let Some(groups) = groups {
            cohort["groups"] = json!(groups);
        }
        json!({"schema_version": 1, "cohort": cohort, "splitter": splitter, "seed": 91,
               "pipeline": {"steps": [{"method_id": "preprocessing.scaling.standard_scale", "role": "transformer"},
                                      {"method_id": "models.regularized.ridge", "role": "regressor"}],
                            "candidates": candidates}})
    }

    fn native_folds(method: &str, params: &Value, value: &Value) -> Vec<roles::Fold> {
        let context = n4m::Context::new().unwrap();
        let info = roles::method_info(method).unwrap();
        let params =
            crate::n4m_roles::n4m_params(&context, &info, params.as_object().unwrap()).unwrap();
        let x: Vec<f64> = value["cohort"]["x"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
            .collect();
        let x = n4m::MatrixRef::row_major(&x, 18, 5).unwrap();
        roles::run_procedure(&context, method, Some(&params), &roles::FitInputs::new(x))
            .unwrap()
            .folds()
            .unwrap()
    }

    #[test]
    fn one_fold_split_runs_the_holdout_bank_and_a_train_only_refit() {
        let Some(library) = library() else { return };
        let params = json!({"test_size": 0.25});
        let value = request(
            json!({"method_id": "splitters.kennard_stone", "params": params}),
            None,
            json!([{"alpha": 1}]),
        );
        let result = run(&value, &library).unwrap();
        assert_eq!(result["mode"], "single_holdout");
        let [fold] = native_folds("splitters.kennard_stone", &params, &value)
            .try_into()
            .unwrap();
        let ids = |rows: &[i64]| {
            rows.iter()
                .map(|i| json!(format!("s{i:02}")))
                .collect::<Vec<_>>()
        };
        let signed = &result["fold_set"]["folds"][0];
        assert_eq!(signed["train_sample_ids"], json!(ids(&fold.train)));
        assert_eq!(signed["validation_sample_ids"], json!(ids(&fold.test)));
        assert_eq!(
            result["refit"]["training_sample_ids"],
            signed["train_sample_ids"]
        );
        assert_eq!(result["fold_set"]["partition_mode"], "resampled");
        assert_eq!(
            result["bank"]["variants"][0]["validation_predictions"]["sample_ids"],
            signed["validation_sample_ids"]
        );
        // The retained test fold never ranks alternatives.
        let error = run(
            &request(
                value["splitter"].clone(),
                None,
                json!([{"alpha": 1}, {"alpha": 2}]),
            ),
            &library,
        )
        .unwrap_err();
        assert!(error.contains("exactly one fixed candidate"), "{error}");
    }

    #[test]
    fn grouped_folds_cross_validate_within_their_training_scope() {
        let Some(library) = library() else { return };
        let groups: Vec<i64> = (0..18).map(|i| i / 2).collect();
        let value = request(
            json!({"method_id": "splitters.spxy_g_fold", "params": {"n_splits": 3}}),
            Some(groups.clone()),
            json!([{"alpha": 0.1}, {"alpha": 1}]),
        );
        let result = run(&value, &library).unwrap();
        assert_eq!(result["mode"], "cv");
        let folds = result["fold_set"]["folds"].as_array().unwrap();
        assert_eq!(folds.len(), 3);
        let entries = result["training"]["training_influence"]["entries"]
            .as_array()
            .unwrap();
        let scope = |id: &str| -> Vec<String> {
            let entry = entries
                .iter()
                .find(|e| e["kind"] == "model_fit" && e["scope_id"] == id)
                .unwrap();
            let mut ids: Vec<String> =
                serde_json::from_value(entry["physical_sample_ids"].clone()).unwrap();
            ids.sort();
            ids
        };
        for fold in folds {
            let mut train: Vec<String> =
                serde_json::from_value(fold["train_sample_ids"].clone()).unwrap();
            train.sort();
            assert_eq!(
                scope(&format!("fit_cv:{}", fold["fold_id"].as_str().unwrap())),
                train
            );
            // Grouped folds never split a group.
            let side = |key: &str| -> std::collections::BTreeSet<i64> {
                fold[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|id| groups[id.as_str().unwrap()[1..].parse::<usize>().unwrap()])
                    .collect()
            };
            assert!(side("train_sample_ids").is_disjoint(&side("validation_sample_ids")));
        }
        assert_eq!(scope("refit:full").len(), 18);
    }

    #[test]
    fn group_leaks_non_splitters_and_non_finite_inputs_are_refused() {
        let Some(library) = library() else { return };
        // An ungrouped splitter on grouped rows: DAG-ML refuses a fold that splits a group.
        let groups: Vec<i64> = (0..18).map(|i| i % 3).collect();
        let error = run(
            &request(
                json!({"method_id": "splitters.kennard_stone", "params": {"test_size": 0.25}}),
                Some(groups),
                json!([{"alpha": 1}]),
            ),
            &library,
        )
        .unwrap_err();
        assert!(error.to_lowercase().contains("group"), "{error}");
        let error = run(
            &request(
                json!({"method_id": "models.regularized.ridge", "params": {}}),
                None,
                json!([{"alpha": 1}]),
            ),
            &library,
        )
        .unwrap_err();
        assert!(
            error.contains("not as a splitter") || error.contains("does not declare"),
            "{error}"
        );
        let error = run(
            &request(
                json!({"method_id": "splitters.kennard_stone", "params": {"bogus": 1}}),
                None,
                json!([{"alpha": 1}]),
            ),
            &library,
        )
        .unwrap_err();
        assert!(error.contains("unknown parameter"), "{error}");
        let mut value = request(
            json!({"method_id": "splitters.kennard_stone", "params": {}}),
            None,
            json!([{"alpha": 1}]),
        );
        // JSON carries no NaN/Inf: a non-finite cell arrives as null and is refused before any fit.
        value["cohort"]["x"][3][2] = json!(f64::NAN);
        let error = run(&value, &library).unwrap_err();
        assert!(error.to_lowercase().contains("finite"), "{error}");
    }
}

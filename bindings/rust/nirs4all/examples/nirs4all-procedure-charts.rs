//! Grouped Core Rust host driver for model-free Methods procedures on raw input.
//!
//! A scientific qualification example, not part of the published `nirs4all`
//! command line: `cargo build -p nirs4all --example nirs4all-procedure-charts`
//! (add `--no-default-features --features methods-linked` with `N4M_LIB_DIR`
//! for the linked runtime).
//!
//! One process runs every case of one request through the public Core Rust
//! procedure-chart functions (`run_procedure_charts`, `replay_procedure_charts`,
//! `seal_procedure_chart_results`, `reproduce_procedure_chart_results`): DAG-ML
//! plan, initial full refit, fit-free package and results-only record, with
//! the Methods typed procedure call of the Methods runtime this build reaches
//! (`methods-dynamic` or `methods-linked`). The driver computes no number:
//! every output is the Methods result, and a refusal of any owner is reported
//! with the owner's own words, never as a measurement. It is the Rust sibling
//! of the Core JS/WASM qualification driver and reads the same case form.
//!
//! ```text
//! target/<profile>/examples/nirs4all-procedure-charts --request REQ.json --out RES.json
//! ```
//!
//! Request (`n4m.core-rust-procedure-charts-request.v1`), mode `run` or `replay`:
//! - `runtime`: `{ methods_library, expect: { library_sha256, methods_revision?,
//!   controller_version? }, core_revision? }`. A dynamic build attests and loads
//!   `methods_library`; a linked build accepts it only when it names the image the
//!   system loader mapped. A digest or identity mismatch refuses the whole run.
//! - `seal_dir`: directory of the sealed results-only charts (mode `run`).
//! - `cases[]`: `{ id, method, params, sample_ids, x: { shape, f64le_file, sha256 },
//!   dsl_text, envelope_text | envelope, dataset_identity, package_id?,
//!   python_reference?, python_refusal?, sealed_chart? (replay), sealed_chart_sha256? (replay) }`.
//!   `dsl_text` and `envelope_text` are the exact reference JSON texts; only the
//!   chart controller id is replaced by this host's id. Case ids must map to
//!   distinct sealed chart names (`[A-Za-z0-9._-]`, any other character `_`).
//!
//! Each measured case reports its `effective_input` digest
//! (`n4a.procedure-chart.effective-input.v1`); a replay refuses rows whose digest
//! differs from the sealed one, even when the outputs would be identical.
//!
//! Relative paths are relative to the request file. Result schema
//! `n4m.core-rust-procedure-charts-result.v1`. Exit status: 0 the run completed
//! (cases may be refused), 2 invalid request, 3 runtime refused, 4 driver failure.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use dag_ml_core as dag;
use nirs4all::n4a::OwnerIdentity;
use nirs4all::n4a_physical::N4aMemoryBudget;
use nirs4all::procedure_charts::{
    admitted_procedures, open_procedure_chart_results, procedure_chart_runtime,
    replay_procedure_charts, reproduce_procedure_chart_results, run_n4m_procedure,
    run_procedure_charts, seal_procedure_chart_results, ProcedureChartError, ProcedureChartInput,
    ProcedureChartRecipe, ProcedureChartRun, ProcedureChartSource,
    METHODS_PROCEDURE_CHART_CONTROLLER_ID,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const REQUEST_SCHEMA: &str = "n4m.core-rust-procedure-charts-request.v1";
const RESULT_SCHEMA: &str = "n4m.core-rust-procedure-charts-result.v1";
const BUDGET: N4aMemoryBudget = N4aMemoryBudget::host_allocator();

enum Failure {
    Request(String),
    Runtime(String),
}

fn request_error<T>(message: impl Into<String>) -> Result<T, Failure> {
    Err(Failure::Request(message.into()))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_hex(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|text| {
        text.len() == 64
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// The sealed chart file name and default package scope of a case id.
fn scope_of(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// `rows * cols` binary64 values in bytes, when it fits the address space.
fn matrix_bytes(rows: usize, cols: usize) -> Option<usize> {
    rows.checked_mul(cols)?.checked_mul(8)
}

fn is_method_id(value: &str) -> bool {
    value.split('.').count() >= 2
        && value.split('.').all(|segment| {
            let mut chars = segment.chars();
            chars.next().is_some_and(|c| c.is_ascii_lowercase())
                && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        })
}

/// Structural checks of the whole request before the runtime is touched.
fn validate_request(request: &Value) -> Result<(), Failure> {
    if request.get("schema").and_then(Value::as_str) != Some(REQUEST_SCHEMA) {
        return request_error(format!("the request schema must be {REQUEST_SCHEMA}"));
    }
    let mode = request.get("mode").and_then(Value::as_str);
    if !matches!(mode, Some("run" | "replay")) {
        return request_error("mode must be \"run\" or \"replay\"");
    }
    let runtime = &request["runtime"];
    if !runtime.get("methods_library").is_some_and(Value::is_string) {
        return request_error("runtime.methods_library is required");
    }
    if !is_hex(runtime.pointer("/expect/library_sha256")) {
        return request_error(
            "runtime.expect.library_sha256 must be the sha256 of the libn4m file",
        );
    }
    if mode == Some("run") && !request.get("seal_dir").is_some_and(Value::is_string) {
        return request_error("seal_dir is required in run mode");
    }
    let cases = request.get("cases").and_then(Value::as_array);
    let Some(cases) = cases.filter(|cases| !cases.is_empty()) else {
        return request_error("cases must be a non-empty array");
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut scopes = BTreeMap::new();
    for item in cases {
        let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
        if id.is_empty() || !seen.insert(id) {
            return request_error("every case needs a unique id");
        }
        if let Some(other) = scopes.insert(scope_of(id), id) {
            return request_error(format!(
                "case ids {other} and {id} map to the same sealed chart name {}",
                scope_of(id)
            ));
        }
        let bad = |what: &str| request_error(format!("case {id}: {what}"));
        if !item
            .get("method")
            .and_then(Value::as_str)
            .is_some_and(is_method_id)
        {
            return bad("method");
        }
        if !item.get("params").is_some_and(Value::is_object) {
            return bad("params must be an object");
        }
        let ids =
            serde_json::from_value::<Vec<String>>(item["sample_ids"].clone()).unwrap_or_default();
        if ids.is_empty()
            || ids.iter().collect::<std::collections::BTreeSet<_>>().len() != ids.len()
        {
            return bad("sample_ids must be unique strings");
        }
        let shape = serde_json::from_value::<[usize; 2]>(
            item.pointer("/x/shape").cloned().unwrap_or_default(),
        );
        if !matches!(shape, Ok([rows, cols])
            if rows == ids.len() && cols > 0 && matrix_bytes(rows, cols).is_some())
            || !item.pointer("/x/f64le_file").is_some_and(Value::is_string)
            || !is_hex(item.pointer("/x/sha256"))
        {
            return bad(
                "x must be { shape: [rows, cols], f64le_file, sha256 } with one row per sample ID \
                 and rows x cols binary64 addressable",
            );
        }
        if item
            .get("dsl_text")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
        {
            return bad("dsl_text must be the exact DSL text");
        }
        if !item.get("envelope_text").is_some_and(Value::is_string)
            && !item.get("envelope").is_some_and(Value::is_object)
        {
            return bad("envelope_text (or envelope) is required");
        }
        if item.pointer("/dataset_identity/fingerprint_profile") != Some(&json!("sha256.raw.v1"))
            || !is_hex(item.pointer("/dataset_identity/fingerprint"))
        {
            return bad(
                "dataset_identity must be the sha256.raw.v1 owner identity of the archived dataset",
            );
        }
        if mode == Some("replay") && !item.get("sealed_chart").is_some_and(Value::is_string) {
            return bad("sealed_chart is required in replay mode");
        }
    }
    Ok(())
}

fn resolve(base: &Path, value: &Value) -> PathBuf {
    base.join(value.as_str().unwrap_or_default())
}

/// Select and attest the Methods runtime, then compare it with the evidence.
fn pin_runtime(runtime: &Value, base: &Path) -> Result<Value, Failure> {
    let library = resolve(base, &runtime["methods_library"]);
    let expected = runtime["expect"]["library_sha256"]
        .as_str()
        .unwrap_or_default();
    nirs4all::preflight_methods_archive_v2_library(&library, expected).map_err(|error| {
        Failure::Runtime(format!("libn4m `{}` refused: {error}", library.display()))
    })?;
    let identity =
        procedure_chart_runtime().map_err(|error| Failure::Runtime(error.to_string()))?;
    if identity.library_sha256 != expected {
        return Err(Failure::Runtime(format!(
            "the executing libn4m sha256 {} is not the expected {expected}",
            identity.library_sha256
        )));
    }
    for (key, actual) in [
        ("methods_revision", &identity.revision),
        ("controller_version", &identity.controller_version),
    ] {
        if let Some(wanted) = runtime["expect"].get(key).and_then(Value::as_str) {
            if wanted != actual {
                return Err(Failure::Runtime(format!(
                    "the loaded Methods runtime {key} is {actual}, not {wanted}"
                )));
            }
        }
    }
    let executable = std::env::current_exe().ok().and_then(|path| {
        std::fs::read(&path)
            .ok()
            .map(|bytes| (path, sha256_hex(&bytes)))
    });
    Ok(json!({
        "linkage": identity.linkage, "methods": identity, "controller_version": identity.controller_version,
        "controller_id": METHODS_PROCEDURE_CHART_CONTROLLER_ID,
        "core_crate_version": env!("CARGO_PKG_VERSION"), "core_revision": runtime.get("core_revision"),
        "driver": executable.map(|(path, sha)| json!({"path": path, "sha256": sha})),
        "platform": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
    }))
}

struct Case<'a> {
    item: &'a Value,
    id: &'a str,
    method: &'a str,
    base: &'a Path,
}

impl Case<'_> {
    fn source(&self) -> Result<ProcedureChartSource, String> {
        let [rows, cols]: [usize; 2] =
            serde_json::from_value(self.item["x"]["shape"].clone()).map_err(|e| e.to_string())?;
        let path = resolve(self.base, &self.item["x"]["f64le_file"]);
        let bytes = std::fs::read(&path)
            .map_err(|error| format!("{}: {} is unreadable: {error}", self.id, path.display()))?;
        if matrix_bytes(rows, cols) != Some(bytes.len()) {
            return Err(format!(
                "{}: {} holds {} bytes, not {rows}x{cols} binary64",
                self.id,
                path.display(),
                bytes.len()
            ));
        }
        if Some(sha256_hex(&bytes).as_str()) != self.item["x"]["sha256"].as_str() {
            return Err(format!(
                "{}: {} differs from its declared sha256",
                self.id,
                path.display()
            ));
        }
        Ok(ProcedureChartSource {
            sample_ids: serde_json::from_value(self.item["sample_ids"].clone())
                .map_err(|e| e.to_string())?,
            x: bytes
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
                .collect(),
            cols,
            axis: None,
        })
    }

    fn params(&self) -> BTreeMap<String, Value> {
        serde_json::from_value(self.item["params"].clone()).unwrap_or_default()
    }

    /// The exact reference DSL text with only the chart controller id replaced.
    fn recipe(&self) -> Result<String, String> {
        let text = self.item["dsl_text"].as_str().unwrap_or_default();
        let dsl: Value = serde_json::from_str(text)
            .map_err(|error| format!("{}: dsl_text: {error}", self.id))?;
        let controllers = dsl["steps"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|step| {
                step.pointer("/metadata/controller_id")
                    .and_then(Value::as_str)
            })
            .collect::<std::collections::BTreeSet<_>>();
        let [Some(reference)] = controllers.into_iter().collect::<Vec<_>>()[..] else {
            return Err(format!(
                "{}: the reference DSL must name one chart controller",
                self.id
            ));
        };
        let literal = serde_json::to_string(reference).map_err(|e| e.to_string())?;
        if !text.contains(&literal) {
            return Err(format!(
                "{}: the reference DSL text does not carry its controller id literally",
                self.id
            ));
        }
        let replaced = text.replace(
            &literal,
            &serde_json::to_string(METHODS_PROCEDURE_CHART_CONTROLLER_ID).unwrap(),
        );
        let host: Value = serde_json::from_str(&replaced).map_err(|e| e.to_string())?;
        let declaration = host.pointer("/steps/0/terminal_procedures/0");
        let params = serde_json::from_value::<BTreeMap<String, Value>>(
            declaration
                .and_then(|d| d.get("params"))
                .cloned()
                .unwrap_or_else(|| json!({})),
        )
        .unwrap_or_default();
        if declaration
            .and_then(|d| d.get("operator"))
            .and_then(Value::as_str)
            != Some(&format!("n4m:{}", self.method))
            || !same_params(&params, &self.params())
        {
            return Err(format!(
                "{}: the reference DSL does not declare n4m:{} with the archived parameters",
                self.id, self.method
            ));
        }
        Ok(replaced)
    }

    fn envelope_text(&self) -> String {
        self.item["envelope_text"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| self.item["envelope"].to_string())
    }

    fn scope(&self) -> String {
        scope_of(self.id)
    }
}

/// Parameter equality as JSON numbers: `1` and `1.0` are the same parameter.
fn same_params(left: &BTreeMap<String, Value>, right: &BTreeMap<String, Value>) -> bool {
    fn same(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Number(x), Value::Number(y)) => {
                x.as_f64().map(f64::to_bits) == y.as_f64().map(f64::to_bits)
            }
            (Value::Array(x), Value::Array(y)) => {
                x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b))
            }
            (Value::Object(x), Value::Object(y)) => {
                x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
            }
            _ => a == b,
        }
    }
    left.len() == right.len()
        && left
            .iter()
            .all(|(k, v)| right.get(k).is_some_and(|w| same(v, w)))
}

fn outputs_of(value: &Value) -> Option<Vec<dag::ProcedureOutput>> {
    serde_json::from_value(value.clone()).ok()
}

fn refused(case: &Case<'_>, error: impl std::fmt::Display, source: &str) -> Value {
    let mut text = error.to_string();
    text.truncate(4000);
    json!({"id": case.id, "method": case.method, "status": "refused", "refusal": text,
        "refusal_source": source, "outputs": null, "result_fingerprint": null, "record_fingerprint": null,
        "package_fingerprint": null, "input_data_identity_fingerprints": null, "checks": null,
        "sealed_chart": null, "elapsed_ms": null})
}

fn error_source(error: &ProcedureChartError) -> &'static str {
    match error {
        ProcedureChartError::Input(_) => "input_contract",
        ProcedureChartError::Owner(_) => "owner",
    }
}

fn identity_fingerprints(record: &dag::InitialRefitProcedureRecord) -> Vec<String> {
    record
        .input_data_identities
        .iter()
        .map(|identity| identity.identity_fingerprint.clone())
        .collect()
}

fn reference_report(case: &Case<'_>, run: &ProcedureChartRun) -> Value {
    let reference = case.item.get("python_reference");
    json!({
        "python_reference_present": reference.is_some(),
        "python_reference_refusal": if reference.is_some() { Value::Null } else {
            case.item.get("python_refusal").cloned().unwrap_or(Value::Null) },
        "python_record_fingerprint": reference.and_then(|r| r.get("record_fingerprint")),
        "python_record_fingerprint_equal": reference.map(|r| r["record_fingerprint"].as_str()
            == Some(run.record.record_fingerprint.as_str())),
    })
}

fn case_result(case: &Case<'_>, run: &ProcedureChartRun, extra: Value) -> Value {
    let result = &run.record.procedure_results[0];
    let package: Value = serde_json::from_str(&run.package_json).unwrap_or_default();
    let mut value = json!({
        "id": case.id, "method": case.method, "status": "measured", "refusal": null, "refusal_source": null,
        "outputs": result.outputs, "result_fingerprint": result.result_fingerprint,
        "record_fingerprint": run.record.record_fingerprint, "package_fingerprint": package["package_fingerprint"],
        "input_data_identity_fingerprints": identity_fingerprints(&run.record), "sample_ids": result.sample_ids,
        "controller_version": run.runtime.controller_version, "effective_input": run.effective_input,
    });
    if let (Some(object), Value::Object(extra)) = (value.as_object_mut(), extra) {
        object.extend(extra);
    }
    value
}

fn fit_free(run: &ProcedureChartRun, phase: &str) -> bool {
    let package: Value = serde_json::from_str(&run.package_json).unwrap_or_default();
    let empty = |key: &str| match &package[key] {
        Value::Array(items) => items.is_empty(),
        Value::Object(items) => items.is_empty(),
        Value::Null => true,
        _ => false,
    };
    run.calls.len() == 1
        && run.calls[0].phase == phase
        && [
            "outputs",
            "artifacts",
            "raw_artifact_payloads",
            "data_identities",
        ]
        .into_iter()
        .all(empty)
}

/// Rows of `source` in the order of `ids`.
fn rows_in_order(source: &ProcedureChartSource, ids: &[dag::SampleId]) -> Option<Vec<f64>> {
    let position: BTreeMap<&str, usize> = source
        .sample_ids
        .iter()
        .enumerate()
        .map(|(row, id)| (id.as_str(), row))
        .collect();
    let mut rows = Vec::with_capacity(ids.len() * source.cols);
    for id in ids {
        let row = *position.get(id.as_str())?;
        rows.extend_from_slice(&source.x[row * source.cols..(row + 1) * source.cols]);
    }
    Some(rows)
}

fn predict_replay(
    case: &Case<'_>,
    admitted: &[String],
    source: &ProcedureChartSource,
    run: &ProcedureChartRun,
) -> Result<bool, ProcedureChartError> {
    let envelope: Value = serde_json::from_str(&case.envelope_text()).unwrap_or_default();
    let cohort = json!({"role": "inference", "relations": envelope["coordinator_relations"], "target_names": ["y"],
        "data_content_fingerprint": envelope["data_content_fingerprint"], "target_content_fingerprint": null});
    let replay = replay_procedure_charts(
        &run.package_json,
        &cohort.to_string(),
        source,
        Some(&format!("run:{}.predict", run.record.package_id)),
    )?;
    let [replayed] = &replay.outcome.procedure_results[..] else {
        return Ok(false);
    };
    let Some(rows) = rows_in_order(source, &replayed.sample_ids) else {
        return Ok(false);
    };
    let direct = run_n4m_procedure(
        admitted,
        &format!("n4m:{}", case.method),
        &case.params(),
        &rows,
        replayed.sample_ids.len(),
        source.cols,
    )?;
    let mut replay_ids: Vec<&str> = replayed.sample_ids.iter().map(|id| id.as_str()).collect();
    let mut source_ids: Vec<&str> = source.sample_ids.iter().map(String::as_str).collect();
    replay_ids.sort_unstable();
    source_ids.sort_unstable();
    Ok(replay.calls.len() == 1
        && replay.calls[0].phase == "PREDICT"
        && replayed.phase == dag::Phase::Predict
        && replay_ids == source_ids
        && replayed.outputs == direct)
}

fn run_case(case: &Case<'_>, admitted: &[String], seal_dir: &Path) -> Value {
    let (source, dsl) = match case
        .source()
        .and_then(|source| Ok((source, case.recipe()?)))
    {
        Ok(parts) => parts,
        Err(error) => return refused(case, error, "input_contract"),
    };
    let scope = case.scope();
    let package_id = case.item["package_id"].as_str().map_or_else(
        || format!("package:qualification.rust.{scope}"),
        str::to_owned,
    );
    let envelope = case.envelope_text();
    let started = Instant::now();
    let run = match run_procedure_charts(
        ProcedureChartRecipe {
            dsl_json: &dsl,
            training_envelope_json: &envelope,
            training_sample_ids: &source.sample_ids,
            package_id: &package_id,
        },
        &source,
    ) {
        Ok(run) => run,
        Err(error) => return refused(case, &error, error_source(&error)),
    };
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    let result = &run.record.procedure_results[0];
    let direct = run_n4m_procedure(
        admitted,
        &format!("n4m:{}", case.method),
        &case.params(),
        &source.x,
        source.sample_ids.len(),
        source.cols,
    );
    let reference = case.item.get("python_reference");
    let mut checks = json!({
        "fit_free": fit_free(&run, "REFIT"),
        "direct_methods_equal": direct.as_ref().is_ok_and(|direct| *direct == result.outputs),
        "python_reference_outputs_equal": reference.map(|r| outputs_of(&r["outputs"]).as_ref() == Some(&result.outputs)),
        "python_result_fingerprint_equal": reference.map(|r| r["result_fingerprint"].as_str()
            == Some(result.result_fingerprint.as_str())),
        "python_input_identities_equal": reference.map(|r| serde_json::from_value::<Vec<String>>(
            r["input_data_identity_fingerprints"].clone()).ok() == Some(identity_fingerprints(&run.record))),
        "predict_replay_in_cohort_order_equal_direct": null,
    });
    match predict_replay(case, admitted, &source, &run) {
        Ok(equal) => checks["predict_replay_in_cohort_order_equal_direct"] = json!(equal),
        Err(error) => return refused(case, format!("PREDICT replay refused: {error}"), "owner"),
    }
    let identity: OwnerIdentity =
        match serde_json::from_value(case.item["dataset_identity"].clone()) {
            Ok(identity) => identity,
            Err(error) => {
                return refused(case, format!("dataset_identity: {error}"), "input_contract")
            }
        };
    let sealed = seal_procedure_chart_results(
        &run,
        &[ProcedureChartInput {
            id: "dataset".into(),
            identity,
        }],
        BUDGET,
    )
    .and_then(|bytes| {
        let opened = open_procedure_chart_results(&bytes, BUDGET)?;
        checks["sealed_record_equals_run_record"] = json!(opened.record_json == run.record_json);
        let path = seal_dir.join(format!("{scope}.n4a"));
        std::fs::write(&path, &bytes)
            .map_err(|error| ProcedureChartError::Owner(error.to_string()))?;
        Ok(json!({"path": path, "sha256": sha256_hex(&bytes), "bytes": bytes.len()}))
    });
    let sealed = match sealed {
        Ok(sealed) => sealed,
        Err(error) => return refused(case, format!("sealing refused: {error}"), "owner"),
    };
    case_result(
        case,
        &run,
        json!({"checks": checks, "reference": reference_report(case, &run),
        "sealed_chart": sealed, "elapsed_ms": elapsed}),
    )
}

fn replay_case(case: &Case<'_>) -> Value {
    let source = match case.source() {
        Ok(source) => source,
        Err(error) => return refused(case, error, "input_contract"),
    };
    let path = resolve(case.base, &case.item["sealed_chart"]);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return refused(
                case,
                format!("{}: {error}", path.display()),
                "input_contract",
            )
        }
    };
    let digest = sha256_hex(&bytes);
    if let Some(expected) = case.item["sealed_chart_sha256"].as_str() {
        if expected != digest {
            return refused(
                case,
                format!(
                    "{} is not the sealed chart of the evidence (sha256 {digest})",
                    path.display()
                ),
                "input_contract",
            );
        }
    }
    let started = Instant::now();
    let (archived, fresh) = match reproduce_procedure_chart_results(&bytes, &source, BUDGET) {
        Ok(parts) => parts,
        Err(error) => return refused(case, &error, error_source(&error)),
    };
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    let stored = dag::InitialRefitProcedureRecord::from_json(&archived.record_json);
    let Ok(stored) = stored else {
        return refused(case, "the archived record does not parse", "owner");
    };
    let stored_result = &stored.procedure_results[0];
    let fresh_result = &fresh.record.procedure_results[0];
    let dataset = case.item["dataset_identity"]["fingerprint"]
        .as_str()
        .unwrap_or_default();
    let referenced = archived
        .inputs
        .iter()
        .any(|input| input.identity.fingerprint == dataset);
    let reference = case.item.get("python_reference");
    case_result(
        case,
        &fresh,
        json!({
            "checks": {
                "fit_free": fit_free(&fresh, "REFIT"),
                "reproduces_archived_result": fresh_result.result_fingerprint == stored_result.result_fingerprint
                    && fresh_result.outputs == stored_result.outputs && referenced
                    && fresh.effective_input == archived.effective_input,
                "python_reference_outputs_equal": reference.map(|r| outputs_of(&r["outputs"]).as_ref() == Some(&fresh_result.outputs)),
                "python_result_fingerprint_equal": reference.map(|r| r["result_fingerprint"].as_str()
                    == Some(fresh_result.result_fingerprint.as_str())),
            },
            "reference": reference_report(case, &fresh),
            "sealed_chart": {"path": path, "sha256": digest, "bytes": bytes.len()},
            "replay": {
                "validated_as_reproduction": true,
                "archived_result_fingerprint": stored_result.result_fingerprint,
                "fresh_result_fingerprint": fresh_result.result_fingerprint,
                "archived_record_fingerprint": stored.record_fingerprint,
                "fresh_record_fingerprint": fresh.record.record_fingerprint,
                "archived_package_id": stored.package_id, "fresh_package_id": fresh.record.package_id,
                "archived_inputs_reference_the_dataset_identity": referenced,
                "archived_effective_input": archived.effective_input,
                "fresh_effective_input": fresh.effective_input,
            },
            "elapsed_ms": elapsed,
        }),
    )
}

fn execute(request: &Value, base: &Path) -> Result<Value, Failure> {
    let runtime = pin_runtime(&request["runtime"], base)?;
    let admitted = admitted_procedures().map_err(|error| Failure::Runtime(error.to_string()))?;
    let mode = request["mode"].as_str().unwrap_or_default();
    let seal_dir = resolve(base, &request["seal_dir"]);
    if mode == "run" {
        std::fs::create_dir_all(&seal_dir).map_err(|error| {
            Failure::Request(format!("seal_dir {}: {error}", seal_dir.display()))
        })?;
    }
    let cases = request["cases"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|item| {
            let case = Case {
                item,
                id: item["id"].as_str().unwrap_or_default(),
                method: item["method"].as_str().unwrap_or_default(),
                base,
            };
            if mode == "run" {
                run_case(&case, &admitted, &seal_dir)
            } else {
                replay_case(&case)
            }
        })
        .collect::<Vec<_>>();
    let measured = cases
        .iter()
        .filter(|case| case["status"] == "measured")
        .count();
    let mut runtime = runtime;
    runtime["admitted_procedures"] = json!(admitted);
    Ok(
        json!({"schema": RESULT_SCHEMA, "mode": mode, "runtime": runtime, "cases": cases,
        "summary": {"cases": cases.len(), "measured": measured, "refused": cases.len() - measured}}),
    )
}

fn main() {
    std::process::exit(run());
}

fn run() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (request_path, out) = match &args[..] {
        [flag_a, a, flag_b, b] if flag_a == "--request" && flag_b == "--out" => {
            (a.clone(), b.clone())
        }
        [flag_b, b, flag_a, a] if flag_a == "--request" && flag_b == "--out" => {
            (a.clone(), b.clone())
        }
        _ => {
            eprintln!("invalid request: usage: --request REQ.json --out RES.json");
            return 2;
        }
    };
    let request_path = PathBuf::from(request_path);
    let base = std::fs::canonicalize(&request_path)
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let request = std::fs::read_to_string(&request_path)
        .map_err(|error| Failure::Request(error.to_string()))
        .and_then(|text| {
            serde_json::from_str::<Value>(&text)
                .map_err(|error| Failure::Request(error.to_string()))
        })
        .and_then(|request| validate_request(&request).map(|()| request));
    let request = match request {
        Ok(request) => request,
        Err(Failure::Request(message) | Failure::Runtime(message)) => {
            eprintln!("invalid request: {message}");
            return 2;
        }
    };
    let (body, status) = match execute(&request, &base) {
        Ok(result) => (result, 0),
        Err(Failure::Request(message)) => {
            eprintln!("invalid request: {message}");
            (
                json!({"schema": RESULT_SCHEMA, "mode": request["mode"], "refused_run": message, "cases": []}),
                2,
            )
        }
        Err(Failure::Runtime(message)) => {
            eprintln!("runtime refused: {message}");
            (
                json!({"schema": RESULT_SCHEMA, "mode": request["mode"], "refused_run": message, "cases": []}),
                3,
            )
        }
    };
    match serde_json::to_string_pretty(&body) {
        Ok(text) if std::fs::write(&out, format!("{text}\n")).is_ok() => status,
        _ => {
            eprintln!("driver failure: cannot write {out}");
            4
        }
    }
}

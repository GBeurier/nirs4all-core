//! Core Rust host driver for chart procedures with input roles (`y`,
//! row-paired `labels`/`groups`).
//!
//! A scientific qualification example, not part of the published `nirs4all`
//! command line: `cargo build -p nirs4all --example nirs4all-procedure-chart-roles`
//! (add `--no-default-features --features methods-linked` with `N4M_LIB_DIR`
//! for the linked runtime).
//!
//! One process runs every case of one request through
//! [`run_procedure_charts_with_roles`]: DAG-ML plan, initial full refit with
//! the role inputs, fit-free package and results-only record, with the
//! Methods typed procedure call of the runtime this build reaches. The driver
//! computes no number and converts no value: binary64 rows and targets and
//! int64 operands are read from exact little-endian files bound by SHA-256.
//!
//! ```text
//! target/<profile>/examples/nirs4all-procedure-chart-roles --request REQ.json --out RES.json
//! ```
//!
//! Request (`n4m.core-rust-procedure-chart-roles-request.v1`):
//! - `runtime`: `{ methods_library, expect: { library_sha256, controller_version? } }`.
//!   A dynamic build attests and loads `methods_library`; a linked build accepts
//!   it only when it names the image the system loader mapped.
//! - `cases[]`: `{ id, dsl_text, envelope_text, training_sample_ids, package_id,
//!   procedure_references_text, x: { sample_ids, cols, f64le_file, sha256 },
//!   targets?: { sample_ids, cols, f64le_file, sha256 },
//!   paired: { <port>: { sample_ids, i64le_file, sha256 } },
//!   references?: { <port>: { sample_ids, cols, f64le_file, sha256 } },
//!   reference_procedures?: string[],
//!   reproduce?: { record_text, package_text } }`.
//!   With `reproduce`, the fresh record must validate as an exact reproduction
//!   of the stored record against its package (DAG-ML), else the case is refused.
//!
//! Relative paths are relative to the request file. Result schema
//! `n4m.core-rust-procedure-chart-roles-result.v1`. Exit status: 0 the run
//! completed (cases may be refused), 2 invalid request, 3 runtime refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use nirs4all::procedure_charts::{
    procedure_chart_runtime, run_procedure_charts_with_references, run_procedure_charts_with_roles,
    validate_procedure_chart_record, ProcedureChartPairedSource, ProcedureChartRecipe,
    ProcedureChartReferenceInputs, ProcedureChartRoleInputs, ProcedureChartSource,
    ProcedureChartTargets, METHODS_PROCEDURE_CHART_CONTROLLER_ID,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const REQUEST_SCHEMA: &str = "n4m.core-rust-procedure-chart-roles-request.v1";
const RESULT_SCHEMA: &str = "n4m.core-rust-procedure-chart-roles-result.v1";

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("`{key}` must be a string"))
}

fn ids(value: &Value, key: &str) -> Result<Vec<String>, String> {
    serde_json::from_value(value.get(key).cloned().unwrap_or(Value::Null))
        .map_err(|error| format!("`{key}` must be a list of sample IDs: {error}"))
}

/// The exact bytes of a little-endian sidecar of `count` 8-byte values.
fn sidecar(base: &Path, value: &Value, file_key: &str, count: usize) -> Result<Vec<u8>, String> {
    let path = base.join(text(value, file_key)?);
    let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    if Some(bytes.len()) != count.checked_mul(8) || sha256_hex(&bytes) != text(value, "sha256")? {
        return Err(format!("{}: size or SHA-256 mismatch", path.display()));
    }
    Ok(bytes)
}

fn f64_rows(base: &Path, value: &Value) -> Result<(Vec<String>, Vec<f64>, usize), String> {
    let sample_ids = ids(value, "sample_ids")?;
    let cols = value.get("cols").and_then(Value::as_u64).unwrap_or(0) as usize;
    let count = sample_ids
        .len()
        .checked_mul(cols)
        .ok_or("row count overflow")?;
    let bytes = sidecar(base, value, "f64le_file", count)?;
    let rows = bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("8 bytes")))
        .collect();
    Ok((sample_ids, rows, cols))
}

fn pin_runtime(runtime: &Value, base: &Path) -> Result<Value, String> {
    let library: PathBuf = base.join(text(runtime, "methods_library")?);
    let expected = runtime["expect"]["library_sha256"]
        .as_str()
        .unwrap_or_default();
    nirs4all::preflight_methods_archive_v2_library(&library, expected)
        .map_err(|error| format!("libn4m `{}` refused: {error}", library.display()))?;
    let identity = procedure_chart_runtime().map_err(|error| error.to_string())?;
    if identity.library_sha256 != expected {
        return Err(format!(
            "the executing libn4m sha256 {} is not the expected {expected}",
            identity.library_sha256
        ));
    }
    if let Some(wanted) = runtime["expect"]
        .get("controller_version")
        .and_then(Value::as_str)
    {
        if wanted != identity.controller_version {
            return Err(format!(
                "the loaded Methods runtime is {}, not {wanted}",
                identity.controller_version
            ));
        }
    }
    let driver = std::env::current_exe().ok().and_then(|path| {
        std::fs::read(&path)
            .ok()
            .map(|bytes| json!({"path": path, "sha256": sha256_hex(&bytes)}))
    });
    Ok(json!({
        "linkage": identity.linkage, "methods": identity, "controller_version": identity.controller_version,
        "controller_id": METHODS_PROCEDURE_CHART_CONTROLLER_ID,
        "core_crate_version": env!("CARGO_PKG_VERSION"), "driver": driver,
    }))
}

fn run_case(base: &Path, case: &Value) -> Result<Value, String> {
    let (sample_ids, x, cols) = f64_rows(base, &case["x"])?;
    let axis = case
        .get("axis")
        .map(|value| {
            sidecar(base, value, "f64le_file", cols).map(|bytes| {
                bytes
                    .chunks_exact(8)
                    .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("8 bytes")))
                    .collect()
            })
        })
        .transpose()?;
    let source = ProcedureChartSource {
        sample_ids,
        x,
        cols,
        axis,
    };
    let targets = match case.get("targets") {
        Some(value) if !value.is_null() => {
            let (sample_ids, y, cols) = f64_rows(base, value)?;
            Some(ProcedureChartTargets {
                sample_ids,
                y,
                cols,
            })
        }
        _ => None,
    };
    let mut paired = BTreeMap::new();
    for (port, value) in case["paired"]
        .as_object()
        .ok_or("`paired` must be an object")?
    {
        let sample_ids = ids(value, "sample_ids")?;
        let bytes = sidecar(base, value, "i64le_file", sample_ids.len())?;
        let values = bytes
            .chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8 bytes")))
            .collect();
        paired.insert(
            port.clone(),
            ProcedureChartPairedSource { sample_ids, values },
        );
    }
    let training_sample_ids = ids(case, "training_sample_ids")?;
    let recipe = ProcedureChartRecipe {
        dsl_json: text(case, "dsl_text")?,
        training_envelope_json: text(case, "envelope_text")?,
        training_sample_ids: &training_sample_ids,
        package_id: text(case, "package_id")?,
    };
    let roles = ProcedureChartRoleInputs {
        procedure_references_json: text(case, "procedure_references_text")?,
        targets: targets.as_ref(),
        paired: &paired,
    };
    let run = if let Some(references) = case.get("references") {
        let mut sources = BTreeMap::new();
        for (port, value) in references
            .as_object()
            .ok_or("`references` must be an object")?
        {
            let (sample_ids, x, cols) = f64_rows(base, value)?;
            sources.insert(
                port.clone(),
                ProcedureChartSource {
                    sample_ids,
                    x,
                    cols,
                    axis: None,
                },
            );
        }
        let operators = ids(case, "reference_procedures")?
            .into_iter()
            .collect::<BTreeSet<_>>();
        run_procedure_charts_with_references(
            recipe,
            &source,
            roles,
            ProcedureChartReferenceInputs {
                sources: &sources,
                operators: &operators,
            },
        )
    } else {
        run_procedure_charts_with_roles(recipe, &source, roles)
    }
    .map_err(|error| error.to_string())?;
    let mut out = json!({
        "record_json": run.record_json, "package_json": run.package_json,
        "controller_manifests_json": run.controller_manifests_json,
        "effective_input": run.effective_input, "calls": run.calls,
    });
    if let Some(stored) = case.get("reproduce").filter(|value| !value.is_null()) {
        validate_procedure_chart_record(
            text(stored, "record_text")?,
            Some(text(stored, "package_text")?),
            Some(&run.record_json),
        )
        .map_err(|error| error.to_string())?;
        out["reproduced"] = json!(true);
    }
    Ok(out)
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let (Some(request), Some(out)) = (
        args.iter()
            .position(|a| a == "--request")
            .and_then(|i| args.get(i + 1)),
        args.iter()
            .position(|a| a == "--out")
            .and_then(|i| args.get(i + 1)),
    ) else {
        eprintln!("usage: nirs4all-procedure-chart-roles --request REQ.json --out RES.json");
        std::process::exit(2);
    };
    let request_path = PathBuf::from(request);
    let base = request_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let request: Value = match std::fs::read(&request_path)
        .map_err(|error| error.to_string())
        .and_then(|bytes| {
            serde_json::from_slice::<Value>(&bytes).map_err(|error| error.to_string())
        }) {
        Ok(value) if value.get("schema") == Some(&json!(REQUEST_SCHEMA)) => value,
        Ok(_) => {
            eprintln!("request schema must be {REQUEST_SCHEMA}");
            std::process::exit(2);
        }
        Err(error) => {
            eprintln!("invalid request: {error}");
            std::process::exit(2);
        }
    };
    let runtime = match pin_runtime(&request["runtime"], &base) {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("runtime refused: {error}");
            std::process::exit(3);
        }
    };
    let mut cases = serde_json::Map::new();
    for case in request["cases"].as_array().into_iter().flatten() {
        let id = case["id"].as_str().unwrap_or_default().to_owned();
        let result = run_case(&base, case).unwrap_or_else(|error| json!({"refused": error}));
        cases.insert(id, result);
    }
    let result = json!({"schema": RESULT_SCHEMA, "runtime": runtime, "cases": cases});
    if let Err(error) = std::fs::write(out, serde_json::to_vec_pretty(&result).expect("JSON")) {
        eprintln!("cannot write {out}: {error}");
        std::process::exit(2);
    }
}

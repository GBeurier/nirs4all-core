//! One catalog fixture on stdin, independent native and public SDK cells on stdout.
use n4m::{
    roles::{self, Estimator, FitInputs, ParamValue, Params},
    Context, MatrixRef,
};
use serde_json::{json, Value};
use std::error::Error;

type Output = Result<Value, Box<dyn Error>>;

// The fixture supplies independent direct binding arguments for each fit.
// No controller, manifest lowering or provider projection is reused here.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Direct {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    first_uses_y: bool,
    probe: Vec<Vec<f64>>,
    sample_ids: Vec<String>,
    sample_weight: Option<Vec<f64>>,
    groups: Option<Vec<i64>>,
    feature_groups: Option<Vec<i64>>,
    blocks: Option<Vec<i64>>,
    axis: Option<Vec<f64>>,
    target_domain: Option<Vec<Vec<f64>>>,
    fold_ids: Option<Vec<i64>>,
    external_parameter: Option<Vec<f64>>,
    draws: Option<Vec<Vec<f64>>>,
}

fn direct(case: &Value, data: Direct) -> Output {
    let Direct {
        mut x,
        y,
        mut probe,
        sample_ids,
        ..
    } = data;
    let labels: Vec<_> = y.iter().map(|v| *v as i64).collect();
    let ctx = Context::new()?;
    for (i, step) in case["pipeline"]["steps"]
        .as_array()
        .ok_or("steps")?
        .iter()
        .enumerate()
    {
        let id = step["method_id"].as_str().ok_or("method_id")?;
        let mut params = Params::new(&ctx, id)?;
        for (key, value) in step["params"].as_object().ok_or("params")? {
            let param = match value {
                Value::Bool(v) => ParamValue::Bool(*v),
                Value::String(v) => ParamValue::Enum(v.clone()),
                Value::Array(_) => ParamValue::IntArray(serde_json::from_value(value.clone())?),
                _ if value.is_i64() => ParamValue::Int(value.as_i64().unwrap()),
                _ => ParamValue::Double(value.as_f64().ok_or("expected scalar")?),
            };
            params.set(key, &param)?;
        }
        let flat = x.concat();
        let view = || MatrixRef::row_major(&flat, x.len(), x[0].len());
        let mut inputs = FitInputs::new(view()?);
        if step["role"] == "classifier" {
            inputs = inputs.labels(&labels);
        } else if i > 0 || data.first_uses_y {
            inputs = inputs.y(MatrixRef::row_major(&y, x.len(), 1)?);
        }
        let target = data.target_domain.as_ref().map(|rows| rows.concat());
        let draws = data
            .draws
            .as_ref()
            .map(|calls| calls.iter().map(Vec::as_slice).collect::<Vec<_>>());
        if i == 0 {
            if let Some(v) = &data.sample_weight {
                inputs = inputs.sample_weight(v);
            }
            if let Some(v) = &data.groups {
                inputs = inputs.groups(v);
            }
            if let Some(v) = &data.feature_groups {
                inputs = inputs.feature_groups(v);
            }
            if let Some(v) = &data.blocks {
                inputs = inputs.blocks(v);
            }
            if let Some(v) = &data.axis {
                inputs = inputs.axis(v);
            }
            if let (Some(v), Some(rows)) = (&target, &data.target_domain) {
                inputs = inputs.x_target(MatrixRef::row_major(v, rows.len(), rows[0].len())?);
            }
            if let Some(v) = &data.fold_ids {
                inputs = inputs.fold_ids(v);
            }
            if let Some(v) = &data.external_parameter {
                inputs = inputs.external_parameter(v);
            }
            if let Some(v) = &draws {
                inputs = inputs.draws(v);
            }
        }
        let probe_data = probe.concat();
        let test = MatrixRef::row_major(&probe_data, probe.len(), probe[0].len())?;
        let mut estimator = Estimator::new(&ctx, id, Some(&params))?;
        estimator.fit(&ctx, &inputs)?;
        if step["role"] == "transformer" || step["role"] == "selector" {
            let scored = estimator.transform(&ctx, test)?;
            probe = scored.data.chunks(scored.cols).map(Vec::from).collect();
            let out = estimator.transform(&ctx, view()?)?;
            x = out.data.chunks(out.cols).map(Vec::from).collect();
        } else {
            let values = if step["role"] == "classifier" {
                estimator
                    .predict_labels(&ctx, test)?
                    .into_iter()
                    .map(|v| vec![v as f64])
                    .collect::<Vec<_>>()
            } else {
                let out = estimator.predict(&ctx, test)?;
                out.data.chunks(out.cols).map(Vec::from).collect()
            };
            return Ok(json!({"sample_ids":sample_ids,"values":values}));
        }
    }
    Err("missing model".into())
}

fn cell(operation: impl FnOnce() -> Output) -> Value {
    let start = std::time::Instant::now();
    let mut cell = match operation() {
        Ok(output) => json!({"status":"pass","output":output}),
        Err(e) => json!({"status":"fail","reason":e.to_string()}),
    };
    cell["elapsed_ns"] = json!(start.elapsed().as_nanos());
    cell
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::path::PathBuf::from(std::env::var("NIRS4ALL_METHODS_LIB")?);
    let runtime = nirs4all::methods::configure_methods_runtime_for_source(&path)?;
    if std::env::args().nth(1).as_deref() == Some("--manifest") {
        let mut manifest: Value = serde_json::from_str(&roles::manifest_json()?)?;
        let identity = runtime.identity()?;
        manifest["build"] = json!({"version":identity.version,"revision":identity.git_revision,"info":identity.build_info,"linkage":identity.linkage});
        println!("{manifest}");
        return Ok(());
    }
    let input: Value = serde_json::from_reader(std::io::stdin())?;
    if input["schema_version"] != 1 {
        return Err("unknown runner version".into());
    }
    let case = &input["request"];
    let cli = cell(|| {
        let fits: Vec<Direct> = serde_json::from_value(input["direct"].clone())?;
        let results = fits
            .into_iter()
            .map(|data| direct(case, data))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!(results))
    });
    let n4a = cell(|| {
        let record = nirs4all::pipeline_workflow::run_pipeline(case, "spectra", &path, "catalog")?;
        let result = &record["training_outcome"]["outputs"][0]["predictions"][0];
        if result["partition"] != "final" {
            return Err("missing refit".into());
        }
        let oof = &record["training_outcome"]["oof_averages"][0]["predictions"];
        let ids = oof["unit_ids"]
            .as_array()
            .ok_or("missing OOF")?
            .iter()
            .map(|u| &u["id"])
            .collect::<Vec<_>>();
        Ok(
            json!([{"sample_ids":result["sample_ids"],"values":result["values"]},{"sample_ids":ids,"values":oof["values"]}]),
        )
    });
    println!(
        "{}",
        json!({"schema_version":1,"fixture":input["fixture"],"cli":cli,"n4a":n4a})
    );
    Ok(())
}

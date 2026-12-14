//! One catalog fixture on stdin, independent native and public SDK cells on stdout.
use n4m::{
    roles::{self, Estimator, FitInputs, ParamValue, Params},
    Context, MatrixRef,
};
use serde_json::{json, Value};
use std::error::Error;

type Output = Result<Value, Box<dyn Error>>;

fn direct(case: &Value) -> Output {
    let source = &case["dataset"]["dataset"];
    let mut x: Vec<Vec<f64>> =
        serde_json::from_value(source["sources"][0]["array"]["values"].clone())?;
    let y: Vec<f64> = serde_json::from_value(source["y"]["values"].clone())?;
    let labels: Vec<_> = y.iter().map(|v| *v as i64).collect();
    let ctx = Context::new()?;
    for step in case["pipeline"]["steps"].as_array().ok_or("steps")? {
        let id = step["method_id"].as_str().ok_or("method_id")?;
        let mut params = Params::new(&ctx, id)?;
        for (key, value) in step["params"].as_object().ok_or("params")? {
            let param = match value {
                Value::Bool(v) => ParamValue::Bool(*v),
                Value::String(v) => ParamValue::Enum(v.clone()),
                _ if value.is_i64() => ParamValue::Int(value.as_i64().unwrap()),
                _ => ParamValue::Double(value.as_f64().ok_or("expected scalar")?),
            };
            params.set(key, &param)?;
        }
        let flat = x.concat();
        let view = || MatrixRef::row_major(&flat, x.len(), x[0].len());
        let mut inputs = FitInputs::new(view()?);
        match step["role"].as_str() {
            Some("regressor") => inputs = inputs.y(MatrixRef::row_major(&y, x.len(), 1)?),
            Some("classifier") => inputs = inputs.labels(&labels),
            Some("transformer") => {}
            _ => return Err("unsupported baseline role".into()),
        }
        let mut estimator = Estimator::new(&ctx, id, Some(&params))?;
        estimator.fit(&ctx, &inputs)?;
        if step["role"] == "transformer" {
            let out = estimator.transform(&ctx, view()?)?;
            x = out.data.chunks(out.cols).map(Vec::from).collect();
        } else {
            let values = if step["role"] == "classifier" {
                estimator
                    .predict_labels(&ctx, view()?)?
                    .into_iter()
                    .map(|v| vec![v as f64])
                    .collect::<Vec<_>>()
            } else {
                let out = estimator.predict(&ctx, view()?)?;
                out.data.chunks(out.cols).map(Vec::from).collect()
            };
            return Ok(json!({"sample_ids":source["sample_ids"],"values":values}));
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
    let _runtime = nirs4all::methods::configure_methods_runtime_for_source(&path)?;
    if std::env::args().nth(1).as_deref() == Some("--manifest") {
        println!("{}", roles::manifest_json()?);
        return Ok(());
    }
    let input: Value = serde_json::from_reader(std::io::stdin())?;
    if input["schema_version"] != 1 {
        return Err("unknown runner version".into());
    }
    let case = &input["request"];
    let cli = cell(|| direct(case));
    let n4a = cell(|| {
        let record = nirs4all::pipeline_workflow::run_pipeline(case, "spectra", &path, "catalog")?;
        let result = &record["training_outcome"]["outputs"][0]["predictions"][0];
        if result["partition"] != "final" {
            return Err("missing refit".into());
        }
        Ok(json!({"sample_ids":result["sample_ids"],"values":result["values"]}))
    });
    println!(
        "{}",
        json!({"schema_version":1,"fixture":input["fixture"],"cli":cli,"n4a":n4a})
    );
    Ok(())
}

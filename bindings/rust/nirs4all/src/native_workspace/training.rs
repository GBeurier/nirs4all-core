//! Keep DAG's validated training roots and its independent score facet.
//! No host controller or fitted-state decoder is involved.
use super::{identifier, insert, publish, requirement_nodes, Requirement, Result};
use crate::results::regular_file;
pub(super) use dag_ml_core::FACET_PREDICTOR_PACKAGE as PROFILE;
use rusqlite::Connection;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

pub(super) fn import(
    db: &mut Connection,
    root: &Path,
    outcome: &Path,
    package: &Path,
    mut requirements: Vec<Requirement>,
    inventories: Option<Vec<super::installation::Inventory>>,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    requirements.sort_by(|a, b| a.node.cmp(&b.node));
    let nodes = requirement_nodes(&requirements)?;
    let inventories = inventories
        .map(|items| super::installation::retain(&requirements, items))
        .transpose()?;
    regular_file(outcome)?;
    regular_file(package)?;
    let proofs = dag_ml_core::build_training_artifact_facets_from_bytes(
        &fs::read(outcome)?,
        &fs::read(package)?,
    )
    .map_err(|error| format!("invalid_training_pair: {error}"))?
    .context
    .owner_proofs;
    let result = proofs.get("result").ok_or("missing_training_outcome")?;
    let model = proofs.get("model").ok_or("missing_predictor_package")?;
    let score = proofs.get("score").ok_or("missing_score_set")?;
    let outcome = result
        .training_outcome()
        .ok_or("invalid_training_outcome")?;
    let package = model
        .predictor_package()
        .ok_or("invalid_predictor_package")?;
    let run_id = outcome.run_id.as_str();
    identifier(run_id)?;
    if nodes
        != package
            .predictor_node_ids
            .iter()
            .map(|n| n.as_str())
            .collect()
    {
        return Err("predictor_requirements_mismatch".into());
    }

    // Keep host claims separate from DAG's controller identities. No path
    // or launch authority is derived from these immutable declarations.
    let mut controllers = json!({});
    for node in &package.predictor_node_ids {
        let plan = &package.effective_plan.node_plans[node];
        controllers[node.as_str()] = json!({
            "controller_id":plan.controller_id, "controller_version":plan.controller_version,
        });
    }
    let mut members = json!({});
    for (name, proof) in [
        ("outcome", result),
        ("package", model),
        ("score_set", score),
    ] {
        publish(root, proof.original_bytes(), proof.raw_sha256())?;
        members[name] = json!({"sha256":proof.raw_sha256(), "content_type":proof.content_type()});
    }
    let mut entry = json!({
        "run_id": run_id, "profile": PROFILE, "sha256": model.raw_sha256(),
        "members": members, "outcome_id": outcome.outcome_id,
        "package_id": package.package_id, "package_fingerprint": package.package_fingerprint,
        "outcome_fingerprint": outcome.outcome_fingerprint,
        "training_request_fingerprint": outcome.training_request_fingerprint,
        "selected_variant_id": outcome.selected_variant_id,
        "selection_output_id": outcome.selection_output_id,
        "predictor_node_ids": package.predictor_node_ids, "controllers": controllers,
        "requirements": requirements, "prediction": "unavailable_controller"
    });
    if let Some(items) = inventories {
        entry["inventories"] = items;
    }
    let revision = insert(db, run_id, "run", entry.clone(), expected)?;
    Ok((revision, entry))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_workspace::{execute, SCHEMA};

    #[test]
    fn retain_exact_dag_roots_and_query_scores_alone() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/methods");
        let pair = fixtures.join("multi_output_target_claims/explain");
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("project");
        let call = |op: Value| {
            execute(
                &root,
                &json!({"schema":SCHEMA,"operation":op}).to_string(),
                None,
            )
        };
        call(json!({"name":"create","project_id":"history"})).unwrap();
        let requirement =
            |node| json!({"node":node,"runtime":"fixture","lock_sha256":"a".repeat(64)});
        let mut op = json!({
            "name":"import_training","outcome":pair.join("outcome.json"),"package":pair.join("package.json"),
            "requirements":[requirement("model:base"), requirement("model:second")]
        });
        let refused = |op| call(op).unwrap_err().to_string();
        assert_eq!(refused(op.clone()), "predictor_requirements_mismatch");
        op["requirements"]
            .as_array_mut()
            .unwrap()
            .push(requirement("transform:snv"));
        let mut bad = op.clone();
        bad["package"] = json!(fixtures.join("artifact_facets/native_role/predictor_package.json"));
        assert!(refused(bad).contains("invalid_training_pair"));
        let mut bad = op.clone();
        bad["requirements"][2] = requirement("model:base");
        assert_eq!(refused(bad), "invalid_requirement");

        let reply = call(op.clone()).unwrap();
        assert_eq!(reply["revision"], 1);
        let stale = json!({"schema":SCHEMA,"operation":op,"expected_revision":0});
        assert_eq!(
            execute(&root, &stale.to_string(), None)
                .unwrap_err()
                .to_string(),
            "revision_conflict"
        );
        op["requirements"].as_array_mut().unwrap().reverse();
        assert_eq!(call(op.clone()).unwrap(), reply);
        op["requirements"][0]["runtime"] = json!("changed");
        assert_eq!(refused(op), "identity_conflict");
        let entry = &reply["result"];
        let run = "run:probe.models-shared";
        assert_eq!(entry["run_id"], run);
        assert_eq!(
            call(json!({"name":"list"})).unwrap()["result"]["runs"],
            json!([entry])
        );
        assert_eq!(
            refused(json!({"name":"predict","artifact_id":run,"prediction_id":"p","dataset":{}})),
            "unavailable_controller"
        );
        let backup = temp.path().join("backup");
        call(json!({"name":"backup","destination":backup})).unwrap();
        let object = |name: &str| {
            root.join("objects")
                .join(entry["members"][name]["sha256"].as_str().unwrap())
        };
        for name in ["outcome", "package"] {
            let hash = entry["members"][name]["sha256"].as_str().unwrap();
            assert_eq!(
                fs::read(backup.join("objects").join(hash)).unwrap(),
                fs::read(pair.join(format!("{name}.json"))).unwrap()
            );
        }
        let target = temp.path().join("exported");
        let export = json!({"name":"export_run","run_id":run,"destination":target});
        call(export.clone()).unwrap();
        assert_eq!(
            fs::read(&target).unwrap(),
            fs::read(pair.join("package.json")).unwrap()
        );
        fs::remove_file(&target).unwrap();
        fs::write(object("package"), b"damaged").unwrap();
        assert_eq!(refused(export), "object_integrity");
        assert!(!target.exists());
        fs::remove_file(object("outcome")).unwrap();
        let outcome: Value =
            serde_json::from_slice(&fs::read(pair.join("outcome.json")).unwrap()).unwrap();
        let query = json!({"name":"query","run_id":run});
        let result = call(query.clone()).unwrap();
        for field in [
            "score_set",
            "selection_output_id",
            "selected_variant_id",
            "outcome_fingerprint",
        ] {
            assert_eq!(result["result"][field], outcome[field]);
        }
        let controller = &outcome["effective_plan"]["node_plans"]["model:base"];
        assert_eq!(
            entry["controllers"]["model:base"]["controller_id"],
            controller["controller_id"]
        );
        assert_eq!(
            entry["controllers"]["model:base"]["controller_version"],
            controller["controller_version"]
        );
        fs::write(object("score_set"), b"damaged").unwrap();
        assert_eq!(refused(query), "object_integrity");
    }
}

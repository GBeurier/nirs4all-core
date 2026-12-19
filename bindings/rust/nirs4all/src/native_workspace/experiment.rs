//! Keep the owner's closed experiment as a set of immutable members.
//! Only the original checked result view is needed for routine queries.
use super::{
    digest, identifier, insert_entry, is_digest, outside_workspace, parent_directory, publish_file,
    reference, Result,
};
use crate::results::{open_experiment_results, regular_file, RESULT_FILES};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

pub(super) const PROFILE: &str = "nirs4all.experiment.v1";
const INDEX: &str = "experiment.json";
const VIEW: &str = "result_view.json";
const MODEL: &str = "model.n4a";
const HOST_STATE: &str = "host_state";
const VARIANT: &str = "experiment_variant";

pub(super) fn variant_key(run_id: &str) -> String {
    format!("experiment/{run_id}")
}

pub(super) fn variant(db: &Connection, run_id: &str) -> Result<Option<Value>> {
    super::lookup_optional(db, &variant_key(run_id), VARIANT)
}

pub(super) fn select_export(db: &Connection, run_id: &str, hash: Option<&str>) -> Result<Value> {
    let first = super::lookup(db, run_id, "run")?;
    if !super::is_experiment(&first)? {
        return if hash.is_none() {
            Ok(first)
        } else {
            Err("unexpected_experiment_digest".into())
        };
    }
    let other = variant(db, run_id)?;
    match hash {
        None if other.is_some() => Err("experiment_choice_required".into()),
        None => Ok(first),
        Some(hash) if reference(&first)? == hash => Ok(first),
        Some(hash) => other
            .filter(|entry| entry["sha256"] == hash)
            .ok_or_else(|| "unknown_experiment".into()),
    }
}

fn members(with_model: bool) -> impl Iterator<Item = String> {
    [INDEX, VIEW]
        .into_iter()
        .chain(with_model.then_some(MODEL))
        .map(String::from)
        .chain(RESULT_FILES.map(|name| format!("results/{name}")))
}

/// The snapshot reader attests the source mapping. Core verifies the selected
/// native run and index independently before storing the association.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SnapshotOrigin {
    snapshot_sha256: String,
    sdk_run_id: String,
    run_id: String,
    experiment_sha256: String,
}

/// A host alone interprets the fitted state. Core binds its bytes to the
/// manifest and checks the declared producer against the selected ScoreSet.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct HostRefit {
    codec: String,
    sha256: String,
    controller_id: String,
    controller_version: String,
    requirement: super::Requirement,
}

impl HostRefit {
    fn retain(
        source: &Path,
        objects: &Path,
        verified: &crate::results::ExperimentResults,
    ) -> Result<Self> {
        if verified.model_archive.is_some() {
            return Err("ambiguous_experiment_model".into());
        }
        let state: Self = serde_json::from_value(verified.native.manifest["host_refit"].clone())?;
        identifier(&state.codec)?;
        identifier(&state.controller_id)?;
        identifier(&state.controller_version)?;
        super::requirement_nodes(std::slice::from_ref(&state.requirement))?;
        let reports = verified.native.score_set["reports"]
            .as_array()
            .ok_or("missing_score_reports")?;
        if !reports.iter().any(|r| {
            r["variant_id"] == verified.winner_variant_id
                && r["producer_node"] == state.requirement.node
                && r["partition"] == "final"
                && r["fold_id"].is_null()
        }) {
            return Err("host_refit_producer_mismatch".into());
        }
        if !is_digest(&state.sha256) {
            return Err("invalid_reference".into());
        }
        let file = source.join(HOST_STATE);
        regular_file(&file)?;
        super::copy_verified(&file, &objects.join(&state.sha256), &state.sha256, true)?;
        Ok(state)
    }
}

pub(super) fn import(
    db: &mut Connection,
    root: &Path,
    source: &Path,
    origin: Option<SnapshotOrigin>,
    host: bool,
    expected: Option<i64>,
) -> Result<(i64, Value)> {
    regular_file(&source.join(INDEX))?;
    let index = fs::read(source.join(INDEX))?;
    let declared: Value = serde_json::from_slice(&index)?;
    let objects = root.join("objects");
    let stage = tempfile::tempdir_in(&objects)?;
    fs::create_dir(stage.path().join("results"))?;
    let mut files = Vec::new();
    // Validate the very files we will publish, not a second read of mutable inputs.
    // Temporary hard links give the reader its fixed names without duplicating data.
    for name in members(!declared["model_archive"].is_null()) {
        let mut file = tempfile::NamedTempFile::new_in(&objects)?;
        if name == INDEX {
            use std::io::Write;
            file.write_all(&index)?;
        } else {
            let input = source.join(&name);
            regular_file(&input)?;
            std::io::copy(&mut fs::File::open(input)?, &mut file)?;
        }
        fs::hard_link(file.path(), stage.path().join(&name))?;
        files.push((name, file));
    }
    let verified = open_experiment_results(stage.path())?;
    identifier(&verified.run_id)?;
    let index_hash = digest(&index);
    if let Some(origin) = &origin {
        identifier(&origin.sdk_run_id)?;
        if !is_digest(&origin.snapshot_sha256)
            || origin.run_id != verified.run_id
            || origin.experiment_sha256 != index_hash
        {
            return Err("snapshot_origin_mismatch".into());
        }
    }
    if host != verified.native.manifest.get("host_refit").is_some() {
        return Err("host_refit_profile_mismatch".into());
    }
    let mut inventory = json!({});
    let refit = if host {
        let state = HostRefit::retain(source, &objects, &verified)?;
        inventory[HOST_STATE] = json!({"sha256": state.sha256});
        Some(state)
    } else {
        None
    };
    for (name, file) in files {
        let hash = match name.as_str() {
            INDEX => &index_hash,
            VIEW => declared["result_view_sha256"]
                .as_str()
                .ok_or("invalid_reference")?,
            MODEL => reference(&declared["model_archive"])?,
            _ => declared["results"][name.trim_start_matches("results/")]
                .as_str()
                .ok_or("invalid_reference")?,
        };
        publish_file(file, &objects.join(hash), hash, true)?;
        inventory[name] = json!({"sha256":hash});
    }
    let tx = super::publication(db, expected)?;
    // Both indexes have passed the owner reader. Admit exactly one complementary
    // retention choice, only for the same byte-identical result triple and view.
    let with_model = verified.model_archive.is_some() || host;
    let complementary =
        super::lookup_optional(&tx, &verified.run_id, "run")?.is_some_and(|first| {
            first["profile"] == PROFILE
                && !host
                && first.get("host_refit").is_none()
                && first["model_retained"] == !with_model
                && members(false)
                    .filter(|name| name != INDEX)
                    .all(|name| first["members"][&name] == inventory[&name])
        });
    let (key, kind) = if complementary {
        (variant_key(&verified.run_id), VARIANT)
    } else {
        (verified.run_id.clone(), "run")
    };
    let mut entry = json!({
        "run_id": verified.run_id, "profile": PROFILE, "sha256": index_hash,
        "winner_variant_id": verified.winner_variant_id, "members": inventory,
        "model_retained": with_model,
        "validation_level": if with_model {
            "native_results_and_model_prediction_closure"
        } else { "native_results" },
        "unattested_display_fields": ["dataset", "task_type"]
    });
    if let Some(state) = refit {
        entry["host_refit"] = json!(state);
        entry["controllers"] = json!({(state.requirement.node.clone()): {
            "controller_id":state.controller_id, "controller_version":state.controller_version
        }});
        entry["requirements"] = json!([state.requirement]);
        entry["validation_level"] = json!("native_results_and_opaque_host_bytes");
    }
    let mut revision = insert_entry(&tx, &key, kind, entry)?;
    let mut receipt = Value::Null;
    if let Some(origin) = origin {
        // Slashes are excluded from user IDs. One source key always resolves
        // to the same run, even if a later copy receives a fresh SDK UUID.
        let key = format!("snapshot/{}/{}", origin.snapshot_sha256, origin.sdk_run_id);
        receipt = serde_json::to_value(origin)?;
        revision = insert_entry(&tx, &key, "snapshot_origin", receipt.clone())?;
    }
    tx.commit()?;
    Ok((revision, receipt))
}

pub(super) fn query(root: &Path, entry: &Value) -> Result<Value> {
    super::read_json_object(root, &entry["members"][VIEW])
}

/// Give the DAG reader its fixed filenames without writing to the workspace.
/// Check the exact bytes staged for reading against the admitted index.
pub(super) fn predictions(
    root: &Path,
    entry: &Value,
) -> Result<Vec<dag_ml_results::NativePredictionRow>> {
    let index = super::read_json_object(root, entry)?;
    if index["schema"] != PROFILE
        || index["run_id"] != entry["run_id"]
        || index["winner_variant_id"] != entry["winner_variant_id"]
    {
        return Err("experiment_identity_mismatch".into());
    }
    let stage = tempfile::tempdir()?;
    for name in RESULT_FILES {
        let hash = reference(&entry["members"][format!("results/{name}")])?;
        if index["results"][name] != hash {
            return Err("experiment_inventory_mismatch".into());
        }
        let source = root.join("objects").join(hash);
        regular_file(&source)?;
        let (file, actual) = super::stage_file(&source, stage.path())?;
        if actual != hash {
            return Err(format!("object_integrity: {name}").into());
        }
        file.persist_noclobber(stage.path().join(name))?;
    }
    let native = dag_ml_results::read_native_results(stage.path())?;
    if native.manifest["run_id"] != index["run_id"]
        || native.manifest["selected_variant_id"] != index["winner_variant_id"]
    {
        return Err("experiment_identity_mismatch".into());
    }
    Ok(native.predictions)
}

pub(super) fn export(root: &Path, entry: &Value, destination: &Path) -> Result<()> {
    outside_workspace(root, destination)?;
    let parent = parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    fs::create_dir(stage.path().join("results"))?;
    for name in members(entry["model_retained"] == true && entry.get("host_refit").is_none()) {
        let hash = reference(&entry["members"][&name])?;
        super::copy_verified(
            &root.join("objects").join(hash),
            &stage.path().join(name),
            hash,
            false,
        )?;
    }
    if let Some(state) = entry.get("host_refit") {
        let hash = reference(state)?;
        if hash != reference(&entry["members"][HOST_STATE])? {
            return Err("experiment_inventory_mismatch".into());
        }
        super::copy_verified(
            &root.join("objects").join(hash),
            &stage.path().join(HOST_STATE),
            hash,
            false,
        )?;
    }
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

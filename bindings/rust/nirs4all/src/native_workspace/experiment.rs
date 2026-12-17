//! Keep the owner's closed experiment as a set of immutable members.
//! Only the original checked result view is needed for routine queries.
use super::{
    digest, identifier, insert, outside_workspace, parent_directory, publish_file, reference,
    Result,
};
use crate::results::{open_experiment_results, regular_file, RESULT_FILES};
use rusqlite::Connection;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

pub(super) const PROFILE: &str = "nirs4all.experiment.v1";
const INDEX: &str = "experiment.json";
const VIEW: &str = "result_view.json";
const MODEL: &str = "model.n4a";

fn members(with_model: bool) -> impl Iterator<Item = String> {
    [INDEX, VIEW]
        .into_iter()
        .chain(with_model.then_some(MODEL))
        .map(String::from)
        .chain(RESULT_FILES.map(|name| format!("results/{name}")))
}

pub(super) fn import(db: &mut Connection, root: &Path, source: &Path) -> Result<i64> {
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
    let mut inventory = json!({});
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
    insert(
        db,
        &verified.run_id,
        "run",
        json!({
            "run_id": verified.run_id, "profile": PROFILE, "sha256": index_hash,
            "winner_variant_id": verified.winner_variant_id, "members": inventory,
            "model_retained": verified.model_archive.is_some(),
            "validation_level": if verified.model_archive.is_some() {
                "native_results_and_model_prediction_closure"
            } else { "native_results" },
            "unattested_display_fields": ["dataset", "task_type"]
        }),
    )
}

pub(super) fn query(root: &Path, entry: &Value) -> Result<Value> {
    super::read_json_object(root, &entry["members"][VIEW])
}

pub(super) fn export(root: &Path, entry: &Value, destination: &Path) -> Result<()> {
    outside_workspace(root, destination)?;
    let parent = parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    fs::create_dir(stage.path().join("results"))?;
    for name in members(entry["model_retained"] == true) {
        let hash = reference(&entry["members"][&name])?;
        super::copy_verified(
            &root.join("objects").join(hash),
            &stage.path().join(name),
            hash,
            false,
        )?;
    }
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

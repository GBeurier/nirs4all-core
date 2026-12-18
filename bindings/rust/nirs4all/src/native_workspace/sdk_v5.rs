//! Private comparison copies of quiescent SDK Store v5 directories.
//! Keep the host store opaque. Project only identities, reported status and
//! captured REFIT references. No scores or native training outcomes are inferred.
use super::{identifier, insert_entry, Result};
use rusqlite::{Connection, Transaction};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

const STORE: &str = "store.sqlite";
const WAL: &str = "store.sqlite-wal";
const PROFILE: &str = "nirs4all.sdk-store.v5";
const ROOTS: [&str; 3] = ["arrays", "artifacts", "native_results"];
type Files = BTreeMap<String, String>;

fn member(name: &str) -> Result<()> {
    if name != STORE
        && (name.contains(['\\', ':'])
            || name.split('/').any(|p| matches!(p, "" | "." | ".."))
            || !name
                .split_once('/')
                .is_some_and(|(dir, _)| ROOTS.contains(&dir)))
    {
        return Err("invalid_sdk_member".into());
    }
    Ok(())
}

pub(super) fn inventory(root: &Path, entry: &Value) -> Result<Files> {
    if entry["profile"] != PROFILE {
        return Err("unsupported_sdk_store".into());
    }
    let files: Files = serde_json::from_value(super::read_json_object(root, entry)?)?;
    if !files.contains_key(STORE) || files.len() != entry["files"] {
        return Err("invalid_sdk_inventory".into());
    }
    for (name, hash) in &files {
        member(name)?;
        if !super::is_digest(hash) {
            return Err("invalid_reference".into());
        }
    }
    Ok(files)
}

fn retain(file: &Path, objects: &Path) -> Result<String> {
    let (stage, hash) = super::stage_file(file, objects)?;
    super::publish_file(stage, &objects.join(&hash), &hash, true)?;
    Ok(hash)
}

fn sidecars(source: &Path, read: impl Fn(&Path) -> Result<String>) -> Result<Files> {
    let mut files = Files::new();
    let mut pending = vec![source.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for child in fs::read_dir(&dir)? {
            let child = child?;
            let path = child.path();
            let name = path
                .strip_prefix(source)?
                .to_str()
                .ok_or("invalid_sdk_member")?;
            #[cfg(windows)]
            let normalized = name.replace('\\', "/");
            #[cfg(windows)]
            let name = normalized.as_str();
            let kind = child.file_type()?;
            if !kind.is_dir() && !kind.is_file() {
                return Err("invalid_sdk_member".into());
            }
            if dir == source {
                if kind.is_file() && matches!(name, STORE | "store.sqlite-shm" | WAL) {
                    continue;
                }
                if !kind.is_dir() || !ROOTS.contains(&name) {
                    return Err("unsupported_sdk_member".into());
                }
            }
            if kind.is_dir() {
                pending.push(path);
            } else {
                member(name)?;
                files.insert(name.to_string(), read(&path)?);
            }
        }
    }
    Ok(files)
}

fn project_chains(
    sdk: &Connection,
    tx: &Transaction<'_>,
    files: &Files,
    run_id: &str,
) -> Result<Vec<Value>> {
    let mut chains = Vec::new();
    let mut statement = sdk.prepare_cached(
        "SELECT c.pipeline_id,c.chain_id,c.fold_strategy,c.steps,c.fold_artifacts
         FROM pipelines p JOIN chains c ON p.pipeline_id=c.pipeline_id
         WHERE p.run_id=?1 ORDER BY c.pipeline_id,c.chain_id",
    )?;
    let mut rows = statement.query([run_id])?;
    while let Some(row) = rows.next()? {
        let pipeline: String = row.get(0)?;
        let chain: String = row.get(1)?;
        identifier(&pipeline)?;
        identifier(&chain)?;
        let strategy: String = row.get(2)?;
        let mut item = json!({"pipeline_id":pipeline, "chain_id":chain, "retention":"opaque"});
        if strategy == "score_only" {
            item["retention"] = json!("score_only");
        } else if strategy == "refit_only" {
            let steps: Value = serde_json::from_str(&row.get::<_, String>(3)?)?;
            let folds: Value = serde_json::from_str(&row.get::<_, String>(4)?)?;
            let marker = &steps[0]["dagml_host_replay"];
            if marker["schema"] != "nirs4all.dagml-workspace-refit.v1"
                || marker["scope"] != "full_training_refit"
                || marker["cv_artifacts_available"] != false
                || steps.as_array().map(Vec::len) != Some(1)
                || steps[0]["artifact_id"] != folds["final"]
            {
                return Err("unsupported_sdk_refit".into());
            }
            let artifact = folds["final"].as_str().ok_or("missing_sdk_refit")?;
            identifier(artifact)?;
            let (path, hash, codec): (String, String, String) = sdk.query_row(
                "SELECT artifact_path,content_hash,format FROM artifacts WHERE artifact_id=?1",
                [artifact],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?;
            if codec != "joblib"
                || marker["artifact_fingerprint"] != format!("sha256:{hash}")
                || files.get(&format!("artifacts/{path}")) != Some(&hash)
            {
                return Err("sdk_refit_integrity".into());
            }
            // v5 has no runtime lock. Never invent one from the model digest.
            let external = json!({
                "artifact_id":artifact, "controller":"nirs4all.dagml-workspace-refit.v1",
                "operation":"predict", "state":{"codec":codec, "sha256":hash},
                "missing":[{"node":"refit","runtime":"python","lock_sha256":null}]
            });
            insert_entry(tx, artifact, "external", external)?;
            item["retention"] = json!("full_training_refit");
            item["artifact_id"] = json!(artifact);
        }
        chains.push(item);
    }
    Ok(chains)
}

fn database_files(source: &Path) -> Result<BTreeMap<&'static str, (u64, std::time::SystemTime)>> {
    let mut files = BTreeMap::new();
    for name in [STORE, WAL] {
        let path = source.join(name);
        if name == WAL && !path.try_exists()? {
            continue;
        }
        crate::results::regular_file(&path)?;
        let metadata = fs::metadata(path)?;
        files.insert(name, (metadata.len(), metadata.modified()?));
    }
    Ok(files)
}

fn snapshot(
    source: &Path,
    scratch: &Path,
    read: impl Fn(&Path) -> Result<String>,
) -> Result<(Connection, Files)> {
    // This is an offline copy. Even a read-only SQLite connection may create
    // WAL and shared-memory files, so only open the private working copy.
    let original = database_files(source)?;
    for name in original.keys() {
        let mut input = fs::File::open(source.join(name))?;
        let mut dest = fs::File::create_new(scratch.join(name))?;
        std::io::copy(&mut input, &mut dest)?;
    }
    let path = scratch.join(STORE);
    let snapshot = Connection::open(&path)?;
    if snapshot.query_row("PRAGMA user_version", [], |row| row.get::<_, i64>(0))? != 5 {
        return Err("unsupported_sdk_version".into());
    }
    // SQLite resolves only committed frames. Never restore a detached journal.
    if snapshot.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
        r.get::<_, i64>(0)
    })? != 0
    {
        return Err("sdk_checkpoint_failed".into());
    }
    if snapshot.query_row("PRAGMA integrity_check", [], |r| r.get::<_, String>(0))? != "ok"
        || snapshot.prepare("PRAGMA foreign_key_check")?.exists([])?
    {
        return Err("invalid_sdk_database".into());
    }
    let files = sidecars(source, read)?;
    if database_files(source)? != original {
        return Err("sdk_source_changed".into());
    }
    Ok((snapshot, files))
}

fn file_digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Compare the complete checkpointed database and all opaque sidecars.
/// No second copy of the sidecar trees or host state decoder is needed.
pub(super) fn verify(root: &Path, entry: &Value, source: &Path) -> Result<()> {
    let expected = inventory(root, entry)?;
    let scratch = tempfile::tempdir()?;
    let (db, mut actual) = snapshot(source, scratch.path(), file_digest)?;
    drop(db);
    actual.insert(STORE.to_owned(), file_digest(&scratch.path().join(STORE))?);
    if actual.get(STORE) != expected.get(STORE) {
        return Err("sdk_database_mismatch".into());
    }
    if actual != expected {
        return Err("sdk_sidecar_mismatch".into());
    }
    for hash in expected.values().collect::<BTreeSet<_>>() {
        let path = root.join("objects").join(hash);
        crate::results::regular_file(&path)?;
        if file_digest(&path)? != *hash {
            return Err("object_integrity".into());
        }
    }
    Ok(())
}

pub(super) fn capture(
    db: &mut Connection,
    stage: &Path,
    source: &Path,
    declarations: &[String],
) -> Result<i64> {
    let scratch = tempfile::tempdir_in(stage)?;
    let path = scratch.path().join(STORE);
    let objects = stage.join("objects");
    let (snapshot, mut files) = snapshot(source, scratch.path(), |file| retain(file, &objects))?;
    let declared: BTreeSet<_> = declarations.iter().collect();
    if !declared.is_empty() {
        let mut lookup = snapshot.prepare("SELECT 1 FROM predictions WHERE prediction_id=?1")?;
        for id in &declared {
            if !lookup.exists([id])? {
                return Err("unknown_sdk_prediction".into());
            }
        }
    }
    // Detect a missing sidecar tree without duplicating ArrayStore's mapping
    // and tombstone semantics. Only the SDK can validate individual arrays.
    if !files
        .keys()
        .any(|name| name.starts_with("arrays/") && name.ends_with(".parquet"))
        && snapshot.query_row("SELECT count(*) FROM predictions", [], |row| {
            row.get::<_, usize>(0)
        })? != declared.len()
    {
        return Err("missing_sdk_arrays".into());
    }
    let tx = db.transaction()?;
    {
        let mut query = snapshot.prepare(
            "SELECT r.run_id,r.status,r.project_id,p.project_id FROM runs r
             LEFT JOIN projects p ON r.project_id=p.project_id ORDER BY r.run_id",
        )?;
        let mut rows = query.query([])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            identifier(&id)?;
            let status: String = row.get(1)?;
            let project: Option<String> = row.get(2)?;
            if let Some(value) = &project {
                identifier(value)?;
            }
            if project != row.get::<_, Option<String>>(3)?
                || !matches!(status.as_str(), "completed" | "failed" | "running")
            {
                return Err("invalid_sdk_attempt".into());
            }
            let chains = project_chains(&snapshot, &tx, &files, &id)?;
            insert_entry(
                &tx,
                &format!("sdk/{id}"),
                "sdk_attempt",
                json!({
                    "sdk_run_id":id, "sdk_project_id":project, "status":status, "chains":chains
                }),
            )?;
        }
    }
    drop(snapshot);
    files.insert(STORE.to_string(), retain(&path, &objects)?);
    scratch.close()?;
    let bytes = serde_json::to_vec(&files)?;
    let hash = super::digest(&bytes);
    super::publish(stage, &bytes, &hash)?;
    let mut entry = json!({
        "profile":PROFILE, "sha256":hash, "files":files.len(),
        "validation_level":"sqlite_and_refit_integrity"
    });
    if !declared.is_empty() {
        entry["declared_metadata_only_ids"] = json!(declared);
    }
    let revision = insert_entry(&tx, "sdk/store", "sdk_store", entry)?;
    tx.commit()?;
    Ok(revision)
}

pub(super) fn restore(root: &Path, entry: &Value, destination: &Path) -> Result<()> {
    super::outside_workspace(root, destination)?;
    let parent = super::parent_directory(destination);
    let stage = tempfile::tempdir_in(parent)?;
    for (name, hash) in inventory(root, entry)? {
        let path = stage.path().join(name);
        fs::create_dir_all(super::parent_directory(&path))?;
        super::copy_verified(&root.join("objects").join(&hash), &path, &hash, false)?;
    }
    crate::durability::sync_directory(stage.path())?;
    crate::publication::publish_directory_noreplace(stage.path(), destination)?;
    crate::durability::sync_directory(parent)?;
    Ok(())
}

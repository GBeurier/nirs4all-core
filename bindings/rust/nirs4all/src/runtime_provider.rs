//! Host-local preparation and activation shared by the explicit providers.
use crate::native_workspace::resolution::resolution_digest;
use crate::native_workspace::runtime_inventory;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::Command;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) fn command(program: &Path, scratch: &Path) -> Command {
    let mut cmd = Command::new(program);
    cmd.env_clear()
        .env("HOME", scratch)
        .env("TMPDIR", scratch)
        .env("PATH", "/usr/bin:/bin")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .current_dir(scratch);
    cmd
}

pub(crate) fn run(cmd: &mut Command, phase: &str) -> Result<()> {
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(format!("{phase}: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    Ok(())
}

/// A separate local database per resolution serializes concurrent preparations.
/// Only a committed generation is discoverable. Worker environments stay at
/// their original absolute path and are never updated in place.
pub(crate) fn prepare(
    spec: &Value,
    root: &Path,
    restore: Option<&str>,
    pinned: Option<&str>,
    install: impl FnOnce(&Path) -> Result<()>,
    describe: impl Fn(&Path) -> Result<Value>,
) -> Result<Value> {
    if restore.is_some_and(|s| {
        s.len() != 64
            || !s
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    }) {
        return Err("invalid_restore_digest".into());
    }
    if matches!((pinned, restore), (Some(a), Some(b)) if a != b) {
        return Err("runtime_inventory_mismatch".into());
    }
    let key = resolution_digest(spec)?;
    let cache = root.canonicalize()?.join(&key);
    fs::create_dir_all(&cache)?;
    let mut db = Connection::open(cache.join("installation.sqlite"))?;
    db.busy_timeout(std::time::Duration::from_secs(300))?;
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS active(id INTEGER PRIMARY KEY, generation TEXT, digest TEXT)",
    )?;
    let current = |db: &Connection| -> rusqlite::Result<Option<(String, String)>> {
        db.query_row(
            "SELECT generation,digest FROM active WHERE id=1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
    };
    let inspect = |generation: &Path, expected: Option<&str>, reused: bool| -> Result<Value> {
        let installation = describe(generation)?;
        let inventory = runtime_inventory(&installation.to_string())?;
        if expected.is_some_and(|digest| inventory["lock_sha256"] != digest) {
            return Err("runtime_inventory_mismatch".into());
        }
        Ok(json!({"resolution_sha256":key, "installation":installation,
                  "inventory":inventory, "reused":reused}))
    };
    let expected = pinned.or(restore);
    // Previous generations stay available. Measure an existing generation
    // without holding the writer slot, even during concurrent restarts.
    let tx = loop {
        let snapshot = current(&db)?;
        if let Some((name, saved)) = &snapshot {
            if expected.is_some_and(|digest| digest != saved) {
                return Err("runtime_inventory_mismatch".into());
            }
            let checked = inspect(&cache.join(name), Some(saved), true);
            if checked.is_ok() || restore.is_none() {
                return checked;
            }
        }
        let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if current(&tx)? == snapshot {
            break tx;
        }
        // A concurrent install or repair won. Check its actual bytes.
    };
    let stage = tempfile::Builder::new()
        .prefix("generation-")
        .tempdir_in(&cache)?;
    install(stage.path())?;
    let reply = inspect(stage.path(), expected, false)?;
    let name = stage
        .path()
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("invalid_generation")?;
    tx.execute(
        "INSERT OR REPLACE INTO active VALUES(1,?1,?2)",
        params![name, reply["inventory"]["lock_sha256"].as_str()],
    )?;
    tx.commit()?;
    let _ = stage.keep();
    Ok(reply)
}

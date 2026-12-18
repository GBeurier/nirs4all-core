//! Approved, relocatable Linux R distributions. All paths are supplied by
//! the local host. The workspace holds only versions and content digests.
use crate::native_workspace::{resolution::RLock, runtime_inventory};
use crate::runtime_provider::{self, command, run, Result};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

fn copy_tree(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir(destination)?;
    for item in source.read_dir()? {
        let item = item?;
        let kind = item.file_type()?;
        let path = destination.join(item.file_name());
        if kind.is_file() {
            fs::copy(item.path(), path)?;
        } else if kind.is_dir() {
            copy_tree(&item.path(), &path)?;
        } else {
            return Err("unsupported_component_entry".into());
        }
    }
    Ok(())
}

fn installation(dir: &Path) -> Value {
    json!({"runtime":"r","executable":dir.join("R/bin/Rscript"),
           "components":[{"id":"distribution","path":dir}]})
}

fn install(lock: &RLock, bundle: &Path, generation: &Path) -> Result<()> {
    let source = bundle.canonicalize()?;
    if generation.starts_with(&source) {
        return Err("overlapping_runtime_paths".into());
    }
    let dir = generation.join("distribution");
    copy_tree(&source, &dir)?;
    // Verify the private copy before executing any of its code.
    let measured = runtime_inventory(&installation(&dir).to_string())?;
    if measured["lock_sha256"] != lock.inventory_sha256 {
        return Err("runtime_inventory_mismatch".into());
    }
    // R refuses a temporary directory containing spaces. Keep working
    // files in the host temporary root, independent of the cache prefix.
    let scratch = tempfile::tempdir()?;
    let home = dir.join("R");
    let libs = std::env::join_paths([home.join("lib"), dir.join("lib")])?;
    let probe = scratch.path().join("probe.R");
    fs::write(&probe, include_str!("r_provider_probe.R"))?;
    run(
        command(&home.join("bin/Rscript"), scratch.path())
            .env("RHOME", &home)
            .env("R_LIBS_USER", dir.join("packages"))
            .env("R_LIBS_SITE", "NULL")
            .env("LD_LIBRARY_PATH", libs)
            .arg("--vanilla")
            .arg(probe)
            .arg(&lock.version)
            .args(
                lock.packages
                    .iter()
                    .flat_map(|(name, version)| [name, version]),
            ),
        "r_probe_failed",
    )
}

pub(crate) fn prepare(
    input: &str,
    root: &Path,
    bundle: &Path,
    restore: Option<&str>,
) -> Result<Value> {
    let spec: Value = serde_json::from_str(input)?;
    let lock: RLock = serde_json::from_value(spec.clone())?;
    lock.validate()?;
    runtime_provider::prepare(
        &spec,
        root,
        restore,
        Some(&lock.inventory_sha256),
        |generation| install(&lock, bundle, generation),
        |generation| Ok(installation(&generation.join("distribution"))),
    )
}

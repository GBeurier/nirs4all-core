//! Explicit, host-authorized POSIX preparation of a local wheel set.
//! The workspace never invokes this provider or supplies executable paths.
use crate::native_workspace::runtime_inventory;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lock {
    schema: String,
    python_sha256: String,
    uv_sha256: String,
    packages: BTreeMap<String, Wheel>,
    imports: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wheel {
    version: String,
    sha256: String,
}

fn sha256(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn check_tool(path: &Path, expected: &str) -> Result<()> {
    if !path.is_file() || sha256(path)? != expected {
        return Err("runtime_tool_mismatch".into());
    }
    Ok(())
}

impl Lock {
    fn requirements(&self) -> Result<String> {
        if self.schema != "nirs4all.python-wheels.v1" {
            return Err("unsupported_python_lock".into());
        }
        if self.packages.is_empty() || self.imports.is_empty() {
            return Err("incomplete_python_lock".into());
        }
        let mut lines = String::new();
        for (name, wheel) in &self.packages {
            // Strictly normalized distribution IDs and literal version pins.
            // No paths, indexes, environment markers or requirement options.
            if name.split('-').any(|part| {
                part.is_empty()
                    || !part
                        .bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            }) || wheel.version.is_empty()
                || !wheel
                    .version
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b".+_!-".contains(&c))
                || wheel.sha256.len() != 64
                || !wheel.sha256.bytes().all(|c| c.is_ascii_hexdigit())
            {
                return Err("invalid_python_wheel_pin".into());
            }
            lines.push_str(&format!(
                "{name}=={} --hash=sha256:{}\n",
                wheel.version, wheel.sha256
            ));
        }
        Ok(lines)
    }
}

fn command(program: &Path, scratch: &Path) -> Command {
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

fn run(cmd: &mut Command, phase: &str) -> Result<()> {
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(format!("{phase}: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    Ok(())
}

fn site(env: &Path) -> Result<PathBuf> {
    let mut sites = Vec::new();
    for dir in env.join("lib").read_dir()? {
        let path = dir?.path().join("site-packages");
        if path.is_dir() {
            sites.push(path);
        }
    }
    if sites.len() != 1 {
        return Err("ambiguous_python_site".into());
    }
    Ok(sites.remove(0))
}

fn install(
    lock: &Lock,
    requirements: &str,
    python: &Path,
    uv: &Path,
    wheels: &Path,
    env: &Path,
) -> Result<()> {
    let temp = tempfile::tempdir_in(env)?;
    let scratch = temp.path();
    let pins = scratch.join("requirements.txt");
    fs::write(&pins, requirements)?;
    let uv_command = || {
        let mut cmd = command(uv, scratch);
        cmd.args([
            "--offline",
            "--no-cache",
            "--no-config",
            "--no-python-downloads",
        ]);
        cmd
    };
    let venv = env.join("venv");
    run(
        uv_command()
            .args(["venv", "--relocatable", "--no-project", "--python"])
            .arg(python)
            .arg(&venv),
        "python_venv_failed",
    )?;
    let executable = venv.join("bin/python");
    // A supplied interpreter can itself be a copy inside another venv.
    // uv may follow that environment's unversioned base interpreter.
    check_tool(&executable, &lock.python_sha256)?;
    run(
        uv_command()
            .args([
                "pip",
                "install",
                "--no-index",
                "--no-sources",
                "--require-hashes",
                "--only-binary",
                ":all:",
                "--no-deps",
                "--link-mode",
                "copy",
                "--python",
            ])
            .arg(&executable)
            .arg("--find-links")
            .arg(wheels)
            .arg("-r")
            .arg(pins),
        "python_install_failed",
    )?;
    run(
        uv_command()
            .args(["pip", "check", "--python"])
            .arg(&executable),
        "python_dependencies_failed",
    )?;
    // Import approved probes in a separate interpreter, without startup hooks.
    run(
        command(&executable, scratch)
            .args([
                "-I",
                "-S",
                "-B",
                "-c",
                r#"
import importlib, pathlib, sys
site = pathlib.Path(sys.argv[1]).resolve(strict=True)
sys.path.append(str(site))
for name in sys.argv[2:]:
    module = importlib.import_module(name)
    if not pathlib.Path(module.__file__).resolve(strict=True).is_relative_to(site):
        raise ImportError(name)
"#,
            ])
            .arg(site(&venv)?)
            .args(&lock.imports),
        "python_probe_failed",
    )
}

/// A separate local database per resolution serializes concurrent preparations.
/// Only a committed generation is discoverable. Worker environments stay at
/// their original absolute path and are never updated in place.
pub(crate) fn prepare(
    input: &str,
    root: &Path,
    python: &Path,
    uv: &Path,
    wheels: &Path,
    restore: Option<&str>,
) -> Result<Value> {
    let lock: Lock = serde_json::from_str(input)?;
    let requirements = lock.requirements()?;
    if restore.is_some_and(|s| {
        s.len() != 64
            || !s
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    }) {
        return Err("invalid_restore_digest".into());
    }
    let python = python.canonicalize()?;
    let uv = uv.canonicalize()?;
    check_tool(&python, &lock.python_sha256)?;
    check_tool(&uv, &lock.uv_sha256)?;
    let mut canonical: Value = serde_json::from_str(input)?;
    canonical.sort_all_objects();
    let key = format!("{:x}", Sha256::digest(serde_json::to_vec(&canonical)?));
    let cache = root.canonicalize()?.join(&key);
    fs::create_dir_all(&cache)?;
    let mut db = Connection::open(cache.join("installation.sqlite"))?;
    db.busy_timeout(std::time::Duration::from_secs(300))?;
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS active(id INTEGER PRIMARY KEY, generation TEXT, digest TEXT)",
    )?;
    let existing: Option<(String, String)> = tx
        .query_row(
            "SELECT generation,digest FROM active WHERE id=1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    if let (Some(expected), Some((_, saved))) = (restore, &existing) {
        if saved != expected {
            return Err("runtime_inventory_mismatch".into());
        }
    }
    let staging;
    let generation = match (&existing, restore) {
        (Some((name, _)), None) => {
            staging = None;
            cache.join(name)
        }
        _ => {
            let stage = tempfile::Builder::new()
                .prefix("generation-")
                .tempdir_in(&cache)?;
            install(
                &lock,
                &requirements,
                &python,
                &uv,
                &wheels.canonicalize()?,
                stage.path(),
            )?;
            let path = stage.path().to_owned();
            staging = Some(stage);
            path
        }
    };
    let venv = generation.join("venv");
    let executable = venv.join("bin/python");
    let installation = json!({"runtime":"python","executable":executable,
        "components":[{"id":"site-packages","path":site(&venv)?}]});
    let inventory = runtime_inventory(&installation.to_string())?;
    let expected = restore.or_else(|| existing.as_ref().map(|(_, hash)| hash.as_str()));
    if expected.is_some_and(|hash| inventory["lock_sha256"] != hash) {
        return Err("runtime_inventory_mismatch".into());
    }
    let reused = staging.is_none();
    if !reused {
        let name = generation
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("invalid_generation")?;
        tx.execute(
            "INSERT OR REPLACE INTO active VALUES(1,?1,?2)",
            params![name, inventory["lock_sha256"].as_str()],
        )?;
    }
    tx.commit()?;
    if let Some(stage) = staging {
        let _ = stage.keep();
    }
    Ok(json!({"resolution_sha256":key, "installation":installation,
              "inventory":inventory, "reused":reused}))
}

//! Explicit, host-authorized POSIX preparation of a local wheel set.
//! The workspace never invokes this provider or supplies executable paths.
use crate::native_workspace::resolution::PythonLock;
use crate::runtime_provider::{self, command, run, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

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
    lock: &PythonLock,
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

pub(crate) fn prepare(
    input: &str,
    root: &Path,
    python: &Path,
    uv: &Path,
    wheels: &Path,
    restore: Option<&str>,
) -> Result<Value> {
    let spec: Value = serde_json::from_str(input)?;
    let lock: PythonLock = serde_json::from_value(spec.clone())?;
    let requirements = lock.requirements()?;
    let python = python.canonicalize()?;
    let uv = uv.canonicalize()?;
    check_tool(&python, &lock.python_sha256)?;
    check_tool(&uv, &lock.uv_sha256)?;
    runtime_provider::prepare(
        &spec,
        root,
        restore,
        None,
        |generation| {
            install(
                &lock,
                &requirements,
                &python,
                &uv,
                &wheels.canonicalize()?,
                generation,
            )
        },
        |generation| {
            let venv = generation.join("venv");
            Ok(
                json!({"runtime":"python","executable":venv.join("bin/python"),
                "components":[{"id":"site-packages","path":site(&venv)?}]}),
            )
        },
    )
}

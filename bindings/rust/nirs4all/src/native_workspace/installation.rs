//! Explicit, read-only measurement of host-selected local components.
//! Paths never come from the catalog and no executable is invoked.
use super::{digest, identifier, Requirement, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Installation {
    runtime: String,
    executable: PathBuf,
    components: Vec<Component>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Component {
    id: String,
    path: PathBuf,
}

fn local_root(path: &Path) -> Result<PathBuf> {
    if !path.is_absolute() {
        return Err("absolute_component_path_required".into());
    }
    Ok(path.canonicalize()?)
}

// Length-prefixed UTF-8 child names and fixed-width child digests make
// the sorted tree unambiguous. Distinguish files from empty directories.
fn measure(path: &Path) -> Result<sha2::digest::Output<Sha256>> {
    let kind = path.symlink_metadata()?.file_type();
    let mut hash = Sha256::new();
    if kind.is_file() {
        hash.update(b"file\0");
        std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    } else if kind.is_dir() {
        hash.update(b"directory\0");
        let mut children = BTreeMap::new();
        for entry in path.read_dir()? {
            let item = entry?;
            let name = item
                .file_name()
                .into_string()
                .map_err(|_| "non_utf8_component_name")?;
            children.insert(name, item.path());
        }
        for (name, child) in children {
            hash.update((name.len() as u64).to_be_bytes());
            hash.update(name.as_bytes());
            hash.update(measure(&child)?);
        }
    } else {
        return Err("unsupported_component_entry".into());
    }
    Ok(hash.finalize())
}

fn fingerprint(path: &Path) -> Result<String> {
    Ok(format!("{:x}", measure(path)?))
}

impl Installation {
    pub(super) fn inventory(self) -> Result<Value> {
        let (lock, hash) = self.measure_lock()?;
        Ok(json!({"lock":lock, "lock_sha256":hash}))
    }

    fn measure_lock(&self) -> Result<(Value, String)> {
        identifier(&self.runtime)?;
        let executable = local_root(&self.executable)?;
        if !executable.is_file() || self.components.is_empty() {
            return Err("incomplete_runtime_installation".into());
        }
        let mut components = BTreeMap::new();
        for component in &self.components {
            identifier(&component.id)?;
            if components
                .insert(&component.id, fingerprint(&local_root(&component.path)?)?)
                .is_some()
            {
                return Err("duplicate_runtime_component".into());
            }
        }
        let mut lock = json!({
            "schema": "nirs4all.local-inventory.v1",
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "runtime": self.runtime,
            "executable": fingerprint(&executable)?,
            "components": components,
        });
        // The digest must be independent of serde_json feature unification.
        lock.sort_all_objects();
        let hash = digest(&serde_json::to_vec(&lock)?);
        Ok((lock, hash))
    }
}

pub(super) fn verify(entry: &Value, installations: Vec<Installation>) -> Result<Value> {
    if entry["profile"] != super::training::PROFILE {
        return Err("unsupported_runtime_profile".into());
    }
    let requirements: Vec<Requirement> = serde_json::from_value(entry["requirements"].clone())?;
    let mut wanted = BTreeMap::<_, Vec<_>>::new();
    let mut bindings = BTreeMap::new();
    for requirement in &requirements {
        let controller = entry["controllers"][&requirement.node]["controller_id"]
            .as_str()
            .ok_or("missing_controller_binding")?;
        let key = (&requirement.runtime, &requirement.lock_sha256);
        if bindings
            .insert(controller, key)
            .is_some_and(|prior| prior != key)
        {
            return Err("conflicting_controller_installations".into());
        }
        wanted
            .entry((requirement.runtime.clone(), requirement.lock_sha256.clone()))
            .or_default()
            .push(&requirement.node);
    }
    if wanted.is_empty() || installations.len() != wanted.len() {
        return Err("runtime_installation_coverage".into());
    }
    let mut installation_indices = BTreeMap::new();
    for (index, installation) in installations.into_iter().enumerate() {
        let (_, hash) = installation.measure_lock()?;
        let nodes = wanted
            .remove(&(installation.runtime, hash))
            .ok_or("runtime_inventory_mismatch")?;
        for node in nodes {
            installation_indices.insert(node, index);
        }
    }
    Ok(
        json!({"run_id":entry["run_id"], "package_sha256":entry["sha256"],
              "requirements":requirements, "controllers":entry["controllers"],
              "installation_indices":installation_indices}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_local_components_without_running_them() {
        let root = tempfile::tempdir().unwrap();
        let binary = root.path().join("interpreter");
        fs::write(&binary, b"inert fixture").unwrap();
        let library = root.path().join("library");
        fs::create_dir(&library).unwrap();
        fs::write(library.join("module"), b"one").unwrap();
        let spec = json!({"runtime":"example","executable":binary,
                          "components":[{"id":"lib","path":library}]});
        let installation = || serde_json::from_value::<Installation>(spec.clone()).unwrap();
        let inventory = installation().inventory().unwrap();
        assert!(!inventory
            .to_string()
            .contains(root.path().to_str().unwrap()));
        let mut entry = json!({"profile":super::super::training::PROFILE,
            "controllers":{"a":{"controller_id":"one"},"b":{"controller_id":"one"}},
            "requirements":[{"node":"a","runtime":"example","lock_sha256":inventory["lock_sha256"]},
                            {"node":"b","runtime":"example","lock_sha256":inventory["lock_sha256"]}]});
        assert!(verify(&entry, vec![installation()]).is_ok());
        assert!(verify(&entry, vec![]).is_err());
        fs::write(library.join("module"), b"two").unwrap();
        assert_eq!(
            verify(&entry, vec![installation()])
                .unwrap_err()
                .to_string(),
            "runtime_inventory_mismatch"
        );
        entry["requirements"][1]["lock_sha256"] = json!("a".repeat(64));
        assert_eq!(
            verify(&entry, vec![installation()])
                .unwrap_err()
                .to_string(),
            "conflicting_controller_installations"
        );
        let first = root.path().join("first");
        fs::create_dir(&first).unwrap();
        fs::write(first.join("module"), b"one").unwrap();
        let mut original = spec.clone();
        original["components"][0]["path"] = json!(first);
        entry["controllers"]["b"]["controller_id"] = json!("two");
        entry["requirements"][1]["lock_sha256"] =
            installation().inventory().unwrap()["lock_sha256"].clone();
        let verified = verify(
            &entry,
            vec![installation(), serde_json::from_value(original).unwrap()],
        )
        .unwrap();
        assert_eq!(verified["installation_indices"], json!({"a":1,"b":0}));
        assert!(verify(&entry, vec![installation(), installation()]).is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&binary, library.join("redirect")).unwrap();
            assert!(installation().inventory().is_err());
        }
    }
}

//! Explicit, read-only measurement of host-selected local components.
//! Paths never come from the catalog and no executable is invoked.
use super::{digest, identifier, is_digest, Requirement, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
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

const SCHEMA: &str = "nirs4all.local-inventory.v1";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Inventory {
    lock: Lock,
    lock_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolution: Option<super::resolution::Resolution>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Lock {
    schema: String,
    os: String,
    arch: String,
    runtime: String,
    executable: String,
    components: BTreeMap<String, String>,
}

fn lock_digest(lock: &Lock) -> Result<String> {
    let mut value = serde_json::to_value(lock)?;
    // The digest must be independent of serde_json feature unification.
    value.sort_all_objects();
    Ok(digest(&serde_json::to_vec(&value)?))
}

/// Keep exactly one path-free inventory per declared runtime and digest.
/// Inspection must work on a machine with a different OS and architecture.
pub(super) fn retain(
    requirements: &[Requirement],
    mut inventories: Vec<Inventory>,
) -> Result<Value> {
    let mut wanted: BTreeSet<_> = requirements
        .iter()
        .map(|r| (r.runtime.clone(), r.lock_sha256.clone()))
        .collect();
    if wanted.len() != inventories.len() {
        return Err("runtime_installation_coverage".into());
    }
    for inventory in &inventories {
        let lock = &inventory.lock;
        if let Some(resolution) = &inventory.resolution {
            resolution.validate(&lock.runtime, &inventory.lock_sha256)?;
        }
        identifier(&lock.os)?;
        identifier(&lock.arch)?;
        if lock.schema != SCHEMA
            || !is_digest(&lock.executable)
            || lock.components.is_empty()
            || lock
                .components
                .iter()
                .any(|(id, hash)| identifier(id).is_err() || !is_digest(hash))
            || inventory.lock_sha256 != lock_digest(lock)?
            || !wanted.remove(&(lock.runtime.clone(), inventory.lock_sha256.clone()))
        {
            return Err("runtime_inventory_mismatch".into());
        }
    }
    inventories.sort_by(|a, b| a.lock_sha256.cmp(&b.lock_sha256));
    Ok(serde_json::to_value(inventories)?)
}

impl Installation {
    pub(super) fn inventory(self) -> Result<Value> {
        let lock = self.measure_lock()?;
        let lock_sha256 = lock_digest(&lock)?;
        Ok(serde_json::to_value(Inventory {
            lock,
            lock_sha256,
            resolution: None,
        })?)
    }

    fn measure_lock(self) -> Result<Lock> {
        identifier(&self.runtime)?;
        let executable = local_root(&self.executable)?;
        if !executable.is_file() || self.components.is_empty() {
            return Err("incomplete_runtime_installation".into());
        }
        let mut components = BTreeMap::new();
        for component in self.components {
            identifier(&component.id)?;
            if components
                .insert(component.id, fingerprint(&local_root(&component.path)?)?)
                .is_some()
            {
                return Err("duplicate_runtime_component".into());
            }
        }
        Ok(Lock {
            schema: SCHEMA.into(),
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            runtime: self.runtime,
            executable: fingerprint(&executable)?,
            components,
        })
    }
}

type Groups = BTreeMap<(String, String), Vec<String>>;

fn groups(entry: &Value) -> Result<Groups> {
    if entry["profile"] != super::training::PROFILE {
        return Err("unsupported_runtime_profile".into());
    }
    let requirements: Vec<Requirement> = serde_json::from_value(entry["requirements"].clone())?;
    group_requirements(&requirements, &entry["controllers"])
}

fn group_requirements(requirements: &[Requirement], controllers: &Value) -> Result<Groups> {
    let mut wanted = BTreeMap::<_, Vec<_>>::new();
    let mut bindings = BTreeMap::new();
    for requirement in requirements {
        let controller = controllers[&requirement.node]["controller_id"]
            .as_str()
            .ok_or("missing_controller_binding")?;
        let key = (requirement.runtime.clone(), requirement.lock_sha256.clone());
        if bindings
            .insert(controller, key.clone())
            .is_some_and(|prior| prior != key)
        {
            return Err("conflicting_controller_installations".into());
        }
        wanted
            .entry(key)
            .or_default()
            .push(requirement.node.clone());
    }
    if wanted.is_empty() {
        return Err("runtime_installation_coverage".into());
    }
    Ok(wanted)
}

/// Group the immutable predictor requirements without touching any local
/// installation. A retained resolution alone cannot prove availability.
pub(super) fn plan(entry: &Value) -> Result<Value> {
    let inventories = entry["inventories"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|inv| {
            Ok((
                inv["lock_sha256"]
                    .as_str()
                    .ok_or("runtime_inventory_mismatch")?,
                inv,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut targets = Vec::new();
    for ((runtime, hash), nodes) in groups(entry)? {
        let inventory = inventories
            .get(hash.as_str())
            .copied()
            .unwrap_or(&Value::Null);
        let lock = &inventory["lock"];
        let resolution = &inventory["resolution"];
        let status = if !lock.is_null()
            && (lock["os"] != std::env::consts::OS || lock["arch"] != std::env::consts::ARCH)
        {
            "incompatible_target"
        } else if resolution.is_null() {
            "attachment_required"
        } else if (runtime == "python" && cfg!(unix))
            || (runtime == "r" && cfg!(target_os = "linux"))
        {
            "approval_required"
        } else {
            "unsupported_provider"
        };
        targets.push(json!({"nodes":nodes, "runtime":runtime,"lock_sha256":hash,
            "os":lock["os"],"arch":lock["arch"],"status":status,"resolution":resolution}));
    }
    Ok(
        json!({"run_id":entry["run_id"], "package_sha256":entry["sha256"],
              "controllers":entry["controllers"], "targets":targets}),
    )
}

fn assign(mut wanted: Groups, installations: Vec<Installation>) -> Result<BTreeMap<String, usize>> {
    if installations.len() != wanted.len() {
        return Err("runtime_installation_coverage".into());
    }
    let mut installation_indices = BTreeMap::new();
    for (index, installation) in installations.into_iter().enumerate() {
        let lock = installation.measure_lock()?;
        let hash = lock_digest(&lock)?;
        let nodes = wanted
            .remove(&(lock.runtime, hash))
            .ok_or("runtime_inventory_mismatch")?;
        for node in nodes {
            installation_indices.insert(node, index);
        }
    }
    Ok(installation_indices)
}

pub(super) fn verify(entry: &Value, installations: Vec<Installation>) -> Result<Value> {
    let installation_indices = assign(groups(entry)?, installations)?;
    Ok(
        json!({"run_id":entry["run_id"], "package_sha256":entry["sha256"],
              "requirements":entry["requirements"], "controllers":entry["controllers"],
              "installation_indices":installation_indices}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingBindings {
    schema: String,
    requirements: Vec<Requirement>,
    installations: Vec<Installation>,
}

/// Bind every training node, including nodes absent from the fitted predictor.
/// The caller supplies both the path-free requirements and the trusted local
/// candidates. Only DAG may interpret and validate the original request bytes.
pub(crate) fn bind_training(request: &str, input: &str) -> Result<Value> {
    let mut bindings: TrainingBindings = serde_json::from_str(input)?;
    if bindings.schema != "nirs4all.runtime-bind-training.v1" {
        return Err("unsupported_training_bindings".into());
    }
    let projection = dag_ml_core::TrainingRequest::from_json(request)?.project()?;
    bindings.requirements.sort_by(|a, b| a.node.cmp(&b.node));
    let nodes = super::requirement_nodes(&bindings.requirements)?;
    let planned = &projection.plan.node_plans;
    if !nodes
        .iter()
        .copied()
        .eq(planned.keys().map(|id| id.as_str()))
    {
        return Err("training_requirements_mismatch".into());
    }
    let controllers = super::training::controllers(&projection.plan, planned.keys());
    let groups = group_requirements(&bindings.requirements, &controllers)?;
    let installation_indices = assign(groups, bindings.installations)?;
    Ok(json!({
        "schema":"nirs4all.training-bindings.v1",
        "training_request_fingerprint":projection.request_fingerprint,
        "controllers":controllers, "requirements":bindings.requirements,
        "predictor_node_ids":projection.predictor_node_ids,
        "installation_indices":installation_indices,
    }))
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

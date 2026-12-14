#[path = "support/methods.rs"]
mod test_runtime;
use std::collections::BTreeMap;

use dag_ml_core::*;
use nirs4all::methods::{
    configure_facet_methods_runtime, inspect_facet_model_states_with_methods,
    inspect_methods_native_predictor_bytes_v1, register_methods, MethodsRuntime,
};
use serde_json::json;
use sha2::Digest;

fn proof(id: &str, version: u32, bytes: &[u8]) -> ValidatedOwnerArtifact {
    nirs4all::methods::validate_methods_facet_bytes(&FacetContentType::new(id, version), bytes)
        .unwrap()
        .unwrap()
}

#[test]
fn actual_methods_inspector_reports_n4mm3_without_generic_dag_decoding() {
    if !crate::test_runtime::available() {
        return;
    }
    let library = std::env::var("NIRS4ALL_METHODS_LIB")
        .expect("optional native test requires an explicit actual Methods library");
    let _runtime = MethodsRuntime::configure(&library).unwrap();
    let context = n4m::Context::new().unwrap();
    let mut config = n4m::Config::new().unwrap();
    config.set_n_components(1).unwrap();
    config.set_snv_savgol_pipeline(3, 2).unwrap();
    let x = [
        1.0, 1.5, 2.0, 2.5, 2.0, 3.0, 4.0, 5.0, 3.0, 5.0, 8.0, 13.0, 4.0, 7.0, 11.0, 16.0,
    ];
    let y = [1.0, 2.0, 3.0, 4.0];
    let state = n4m::Model::fit(
        &context,
        &config,
        n4m::MatrixRef::row_major(&x, 4, 4).unwrap(),
        n4m::MatrixRef::row_major(&y, 4, 1).unwrap(),
    )
    .unwrap()
    .export_n4mm()
    .unwrap();
    let owner = ControllerId::new(hpo::METHODS_PLS_CONTROLLER_ID).unwrap();
    let descriptor = inspect_methods_native_predictor_bytes_v1(&owner, &state).unwrap();
    assert_eq!(descriptor.format_version, 3);
    assert_eq!(descriptor.dimensions.n_features, 4);
    assert_eq!(descriptor.dimensions.n_targets, 1);
    assert!(descriptor.pipeline.is_some());
    // These remain owner-runtime facts. Generic DAG never parses Methods bytes.
    assert!(nirs4all::methods::validate_methods_facet_bytes(
        &FacetContentType::new("nirs4all-methods.n4mm", 3),
        &state
    )
    .unwrap()
    .is_none());
    let mut corrupt = state;
    corrupt[0] ^= 0xff;
    assert!(inspect_methods_native_predictor_bytes_v1(&owner, &corrupt).is_err());
}

const ROLE_OUTCOME: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/training_outcome.json");
const ROLE_PACKAGE: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/predictor_package.json");
const ROLE_CHILD: &str =
    include_str!("fixtures/methods/artifact_facets/native_role/child_refit_v3.json");

fn role_source() -> (
    TrainingOutcome,
    PortablePredictorPackage,
    PortableRefitPackageV3,
) {
    (
        TrainingOutcome::from_json(ROLE_OUTCOME).unwrap(),
        PortablePredictorPackage::from_json(ROLE_PACKAGE).unwrap(),
        PortableRefitPackageV3::from_json(ROLE_CHILD).unwrap(),
    )
}

fn update_package_fingerprints(package: &mut PortablePredictorPackage) {
    let mut owner = TrainingOutcome::from_json(ROLE_OUTCOME).unwrap();
    owner.execution_bundle = package.execution_bundle.clone();
    package.training_outcome.execution_bundle_fingerprint =
        owner.execution_bundle_fingerprint().unwrap();
    package.package_fingerprint = package.compute_fingerprint().unwrap();
    package.validate().unwrap();
}

#[test]
fn actual_role_pipeline_closure_resolves_exact_members_and_refuses_mutations() {
    let (outcome, package, _) = role_source();
    let mut export =
        build_training_artifact_facets_from_bytes(ROLE_OUTCOME.as_bytes(), ROLE_PACKAGE.as_bytes())
            .unwrap();
    export.validate().unwrap();
    assert_eq!(export.members["dagml/model.json"], ROLE_PACKAGE.as_bytes());
    let artifact = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "model")
        .unwrap();
    let proof = &export.context.owner_proofs["model"];
    let inventory = validate_facet_state_members(artifact, proof, &export.members).unwrap();
    assert!(!inventory.is_empty());
    for state in &inventory {
        assert!(state
            .member_path
            .ends_with(&format!("/{}.bin", state.sha256)));
        assert_eq!(
            export.members[&state.member_path],
            package.execution_bundle.raw_artifact_payloads[&state.artifact_id]
        );
        assert_eq!(
            state.sha256,
            format!(
                "{:x}",
                sha2::Sha256::digest(&export.members[&state.member_path])
            )
        );
    }
    assert_eq!(
        export.members[&inventory[0].member_path],
        include_bytes!(
            "fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.raw.json"
        )
    );
    let wrapper: serde_json::Value =
        serde_json::from_slice(&export.members[&inventory[0].member_path]).unwrap();
    let opaque_state: Vec<u8> = serde_json::from_value(wrapper["states"][0].clone()).unwrap();
    assert_eq!(
        opaque_state,
        include_bytes!(
            "fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.state_0.n4me"
        )
    );
    export.members.get_mut(&inventory[0].member_path).unwrap()[0] ^= 1;
    assert!(matches!(
        export.validate(),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        validate_facet_state_members(artifact, proof, &export.members),
        Err(FacetRefusal::Mismatch { .. })
    ));
    // This exercises the declarative recipe check after the ordinary owner
    // package structural validator accepts the re-fingerprinted candidate.
    let mut changed = package;
    let id = changed.execution_bundle.refit_artifacts[0]
        .artifact
        .id
        .clone();
    let mut wrapper: serde_json::Value =
        serde_json::from_slice(&changed.execution_bundle.raw_artifact_payloads[&id]).unwrap();
    wrapper["steps"][0]["params"]["n_components"] = json!(2);
    let bytes = serde_json::to_vec(&wrapper).unwrap();
    let raw = format!("{:x}", sha2::Sha256::digest(&bytes));
    let artifact = &mut changed.execution_bundle.refit_artifacts[0].artifact;
    artifact.content_fingerprint = Some(raw.clone());
    artifact.size_bytes = Some(bytes.len() as u64);
    artifact.uri = Some(format!("artifacts/{raw}.json"));
    changed
        .execution_bundle
        .raw_artifact_payloads
        .insert(id, bytes);
    update_package_fingerprints(&mut changed);
    assert!(matches!(
        nirs4all::methods::validate_methods_facet_bytes(
            &FacetContentType::new(FACET_PREDICTOR_PACKAGE, 2),
            &serde_json::to_vec(&changed).unwrap()
        ),
        Err(FacetRefusal::OwnerValidation { .. })
    ));
    outcome.validate().unwrap();
}

#[test]
fn same_sha_states_deduplicate_within_facet_and_resolve_by_artifact_id() {
    let (_, mut package, _) = role_source();
    let original = package.execution_bundle.refit_artifacts[0].clone();
    let mut duplicate = original.clone();
    duplicate.artifact.id = ArtifactId::new("artifact:role:duplicate-state-reference").unwrap();
    let bytes = package.execution_bundle.raw_artifact_payloads[&original.artifact.id].clone();
    package
        .execution_bundle
        .raw_artifact_payloads
        .insert(duplicate.artifact.id.clone(), bytes.clone());
    package
        .execution_bundle
        .refit_artifacts
        .push(duplicate.clone());
    package.artifact_bindings.push(PackageArtifactBinding {
        artifact_id: duplicate.artifact.id,
        load_mode: ArtifactLoadMode::NativePortable,
    });
    package
        .artifact_bindings
        .sort_by(|a, b| a.artifact_id.cmp(&b.artifact_id));
    update_package_fingerprints(&mut package);
    let proof = proof(
        FACET_PREDICTOR_PACKAGE,
        2,
        &serde_json::to_vec(&package).unwrap(),
    );
    let expected = expected_facet_state_members("model", &proof).unwrap();
    assert_eq!(expected.len(), 2);
    assert_eq!(expected[0].member_path, expected[1].member_path);
    let cross_facet = expected_facet_state_members("full_refit", &proof).unwrap();
    assert_ne!(expected[0].member_path, cross_facet[0].member_path);
    let mut reordered = package.clone();
    reordered.execution_bundle.raw_artifact_payloads = package
        .execution_bundle
        .raw_artifact_payloads
        .iter()
        .rev()
        .map(|(id, bytes)| (id.clone(), bytes.clone()))
        .collect();
    update_package_fingerprints(&mut reordered);
    let reordered = proof_for_package(&reordered);
    assert_eq!(
        expected,
        expected_facet_state_members("model", &reordered).unwrap()
    );
    // The same validated package raw map is emitted by the training builder.
    let mut outcome = TrainingOutcome::from_json(ROLE_OUTCOME).unwrap();
    outcome.execution_bundle = package.execution_bundle.clone();
    for lineage in outcome
        .lineage
        .iter_mut()
        .filter(|lineage| lineage.phase == Phase::Refit)
    {
        lineage.artifact_refs = outcome
            .execution_bundle
            .refit_artifacts
            .iter()
            .filter(|record| record.node_id == lineage.node_id)
            .map(|record| record.artifact.clone())
            .collect();
    }
    outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
    outcome.validate().unwrap();
    let package = outcome
        .to_portable_predictor_package(
            "package:deduplicated-role",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap();
    let export = build_training_artifact_facets(&outcome, &package).unwrap();
    let artifact = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "model")
        .unwrap();
    let ArtifactFacetStorage::Embedded { member_paths, .. } = &artifact.storage else {
        panic!("expected embedded model")
    };
    assert_eq!(member_paths.len(), 2); // root plus one physical state member
    validate_facet_state_members(
        artifact,
        &export.context.owner_proofs["model"],
        &export.members,
    )
    .unwrap();
}

fn proof_for_package(package: &PortablePredictorPackage) -> ValidatedOwnerArtifact {
    proof(
        FACET_PREDICTOR_PACKAGE,
        package.schema_version,
        &serde_json::to_vec(package).unwrap(),
    )
}

struct FacetNativeProvider {
    identity: TrainingDataIdentity,
    relations: SampleRelationSet,
    rows: BTreeMap<SampleId, ([f64; 4], f64)>,
    next: std::sync::atomic::AtomicU64,
}

impl RuntimeDataProvider for FacetNativeProvider {
    fn materialize(&self, _: &DataMaterializationRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            kind: HandleKind::Data,
            owner_controller: ControllerId::new("provider:facet-native")?,
        })
    }
    fn make_view(&self, _: &DataViewRequest) -> Result<HandleRef> {
        Ok(HandleRef {
            handle: self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            kind: HandleKind::DataView,
            owner_controller: ControllerId::new("provider:facet-native")?,
        })
    }
    fn training_data_identity(&self, _: &DataBinding) -> Result<Option<TrainingDataIdentity>> {
        Ok(Some(self.identity.clone()))
    }
    fn coordinator_relations(&self, _: &DataBinding) -> Result<Option<SampleRelationSet>> {
        Ok(Some(self.relations.clone()))
    }
    fn numeric_view_capability(&self) -> Result<()> {
        Ok(())
    }
    fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
        let dataset = |view: &DataProviderViewSpec, targets: bool| -> Result<NumericView> {
            let ids = view
                .sample_ids
                .clone()
                .unwrap_or_else(|| self.rows.keys().cloned().collect());
            let mut x = Vec::new();
            let mut y = Vec::new();
            for id in &ids {
                let (row, target) = self.rows.get(id).ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "native facet test view references an absent provider row".into(),
                    )
                })?;
                x.extend_from_slice(row);
                y.push(*target);
            }
            let count = ids.len();
            Ok(NumericView {
                sample_ids: ids,
                x: NumericMatrix {
                    values: x,
                    rows: count,
                    cols: 4,
                },
                y: targets.then_some(NumericMatrix {
                    values: y,
                    rows: count,
                    cols: 1,
                }),
                target_names: vec!["protein".into()],
                y_validity_masks: None,
            })
        };
        Ok(NumericViewData {
            fit: dataset(&request.fit_view, request.phase != Phase::Predict)?,
            prediction: request
                .prediction_view
                .as_ref()
                .map(|view| dataset(view, true))
                .transpose()?,
        })
    }
}

fn current_facet_runtime() -> MethodsRuntime {
    let path = std::env::var("NIRS4ALL_METHODS_LIB")
        .expect("native facet tests require an actual Methods owner library");
    configure_facet_methods_runtime(path).unwrap()
}

fn actual_n4mm3_package(runtime: &MethodsRuntime) -> PortablePredictorPackage {
    let mut request = TrainingRequest::from_json(include_str!(
        "fixtures/methods/artifact_facets/native_role/source_training_request.json"
    ))
    .unwrap();
    let model = request.graph.nodes.first_mut().unwrap();
    model.operator = Some(json!("pls"));
    model.seed_label = None;
    model.params = BTreeMap::from([
        ("n_components".into(), json!(1)),
        (
            "pipeline".into(),
            json!({"schema_version":1,"pipeline_type":"n4m.snv_savgol_smooth.v1","savgol_window":3,"savgol_poly_degree":2}),
        ),
    ]);
    let manifest = request.controller_manifests.first_mut().unwrap();
    manifest.controller_id = ControllerId::new(hpo::METHODS_PLS_CONTROLLER_ID).unwrap();
    manifest.controller_version = "libn4m-2.5".into();
    manifest.operator_selectors =
        serde_json::from_value(json!([{"refs":["pls"],"types":["pls"]}])).unwrap();
    let original_rows: BTreeMap<String, [f64; 4]> = serde_json::from_str(include_str!(
        "fixtures/methods/artifact_facets/native_role/source_provider_rows.json"
    ))
    .unwrap();
    // Provider-owned synthetic test rows. These are never an IO identity or
    // IO-to-DAG projection claim; the native inspector reports the real shape.
    let rows: BTreeMap<SampleId, ([f64; 4], f64)> = original_rows
        .iter()
        .map(|(id, row)| (SampleId::new(id).unwrap(), (*row, row[3])))
        .collect();
    let features: Vec<_> = rows.iter().map(|(id, (x, _))| (id, x)).collect();
    let targets: Vec<_> = rows.iter().map(|(id, (_, y))| (id, y)).collect();
    request.data_identities[0].data_content_fingerprint = format!(
        "{:x}",
        sha2::Sha256::digest(serde_json::to_vec(&features).unwrap())
    );
    request.data_identities[0].target_content_fingerprint = format!(
        "{:x}",
        sha2::Sha256::digest(serde_json::to_vec(&targets).unwrap())
    );
    request.data_identities[0].identity_fingerprint =
        request.data_identities[0].compute_fingerprint().unwrap();
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    request.validate().unwrap();
    let relations: SampleRelationSet = serde_json::from_str(include_str!(
        "fixtures/methods/artifact_facets/native_role/source_relations.json"
    ))
    .unwrap();
    let projection = request.project().unwrap();
    let influence =
        TrainingInfluenceManifest::derive_for_projection(&projection, &request, &relations)
            .unwrap();
    let provider = FacetNativeProvider {
        identity: request.data_identities[0].clone(),
        relations: relations.clone(),
        rows,
        next: std::sync::atomic::AtomicU64::new(1),
    };
    let mut controllers = RuntimeControllerRegistry::new();
    register_methods(&mut controllers, runtime.clone()).unwrap();
    let mut store = InMemoryArtifactStore::new();
    let outcome = execute_training(TrainingExecutionInput {
        request: &request,
        outcome_id: "outcome:facet-n4mm3".into(),
        run_id: RunId::new("run:facet-n4mm3").unwrap(),
        bundle_id: BundleId::new("bundle:facet-n4mm3").unwrap(),
        controllers: &controllers,
        data_provider: &provider,
        relations: &relations,
        training_influence: &influence,
        artifact_store: &mut store,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    outcome
        .to_portable_predictor_package(
            "package:facet-n4mm3",
            FittedArtifactMode::PortableRequired,
            ArtifactLoadMode::NativePortable,
        )
        .unwrap()
}

#[test]
fn facet_inspector_reports_actual_n4mm3_and_refuses_structurally_valid_descriptor_mismatch() {
    if !crate::test_runtime::available() {
        return;
    }
    let runtime = current_facet_runtime();
    let package = actual_n4mm3_package(&runtime);
    let validated = proof_for_package(&package);
    let report = inspect_facet_model_states_with_methods(&validated, &runtime).unwrap();
    assert!(!report.is_empty());
    assert!(report
        .iter()
        .all(|item| item.verdict.status == FacetSemanticStatus::Validated
            && item
                .native_descriptor
                .as_ref()
                .is_some_and(|descriptor| descriptor.format_version == 3)));
    let mut changed = package.clone();
    let descriptor = changed.execution_bundle.refit_artifacts[0]
        .artifact
        .native_predictor_descriptor
        .as_mut()
        .unwrap();
    descriptor.writer_abi.patch += 1;
    descriptor.descriptor_fingerprint = descriptor.compute_fingerprint().unwrap();
    update_package_fingerprints(&mut changed);
    let structurally_valid = proof_for_package(&changed);
    assert!(matches!(
        inspect_facet_model_states_with_methods(&structurally_valid, &runtime),
        Err(FacetRefusal::Mismatch { .. })
    ));
    let (_, role, _) = role_source();
    let role = proof_for_package(&role);
    let opaque = inspect_facet_model_states_with_methods(&role, &runtime).unwrap();
    assert!(!opaque.is_empty());
    assert!(opaque.iter().all(
        |item| item.verdict.status == FacetSemanticStatus::Unverified
            && item.native_descriptor.is_none()
    ));
    // The OnceLock path cannot switch, even while a Context exists. This is
    // a real refusal check, not a successful model-execution qualification.
    let _context = n4m::Context::new().unwrap();
    configure_facet_methods_runtime(runtime.library_path()).unwrap();
    assert!(matches!(
        configure_facet_methods_runtime(std::env::current_exe().unwrap()),
        Err(FacetRefusal::RuntimeUnavailable { .. })
    ));
    assert!(matches!(
        configure_facet_methods_runtime("/tmp/absent-facet-methods-runtime.so"),
        Err(FacetRefusal::RuntimeUnavailable { .. })
    ));
}

#[test]
fn native_role_capture_exactly_matches_direct_owner_producer_and_validates_members() {
    const GRAPH: &[u8] =
        include_bytes!("fixtures/methods/artifact_facets/native_role/capture/facets.json");
    const INVENTORY: &[u8] =
        include_bytes!("fixtures/methods/artifact_facets/native_role/capture/inventory.json");
    let mut fresh =
        build_training_artifact_facets_from_bytes(ROLE_OUTCOME.as_bytes(), ROLE_PACKAGE.as_bytes())
            .unwrap();
    fresh.validate().unwrap();
    assert_eq!(serde_json::to_vec_pretty(&fresh.graph).unwrap(), GRAPH);
    let committed_graph =
        ArtifactFacetGraph::from_json(std::str::from_utf8(GRAPH).unwrap()).unwrap();
    let committed_members: BTreeMap<String, Vec<u8>> = [
        (
            "dagml/facets/9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4/states/6b30609253276c3da627257ada78ad1ee1eaa8ffff70515fc491c30e9d666905.bin",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/facets/9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4/states/6b30609253276c3da627257ada78ad1ee1eaa8ffff70515fc491c30e9d666905.bin").as_slice(),
        ),
        (
            "dagml/model.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/model.json").as_slice(),
        ),
        (
            "dagml/plan.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/plan.json").as_slice(),
        ),
        (
            "dagml/prediction.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/prediction.json").as_slice(),
        ),
        (
            "dagml/recipe.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/recipe.json").as_slice(),
        ),
        (
            "dagml/result.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/result.json").as_slice(),
        ),
        (
            "dagml/run.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/run.json").as_slice(),
        ),
        (
            "dagml/score.json",
            include_bytes!("fixtures/methods/artifact_facets/native_role/capture/dagml/score.json").as_slice(),
        ),
    ]
    .into_iter()
    .map(|(path, bytes)| (path.into(), bytes.to_vec()))
    .collect();
    assert_eq!(fresh.members, committed_members);
    let inventory = fresh
        .members
        .iter()
        .map(|(path, bytes)| {
            (
                path,
                json!({"byte_length": bytes.len(), "sha256": format!("{:x}", sha2::Sha256::digest(bytes))}),
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(serde_json::to_vec_pretty(&inventory).unwrap(), INVENTORY);

    // Stored links.json is diagnostic only. Recreate validation using live
    // owner proofs and every exact committed member, never a stored verdict.
    fresh.graph = committed_graph;
    fresh.members = committed_members;
    fresh.validate().unwrap();
    for artifact in &fresh.graph.artifacts {
        if matches!(artifact.storage, ArtifactFacetStorage::Embedded { .. }) {
            let proof = &fresh.context.owner_proofs[&artifact.id];
            let states = validate_facet_members(artifact, proof, &fresh.members).unwrap();
            if artifact.kind == ArtifactFacetKind::Model {
                assert_eq!(states.len(), 1);
                assert_eq!(
                    fresh.members[&states[0].member_path],
                    include_bytes!(
                        "fixtures/methods/artifact_facets/native_role/source_role_pipeline_0.raw.json"
                    )
                );
            } else {
                assert!(states.is_empty());
            }
        }
    }
}
// Immutable run02 capture from the public synthetic parity oracle; see provenance.json.
const JS_ROLE_V2_INITIAL: &[u8] =
    include_bytes!("fixtures/methods/artifact_facets/js_role_v2/initial_refit.json");

fn js_role_v2_source() -> (InitialFullRefitPackage, serde_json::Value) {
    let package =
        InitialFullRefitPackage::from_json(std::str::from_utf8(JS_ROLE_V2_INITIAL).unwrap())
            .unwrap();
    let id = &package.artifacts[0].record.artifact.id;
    let wrapper = serde_json::from_slice(&package.raw_artifact_payloads[id]).unwrap();
    (package, wrapper)
}

// Negative copies bind transport bytes and use the existing owner plan/package
// fingerprint APIs. The original capture and opaque state bytes are never fitted.
fn reseal_js_role_v2_candidate(
    package: &mut InitialFullRefitPackage,
    wrapper: &mut serde_json::Value,
    rebuild_plan: bool,
) {
    if rebuild_plan {
        let plan = &package.effective_plan;
        let mut registry = ControllerRegistry::new();
        for manifest in plan.controller_manifests.values() {
            registry.register(manifest.clone()).unwrap();
        }
        let rebuilt = build_execution_plan(
            plan.id.clone(),
            plan.graph_plan.graph.clone(),
            plan.campaign.clone(),
            &registry,
        )
        .unwrap();
        let node = &rebuilt.node_plans[&package.artifacts[0].record.node_id];
        let record = &mut package.artifacts[0].record;
        record.controller_id = node.controller_id.clone();
        record.artifact.controller_id = node.controller_id.clone();
        record.params_fingerprint = node.params_fingerprint.clone();
        wrapper["params_fingerprint"] = json!(node.params_fingerprint);
        package.effective_plan_fingerprint =
            parse_typed_json(&serde_json::to_string(&rebuilt).unwrap())
                .unwrap()
                .fingerprint()
                .unwrap();
        package.effective_plan = rebuilt;
    }
    let bytes = serde_json::to_vec(wrapper).unwrap();
    let raw = format!("{:x}", sha2::Sha256::digest(&bytes));
    let artifact = &mut package.artifacts[0].record.artifact;
    artifact.content_fingerprint = Some(raw.clone());
    artifact.size_bytes = Some(bytes.len() as u64);
    artifact.uri = Some(format!("artifacts/{raw}.json"));
    package
        .raw_artifact_payloads
        .insert(artifact.id.clone(), bytes);
    package.package_fingerprint = package.compute_fingerprint().unwrap();
    package.validate().unwrap();
}

#[test]
fn genuine_js_v2_initial_refit_facets_preserve_bytes_and_bind_recipe() {
    assert_eq!(
        format!("{:x}", sha2::Sha256::digest(JS_ROLE_V2_INITIAL)),
        "20552dc6779a742f8cddc02a13cf7c3c14056144054fc516a461a4c1def3a918"
    );
    let (package, wrapper) = js_role_v2_source();
    let validated = proof(FACET_INITIAL_REFIT, 1, JS_ROLE_V2_INITIAL);
    assert_eq!(validated.original_bytes(), JS_ROLE_V2_INITIAL);
    assert_eq!(
        validated.identity().fingerprint,
        "27bf09eb9aa7bf96e6c72cea45690d75a96b13d6967f3500cdeeaa67668b42ab"
    );
    assert_eq!(package.package_id, "package:web-holdout");
    assert_eq!(package.run_id.as_str(), "run:web-holdout-refit");
    assert_eq!(package.variant_id.as_str(), "variant:base");
    assert_eq!(
        package
            .training_sample_ids
            .iter()
            .map(|id| id.as_str())
            .collect::<Vec<_>>(),
        [
            "p3", "p20", "p12", "p27", "p8", "p30", "p15", "p25", "p33", "p37", "p0", "p17", "p6",
            "p10", "p23", "p28", "p26", "p29", "p11", "p31", "p4", "p14", "p32", "p13", "p39",
            "p22", "p35", "p1",
        ]
    );
    let source_s = package
        .training_envelope
        .relation_fingerprint
        .as_deref()
        .unwrap();
    let canonical_c = package.training_relations.fingerprint().unwrap();
    assert_eq!(
        source_s,
        "2395c9d0ee44f21670136244ec9fcd4aac321755d83b67e2575d5176b234a257"
    );
    assert_eq!(
        canonical_c,
        "10404fec25008afabeff39ca5e7ba036bff93eecbcf0a4635bcbdf9ed93b8179"
    );
    assert_ne!(source_s, canonical_c);
    assert_eq!(
        package.training_envelope.coordinator_relations.as_ref(),
        Some(&package.training_relations)
    );
    let record = &package.artifacts[0].record;
    let node = &package.effective_plan.node_plans[&record.node_id];
    let base = &node.params["pipeline_steps_v1"];
    assert_eq!(base[2]["params"]["n_components"], json!(2));
    assert_eq!(node.params["n_components"], json!(6));
    assert_eq!(wrapper["steps"][2]["params"]["n_components"], json!(6));
    assert_eq!(wrapper["steps"][0], base[0]);
    assert_eq!(wrapper["steps"][1], base[1]);
    let mut selected = base.clone();
    selected[2]["params"]["n_components"] = json!(6);
    assert_eq!(wrapper["steps"], selected);
    let raw = &package.raw_artifact_payloads[&record.artifact.id];
    assert_eq!(
        format!("{:x}", sha2::Sha256::digest(raw)),
        "2953f40d1e132f225a10baef73842649eed82d57560bff329cfb6313f49485e9"
    );
    let export = build_initial_refit_artifact_facets(&package).unwrap();
    export.validate().unwrap();
    let exported: InitialFullRefitPackage =
        serde_json::from_slice(&export.members["dagml/full_refit.json"]).unwrap();
    assert_eq!(exported, package);
    let full_refit = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "full_refit")
        .unwrap();
    let members = validate_facet_state_members(
        full_refit,
        &export.context.owner_proofs["full_refit"],
        &export.members,
    )
    .unwrap();
    assert_eq!(members.len(), 1);
    assert_eq!(&export.members[&members[0].member_path], raw);
    assert_eq!(
        export.context.owner_proofs["full_refit"].identity(),
        validated.identity()
    );
}

#[test]
fn js_v2_role_facets_refuse_profile_and_recipe_mismatches() {
    for (case, expected) in [
        ("v2-under-v1-plugin", "unknown field"),
        (
            "v1-schema-under-v2-plugin",
            "exact WASM 1.1.0 pipeline_steps.v1 profile",
        ),
        ("v1-wrapper-under-v2-plugin", "missing field"),
        (
            "unknown-plugin-version",
            "trusted Methods RolePipeline RAW codec",
        ),
        ("other-host-v2", "trusted Methods RolePipeline RAW codec"),
        ("wrong-controller", "trusted Methods RolePipeline RAW codec"),
        (
            "wrong-node-version",
            "exact effective WASM 1.1.0 controller",
        ),
        (
            "wrong-wrapper-version",
            "exact WASM 1.1.0 pipeline_steps.v1 profile",
        ),
        (
            "wrong-profile",
            "exact WASM 1.1.0 pipeline_steps.v1 profile",
        ),
        ("unknown-wrapper-field", "unknown field"),
        (
            "missing-node-recipe",
            "requires explicit node.params.pipeline_steps_v1",
        ),
        (
            "operator-only-recipe",
            "requires explicit node.params.pipeline_steps_v1",
        ),
        ("empty-node-recipe", "needs a nonempty recipe"),
        (
            "conflicting-operator-recipe",
            "operator.steps differs from its base",
        ),
        (
            "saved-selected-param",
            "saved recipe differs from its effective graph",
        ),
        (
            "saved-preprocessing-param",
            "saved recipe differs from its effective graph",
        ),
        ("ambiguous-step", "steps need one nonempty class/methodId"),
        ("null-step-params", "steps need one nonempty class/methodId"),
        (
            "nested-reserved-key",
            "steps need one nonempty class/methodId",
        ),
    ] {
        let (mut package, mut wrapper) = js_role_v2_source();
        let mut rebuild_plan = false;
        match case {
            "v2-under-v1-plugin" => {
                package.artifacts[0].record.artifact.plugin_version = Some("1.0.0".into());
            }
            "v1-schema-under-v2-plugin" => {
                wrapper["schema"] = json!("dagml.methods.regression.v1");
            }
            "v1-wrapper-under-v2-plugin" => {
                wrapper["schema"] = json!("dagml.methods.regression.v1");
                let fields = wrapper.as_object_mut().unwrap();
                fields.remove("controller_version");
                fields.remove("recipe_profile");
            }
            "unknown-plugin-version" => {
                package.artifacts[0].record.artifact.plugin_version = Some("1.2.0".into());
            }
            "other-host-v2" => {
                package.artifacts[0].record.artifact.plugin =
                    Some("dagml.methods.python.regression".into());
            }
            "wrong-controller" | "wrong-node-version" => {
                let manifests = &mut package.effective_plan.controller_manifests;
                let id = package.artifacts[0].record.controller_id.clone();
                let mut manifest = manifests.remove(&id).unwrap();
                if case == "wrong-controller" {
                    manifest.controller_id = ControllerId::new("controller:other").unwrap();
                } else {
                    manifest.controller_version = "1.0.0".into();
                }
                manifests.insert(manifest.controller_id.clone(), manifest);
                rebuild_plan = true;
            }
            "wrong-wrapper-version" => wrapper["controller_version"] = json!("1.0.0"),
            "wrong-profile" => wrapper["recipe_profile"] = json!("other"),
            "unknown-wrapper-field" => wrapper["unknown"] = json!(true),
            "missing-node-recipe"
            | "operator-only-recipe"
            | "empty-node-recipe"
            | "conflicting-operator-recipe" => {
                let node = &mut package.effective_plan.graph_plan.graph.nodes[0];
                let base = node.params["pipeline_steps_v1"].clone();
                match case {
                    "missing-node-recipe" => {
                        node.params.remove("pipeline_steps_v1");
                    }
                    "operator-only-recipe" => {
                        node.operator.as_mut().unwrap()["steps"] = base;
                        node.params.remove("pipeline_steps_v1");
                    }
                    "empty-node-recipe" => {
                        node.params.insert("pipeline_steps_v1".into(), json!([]));
                    }
                    "conflicting-operator-recipe" => {
                        node.operator.as_mut().unwrap()["steps"] = base;
                        node.operator.as_mut().unwrap()["steps"][2]["params"]["n_components"] =
                            json!(6);
                    }
                    _ => unreachable!(),
                }
                rebuild_plan = true;
            }
            "saved-selected-param" => wrapper["steps"][2]["params"]["n_components"] = json!(2),
            "saved-preprocessing-param" => wrapper["steps"][1]["params"]["deriv"] = json!(1),
            "ambiguous-step" => {
                wrapper["steps"][0]["class"] = json!("n4m:preprocessing.scatter.snv");
            }
            "null-step-params" => wrapper["steps"][0]["params"] = serde_json::Value::Null,
            "nested-reserved-key" => {
                wrapper["steps"][0]["params"]["pipeline_steps_v1"] = json!([]);
            }
            _ => unreachable!(),
        }
        reseal_js_role_v2_candidate(&mut package, &mut wrapper, rebuild_plan);
        let bytes = serde_json::to_vec(&package).unwrap();
        let refusal = nirs4all::methods::validate_methods_facet_bytes(
            &FacetContentType::new(FACET_INITIAL_REFIT, 1),
            &bytes,
        )
        .unwrap_err()
        .to_string();
        assert!(refusal.contains(expected), "{case}: {refusal}");
    }
}

#[test]
fn js_v2_role_facets_keep_state_inventory_opaque_and_bounded() {
    let (_, wrapper) = js_role_v2_source();
    let states: Vec<Vec<u8>> = serde_json::from_value(wrapper["states"].clone()).unwrap();
    assert_eq!(
        states.iter().map(Vec::len).collect::<Vec<_>>(),
        [202, 308, 5329]
    );
    for (state, sha) in states.iter().zip([
        "3465c352ca03eb6260debef987d0fb5e1f2e4d9b52c44618acc12d4ff3411ff1",
        "2eba4a3e1257fa268d06ce15a18dec0d4ea6d515954c47d94bdfa3c2aefec2f1",
        "79c5fe6d80c6b722f7cb44f22d66edc274d3f70dbecf46c7010eb68b5a16f5b1",
    ]) {
        assert!(state.starts_with(b"N4ME"));
        assert_eq!(format!("{:x}", sha2::Sha256::digest(state)), sha);
    }
    let validated = proof(FACET_INITIAL_REFIT, 1, JS_ROLE_V2_INITIAL);
    let inspection = inspect_facet_model_states(&validated).unwrap();
    assert_eq!(inspection.len(), 1);
    assert!(inspection.iter().all(|state| {
        state.verdict.status == FacetSemanticStatus::Unverified && state.native_descriptor.is_none()
    }));
    for case in ["empty-buffer", "missing-buffer", "extra-buffer", "non-n4me"] {
        let (mut package, mut wrapper) = js_role_v2_source();
        let states = wrapper["states"].as_array_mut().unwrap();
        match case {
            "empty-buffer" => states[0] = json!([]),
            "missing-buffer" => {
                states.pop();
            }
            "extra-buffer" => states.push(states[0].clone()),
            "non-n4me" => states[0][0] = json!(0),
            _ => unreachable!(),
        }
        reseal_js_role_v2_candidate(&mut package, &mut wrapper, false);
        let refusal = nirs4all::methods::validate_methods_facet_bytes(
            &FacetContentType::new(FACET_INITIAL_REFIT, 1),
            &serde_json::to_vec(&package).unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            refusal.contains("complete native recipe and state sequence"),
            "{case}: {refusal}"
        );
    }
}

//! Regressor trained on the synthetic interleaved record in n4a_native_actions_v1/data.rs.
//! Source: dagml/result.json from the PLS owner test recipe, Methods 1.7 (ABI 2.29).
use dag_ml_core::{ArtifactLoadMode, EstimatorRole, FittedArtifactMode, TrainingOutcome};
use nirs4all::{
    native_pipeline_contract::validate_pipeline,
    result_projection::project_training_predictions_json,
};
use serde_json::json;

#[test]
fn signed_estimator_contradictions_are_refused_by_projection_and_pipeline() {
    let pipeline = include_str!("fixtures/methods/estimator_pipeline.json");
    let changes: std::collections::BTreeMap<String, Vec<(String, String)>> =
        serde_json::from_str(include_str!("fixtures/methods/estimator_mutations.json")).unwrap();
    let base: serde_json::Value = serde_json::from_str(pipeline).unwrap();
    let original: TrainingOutcome =
        serde_json::from_value(base["training_outcome"].clone()).unwrap();
    for (mutation, message) in [
        ("valid", ""),
        ("role", "cannot be owned"),
        ("format", "unsupported native estimator descriptor"),
        ("missing", "must carry a native estimator descriptor"),
    ] {
        let mut outcome = original.clone();
        let artifact = &mut outcome.execution_bundle.refit_artifacts[0].artifact;
        let descriptor = artifact.native_estimator_descriptor.as_mut().unwrap();
        match mutation {
            "role" => descriptor.roles = vec![EstimatorRole::Classifier],
            "format" => descriptor.format = "OTHER".into(),
            _ => {}
        }
        descriptor.descriptor_fingerprint = descriptor.compute_fingerprint().unwrap();
        if mutation == "missing" {
            artifact.native_estimator_descriptor = None;
        }
        for reference in outcome
            .lineage
            .iter_mut()
            .flat_map(|record| &mut record.artifact_refs)
        {
            if reference.id == artifact.id {
                reference.clone_from(artifact);
            }
        }
        outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
        let text = serde_json::to_string(&outcome).unwrap();
        TrainingOutcome::from_json(&text).unwrap();
        let package = outcome
            .to_portable_predictor_package(
                "package:descriptor",
                FittedArtifactMode::PortableRequired,
                ArtifactLoadMode::NativePortable,
            )
            .unwrap();
        let source = &package
            .template
            .campaign
            .data_bindings
            .values()
            .next()
            .unwrap()[0]
            .source_ids[0];
        let record = json!({
            "schema":"nirs4all.native-pipeline.v1","schema_version":1,
            "config":{"source_id":source,"pipeline":package.template.campaign.metadata["native_pipeline_recipe"]},
            "training_outcome":outcome,"package":package,
        });
        // The binding tests apply the same signed edits without converting
        // uint64 identities through JavaScript numbers.
        let mut edited = pipeline.to_owned();
        if let Some(patches) = changes.get(mutation) {
            for (from, to) in patches {
                edited = edited.replace(from, to);
            }
        }
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&edited).unwrap(),
            record
        );
        let projection = project_training_predictions_json(&text, "fixture", "regression");
        let pipeline = validate_pipeline(&record);
        if mutation == "valid" {
            projection.unwrap();
            pipeline.unwrap();
        } else {
            for error in [projection.unwrap_err(), pipeline.unwrap_err()] {
                assert!(error.contains(message), "{mutation}: {error}");
            }
        }
    }
}

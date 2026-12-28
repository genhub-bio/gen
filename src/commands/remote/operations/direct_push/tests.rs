use std::collections::HashMap;

use gen_core::{HashId, Sha256Hash, config::Workspace};
use gen_http::StatusCode;
use gen_models::assets::{AssetRef, AssetRole, LocalAssetUri};
use rusqlite::blockcachevfs::{StorageFailure, StorageFailureCause, StorageFailurePhase};
use tempfile::tempdir;
use uuid::Uuid;

use super::{super::AssetUploadMode, DirectStorageProvider, should_retry_direct_graph_transfer};
use crate::commands::remote::{
    client::{AssetTransfer, MultipartAssetTransfer, RemoteClientError, RemoteOperation},
    operations::push_session::{DOLT_PUSH_PHASE, PushGraphTransferError},
};

#[test]
fn test_authorization_retry_remains_bounded_to_the_first_attempt() {
    let authorization_error = PushGraphTransferError::Client(RemoteClientError::Http {
        status: StatusCode::FORBIDDEN,
        message: "capability expired".to_string(),
    });

    assert!(should_retry_direct_graph_transfer(&authorization_error, 0));
    assert!(!should_retry_direct_graph_transfer(&authorization_error, 1));

    let storage_error = PushGraphTransferError::Storage {
        primary: Box::new(PushGraphTransferError::database(
            DOLT_PUSH_PHASE,
            rusqlite::Error::InvalidQuery,
        )),
        failure: StorageFailure {
            phase: StorageFailurePhase::StageBlockPut,
            cause: StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_ERROR),
        },
    };
    assert!(should_retry_direct_graph_transfer(&storage_error, 0));
    assert!(!should_retry_direct_graph_transfer(&storage_error, 1));
}
fn missing_asset() -> AssetRef {
    let logical_path = "missing-source.gfa";
    AssetRef {
        id: HashId::convert_str("direct-push-missing-source"),
        uri: LocalAssetUri::asset_uri(logical_path),
        file_type: "gfa".to_string(),
        checksum: Some(Sha256Hash([0x5a; 32])),
        size: Some(1),
        role: AssetRole::Input,
        logical_path: Some(logical_path.to_string()),
        name: None,
        created_on: 1,
        upstream_asset_ref_id: None,
        materialized_checksum: None,
    }
}

fn transfer(
    url: &str,
    already_present: bool,
    multipart: Option<MultipartAssetTransfer>,
) -> AssetTransfer {
    AssetTransfer {
        id: HashId::convert_str("direct-push-transfer"),
        url: url.to_string(),
        upload_headers: Default::default(),
        already_present,
        multipart,
    }
}

#[test]
fn test_gcs_plan_defers_missing_asset_lookup_while_s3_requires_size() {
    let temporary = tempdir().expect("should create asset planning fixture");
    let workspace = Workspace::new(temporary.path().join("workspace"));
    workspace.ensure_gen_dir();
    let asset = missing_asset();
    let assets = HashMap::from([(asset.id, asset.clone())]);

    let mut gcs_plan = DirectStorageProvider::Gcs
        .prepare_upload_plan(&workspace, &assets)
        .expect("GCS planning should not stat local upload sources");
    assert!(gcs_plan.sources.is_empty());
    assert!(gcs_plan.sizes.is_empty());
    let gcs_source = DirectStorageProvider::Gcs
        .take_upload_source(&workspace, &asset, &mut gcs_plan)
        .expect("GCS should resolve the source only when an upload is requested");
    assert!(!gcs_source.exists());

    let s3_error = DirectStorageProvider::S3
        .prepare_upload_plan(&workspace, &assets)
        .err()
        .expect("should fail when S3 cannot size the source");
    assert!(
        s3_error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound),
        "S3 should fail while reading metadata for the missing source"
    );
}

#[test]
fn test_gcs_requires_its_signed_url_and_ignores_r2_transfer_flags() {
    let r2_present_without_url = transfer("", true, None);
    assert!(
        DirectStorageProvider::Gcs
            .upload_mode(&r2_present_without_url, 0)
            .is_err()
    );

    let multipart = MultipartAssetTransfer {
        part_size_bytes: 8 * 1024 * 1024,
        part_count: 1,
        upload_token: "test-upload-token".to_string(),
        parts_url: "https://genhub.example/api/asset-transfers/parts".to_string(),
    };
    let r2_fields_with_google_url = transfer(
        "https://storage.googleapis.com/upload?signature=test",
        true,
        Some(multipart),
    );
    assert!(matches!(
        DirectStorageProvider::Gcs
            .upload_mode(&r2_fields_with_google_url, 8 * 1024 * 1024)
            .expect("GCS should retain its signed single-PUT behavior"),
        AssetUploadMode::SinglePut {
            condition_header: "x-goog-if-generation-match",
            condition_value: "0",
        }
    ));
}

#[test]
fn test_s3_recognizes_existing_and_multipart_uploads_with_target_part_bound() {
    let existing = transfer("", true, None);
    assert!(matches!(
        DirectStorageProvider::S3
            .upload_mode(&existing, 0)
            .expect("S3 should accept an already-present object"),
        AssetUploadMode::AlreadyPresent
    ));

    let multipart = MultipartAssetTransfer {
        part_size_bytes: 8 * 1024 * 1024,
        part_count: 1,
        upload_token: "test-upload-token".to_string(),
        parts_url: "https://genhub.example/api/asset-transfers/parts".to_string(),
    };
    let multipart_transfer = transfer("", false, Some(multipart));
    assert!(matches!(
        DirectStorageProvider::S3
            .upload_mode(&multipart_transfer, 8 * 1024 * 1024)
            .expect("S3 should accept a valid multipart plan"),
        AssetUploadMode::Multipart(_)
    ));

    let sizes = HashMap::new();
    let request = DirectStorageProvider::S3.asset_transfer_request(
        RemoteOperation::Push,
        "main",
        None,
        None,
        Some(Uuid::from_u128(7)),
        &sizes,
    );
    #[cfg(target_os = "emscripten")]
    let expected_part_size = 64 * 1024 * 1024;
    #[cfg(not(target_os = "emscripten"))]
    let expected_part_size = 1024 * 1024 * 1024;
    assert_eq!(request.max_part_size_bytes, Some(expected_part_size));

    let gcs_request = DirectStorageProvider::Gcs.asset_transfer_request(
        RemoteOperation::Push,
        "main",
        None,
        None,
        Some(Uuid::from_u128(7)),
        &sizes,
    );
    assert_eq!(gcs_request.transfer_id, None);
    assert_eq!(gcs_request.upload_sizes, None);
    assert_eq!(gcs_request.max_part_size_bytes, None);
}

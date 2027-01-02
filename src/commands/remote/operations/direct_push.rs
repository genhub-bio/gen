//! Provider selection and retry coordination for direct GenHub pushes.

use std::{collections::HashMap, error::Error, path::PathBuf};

use gen_core::{HashId, config::Workspace};
use gen_models::assets::AssetRef;
use reqwest::blocking::Client;
use rusqlite::blockcachevfs::CloudConnectionUri;

use super::{
    PushGraphTransferRequest,
    capability::{
        PushCapabilityRenewal, push_capability_renewal, transfer_authorization,
        wrap_push_authorization_error,
    },
    direct_gcs::{self, DirectGraphPushRequest, push_graph_through_direct_session},
    push_session::PushGraphTransferError,
    restore_canonical_url,
};
use crate::commands::remote::{
    client::{RemoteClientError, RemoteOperation},
    login_origin,
    progress::{AssetUploadProgressReporter, GraphStorageProvider},
};

#[derive(Clone, Copy)]
pub(super) struct PushAssetAuthorization {
    pub(super) provider: DirectStorageProvider,
    pub(super) transfer_id: uuid::Uuid,
}

#[derive(Default)]
pub(super) struct AssetUploadPlan {
    pub(super) sources: HashMap<HashId, PathBuf>,
    pub(super) sizes: HashMap<HashId, u64>,
}

pub(super) enum AssetUploadMode<'transfer> {
    AlreadyPresent,
    SinglePut {
        condition_header: &'static str,
        condition_value: &'static str,
    },
    Multipart(&'transfer crate::commands::remote::client::MultipartAssetTransfer),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DirectStorageProvider {
    Gcs,
    S3,
}

impl DirectStorageProvider {
    pub(super) fn from_connection_uri(
        uri: &CloudConnectionUri,
    ) -> Result<Self, PushGraphTransferError> {
        if uri.s3_credentials().is_some() {
            Ok(Self::S3)
        } else if uri.gcs_access_token().is_some() {
            Ok(Self::Gcs)
        } else {
            Err(PushGraphTransferError::Protocol(
                "GenHub returned an invalid direct object-storage database URI".to_string(),
            ))
        }
    }

    pub(super) fn progress_provider(self) -> GraphStorageProvider {
        match self {
            Self::Gcs => GraphStorageProvider::Gcs,
            Self::S3 => GraphStorageProvider::S3Compatible,
        }
    }

    pub(super) fn display_name(self) -> &'static str {
        self.progress_provider().name()
    }

    pub(super) fn configure_session(
        self,
        options: rusqlite::blockcachevfs::BlockCacheSessionOptions,
        renewal: &PushCapabilityRenewal,
    ) -> rusqlite::blockcachevfs::BlockCacheSessionOptions {
        match self {
            Self::Gcs => direct_gcs::configure_session(options, renewal),
            Self::S3 => super::direct_s3::configure_session(options, renewal),
        }
    }

    pub(super) fn prepare_upload_plan(
        self,
        workspace: &Workspace,
        assets: &HashMap<HashId, AssetRef>,
    ) -> Result<AssetUploadPlan, Box<dyn Error>> {
        match self {
            Self::Gcs => Ok(AssetUploadPlan::default()),
            Self::S3 => super::direct_s3::prepare_upload_plan(workspace, assets),
        }
    }

    pub(super) fn asset_transfer_request<'request>(
        self,
        operation: RemoteOperation,
        branch: &'request str,
        from_commit: Option<&'request gen_core::DoltHashId>,
        to_commit: Option<&'request gen_core::DoltHashId>,
        transfer_id: Option<uuid::Uuid>,
        upload_sizes: &'request HashMap<HashId, u64>,
    ) -> crate::commands::remote::client::AssetTransferRequest<'request> {
        match self {
            Self::Gcs => {
                super::direct_gcs::asset_transfer_request(operation, branch, from_commit, to_commit)
            }
            Self::S3 => super::direct_s3::asset_transfer_request(
                operation,
                branch,
                from_commit,
                to_commit,
                transfer_id,
                upload_sizes,
            ),
        }
    }

    pub(super) fn take_upload_source(
        self,
        workspace: &Workspace,
        asset: &AssetRef,
        plan: &mut AssetUploadPlan,
    ) -> Result<PathBuf, Box<dyn Error>> {
        match self {
            Self::Gcs => super::asset_upload_source_path(workspace, asset),
            Self::S3 => plan
                .sources
                .remove(&asset.id)
                .ok_or_else(|| "asset upload source path disappeared".into()),
        }
    }

    pub(super) fn upload_mode<'transfer>(
        self,
        transfer: &'transfer crate::commands::remote::client::AssetTransfer,
        length: u64,
    ) -> Result<AssetUploadMode<'transfer>, Box<dyn Error>> {
        match self {
            Self::Gcs => direct_gcs::upload_mode(transfer),
            Self::S3 => super::direct_s3::upload_mode(transfer, length),
        }
    }

    pub(super) fn upload_multipart(
        self,
        client: &Client,
        asset: &AssetRef,
        job: &super::AssetUploadJob<'_>,
        multipart: &crate::commands::remote::client::MultipartAssetTransfer,
        length: u64,
        progress: &AssetUploadProgressReporter,
    ) -> Result<crate::commands::remote::client::MultipartAssetUploadReceipt, Box<dyn Error>> {
        match self {
            Self::Gcs => Err("GCS asset transfer unexpectedly requested multipart upload".into()),
            Self::S3 => super::direct_s3::upload_asset_multipart(
                client, asset, job, multipart, length, progress,
            ),
        }
    }

    pub(super) fn abort_uploads(
        self,
        repository: &crate::commands::remote::client::RepositoryRemote,
        uploads: &[crate::commands::remote::client::MultipartAssetUploadReceipt],
    ) {
        if self == Self::S3 {
            super::direct_s3::abort_multipart_uploads_best_effort(repository, uploads);
        }
    }

    pub(super) fn abort_transfers(
        self,
        repository: &crate::commands::remote::client::RepositoryRemote,
        transfers: &[crate::commands::remote::client::AssetTransfer],
    ) {
        if self == Self::S3 {
            super::direct_s3::abort_multipart_transfers_best_effort(repository, transfers);
        }
    }

    pub(super) fn abort_transfer(
        self,
        repository: &crate::commands::remote::client::RepositoryRemote,
        id: HashId,
        upload_token: &str,
    ) {
        if self == Self::S3 {
            super::direct_s3::abort_multipart_transfer_best_effort(repository, id, upload_token);
        }
    }

    pub(super) const fn staging_destination(self) -> &'static str {
        match self {
            Self::Gcs => "GCS",
            Self::S3 => "private storage",
        }
    }
}

/// The persisted session UUID lets an interrupted push resume its accepted storage session.
///
/// `execute_push` calls this after recording the operation's session token; it retries authorization
/// and publishes only after the session validates staging.
pub(super) fn run_push_graph_transfer(
    request: PushGraphTransferRequest<'_>,
) -> Result<PushCapabilityRenewal, Box<dyn Error>> {
    let PushGraphTransferRequest {
        graph,
        remote,
        branch,
        force,
        idempotency_token,
        expected_transfer_id,
        destination_hash,
        progress,
    } = request;
    let mut last_error = None;
    let mut expected_session_identity: Option<PushCapabilityRenewal> = None;
    for attempt in 0..DIRECT_GRAPH_TRANSFER_ATTEMPTS {
        if attempt > 0 {
            progress.println(&format!(
                "Retrying direct object-storage graph transfer (attempt {}/{DIRECT_GRAPH_TRANSFER_ATTEMPTS})...",
                attempt + 1,
            ));
        }
        let authorization_result = {
            let _heartbeat = progress.heartbeat("requesting GenHub direct-push capability");
            if attempt == 0 {
                transfer_authorization(
                    remote,
                    RemoteOperation::Push,
                    Some(branch),
                    force,
                    Some(idempotency_token),
                    login_origin,
                )
            } else {
                transfer_authorization(
                    remote,
                    RemoteOperation::Push,
                    Some(branch),
                    force,
                    Some(idempotency_token),
                    |_| Err("interactive login is unavailable during a push retry".into()),
                )
            }
        };
        let authorization = authorization_result.map_err(wrap_push_authorization_error)?;
        let Some(capability) = authorization.direct_push.as_ref() else {
            restore_canonical_url(graph, remote);
            return Err(Box::new(PushGraphTransferError::Protocol(
                "GenHub push capability did not include a direct storage session".to_string(),
            )));
        };
        let response = authorization
            .capability_response
            .clone()
            .ok_or_else(|| "GenHub push capability response was missing".to_string())?;
        if let Some(expected_session_identity) = expected_session_identity.as_ref() {
            expected_session_identity.validate_session_identity(&response)?;
        }
        let expected_transfer_id = expected_transfer_id.unwrap_or(
            authorization
                .push_lease
                .ok_or_else(|| "GenHub push capability did not include a lease".to_string())?
                .transfer_id,
        );
        let renewal = push_capability_renewal(
            remote,
            branch,
            force,
            idempotency_token,
            expected_transfer_id,
            response,
        )?;
        if expected_session_identity.is_none() {
            expected_session_identity = Some(renewal.clone());
        }
        if capability.session_id != idempotency_token {
            restore_canonical_url(graph, remote);
            return Err(Box::new(PushGraphTransferError::Protocol(
                "GenHub returned a direct-push session that does not match the idempotency token"
                    .to_string(),
            )));
        }
        let transfer_result = push_graph_through_direct_session(DirectGraphPushRequest {
            graph,
            remote,
            branch,
            force,
            destination_hash,
            renewal: &renewal,
            attempt: attempt + 1,
            progress,
        });
        match transfer_result {
            Ok(()) => {
                restore_canonical_url(graph, remote);
                return Ok(renewal);
            }
            Err(error) if should_retry_direct_graph_transfer(&error, attempt) => {
                restore_canonical_url(graph, remote);
                last_error = Some(error);
            }
            Err(error) if error.is_stale_session() => {
                restore_canonical_url(graph, remote);
                if matches!(
                    &error,
                    PushGraphTransferError::Client(RemoteClientError::StaleGraphSession)
                ) {
                    return Err(Box::new(PushGraphTransferError::StaleSessionConfirmed));
                }
                let confirmation = {
                    let _heartbeat =
                        progress.heartbeat("confirming the stale graph session with GenHub");
                    renewal.confirm_stale_session()
                };
                return match confirmation {
                    Ok(true) => Err(Box::new(PushGraphTransferError::StaleSessionConfirmed)),
                    Ok(false) => Err(Box::new(error)),
                    Err(confirmation) => {
                        Err(Box::new(PushGraphTransferError::StaleSessionCheckFailed {
                            primary: Box::new(error),
                            confirmation: Box::new(confirmation),
                        }))
                    }
                };
            }
            Err(error) => {
                restore_canonical_url(graph, remote);
                if error.is_non_fast_forward()
                    && let Err(abort_error) = {
                        let _heartbeat =
                            progress.heartbeat("releasing the rejected GenHub push lease");
                        renewal.abort()
                    }
                {
                    return Err(Box::new(PushGraphTransferError::Abort {
                        primary: Box::new(error),
                        abort: Box::new(abort_error),
                    }));
                }
                return Err(Box::new(error));
            }
        }
    }
    restore_canonical_url(graph, remote);
    Err(Box::new(
        last_error.expect("should retain a retryable graph transfer error"),
    ))
}

const DIRECT_GRAPH_TRANSFER_ATTEMPTS: usize = 2;

fn should_retry_direct_graph_transfer(error: &PushGraphTransferError, attempt: usize) -> bool {
    attempt == 0
        && (error.is_authorization_error()
            || error.is_retryable_staged_block_put_transport_failure())
}

#[cfg(test)]
mod tests {
    use reqwest::StatusCode;
    use rusqlite::blockcachevfs::{StorageFailure, StorageFailureCause, StorageFailurePhase};

    use super::should_retry_direct_graph_transfer;
    use crate::commands::remote::{
        client::RemoteClientError,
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
}

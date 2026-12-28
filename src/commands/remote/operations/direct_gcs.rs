//! Session-owned direct object-storage graph staging for GenHub pushes.
//!
//! A push stages Dolt blocks through a native loopback RemoteServer and validates the requested branch
//! against the local destination. GenHub publishes the manifest only after staging succeeds.
//! Accepted checkpoints can be reused after interruption; a server-confirmed stale checkpoint is
//! surfaced to the operation coordinator so it can begin a fresh session. Cleanup keeps the
//! original Dolt/storage failure visible when temporary server cleanup also fails.

use std::collections::BTreeMap;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use std::path::Path;

use gen_core::DoltHashId;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use gen_models::db::GraphConnection;
use rusqlite::blockcachevfs::{BlockCacheSessionOptions, CloudConnectionUri};
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use rusqlite::{
    RemoteServer, RemoteServerOptions, SessionOperationId, SessionOperationStatus, SessionScope,
    blockcachevfs::StorageFailure,
};
use url::Url;

use super::capability::PushCapabilityRenewal;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use super::{
    DirectStorageProvider, ensure_graph_remote, is_non_fast_forward_push_error,
    push_graph_branch_with_progress,
    push_session::{
        DIRECT_PUSH_STAGE_PHASE, DOLT_PUSH_PHASE, PushGraphTransferError, safe_graph_error_context,
    },
};
use crate::commands::remote::client::{
    AssetTransfer, AssetTransferRequest, DirectPushCapability, RemoteOperation,
};
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use crate::commands::remote::progress::{GraphUploadProgressReporter, TransferProgress};

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
const DIRECT_STORAGE_UPLOAD_CONCURRENCY: u32 = 10;

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
#[derive(Clone, Copy, Eq, PartialEq)]
enum DirectPushCloseMode {
    CompleteTransfer,
    PreserveFailure,
}

/// Installs the legacy GCS CAB refresh callback on the shared session options.
pub(super) fn configure_session(
    options: BlockCacheSessionOptions,
    renewal: &PushCapabilityRenewal,
) -> BlockCacheSessionOptions {
    let renewal_callback = renewal.clone();
    options.auth_callback(move |_storage, _project, _container, reason| {
        renewal_callback.auth_token(reason)
    })
}

pub(super) fn validate_capability_scope(
    repository_api_base: &Url,
    direct_push: &DirectPushCapability,
    uri: &CloudConnectionUri,
) -> Result<(), &'static str> {
    if uri.gcs_access_token().is_none() {
        return Err("GenHub returned an invalid direct object-storage database URI");
    }
    let repository_origin = repository_api_base.origin().ascii_serialization();
    if !same_http_origin(&repository_origin, &direct_push.publish_url) {
        return Err("GenHub returned a direct-push publication URL outside the repository origin");
    }
    if !same_http_origin(&repository_origin, &direct_push.abort_url) {
        return Err("GenHub returned a direct-push abort URL outside the repository origin");
    }
    Ok(())
}

fn same_http_origin(expected_origin: &str, candidate_url: &str) -> bool {
    let Ok(expected) = Url::parse(expected_origin) else {
        return false;
    };
    let Ok(candidate) = Url::parse(candidate_url) else {
        return false;
    };
    matches!(candidate.scheme(), "http" | "https")
        && candidate.username().is_empty()
        && candidate.password().is_none()
        && candidate.fragment().is_none()
        && expected.origin() == candidate.origin()
}

pub(super) fn asset_transfer_request<'request>(
    operation: RemoteOperation,
    branch: &'request str,
    from_commit: Option<&'request DoltHashId>,
    to_commit: Option<&'request DoltHashId>,
) -> AssetTransferRequest<'request> {
    AssetTransferRequest {
        operation,
        branch,
        from_commit,
        to_commit,
        transfer_id: None,
        upload_sizes: None,
        max_part_size_bytes: None,
    }
}

pub(super) fn upload_mode<'transfer>(
    transfer: &'transfer AssetTransfer,
) -> Result<super::AssetUploadMode<'transfer>, Box<dyn std::error::Error>> {
    if transfer.url.is_empty() {
        return Err("asset transfer did not include an upload capability".into());
    }
    let (condition_header, condition_value) = upload_precondition(&transfer.upload_headers)?;
    Ok(super::AssetUploadMode::SinglePut {
        condition_header,
        condition_value,
    })
}

pub(super) fn upload_precondition(
    upload_headers: &BTreeMap<String, String>,
) -> Result<(&'static str, &'static str), Box<dyn std::error::Error>> {
    if upload_headers.is_empty() {
        return Ok(("x-goog-if-generation-match", "0"));
    }
    if upload_headers.len() == 1
        && upload_headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("x-goog-if-generation-match") && value == "0"
        })
    {
        return Ok(("x-goog-if-generation-match", "0"));
    }
    Err("GCS asset upload capability contains unexpected headers".into())
}

#[cfg(all(test, feature = "remote-native", not(target_os = "emscripten")))]
fn is_stale_accepted_session_error(error: &rusqlite::Error) -> bool {
    error.remote_failure_kind() == Some(rusqlite::RemoteFailureKind::StaleSession)
}

/// Quiesces background VFS uploads before the native loopback server is closed.
///
/// The graph transfer calls this after staging and validation so GenHub publishes only after storage
/// writes settle and the server releases its resources.
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn close_direct_push_server(
    mut server: RemoteServer,
    progress: &GraphUploadProgressReporter,
    mode: DirectPushCloseMode,
) -> Result<(), PushGraphTransferError> {
    let _heartbeat = match mode {
        DirectPushCloseMode::CompleteTransfer => {
            progress.heartbeat("closing the direct object-storage graph session")
        }
        DirectPushCloseMode::PreserveFailure => {
            progress.heartbeat_preserving_phase("closing the direct object-storage graph session")
        }
    };
    let quiesce_result = server.quiesce().map_err(|error| {
        PushGraphTransferError::database("quiescing direct object-storage server", error)
    });
    let storage_failure = server.first_storage_error();
    let close_result = server.close().map_err(|error| {
        PushGraphTransferError::database("closing direct object-storage server", error)
    });
    finish_direct_push_server_close(quiesce_result, close_result, storage_failure, mode)
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn finish_direct_push_server_close(
    quiesce_result: Result<(), PushGraphTransferError>,
    close_result: Result<(), PushGraphTransferError>,
    storage_failure: Option<StorageFailure>,
    mode: DirectPushCloseMode,
) -> Result<(), PushGraphTransferError> {
    let cleanup_result = match (quiesce_result, close_result) {
        (Err(quiesce_error), Err(close_error)) => Err(PushGraphTransferError::Cleanup {
            primary: Box::new(quiesce_error),
            cleanup: safe_graph_error_context(&close_error),
        }),
        (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
        (Ok(()), Ok(())) => Ok(()),
    };
    match cleanup_result {
        Err(error) => match storage_failure {
            Some(failure) => Err(PushGraphTransferError::Storage {
                primary: Box::new(error),
                failure,
            }),
            None => Err(error),
        },
        Ok(()) => {
            // first_storage_error stays sticky after a validated checkpoint recovers.
            let storage_failure = match mode {
                DirectPushCloseMode::CompleteTransfer => None,
                DirectPushCloseMode::PreserveFailure => storage_failure,
            };
            storage_failure.map_or(Ok(()), |failure| {
                Err(PushGraphTransferError::StorageFailure(failure))
            })
        }
    }
}

/// Keeps a graph failure primary if the local RemoteServer also fails to quiesce or close.
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn close_server_after_graph_failure(
    server: RemoteServer,
    progress: &GraphUploadProgressReporter,
    primary_error: PushGraphTransferError,
) -> PushGraphTransferError {
    progress.waiting_for_local_server_cleanup();
    preserve_graph_error_after_close(
        primary_error,
        close_direct_push_server(server, progress, DirectPushCloseMode::PreserveFailure),
    )
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn preserve_graph_error_after_close(
    primary_error: PushGraphTransferError,
    close_result: Result<(), PushGraphTransferError>,
) -> PushGraphTransferError {
    match close_result {
        Err(PushGraphTransferError::StorageFailure(failure)) => PushGraphTransferError::Storage {
            primary: Box::new(primary_error),
            failure,
        },
        Err(PushGraphTransferError::Storage {
            primary: close_error,
            failure,
        }) => PushGraphTransferError::Storage {
            primary: Box::new(PushGraphTransferError::Cleanup {
                primary: Box::new(primary_error),
                cleanup: safe_graph_error_context(&close_error),
            }),
            failure,
        },
        Err(cleanup) => PushGraphTransferError::Cleanup {
            primary: Box::new(primary_error),
            cleanup: safe_graph_error_context(&cleanup),
        },
        Ok(()) => primary_error,
    }
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
pub(super) struct DirectGraphPushRequest<'a> {
    pub(super) graph: &'a GraphConnection,
    pub(super) remote: &'a gen_models::operations::Remote,
    pub(super) branch: &'a str,
    pub(super) force: bool,
    pub(super) destination_hash: &'a DoltHashId,
    pub(super) renewal: &'a PushCapabilityRenewal,
    pub(super) attempt: usize,
    pub(super) progress: &'a TransferProgress,
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
pub(super) fn push_graph_through_direct_session(
    request: DirectGraphPushRequest<'_>,
) -> Result<(), PushGraphTransferError> {
    let graph_progress = request.progress.graph_reporter(
        request.attempt,
        2,
        request.renewal.provider().progress_provider(),
    );
    let result = push_graph_through_direct_session_inner(request, &graph_progress);
    if let Err(error) = &result {
        if error.is_non_fast_forward() {
            graph_progress.failed_silently();
        } else {
            graph_progress.failed();
        }
    }
    result
}

/// GenHub must keep uploaded blocks private until the requested branch is validated and staged.
///
/// `push_graph_through_direct_session` calls this for each authorized attempt; its checkpoint is
/// still unpublished until the outer coordinator receives success.
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn push_graph_through_direct_session_inner(
    request: DirectGraphPushRequest<'_>,
    graph_progress: &GraphUploadProgressReporter,
) -> Result<(), PushGraphTransferError> {
    let DirectGraphPushRequest {
        graph,
        remote,
        branch,
        force,
        destination_hash,
        renewal,
        attempt,
        progress,
    } = request;
    let provider = renewal.provider();
    let response = {
        let _heartbeat = progress.heartbeat("fetching direct-push session capability");
        renewal.capability_response()?
    };
    let capability = response.direct_push.as_ref().ok_or_else(|| {
        PushGraphTransferError::Protocol(
            "GenHub push capability did not include a direct storage session".to_string(),
        )
    })?;
    if capability.session_id != renewal.expected_session_id {
        return Err(PushGraphTransferError::Protocol(
            "GenHub returned a direct-push session that does not match the idempotency token"
                .to_string(),
        ));
    }
    let scope = SessionScope::new(
        &capability.session_scope.principal,
        &capability.session_scope.target_database,
        &capability.session_scope.operations,
    )
    .map_err(|error| PushGraphTransferError::database("creating session scope", error))?;
    let operation_id = SessionOperationId::from_request("POST", "/default.db/commit", b"")
        .map_err(|error| {
            PushGraphTransferError::database("creating session operation ID", error)
        })?;
    let connection_uri = CloudConnectionUri::parse(&capability.database_uri).map_err(|_| {
        PushGraphTransferError::Protocol(
            "GenHub returned an invalid direct object-storage database URI".to_string(),
        )
    })?;
    if DirectStorageProvider::from_connection_uri(&connection_uri)? != provider {
        return Err(PushGraphTransferError::Protocol(
            "GenHub changed the direct-push storage provider".to_string(),
        ));
    }
    progress.println(&format!(
        "Opening direct {} graph session (attempt {attempt}/2)...",
        provider.display_name()
    ));
    let session_options =
        BlockCacheSessionOptions::for_uri(capability.session_id.to_string(), scope, operation_id)
            .map_err(|error| PushGraphTransferError::database("attaching storage session", error))?
            .upload_concurrency(DIRECT_STORAGE_UPLOAD_CONCURRENCY);
    let session_options = provider.configure_session(session_options, renewal);
    let session_options = session_options.upload_progress_callback({
        let graph_progress_callback = graph_progress.clone();
        move |progress| graph_progress_callback.report(progress)
    });
    let options = RemoteServerOptions::new().blockcache_session(session_options);
    let mut local_server = {
        let _heartbeat = progress.heartbeat("opening the direct object-storage graph database");
        RemoteServer::start_with_options(Path::new(connection_uri.as_str()), &options).map_err(
            |error| PushGraphTransferError::database("opening direct object-storage server", error),
        )?
    };
    let operation_status_result = {
        let _heartbeat = progress.heartbeat("checking direct-push session status");
        local_server.operation_status()
    };
    let operation_status = match operation_status_result {
        Ok(operation_status) => operation_status,
        Err(error) => {
            return Err(close_server_after_graph_failure(
                local_server,
                graph_progress,
                PushGraphTransferError::database("reading direct-push session status", error),
            ));
        }
    };
    match operation_status {
        SessionOperationStatus::Accepted | SessionOperationStatus::Committed => {
            progress.println("Reusing accepted graph checkpoint; verifying the staged branch...");
            let validation = {
                let _heartbeat = progress.heartbeat("validating the staged graph branch");
                validate_direct_session_branch(&local_server, branch, destination_hash)
            };
            if let Err(error) = validation {
                graph_progress.finish();
                return Err(close_server_after_graph_failure(
                    local_server,
                    graph_progress,
                    error,
                ));
            }
            graph_progress.finish();
            close_direct_push_server(
                local_server,
                graph_progress,
                DirectPushCloseMode::CompleteTransfer,
            )?;
            progress.println("Accepted graph checkpoint is ready for publication.");
        }
        SessionOperationStatus::New => {
            progress.println(&format!(
                "Staging graph database to {} (attempt {attempt}/2)...",
                provider.staging_destination()
            ));
            let local_remote_url =
                local_server.database_url(&capability.session_scope.target_database);
            let configure_remote = {
                let _heartbeat = progress.heartbeat("configuring the loopback Dolt remote");
                ensure_graph_remote(graph, &remote.name, &local_remote_url)
            };
            if let Err(error) = configure_remote {
                graph_progress.finish();
                return Err(close_server_after_graph_failure(
                    local_server,
                    graph_progress,
                    PushGraphTransferError::database("configuring loopback Dolt remote", error),
                ));
            }
            log::debug!(
                "Planning destination-missing Dolt chunks before the first logical chunk upload...",
            );
            let push_result = {
                {
                    let _heartbeat =
                        graph_progress.heartbeat("Dolt push to the direct object storage remote");
                    push_graph_branch_with_progress(
                        graph,
                        &remote.name,
                        branch,
                        force,
                        graph_progress,
                    )
                }
            };
            if let Err(error) = push_result {
                graph_progress.finish();
                let push_error = if is_non_fast_forward_push_error(&error) {
                    PushGraphTransferError::NonFastForward
                } else {
                    PushGraphTransferError::database(DOLT_PUSH_PHASE, error)
                };
                return Err(close_server_after_graph_failure(
                    local_server,
                    graph_progress,
                    push_error,
                ));
            }
            let validation = {
                let _heartbeat = progress.heartbeat("validating the staged graph branch");
                validate_direct_session_branch(&local_server, branch, destination_hash)
            };
            if let Err(error) = validation {
                graph_progress.finish();
                return Err(close_server_after_graph_failure(
                    local_server,
                    graph_progress,
                    error,
                ));
            }
            let stage_result = {
                let _heartbeat =
                    progress.heartbeat("staging graph blocks and accepting the session");
                local_server.stage_request().map_err(|error| {
                    PushGraphTransferError::database(DIRECT_PUSH_STAGE_PHASE, error)
                })
            };
            if let Err(primary_error) = stage_result {
                graph_progress.finish();
                return Err(close_server_after_graph_failure(
                    local_server,
                    graph_progress,
                    primary_error,
                ));
            }
            let close_result = close_direct_push_server(
                local_server,
                graph_progress,
                DirectPushCloseMode::CompleteTransfer,
            );
            graph_progress.finish();
            close_result?;
            progress.println("Graph staging complete.");
        }
        SessionOperationStatus::Failed => {
            return Err(close_server_after_graph_failure(
                local_server,
                graph_progress,
                PushGraphTransferError::Protocol(
                    "GenHub direct-push session has already failed".to_string(),
                ),
            ));
        }
        SessionOperationStatus::Conflict => {
            return Err(close_server_after_graph_failure(
                local_server,
                graph_progress,
                PushGraphTransferError::Protocol(
                    "GenHub direct-push session conflicts with another operation".to_string(),
                ),
            ));
        }
    }
    progress.println("Publishing graph manifest...");
    {
        let _heartbeat = progress.heartbeat("publishing the graph manifest to GenHub");
        renewal.publish()?;
    }
    progress.println("Graph manifest published.");
    Ok(())
}

/// A resumed push must not publish an accepted checkpoint for a different local branch head.
///
/// `push_graph_through_direct_session_inner` calls this after reopening accepted work and after
/// a new Dolt staging pass before GenHub is allowed to publish its manifest.
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn validate_direct_session_branch(
    local_server: &RemoteServer,
    branch: &str,
    destination_hash: &DoltHashId,
) -> Result<(), PushGraphTransferError> {
    let Some(connection) = local_server.database_connection() else {
        return Err(PushGraphTransferError::Protocol(
            "GenHub direct-push server has no inspectable database connection".to_string(),
        ));
    };
    let staged_hash: DoltHashId = connection
        .query_row("SELECT dolt_hashof(?1)", [branch], |row| row.get(0))
        .map_err(|_| {
            PushGraphTransferError::Protocol(
                "GenHub direct-push session has no valid target branch".to_string(),
            )
        })?;
    if staged_hash != *destination_hash {
        return Err(PushGraphTransferError::Protocol(format!(
            "GenHub direct-push session branch '{branch}' does not match the local destination"
        )));
    }
    Ok(())
}

#[cfg(all(test, feature = "remote-native", not(target_os = "emscripten")))]
mod tests {
    use reqwest::StatusCode;
    use rusqlite::{
        Error as SqlError,
        blockcachevfs::{StorageFailure, StorageFailureCause, StorageFailurePhase},
    };

    use super::{
        DOLT_PUSH_PHASE, DirectPushCloseMode, PushGraphTransferError,
        finish_direct_push_server_close, is_stale_accepted_session_error,
        preserve_graph_error_after_close, safe_graph_error_context,
    };

    fn retryable_stage_failure() -> StorageFailure {
        StorageFailure {
            phase: StorageFailurePhase::StageBlockPut,
            cause: StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_ERROR),
        }
    }

    #[test]
    fn test_completed_checkpoint_ignores_historical_storage_failure_on_clean_close() {
        let result = finish_direct_push_server_close(
            Ok(()),
            Ok(()),
            Some(retryable_stage_failure()),
            DirectPushCloseMode::CompleteTransfer,
        );

        assert!(
            result.is_ok(),
            "a clean close should complete accepted work"
        );
    }

    #[test]
    fn test_close_failure_keeps_primary_and_storage_failure_once() {
        let result = finish_direct_push_server_close(
            Err(PushGraphTransferError::database(
                "quiescing direct object-storage server",
                SqlError::InvalidQuery,
            )),
            Ok(()),
            Some(retryable_stage_failure()),
            DirectPushCloseMode::CompleteTransfer,
        );
        let error = result.expect_err("quiesce failure should fail the close");

        let PushGraphTransferError::Storage { primary, failure } = &error else {
            panic!("close should preserve the cleanup error and storage cause: {error}");
        };
        assert!(matches!(
            primary.as_ref(),
            PushGraphTransferError::Database {
                phase: "quiescing direct object-storage server",
                source: SqlError::InvalidQuery,
            }
        ));
        assert_eq!(*failure, retryable_stage_failure());
        assert_eq!(
            error
                .to_string()
                .matches("staged block upload failed with SQLite code 1")
                .count(),
            1,
            "the storage failure should be included exactly once"
        );
    }

    #[test]
    fn test_failed_transfer_retains_storage_failure_after_clean_close() {
        let result = finish_direct_push_server_close(
            Ok(()),
            Ok(()),
            Some(retryable_stage_failure()),
            DirectPushCloseMode::PreserveFailure,
        );

        assert!(matches!(
            result,
            Err(PushGraphTransferError::StorageFailure(failure))
                if failure == retryable_stage_failure()
        ));
    }

    #[test]
    fn test_stage_and_cleanup_errors_keep_storage_cause_typed_once() {
        let close_result = finish_direct_push_server_close(
            Err(PushGraphTransferError::database(
                "quiescing direct object-storage server",
                SqlError::InvalidQuery,
            )),
            Err(PushGraphTransferError::database(
                "closing direct object-storage server",
                SqlError::InvalidQuery,
            )),
            Some(retryable_stage_failure()),
            DirectPushCloseMode::PreserveFailure,
        );
        let error = preserve_graph_error_after_close(
            PushGraphTransferError::database(DOLT_PUSH_PHASE, SqlError::InvalidQuery),
            close_result,
        );

        let PushGraphTransferError::Storage { primary, failure } = &error else {
            panic!("stage and cleanup errors should retain typed storage failure: {error}");
        };
        let PushGraphTransferError::Cleanup { primary, cleanup } = primary.as_ref() else {
            panic!("cleanup failure should remain supplemental to the staging failure");
        };
        assert!(matches!(
            primary.as_ref(),
            PushGraphTransferError::Database {
                phase: DOLT_PUSH_PHASE,
                source: SqlError::InvalidQuery,
            }
        ));
        assert!(cleanup.contains("quiescing direct object-storage server"));
        assert!(cleanup.contains("closing direct object-storage server"));
        assert_eq!(*failure, retryable_stage_failure());
        assert_eq!(
            error
                .to_string()
                .matches("staged block upload failed with SQLite code 1")
                .count(),
            1,
            "the typed storage failure should appear exactly once"
        );
    }

    #[test]
    fn test_direct_push_cleanup_error_does_not_replace_primary_sql_error() {
        let primary = super::PushGraphTransferError::database(
            "running Dolt push to direct cloud remote",
            SqlError::InvalidQuery,
        );
        let close = Err(super::PushGraphTransferError::database(
            "closing direct storage session",
            SqlError::SqliteFailure(
                rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_IOERR),
                Some("signed-url=secret access_token=secret".to_string()),
            ),
        ));

        let cleanup_context = safe_graph_error_context(close.as_ref().expect_err("should fail"));
        let error = preserve_graph_error_after_close(primary, close);

        let super::PushGraphTransferError::Cleanup { primary, cleanup } = &error else {
            panic!("should retain the primary and cleanup errors together: {error}");
        };
        assert!(matches!(
            primary.as_ref(),
            super::PushGraphTransferError::Database {
                phase: "running Dolt push to direct cloud remote",
                source: SqlError::InvalidQuery,
            }
        ));
        assert_eq!(cleanup, &cleanup_context);
        assert!(cleanup.contains("closing direct storage session"));
        assert!(cleanup_context.contains("SQLite code"));
        assert!(!cleanup_context.contains("secret"));
        assert!(!error.to_string().contains("access_token"));
        assert!(!error.to_string().contains("signed"));
    }

    #[test]
    fn test_direct_push_cleanup_preserves_typed_storage_failure_without_provider_details() {
        let primary = super::PushGraphTransferError::database(
            "running Dolt push to direct cloud remote",
            SqlError::InvalidQuery,
        );
        let failure = StorageFailure {
            phase: StorageFailurePhase::StageBlockPut,
            cause: StorageFailureCause::HttpStatus(403),
        };
        let error = preserve_graph_error_after_close(
            primary,
            Err(super::PushGraphTransferError::StorageFailure(failure)),
        );

        let super::PushGraphTransferError::Storage {
            primary,
            failure: actual_failure,
        } = &error
        else {
            panic!("should retain the primary and typed storage failure: {error}");
        };
        assert!(matches!(
            primary.as_ref(),
            super::PushGraphTransferError::Database {
                phase: "running Dolt push to direct cloud remote",
                source: SqlError::InvalidQuery,
            }
        ));
        assert_eq!(*actual_failure, failure);
        assert!(
            error
                .to_string()
                .contains("staged block upload failed with HTTP 403")
        );
    }

    #[test]
    fn test_non_fast_forward_remains_terminal_when_lease_abort_fails() {
        let error = PushGraphTransferError::Abort {
            primary: Box::new(PushGraphTransferError::NonFastForward),
            abort: Box::new(PushGraphTransferError::Client(
                crate::commands::remote::client::RemoteClientError::Http {
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    message: "direct push lease abort failed".to_string(),
                },
            )),
        };

        assert!(error.is_non_fast_forward());
        assert!(error.is_terminal());
        assert!(
            error
                .non_fast_forward_cleanup_warning()
                .contains("GenHub could not release the rejected push lease"),
            "a failed abort should be shown beside the original non-fast-forward result"
        );
    }

    #[test]
    fn test_stale_session_classifier_requires_exact_sqlite_busy_error() {
        let exact = SqlError::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
            Some("published manifest changed since the accepted session head".to_string()),
        );
        let other_busy = SqlError::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
            Some("database is locked".to_string()),
        );
        let other_code = SqlError::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_IOERR),
            Some("published manifest changed since the accepted session head".to_string()),
        );

        assert!(is_stale_accepted_session_error(&exact));
        assert!(!is_stale_accepted_session_error(&other_busy));
        assert!(!is_stale_accepted_session_error(&other_code));
    }
}

//! Errors and retry state shared by native and browser push sessions.

use gen_http::StatusCode;
#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
use rusqlite::blockcachevfs::{StorageFailure, StorageFailureCause, StorageFailurePhase};
use rusqlite::{Error as SqlError, RemoteFailureKind};
use thiserror::Error;

use crate::commands::remote::client::RemoteClientError;

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
pub(super) const DOLT_PUSH_PHASE: &str = "running Dolt push to direct object-storage remote";
#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
pub(super) const DIRECT_PUSH_STAGE_PHASE: &str = "staging direct-push operation";

#[derive(Debug, Error)]
pub(super) enum PushGraphTransferError {
    #[error("{phase} failed: {source}")]
    Database {
        phase: &'static str,
        #[source]
        source: SqlError,
    },
    #[error(transparent)]
    Client(#[from] RemoteClientError),
    #[error("GenHub confirmed the accepted graph session is stale")]
    StaleSessionConfirmed,
    #[error("GenHub reports another push is in progress; retry after it completes")]
    CapabilityContention,
    #[error("GenHub no longer recognizes the push transfer lease")]
    CapabilityLeaseInactive,
    #[error("The branch is not a fast-forward of the remote. Use --force to overwrite the remote.")]
    NonFastForward,
    #[error("{primary}; GenHub could not verify the stale session: {confirmation}")]
    StaleSessionCheckFailed {
        primary: Box<PushGraphTransferError>,
        confirmation: Box<PushGraphTransferError>,
    },
    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    #[error("object storage reported {0}")]
    StorageFailure(StorageFailure),
    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    #[error("{primary}; object storage also reported {failure}")]
    Storage {
        #[source]
        primary: Box<PushGraphTransferError>,
        failure: StorageFailure,
    },
    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    #[error("{primary}; cloud session cleanup also failed: {cleanup}")]
    Cleanup {
        #[source]
        primary: Box<PushGraphTransferError>,
        cleanup: String,
    },
    #[error("{primary}; GenHub could not release the rejected push lease: {abort}")]
    Abort {
        #[source]
        primary: Box<PushGraphTransferError>,
        abort: Box<PushGraphTransferError>,
    },
    #[error("{0}")]
    Protocol(String),
}

impl PushGraphTransferError {
    pub(super) fn database(phase: &'static str, source: SqlError) -> Self {
        Self::Database { phase, source }
    }

    pub(super) fn is_authorization_error(&self) -> bool {
        match self {
            Self::Database { source, .. } => {
                source.remote_failure_kind() == Some(RemoteFailureKind::Authorization)
            }
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            Self::Storage { primary, .. } | Self::Cleanup { primary, .. } => {
                primary.is_authorization_error()
            }
            Self::Abort { primary, .. } => primary.is_authorization_error(),
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            Self::StorageFailure(_) => false,
            Self::Client(RemoteClientError::Http { status, .. }) => {
                matches!(*status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
            }
            Self::Client(_)
            | Self::StaleSessionConfirmed
            | Self::CapabilityContention
            | Self::CapabilityLeaseInactive
            | Self::NonFastForward
            | Self::StaleSessionCheckFailed { .. }
            | Self::Protocol(_) => false,
        }
    }

    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    pub(super) fn is_retryable_staged_block_put_transport_failure(&self) -> bool {
        let failure = match self {
            Self::StorageFailure(failure) => failure,
            Self::Storage { primary, failure }
                if primary.is_retryable_staged_block_put_primary() =>
            {
                failure
            }
            _ => return false,
        };
        is_retryable_staged_block_put_failure(failure)
    }

    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    fn is_retryable_staged_block_put_primary(&self) -> bool {
        match self {
            Self::Database { phase, source } => {
                (*phase == DOLT_PUSH_PHASE || *phase == DIRECT_PUSH_STAGE_PHASE)
                    && source.remote_failure_kind().is_none()
            }
            _ => false,
        }
    }

    pub(super) fn is_terminal(&self) -> bool {
        match self {
            Self::Client(RemoteClientError::Http { status, .. }) => *status == StatusCode::CONFLICT,
            Self::Client(RemoteClientError::StaleGraphSession)
            | Self::StaleSessionConfirmed
            | Self::CapabilityContention
            | Self::StaleSessionCheckFailed { .. } => false,
            Self::CapabilityLeaseInactive | Self::Protocol(_) | Self::NonFastForward => true,
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            Self::StorageFailure(failure) => !is_retryable_staged_block_put_failure(failure),
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            Self::Storage { primary, .. } | Self::Cleanup { primary, .. } => primary.is_terminal(),
            Self::Abort { primary, .. } => primary.is_terminal(),
            Self::Database { .. } | Self::Client(_) => false,
        }
    }

    pub(super) fn is_stale_session(&self) -> bool {
        match self {
            Self::Database { source, .. } => {
                source.remote_failure_kind() == Some(RemoteFailureKind::StaleSession)
            }
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            Self::Storage { primary, .. } | Self::Cleanup { primary, .. } => {
                primary.is_stale_session()
            }
            Self::Abort { primary, .. } => primary.is_stale_session(),
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            Self::StorageFailure(_) => false,
            Self::Client(RemoteClientError::StaleGraphSession) => true,
            Self::Client(_)
            | Self::StaleSessionConfirmed
            | Self::CapabilityContention
            | Self::CapabilityLeaseInactive
            | Self::NonFastForward
            | Self::StaleSessionCheckFailed { .. }
            | Self::Protocol(_) => false,
        }
    }

    pub(super) fn is_non_fast_forward(&self) -> bool {
        match self {
            Self::NonFastForward => true,
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            Self::Storage { primary, .. } | Self::Cleanup { primary, .. } => {
                primary.is_non_fast_forward()
            }
            Self::Abort { primary, .. } => primary.is_non_fast_forward(),
            _ => false,
        }
    }

    pub(super) fn non_fast_forward_cleanup_warning(&self) -> String {
        {
            match self {
                Self::Abort { primary, abort } => {
                    let mut warnings = primary.non_fast_forward_cleanup_warning();
                    let abort_warning = format!(
                        "GenHub could not release the rejected push lease: {}",
                        safe_graph_error_context(abort)
                    );
                    append_cleanup_warning(&mut warnings, &abort_warning);
                    warnings
                }
                #[cfg(any(
                    all(feature = "remote-native", not(target_os = "emscripten")),
                    feature = "browser-cloud"
                ))]
                Self::Cleanup { primary, cleanup } if primary.is_non_fast_forward() => {
                    let mut warnings = primary.non_fast_forward_cleanup_warning();
                    append_cleanup_warning(
                        &mut warnings,
                        &format!("cloud session cleanup also failed: {cleanup}"),
                    );
                    warnings
                }
                #[cfg(any(
                    all(feature = "remote-native", not(target_os = "emscripten")),
                    feature = "browser-cloud"
                ))]
                Self::Storage { primary, failure } if primary.is_non_fast_forward() => {
                    let mut warnings = primary.non_fast_forward_cleanup_warning();
                    append_cleanup_warning(
                        &mut warnings,
                        &format!("object storage cleanup also failed: {failure}"),
                    );
                    warnings
                }
                _ => String::new(),
            }
        }
    }
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
fn is_retryable_staged_block_put_failure(failure: &StorageFailure) -> bool {
    failure.phase == StorageFailurePhase::StageBlockPut
        && failure.cause == StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_ERROR)
}

/// Hides signed URLs and provider response details from secondary cleanup diagnostics.
pub(super) fn safe_graph_error_context(error: &PushGraphTransferError) -> String {
    match error {
        PushGraphTransferError::Database {
            phase,
            source: SqlError::SqliteFailure(code, _),
        } => format!("{phase} (SQLite code {})", code.extended_code),
        PushGraphTransferError::Database { phase, .. } => {
            format!("{phase} (database error)")
        }
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        PushGraphTransferError::StorageFailure(failure) => format!("object storage: {failure}"),
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        PushGraphTransferError::Storage { primary, failure } => format!(
            "{}; object storage: {failure}",
            safe_graph_error_context(primary)
        ),
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        PushGraphTransferError::Cleanup { primary, cleanup } => format!(
            "{}; additionally {cleanup}",
            safe_graph_error_context(primary)
        ),
        PushGraphTransferError::Abort { primary, abort } => format!(
            "{}; additionally GenHub could not release the rejected push lease: {}",
            safe_graph_error_context(primary),
            safe_graph_error_context(abort),
        ),
        PushGraphTransferError::Client(RemoteClientError::Http { status, .. }) => {
            format!("remote request HTTP {status}")
        }
        PushGraphTransferError::Client(_) => "remote client request".to_string(),
        PushGraphTransferError::StaleSessionConfirmed
        | PushGraphTransferError::StaleSessionCheckFailed { .. } => {
            "stale graph session recovery".to_string()
        }
        PushGraphTransferError::CapabilityContention => {
            "temporary push lease contention".to_string()
        }
        PushGraphTransferError::CapabilityLeaseInactive => {
            "inactive push transfer lease".to_string()
        }
        PushGraphTransferError::NonFastForward => {
            "Dolt rejected a non-fast-forward branch update".to_string()
        }
        PushGraphTransferError::Protocol(_) => "remote protocol response".to_string(),
    }
}

fn append_cleanup_warning(warnings: &mut String, warning: &str) {
    if !warnings.is_empty() {
        warnings.push_str("; ");
    }
    warnings.push_str(warning);
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
#[cfg(test)]
mod tests {
    use rusqlite::{
        Error as SqlError,
        blockcachevfs::{StorageFailureCause, StorageFailurePhase},
    };

    use super::PushGraphTransferError;
    use crate::commands::remote::client::RemoteClientError;

    fn staged_put_failure(cause: StorageFailureCause) -> super::StorageFailure {
        super::StorageFailure {
            phase: StorageFailurePhase::StageBlockPut,
            cause,
        }
    }

    #[test]
    fn test_staged_put_sqlite_error_is_retryable_and_preserves_pending_operation() {
        let error = PushGraphTransferError::StorageFailure(staged_put_failure(
            StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_ERROR),
        ));

        assert!(error.is_retryable_staged_block_put_transport_failure());
        assert!(
            !error.is_terminal(),
            "an exhausted retryable storage error must leave the pending operation available"
        );
    }

    #[test]
    fn test_primary_and_storage_wrapper_is_retryable_only_for_transfer_database_errors() {
        let storage_failure =
            staged_put_failure(StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_ERROR));
        let transfer_error = PushGraphTransferError::Storage {
            primary: Box::new(PushGraphTransferError::database(
                "running Dolt push to direct object-storage remote",
                SqlError::InvalidQuery,
            )),
            failure: storage_failure,
        };
        let stage_error = PushGraphTransferError::Storage {
            primary: Box::new(PushGraphTransferError::database(
                "staging direct-push operation",
                SqlError::InvalidQuery,
            )),
            failure: storage_failure,
        };
        let validation_error = PushGraphTransferError::Storage {
            primary: Box::new(PushGraphTransferError::database(
                "validating the staged graph branch",
                SqlError::InvalidQuery,
            )),
            failure: storage_failure,
        };

        assert!(transfer_error.is_retryable_staged_block_put_transport_failure());
        assert!(stage_error.is_retryable_staged_block_put_transport_failure());
        assert!(!validation_error.is_retryable_staged_block_put_transport_failure());
    }

    #[test]
    fn test_semantic_stale_and_other_storage_failures_are_not_retryable() {
        let retryable_storage_failure =
            staged_put_failure(StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_ERROR));
        let non_fast_forward = PushGraphTransferError::Storage {
            primary: Box::new(PushGraphTransferError::NonFastForward),
            failure: retryable_storage_failure,
        };
        let stale_session = PushGraphTransferError::Storage {
            primary: Box::new(PushGraphTransferError::Client(
                RemoteClientError::StaleGraphSession,
            )),
            failure: retryable_storage_failure,
        };
        let nonretryable_cause = PushGraphTransferError::StorageFailure(staged_put_failure(
            StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_IOERR),
        ));
        let wrong_phase = PushGraphTransferError::StorageFailure(super::StorageFailure {
            phase: StorageFailurePhase::VerifyExistingBlock,
            cause: StorageFailureCause::SqliteCode(rusqlite::ffi::SQLITE_ERROR),
        });

        assert!(!non_fast_forward.is_retryable_staged_block_put_transport_failure());
        assert!(!stale_session.is_retryable_staged_block_put_transport_failure());
        assert!(!nonretryable_cause.is_retryable_staged_block_put_transport_failure());
        assert!(!wrong_phase.is_retryable_staged_block_put_transport_failure());
    }
}

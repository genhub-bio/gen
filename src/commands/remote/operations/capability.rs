//! GenHub capability coordination for graph transfers.
//!
//! Read capabilities and push sessions are bound to their original repository, object prefix,
//! operation scope, and GenHub origin. This module refreshes only the credentials and signed
//! endpoints issued for that same capability.

use std::{
    error::Error,
    io,
    sync::{Arc, Mutex},
};

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use gen_http::StatusCode;
use gen_models::operations::Remote;
#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
use rusqlite::blockcachevfs::{
    AuthError, AuthRefreshReason, CloudConnectionIdentity, CloudConnectionUri, S3Credentials,
};
use url::{Host, Url};
use uuid::Uuid;

use super::{file_graph_url, push_session::PushGraphTransferError};
use crate::commands::remote::{
    AuthTokens,
    client::{
        CapabilityRequest, CapabilityResponse, DirectPushCapability, RemoteClientError,
        RemoteOperation, RepositoryRemote, SessionScope as ClientSessionScope, abort_direct_push,
        acquire_capability, acquire_push_capability, confirm_direct_push_session_stale,
        publish_direct_push,
    },
    login_origin,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PushTransferLease {
    pub(super) transfer_id: Uuid,
    pub(super) expires_at: i64,
}

pub(super) struct GraphTransferAuthorization {
    pub(super) remote_url: Option<String>,
    pub(super) push_lease: Option<PushTransferLease>,
    pub(super) direct_push: Option<DirectPushCapability>,
    pub(super) capability_response: Option<CapabilityResponse>,
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
struct ReadCapabilityCredentialState<Credential> {
    credential: Credential,
    expires_at: DateTime<Utc>,
    issued_at: DateTime<Utc>,
}

/// Reuses one short-lived CAB token for ordinary block requests and renews it only when needed.
///
/// The VFS asks for a token before each cloud request. Keeping this cache with the VFS callback
/// prevents a graph read from requesting a new GenHub capability for every block.
#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
pub(super) struct ReadCapabilityCredentialCache<Credential> {
    state: Mutex<ReadCapabilityCredentialState<Credential>>,
}

#[cfg(any(all(feature = "browser-cloud", target_os = "emscripten"), test))]
pub(super) type ReadCapabilityTokenCache = ReadCapabilityCredentialCache<String>;

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
pub(super) type ReadCapabilityS3Cache = ReadCapabilityCredentialCache<S3Credentials>;

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
impl<Credential: Clone> ReadCapabilityCredentialCache<Credential> {
    fn new_inner(
        credential: Credential,
        expires_at: DateTime<Utc>,
        issued_at: DateTime<Utc>,
    ) -> Result<Self, AuthError> {
        if expires_at <= issued_at {
            return Err(AuthError(
                "GenHub returned an invalid graph capability".to_string(),
            ));
        }
        Ok(Self {
            state: Mutex::new(ReadCapabilityCredentialState {
                credential,
                expires_at,
                issued_at,
            }),
        })
    }

    /// Returns a still-valid credential or fetches a replacement for this VFS only.
    pub(super) fn credential<F>(
        &self,
        reason: AuthRefreshReason,
        refresh: F,
    ) -> Result<Credential, AuthError>
    where
        F: FnOnce() -> Result<(Credential, DateTime<Utc>), AuthError>,
    {
        self.credential_at(reason, Utc::now(), refresh)
    }

    fn credential_at<F>(
        &self,
        reason: AuthRefreshReason,
        now: DateTime<Utc>,
        refresh: F,
    ) -> Result<Credential, AuthError>
    where
        F: FnOnce() -> Result<(Credential, DateTime<Utc>), AuthError>,
    {
        let mut state = self
            .state
            .lock()
            .map_err(|_| AuthError("GenHub graph capability state is unavailable".to_string()))?;
        let should_refresh = matches!(reason, AuthRefreshReason::Unauthorized)
            || read_capability_needs_refresh(state.expires_at, state.issued_at, now);
        if should_refresh {
            let (credential, expires_at) = refresh()?;
            if expires_at <= now {
                return Err(AuthError(
                    "GenHub returned an invalid graph capability".to_string(),
                ));
            }
            state.credential = credential;
            state.expires_at = expires_at;
            state.issued_at = now;
        }
        Ok(state.credential.clone())
    }
}

#[cfg(any(all(feature = "browser-cloud", target_os = "emscripten"), test))]
impl ReadCapabilityCredentialCache<String> {
    /// Creates a per-VFS cache from the capability used to open its cloud connection.
    pub(super) fn new(
        access_token: String,
        expires_at: DateTime<Utc>,
        issued_at: DateTime<Utc>,
    ) -> Result<Self, AuthError> {
        if access_token.is_empty() {
            return Err(AuthError(
                "GenHub returned an invalid graph capability".to_string(),
            ));
        }
        Self::new_inner(access_token, expires_at, issued_at)
    }
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
impl ReadCapabilityCredentialCache<S3Credentials> {
    pub(super) fn new(
        credentials: S3Credentials,
        expires_at: DateTime<Utc>,
        issued_at: DateTime<Utc>,
    ) -> Result<Self, AuthError> {
        Self::new_inner(credentials, expires_at, issued_at)
    }
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
pub(super) type S3AuthRefreshCallback = Arc<
    dyn Fn(&str, &str, &str, AuthRefreshReason) -> Result<S3Credentials, AuthError> + Send + Sync,
>;

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
pub(super) fn s3_read_auth_refresh(
    remote: Remote,
    operation: RemoteOperation,
    branch: Option<String>,
    force: bool,
    expected_identity: CloudConnectionIdentity,
    initial_credentials: S3Credentials,
    expires_at: DateTime<Utc>,
) -> Result<S3AuthRefreshCallback, AuthError> {
    let cache = Arc::new(ReadCapabilityS3Cache::new(
        initial_credentials,
        expires_at,
        Utc::now(),
    )?);
    Ok(Arc::new(move |_storage, _account, _container, reason| {
        cache.credential(reason, || {
            let authorization = transfer_authorization(
                &remote,
                operation,
                branch.as_deref(),
                force,
                None,
                login_origin,
            )
            .map_err(|_| AuthError("GenHub rejected graph capability renewal".to_string()))?;
            let refreshed_url = authorization
                .remote_url
                .as_deref()
                .ok_or_else(|| AuthError("GenHub did not renew graph access".to_string()))?;
            let refreshed_uri = CloudConnectionUri::parse(refreshed_url).map_err(|_| {
                AuthError("GenHub returned an invalid graph capability".to_string())
            })?;
            if refreshed_uri.identity() != expected_identity {
                return Err(AuthError(
                    "GenHub changed the graph capability scope during renewal".to_string(),
                ));
            }
            let credentials = refreshed_uri.s3_credentials().ok_or_else(|| {
                AuthError("GenHub returned an invalid graph capability".to_string())
            })?;
            let expires_at = authorization
                .capability_response
                .as_ref()
                .map(|response| response.expires_at)
                .filter(|expires_at| *expires_at > Utc::now())
                .ok_or_else(|| {
                    AuthError("GenHub returned an expired graph capability".to_string())
                })?;
            Ok((credentials, expires_at))
        })
    }))
}

const PUSH_AUTHORIZATION_REFRESH_MARGIN_SECONDS: i64 = 60;

type PushCapabilityFetcher =
    dyn Fn() -> Result<CapabilityResponse, RemoteClientError> + Send + Sync + 'static;

struct PushCapabilityState {
    response: CapabilityResponse,
    issued_at: DateTime<Utc>,
}

enum CapabilityRefreshFailure {
    Fetch(RemoteClientError),
    Expired,
    InvalidScope,
}

#[derive(Clone)]
pub(super) struct PushCapabilityRenewal {
    expected_repository_api_base: Url,
    expected_scope: ClientSessionScope,
    pub(super) expected_session_id: Uuid,
    expected_transfer_id: Uuid,
    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    expected_uri_identity: CloudConnectionIdentity,
    uses_s3: bool,
    fetch: Arc<PushCapabilityFetcher>,
    state: Arc<Mutex<PushCapabilityState>>,
}

impl PushCapabilityRenewal {
    fn new(
        response: CapabilityResponse,
        expected_transfer_id: Uuid,
        expected_session_id: Uuid,
        repository_api_base: &str,
        fetch: Arc<PushCapabilityFetcher>,
    ) -> Result<Self, PushGraphTransferError> {
        let repository_api_base_url = Url::parse(repository_api_base).map_err(|_| {
            PushGraphTransferError::Protocol("GenHub repository API base is invalid".to_string())
        })?;
        if !matches!(repository_api_base_url.scheme(), "http" | "https")
            || !repository_api_base_url.username().is_empty()
            || repository_api_base_url.password().is_some()
            || repository_api_base_url.query().is_some()
            || repository_api_base_url.fragment().is_some()
        {
            return Err(PushGraphTransferError::Protocol(
                "GenHub repository API base is invalid".to_string(),
            ));
        }
        let repository_origin = repository_api_base_url.origin().ascii_serialization();
        if response.transfer_id != expected_transfer_id || response.remote_url.is_some() {
            return Err(PushGraphTransferError::Protocol(
                "GenHub returned a push capability for a different transfer".to_string(),
            ));
        }
        let direct_push = response.direct_push.as_ref().ok_or_else(|| {
            PushGraphTransferError::Protocol(
                "GenHub push capability did not include a transfer session".to_string(),
            )
        })?;
        if direct_push.session_id != expected_session_id {
            return Err(PushGraphTransferError::Protocol(
                "GenHub returned a direct-push session that does not match the idempotency token"
                    .to_string(),
            ));
        }
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        let connection_uri =
            CloudConnectionUri::parse(&direct_push.database_uri).map_err(|_| {
                PushGraphTransferError::Protocol(
                    "GenHub returned an invalid direct object-storage database URI".to_string(),
                )
            })?;
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        let uses_s3 = connection_uri.s3_credentials().is_some();
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        if !uses_s3 && connection_uri.gcs_access_token().is_none() {
            return Err(PushGraphTransferError::Protocol(
                "GenHub returned an invalid direct object-storage database URI".to_string(),
            ));
        }
        #[cfg(not(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        )))]
        let uses_s3 = false;
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        let expected_uri_identity = connection_uri.identity();
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        if uses_s3
            && direct_push.write_credentials.is_some()
            && direct_s3_write_credentials(direct_push).is_none()
        {
            return Err(PushGraphTransferError::Protocol(
                "GenHub returned invalid S3 write credentials".to_string(),
            ));
        }
        if uses_s3 {
            if !direct_push_endpoints_match(&repository_api_base_url, direct_push) {
                return Err(PushGraphTransferError::Protocol(
                    "GenHub returned invalid direct-push endpoints for the repository".to_string(),
                ));
            }
        } else {
            if !same_http_origin(&repository_origin, &direct_push.publish_url) {
                return Err(PushGraphTransferError::Protocol(
                    "GenHub returned a direct-push publication URL outside the repository origin"
                        .to_string(),
                ));
            }
            if !same_http_origin(&repository_origin, &direct_push.abort_url) {
                return Err(PushGraphTransferError::Protocol(
                    "GenHub returned a direct-push abort URL outside the repository origin"
                        .to_string(),
                ));
            }
        }
        let expected_scope = direct_push.session_scope.clone();
        let renewal = Self {
            expected_repository_api_base: repository_api_base_url,
            expected_scope,
            expected_session_id,
            expected_transfer_id,
            #[cfg(any(
                all(feature = "remote-native", not(target_os = "emscripten")),
                feature = "browser-cloud"
            ))]
            expected_uri_identity,
            uses_s3,
            fetch,
            state: Arc::new(Mutex::new(PushCapabilityState {
                response,
                issued_at: Utc::now(),
            })),
        };
        renewal
            .refresh_if_needed(false)
            .map_err(PushCapabilityRenewal::transfer_error)?;
        Ok(renewal)
    }

    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    pub(super) fn auth_token(&self, reason: AuthRefreshReason) -> Result<String, AuthError> {
        self.refresh_if_needed(matches!(reason, AuthRefreshReason::Unauthorized))
            .map_err(|_| AuthError("GenHub rejected direct-push credential renewal".to_string()))?;
        direct_push_access_token(
            &self.capability_response().map_err(|_| {
                AuthError("GenHub rejected direct-push credential renewal".to_string())
            })?,
        )
    }

    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    pub(super) fn s3_credentials(
        &self,
        reason: AuthRefreshReason,
    ) -> Result<S3Credentials, AuthError> {
        self.refresh_if_needed(matches!(reason, AuthRefreshReason::Unauthorized))
            .map_err(|_| AuthError("GenHub rejected direct-push credential renewal".to_string()))?;
        let response = self
            .capability_response()
            .map_err(|_| AuthError("GenHub rejected direct-push credential renewal".to_string()))?;
        let direct_push = response.direct_push.as_ref().ok_or_else(|| {
            AuthError("GenHub did not return a direct-push capability".to_string())
        })?;
        let uri = CloudConnectionUri::parse(&direct_push.database_uri)
            .map_err(|_| AuthError("GenHub returned an invalid object-storage URI".to_string()))?;
        uri.s3_credentials()
            .ok_or_else(|| AuthError("GenHub returned an invalid object-storage URI".to_string()))
    }

    #[cfg(any(
        all(feature = "remote-native", not(target_os = "emscripten")),
        feature = "browser-cloud"
    ))]
    pub(super) fn s3_write_credentials(
        &self,
        reason: AuthRefreshReason,
    ) -> Result<S3Credentials, AuthError> {
        self.refresh_if_needed(matches!(reason, AuthRefreshReason::Unauthorized))
            .map_err(|_| AuthError("GenHub rejected direct-push credential renewal".to_string()))?;
        let response = self
            .capability_response()
            .map_err(|_| AuthError("GenHub rejected direct-push credential renewal".to_string()))?;
        let direct_push = response.direct_push.as_ref().ok_or_else(|| {
            AuthError("GenHub did not return a direct-push capability".to_string())
        })?;
        direct_s3_write_credentials(direct_push)
            .ok_or_else(|| AuthError("GenHub returned invalid S3 write credentials".to_string()))
    }

    pub(super) const fn uses_s3(&self) -> bool {
        self.uses_s3
    }

    /// Refreshes the session before long graph or asset transfers reuse its capability.
    fn refresh_if_needed(&self, force_refresh: bool) -> Result<(), CapabilityRefreshFailure> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| CapabilityRefreshFailure::InvalidScope)?;
        let should_refresh =
            force_refresh || capability_needs_refresh(&state.response, state.issued_at, Utc::now());
        if should_refresh {
            let response = (self.fetch)().map_err(CapabilityRefreshFailure::Fetch)?;
            self.validate_renewal(&response)?;
            state.response = response;
            state.issued_at = Utc::now();
        }
        Ok(())
    }

    fn validate_renewal(
        &self,
        response: &CapabilityResponse,
    ) -> Result<(), CapabilityRefreshFailure> {
        self.validate_session_identity_internal(response)?;
        let direct_push = response
            .direct_push
            .as_ref()
            .ok_or(CapabilityRefreshFailure::InvalidScope)?;
        if response.expires_at <= Utc::now() || direct_push.token_expires_at <= Utc::now() {
            return Err(CapabilityRefreshFailure::Expired);
        }
        Ok(())
    }

    /// A resumed push must retain the repository and prefix GenHub authorized originally.
    ///
    /// The retry coordinator checks refreshed capabilities here before allowing the same session to
    /// continue after an authorization failure.
    pub(super) fn validate_session_identity(
        &self,
        response: &CapabilityResponse,
    ) -> Result<(), PushGraphTransferError> {
        self.validate_session_identity_internal(response)
            .map_err(Self::transfer_error)
    }

    fn validate_session_identity_internal(
        &self,
        response: &CapabilityResponse,
    ) -> Result<(), CapabilityRefreshFailure> {
        let repository_origin = self
            .expected_repository_api_base
            .origin()
            .ascii_serialization();
        let direct_push = response
            .direct_push
            .as_ref()
            .ok_or(CapabilityRefreshFailure::InvalidScope)?;
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        let uri_identity_matches =
            CloudConnectionUri::parse(&direct_push.database_uri).is_ok_and(|uri| {
                let valid_credentials = if self.uses_s3 {
                    uri.s3_credentials().is_some()
                        && direct_push
                            .write_credentials
                            .as_ref()
                            .is_none_or(|_| direct_s3_write_credentials(direct_push).is_some())
                } else {
                    uri.gcs_access_token().is_some()
                };
                valid_credentials && uri.identity() == self.expected_uri_identity
            });
        #[cfg(any(
            all(feature = "remote-native", not(target_os = "emscripten")),
            feature = "browser-cloud"
        ))]
        if !uri_identity_matches {
            return Err(CapabilityRefreshFailure::InvalidScope);
        }
        let endpoint_scope_matches = if self.uses_s3 {
            direct_push_endpoints_match(&self.expected_repository_api_base, direct_push)
        } else {
            same_http_origin(&repository_origin, &direct_push.publish_url)
                && same_http_origin(&repository_origin, &direct_push.abort_url)
        };
        if response.remote_url.is_some()
            || response.transfer_id != self.expected_transfer_id
            || direct_push.session_id != self.expected_session_id
            || direct_push.session_scope != self.expected_scope
            || !endpoint_scope_matches
        {
            return Err(CapabilityRefreshFailure::InvalidScope);
        }
        Ok(())
    }

    pub(super) fn capability_response(&self) -> Result<CapabilityResponse, PushGraphTransferError> {
        let state = self.state.lock().map_err(|_| {
            PushGraphTransferError::Protocol(
                "direct-push credential state is unavailable".to_string(),
            )
        })?;
        Ok(state.response.clone())
    }

    pub(super) fn push_lease(&self) -> Result<PushTransferLease, PushGraphTransferError> {
        let response = self.capability_response()?;
        Ok(PushTransferLease {
            transfer_id: response.transfer_id,
            expires_at: response.expires_at.timestamp(),
        })
    }

    pub(super) fn ensure_fresh(&self) -> Result<PushTransferLease, PushGraphTransferError> {
        self.refresh_if_needed(false)
            .map_err(PushCapabilityRenewal::transfer_error)?;
        self.push_lease()
    }

    pub(super) fn publish(&self) -> Result<(), PushGraphTransferError> {
        self.ensure_fresh()?;
        let response = self.capability_response()?;
        let direct_push = response.direct_push.as_ref().ok_or_else(|| {
            PushGraphTransferError::Protocol(
                "GenHub push capability did not include a direct object-storage session"
                    .to_string(),
            )
        })?;
        publish_direct_push(direct_push).map_err(PushGraphTransferError::Client)
    }

    /// A rejected branch must release this session's claim so an immediate forced retry can start.
    ///
    /// The refresh check is cheap while the signed capability remains valid and renews the same
    /// client-owned lease only when the abort endpoint would otherwise receive an expired grant.
    pub(super) fn abort(&self) -> Result<(), PushGraphTransferError> {
        self.ensure_fresh()?;
        let response = self.capability_response()?;
        let direct_push = response.direct_push.as_ref().ok_or_else(|| {
            PushGraphTransferError::Protocol(
                "GenHub push capability did not include a direct object-storage session"
                    .to_string(),
            )
        })?;
        abort_direct_push(direct_push).map_err(PushGraphTransferError::Client)
    }

    pub(super) fn confirm_stale_session(&self) -> Result<bool, PushGraphTransferError> {
        let response = self.capability_response()?;
        let direct_push = response.direct_push.as_ref().ok_or_else(|| {
            PushGraphTransferError::Protocol(
                "GenHub push capability did not include a direct object-storage session"
                    .to_string(),
            )
        })?;
        confirm_direct_push_session_stale(direct_push).map_err(PushGraphTransferError::Client)
    }
}

impl PushCapabilityRenewal {
    fn transfer_error(error: CapabilityRefreshFailure) -> PushGraphTransferError {
        match error {
            CapabilityRefreshFailure::Fetch(error) => push_capability_error(error),
            CapabilityRefreshFailure::Expired => {
                PushGraphTransferError::Client(RemoteClientError::AuthenticationRequired)
            }
            CapabilityRefreshFailure::InvalidScope => PushGraphTransferError::Protocol(
                "GenHub changed the scope of the direct-push capability".to_string(),
            ),
        }
    }
}

/// Maps a capability conflict to a retryable state only when GenHub identifies active contention.
///
/// Capability responses include a structured message; parsing that before sanitization prevents a
/// transient claim collision from retiring the client's resumable session UUID.
pub(super) fn push_capability_error(error: RemoteClientError) -> PushGraphTransferError {
    match error {
        RemoteClientError::Http { status, message } if status == StatusCode::CONFLICT => {
            if is_push_contention_response(&message) {
                PushGraphTransferError::CapabilityContention
            } else if is_inactive_push_response(&message) {
                PushGraphTransferError::CapabilityLeaseInactive
            } else {
                PushGraphTransferError::Client(RemoteClientError::Http {
                    status,
                    message: "direct-push capability was rejected".to_string(),
                })
            }
        }
        error => PushGraphTransferError::Client(sanitize_capability_fetch_error(error)),
    }
}

/// Preserves typed capability failures while the generic transfer helper still returns a box.
pub(super) fn wrap_push_authorization_error(error: Box<dyn Error>) -> Box<dyn Error> {
    match error.downcast::<RemoteClientError>() {
        Ok(error) => Box::new(push_capability_error(*error)),
        Err(error) => error,
    }
}

fn is_push_contention_response(message: &str) -> bool {
    structured_conflict_message(message).as_deref() == Some("Another push is in progress")
}

fn is_inactive_push_response(message: &str) -> bool {
    structured_conflict_message(message).as_deref() == Some("Remote transfer ID cannot be reused")
}

fn structured_conflict_message(body: &str) -> Option<String> {
    let body = serde_json::from_str::<serde_json::Value>(body).ok()?;
    if body.get("code").and_then(serde_json::Value::as_u64) != Some(409) {
        return None;
    }
    body.get("message")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

/// Renewal failures can carry signed URLs or provider details that must not reach CLI errors.
///
/// `PushCapabilityRenewal::transfer_error` uses this so retry policy retains the failure class
/// while diagnostics do not expose credentials from a long-running push's refreshed grant.
fn sanitize_capability_fetch_error(error: RemoteClientError) -> RemoteClientError {
    match error {
        RemoteClientError::InvalidRepositoryUrl(_) => {
            RemoteClientError::InvalidRepositoryUrl("configured GenHub repository".to_string())
        }
        RemoteClientError::AuthenticationRequired => RemoteClientError::AuthenticationRequired,
        RemoteClientError::StaleGraphSession => RemoteClientError::StaleGraphSession,
        RemoteClientError::Http { status, .. } => RemoteClientError::Http {
            status,
            message: "direct-push credential renewal failed".to_string(),
        },
        RemoteClientError::ResponseDecode {
            endpoint,
            status,
            declared_content_length,
            source,
        } => RemoteClientError::ResponseDecode {
            endpoint,
            status,
            declared_content_length,
            source,
        },
        RemoteClientError::Request(source) => RemoteClientError::Request(source),
        RemoteClientError::RequestEncode(source) => RemoteClientError::RequestEncode(source),
        #[cfg(not(target_os = "emscripten"))]
        RemoteClientError::NativeRequest(source) => {
            RemoteClientError::NativeRequest(source.without_url())
        }
        RemoteClientError::TokenStorage(_) => RemoteClientError::TokenStorage(io::Error::other(
            "direct-push credential storage failed",
        )),
    }
}

/// Short-lived CABs need a proportional refresh margin to avoid immediate repeated renewals.
///
/// The storage callback and publication path use this before a capability is reused.
fn capability_needs_refresh(
    response: &CapabilityResponse,
    issued_at: DateTime<Utc>,
    now: DateTime<Utc>,
) -> bool {
    let Some(direct_push) = response.direct_push.as_ref() else {
        return true;
    };
    let expires_at = if response.expires_at <= direct_push.token_expires_at {
        response.expires_at
    } else {
        direct_push.token_expires_at
    };
    authorization_needs_refresh(
        expires_at,
        issued_at,
        now,
        PUSH_AUTHORIZATION_REFRESH_MARGIN_SECONDS,
    )
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
fn read_capability_needs_refresh(
    expires_at: DateTime<Utc>,
    issued_at: DateTime<Utc>,
    now: DateTime<Utc>,
) -> bool {
    authorization_needs_refresh(expires_at, issued_at, now, 60)
}

fn authorization_needs_refresh(
    expires_at: DateTime<Utc>,
    issued_at: DateTime<Utc>,
    now: DateTime<Utc>,
    maximum_margin_seconds: i64,
) -> bool {
    let lifetime_milliseconds = expires_at
        .signed_duration_since(issued_at)
        .num_milliseconds()
        .max(0);
    let margin_milliseconds = (lifetime_milliseconds / 10).min(maximum_margin_seconds * 1_000);
    now >= expires_at - ChronoDuration::milliseconds(margin_milliseconds)
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
fn direct_push_access_token(response: &CapabilityResponse) -> Result<String, AuthError> {
    let direct_push = response
        .direct_push
        .as_ref()
        .ok_or_else(|| AuthError("GenHub did not return a direct-push capability".to_string()))?;
    let connection_uri = CloudConnectionUri::parse(&direct_push.database_uri).map_err(|_| {
        AuthError("GenHub returned an invalid direct object-storage URI".to_string())
    })?;
    connection_uri
        .gcs_access_token()
        .map(str::to_string)
        .ok_or_else(|| AuthError("GenHub returned an invalid direct GCS database URI".to_string()))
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

fn direct_push_endpoints_match(
    repository_api_base: &Url,
    direct_push: &DirectPushCapability,
) -> bool {
    let Some(publish_url) = Url::parse(&direct_push.publish_url).ok() else {
        return false;
    };
    let Some(abort_url) = Url::parse(&direct_push.abort_url).ok() else {
        return false;
    };
    let expected_origin = repository_api_base.origin();
    let is_safe_endpoint = |endpoint: &Url| {
        let secure_scheme = endpoint.scheme() == "https"
            || (cfg!(debug_assertions)
                && endpoint.scheme() == "http"
                && endpoint.host().is_some_and(is_loopback_host));
        secure_scheme
            && endpoint.username().is_empty()
            && endpoint.password().is_none()
            && endpoint.query().is_none()
            && endpoint.fragment().is_none()
            && expected_origin == endpoint.origin()
    };
    if !is_safe_endpoint(&publish_url) || !is_safe_endpoint(&abort_url) {
        return false;
    }
    let route_prefix = format!("{}/dolt/", repository_api_base.path().trim_end_matches('/'));
    let Some(capability_path) = publish_url.path().strip_prefix(&route_prefix) else {
        return false;
    };
    let Some(capability) = capability_path.strip_suffix("/publish") else {
        return false;
    };
    if capability.is_empty() || capability.contains('/') {
        return false;
    }
    abort_url.path() == format!("{route_prefix}{capability}/abort")
}

#[cfg(any(
    all(feature = "remote-native", not(target_os = "emscripten")),
    feature = "browser-cloud"
))]
fn direct_s3_write_credentials(direct_push: &DirectPushCapability) -> Option<S3Credentials> {
    let credentials = direct_push.write_credentials.as_ref()?;
    S3Credentials::new(
        credentials.access_key_id.clone(),
        credentials.secret_access_key.clone(),
        Some(credentials.session_token.clone()),
    )
    .ok()
}

fn is_loopback_host(host: Host<&str>) -> bool {
    match host {
        Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        Host::Ipv4(address) => address.is_loopback(),
        Host::Ipv6(address) => address.is_loopback(),
    }
}

/// GenHub graph operations need scoped credentials, while configured local file remotes need none.
///
/// Read operations receive a GCS or S3 BlockCacheVFS URI in `remote_url`. The push coordinator
/// supplies its persisted idempotency token here to reopen the same direct object-storage session.
pub(super) fn transfer_authorization(
    remote: &Remote,
    operation: RemoteOperation,
    branch: Option<&str>,
    force: bool,
    idempotency_token: Option<Uuid>,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn Error>>,
) -> Result<GraphTransferAuthorization, Box<dyn Error>> {
    if remote.url.starts_with("file://") {
        return Ok(GraphTransferAuthorization {
            remote_url: Some(file_graph_url(&remote.url)?),
            push_lease: None,
            direct_push: None,
            capability_response: None,
        });
    }
    let repository = RepositoryRemote::parse(&remote.url)?;
    let request = CapabilityRequest {
        operation,
        branch,
        force,
    };
    let capability = if operation == RemoteOperation::Push {
        let idempotency_token = idempotency_token
            .ok_or("GenHub push capabilities require a persisted idempotency token")?;
        acquire_push_capability(&repository, &request, idempotency_token, interactive_login)?
    } else {
        acquire_capability(&repository, &request, interactive_login)?
    };
    let push_lease = (operation == RemoteOperation::Push).then_some(PushTransferLease {
        transfer_id: capability.transfer_id,
        expires_at: capability.expires_at.timestamp(),
    });
    let direct_push = capability.direct_push.clone();
    Ok(GraphTransferAuthorization {
        remote_url: capability.remote_url.clone(),
        push_lease,
        direct_push,
        capability_response: Some(capability),
    })
}

/// A direct storage push may outlive its initial CAB while its accepted session must stay unchanged.
///
/// `run_push_graph_transfer` creates this coordinator before opening the CloudSession database so
/// the VFS callback can renew credentials against the persisted session UUID.
pub(super) fn push_capability_renewal(
    remote: &Remote,
    branch: &str,
    force: bool,
    session_id: Uuid,
    expected_transfer_id: Uuid,
    response: CapabilityResponse,
) -> Result<PushCapabilityRenewal, PushGraphTransferError> {
    let repository =
        RepositoryRemote::parse(&remote.url).map_err(PushGraphTransferError::Client)?;
    let refresh_repository = repository.clone();
    let refresh_branch = branch.to_string();
    let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || {
        let request = CapabilityRequest {
            operation: RemoteOperation::Push,
            branch: Some(&refresh_branch),
            force,
        };
        acquire_push_capability(&refresh_repository, &request, session_id, |_| {
            Err("interactive login is unavailable during a push".into())
        })
    });
    PushCapabilityRenewal::new(
        response,
        expected_transfer_id,
        session_id,
        repository.canonical_url(),
        fetch,
    )
}

/// Reopens one client's prior push scope for cleanup or a published-lease resume.
///
/// Unpublished sessions have no stored transfer ID, so the capability response supplies it; the
/// renewal still validates the session UUID, repository origin, and any known published lease ID.
pub(super) fn acquire_push_session_renewal(
    remote: &Remote,
    branch: &str,
    force: bool,
    session_id: Uuid,
    expected_transfer_id: Option<Uuid>,
) -> Result<PushCapabilityRenewal, PushGraphTransferError> {
    let repository =
        RepositoryRemote::parse(&remote.url).map_err(PushGraphTransferError::Client)?;
    let request = CapabilityRequest {
        operation: RemoteOperation::Push,
        branch: Some(branch),
        force,
    };
    let response = acquire_push_capability(&repository, &request, session_id, login_origin)
        .map_err(push_capability_error)?;
    let expected_transfer_id = expected_transfer_id.unwrap_or(response.transfer_id);
    push_capability_renewal(
        remote,
        branch,
        force,
        session_id,
        expected_transfer_id,
        response,
    )
}

#[cfg(all(test, feature = "remote-native", not(target_os = "emscripten")))]
mod tests {
    use std::{
        io::{ErrorKind, Read as _, Write as _},
        net::TcpListener,
        sync::{Arc, Mutex},
        thread,
        time::{Duration, Instant},
    };

    use chrono::{DateTime, Duration as ChronoDuration, Utc};
    use gen_http::StatusCode;
    use rusqlite::blockcachevfs::AuthRefreshReason;
    use url::Url;
    use uuid::Uuid;

    use super::{
        PushCapabilityFetcher, PushCapabilityRenewal, ReadCapabilityTokenCache,
        push_capability_error,
    };
    use crate::commands::remote::client::{
        CapabilityResponse, DirectPushCapability, DirectPushWriteCredentials, RemoteClientError,
        SessionScope as ClientSessionScope,
    };

    const TEST_TRANSFER_ID: Uuid = Uuid::from_u128(1);

    fn push_capability_response(
        token: &str,
        token_expires_at: DateTime<Utc>,
        expires_at: DateTime<Utc>,
        database_uri: &str,
        publish_url: &str,
        abort_url: &str,
        session_scope: ClientSessionScope,
    ) -> CapabilityResponse {
        CapabilityResponse {
            remote_url: None,
            expires_at,
            default_branch: "main".to_string(),
            transfer_id: TEST_TRANSFER_ID,
            direct_push: Some(DirectPushCapability {
                database_uri: database_uri.replace("TOKEN", token),
                token_expires_at,
                session_id: TEST_TRANSFER_ID,
                session_scope,
                publish_url: publish_url.to_string(),
                abort_url: abort_url.to_string(),
                write_credentials: None,
            }),
        }
    }

    fn push_session_scope() -> ClientSessionScope {
        ClientSessionScope {
            principal: "repository:repo-id".to_string(),
            target_database: "default.db".to_string(),
            operations: r#"["write","push","main",false]"#.to_string(),
        }
    }

    fn push_database_uri() -> &'static str {
        "gcs://bucket/.gen/graph_db/?database=default.db&project=test-project&vfs=blockcachevfs&endpoint=https%3A%2F%2Fstorage.googleapis.com&access_token=TOKEN"
    }

    fn s3_push_capability_response(
        access_id: &str,
        secret: &str,
        session_token: &str,
        capability: &str,
        token_expires_at: DateTime<Utc>,
        expires_at: DateTime<Utc>,
    ) -> CapabilityResponse {
        let mut response = push_capability_response(
            session_token,
            token_expires_at,
            expires_at,
            "gcs://placeholder/.gen/graph_db/?database=default.db&project=test-project&vfs=blockcachevfs&endpoint=https%3A%2F%2Fstorage.googleapis.com&access_token=TOKEN",
            &s3_push_publish_url(capability),
            &s3_push_abort_url(capability),
            push_session_scope(),
        );
        let capability = response
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability");
        capability.database_uri = format!(
            "s3://genhub-user-files-staging/repos/alice/example/.gen/graph_db/?database=default.db&vfs=blockcachevfs&region=auto&endpoint=https%3A%2F%2Faccount.r2.cloudflarestorage.com&access_id={access_id}&secret_access_key={secret}&session_token={session_token}"
        );
        capability.write_credentials = Some(DirectPushWriteCredentials {
            access_key_id: format!("write-{access_id}"),
            secret_access_key: format!("write-{secret}"),
            session_token: format!("write-{session_token}"),
        });
        response
    }

    fn push_publish_url(token: &str) -> String {
        format!("https://genhub.bio/api/publish?capability={token}")
    }

    fn push_abort_url(token: &str) -> String {
        format!("https://genhub.bio/api/abort?capability={token}")
    }

    fn s3_push_publish_url(token: &str) -> String {
        format!("https://genhub.bio/api/repos/alice/example/dolt/{token}/publish")
    }

    fn s3_push_abort_url(token: &str) -> String {
        format!("https://genhub.bio/api/repos/alice/example/dolt/{token}/abort")
    }

    #[test]
    fn test_read_capability_token_cache_reuses_tokens_until_expiry_or_unauthorized() {
        let now = Utc::now();
        let initial_expiry = now + ChronoDuration::hours(1);
        let cache = ReadCapabilityTokenCache::new("initial-token".to_string(), initial_expiry, now)
            .expect("should create the per-VFS capability token cache");
        let refresh_count = Arc::new(Mutex::new(0));

        for _ in 0..8 {
            let refresh_count = Arc::clone(&refresh_count);
            assert_eq!(
                cache
                    .credential_at(AuthRefreshReason::Request, now, move || {
                        *refresh_count.lock().expect("should lock refresh counter") += 1;
                        Ok(("unexpected-token".to_string(), initial_expiry))
                    })
                    .expect("should reuse a valid token"),
                "initial-token"
            );
        }
        assert_eq!(
            *refresh_count.lock().expect("should lock refresh counter"),
            0,
            "ordinary block requests should not acquire more capabilities"
        );

        let refresh_count_for_unauthorized = Arc::clone(&refresh_count);
        assert_eq!(
            cache
                .credential_at(AuthRefreshReason::Unauthorized, now, move || {
                    *refresh_count_for_unauthorized
                        .lock()
                        .expect("should lock refresh counter") += 1;
                    Ok(("renewed-token".to_string(), initial_expiry))
                })
                .expect("should renew after an authorization rejection"),
            "renewed-token"
        );
        assert_eq!(
            cache
                .credential_at(AuthRefreshReason::Request, now, || {
                    panic!("a renewed token should be reused for ordinary requests")
                })
                .expect("should reuse the renewed token"),
            "renewed-token"
        );

        let near_expiry = initial_expiry - ChronoDuration::seconds(30);
        let refresh_count_for_expiry = Arc::clone(&refresh_count);
        assert_eq!(
            cache
                .credential_at(AuthRefreshReason::Request, near_expiry, move || {
                    *refresh_count_for_expiry
                        .lock()
                        .expect("should lock refresh counter") += 1;
                    Ok((
                        "preemptively-renewed-token".to_string(),
                        near_expiry + ChronoDuration::hours(1),
                    ))
                })
                .expect("should renew a token near its expiry"),
            "preemptively-renewed-token"
        );
        assert_eq!(
            *refresh_count.lock().expect("should lock refresh counter"),
            2,
            "only unauthorized and near-expiry requests should fetch a capability"
        );
    }

    #[test]
    fn test_push_capability_conflicts_keep_contention_retryable_and_retire_rejections() {
        let contention = push_capability_error(RemoteClientError::Http {
            status: StatusCode::CONFLICT,
            message: r#"{"code":409,"message":"Another push is in progress"}"#.to_string(),
        });
        assert!(matches!(
            &contention,
            super::super::push_session::PushGraphTransferError::CapabilityContention
        ));
        assert!(
            !contention.is_terminal(),
            "active lease contention must preserve a resumable session"
        );

        let permanent = push_capability_error(RemoteClientError::Http {
            status: StatusCode::CONFLICT,
            message: r#"{"code":409,"message":"Remote transfer ID cannot be reused"}"#.to_string(),
        });
        assert!(
            permanent.is_terminal(),
            "a rejected capability UUID must be retired"
        );
        assert!(
            !permanent
                .to_string()
                .contains("Remote transfer ID cannot be reused"),
            "capability error details should be sanitized"
        );
        assert!(matches!(
            &permanent,
            super::super::push_session::PushGraphTransferError::CapabilityLeaseInactive
        ));
    }

    #[test]
    fn test_capability_conflict_classification_requires_structured_error_code() {
        for body in [
            r#" { "message" : "Another push is in progress", "code" : 409 } "#,
            r#"{"code":409,"message":"Another push is in progress"}"#,
        ] {
            assert!(matches!(
                push_capability_error(RemoteClientError::Http {
                    status: StatusCode::CONFLICT,
                    message: body.to_string(),
                }),
                super::super::push_session::PushGraphTransferError::CapabilityContention
            ));
        }

        for body in [
            r#"{"code":500,"message":"Another push is in progress"}"#,
            "proxy says another push is in progress",
        ] {
            let error = push_capability_error(RemoteClientError::Http {
                status: StatusCode::CONFLICT,
                message: body.to_string(),
            });
            assert!(error.is_terminal());
            assert!(!matches!(
                error,
                super::super::push_session::PushGraphTransferError::CapabilityContention
            ));
        }

        for body in [
            r#"{"code":409,"message":"Remote transfer ID cannot be reused"}"#,
            r#" { "message":"Remote transfer ID cannot be reused", "code":409 } "#,
        ] {
            assert!(matches!(
                push_capability_error(RemoteClientError::Http {
                    status: StatusCode::CONFLICT,
                    message: body.to_string(),
                }),
                super::super::push_session::PushGraphTransferError::CapabilityLeaseInactive
            ));
        }

        for body in [
            r#"{"code":400,"message":"Remote transfer ID cannot be reused"}"#,
            "proxy says transfer cannot be reused",
        ] {
            let error = push_capability_error(RemoteClientError::Http {
                status: StatusCode::CONFLICT,
                message: body.to_string(),
            });
            assert!(error.is_terminal());
            assert!(!matches!(
                error,
                super::super::push_session::PushGraphTransferError::CapabilityLeaseInactive
            ));
        }
    }

    #[test]
    fn test_initial_push_capability_rejects_off_origin_abort_url() {
        let now = Utc::now();
        let response = push_capability_response(
            "initial-token",
            now + ChronoDuration::hours(1),
            now + ChronoDuration::minutes(15),
            push_database_uri(),
            &push_publish_url("initial-signed-value"),
            "https://attacker.example/api/abort?signature=private-abort-secret",
            push_session_scope(),
        );
        let fetch: Arc<PushCapabilityFetcher> =
            Arc::new(|| Err(RemoteClientError::AuthenticationRequired));

        let error = match PushCapabilityRenewal::new(
            response,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        ) {
            Ok(_) => panic!("should reject an abort endpoint outside the repository origin"),
            Err(error) => error,
        };

        assert!(
            error
                .to_string()
                .contains("abort URL outside the repository origin")
        );
        assert!(!error.to_string().contains("private-abort-secret"));
    }

    #[test]
    fn test_expired_initial_push_capability_renews_before_open() {
        let now = Utc::now();
        let initial = push_capability_response(
            "expired-token",
            now - ChronoDuration::seconds(1),
            now + ChronoDuration::minutes(15),
            push_database_uri(),
            &push_publish_url("initial-signed-value"),
            &push_abort_url("initial-signed-value"),
            push_session_scope(),
        );
        let refreshed = push_capability_response(
            "rotated-token",
            now + ChronoDuration::hours(1),
            now + ChronoDuration::minutes(30),
            push_database_uri(),
            &push_publish_url("refreshed-signed-value"),
            &push_abort_url("refreshed-signed-value"),
            push_session_scope(),
        );
        let refresh_count = Arc::new(Mutex::new(0));
        let fetch_count = Arc::clone(&refresh_count);
        let fetch_response = refreshed.clone();
        let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || {
            *fetch_count
                .lock()
                .expect("should lock capability renewal counter") += 1;
            Ok(fetch_response.clone())
        });

        let renewal = PushCapabilityRenewal::new(
            initial,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        )
        .expect("should renew an expired capability before opening the database");

        assert_eq!(
            renewal
                .auth_token(AuthRefreshReason::Request)
                .expect("should use the renewed access token"),
            "rotated-token"
        );
        assert_eq!(
            *refresh_count
                .lock()
                .expect("should lock capability renewal counter"),
            1,
            "a valid renewed capability should be reused"
        );
        assert_eq!(
            renewal
                .capability_response()
                .expect("should read the renewed capability"),
            refreshed
        );
    }

    #[test]
    fn test_s3_push_callbacks_reuse_both_credential_tuples_until_renewal() {
        let now = Utc::now();
        let initial = s3_push_capability_response(
            "initial-access-id",
            "initial-secret-key",
            "initial-session-token",
            "initial",
            now + ChronoDuration::minutes(15),
            now + ChronoDuration::minutes(15),
        );
        let refreshed = s3_push_capability_response(
            "rotated-access-id",
            "rotated-secret-key",
            "rotated-session-token",
            "rotated",
            now + ChronoDuration::minutes(30),
            now + ChronoDuration::minutes(30),
        );
        let fetch_count = Arc::new(Mutex::new(0));
        let fetch_counter = Arc::clone(&fetch_count);
        let fetch_response = refreshed.clone();
        let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || {
            *fetch_counter
                .lock()
                .expect("should lock capability renewal counter") += 1;
            Ok(fetch_response.clone())
        });
        let renewal = PushCapabilityRenewal::new(
            initial,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        )
        .expect("should accept the scoped R2 push capability");

        for _ in 0..8 {
            let read_credentials = renewal
                .s3_credentials(AuthRefreshReason::Request)
                .expect("should reuse read-scoped credentials");
            let write_credentials = renewal
                .s3_write_credentials(AuthRefreshReason::Request)
                .expect("should reuse write-scoped credentials");
            assert_eq!(read_credentials.access_key_id(), "initial-access-id");
            assert_eq!(write_credentials.access_key_id(), "write-initial-access-id");
        }
        assert_eq!(
            *fetch_count
                .lock()
                .expect("should lock capability renewal counter"),
            0,
            "ordinary storage operations should reuse the push capability"
        );

        let write_credentials = renewal
            .s3_write_credentials(AuthRefreshReason::Unauthorized)
            .expect("should refresh the shared capability after a write authorization failure");
        let read_credentials = renewal
            .s3_credentials(AuthRefreshReason::Request)
            .expect("should reuse read credentials from the refreshed capability");
        assert_eq!(read_credentials.access_key_id(), "rotated-access-id");
        assert_eq!(read_credentials.secret_access_key(), "rotated-secret-key");
        assert_eq!(
            read_credentials.session_token(),
            Some("rotated-session-token")
        );
        assert_eq!(write_credentials.access_key_id(), "write-rotated-access-id");
        assert_eq!(
            write_credentials.secret_access_key(),
            "write-rotated-secret-key"
        );
        assert_eq!(
            write_credentials.session_token(),
            Some("write-rotated-session-token")
        );
        let credentials_debug = format!("{write_credentials:?}");
        for secret in [
            "write-rotated-access-id",
            "write-rotated-secret-key",
            "write-rotated-session-token",
        ] {
            assert!(!credentials_debug.contains(secret));
        }
        assert_eq!(
            *fetch_count
                .lock()
                .expect("should lock capability renewal counter"),
            1,
            "one unauthorized storage request should renew the shared capability once"
        );
        assert_eq!(
            renewal
                .capability_response()
                .expect("should retain the renewed capability"),
            refreshed
        );
    }

    #[test]
    fn test_s3_published_session_can_renew_without_write_credentials() {
        let now = Utc::now();
        let mut response = s3_push_capability_response(
            "access-id",
            "secret-key",
            "session-token",
            "initial",
            now + ChronoDuration::minutes(15),
            now + ChronoDuration::minutes(15),
        );
        response
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability")
            .write_credentials = None;
        let fetch: Arc<PushCapabilityFetcher> =
            Arc::new(|| Err(RemoteClientError::AuthenticationRequired));

        let renewal = PushCapabilityRenewal::new(
            response,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        )
        .expect("published direct-push sessions can renew their read/control capability");

        assert!(
            renewal.s3_credentials(AuthRefreshReason::Request).is_ok(),
            "the read-scoped database URI remains available during recovery"
        );
        assert!(
            renewal
                .s3_write_credentials(AuthRefreshReason::Request)
                .is_err(),
            "a resumed published session must fail closed if it requests a write"
        );
    }

    #[test]
    fn test_s3_published_session_renewal_can_drop_write_credentials() {
        let now = Utc::now();
        let initial = s3_push_capability_response(
            "initial-access-id",
            "initial-secret-key",
            "initial-session-token",
            "initial-capability",
            now + ChronoDuration::minutes(15),
            now + ChronoDuration::minutes(15),
        );
        let mut published = s3_push_capability_response(
            "published-access-id",
            "published-secret-key",
            "published-session-token",
            "published-capability",
            now + ChronoDuration::minutes(30),
            now + ChronoDuration::minutes(30),
        );
        published
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability")
            .write_credentials = None;
        let fetch_response = published.clone();
        let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || Ok(fetch_response.clone()));
        let renewal = PushCapabilityRenewal::new(
            initial,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        )
        .expect("should accept the original writable S3 capability");

        let read_credentials = renewal
            .s3_credentials(AuthRefreshReason::Unauthorized)
            .expect("should renew read credentials for a published graph session");
        assert_eq!(read_credentials.access_key_id(), "published-access-id");
        assert!(
            renewal
                .s3_write_credentials(AuthRefreshReason::Request)
                .is_err(),
            "a published session must not acquire writes after renewal"
        );
        assert_eq!(
            renewal
                .capability_response()
                .expect("should retain the renewed published capability"),
            published
        );
    }

    #[test]
    fn test_s3_capability_rejects_invalid_present_write_credentials() {
        let now = Utc::now();
        let mut response = s3_push_capability_response(
            "access-id",
            "secret-key",
            "session-token",
            "initial",
            now + ChronoDuration::minutes(15),
            now + ChronoDuration::minutes(15),
        );
        response
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability")
            .write_credentials
            .as_mut()
            .expect("should include write credentials")
            .session_token
            .clear();
        let fetch: Arc<PushCapabilityFetcher> =
            Arc::new(|| Err(RemoteClientError::AuthenticationRequired));

        let error = match PushCapabilityRenewal::new(
            response,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        ) {
            Ok(_) => panic!("should reject an empty write session token"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("invalid S3 write credentials"));
    }

    #[test]
    fn test_s3_initial_push_rejects_publish_and_abort_urls_outside_repository_scope() {
        let now = Utc::now();
        let mut response = s3_push_capability_response(
            "access-id",
            "secret-key",
            "session-token",
            "issued-capability",
            now + ChronoDuration::minutes(15),
            now + ChronoDuration::minutes(15),
        );
        let direct_push = response
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability");
        direct_push.publish_url =
            "https://genhub.bio/api/repos/alice/other/dolt/issued-capability/publish".to_string();
        let fetch: Arc<PushCapabilityFetcher> =
            Arc::new(|| Err(RemoteClientError::AuthenticationRequired));

        let error = match PushCapabilityRenewal::new(
            response,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        ) {
            Ok(_) => panic!("S3 publication endpoints must remain inside the repository scope"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("invalid direct-push endpoints"));
        assert!(!error.to_string().contains("other"));
    }

    #[test]
    fn test_s3_initial_push_rejects_unsafe_or_mismatched_endpoint_siblings() {
        let now = Utc::now();
        let invalid_endpoints = [
            (
                "http://attacker.example/api/repos/alice/example/dolt/capability/publish",
                "http://attacker.example/api/repos/alice/example/dolt/capability/abort",
            ),
            (
                "https://genhub.bio/api/repos/alice/example/dolt/capability/publish?token=private",
                "https://genhub.bio/api/repos/alice/example/dolt/capability/abort",
            ),
            (
                "https://user@genhub.bio/api/repos/alice/example/dolt/capability/publish",
                "https://genhub.bio/api/repos/alice/example/dolt/capability/abort",
            ),
            (
                "https://genhub.bio/api/repos/alice/example/dolt/capability/publish",
                "https://genhub.bio/api/repos/alice/example/dolt/other/abort",
            ),
            (
                "https://genhub.bio/api/repos/alice/example/dolt/capability/publish",
                "https://genhub.bio/api/repos/alice/example/dolt/capability/abort#fragment",
            ),
        ];
        for (publish_url, abort_url) in invalid_endpoints {
            let mut response = s3_push_capability_response(
                "access-id",
                "secret-key",
                "session-token",
                "capability",
                now + ChronoDuration::minutes(15),
                now + ChronoDuration::minutes(15),
            );
            let direct_push = response
                .direct_push
                .as_mut()
                .expect("should include the direct-push capability");
            direct_push.publish_url = publish_url.to_string();
            direct_push.abort_url = abort_url.to_string();
            let fetch: Arc<PushCapabilityFetcher> =
                Arc::new(|| Err(RemoteClientError::AuthenticationRequired));

            let error = match PushCapabilityRenewal::new(
                response,
                TEST_TRANSFER_ID,
                TEST_TRANSFER_ID,
                "https://genhub.bio/api/repos/alice/example",
                fetch,
            ) {
                Ok(_) => panic!("publication endpoints must be safe siblings for one capability"),
                Err(error) => error,
            };

            assert!(error.to_string().contains("invalid direct-push endpoints"));
            assert!(!error.to_string().contains("private"));
        }
    }

    #[test]
    fn test_s3_push_renewal_rejects_capabilities_for_another_repository() {
        let now = Utc::now();
        let initial = s3_push_capability_response(
            "initial-access-id",
            "initial-secret-key",
            "initial-session-token",
            "initial-capability",
            now + ChronoDuration::minutes(15),
            now + ChronoDuration::minutes(15),
        );
        let mut refreshed = s3_push_capability_response(
            "rotated-access-id",
            "rotated-secret-key",
            "rotated-session-token",
            "rotated-capability",
            now + ChronoDuration::minutes(30),
            now + ChronoDuration::minutes(30),
        );
        refreshed
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability")
            .publish_url =
            "https://genhub.bio/api/repos/alice/other/dolt/rotated-capability/publish".to_string();
        let fetch_response = refreshed;
        let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || Ok(fetch_response.clone()));
        let renewal = PushCapabilityRenewal::new(
            initial.clone(),
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            "https://genhub.bio/api/repos/alice/example",
            fetch,
        )
        .expect("should accept the initial repository-scoped push capability");

        let error = renewal
            .s3_write_credentials(AuthRefreshReason::Unauthorized)
            .expect_err("renewal must reject endpoints for another repository");

        assert!(!error.to_string().contains("other"));
        assert_eq!(
            renewal
                .capability_response()
                .expect("should retain the prior capability after rejection"),
            initial
        );
    }

    #[test]
    fn test_s3_push_renewal_rejects_changed_storage_or_session_scope() {
        let now = Utc::now();
        let initial = s3_push_capability_response(
            "initial-access-id",
            "initial-secret-key",
            "initial-session-token",
            "initial-capability",
            now + ChronoDuration::minutes(15),
            now + ChronoDuration::minutes(15),
        );
        let mut changed_storage = s3_push_capability_response(
            "rotated-access-id",
            "rotated-secret-key",
            "rotated-session-token",
            "rotated-capability",
            now + ChronoDuration::minutes(30),
            now + ChronoDuration::minutes(30),
        );
        changed_storage
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability")
            .database_uri
            .replace_range(.., "s3://different-bucket/prefix/?database=default.db&vfs=blockcachevfs&region=auto&endpoint=https%3A%2F%2Faccount.r2.cloudflarestorage.com&access_id=rotated-access-id&secret_access_key=rotated-secret-key&session_token=rotated-session-token");
        let mut changed_session = s3_push_capability_response(
            "rotated-access-id",
            "rotated-secret-key",
            "rotated-session-token",
            "rotated-capability",
            now + ChronoDuration::minutes(30),
            now + ChronoDuration::minutes(30),
        );
        changed_session
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability")
            .session_scope
            .operations = r#"["write","push","other-branch",false]"#.to_string();

        for refreshed in [changed_storage, changed_session] {
            let fetch_response = refreshed;
            let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || Ok(fetch_response.clone()));
            let renewal = PushCapabilityRenewal::new(
                initial.clone(),
                TEST_TRANSFER_ID,
                TEST_TRANSFER_ID,
                "https://genhub.bio/api/repos/alice/example",
                fetch,
            )
            .expect("should accept the initial scoped S3 capability");

            let error = renewal
                .s3_write_credentials(AuthRefreshReason::Unauthorized)
                .expect_err("renewal must preserve the authorized S3 object and session scope");

            assert!(!error.to_string().contains("different-bucket"));
            assert!(!error.to_string().contains("other-branch"));
            assert_eq!(
                renewal
                    .capability_response()
                    .expect("should retain the previous capability after rejection"),
                initial
            );
        }
    }

    #[test]
    fn test_s3_endpoint_origin_allows_loopback_http_only_in_debug_builds() {
        let mut response = s3_push_capability_response(
            "access-id",
            "secret-key",
            "session-token",
            "capability",
            Utc::now() + ChronoDuration::minutes(15),
            Utc::now() + ChronoDuration::minutes(15),
        );
        let direct_push = response
            .direct_push
            .as_mut()
            .expect("should include the direct-push capability");
        direct_push.publish_url =
            "http://127.0.0.1:8080/api/repos/alice/example/dolt/capability/publish".to_string();
        direct_push.abort_url =
            "http://127.0.0.1:8080/api/repos/alice/example/dolt/capability/abort".to_string();
        let repository_api_base = Url::parse("http://127.0.0.1:8080/api/repos/alice/example")
            .expect("should parse the test repository API base");
        assert_eq!(
            super::direct_push_endpoints_match(
                &repository_api_base,
                response
                    .direct_push
                    .as_ref()
                    .expect("should include the direct-push capability"),
            ),
            cfg!(debug_assertions)
        );
    }

    #[test]
    fn test_refreshed_abort_url_is_retained_and_used() {
        let now = Utc::now();
        let listener = TcpListener::bind("127.0.0.1:0").expect("should bind abort request server");
        listener
            .set_nonblocking(true)
            .expect("should bound the abort request accept wait");
        let address = listener
            .local_addr()
            .expect("should read abort request server address");
        let repository_origin = format!("http://{address}");
        let refreshed_abort_url = format!(
            "{repository_origin}/custom/session/retire/current?signature=refreshed-abort-secret&mode=force"
        );
        let initial = push_capability_response(
            "expired-token",
            now - ChronoDuration::seconds(1),
            now - ChronoDuration::seconds(1),
            push_database_uri(),
            &format!("{repository_origin}/custom/session/publish?signature=initial-publish-secret"),
            &format!("{repository_origin}/custom/session/retire?signature=initial-abort-secret"),
            push_session_scope(),
        );
        let refreshed = push_capability_response(
            "rotated-token",
            now + ChronoDuration::hours(1),
            now + ChronoDuration::minutes(30),
            push_database_uri(),
            &format!(
                "{repository_origin}/custom/session/commit?signature=refreshed-publish-secret"
            ),
            &refreshed_abort_url,
            push_session_scope(),
        );
        let fetch_response = refreshed.clone();
        let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || Ok(fetch_response.clone()));
        let renewal = PushCapabilityRenewal::new(
            initial,
            TEST_TRANSFER_ID,
            TEST_TRANSFER_ID,
            &format!("{repository_origin}/api/repos/alice/example"),
            fetch,
        )
        .expect("should refresh a valid capability before opening the database");
        let server = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            let (mut stream, _) = loop {
                match listener.accept() {
                    Ok(connection) => break connection,
                    Err(error)
                        if error.kind() == ErrorKind::WouldBlock && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("should accept the session abort request: {error}"),
                }
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("should bound the abort request read");
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            loop {
                let read = stream.read(&mut buffer).expect("should read abort request");
                assert!(read > 0, "abort request should include HTTP headers");
                request.extend_from_slice(&buffer[..read]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            stream
                .write_all(
                    b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .expect("should accept the session abort request");
            String::from_utf8(request).expect("should decode abort request as UTF-8")
        });

        renewal
            .abort()
            .expect("should abort with the refreshed endpoint");
        let request = server.join().expect("abort request server should finish");
        assert!(
            request.starts_with(
                "POST /custom/session/retire/current?signature=refreshed-abort-secret&mode=force "
            ),
            "abort should use the refreshed server-supplied URL: {request}"
        );
        assert!(request.to_ascii_lowercase().contains("content-length: 0"));
    }

    #[test]
    fn test_push_capability_request_uses_fractional_margin_for_short_lifetimes() {
        let now = Utc::now();
        let response = push_capability_response(
            "short-lived-token",
            now + ChronoDuration::seconds(10),
            now + ChronoDuration::minutes(15),
            push_database_uri(),
            &push_publish_url("short-lived-value"),
            &push_abort_url("short-lived-value"),
            push_session_scope(),
        );

        assert!(
            !super::capability_needs_refresh(
                &response,
                now,
                now + ChronoDuration::milliseconds(500)
            ),
            "a fresh short-lived token should not trigger an immediate renewal"
        );
        assert!(super::capability_needs_refresh(
            &response,
            now,
            now + ChronoDuration::seconds(9)
        ));
    }

    #[test]
    fn test_push_capability_renewal_rejects_changed_uri_or_scope() {
        let now = Utc::now();
        let cases = [
            push_capability_response(
                "rotated-token",
                now + ChronoDuration::hours(2),
                now + ChronoDuration::minutes(30),
                "gcs://other-bucket/.gen/graph_db/?database=default.db&project=test-project&vfs=blockcachevfs&endpoint=https%3A%2F%2Fstorage.googleapis.com&access_token=TOKEN",
                &push_publish_url("refreshed-signed-value"),
                &push_abort_url("refreshed-signed-value"),
                push_session_scope(),
            ),
            push_capability_response(
                "rotated-token",
                now + ChronoDuration::hours(2),
                now + ChronoDuration::minutes(30),
                push_database_uri(),
                &push_publish_url("refreshed-signed-value"),
                &push_abort_url("refreshed-signed-value"),
                ClientSessionScope {
                    operations: r#"["write","push","feature",false]"#.to_string(),
                    ..push_session_scope()
                },
            ),
            push_capability_response(
                "rotated-token",
                now + ChronoDuration::hours(2),
                now + ChronoDuration::minutes(30),
                push_database_uri(),
                &push_publish_url("refreshed-signed-value"),
                "https://attacker.example/api/abort?signature=private-abort-secret",
                push_session_scope(),
            ),
        ];

        for refreshed in cases {
            let initial = push_capability_response(
                "initial-token",
                now + ChronoDuration::hours(1),
                now + ChronoDuration::minutes(15),
                push_database_uri(),
                &push_publish_url("initial-signed-value"),
                &push_abort_url("initial-signed-value"),
                push_session_scope(),
            );
            let response = refreshed.clone();
            let fetch: Arc<PushCapabilityFetcher> = Arc::new(move || Ok(response.clone()));
            let renewal = PushCapabilityRenewal::new(
                initial.clone(),
                TEST_TRANSFER_ID,
                TEST_TRANSFER_ID,
                "https://genhub.bio/api/repos/alice/example",
                fetch,
            )
            .expect("should create a valid initial renewal coordinator");

            let error = renewal
                .auth_token(AuthRefreshReason::Unauthorized)
                .expect_err("renewal must reject changes outside access_token");

            assert!(!format!("{error:?}").contains("initial-token"));
            assert!(!format!("{error:?}").contains("private-abort-secret"));
            assert_eq!(
                renewal
                    .capability_response()
                    .expect("should retain the previous capability"),
                initial
            );
        }
    }
}

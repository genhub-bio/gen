//! GenHub client for authorizing graph and asset transfers.
//!
//! Gen stores an HTTP(S) remote as its canonical GenHub repository URL. [`RepositoryRemote`]
//! accepts either the repository page or API URL and derives the control-plane endpoints from
//! that identity. Local `file://` remotes bypass this client and are handled by remote operations.
//!
//! Remote operations request a capability before contacting the graph store. Clone, pull, and
//! fetch use short-lived GCS or S3 URIs returned by GenHub through BlockCacheVFS. Push uses a
//! direct object-storage session: the VFS reads with repository-scoped credentials and writes
//! through a separate temporary credential tuple, then the operations layer asks GenHub to
//! publish the staged manifest. Asset transfer endpoints handle files referenced by the selected
//! branch, and push completion lets GenHub verify object-store receipts before releasing its lease.
//!
//! Capability and asset requests share one origin-scoped authentication flow. Public reads can
//! start anonymously; authenticated requests use an API key, saved credentials, or interactive
//! login. Token refresh and re-login live in `authentication` so remotes on one GenHub host share the
//! same rotated credentials. Signed manifest publication and stale-session checks live in
//! `direct_push` because they are the commit boundary for direct object-storage pushes.

mod authentication;
mod direct_push;
pub use direct_push::{abort_direct_push, confirm_direct_push_session_stale, publish_direct_push};
#[cfg(test)]
mod tests;

use std::{
    collections::{BTreeMap, HashMap},
    env, fmt,
    io::Read as _,
    time::Duration,
};

use chrono::{DateTime, Utc};
use gen_core::{DoltHashId, HashId};
use gen_http::{
    Client, Error as HttpError, HeaderName, HeaderValue, Method, Request, Response, StatusCode,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use url::Url;
use uuid::Uuid;

use self::authentication::{
    AuthenticationOptions, FileTokenStore, RequestAuthorization, TokenStore,
    acquire_request_with_store, authorize_request,
};
use crate::commands::remote::AuthTokens;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RepositoryRemote {
    origin: String,
    namespace: String,
    slug: String,
    canonical_url: String,
}

impl RepositoryRemote {
    /// Remote configuration accepts both page and API URLs, while endpoint calls need one
    /// canonical repository identity from which GenHub routes can be derived.
    pub fn parse(remote_url: &str) -> Result<Self, RemoteClientError> {
        let parsed = Url::parse(remote_url)
            .map_err(|_| RemoteClientError::InvalidRepositoryUrl(remote_url.to_string()))?;
        if parsed.scheme() != "http" && parsed.scheme() != "https" {
            return Err(RemoteClientError::InvalidRepositoryUrl(
                remote_url.to_string(),
            ));
        }
        let origin = normalized_origin(remote_url)?;
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return Err(RemoteClientError::InvalidRepositoryUrl(
                remote_url.to_string(),
            ));
        }
        let segments = parsed
            .path_segments()
            .ok_or_else(|| RemoteClientError::InvalidRepositoryUrl(remote_url.to_string()))?
            .filter(|segment| !segment.is_empty())
            .collect::<Vec<_>>();
        let repository_segments = match segments.as_slice() {
            ["repos", namespace, slug] | ["api", "repos", namespace, slug] => (*namespace, *slug),
            _ => {
                return Err(RemoteClientError::InvalidRepositoryUrl(
                    remote_url.to_string(),
                ));
            }
        };
        let namespace = repository_segments.0.to_string();
        let slug = repository_segments.1.to_string();
        if namespace.is_empty() || slug.is_empty() {
            return Err(RemoteClientError::InvalidRepositoryUrl(
                remote_url.to_string(),
            ));
        }
        let canonical_url = format!("{origin}/api/repos/{namespace}/{slug}");
        Ok(Self {
            origin,
            namespace,
            slug,
            canonical_url,
        })
    }

    pub fn origin(&self) -> &str {
        &self.origin
    }

    pub fn slug(&self) -> &str {
        &self.slug
    }

    pub fn canonical_url(&self) -> &str {
        &self.canonical_url
    }

    fn capability_url(&self) -> String {
        format!(
            "{}/api/repos/{}/{}/remote-capability",
            self.origin, self.namespace, self.slug
        )
    }

    fn asset_transfers_url(&self) -> String {
        format!(
            "{}/api/repos/{}/{}/asset-transfers",
            self.origin, self.namespace, self.slug
        )
    }

    fn asset_transfer_completion_url(&self) -> String {
        format!(
            "{}/api/repos/{}/{}/asset-transfers/complete",
            self.origin, self.namespace, self.slug
        )
    }

    fn asset_transfer_abort_url(&self) -> String {
        format!(
            "{}/api/repos/{}/{}/asset-transfers/abort",
            self.origin, self.namespace, self.slug
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RemoteOperation {
    Clone,
    Pull,
    Push,
}

#[derive(Clone, Debug, Serialize)]
pub struct CapabilityRequest<'branch> {
    pub operation: RemoteOperation,
    pub branch: Option<&'branch str>,
    pub force: bool,
}

#[derive(Clone, Deserialize, Eq, PartialEq)]
pub struct CapabilityResponse {
    pub remote_url: Option<String>,
    pub expires_at: DateTime<Utc>,
    pub default_branch: String,
    /// Identifies the capability's transfer-scoped push lease.
    pub transfer_id: Uuid,
    /// Direct object-storage upload details returned for GenHub pushes.
    #[serde(default)]
    pub direct_push: Option<DirectPushCapability>,
}

impl fmt::Debug for CapabilityResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CapabilityResponse")
            .field("remote_url", &"[REDACTED]")
            .field("expires_at", &self.expires_at)
            .field("default_branch", &self.default_branch)
            .field("transfer_id", &self.transfer_id)
            .field("direct_push", &self.direct_push)
            .finish()
    }
}

/// A GenHub capability for staging graph blocks directly in cloud storage.
#[derive(Clone, Deserialize, Eq, PartialEq)]
pub struct DirectPushCapability {
    /// GCS or S3 database URI containing the short-lived, read-scoped credentials.
    pub database_uri: String,
    /// Earliest expiry time among the push capability's storage credentials.
    pub token_expires_at: DateTime<Utc>,
    /// Stable client session UUID shared with the GenHub lease.
    pub session_id: Uuid,
    /// Context used to bind the local and server-side session attachments.
    pub session_scope: SessionScope,
    /// Signed GenHub endpoint that publishes the accepted session manifest.
    pub publish_url: String,
    /// Signed GenHub endpoint that retires this session’s transfer lease.
    pub abort_url: String,
    /// Short-lived S3 credentials scoped to writes, omitted after graph publication.
    #[serde(default)]
    pub write_credentials: Option<DirectPushWriteCredentials>,
}

/// Write-only credentials paired with a direct S3 graph session.
#[derive(Clone, Deserialize, Eq, PartialEq)]
pub struct DirectPushWriteCredentials {
    /// Temporary access key ID scoped to direct graph writes.
    pub access_key_id: String,
    /// Secret for the temporary write-scoped access key.
    pub secret_access_key: String,
    /// Required session token for the temporary write-scoped access key.
    pub session_token: String,
}

impl fmt::Debug for DirectPushWriteCredentials {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DirectPushWriteCredentials")
            .field("access_key_id", &"[REDACTED]")
            .field("secret_access_key", &"[REDACTED]")
            .field("session_token", &"[REDACTED]")
            .finish()
    }
}

impl fmt::Debug for DirectPushCapability {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DirectPushCapability")
            .field("database_uri", &"[REDACTED]")
            .field("session_id", &self.session_id)
            .field("session_scope", &self.session_scope)
            .field("publish_url", &"[REDACTED]")
            .field("abort_url", &"[REDACTED]")
            .field("write_credentials", &self.write_credentials)
            .finish()
    }
}

/// Scope fields shared by the direct uploader and GenHub's manifest publisher.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct SessionScope {
    pub principal: String,
    pub target_database: String,
    pub operations: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct AssetTransferRequest<'request> {
    /// The complete remote operation whose asset phase is being requested.
    pub operation: RemoteOperation,
    /// The branch whose reachable assets should be transferred.
    pub branch: &'request str,
    /// The lower commit boundary, whose reachable assets are excluded. This is
    /// the commit we are currently at.
    pub from_commit: Option<&'request DoltHashId>,
    /// The inclusive upper commit boundary for the operation.
    pub to_commit: Option<&'request DoltHashId>,
    /// The active push lease, required when planning uploads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transfer_id: Option<Uuid>,
    /// Actual local byte sizes for assets being uploaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upload_sizes: Option<&'request HashMap<HashId, u64>>,
    /// Largest multipart part this client can buffer or stream safely.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_part_size_bytes: Option<u64>,
}

#[derive(Clone, Deserialize, Eq, PartialEq)]
pub struct AssetTransfer {
    pub id: HashId,
    pub url: String,
    /// Headers required by a signed object-store upload URL.
    #[serde(default)]
    pub upload_headers: BTreeMap<String, String>,
    /// Whether the content-addressed object already exists in private storage.
    #[serde(default)]
    pub already_present: bool,
    /// On-demand multipart upload capability for large assets.
    #[serde(default)]
    pub multipart: Option<MultipartAssetTransfer>,
}

impl fmt::Debug for AssetTransfer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AssetTransfer")
            .field("id", &self.id)
            .field("url", &"[REDACTED]")
            .field("upload_headers", &self.upload_headers)
            .field("already_present", &self.already_present)
            .field("multipart", &self.multipart)
            .finish()
    }
}

/// Scoped capability for transferring one large asset in bounded S3 multipart parts.
#[derive(Clone, Deserialize, Eq, PartialEq)]
pub struct MultipartAssetTransfer {
    /// The S3 part size selected for the complete object.
    pub part_size_bytes: u64,
    /// The exact number of parts accepted for this object.
    pub part_count: u32,
    /// Token bound to this repository, push transfer, asset, key, and multipart upload.
    pub upload_token: String,
    /// Same-origin GenHub endpoint that issues short-lived upload URLs on demand.
    pub parts_url: String,
}

impl fmt::Debug for MultipartAssetTransfer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MultipartAssetTransfer")
            .field("part_size_bytes", &self.part_size_bytes)
            .field("part_count", &self.part_count)
            .field("upload_token", &"[REDACTED]")
            .field("parts_url", &"[REDACTED]")
            .finish()
    }
}

#[derive(Clone, Deserialize, Eq, PartialEq)]
pub struct MultipartAssetPartGrant {
    pub part_number: u32,
    pub url: String,
}

impl fmt::Debug for MultipartAssetPartGrant {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MultipartAssetPartGrant")
            .field("part_number", &self.part_number)
            .field("url", &"[REDACTED]")
            .finish()
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct MultipartAssetPartGrantResponse {
    pub parts: Vec<MultipartAssetPartGrant>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MultipartAssetPartGrantRequest<'request> {
    pub upload_token: &'request str,
    pub part_numbers: &'request [u32],
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct AssetTransferResponse {
    pub assets: Vec<AssetTransfer>,
}

/// Identifies one pushed asset and the CRC32C expected from object storage.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct AssetUploadReceipt {
    /// The uploaded branch asset's stable ID.
    pub id: HashId,
    /// The base64-encoded CRC32C calculated alongside the asset's SHA-256.
    pub crc32c: String,
}

/// Completion proof for a scoped object-store multipart upload.
#[derive(Clone, Serialize)]
pub struct MultipartAssetUploadReceipt {
    pub id: HashId,
    pub upload_token: String,
    pub parts: Vec<MultipartAssetPartReceipt>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MultipartAssetPartReceipt {
    pub part_number: u32,
    pub etag: String,
}

#[derive(Clone, Serialize)]
pub struct MultipartAssetAbortUpload {
    pub id: HashId,
    pub upload_token: String,
}

#[derive(Serialize)]
struct AssetMultipartAbortRequest<'request> {
    uploads: &'request [MultipartAssetAbortUpload],
}

fn slice_is_empty<T>(values: &&[T]) -> bool {
    values.is_empty()
}

/// Signals that all uploads for a pushed branch have completed.
#[derive(Clone, Serialize)]
pub struct AssetTransferCompletionRequest<'request> {
    /// The capability-scoped owner of the push lease being completed.
    pub transfer_id: Uuid,
    /// The branch whose expected asset set should be verified.
    pub branch: &'request str,
    /// Provider-checksum receipts for every uploaded or reused object.
    pub assets: &'request [AssetUploadReceipt],
    /// Scoped part receipts required to complete R2 multipart uploads.
    #[serde(skip_serializing_if = "slice_is_empty")]
    pub multipart_uploads: &'request [MultipartAssetUploadReceipt],
}

#[derive(Debug, Error)]
pub enum RemoteClientError {
    #[error("Invalid GenHub repository URL: {0}")]
    InvalidRepositoryUrl(String),
    #[error("Authentication is required; run `gen remote login` or set GENHUB_API_KEY")]
    AuthenticationRequired,
    #[error("Remote endpoint returned HTTP {status}: {message}")]
    Http { status: StatusCode, message: String },
    #[error("GenHub confirmed that the direct object-storage graph session is stale")]
    StaleGraphSession,
    #[error(
        "Failed to decode {endpoint} response (HTTP {status}, declared Content-Length {declared_content_length:?}): {source}"
    )]
    ResponseDecode {
        endpoint: &'static str,
        status: StatusCode,
        declared_content_length: Option<u64>,
        #[source]
        source: serde_json::Error,
    },
    #[error("HTTP client error: {0}")]
    Request(#[from] HttpError),
    #[error("Failed to encode GenHub request: {0}")]
    RequestEncode(#[from] serde_json::Error),
    #[cfg(not(target_os = "emscripten"))]
    #[error("Native remote push request failed")]
    NativeRequest(#[source] reqwest::Error),
    #[error("Token storage error: {0}")]
    TokenStorage(#[from] std::io::Error),
}

const MAX_REMOTE_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Keys credentials by GenHub origin so multiple repository remotes on that host share one login.
pub fn normalized_origin(remote_url: &str) -> Result<String, RemoteClientError> {
    let parsed = Url::parse(remote_url)
        .map_err(|_| RemoteClientError::InvalidRepositoryUrl(remote_url.to_string()))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(RemoteClientError::InvalidRepositoryUrl(
            remote_url.to_string(),
        ));
    }
    Ok(parsed.origin().ascii_serialization())
}

fn response_error(mut response: Response) -> RemoteClientError {
    let status = response.status();
    let mut body = Vec::new();
    if response
        .body_mut()
        .take((MAX_REMOTE_ERROR_BODY_BYTES + 1) as u64)
        .read_to_end(&mut body)
        .is_err()
    {
        body.clear();
    }
    let was_truncated = body.len() > MAX_REMOTE_ERROR_BODY_BYTES;
    body.truncate(MAX_REMOTE_ERROR_BODY_BYTES);
    let mut message = String::from_utf8_lossy(&body).into_owned();
    if was_truncated {
        message.push_str(" [response body truncated]");
    }
    if message.is_empty() {
        message = "Unable to read response".to_string();
    }
    RemoteClientError::Http { status, message }
}

fn json_request<T: Serialize>(
    method: Method,
    url: String,
    body: &T,
) -> Result<Request, RemoteClientError> {
    Ok(Request::new(method, url)
        .header(
            gen_http::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        )
        .body_bytes(serde_json::to_vec(body)?))
}

fn declared_content_length(response: &Response) -> Option<u64> {
    response
        .headers()
        .get(gen_http::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse().ok())
}

fn send_capability(
    client: &Client,
    repository: &RepositoryRemote,
    request: &CapabilityRequest<'_>,
    idempotency_token: Option<Uuid>,
    authorization: RequestAuthorization<'_>,
) -> Result<CapabilityResponse, RemoteClientError> {
    let mut http_request = json_request(Method::POST, repository.capability_url(), request)?;
    if let Some(idempotency_token) = idempotency_token {
        http_request.headers.insert(
            HeaderName::from_static("idempotency-token"),
            HeaderValue::from_str(&idempotency_token.to_string())
                .map_err(|error| HttpError::InvalidRequestHeader(error.to_string()))?,
        );
    }
    let response = client.execute(authorize_request(http_request, authorization)?)?;
    if !response.status().is_success() {
        return Err(response_error(response));
    }
    let status = response.status();
    let declared_content_length = declared_content_length(&response);
    serde_json::from_reader(response.into_body()).map_err(|source| {
        RemoteClientError::ResponseDecode {
            endpoint: "remote capability",
            status,
            declared_content_length,
            source,
        }
    })
}

fn send_asset_transfers(
    client: &Client,
    repository: &RepositoryRemote,
    request: &AssetTransferRequest<'_>,
    authorization: RequestAuthorization<'_>,
) -> Result<AssetTransferResponse, RemoteClientError> {
    let http_request = json_request(Method::POST, repository.asset_transfers_url(), request)?;
    let response = client.execute(authorize_request(http_request, authorization)?)?;
    if !response.status().is_success() {
        return Err(response_error(response));
    }
    let status = response.status();
    let declared_content_length = declared_content_length(&response);
    serde_json::from_reader(response.into_body()).map_err(|source| {
        RemoteClientError::ResponseDecode {
            endpoint: "asset transfers",
            status,
            declared_content_length,
            source,
        }
    })
}

fn send_asset_multipart_part_grants(
    client: &Client,
    parts_url: &str,
    request: &MultipartAssetPartGrantRequest<'_>,
    authorization: RequestAuthorization<'_>,
) -> Result<MultipartAssetPartGrantResponse, RemoteClientError> {
    let http_request = json_request(Method::POST, parts_url.to_string(), request)?
        .timeout(Duration::from_secs(30))
        .max_response_bytes(1024 * 1024);
    let response = client.execute(authorize_request(http_request, authorization)?)?;
    if !response.status().is_success() {
        return Err(response_error(response));
    }
    let status = response.status();
    let declared_content_length = declared_content_length(&response);
    serde_json::from_reader(response.into_body()).map_err(|source| {
        RemoteClientError::ResponseDecode {
            endpoint: "multipart asset part grants",
            status,
            declared_content_length,
            source,
        }
    })
}

fn send_asset_transfer_completion(
    client: &Client,
    repository: &RepositoryRemote,
    request: &AssetTransferCompletionRequest<'_>,
    authorization: RequestAuthorization<'_>,
) -> Result<(), RemoteClientError> {
    let http_request = json_request(
        Method::POST,
        repository.asset_transfer_completion_url(),
        request,
    )?;
    let response = client.execute(authorize_request(http_request, authorization)?)?;
    if !response.status().is_success() {
        return Err(response_error(response));
    }
    Ok(())
}

fn send_asset_multipart_abort(
    client: &Client,
    repository: &RepositoryRemote,
    request: &AssetMultipartAbortRequest<'_>,
    authorization: RequestAuthorization<'_>,
) -> Result<(), RemoteClientError> {
    let http_request = json_request(Method::POST, repository.asset_transfer_abort_url(), request)?;
    let response = client.execute(authorize_request(http_request, authorization)?)?;
    if !response.status().is_success() {
        return Err(response_error(response));
    }
    Ok(())
}

fn same_repository_origin(repository: &RepositoryRemote, candidate_url: &str) -> bool {
    let Ok(candidate) = Url::parse(candidate_url) else {
        return false;
    };
    matches!(candidate.scheme(), "http" | "https")
        && candidate.username().is_empty()
        && candidate.password().is_none()
        && candidate.fragment().is_none()
        && candidate.origin().ascii_serialization() == repository.origin()
}

fn acquire_capability_with_store(
    client: &Client,
    repository: &RepositoryRemote,
    request: &CapabilityRequest<'_>,
    api_key: Option<&str>,
    token_store: &impl TokenStore,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<CapabilityResponse, RemoteClientError> {
    acquire_capability_with_store_and_token(
        client,
        repository,
        request,
        None,
        api_key,
        token_store,
        interactive_login,
    )
}

fn acquire_capability_with_store_and_token(
    client: &Client,
    repository: &RepositoryRemote,
    request: &CapabilityRequest<'_>,
    idempotency_token: Option<Uuid>,
    api_key: Option<&str>,
    token_store: &impl TokenStore,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<CapabilityResponse, RemoteClientError> {
    let allow_anonymous = cfg!(target_os = "emscripten")
        || matches!(
            request.operation,
            RemoteOperation::Clone | RemoteOperation::Pull
        );
    acquire_request_with_store(
        client,
        repository,
        AuthenticationOptions {
            api_key,
            allow_anonymous,
            token_store,
        },
        interactive_login,
        |authorization| {
            send_capability(
                client,
                repository,
                request,
                idempotency_token,
                authorization,
            )
        },
    )
}

/// Clone and pull use this to obtain GenHub’s temporary Dolt transfer URL.
///
/// Pushes use [`acquire_push_capability`] so the session idempotency token stays attached to the
/// capability request.
pub fn acquire_capability(
    repository: &RepositoryRemote,
    request: &CapabilityRequest<'_>,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<CapabilityResponse, RemoteClientError> {
    let client = Client::new();
    let api_key = env::var("GENHUB_API_KEY").ok();
    acquire_capability_with_store(
        &client,
        repository,
        request,
        api_key.as_deref(),
        &FileTokenStore,
        interactive_login,
    )
}

/// Requests a push grant using the idempotency token persisted by the remote operation.
///
/// Reusing the token lets a retried CLI push recover the GenHub lease associated with that
/// logical transfer.
pub fn acquire_push_capability(
    repository: &RepositoryRemote,
    request: &CapabilityRequest<'_>,
    idempotency_token: Uuid,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<CapabilityResponse, RemoteClientError> {
    let client = Client::new();
    let api_key = env::var("GENHUB_API_KEY").ok();
    acquire_capability_with_store_and_token(
        &client,
        repository,
        request,
        Some(idempotency_token),
        api_key.as_deref(),
        &FileTokenStore,
        interactive_login,
    )
}

pub fn acquire_asset_transfers(
    repository: &RepositoryRemote,
    request: &AssetTransferRequest<'_>,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<AssetTransferResponse, RemoteClientError> {
    let client = Client::new();
    let api_key = env::var("GENHUB_API_KEY").ok();
    let allow_anonymous = cfg!(target_os = "emscripten")
        || matches!(
            request.operation,
            RemoteOperation::Clone | RemoteOperation::Pull
        );
    acquire_request_with_store(
        &client,
        repository,
        AuthenticationOptions {
            api_key: api_key.as_deref(),
            allow_anonymous,
            token_store: &FileTokenStore,
        },
        interactive_login,
        |authorization| send_asset_transfers(&client, repository, request, authorization),
    )
}

/// Requests short-lived part URLs from an asset-scoped GenHub capability.
pub fn acquire_asset_multipart_part_grants(
    repository: &RepositoryRemote,
    parts_url: &str,
    request: &MultipartAssetPartGrantRequest<'_>,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<MultipartAssetPartGrantResponse, RemoteClientError> {
    if !same_repository_origin(repository, parts_url) {
        return Err(RemoteClientError::InvalidRepositoryUrl(
            "multipart grant endpoint is outside the GenHub origin".to_string(),
        ));
    }
    let client = Client::new();
    let api_key = env::var("GENHUB_API_KEY").ok();
    acquire_request_with_store(
        &client,
        repository,
        AuthenticationOptions {
            api_key: api_key.as_deref(),
            allow_anonymous: false,
            token_store: &FileTokenStore,
        },
        interactive_login,
        |authorization| {
            send_asset_multipart_part_grants(&client, parts_url, request, authorization)
        },
    )
}

/// Aborts outstanding multipart sessions after an upload or completion failure.
pub fn abort_asset_multipart_uploads(
    repository: &RepositoryRemote,
    uploads: &[MultipartAssetAbortUpload],
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<(), RemoteClientError> {
    if uploads.is_empty() {
        return Ok(());
    }
    let client = Client::new();
    let api_key = env::var("GENHUB_API_KEY").ok();
    let request = AssetMultipartAbortRequest { uploads };
    acquire_request_with_store(
        &client,
        repository,
        AuthenticationOptions {
            api_key: api_key.as_deref(),
            allow_anonymous: cfg!(target_os = "emscripten"),
            token_store: &FileTokenStore,
        },
        interactive_login,
        |authorization| send_asset_multipart_abort(&client, repository, &request, authorization),
    )
}

/// Push operations call this after graph and asset staging so GenHub can verify receipts before
/// releasing the transfer lease.
pub fn complete_asset_transfers(
    repository: &RepositoryRemote,
    request: &AssetTransferCompletionRequest<'_>,
    interactive_login: impl FnOnce(&str) -> Result<AuthTokens, Box<dyn std::error::Error>>,
) -> Result<(), RemoteClientError> {
    let client = Client::new();
    let api_key = env::var("GENHUB_API_KEY").ok();
    acquire_request_with_store(
        &client,
        repository,
        AuthenticationOptions {
            api_key: api_key.as_deref(),
            allow_anonymous: cfg!(target_os = "emscripten"),
            token_store: &FileTokenStore,
        },
        interactive_login,
        |authorization| send_asset_transfer_completion(&client, repository, request, authorization),
    )
}

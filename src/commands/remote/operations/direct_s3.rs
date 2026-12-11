//! S3/R2-specific session and asset transfer behavior.

use std::{
    collections::{BTreeMap, HashMap},
    error::Error,
    fs,
};
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use std::{
    io::{self, Read as _, Seek as _},
    path::Path,
    time::Instant,
};

use gen_core::{HashId, config::Workspace};
use gen_models::assets::AssetRef;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use reqwest::blocking::{Body, Client};
use rusqlite::blockcachevfs::{BlockCacheSessionOptions, CloudConnectionUri, S3Credentials};
use url::{Host, Url};

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use super::AssetUploadJob;
use super::{capability::PushCapabilityRenewal, direct_push::AssetUploadPlan};
use crate::commands::remote::client::{
    AssetTransfer, AssetTransferRequest, DirectPushCapability, RemoteOperation,
};
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
use crate::commands::remote::{
    client::{
        MultipartAssetAbortUpload, MultipartAssetPartGrantRequest, MultipartAssetPartReceipt,
        MultipartAssetUploadReceipt, RepositoryRemote, abort_asset_multipart_uploads,
        acquire_asset_multipart_part_grants,
    },
    login_origin,
    progress::AssetUploadProgressReporter,
};

pub(super) fn validate_capability_scope(
    repository_api_base: &Url,
    direct_push: &DirectPushCapability,
    uri: &CloudConnectionUri,
) -> Result<(), &'static str> {
    if uri.s3_credentials().is_none() {
        return Err("GenHub returned an invalid direct object-storage database URI");
    }
    if direct_push.write_credentials.is_some() && direct_s3_write_credentials(direct_push).is_none()
    {
        return Err("GenHub returned invalid S3 write credentials");
    }
    if !direct_push_endpoints_match(repository_api_base, direct_push) {
        return Err("GenHub returned invalid direct-push endpoints for the repository");
    }
    Ok(())
}

pub(super) fn direct_s3_write_credentials(
    direct_push: &DirectPushCapability,
) -> Option<S3Credentials> {
    let credentials = direct_push.write_credentials.as_ref()?;
    S3Credentials::new(
        credentials.access_key_id.clone(),
        credentials.secret_access_key.clone(),
        Some(credentials.session_token.clone()),
    )
    .ok()
}

pub(super) fn direct_push_endpoints_match(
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

fn is_loopback_host(host: Host<&str>) -> bool {
    match host {
        Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        Host::Ipv4(address) => address.is_loopback(),
        Host::Ipv6(address) => address.is_loopback(),
    }
}

pub(super) fn configure_session(
    options: BlockCacheSessionOptions,
    renewal: &PushCapabilityRenewal,
) -> BlockCacheSessionOptions {
    let read_credential_renewal = renewal.clone();
    let write_credential_renewal = renewal.clone();
    options
        .s3_auth_refresh(move |_storage, _account, _container, reason| {
            read_credential_renewal.s3_credentials(reason)
        })
        .s3_write_auth_refresh(move |_storage, _account, _container, reason| {
            write_credential_renewal.s3_write_credentials(reason)
        })
}

pub(super) fn prepare_upload_plan(
    workspace: &Workspace,
    assets: &HashMap<HashId, AssetRef>,
) -> Result<AssetUploadPlan, Box<dyn Error>> {
    let mut plan = AssetUploadPlan::default();
    for asset in assets.values() {
        let source_path = super::asset_upload_source_path(workspace, asset)?;
        let size = fs::metadata(&source_path)?.len();
        plan.sizes.insert(asset.id, size);
        plan.sources.insert(asset.id, source_path);
    }
    Ok(plan)
}

pub(super) fn asset_transfer_request<'request>(
    operation: RemoteOperation,
    branch: &'request str,
    from_commit: Option<&'request gen_core::DoltHashId>,
    to_commit: Option<&'request gen_core::DoltHashId>,
    transfer_id: Option<uuid::Uuid>,
    upload_sizes: &'request HashMap<HashId, u64>,
) -> AssetTransferRequest<'request> {
    let is_push = operation == RemoteOperation::Push;
    AssetTransferRequest {
        operation,
        branch,
        from_commit,
        to_commit,
        transfer_id: is_push.then_some(transfer_id).flatten(),
        upload_sizes: is_push.then_some(upload_sizes),
        max_part_size_bytes: is_push.then_some(super::MAX_MULTIPART_PART_SIZE_BYTES),
    }
}

pub(super) fn upload_mode<'transfer>(
    transfer: &'transfer AssetTransfer,
    length: u64,
) -> Result<super::AssetUploadMode<'transfer>, Box<dyn Error>> {
    if transfer.already_present {
        if transfer.multipart.is_some() {
            return Err("asset transfer marks an object present and multipart at once".into());
        }
        return Ok(super::AssetUploadMode::AlreadyPresent);
    }
    if let Some(multipart) = transfer.multipart.as_ref() {
        if !transfer.url.is_empty() || !transfer.upload_headers.is_empty() {
            return Err("multipart asset transfer contains single-PUT fields".into());
        }
        validate_multipart_asset_plan(multipart, length)?;
        return Ok(super::AssetUploadMode::Multipart(multipart));
    }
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
) -> Result<(&'static str, &'static str), Box<dyn Error>> {
    if upload_headers.len() == 1
        && upload_headers
            .iter()
            .any(|(name, value)| name.eq_ignore_ascii_case("if-none-match") && value == "*")
    {
        return Ok(("if-none-match", "*"));
    }
    Err(
        "S3 asset upload capability must include exactly the create-only If-None-Match header"
            .into(),
    )
}

const S3_MINIMUM_MULTIPART_PART_SIZE_BYTES: u64 = 5 * 1024 * 1024;
const S3_MAXIMUM_MULTIPART_PARTS: u32 = 10_000;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
const MULTIPART_PART_GRANT_BATCH_SIZE: usize = 16;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
const MULTIPART_ABORT_BATCH_SIZE: usize = 100;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
const MULTIPART_PART_URL_REFRESH_MARGIN_SECONDS: u64 = 10 * 60;
#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
const MULTIPART_LEASE_REFRESH_INTERVAL: std::time::Duration =
    std::time::Duration::from_secs(5 * 60);

pub(super) fn validate_multipart_asset_plan(
    multipart: &crate::commands::remote::client::MultipartAssetTransfer,
    length: u64,
) -> Result<(), Box<dyn Error>> {
    if multipart.part_size_bytes < S3_MINIMUM_MULTIPART_PART_SIZE_BYTES
        || multipart.part_size_bytes > super::MAX_MULTIPART_PART_SIZE_BYTES
        || multipart.part_count == 0
        || multipart.part_count > S3_MAXIMUM_MULTIPART_PARTS
        || length == 0
        || length.div_ceil(multipart.part_size_bytes) != u64::from(multipart.part_count)
    {
        return Err("multipart asset transfer has an invalid part plan".into());
    }
    super::validate_asset_upload_url(&multipart.parts_url)
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
pub(super) fn upload_asset_multipart(
    client: &Client,
    asset: &AssetRef,
    job: &AssetUploadJob<'_>,
    multipart: &crate::commands::remote::client::MultipartAssetTransfer,
    length: u64,
    progress: &AssetUploadProgressReporter,
) -> Result<MultipartAssetUploadReceipt, Box<dyn Error>> {
    let mut receipts = Vec::with_capacity(multipart.part_count as usize);
    let result = (|| {
        for first_part in (1..=multipart.part_count).step_by(MULTIPART_PART_GRANT_BATCH_SIZE) {
            let last_part = first_part
                .saturating_add(MULTIPART_PART_GRANT_BATCH_SIZE as u32 - 1)
                .min(multipart.part_count);
            let part_numbers = (first_part..=last_part).collect::<Vec<_>>();
            let grants = acquire_asset_multipart_part_grants(
                job.repository,
                &multipart.parts_url,
                &MultipartAssetPartGrantRequest {
                    upload_token: &multipart.upload_token,
                    part_numbers: &part_numbers,
                },
                login_origin,
            )?;
            let mut grants_by_part = validate_multipart_part_grants(&part_numbers, grants.parts)?;
            let mut pending_part_numbers = part_numbers;
            let mut grant_issued_at = Instant::now();
            while let Some(part_number) = pending_part_numbers.first().copied() {
                if grant_issued_at.elapsed().as_secs() >= MULTIPART_PART_URL_REFRESH_MARGIN_SECONDS
                {
                    let refreshed = acquire_asset_multipart_part_grants(
                        job.repository,
                        &multipart.parts_url,
                        &MultipartAssetPartGrantRequest {
                            upload_token: &multipart.upload_token,
                            part_numbers: &pending_part_numbers,
                        },
                        login_origin,
                    )?;
                    grants_by_part.extend(validate_multipart_part_grants(
                        &pending_part_numbers,
                        refreshed.parts,
                    )?);
                    grant_issued_at = Instant::now();
                }
                let url = grants_by_part
                    .get(&part_number)
                    .ok_or("GenHub omitted a requested multipart part URL")?;
                let offset = u64::from(part_number - 1) * multipart.part_size_bytes;
                let part_length = (length - offset).min(multipart.part_size_bytes);
                let keepalive = MultipartLeaseKeepalive::start(
                    job.repository,
                    multipart,
                    &pending_part_numbers,
                )?;
                let upload_result = upload_multipart_part(
                    client,
                    asset,
                    &job.source_path,
                    url,
                    offset,
                    part_length,
                    progress,
                );
                let keepalive_result = keepalive.stop();
                let etag = upload_result?;
                keepalive_result?;
                receipts.push(MultipartAssetPartReceipt { part_number, etag });
                pending_part_numbers.remove(0);
            }
        }
        Ok::<(), Box<dyn Error>>(())
    })();
    if let Err(error) = result {
        let _ = abort_asset_multipart_uploads(
            job.repository,
            &[MultipartAssetAbortUpload {
                id: asset.id,
                upload_token: multipart.upload_token.clone(),
            }],
            login_origin,
        );
        return Err(error);
    }
    Ok(MultipartAssetUploadReceipt {
        id: asset.id,
        upload_token: multipart.upload_token.clone(),
        parts: receipts,
    })
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn validate_multipart_part_grants(
    requested: &[u32],
    grants: Vec<crate::commands::remote::client::MultipartAssetPartGrant>,
) -> Result<HashMap<u32, String>, Box<dyn Error>> {
    if grants.len() != requested.len() {
        return Err("GenHub returned an incomplete multipart URL batch".into());
    }
    let mut by_number = HashMap::with_capacity(grants.len());
    for grant in grants {
        super::validate_asset_upload_url(&grant.url)?;
        if !requested.contains(&grant.part_number)
            || by_number.insert(grant.part_number, grant.url).is_some()
        {
            return Err("GenHub returned an invalid multipart URL batch".into());
        }
    }
    Ok(by_number)
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
struct MultipartLeaseKeepalive {
    stop: std::sync::mpsc::SyncSender<()>,
    worker: std::thread::JoinHandle<Result<(), &'static str>>,
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
impl MultipartLeaseKeepalive {
    fn start(
        repository: &RepositoryRemote,
        multipart: &crate::commands::remote::client::MultipartAssetTransfer,
        part_numbers: &[u32],
    ) -> Result<Self, Box<dyn Error>> {
        let repository = repository.clone();
        let parts_url = multipart.parts_url.clone();
        let upload_token = multipart.upload_token.clone();
        let part_numbers = part_numbers.to_vec();
        let (stop, stopped) = std::sync::mpsc::sync_channel(0);
        let worker = std::thread::Builder::new()
            .name("genhub-r2-lease-refresh".to_string())
            .spawn(move || {
                loop {
                    match stopped.recv_timeout(MULTIPART_LEASE_REFRESH_INTERVAL) {
                        Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                            return Ok(());
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            let response = acquire_asset_multipart_part_grants(
                                &repository,
                                &parts_url,
                                &MultipartAssetPartGrantRequest {
                                    upload_token: &upload_token,
                                    part_numbers: &part_numbers,
                                },
                                login_origin,
                            )
                            .map_err(|_| "GenHub multipart lease refresh failed")?;
                            validate_multipart_part_grants(&part_numbers, response.parts).map_err(
                                |_| "GenHub returned an invalid multipart refresh grant",
                            )?;
                        }
                    }
                }
            })?;
        Ok(Self { stop, worker })
    }

    fn stop(self) -> Result<(), &'static str> {
        let _ = self.stop.send(());
        self.worker
            .join()
            .map_err(|_| "GenHub multipart lease refresh worker failed")?
    }
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
struct UploadPartBodyReader<R> {
    reader: R,
    progress: AssetUploadProgressReporter,
    offset: u64,
    bytes_read: u64,
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
impl<R> UploadPartBodyReader<R> {
    fn new(reader: R, progress: AssetUploadProgressReporter, offset: u64) -> Self {
        Self {
            reader,
            progress,
            offset,
            bytes_read: 0,
        }
    }
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
impl<R: io::Read> io::Read for UploadPartBodyReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let length = self.reader.read(buffer)?;
        if length > 0 {
            self.bytes_read += length as u64;
            self.progress.upload_bytes(self.offset + self.bytes_read);
        }
        Ok(length)
    }
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
fn upload_multipart_part(
    client: &Client,
    asset: &AssetRef,
    source_path: &Path,
    url: &str,
    offset: u64,
    length: u64,
    progress: &AssetUploadProgressReporter,
) -> Result<String, Box<dyn Error>> {
    super::validate_asset_upload_url(url)?;
    let mut file = fs::File::open(source_path)?;
    file.seek(std::io::SeekFrom::Start(offset))?;
    let body = UploadPartBodyReader::new(file.take(length), progress.clone(), offset);
    let response = {
        let _heartbeat = progress.heartbeat("sending an asset part to private storage");
        client
            .put(url)
            .header(reqwest::header::CONTENT_LENGTH, length)
            .body(Body::sized(body, length))
            .send()
            .map_err(|error| error.without_url())?
    };
    if !response.status().is_success() {
        return Err(format!(
            "Asset {} multipart upload failed with HTTP {}",
            asset.id,
            response.status()
        )
        .into());
    }
    response
        .headers()
        .get(reqwest::header::ETAG)
        .and_then(|etag| etag.to_str().ok())
        .filter(|etag| !etag.is_empty())
        .map(str::to_string)
        .ok_or_else(|| "private storage did not return a multipart part ETag".into())
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
pub(super) fn abort_multipart_uploads_best_effort(
    repository: &RepositoryRemote,
    uploads: &[MultipartAssetUploadReceipt],
) {
    let abort_uploads = uploads
        .iter()
        .map(|upload| MultipartAssetAbortUpload {
            id: upload.id,
            upload_token: upload.upload_token.clone(),
        })
        .collect::<Vec<_>>();
    for batch in abort_uploads.chunks(MULTIPART_ABORT_BATCH_SIZE) {
        let _ = abort_asset_multipart_uploads(repository, batch, login_origin);
    }
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
pub(super) fn abort_multipart_transfers_best_effort(
    repository: &RepositoryRemote,
    transfers: &[AssetTransfer],
) {
    let uploads = transfers
        .iter()
        .filter_map(|transfer| {
            transfer
                .multipart
                .as_ref()
                .map(|multipart| MultipartAssetAbortUpload {
                    id: transfer.id,
                    upload_token: multipart.upload_token.clone(),
                })
        })
        .collect::<Vec<_>>();
    for batch in uploads.chunks(MULTIPART_ABORT_BATCH_SIZE) {
        let _ = abort_asset_multipart_uploads(repository, batch, login_origin);
    }
}

#[cfg(all(feature = "remote-native", not(target_os = "emscripten")))]
pub(super) fn abort_multipart_transfer_best_effort(
    repository: &RepositoryRemote,
    id: HashId,
    upload_token: &str,
) {
    let upload = MultipartAssetAbortUpload {
        id,
        upload_token: upload_token.to_string(),
    };
    let _ = abort_asset_multipart_uploads(repository, &[upload], login_origin);
}

//! Models and persistence helpers for Gen operations.
//!
//! An operation is a user-visible change committed to the Dolt-backed graph database. The Dolt
//! commit is the authoritative history entry and records every changed graph row. Gen also writes
//! a `gen_operation_log` row into that database to describe the semantic operation: its kind, the
//! command or summary that produced it, and when it was created. Because this row is committed
//! with the graph changes, it follows branches and can be queried at historical refs.
//!
//! Files used by an operation are tracked as metadata rather than stored in Dolt. A
//! `gen_asset_refs` row identifies each asset by its URI, content checksum, file type, logical
//! path, display name, and role. A `gen_operation_assets` row links an operation-log ID to an
//! asset-reference ID and records the asset's role in that operation, allowing one operation to
//! use multiple assets and one content-addressed asset reference to be reused by multiple
//! operations. These rows are included in the same Dolt commit as the operation, while the file
//! contents live in the workspace asset store or remote object storage addressed by the URI.

use std::{
    fs,
    io::{self, BufReader, Read},
    path::{Path, PathBuf},
};

use gen_core::{DoltHashId, HashId, Sha256Hash, Workspace, calculate_hash};
use itertools::Itertools;
use rusqlite::{
    OptionalExtension, Result as SQLResult, ToSql, params,
    types::{FromSql, FromSqlResult, ToSqlOutput, ValueRef},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::{
    Direction, ModelSelect, ModelSelectError,
    assets::{
        AssetRef, AssetRole, AssetUri, CompressionType, LocalAssetUri, OperationAsset,
        OperationKind, OperationLog, stage_bgzf_asset_copy,
    },
    db::{ConfigConnection, DbContext},
    errors::{
        AddFilesOperationError, FileAdditionError, FileStoreError, OperationError, RemoteError,
    },
    file_types::FileTypes,
    history::{
        HistoryStore,
        dolt::{DoltHistoryStore, is_current_branch_dirty},
    },
    select::ModelSelectRow,
};

pub const GEN_DEFAULT_COMMITTER_NAME: &str = "gen";
pub const DEFAULT_COMMITTER_EMAIL: &str = "gen@genhub.bio";

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationFile {
    pub filename: String,
    pub file_path: String,
    pub file_type: FileTypes,
    pub checksum_override: Option<Sha256Hash>,
    pub role: AssetRole,
    pub upstream_asset_ref_id: Option<HashId>,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct OperationFileInfo {
    pub id: HashId,
    pub filename: String,
    pub file_path: String,
    pub asset_uri: String,
    pub file_type: FileTypes,
    pub checksum: Option<Sha256Hash>,
    #[serde(default)]
    pub materialized_checksum: Option<Sha256Hash>,
}

/// Describes a file source that can be prepared as a content-addressed operation asset.
pub enum FileSource {
    /// A classified stream that will be archived with the existing BGZF staging path.
    Reader {
        /// Stream containing the source bytes.
        reader: Box<dyn Read>,
        /// Compression format already detected for the source stream.
        compression: CompressionType,
        /// Expected SHA-256 of the original source bytes, if supplied by the caller.
        checksum_override: Option<Sha256Hash>,
    },
    /// A finalized BGZF file with checksums calculated while it was produced.
    StagedBgzf {
        /// Path to the staged BGZF file.
        path: PathBuf,
        /// SHA-256 of the exact compressed BGZF bytes.
        archive_checksum: Sha256Hash,
        /// SHA-256 of the decoded BGZF content.
        materialized_checksum: Sha256Hash,
    },
}

impl OperationFile {
    pub fn new(file_path: impl Into<String>) -> Self {
        let file_path = file_path.into();
        let file_type = FileTypes::infer_from_path(&file_path);
        let filename = Path::new(&file_path)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(&file_path)
            .to_string();
        Self {
            filename,
            file_path,
            file_type,
            checksum_override: None,
            role: AssetRole::Input,
            upstream_asset_ref_id: None,
        }
    }

    pub fn set_file_type(mut self, file_type: FileTypes) -> Self {
        self.file_type = file_type;
        self
    }

    pub fn set_checksum_override(mut self, checksum: Sha256Hash) -> Self {
        self.checksum_override = Some(checksum);
        self
    }

    pub fn set_role(mut self, role: AssetRole) -> Self {
        self.role = role;
        self
    }

    pub fn set_upstream_asset_ref_id(mut self, upstream_asset_ref_id: &HashId) -> Self {
        self.upstream_asset_ref_id = Some(*upstream_asset_ref_id);
        self
    }

    /// Construct the AssetRef from an OperationFile
    pub fn prepare_asset_ref(
        &self,
        workspace: &Workspace,
        created_on: i64,
    ) -> Result<AssetRef, FileAdditionError> {
        let file_addition = FileAddition::prepare(
            workspace,
            &self.file_path,
            self.file_type,
            self.checksum_override,
        )?;
        let logical_path =
            Self::storage_file_path(workspace, &self.file_path, file_addition.checksum.as_ref())?;
        let file_type = file_addition.file_type.as_str();
        Ok(AssetRef {
            id: AssetRef::id_hash(
                &file_addition,
                &self.role,
                Some(&logical_path),
                Some(&self.filename),
                self.upstream_asset_ref_id.as_ref(),
            ),
            uri: file_addition.asset_uri,
            file_type: file_type.to_string(),
            checksum: file_addition.checksum,
            materialized_checksum: file_addition.materialized_checksum,
            size: None,
            role: self.role.clone(),
            logical_path: Some(logical_path),
            name: Some(self.filename.clone()),
            created_on,
            upstream_asset_ref_id: self.upstream_asset_ref_id,
        })
    }

    /// Resolves the path stored in operation metadata without materializing remote assets.
    ///
    /// Local inputs keep their original logical path, and remote inputs keep their URI for lazy
    /// access.
    pub fn storage_file_path(
        workspace: &Workspace,
        path_or_uri: &str,
        checksum: Option<&Sha256Hash>,
    ) -> Result<String, FileAdditionError> {
        if LocalAssetUri::is_local_path_or_file_uri(path_or_uri) {
            if !LocalAssetUri::is_index_path(path_or_uri) {
                let source_path = LocalAssetUri::resolve_input_source_path(workspace, path_or_uri)?;
                return LocalAssetUri::logical_file_path(workspace, &source_path);
            }
            let checksum = checksum.ok_or_else(|| {
                FileAdditionError::ChecksumError(format!(
                    "local operation file has no checksum: {path_or_uri}"
                ))
            })?;
            LocalAssetUri::operation_file_path(workspace, path_or_uri, checksum)
        } else {
            Ok(path_or_uri.to_string())
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationInfo {
    pub files: Vec<OperationFile>,
    pub description: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationSummary {
    pub operation_info: OperationInfo,
    pub summary: String,
    /// Exact asset references prepared while an operation consumed its source streams.
    ///
    /// When present, commit tracks these references directly instead of preparing the original
    /// descriptors again. This is used by imports that transform a source while streaming it.
    pub prepared_asset_refs: Option<Vec<AssetRef>>,
}

impl OperationSummary {
    pub fn new(operation_info: OperationInfo, summary: impl Into<String>) -> Self {
        Self {
            operation_info,
            summary: summary.into(),
            prepared_asset_refs: None,
        }
    }

    /// Uses the already-prepared asset references when this operation is committed.
    pub fn with_prepared_asset_refs(mut self, asset_refs: Vec<AssetRef>) -> Self {
        self.prepared_asset_refs = Some(asset_refs);
        self
    }
}

#[cfg_attr(
    feature = "profiling",
    tracing::instrument(skip(context, operation_summary))
)]
pub fn commit_operation_summary(
    context: &DbContext,
    operation_summary: &OperationSummary,
) -> Result<DoltHashId, OperationError> {
    record_operation_summary(context, operation_summary)?;
    let graph_conn = context.graph().conn();
    let history_store = DoltHistoryStore::new_with_config(graph_conn, context.config().conn());
    history_store
        .commit_all(&operation_summary.summary)
        .map_err(OperationError::from)
}

/// Records operation metadata and links its prepared assets.
pub fn record_operation_summary(
    context: &DbContext,
    operation_summary: &OperationSummary,
) -> Result<(), OperationError> {
    let workspace = context.workspace();
    let graph_conn = context.graph().conn();
    let operation_info = &operation_summary.operation_info;

    if !is_current_branch_dirty(graph_conn)? {
        return Err(OperationError::NoChanges);
    }

    let created_on = chrono::Utc::now()
        .timestamp_nanos_opt()
        .expect("should create operation asset timestamp");
    let prepared_assets = match &operation_summary.prepared_asset_refs {
        Some(asset_refs) => asset_refs.clone(),
        None => operation_info
            .files
            .iter()
            .map(|operation_file| operation_file.prepare_asset_ref(workspace, created_on))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| match err {
                FileAdditionError::ConfigError(config_error) => {
                    OperationError::ConfigError(config_error)
                }
                other => OperationError::SQLError(other.to_string()),
            })?,
    };
    let operation_kind = OperationKind::Other(operation_info.description.clone());
    track_asset_refs(
        graph_conn,
        None,
        &operation_kind,
        &operation_summary.summary,
        &prepared_assets,
    )?;

    Ok(())
}

#[cfg_attr(
    feature = "profiling",
    tracing::instrument(skip(graph_conn, log_id, assets))
)]
pub(crate) fn track_asset_refs(
    graph_conn: &crate::db::GraphConnection,
    log_id: Option<&HashId>,
    operation_kind: &OperationKind,
    command: &str,
    assets: &[AssetRef],
) -> Result<(), rusqlite::Error> {
    let created_on = chrono::Utc::now()
        .timestamp_nanos_opt()
        .expect("should create operation asset timestamp");
    let log_id = log_id
        .copied()
        .unwrap_or_else(|| OperationLog::id_hash(operation_kind, command, created_on));
    OperationLog::create(
        graph_conn,
        &OperationLog {
            id: log_id,
            operation_kind: operation_kind.clone(),
            command: command.to_string(),
            created_on,
        },
    )?;

    for asset_ref in assets {
        AssetRef::create(graph_conn, asset_ref)?;
        OperationAsset::create(
            graph_conn,
            &OperationAsset {
                log_id,
                asset_ref_id: asset_ref.id,
                role: asset_ref.role.clone(),
            },
        )?;
    }

    Ok(())
}

#[cfg_attr(
    all(debug_assertions, feature = "profiling"),
    tracing::instrument(skip(context, files, message))
)]
/// Records files used by an operation, retaining local content and preserving remote URIs.
///
/// Checksum overrides let callers reuse checksums calculated while streaming remote content, avoiding
/// a credentials-dependent read whose only purpose would be hashing.
pub fn add_files_operation(
    context: &DbContext,
    files: &[OperationFile],
    message: Option<&str>,
) -> Result<OperationSummary, AddFilesOperationError> {
    let workspace = context.workspace();
    let graph_conn = context.graph().conn();

    let file_additions = files
        .iter()
        .map(|operation_file| {
            let file_addition = FileAddition::prepare(
                workspace,
                &operation_file.file_path,
                operation_file.file_type,
                operation_file.checksum_override,
            )?;
            let operation_file_path = OperationFile::storage_file_path(
                workspace,
                &operation_file.file_path,
                file_addition.checksum.as_ref(),
            )?;
            Ok::<(FileAddition, String, String), FileAdditionError>((
                file_addition,
                operation_file.filename.clone(),
                operation_file_path,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let unique_file_additions = file_additions
        .into_iter()
        .unique_by(|(file_addition, filename, file_path)| {
            (file_addition.id, filename.clone(), file_path.clone())
        })
        .collect::<Vec<_>>();

    let log_id = HashId(calculate_hash(
        &unique_file_additions
            .iter()
            .map(|(file_addition, filename, file_path)| {
                format!("{}:{filename}:{file_path}", file_addition.id)
            })
            .sorted()
            .join(":"),
    ));

    let summary = message.map(str::to_string).unwrap_or_else(|| {
        if files.len() == 1 {
            format!("Add file {}", files[0].file_path)
        } else {
            format!("Add {} files", files.len())
        }
    });
    let created_on = chrono::Utc::now()
        .timestamp_nanos_opt()
        .expect("should create operation asset timestamp");
    let asset_refs = unique_file_additions
        .iter()
        .map(|(file_addition, filename, file_path)| {
            AssetRef::from_file_addition(
                file_addition,
                AssetRole::Input,
                Some(file_path),
                Some(filename),
                None,
                created_on,
            )
        })
        .collect::<Vec<_>>();
    let changes_before = graph_conn.total_changes();
    track_asset_refs(
        graph_conn,
        Some(&log_id),
        &OperationKind::AddFile,
        &summary,
        &asset_refs,
    )?;
    if graph_conn.total_changes() == changes_before {
        return Err(AddFilesOperationError::OperationError(
            OperationError::NoChanges,
        ));
    }

    Ok(OperationSummary::new(
        OperationInfo {
            files: files.to_vec(),
            description: OperationKind::AddFile.as_str().to_string(),
        },
        summary,
    )
    .with_prepared_asset_refs(asset_refs))
}

pub fn calculate_file_checksum<P: AsRef<Path>>(file_path: P) -> Result<Sha256Hash, std::io::Error> {
    let file = std::fs::File::open(file_path)?;
    let reader = BufReader::new(file);
    calculate_reader_checksum(reader)
}

pub fn calculate_reader_checksum<R: std::io::Read>(
    reader: R,
) -> Result<Sha256Hash, std::io::Error> {
    let hash_bytes = calculate_stream_hash(reader)?;
    Ok(Sha256Hash(hash_bytes))
}

fn calculate_stream_hash<R: std::io::Read>(mut reader: R) -> Result<[u8; 32], std::io::Error> {
    let mut hasher = Sha256::new();
    io::copy(&mut reader, &mut hasher)?;
    let result = hasher.finalize();
    let mut hash_array = [0u8; 32];
    hash_array.copy_from_slice(&result);
    Ok(hash_array)
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Deserialize, Serialize, ModelSelect)]
#[model_select(table = "file_additions")]
pub struct FileAddition {
    pub id: HashId,
    pub asset_uri: String,
    pub file_type: FileTypes,
    pub checksum: Option<Sha256Hash>,
    /// SHA-256 of the workspace bytes when they differ from the retained archive bytes.
    #[serde(default)]
    pub materialized_checksum: Option<Sha256Hash>,
}

impl FileAddition {
    pub fn file_path(&self) -> &str {
        self.asset_uri
            .strip_prefix(LocalAssetUri::SCHEME)
            .unwrap_or(&self.asset_uri)
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip(workspace, checksum_override))
    )]
    /// Retains local source content and validates any supplied checksum against it.
    ///
    /// Local assets are retained as BGZF compressed assets; plain inputs record their source checksum separately,
    /// and ordinary gzip inputs are recompressed as bgzf. Native BGZF is stored unchanged. Index sidecars remain
    /// unchanged for direct access by index readers. Remote content remains a lazy URI and can carry an
    /// optional checksum supplied by a caller that already streamed it for useful work; preparation
    /// does not download or verify remote bytes.
    pub fn prepare(
        workspace: &Workspace,
        file_path: &str,
        file_type: FileTypes,
        checksum_override: Option<Sha256Hash>,
    ) -> Result<FileAddition, FileAdditionError> {
        let asset_uri = <dyn AssetUri>::new(workspace, file_path);
        let is_local = LocalAssetUri::is_local_path_or_file_uri(file_path);
        if is_local && !LocalAssetUri::is_index_path(file_path) {
            let source_reader = asset_uri.reader(workspace)?;
            let (compression_type, replayed_reader) =
                CompressionType::sniff(source_reader).map_err(FileAdditionError::FileReadError)?;
            return Self::prepare_from_source(
                workspace,
                file_path,
                file_type,
                FileSource::Reader {
                    reader: Box::new(replayed_reader),
                    compression: compression_type,
                    checksum_override,
                },
                false,
            );
        }

        let checksum = asset_uri.prepare_asset(workspace, checksum_override)?;
        let stored_asset_uri = match checksum.as_ref() {
            Some(checksum) => asset_uri.stored_asset_uri(workspace, checksum)?,
            None => asset_uri.uri().to_string(),
        };

        Ok(FileAddition {
            id: LocalAssetUri::generate_file_addition_id(checksum.as_ref(), &stored_asset_uri),
            asset_uri: stored_asset_uri,
            file_type,
            checksum,
            materialized_checksum: None,
        })
    }

    /// Prepares a source as a retained BGZF asset.
    ///
    /// Reader sources use the established streaming archive path. For staged BGZF sources,
    /// Staged BGZF files are moved when `move_file` is true and copied otherwise. Reader sources
    /// always use the streaming archive path regardless of `move_file`.
    pub fn prepare_from_source(
        workspace: &Workspace,
        source_uri: &str,
        file_type: FileTypes,
        source: FileSource,
        move_file: bool,
    ) -> Result<FileAddition, FileAdditionError> {
        if LocalAssetUri::is_index_path(source_uri) {
            return Err(FileAdditionError::FileReadError(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("index sources cannot be retained as BGZF assets: {source_uri}"),
            )));
        }

        let (archive_checksum, materialized_checksum, staged_path) = match source {
            FileSource::Reader {
                reader,
                compression,
                checksum_override,
            } => {
                let (archive_checksum, source_checksum) = stage_bgzf_asset_copy(
                    workspace,
                    file_type,
                    reader,
                    compression,
                    checksum_override,
                )
                .map_err(|error| match error {
                    FileAdditionError::ChecksumError(message) => {
                        FileAdditionError::ChecksumError(format!("{message}: {source_uri}"))
                    }
                    error => error,
                })?;
                let materialized_checksum =
                    (compression == CompressionType::Plain).then_some(source_checksum);
                (archive_checksum, materialized_checksum, None)
            }
            FileSource::StagedBgzf {
                path,
                archive_checksum,
                materialized_checksum,
            } => (archive_checksum, Some(materialized_checksum), Some(path)),
        };

        let asset_dir = workspace.asset_dir()?;
        let asset_path = asset_dir.join(format!(
            "{archive_checksum}.{}.bgz",
            FileTypes::suffix(file_type)
        ));
        if let Some(staged_path) = staged_path {
            fs::create_dir_all(&asset_dir).map_err(FileAdditionError::FileReadError)?;
            let same_asset_path = staged_path == asset_path
                || (asset_path.exists()
                    && fs::canonicalize(&staged_path).map_err(FileAdditionError::FileReadError)?
                        == fs::canonicalize(&asset_path)
                            .map_err(FileAdditionError::FileReadError)?);
            if !same_asset_path {
                if move_file {
                    fs::rename(staged_path, &asset_path)
                        .map_err(FileAdditionError::FileReadError)?;
                } else {
                    fs::copy(staged_path, &asset_path).map_err(FileAdditionError::FileReadError)?;
                }
            }
        }

        let repo_root = workspace.repo_root()?;
        let relative_path = asset_path
            .strip_prefix(&repo_root)
            .map_err(|_| FileAdditionError::PathOutsideRepo {
                path: asset_path.clone(),
                repo_root,
            })?
            .to_string_lossy();
        let stored_asset_uri = LocalAssetUri::asset_uri(&relative_path);
        let checksum = Some(archive_checksum);

        Ok(FileAddition {
            id: LocalAssetUri::generate_file_addition_id(checksum.as_ref(), &stored_asset_uri),
            asset_uri: stored_asset_uri,
            file_type,
            checksum,
            materialized_checksum,
        })
    }

    #[cfg_attr(
        all(debug_assertions, feature = "profiling"),
        tracing::instrument(skip(self, workspace))
    )]
    pub fn store_file(&self, workspace: &Workspace) -> Result<(), FileStoreError> {
        let asset_uri = <dyn AssetUri>::new(workspace, &self.asset_uri);
        asset_uri.store_file(self, workspace)
    }

    /// Returns the content-addressed filename when this asset has a verified checksum.
    ///
    /// Checksumless remote references do not live under `.gen/assets`, so they have no hashed
    /// storage filename.
    pub fn hashed_filename(&self) -> Option<String> {
        self.checksum
            .as_ref()
            .map(|checksum| <dyn AssetUri>::from_uri(&self.asset_uri).hashed_filename(checksum))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, ModelSelect)]
#[model_select(table = "remotes", history = false)]
pub struct Remote {
    #[model_select(primary_key)]
    pub name: String,
    pub url: String,
}

impl Remote {
    /// Validate remote name - no spaces or special characters except hyphens and underscores
    pub fn validate_name(name: &str) -> Result<(), RemoteError> {
        if name.is_empty() {
            return Err(RemoteError::EmptyName);
        }

        if name
            .chars()
            .any(|c| !c.is_alphanumeric() && c != '-' && c != '_')
        {
            return Err(RemoteError::InvalidNameCharacters);
        }

        Ok(())
    }

    /// Validate URL format
    pub fn validate_url(url: &str) -> Result<(), RemoteError> {
        if url.is_empty() {
            return Err(RemoteError::EmptyUrl);
        }

        // Check if it looks like a URL with a scheme
        if url.contains("://") {
            match url::Url::parse(url) {
                Ok(parsed_url) => {
                    // Only allow http, https, and ssh schemes
                    match parsed_url.scheme() {
                        "http" | "https" | "ssh" | "file" => Ok(()),
                        _ => Err(RemoteError::UnsupportedUrlScheme),
                    }
                }
                Err(_) => Err(RemoteError::InvalidUrl("Invalid URL format".to_string())),
            }
        } else if url.starts_with('/') || url.contains(':') {
            // Assume it's a file path or SSH-style path (like user@host:path)
            Ok(())
        } else {
            Err(RemoteError::UnsupportedUrlScheme)
        }
    }

    /// Create a new remote with the given name and URL
    /// Validates input and handles constraint violations gracefully
    pub fn create(conn: &ConfigConnection, name: &str, url: &str) -> Result<Remote, RemoteError> {
        // Validate input
        Self::validate_name(name)?;
        Self::validate_url(url)?;

        let query = "INSERT INTO remotes (name, url) VALUES (?1, ?2)";
        let mut stmt = conn.prepare(query)?;

        match stmt.execute(params![name, url]) {
            Ok(_) => Ok(Remote {
                name: name.to_string(),
                url: url.to_string(),
            }),
            Err(rusqlite::Error::SqliteFailure(err, _))
                if err.code == rusqlite::ErrorCode::ConstraintViolation =>
            {
                Err(RemoteError::RemoteAlreadyExists(name.to_string()))
            }
            Err(e) => Err(RemoteError::DatabaseError(e)),
        }
    }

    /// Get a remote by name
    pub fn get_by_name(conn: &ConfigConnection, name: &str) -> Result<Remote, RemoteError> {
        Remote::select(conn)
            .name(name)
            .load()?
            .into_iter()
            .next()
            .ok_or_else(|| RemoteError::RemoteNotFound(name.to_string()))
    }

    /// Get a remote by name, returning None if not found (for backward compatibility)
    pub fn get_by_name_optional(conn: &ConfigConnection, name: &str) -> Option<Remote> {
        Self::get_by_name(conn, name).ok()
    }

    /// List all remotes
    pub fn list_all(conn: &ConfigConnection) -> Vec<Remote> {
        Remote::select(conn)
            .order_by(RemoteSelect::Name, Direction::Asc)
            .load()
            .expect("should load remotes")
    }

    /// Delete a remote by name
    pub fn delete(conn: &ConfigConnection, name: &str) -> Result<(), RemoteError> {
        // Check if remote exists first
        Self::get_by_name(conn, name)?;
        RemoteBranch::clear_by_remote(conn, name)?;

        let query = "DELETE FROM remotes WHERE name = ?1";
        let mut stmt = conn.prepare(query)?;
        stmt.execute(params![name])?;
        Ok(())
    }

    /// Check if a remote exists
    pub fn exists(conn: &ConfigConnection, name: &str) -> bool {
        Self::get_by_name_optional(conn, name).is_some()
    }
}

#[derive(Clone, Debug, Eq, PartialEq, ModelSelect)]
#[model_select(table = "remote_branch", history = false)]
pub struct RemoteBranch {
    pub remote_name: Option<String>,
    #[model_select(primary_key)]
    pub name: String,
}

impl RemoteBranch {
    pub fn set_remote_validated(
        conn: &ConfigConnection,
        branch_name: &str,
        remote_name: Option<&str>,
    ) -> Result<(), RemoteError> {
        if let Some(name) = remote_name {
            Remote::get_by_name(conn, name)?;
            conn.execute(
                "DELETE FROM remote_branch WHERE name = ?1",
                params![branch_name],
            )?;
            conn.execute(
                "INSERT INTO remote_branch (name, remote_name) VALUES (?1, ?2)",
                params![branch_name, name],
            )?;
        } else {
            conn.execute(
                "DELETE FROM remote_branch WHERE name = ?1",
                params![branch_name],
            )?;
        }
        Ok(())
    }

    pub fn get_remote(conn: &ConfigConnection, branch_name: &str) -> Option<String> {
        RemoteBranch::select(conn)
            .name(branch_name)
            .only(RemoteBranchSelect::RemoteName)
            .load()
            .ok()?
            .into_iter()
            .next()
            .flatten()
    }

    pub fn clear_by_remote(conn: &ConfigConnection, remote_name: &str) -> Result<(), RemoteError> {
        conn.execute(
            "DELETE FROM remote_branch WHERE remote_name = ?1",
            params![remote_name],
        )?;
        Ok(())
    }
}

/// A remote operation whose graph and asset phases must complete together.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoteOperationKind {
    /// Initializes a workspace from a remote repository.
    Clone,
    /// Advances an existing local branch from a remote repository.
    Pull,
    /// Advances a remote branch from the local repository.
    Push,
}

impl RemoteOperationKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Clone => "clone",
            Self::Pull => "pull",
            Self::Push => "push",
        }
    }
}

impl FromSql for RemoteOperationKind {
    fn column_result(value: ValueRef<'_>) -> FromSqlResult<Self> {
        value.as_str().map(|operation| match operation {
            "clone" => Self::Clone,
            "pull" => Self::Pull,
            "push" => Self::Push,
            _ => unreachable!("remote operation should satisfy its database constraint"),
        })
    }
}

impl ToSql for RemoteOperationKind {
    fn to_sql(&self) -> SQLResult<ToSqlOutput<'_>> {
        Ok(self.as_str().into())
    }
}

/// Tracks a remote operation until its graph and asset phases are complete.
#[derive(Clone, Debug, Eq, PartialEq, ModelSelect)]
#[model_select(table = "remote_operations", history = false)]
pub struct RemoteOperationRecord {
    /// Config database row identifier.
    pub id: i64,
    /// Configured remote participating in the operation.
    pub remote_name: String,
    /// Branch transferred by the operation.
    pub branch_name: String,
    /// Direction of the remote graph transfer.
    pub operation: RemoteOperationKind,
    /// Local branch commit from before the graph transfer.
    pub from_commit: Option<DoltHashId>,
    /// Last commit whose complete asset batch was verified locally.
    pub assets_transfer_checkpoint: Option<DoltHashId>,
    /// Destination graph commit whose assets must be transferred.
    pub to_commit: Option<DoltHashId>,
    /// GenHub push lease retained by a pending operation.
    pub transfer_id: Option<Uuid>,
    /// Client-owned session UUID for the intended graph publication scope.
    pub push_session_id: Option<Uuid>,
    /// Target commit selected for the intended session, distinct from the last published commit.
    pub push_session_target_commit: Option<DoltHashId>,
    /// Whether the intended session may overwrite a divergent remote branch.
    pub push_session_force: Option<bool>,
    /// Unix timestamp after which GenHub will reject the retained push lease.
    pub transfer_expires_at: Option<i64>,
    /// Time at which the operation began.
    pub started_at: String,
    /// Time at which both graph and asset transfer completed.
    pub completed_at: Option<String>,
    /// Time at which the operation became unrecoverable.
    pub failed_at: Option<String>,
}

impl RemoteOperationRecord {
    /// Returns remote heads whose complete local-asset transfer has been recorded.
    ///
    /// A successful push verifies uploads, while a successful clone verifies downloads from the
    /// remote. Pull records are excluded because older clients could checkpoint a local merge head
    /// whose assets were never present remotely.
    pub fn completed_asset_transfer_destinations(
        conn: &ConfigConnection,
        remote_name: &str,
        branch_name: &str,
    ) -> SQLResult<Vec<DoltHashId>> {
        let mut statement = conn.prepare(
            "SELECT to_commit FROM remote_operations \
             WHERE remote_name = ?1 AND branch_name = ?2 \
               AND operation IN ('clone', 'push') \
               AND completed_at IS NOT NULL AND failed_at IS NULL \
               AND to_commit IS NOT NULL \
               AND assets_transfer_checkpoint = to_commit \
             ORDER BY id",
        )?;
        let rows = statement.query_map(params![remote_name, branch_name], |row| row.get(0))?;
        rows.collect()
    }

    /// Resumes an incomplete operation or starts one from the supplied local commit.
    pub fn begin_or_resume(
        conn: &ConfigConnection,
        remote_name: &str,
        branch_name: &str,
        operation: RemoteOperationKind,
        from_commit: Option<&DoltHashId>,
    ) -> SQLResult<Self> {
        let pending = conn
            .query_row(
                "SELECT * FROM remote_operations \
                 WHERE remote_name = ?1 AND branch_name = ?2 \
                   AND completed_at IS NULL AND failed_at IS NULL \
                   -- This is confusing, but this checks whether a clone operation is followed by a pull.
                   -- If a clone fails to download assets, a pull can finish the operation even though the
                   -- persisted operation is clone and the requested operation is pull.
                   AND (operation = ?3 OR operation = 'clone' AND ?3 = 'pull') \
                 ORDER BY id LIMIT 1",
                params![remote_name, branch_name, operation.as_str()],
                Self::process_row,
            )
            .optional()?;
        if let Some(pending) = pending {
            return Ok(pending);
        }

        let assets_transfer_checkpoint = conn
            .query_row(
                "SELECT assets_transfer_checkpoint FROM remote_operations \
                 WHERE remote_name = ?1 AND branch_name = ?2 AND completed_at IS NOT NULL \
                 ORDER BY id DESC LIMIT 1",
                params![remote_name, branch_name],
                |row| row.get::<_, DoltHashId>(0),
            )
            .optional()?;
        let push_session_id = (operation == RemoteOperationKind::Push).then(Uuid::new_v4);
        conn.execute(
            "INSERT INTO remote_operations \
             (remote_name, branch_name, operation, from_commit, assets_transfer_checkpoint, push_session_id) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                remote_name,
                branch_name,
                operation.as_str(),
                from_commit,
                assets_transfer_checkpoint,
                push_session_id
            ],
        )?;
        Self::select(conn)
            .get_by_id(conn.last_insert_rowid())
            .map_err(|error| match error {
                ModelSelectError::DatabaseError(error) => error,
                ModelSelectError::MultipleResults => rusqlite::Error::QueryReturnedMoreThanOneRow,
                ModelSelectError::InvalidSelector(_)
                | ModelSelectError::HistoryNotSupported { .. }
                | ModelSelectError::ProjectionSourceNotSelected { .. } => {
                    rusqlite::Error::InvalidQuery
                }
            })?
            .ok_or(rusqlite::Error::QueryReturnedNoRows)
    }

    /// Persists the graph session's intended publication scope before opening its remote server.
    ///
    /// Keeping the intended destination separate from the published destination lets retries reuse
    /// one UUID while a newer graph is still uploading. Rotating that UUID clears the retired
    /// session's lease but preserves the last published destination and asset checkpoint, so a
    /// same-commit force change cannot mistake the prior publication for the new session.
    pub fn prepare_push_session(
        &mut self,
        conn: &ConfigConnection,
        destination: &DoltHashId,
        force: bool,
    ) -> SQLResult<()> {
        let replacement_session_id = Uuid::new_v4();
        let (push_session_id, transfer_id, transfer_expires_at) = conn.query_row(
            "UPDATE remote_operations \
             SET push_session_id = CASE \
                 WHEN push_session_target_commit = ?1 AND push_session_force = ?2 \
                     THEN push_session_id \
                 WHEN push_session_target_commit IS NULL AND push_session_force IS NULL \
                     AND to_commit IS NULL \
                     THEN push_session_id \
                 ELSE ?3 \
             END, transfer_id = CASE \
                 WHEN push_session_target_commit = ?1 AND push_session_force = ?2 \
                     THEN transfer_id \
                 ELSE NULL \
             END, transfer_expires_at = CASE \
                 WHEN push_session_target_commit = ?1 AND push_session_force = ?2 \
                     THEN transfer_expires_at \
                 ELSE NULL \
             END, push_session_target_commit = ?1, push_session_force = ?2 \
             WHERE id = ?4 AND operation = 'push' \
               AND completed_at IS NULL AND failed_at IS NULL \
             RETURNING push_session_id, transfer_id, transfer_expires_at",
            params![destination, force, replacement_session_id, self.id],
            |row| {
                Ok((
                    row.get::<_, Uuid>(0)?,
                    row.get::<_, Option<Uuid>>(1)?,
                    row.get::<_, Option<i64>>(2)?,
                ))
            },
        )?;
        self.push_session_id = Some(push_session_id);
        self.push_session_target_commit = Some(*destination);
        self.push_session_force = Some(force);
        self.transfer_id = transfer_id;
        self.transfer_expires_at = transfer_expires_at;
        Ok(())
    }

    /// Replaces a confirmed stale graph session and clears only its unpublished graph lease.
    ///
    /// The asset checkpoint and operation history remain attached to this push so the next graph
    /// session can resume the same operation.
    pub fn reset_stale_push_session(
        &mut self,
        conn: &ConfigConnection,
        push_session_id: Uuid,
    ) -> SQLResult<()> {
        let updated = conn.execute(
            "UPDATE remote_operations \
             SET push_session_id = ?1, to_commit = NULL, transfer_id = NULL, \
                 transfer_expires_at = NULL \
             WHERE id = ?2 AND operation = 'push' \
               AND completed_at IS NULL AND failed_at IS NULL",
            params![push_session_id, self.id],
        )?;
        if updated != 1 {
            return Err(rusqlite::Error::InvalidQuery);
        }
        self.push_session_id = Some(push_session_id);
        self.to_commit = None;
        self.transfer_id = None;
        self.transfer_expires_at = None;
        Ok(())
    }

    /// Records the desired end commit an operation is tracking.
    pub fn set_destination(
        &mut self,
        conn: &ConfigConnection,
        to_commit: &DoltHashId,
    ) -> SQLResult<()> {
        conn.execute(
            "UPDATE remote_operations SET to_commit = ?1 WHERE id = ?2",
            params![to_commit, self.id],
        )?;
        self.to_commit = Some(*to_commit);
        Ok(())
    }

    /// After transferring assets for a commit, mark it in the database so subsequent transfers for
    /// resumes can restart from there.
    pub fn advance_assets_transfer_checkpoint(
        &mut self,
        conn: &ConfigConnection,
        commit: &DoltHashId,
    ) -> SQLResult<()> {
        conn.execute(
            "UPDATE remote_operations SET assets_transfer_checkpoint = ?1 WHERE id = ?2",
            params![commit, self.id],
        )?;
        self.assets_transfer_checkpoint = Some(*commit);
        Ok(())
    }

    /// Records the successful push graph transfer and its capability-scoped lease.
    pub fn set_push_destination(
        &mut self,
        conn: &ConfigConnection,
        to_commit: &DoltHashId,
        transfer_id: Uuid,
        transfer_expires_at: i64,
    ) -> SQLResult<()> {
        let updated = conn.execute(
            "UPDATE remote_operations \
             SET to_commit = ?1, transfer_id = ?2, transfer_expires_at = ?3, \
                 push_session_target_commit = COALESCE(push_session_target_commit, ?1), \
                 push_session_force = COALESCE(push_session_force, 0) \
             WHERE id = ?4 AND operation = 'push' AND push_session_id IS NOT NULL \
               AND (push_session_target_commit IS NULL OR push_session_target_commit = ?1)",
            params![to_commit, transfer_id, transfer_expires_at, self.id],
        )?;
        if updated != 1 {
            return Err(rusqlite::Error::InvalidQuery);
        }
        self.to_commit = Some(*to_commit);
        self.transfer_id = Some(transfer_id);
        self.transfer_expires_at = Some(transfer_expires_at);
        if self.push_session_target_commit.is_none() {
            self.push_session_target_commit = Some(*to_commit);
        }
        if self.push_session_force.is_none() {
            self.push_session_force = Some(false);
        }
        Ok(())
    }

    /// Marks the operation complete only after its graph and asset phases succeed.
    pub fn complete(&self, conn: &ConfigConnection) -> SQLResult<()> {
        if self.to_commit.is_none() || self.to_commit != self.assets_transfer_checkpoint {
            self.fail(conn)?;
            return Err(rusqlite::Error::InvalidQuery);
        }
        conn.execute(
            "UPDATE remote_operations SET completed_at = CURRENT_TIMESTAMP WHERE id = ?1",
            [self.id],
        )?;
        Ok(())
    }

    pub fn fail(&self, conn: &ConfigConnection) -> SQLResult<()> {
        conn.execute(
            "UPDATE remote_operations SET failed_at = CURRENT_TIMESTAMP WHERE id = ?1",
            [self.id],
        )?;
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, ModelSelect)]
#[model_select(table = "defaults", history = false)]
pub struct Defaults {
    pub id: i64,
    pub collection_name: Option<String>,
    pub remote_name: Option<String>,
    pub current_branch_name: Option<String>,
    pub default_committer_name: String,
    pub default_committer_email: String,
}

impl Defaults {
    /// Set the default remote by name
    pub fn set_default_remote(
        conn: &ConfigConnection,
        remote_name: Option<&str>,
    ) -> Result<(), RemoteError> {
        // If setting a remote name, validate that it exists
        if let Some(name) = remote_name {
            Remote::get_by_name(conn, name)?;
        }

        let query = "UPDATE defaults SET remote_name = ?1 WHERE id = 1";
        let mut stmt = conn.prepare(query)?;
        stmt.execute(params![remote_name])?;
        Ok(())
    }

    pub fn set_default_remote_compat(
        conn: &ConfigConnection,
        remote_name: Option<&str>,
    ) -> SQLResult<()> {
        let query = "UPDATE defaults SET remote_name = ?1 WHERE id = 1";
        let mut stmt = conn.prepare(query)?;
        stmt.execute(params![remote_name])?;
        Ok(())
    }

    /// Get the default remote name
    pub fn get_default_remote(conn: &ConfigConnection) -> Option<String> {
        Defaults::select(conn)
            .id(1)
            .only(DefaultsSelect::RemoteName)
            .load()
            .ok()?
            .into_iter()
            .next()
            .flatten()
    }

    /// Helper method to get the default remote URL by resolving the remote name
    pub fn get_default_remote_url(conn: &ConfigConnection) -> Option<String> {
        if let Some(remote_name) = Self::get_default_remote(conn) {
            if let Some(remote) = Remote::get_by_name_optional(conn, &remote_name) {
                Some(remote.url)
            } else {
                None
            }
        } else {
            None
        }
    }

    pub fn set_current_branch(conn: &ConfigConnection, branch_name: Option<&str>) -> SQLResult<()> {
        let query = "UPDATE defaults SET current_branch_name = ?1 WHERE id = 1";
        let mut stmt = conn.prepare(query)?;
        stmt.execute(params![branch_name])?;
        Ok(())
    }

    pub fn get_current_branch(conn: &ConfigConnection) -> Option<String> {
        Defaults::select(conn)
            .id(1)
            .only(DefaultsSelect::CurrentBranchName)
            .load()
            .ok()?
            .into_iter()
            .next()
            .flatten()
    }

    pub fn set_default_committer_name(conn: &ConfigConnection, name: &str) -> SQLResult<()> {
        let query = "UPDATE defaults SET default_committer_name = ?1 WHERE id = 1";
        let mut stmt = conn.prepare(query)?;
        stmt.execute(params![name])?;
        Ok(())
    }

    pub fn get_default_committer_name(conn: &ConfigConnection) -> String {
        Defaults::select(conn)
            .id(1)
            .only(DefaultsSelect::DefaultCommitterName)
            .load()
            .ok()
            .and_then(|names| names.into_iter().next())
            .unwrap_or_else(|| GEN_DEFAULT_COMMITTER_NAME.to_string())
    }

    pub fn set_default_committer_email(conn: &ConfigConnection, email: &str) -> SQLResult<()> {
        let query = "UPDATE defaults SET default_committer_email = ?1 WHERE id = 1";
        let mut stmt = conn.prepare(query)?;
        stmt.execute(params![email])?;
        Ok(())
    }

    pub fn get_default_committer_email(conn: &ConfigConnection) -> String {
        Defaults::select(conn)
            .id(1)
            .only(DefaultsSelect::DefaultCommitterEmail)
            .load()
            .ok()
            .and_then(|emails| emails.into_iter().next())
            .unwrap_or_else(|| DEFAULT_COMMITTER_EMAIL.to_string())
    }

    /// Get the defaults record
    pub fn get(conn: &ConfigConnection) -> Option<Defaults> {
        Self::select(conn).id(1).load().ok()?.into_iter().next()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{Cursor, Write},
        path::PathBuf,
        slice::from_ref,
    };

    use tempfile::NamedTempFile;

    use super::*;
    use crate::{
        assets::{AssetRef, AssetRole, OperationAsset, OperationLog},
        collection::Collection,
        file_types::FileTypes,
        history::{HistoryStore, dolt::DoltHistoryStore},
        test_helpers::setup_gen,
    };

    #[cfg(test)]
    mod defaults {
        use super::*;

        #[test]
        fn test_default_remote_functionality() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            // Create test remotes
            Remote::create(config_conn, "origin", "https://example.com/repo.gen").unwrap();
            Remote::create(config_conn, "upstream", "https://upstream.com/repo.gen").unwrap();

            // Test getting default remote when none is set
            assert_eq!(Defaults::get_default_remote(config_conn), None);
            assert_eq!(Defaults::get_default_remote_url(config_conn), None);

            // Test setting default remote
            Defaults::set_default_remote(config_conn, Some("origin")).unwrap();
            assert_eq!(
                Defaults::get_default_remote(config_conn),
                Some("origin".to_string())
            );
            assert_eq!(
                Defaults::get_default_remote_url(config_conn),
                Some("https://example.com/repo.gen".to_string())
            );

            // Test changing default remote
            Defaults::set_default_remote(config_conn, Some("upstream")).unwrap();
            assert_eq!(
                Defaults::get_default_remote(config_conn),
                Some("upstream".to_string())
            );
            assert_eq!(
                Defaults::get_default_remote_url(config_conn),
                Some("https://upstream.com/repo.gen".to_string())
            );

            // Test clearing default remote
            Defaults::set_default_remote(config_conn, None).unwrap();
            assert_eq!(Defaults::get_default_remote(config_conn), None);
            assert_eq!(Defaults::get_default_remote_url(config_conn), None);

            // Test getting URL for non-existent remote (using the compat method to bypass validation)
            Defaults::set_default_remote_compat(config_conn, Some("nonexistent")).unwrap();
            assert_eq!(
                Defaults::get_default_remote(config_conn),
                Some("nonexistent".to_string())
            );
            assert_eq!(Defaults::get_default_remote_url(config_conn), None);
        }

        #[test]
        fn test_defaults_get() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            // Test getting defaults record
            let defaults = Defaults::get(config_conn).unwrap();
            assert_eq!(defaults.id, 1);
            assert_eq!(defaults.collection_name, None);
            assert_eq!(defaults.remote_name, None);
            assert_eq!(defaults.current_branch_name, None);
            assert_eq!(defaults.default_committer_name, GEN_DEFAULT_COMMITTER_NAME);
            assert_eq!(defaults.default_committer_email, DEFAULT_COMMITTER_EMAIL);

            // Set a default remote and test again (using compat method to bypass validation)
            Defaults::set_default_remote_compat(config_conn, Some("test-remote")).unwrap();
            let defaults = Defaults::get(config_conn).unwrap();
            assert_eq!(defaults.remote_name, Some("test-remote".to_string()));
        }

        #[test]
        fn test_current_branch_round_trip() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            assert_eq!(Defaults::get_current_branch(config_conn), None);

            Defaults::set_current_branch(config_conn, Some("feature")).unwrap();
            assert_eq!(
                Defaults::get_current_branch(config_conn),
                Some("feature".to_string())
            );

            Defaults::set_current_branch(config_conn, None).unwrap();
            assert_eq!(Defaults::get_current_branch(config_conn), None);
        }

        #[test]
        fn test_default_committer_round_trip() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            assert_eq!(
                Defaults::get_default_committer_name(config_conn),
                GEN_DEFAULT_COMMITTER_NAME
            );
            assert_eq!(
                Defaults::get_default_committer_email(config_conn),
                DEFAULT_COMMITTER_EMAIL
            );

            Defaults::set_default_committer_name(config_conn, "Test User").unwrap();
            Defaults::set_default_committer_email(config_conn, "test@example.com").unwrap();

            assert_eq!(
                Defaults::get_default_committer_name(config_conn),
                "Test User".to_string()
            );
            assert_eq!(
                Defaults::get_default_committer_email(config_conn),
                "test@example.com".to_string()
            );
            let defaults = Defaults::get(config_conn).expect("should load defaults");
            assert_eq!(defaults.default_committer_name, "Test User");
            assert_eq!(defaults.default_committer_email, "test@example.com");
        }
    }

    #[cfg(test)]
    mod remote_operations {
        use gen_core::DoltHashId;
        use uuid::Uuid;

        use crate::{
            operations::{Remote, RemoteOperationKind, RemoteOperationRecord},
            test_helpers::setup_gen,
        };

        #[test]
        fn test_completed_asset_destinations_require_remote_transfer_evidence() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");

            let clone_head = DoltHashId([1_u8; 20]);
            let mut clone = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Clone,
                None,
            )
            .expect("should begin clone operation");
            clone
                .set_destination(config, &clone_head)
                .expect("should record clone destination");
            clone
                .advance_assets_transfer_checkpoint(config, &clone_head)
                .expect("should record completed clone downloads");
            clone
                .complete(config)
                .expect("should complete clone operation");

            let push_head = DoltHashId([2_u8; 20]);
            let mut push = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should begin push operation");
            push.prepare_push_session(config, &push_head, true)
                .expect("should prepare push session");
            push.set_push_destination(config, &push_head, Uuid::from_u128(1), 1_900_000_000)
                .expect("should record published push destination");
            push.advance_assets_transfer_checkpoint(config, &push_head)
                .expect("should record verified push uploads");
            push.complete(config)
                .expect("should complete push operation");

            let pull_head = DoltHashId([3_u8; 20]);
            let mut pull = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Pull,
                None,
            )
            .expect("should begin pull operation");
            pull.set_destination(config, &pull_head)
                .expect("should record pull destination");
            pull.advance_assets_transfer_checkpoint(config, &pull_head)
                .expect("should record completed pull downloads");
            pull.complete(config)
                .expect("should complete pull operation");

            let incomplete_head = DoltHashId([4_u8; 20]);
            let mut incomplete_push = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should begin incomplete push operation");
            incomplete_push
                .prepare_push_session(config, &incomplete_head, true)
                .expect("should prepare incomplete push session");
            incomplete_push
                .set_push_destination(config, &incomplete_head, Uuid::from_u128(2), 1_900_000_000)
                .expect("should record incomplete graph publication");

            assert_eq!(
                RemoteOperationRecord::completed_asset_transfer_destinations(
                    config, "origin", "main"
                )
                .expect("should load remotely verified asset destinations"),
                vec![clone_head, push_head],
                "only completed clone downloads and verified push uploads establish remote coverage"
            );
        }

        #[test]
        fn test_remote_operation_resumes_until_completed() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");
            let original_commit = DoltHashId([1_u8; 20]);
            let advanced_commit = DoltHashId([2_u8; 20]);

            let mut baseline = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Clone,
                Some(&original_commit),
            )
            .expect("should begin clone operation");
            assert_eq!(baseline.from_commit, Some(original_commit));
            assert_eq!(baseline.assets_transfer_checkpoint, None);
            baseline
                .set_destination(config, &original_commit)
                .expect("should record clone destination");
            baseline
                .advance_assets_transfer_checkpoint(config, &original_commit)
                .expect("should record clone asset checkpoint");
            baseline
                .complete(config)
                .expect("should complete clone operation");

            let operation = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Pull,
                Some(&original_commit),
            )
            .expect("should begin pull operation");
            let mut resumed = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Pull,
                Some(&advanced_commit),
            )
            .expect("should resume pull operation");

            assert_eq!(resumed, operation);
            assert_eq!(resumed.from_commit, Some(original_commit));
            assert_eq!(resumed.assets_transfer_checkpoint, Some(original_commit));

            resumed
                .set_destination(config, &advanced_commit)
                .expect("should record pull destination");
            resumed
                .advance_assets_transfer_checkpoint(config, &advanced_commit)
                .expect("should record pull asset checkpoint");
            resumed
                .complete(config)
                .expect("should complete pull operation");
            let completed = RemoteOperationRecord::select(config)
                .get_by_id(resumed.id)
                .expect("should query completed pull operation")
                .expect("should refetch completed pull operation");
            assert!(
                completed.completed_at.is_some(),
                "completed_at should be set"
            );
            assert_eq!(completed.failed_at, None, "failed_at should remain unset");

            let next = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Pull,
                Some(&advanced_commit),
            )
            .expect("should begin the next pull operation");
            assert_ne!(next.id, operation.id);
            assert_eq!(next.from_commit, Some(advanced_commit));
            assert_eq!(next.assets_transfer_checkpoint, Some(advanced_commit));
        }

        #[test]
        fn test_failed_graph_operation_does_not_resume() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");
            let original_commit = DoltHashId([1_u8; 20]);

            let failed = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Pull,
                Some(&original_commit),
            )
            .expect("should begin pull operation");
            failed.fail(config).expect("should fail pull operation");
            let next = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Pull,
                Some(&original_commit),
            )
            .expect("should begin replacement pull operation");

            assert_ne!(next.id, failed.id);
        }

        #[test]
        fn test_remote_operation_cannot_complete_before_asset_checkpoint() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");
            let destination_commit = DoltHashId([1_u8; 20]);
            let mut operation = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Clone,
                None,
            )
            .expect("should begin clone operation");
            operation
                .set_destination(config, &destination_commit)
                .expect("should record graph destination");

            operation
                .complete(config)
                .expect_err("should require assets to reach graph destination");
            let failed = RemoteOperationRecord::select(config)
                .get_by_id(operation.id)
                .expect("should query failed clone operation")
                .expect("should refetch failed clone operation");
            assert!(failed.failed_at.is_some(), "failed_at should be set");
        }

        #[test]
        fn test_push_operation_resumes_transfer_lease() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");
            let destination_commit = DoltHashId([3_u8; 20]);
            let transfer_id = Uuid::from_u128(7);
            let transfer_expires_at = 1_900_000_000;
            let mut operation = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should begin push operation");
            let push_session_id = operation
                .push_session_id
                .expect("should allocate a stable push session UUID");
            let pending_resume = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should resume push session before graph publication");
            assert_eq!(pending_resume.push_session_id, Some(push_session_id));
            operation
                .set_push_destination(
                    config,
                    &destination_commit,
                    transfer_id,
                    transfer_expires_at,
                )
                .expect("should record push destination and lease");

            let mut resumed = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should resume push operation");

            assert_eq!(resumed.to_commit.as_ref(), Some(&destination_commit));
            assert_eq!(resumed.transfer_id, Some(transfer_id));
            assert_eq!(resumed.transfer_expires_at, Some(transfer_expires_at));
            assert_eq!(resumed.push_session_id, Some(push_session_id));
            assert_eq!(resumed.push_session_target_commit, Some(destination_commit));
            assert_eq!(resumed.push_session_force, Some(false));
            let replacement_session_id = Uuid::new_v4();
            resumed
                .advance_assets_transfer_checkpoint(config, &destination_commit)
                .expect("should retain the same operation asset checkpoint");
            resumed
                .reset_stale_push_session(config, replacement_session_id)
                .expect("should replace a server-confirmed stale graph session");
            assert_ne!(resumed.push_session_id, Some(push_session_id));
            assert_eq!(resumed.to_commit, None);
            assert_eq!(resumed.transfer_id, None);
            assert_eq!(resumed.transfer_expires_at, None);
            assert_eq!(resumed.push_session_target_commit, Some(destination_commit));
            assert_eq!(resumed.push_session_force, Some(false));
            assert_eq!(
                resumed.assets_transfer_checkpoint.as_ref(),
                Some(&destination_commit),
                "stale graph recovery should preserve the in-flight operation's asset history"
            );
            resumed
                .set_push_destination(
                    config,
                    &destination_commit,
                    transfer_id,
                    transfer_expires_at,
                )
                .expect("should record the replacement graph session after it is published");
            resumed
                .complete(config)
                .expect("should complete push operation");
        }

        #[test]
        fn test_push_intended_destination_is_stable_while_new_graph_upload_retries() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");
            let published_commit = DoltHashId([3_u8; 20]);
            let intended_commit = DoltHashId([4_u8; 20]);
            let published_transfer_id = Uuid::from_u128(8);
            let published_transfer_expires_at = 1_900_000_001;
            let mut operation = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should begin push operation");
            operation
                .prepare_push_session(config, &published_commit, true)
                .expect("should persist the force scope used for the published graph");
            operation
                .set_push_destination(
                    config,
                    &published_commit,
                    published_transfer_id,
                    published_transfer_expires_at,
                )
                .expect("should seed the published graph and lease");
            let initial_session_id = operation
                .push_session_id
                .expect("should keep the operation session ID");

            operation
                .prepare_push_session(config, &published_commit, true)
                .expect("should preserve the lease for the unchanged published scope");
            assert_eq!(operation.push_session_id, Some(initial_session_id));
            assert_eq!(operation.transfer_id, Some(published_transfer_id));
            assert_eq!(
                operation.transfer_expires_at,
                Some(published_transfer_expires_at)
            );

            operation
                .prepare_push_session(config, &intended_commit, false)
                .expect("should persist the new graph upload intent");
            let intended_session_id = operation
                .push_session_id
                .expect("should select the intended session ID");
            assert_ne!(intended_session_id, initial_session_id);
            assert_eq!(operation.to_commit, Some(published_commit));
            assert_eq!(operation.transfer_id, None);
            assert_eq!(operation.transfer_expires_at, None);

            let mut retry = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should resume the pending push operation");
            retry
                .prepare_push_session(config, &intended_commit, false)
                .expect("should resume the same intended graph session");

            assert_eq!(retry.push_session_id, Some(intended_session_id));
            assert_eq!(retry.push_session_target_commit, Some(intended_commit));
            assert_eq!(retry.push_session_force, Some(false));
            assert_eq!(retry.to_commit, Some(published_commit));
            assert_eq!(retry.transfer_id, None);
            assert_eq!(retry.transfer_expires_at, None);
        }

        #[test]
        fn test_fresh_push_scope_keeps_its_initial_session_for_each_force_value() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");

            for (branch, force) in [("main", false), ("forced", true)] {
                let mut operation = RemoteOperationRecord::begin_or_resume(
                    config,
                    "origin",
                    branch,
                    RemoteOperationKind::Push,
                    None,
                )
                .expect("should begin a fresh push operation");
                let initial_session_id = operation
                    .push_session_id
                    .expect("should initialize a session for a fresh push");
                assert_eq!(operation.to_commit, None);

                let destination = DoltHashId([if force { 10_u8 } else { 9_u8 }; 20]);
                operation
                    .prepare_push_session(config, &destination, force)
                    .expect("should prepare the requested fresh push scope");
                assert_eq!(operation.push_session_id, Some(initial_session_id));
                assert_eq!(operation.push_session_target_commit, Some(destination));
                assert_eq!(operation.push_session_force, Some(force));

                operation
                    .prepare_push_session(config, &destination, force)
                    .expect("should preserve the UUID while retrying the same fresh scope");
                assert_eq!(operation.push_session_id, Some(initial_session_id));
            }
        }

        #[test]
        fn test_push_intended_scope_rotates_session_only_when_scope_changes() {
            let context = setup_gen();
            let config = context.config().conn();
            Remote::create(config, "origin", "https://example.com/repo")
                .expect("should create remote");
            let first_destination = DoltHashId([5_u8; 20]);
            let second_destination = DoltHashId([6_u8; 20]);
            let mut operation = RemoteOperationRecord::begin_or_resume(
                config,
                "origin",
                "main",
                RemoteOperationKind::Push,
                None,
            )
            .expect("should begin push operation");

            operation
                .prepare_push_session(config, &first_destination, false)
                .expect("should prepare the first intended scope");
            let initial_session_id = operation.push_session_id;
            operation
                .prepare_push_session(config, &first_destination, false)
                .expect("should retain the session for an unchanged scope");
            assert_eq!(operation.push_session_id, initial_session_id);

            operation
                .prepare_push_session(config, &first_destination, true)
                .expect("should rotate when force authorization changes");
            let forced_session_id = operation.push_session_id;
            assert_ne!(forced_session_id, initial_session_id);
            operation
                .prepare_push_session(config, &first_destination, true)
                .expect("should retain the session for the same forced scope");
            assert_eq!(operation.push_session_id, forced_session_id);

            operation
                .prepare_push_session(config, &second_destination, true)
                .expect("should rotate when the intended destination changes");
            assert_ne!(operation.push_session_id, forced_session_id);
            assert_eq!(
                operation.push_session_target_commit,
                Some(second_destination)
            );
            assert_eq!(operation.push_session_force, Some(true));
        }
    }

    #[cfg(test)]
    mod remote {
        use super::*;

        #[test]
        fn test_validate_remote_name() {
            // Valid names
            assert!(Remote::validate_name("origin").is_ok());
            assert!(Remote::validate_name("my-remote").is_ok());
            assert!(Remote::validate_name("remote_1").is_ok());
            assert!(Remote::validate_name("test123").is_ok());

            // Invalid names
            assert!(Remote::validate_name("").is_err());
            assert!(Remote::validate_name("remote with spaces").is_err());
            assert!(Remote::validate_name("remote@special").is_err());
            assert!(Remote::validate_name("remote.dot").is_err());
        }

        #[test]
        fn test_validate_url() {
            // Valid URLs
            assert!(Remote::validate_url("https://genhub.bio/user/repo.gen").is_ok());
            assert!(Remote::validate_url("http://example.com/repo").is_ok());
            assert!(Remote::validate_url("ssh://git@genhub.bio/user/repo.gen").is_ok());
            assert!(Remote::validate_url("/path/to/local/repo").is_ok());
            assert!(Remote::validate_url("user@host:path/to/repo").is_ok());

            // Invalid URLs
            assert!(Remote::validate_url("").is_err());
            assert!(Remote::validate_url("not-a-url").is_err());

            assert!(Remote::validate_url("ftp://invalid-protocol.com").is_err());
        }
    }

    mod remote_branch {
        use super::*;

        #[test]
        fn test_remote_branch_set_remote_valid() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            Remote::create(config_conn, "origin", "https://genhub.bio/user/repo.gen").unwrap();
            let result =
                RemoteBranch::set_remote_validated(config_conn, "test_branch", Some("origin"));
            assert!(result.is_ok());
            assert_eq!(
                RemoteBranch::get_remote(config_conn, "test_branch"),
                Some("origin".to_string())
            );
        }

        #[test]
        fn test_remote_branch_set_remote_nonexistent() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            let result =
                RemoteBranch::set_remote_validated(config_conn, "test_branch", Some("nonexistent"));
            assert_eq!(
                result,
                Err(RemoteError::RemoteNotFound("nonexistent".to_string()))
            );
            assert_eq!(RemoteBranch::get_remote(config_conn, "test_branch"), None);
        }

        #[test]
        fn test_remote_branch_clear_remote() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            Remote::create(config_conn, "origin", "https://genhub.bio/user/repo.gen").unwrap();
            RemoteBranch::set_remote_validated(config_conn, "test_branch", Some("origin")).unwrap();
            assert_eq!(
                RemoteBranch::get_remote(config_conn, "test_branch"),
                Some("origin".to_string())
            );
            RemoteBranch::set_remote_validated(config_conn, "test_branch", None).unwrap();
            assert_eq!(RemoteBranch::get_remote(config_conn, "test_branch"), None);
        }

        #[test]
        fn test_remote_branch_clears_on_remote_delete() {
            let context = setup_gen();
            let config_conn = context.config().conn();

            Remote::create(config_conn, "origin", "https://genhub.bio/user/repo.gen").unwrap();
            RemoteBranch::set_remote_validated(config_conn, "test_branch_cascade", Some("origin"))
                .unwrap();
            assert_eq!(
                RemoteBranch::get_remote(config_conn, "test_branch_cascade"),
                Some("origin".to_string())
            );

            Remote::delete(config_conn, "origin").unwrap();
            assert_eq!(
                RemoteBranch::get_remote(config_conn, "test_branch_cascade"),
                None
            );
        }
    }

    #[test]
    fn test_remote_create() {
        let context = setup_gen();
        let config_conn = context.config().conn();

        // Test successful remote creation
        let remote = Remote::create(config_conn, "origin", "https://example.com/repo.gen").unwrap();
        assert_eq!(remote.name, "origin");
        assert_eq!(remote.url, "https://example.com/repo.gen");

        // Test duplicate name constraint violation
        let result = Remote::create(config_conn, "origin", "https://different.com/repo.gen");
        assert!(result.is_err());
    }

    #[test]
    fn test_remote_get_by_name() {
        let context = setup_gen();
        let config_conn = context.config().conn();

        // Test getting non-existent remote
        let result = Remote::get_by_name_optional(config_conn, "nonexistent");
        assert!(result.is_none());

        // Create a remote and test retrieval
        Remote::create(config_conn, "upstream", "https://upstream.com/repo.gen").unwrap();
        let result = Remote::get_by_name_optional(config_conn, "upstream");
        assert!(result.is_some());
        let remote = result.unwrap();
        assert_eq!(remote.name, "upstream");
        assert_eq!(remote.url, "https://upstream.com/repo.gen");
    }

    #[test]
    fn test_remote_list_all() {
        let context = setup_gen();
        let config_conn = context.config().conn();

        // Test empty list
        let remotes = Remote::list_all(config_conn);
        assert!(remotes.is_empty());

        // Create multiple remotes
        Remote::create(config_conn, "origin", "https://origin.com/repo.gen").unwrap();
        Remote::create(config_conn, "upstream", "https://upstream.com/repo.gen").unwrap();
        Remote::create(config_conn, "fork", "https://fork.com/repo.gen").unwrap();

        // Test list returns all remotes in alphabetical order
        let remotes = Remote::list_all(config_conn);
        assert_eq!(remotes.len(), 3);
        assert_eq!(remotes[0].name, "fork");
        assert_eq!(remotes[1].name, "origin");
        assert_eq!(remotes[2].name, "upstream");
    }

    #[test]
    fn test_remote_delete() {
        let context = setup_gen();
        let config_conn = context.config().conn();

        // Create a remote
        Remote::create(config_conn, "temp", "https://temp.com/repo.gen").unwrap();

        // Verify it exists
        let remote = Remote::get_by_name_optional(config_conn, "temp");
        assert!(remote.is_some());

        // Delete the remote
        let result = Remote::delete(config_conn, "temp");
        assert!(result.is_ok());

        // Verify it's gone
        let remote = Remote::get_by_name_optional(config_conn, "temp");
        assert!(remote.is_none());

        // Test deleting non-existent remote (should return error)
        let result = Remote::delete(config_conn, "nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn test_remote_delete_with_remote_branch_associations() {
        let context = setup_gen();
        let config_conn = context.config().conn();

        Remote::create(config_conn, "test_remote", "https://test.com/repo.gen").unwrap();
        RemoteBranch::set_remote_validated(config_conn, "test_branch", Some("test_remote"))
            .unwrap();
        assert_eq!(
            RemoteBranch::get_remote(config_conn, "test_branch"),
            Some("test_remote".to_string())
        );

        let result = Remote::delete(config_conn, "test_remote");
        assert!(result.is_ok());
        assert_eq!(RemoteBranch::get_remote(config_conn, "test_branch"), None);
        let remote = Remote::get_by_name_optional(config_conn, "test_remote");
        assert!(remote.is_none());
    }

    #[test]
    fn test_calculate_stream_hash() {
        let content = b"Hello, World!";
        let cursor = Cursor::new(content);
        let hash = calculate_stream_hash(cursor).unwrap();

        assert_eq!(hash.len(), 32);

        // Test consistency - same content should produce same hash
        let cursor2 = Cursor::new(content);
        let hash2 = calculate_stream_hash(cursor2).unwrap();
        assert_eq!(hash, hash2);

        // Test different content produces different hash
        let different_content = b"Hello, World!!";
        let cursor3 = Cursor::new(different_content);
        let hash3 = calculate_stream_hash(cursor3).unwrap();
        assert_ne!(hash, hash3);
    }

    #[test]
    fn test_calculate_file_checksum() {
        let mut temp_file = NamedTempFile::new().unwrap();
        let content = b"Test file content for checksum calculation";
        temp_file.write_all(content).unwrap();
        temp_file.flush().unwrap();

        let checksum = calculate_file_checksum(temp_file.path()).unwrap();

        assert_eq!(checksum.0.len(), 32);

        // Test consistency - same file should produce same checksum
        let checksum2 = calculate_file_checksum(temp_file.path()).unwrap();
        assert_eq!(checksum, checksum2);

        // Test with different file content
        let mut temp_file2 = NamedTempFile::new().unwrap();
        let different_content = b"Different test file content";
        temp_file2.write_all(different_content).unwrap();
        temp_file2.flush().unwrap();

        let checksum3 = calculate_file_checksum(temp_file2.path()).unwrap();
        assert_ne!(checksum, checksum3);
    }

    #[test]
    fn test_calculate_file_checksum_nonexistent_file() {
        let result = calculate_file_checksum("/nonexistent/file/path");
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        ));
    }

    #[test]
    fn test_operation_file_new_infers_file_type_from_path() {
        let operation_file = OperationFile::new("fixtures/sample.gb");

        assert_eq!(operation_file.filename, "sample.gb");
        assert_eq!(operation_file.file_path, "fixtures/sample.gb");
        assert_eq!(operation_file.file_type, FileTypes::GenBank);
        assert_eq!(operation_file.checksum_override, None);
    }

    #[test]
    fn test_operation_file_storage_path_normalizes_absolute_repo_path() {
        let context = setup_gen();
        let repo_root = context.workspace().repo_root().unwrap();
        let absolute_path = repo_root.join("nested").join("sample.fa");

        fs::create_dir_all(absolute_path.parent().unwrap()).unwrap();
        fs::write(&absolute_path, b"sample").unwrap();

        let checksum = calculate_file_checksum(&absolute_path).unwrap();
        let storage_path = OperationFile::storage_file_path(
            context.workspace(),
            &absolute_path.to_string_lossy(),
            Some(&checksum),
        )
        .unwrap();

        assert_eq!(storage_path, "nested/sample.fa");
    }

    #[test]
    fn test_native_bgzf_generic_asset_keeps_bytes_and_source_path() {
        let context = setup_gen();
        let fixture_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/simple.fa.bgz");
        let outside_dir = tempfile::tempdir().unwrap();
        let outside_path = outside_dir.path().join("opaque.bin");
        fs::copy(&fixture_path, &outside_path).unwrap();
        let outside_path_string = outside_path.to_string_lossy().to_string();

        let file_addition = FileAddition::prepare(
            context.workspace(),
            &outside_path_string,
            FileTypes::None,
            None,
        )
        .unwrap();
        let storage_path = OperationFile::storage_file_path(
            context.workspace(),
            &outside_path_string,
            file_addition.checksum.as_ref(),
        )
        .unwrap();
        let checksum = file_addition
            .checksum
            .expect("local file addition should have a checksum");
        let archived_path = context
            .workspace()
            .asset_dir()
            .unwrap()
            .join(file_addition.hashed_filename().unwrap());

        assert_eq!(storage_path, ".gen/outside_root/opaque.bin");
        assert_eq!(
            fs::read(archived_path).unwrap(),
            fs::read(fixture_path).unwrap()
        );
        assert_eq!(
            file_addition.asset_uri,
            LocalAssetUri::asset_uri(&format!(".gen/assets/{checksum}.none.bgz")),
        );
    }

    #[test]
    fn test_file_addition_prepare() {
        let context = setup_gen();
        let repo_root = context.workspace().repo_root().unwrap();

        let file1_path = repo_root.join("test_file.bin");
        let file_contents = b"\x00\xffgeneric binary asset\x80";
        fs::write(&file1_path, file_contents).unwrap();
        let file1_path_str = file1_path.to_string_lossy().to_string();
        let fa1 =
            FileAddition::prepare(context.workspace(), &file1_path_str, FileTypes::None, None)
                .expect("should prepare file addition");

        let archive_checksum = fa1.checksum.expect("should checksum generic BGZF asset");
        let materialized_checksum = fa1
            .materialized_checksum
            .expect("should checksum original generic bytes");
        let expected_asset_path = format!(".gen/assets/{archive_checksum}.none.bgz");
        assert_eq!(
            fa1.asset_uri,
            LocalAssetUri::asset_uri(&expected_asset_path)
        );
        assert_eq!(fa1.file_path(), expected_asset_path);
        assert_eq!(
            calculate_file_checksum(&file1_path).unwrap(),
            materialized_checksum
        );
        let archive_path = context.workspace().asset_dir().unwrap().join(
            fa1.hashed_filename()
                .expect("should derive generic BGZF filename"),
        );
        let mut decoded = noodles::bgzf::io::Reader::new(
            fs::File::open(archive_path).expect("should open generic BGZF asset"),
        );
        let mut decoded_contents = Vec::new();
        std::io::Read::read_to_end(&mut decoded, &mut decoded_contents)
            .expect("should decode generic BGZF asset");
        assert_eq!(decoded_contents, file_contents);

        for (file_type, filename) in [
            (FileTypes::Changeset, "generic_changeset.dat"),
            (FileTypes::Tabix, "generic_tabix.dat"),
        ] {
            let source_path = repo_root.join(filename);
            fs::write(&source_path, file_contents).expect("should write generic binary asset");
            let addition = FileAddition::prepare(
                context.workspace(),
                source_path
                    .to_str()
                    .expect("should encode generic asset path"),
                file_type,
                None,
            )
            .expect("should archive formerly excluded file type as BGZF");
            let archive_path = context.workspace().asset_dir().unwrap().join(
                addition
                    .hashed_filename()
                    .expect("should derive generic archive filename"),
            );
            let mut decoded = noodles::bgzf::io::Reader::new(
                fs::File::open(archive_path).expect("should open generic BGZF asset"),
            );
            let mut decoded_contents = Vec::new();
            std::io::Read::read_to_end(&mut decoded, &mut decoded_contents)
                .expect("should decode generic BGZF asset");

            assert!(
                addition
                    .asset_uri
                    .ends_with(&format!(".{}.bgz", FileTypes::suffix(file_type))),
                "{file_type:?} should use its BGZF archive suffix"
            );
            assert_eq!(decoded_contents, file_contents);
        }

        let relative1_id =
            LocalAssetUri::generate_file_addition_id(Some(&archive_checksum), &fa1.asset_uri);

        assert_eq!(fa1.id, relative1_id);
        assert!(
            context
                .workspace()
                .asset_dir()
                .unwrap()
                .join(
                    fa1.hashed_filename()
                        .expect("local file addition should have a checksum"),
                )
                .exists()
        );

        // Second call with same file should return the same FileAddition
        let fa2 =
            FileAddition::prepare(context.workspace(), &file1_path_str, FileTypes::None, None)
                .expect("should prepare same file addition");

        assert_eq!(fa1, fa2);

        let file2_path = repo_root.join("nested").join("file2.txt");
        fs::create_dir_all(file2_path.parent().unwrap()).unwrap();
        fs::write(&file2_path, file_contents).unwrap();
        let file2_path_str = file2_path.to_string_lossy().to_string();

        let fa3 =
            FileAddition::prepare(context.workspace(), &file2_path_str, FileTypes::None, None)
                .expect("should prepare matching file addition");

        assert_eq!(fa1.id, fa3.id);

        fs::write(&file1_path, b"new content").unwrap();
        let fa1_new =
            FileAddition::prepare(context.workspace(), &file1_path_str, FileTypes::None, None)
                .expect("should prepare updated file addition");

        assert_ne!(fa1.id, fa1_new.id);

        let outside_dir = tempfile::tempdir().unwrap();
        let outside_file = outside_dir.path().join("opaque.bin");
        fs::write(&outside_file, file_contents).unwrap();
        let outside_path = outside_file.to_string_lossy().to_string();

        let outside =
            FileAddition::prepare(context.workspace(), &outside_path, FileTypes::None, None)
                .expect("should prepare external file addition");

        assert!(outside.asset_uri.ends_with(".none.bgz"));
        assert!(
            context
                .workspace()
                .asset_dir()
                .unwrap()
                .join(
                    outside
                        .hashed_filename()
                        .expect("local file addition should have a checksum"),
                )
                .exists()
        );
    }

    #[test]
    fn test_plain_local_file_is_archived_as_bgzf_with_both_checksums() {
        let context = setup_gen();
        let repo_root = context.workspace().repo_root().unwrap();
        let source_path = repo_root.join("input.vcf");
        let source_contents = b"##fileformat=VCFv4.3\n#CHROM\tPOS\tID\nchr1\t1\t.\n";
        fs::write(&source_path, source_contents).expect("should write plain VCF source");

        let file_addition = FileAddition::prepare(
            context.workspace(),
            source_path.to_str().expect("should encode VCF source path"),
            FileTypes::VCF,
            None,
        )
        .expect("should archive plain VCF as BGZF");
        let archive_checksum = file_addition
            .checksum
            .expect("should calculate archive checksum");
        let materialized_checksum = file_addition
            .materialized_checksum
            .expect("should calculate source checksum");
        let asset_dir = context.workspace().asset_dir().unwrap();
        let archive_path = asset_dir.join(
            file_addition
                .hashed_filename()
                .expect("should derive content-addressed archive filename"),
        );

        assert_eq!(
            file_addition.asset_uri,
            LocalAssetUri::asset_uri(&format!(".gen/assets/{archive_checksum}.vcf.bgz"))
        );
        assert_eq!(
            calculate_file_checksum(&source_path).unwrap(),
            materialized_checksum
        );
        assert_eq!(
            calculate_file_checksum(&archive_path).unwrap(),
            archive_checksum
        );
        assert_ne!(archive_checksum, materialized_checksum);
        assert_eq!(fs::read(&source_path).unwrap(), source_contents);
        let verified_addition = FileAddition::prepare(
            context.workspace(),
            source_path.to_str().expect("should encode VCF source path"),
            FileTypes::VCF,
            Some(materialized_checksum),
        )
        .expect("should verify the supplied checksum against the plain source bytes");
        assert_eq!(verified_addition.checksum, Some(archive_checksum));

        let mut decoded = noodles::bgzf::io::Reader::new(
            fs::File::open(&archive_path).expect("should open retained BGZF archive"),
        );
        let mut decoded_contents = Vec::new();
        std::io::Read::read_to_end(&mut decoded, &mut decoded_contents)
            .expect("should decode retained BGZF archive");
        assert_eq!(decoded_contents, source_contents);
    }

    #[test]
    fn test_file_addition_prepare_from_source_copies_staged_bgzf_independently() {
        let context = setup_gen();
        let asset_dir = context.workspace().asset_dir().unwrap();
        fs::create_dir_all(&asset_dir).expect("should create asset directory");
        let fixture_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/simple.fa.bgz");
        let bgzf_contents = fs::read(fixture_path).expect("should read BGZF fixture");
        let staged_path = asset_dir.join("staged-source.fa.bgz");
        fs::write(&staged_path, &bgzf_contents).expect("should write ordinary staged file");
        let archive_checksum = calculate_reader_checksum(bgzf_contents.as_slice())
            .expect("should checksum compressed BGZF bytes");
        let materialized_checksum =
            calculate_reader_checksum(noodles::bgzf::io::Reader::new(Cursor::new(&bgzf_contents)))
                .expect("should checksum decoded BGZF contents");

        let addition = FileAddition::prepare_from_source(
            context.workspace(),
            "sorted-source.fa",
            FileTypes::Fasta,
            FileSource::StagedBgzf {
                path: staged_path.clone(),
                archive_checksum,
                materialized_checksum,
            },
            false,
        )
        .expect("should copy a regular staged BGZF path");
        let asset_path = asset_dir.join(
            addition
                .hashed_filename()
                .expect("should derive content-addressed BGZF filename"),
        );

        assert_eq!(addition.checksum, Some(archive_checksum));
        assert_eq!(addition.materialized_checksum, Some(materialized_checksum));
        assert_eq!(fs::read(&asset_path).unwrap(), bgzf_contents);
        assert_eq!(fs::read(&staged_path).unwrap(), bgzf_contents);

        fs::write(&staged_path, b"modified staged source")
            .expect("should modify the retained source after copying");
        assert_eq!(
            fs::read(&asset_path).unwrap(),
            bgzf_contents,
            "the retained copy should not share the source file"
        );
    }

    #[test]
    fn test_file_addition_prepare_from_source_moves_staged_bgzf() {
        let context = setup_gen();
        let asset_dir = context.workspace().asset_dir().unwrap();
        fs::create_dir_all(&asset_dir).expect("should create asset directory");
        let fixture_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/simple.fa.bgz");
        let bgzf_contents = fs::read(fixture_path).expect("should read BGZF fixture");
        let staged_path = asset_dir.join("staged-source.fa.bgz");
        fs::write(&staged_path, &bgzf_contents).expect("should write ordinary staged file");
        let archive_checksum = calculate_reader_checksum(bgzf_contents.as_slice())
            .expect("should checksum compressed BGZF bytes");
        let materialized_checksum =
            calculate_reader_checksum(noodles::bgzf::io::Reader::new(Cursor::new(&bgzf_contents)))
                .expect("should checksum decoded BGZF contents");

        let addition = FileAddition::prepare_from_source(
            context.workspace(),
            "sorted-source.fa",
            FileTypes::Fasta,
            FileSource::StagedBgzf {
                path: staged_path.clone(),
                archive_checksum,
                materialized_checksum,
            },
            true,
        )
        .expect("should move a regular staged BGZF path");
        let asset_path = asset_dir.join(
            addition
                .hashed_filename()
                .expect("should derive content-addressed BGZF filename"),
        );

        assert!(
            !staged_path.exists(),
            "moving should consume the source path"
        );
        assert_eq!(fs::read(&asset_path).unwrap(), bgzf_contents);

        let addition_from_asset_path = FileAddition::prepare_from_source(
            context.workspace(),
            "sorted-source.fa",
            FileTypes::Fasta,
            FileSource::StagedBgzf {
                path: asset_path.clone(),
                archive_checksum,
                materialized_checksum,
            },
            false,
        )
        .expect("should copy an already-canonical staged path without truncating it");
        assert_eq!(addition, addition_from_asset_path);
        assert!(
            asset_path.exists(),
            "same-path move should preserve the asset"
        );
    }

    #[test]
    fn test_index_suffixes_remain_raw_for_direct_index_readers() {
        let context = setup_gen();
        let repo_root = context.workspace().repo_root().unwrap();
        let asset_dir = context.workspace().asset_dir().unwrap();
        let index_contents = b"index bytes\n";

        for (index, extension) in ["fai", "gzi", "tbi", "csi", "bai", "BAI"]
            .iter()
            .enumerate()
        {
            // Distinct stems keep case variants separate on case-insensitive filesystems.
            let filename = format!("reference_{index}.fa.{extension}");
            let source_path = repo_root.join(&filename);
            fs::write(&source_path, index_contents).expect("should write raw index file");

            let addition = FileAddition::prepare(
                context.workspace(),
                source_path.to_str().expect("should encode index path"),
                FileTypes::Fasta,
                None,
            )
            .expect("should retain index bytes without BGZF encoding");
            let archived_path = asset_dir.join(
                addition
                    .hashed_filename()
                    .expect("should derive retained index filename"),
            );
            let source_checksum = calculate_file_checksum(&source_path).unwrap();
            let archived_checksum = calculate_file_checksum(&archived_path).unwrap();
            let storage_path = OperationFile::storage_file_path(
                context.workspace(),
                source_path.to_str().expect("should encode index path"),
                addition.checksum.as_ref(),
            )
            .expect("should preserve the index sidecar path");

            assert_eq!(addition.materialized_checksum, None);
            assert_eq!(addition.checksum.as_ref(), Some(&source_checksum));
            assert_eq!(archived_checksum, source_checksum);
            assert_eq!(fs::read(archived_path).unwrap(), index_contents);
            assert!(addition.asset_uri.ends_with(&format!(".fa.{extension}")));
            assert_eq!(storage_path, filename);
        }
    }

    #[test]
    fn test_bam_bgzf_asset_is_retained_byte_identically() {
        let context = setup_gen();
        let repo_root = context.workspace().repo_root().unwrap();
        let source_path = repo_root.join("minimal.bam");

        let mut bam_contents = b"BAM\x01".to_vec();
        bam_contents.extend_from_slice(&0_i32.to_le_bytes());
        bam_contents.extend_from_slice(&0_i32.to_le_bytes());

        let mut bgzf_writer = noodles::bgzf::io::writer::Builder::default()
            .set_compression_level(noodles::bgzf::io::writer::CompressionLevel::NONE)
            .build_from_writer(Vec::new());
        bgzf_writer
            .write_all(&bam_contents)
            .expect("should write minimal BAM bytes");
        let bam_bgzf_contents = bgzf_writer
            .finish()
            .expect("should finish BGZF-compressed BAM bytes");
        fs::write(&source_path, &bam_bgzf_contents).expect("should write BGZF BAM asset");

        let addition = FileAddition::prepare(
            context.workspace(),
            source_path.to_str().expect("should encode BAM path"),
            FileTypes::None,
            None,
        )
        .expect("should retain BGZF-compressed BAM bytes");
        let checksum = addition
            .checksum
            .as_ref()
            .expect("should checksum the retained BAM asset");
        let archived_path = context
            .workspace()
            .asset_dir()
            .unwrap()
            .join(addition.hashed_filename().unwrap());
        let storage_path = OperationFile::storage_file_path(
            context.workspace(),
            source_path.to_str().expect("should encode BAM path"),
            Some(checksum),
        )
        .expect("should preserve the BAM logical path");

        assert_eq!(addition.materialized_checksum, None);
        assert_eq!(calculate_file_checksum(&source_path).unwrap(), *checksum);
        assert_eq!(calculate_file_checksum(&archived_path).unwrap(), *checksum);
        assert_eq!(fs::read(archived_path).unwrap(), bam_bgzf_contents);
        assert_eq!(storage_path, "minimal.bam");

        let mut decoded = noodles::bgzf::io::Reader::new(Cursor::new(bam_bgzf_contents));
        let mut decoded_contents = Vec::new();
        std::io::Read::read_to_end(&mut decoded, &mut decoded_contents)
            .expect("should decode the retained BAM bytes");
        assert_eq!(decoded_contents, bam_contents);
    }

    #[test]
    fn test_existing_gzip_generic_file_is_normalized_as_bgzf() {
        let context = setup_gen();
        let repo_root = context.workspace().repo_root().unwrap();
        let asset_dir = context.workspace().asset_dir().unwrap();
        let source_path = repo_root.join("opaque.bin.gz");
        let decoded_source_contents = b"\x00\xffgeneric gzip asset\x80";
        let mut gzip_encoder =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip_encoder
            .write_all(decoded_source_contents)
            .expect("should write gzip asset content");
        let gzip_contents = gzip_encoder
            .finish()
            .expect("should finish gzip asset content");
        fs::write(&source_path, &gzip_contents).expect("should write compressed generic bytes");

        let source_checksum = calculate_file_checksum(&source_path).unwrap();
        let addition = FileAddition::prepare(
            context.workspace(),
            source_path
                .to_str()
                .expect("should encode compressed generic path"),
            FileTypes::None,
            Some(source_checksum),
        )
        .expect("should normalize ordinary gzip generic asset as BGZF");
        let archive_checksum = addition.checksum.expect("should checksum BGZF archive");
        let archived_path = asset_dir.join(
            addition
                .hashed_filename()
                .expect("should derive compressed generic filename"),
        );
        let mut decoded = noodles::bgzf::io::Reader::new(
            fs::File::open(&archived_path).expect("should open normalized generic archive"),
        );
        let mut decoded_contents = Vec::new();
        std::io::Read::read_to_end(&mut decoded, &mut decoded_contents)
            .expect("should decode normalized generic archive");

        assert_eq!(addition.materialized_checksum, None);
        assert_eq!(
            calculate_file_checksum(archived_path).unwrap(),
            archive_checksum
        );
        assert_eq!(decoded_contents, decoded_source_contents);
        assert_eq!(fs::read(source_path).unwrap(), gzip_contents);
        assert!(addition.asset_uri.ends_with(".none.bgz"));
    }

    #[test]
    fn test_file_addition_prepare_http_uri() {
        let context = setup_gen();
        let asset_uri = "https://example.com/assets/reference.fa";

        let addition =
            FileAddition::prepare(context.workspace(), asset_uri, FileTypes::Fasta, None)
                .expect("should prepare HTTP file addition");

        assert_eq!(addition.asset_uri, asset_uri);
        assert_eq!(addition.file_path(), asset_uri);
        assert_eq!(addition.checksum, None);
        assert!(
            fs::read_dir(context.workspace().asset_dir().unwrap())
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[test]
    fn test_file_addition_prepare_remote_uri() {
        let context = setup_gen();
        let asset_uri = "s3://bucket/reference.fa";
        let checksum = Sha256Hash::convert_str("remote S3 contents");

        let addition = FileAddition::prepare(
            context.workspace(),
            asset_uri,
            FileTypes::Fasta,
            Some(checksum),
        )
        .expect("should prepare remote file addition");

        assert_eq!(addition.asset_uri, asset_uri);
        assert_eq!(addition.file_path(), asset_uri);
        assert_eq!(addition.checksum, Some(checksum));
    }

    #[test]
    fn test_file_addition_rejects_incorrect_local_checksum_override() {
        let context = setup_gen();
        let path = context.workspace().repo_root().unwrap().join("asset.fa");
        fs::write(&path, "actual contents").expect("should write local asset");
        let file_path = path.to_str().expect("should encode local asset path");

        let error = FileAddition::prepare(
            context.workspace(),
            file_path,
            FileTypes::Fasta,
            Some(Sha256Hash::convert_str("different contents")),
        )
        .expect_err("should reject incorrect checksum override");

        assert!(
            matches!(error, FileAdditionError::ChecksumError(_)),
            "should report a checksum error: {error}"
        );
        assert!(
            error.to_string().contains(file_path),
            "checksum error should include the source path: {error}"
        );
        assert_eq!(
            fs::read_dir(context.workspace().asset_dir().unwrap())
                .expect("should read asset directory")
                .count(),
            0
        );
    }

    #[test]
    fn test_add_files_operation_does_not_read_remote_asset() {
        let context = setup_gen();
        let asset_uri = "http://127.0.0.1:1/asset.fa".to_string();
        let operation_file = OperationFile::new(&asset_uri);

        let _operation_summary = add_files_operation(
            &context,
            from_ref(&operation_file),
            Some("track remote reference"),
        )
        .expect("should track remote asset");

        let asset_refs =
            AssetRef::all(context.graph().conn()).expect("should load asset references");
        assert_eq!(asset_refs.len(), 1);
        assert_eq!(asset_refs[0].uri, asset_uri);
        assert_eq!(asset_refs[0].checksum, None);
    }

    #[test]
    fn test_add_files_operation_passes_remote_checksum_override() {
        let context = setup_gen();
        let asset_uri = "http://127.0.0.1:1/asset.fa";
        let checksum = Sha256Hash::convert_str("known remote contents");
        let operation_file = OperationFile::new(asset_uri).set_checksum_override(checksum);

        let _operation_summary = add_files_operation(
            &context,
            from_ref(&operation_file),
            Some("track checksummed remote reference"),
        )
        .expect("should track remote asset without reading it");

        let asset_refs =
            AssetRef::all(context.graph().conn()).expect("should load asset references");
        assert_eq!(asset_refs.len(), 1);
        assert_eq!(asset_refs[0].uri, asset_uri);
        assert_eq!(asset_refs[0].checksum, Some(checksum));
    }

    #[test]
    fn test_add_files_operation_stores_shared_unmodified_asset_once_across_operations() {
        let context = setup_gen();
        let graph_conn = context.graph().conn();
        let workspace = context.workspace();

        let repo_root = workspace.repo_root().unwrap();
        fs::write(repo_root.join("shared.txt"), "shared contents").unwrap();
        fs::write(repo_root.join("unique.txt"), "unique contents").unwrap();

        let first_summary =
            add_files_operation(&context, &[OperationFile::new("shared.txt")], Some("first"))
                .unwrap();
        DoltHistoryStore::new_with_config(graph_conn, context.config().conn())
            .commit_all(&first_summary.summary)
            .expect("should commit first file operation");
        let second_summary = add_files_operation(
            &context,
            &[
                OperationFile::new("shared.txt"),
                OperationFile::new("unique.txt"),
            ],
            Some("second"),
        )
        .unwrap();
        DoltHistoryStore::new_with_config(graph_conn, context.config().conn())
            .commit_all(&second_summary.summary)
            .expect("should commit second file operation");

        let mut operation_logs = OperationLog::all(graph_conn).expect("should load operation logs");
        operation_logs.sort_by_key(|operation_log| operation_log.created_on);
        let mut first_assets = OperationAsset::by_log_id(graph_conn, &operation_logs[0].id);
        first_assets.sort_by_key(|asset| asset.asset_ref_id);
        let mut second_assets = OperationAsset::by_log_id(graph_conn, &operation_logs[1].id);
        second_assets.sort_by_key(|asset| asset.asset_ref_id);

        assert_eq!(operation_logs[0].command, "first");
        assert_eq!(operation_logs[1].command, "second");
        assert_eq!(first_assets.len(), 1);
        assert_eq!(second_assets.len(), 2);
        assert!(
            second_assets
                .iter()
                .any(|asset| asset.asset_ref_id == first_assets[0].asset_ref_id)
        );

        let shared_asset = AssetRef::select(graph_conn)
            .get_by_id(first_assets[0].asset_ref_id)
            .expect("should query shared asset ref")
            .expect("should load shared asset ref");
        let unique_asset = second_assets
            .iter()
            .find(|asset| asset.asset_ref_id != first_assets[0].asset_ref_id)
            .and_then(|asset| {
                AssetRef::select(graph_conn)
                    .get_by_id(asset.asset_ref_id)
                    .expect("should query unique asset ref")
            })
            .expect("should load unique asset ref");

        let assets_dir = workspace.asset_dir().unwrap();
        let asset_names = fs::read_dir(&assets_dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();

        assert_eq!(asset_names.len(), 2);
        let shared_asset_name = <dyn AssetUri>::from_uri(&shared_asset.uri)
            .hashed_filename(&shared_asset.checksum.unwrap());
        let unique_asset_name = <dyn AssetUri>::from_uri(&unique_asset.uri)
            .hashed_filename(&unique_asset.checksum.unwrap());
        assert!(asset_names.contains(&shared_asset_name));
        assert!(asset_names.contains(&unique_asset_name));
    }

    #[test]
    fn test_add_files_operation_tracks_distinct_filenames_for_same_asset()
    -> Result<(), Box<dyn std::error::Error>> {
        let context = setup_gen();
        let graph_conn = context.graph().conn();

        let outside_dir = tempfile::tempdir()?;
        let alpha_path = outside_dir.path().join("alpha.fa");
        let beta_path = outside_dir.path().join("beta.fa");
        fs::write(&alpha_path, "shared contents")?;
        fs::write(&beta_path, "shared contents")?;

        add_files_operation(
            &context,
            &[
                OperationFile::new(alpha_path.to_string_lossy()),
                OperationFile::new(beta_path.to_string_lossy()),
            ],
            Some("same asset, different filenames"),
        )?;

        let mut asset_refs = AssetRef::all(graph_conn).expect("should load asset references");
        asset_refs.sort_by(|left, right| left.name.cmp(&right.name));

        assert_eq!(
            asset_refs
                .iter()
                .map(|asset| asset.name.clone().unwrap_or_default())
                .collect::<Vec<_>>(),
            vec!["alpha.fa".to_string(), "beta.fa".to_string()],
        );
        assert_ne!(asset_refs[0].id, asset_refs[1].id);
        assert_eq!(asset_refs[0].checksum, asset_refs[1].checksum);
        Ok(())
    }

    #[test]
    fn test_add_files_operation_tracks_graph_asset_refs() {
        let context = setup_gen();
        let graph_conn = context.graph().conn();

        let repo_root = context.workspace().repo_root().unwrap();
        fs::write(repo_root.join("alpha.fa"), "AAAA").unwrap();
        fs::write(repo_root.join("beta.fa"), "BBBB").unwrap();

        let _operation_summary = add_files_operation(
            &context,
            &[
                OperationFile::new("alpha.fa"),
                OperationFile::new("beta.fa"),
            ],
            Some("import references"),
        )
        .unwrap();

        let mut asset_refs = AssetRef::all(graph_conn).expect("should load asset references");
        asset_refs.sort_by(|left, right| left.logical_path.cmp(&right.logical_path));
        let mut operation_logs = OperationLog::all(graph_conn).expect("should load operation logs");
        operation_logs.sort_by_key(|operation_log| operation_log.created_on);

        assert_eq!(asset_refs.len(), 2);
        assert_eq!(asset_refs[0].logical_path.as_deref(), Some("alpha.fa"));
        assert_eq!(asset_refs[0].name.as_deref(), Some("alpha.fa"));
        assert_eq!(asset_refs[0].role, AssetRole::Input);
        assert_eq!(asset_refs[1].logical_path.as_deref(), Some("beta.fa"));
        assert_eq!(asset_refs[1].name.as_deref(), Some("beta.fa"));
        assert_eq!(asset_refs[1].role, AssetRole::Input);
        assert_eq!(operation_logs.len(), 1);
        assert_eq!(operation_logs[0].operation_kind, OperationKind::AddFile);
        assert_eq!(operation_logs[0].command, "import references");
        let mut operation_assets = OperationAsset::by_log_id(graph_conn, &operation_logs[0].id);
        operation_assets.sort_by(|left, right| {
            left.role
                .as_str()
                .cmp(right.role.as_str())
                .then_with(|| left.asset_ref_id.cmp(&right.asset_ref_id))
        });
        assert_eq!(operation_assets.len(), 2);
        assert!(
            operation_assets
                .iter()
                .all(|asset| asset.role == AssetRole::Input)
        );
    }

    #[test]
    fn test_add_files_operation_returns_summary_for_caller_commit() {
        let context = setup_gen();
        let graph_conn = context.graph().conn();
        let history_store = DoltHistoryStore::new(graph_conn);
        let head_before = history_store.current_head().unwrap();
        let repo_root = context.workspace().repo_root().unwrap();
        fs::write(repo_root.join("trial.fa"), ">trial\nACGT\n").unwrap();

        let operation_summary = add_files_operation(
            &context,
            &[OperationFile::new("trial.fa")],
            Some("stage trial file"),
        )
        .expect("should record asset refs without advancing history");
        let asset_refs = operation_summary
            .prepared_asset_refs
            .as_ref()
            .expect("should return the prepared asset refs");

        assert_eq!(operation_summary.summary, "stage trial file");
        assert_eq!(
            operation_summary.operation_info.description,
            OperationKind::AddFile.as_str()
        );
        assert_eq!(asset_refs.len(), 1);
        assert_eq!(asset_refs[0].name.as_deref(), Some("trial.fa"));
        assert_eq!(
            AssetRef::all(graph_conn).unwrap().len(),
            1,
            "asset metadata should be visible in the working set"
        );
        assert_eq!(
            OperationLog::all(graph_conn).unwrap().len(),
            1,
            "semantic operation metadata should be visible in the working set"
        );
        assert_eq!(
            history_store.current_head().unwrap(),
            head_before,
            "recording asset refs should not advance Dolt history"
        );
        let committed = history_store
            .commit_all(&operation_summary.summary)
            .expect("should let the caller commit the prepared summary");
        assert_eq!(history_store.current_head().unwrap(), Some(committed));
    }

    #[test]
    fn test_add_files_operation_rejects_duplicate_with_prior_working_changes() {
        let context = setup_gen();
        let graph_conn = context.graph().conn();
        let repo_root = context.workspace().repo_root().unwrap();
        fs::write(repo_root.join("trial.txt"), "same contents").unwrap();
        let first_summary = add_files_operation(
            &context,
            &[OperationFile::new("trial.txt")],
            Some("add trial file"),
        )
        .expect("should record initial file operation");
        let first_commit = DoltHistoryStore::new_with_config(graph_conn, context.config().conn())
            .commit_all(&first_summary.summary)
            .expect("should commit initial file operation");
        Collection::create(graph_conn, "earlier-trial-edit")
            .expect("should create an unrelated pending edit");

        let error = add_files_operation(
            &context,
            &[OperationFile::new("trial.txt")],
            Some("duplicate file operation"),
        )
        .expect_err("should treat a duplicate file operation as a no-op when the branch is dirty");

        assert!(
            matches!(
                error,
                AddFilesOperationError::OperationError(OperationError::NoChanges)
            ),
            "duplicate file should return NoChanges, got {error}"
        );
        assert_eq!(
            DoltHistoryStore::new(graph_conn).current_head().unwrap(),
            Some(first_commit),
            "rejecting the duplicate should not advance history"
        );
        assert_eq!(
            OperationLog::all(graph_conn).unwrap().len(),
            1,
            "rejecting the duplicate should not add an operation log"
        );
        assert!(
            Collection::all(graph_conn)
                .unwrap()
                .iter()
                .any(|collection| collection.name == "earlier-trial-edit"),
            "rejecting the duplicate should preserve earlier pending graph changes"
        );
    }

    #[test]
    fn test_add_files_operation_records_history_without_config_db_rows() {
        let context = setup_gen();
        let graph_conn = context.graph().conn();
        let config_conn = context.config().conn();
        let history_store = DoltHistoryStore::new(graph_conn);
        let head_before = history_store.current_head().unwrap();

        let repo_root = context.workspace().repo_root().unwrap();
        fs::write(repo_root.join("alpha.fa"), "AAAA").unwrap();

        let operation_summary = add_files_operation(
            &context,
            &[OperationFile::new("alpha.fa")],
            Some("import reference"),
        )
        .unwrap();

        assert_eq!(
            history_store.current_head().unwrap(),
            head_before,
            "recording the file should not advance Dolt history before the caller commits"
        );
        let operation_hash = history_store
            .commit_all(&operation_summary.summary)
            .expect("should commit the prepared add-file summary");
        assert_eq!(
            history_store.current_head().unwrap(),
            Some(operation_hash),
            "add-file should commit through Dolt history"
        );
        let operation_count: i64 = config_conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'operations'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(operation_count, 0);
    }
}

//! Dolt-backed history access for Gen's graph database.
//!
//! Gen stores its biological graph tables in a DoltLite-backed `GraphConnection`, so commits,
//! branches, status, merges, and remotes are database operations rather than a separate metadata
//! store. This module is the central adapter between the rest of the codebase and Dolt's SQL
//! functions and system tables. It exposes the raw Dolt row shapes needed by branch and remote
//! workflows and implements the backend-neutral [`HistoryStore`] interface used by CLI commands,
//! diff construction, patch handling, imports, and updates.
//!
//! # Why operations have two call styles
//!
//! The public free functions are connection-oriented building blocks. Code that already has a
//! `GraphConnection`—especially model/database setup and remote-transfer code—can call a specific
//! Dolt operation directly, including operations that do not belong in the common [`HistoryStore`]
//! interface.
//!
//! [`DoltHistoryStore`] is the bound form. It borrows the graph connection, optionally borrows Gen's
//! config database for commit-author defaults, and implements [`HistoryStore`] so higher-level code
//! can work through one cohesive history API. Where both forms expose the same operation, the bound
//! method delegates to the free function; the two forms are entry points for different callers, not
//! separate implementations of Dolt behavior.

use std::{collections::HashMap, rc::Rc};

use gen_core::{BranchName, CommitRef, DoltHashId};
use rusqlite::{
    OptionalExtension, Result as SqlResult, params,
    types::{Type, Value},
};

use crate::{
    db::{ConfigConnection, GraphConnection},
    history::{
        HistoryConflict, HistoryEntry, HistoryError, HistoryResult, HistoryStatus, HistoryStore,
    },
    operations::{DEFAULT_COMMITTER_EMAIL, Defaults, GEN_DEFAULT_COMMITTER_NAME},
};

/// Raw commit metadata read from `dolt_log` before conversion to [`HistoryEntry`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DoltLogEntry {
    pub commit_hash: DoltHashId,
    pub parent_hash: Option<DoltHashId>,
    pub committer: String,
    pub email: String,
    pub date: String,
    pub message: String,
}

/// Raw table status returned to connection-oriented callers and converted to [`HistoryStatus`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DoltStatusRow {
    pub table_name: String,
    pub staged: bool,
    pub status: String,
}

/// Branch metadata used by branch selection, checkout, and remote-tracking workflows.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DoltBranchRow {
    pub name: String,
    pub hash: DoltHashId,
    pub latest_committer: String,
    pub latest_committer_email: String,
    pub latest_commit_date: String,
    pub latest_commit_message: String,
    pub remote: String,
    pub branch: String,
    pub dirty: bool,
}

const DOLT_BRANCH_ROW_SELECT: &str = "SELECT name, hash, \
         CASE WHEN hash = '0000000000000000000000000000000000000000' \
              THEN '' ELSE latest_committer END, \
         CASE WHEN hash = '0000000000000000000000000000000000000000' \
              THEN '' ELSE latest_committer_email END, \
         CASE WHEN hash = '0000000000000000000000000000000000000000' \
              THEN '' ELSE latest_commit_date END, \
         CASE WHEN hash = '0000000000000000000000000000000000000000' \
              THEN '' ELSE latest_commit_message END, \
         remote, branch, dirty \
         FROM dolt_branches";

fn read_branch_row(row: &rusqlite::Row<'_>) -> SqlResult<DoltBranchRow> {
    Ok(DoltBranchRow {
        name: row.get(0)?,
        hash: row.get(1)?,
        latest_committer: row.get(2)?,
        latest_committer_email: row.get(3)?,
        latest_commit_date: row.get(4)?,
        latest_commit_message: row.get(5)?,
        remote: row.get(6)?,
        branch: row.get(7)?,
        dirty: row.get(8)?,
    })
}

/// Remote configuration read from `dolt_remotes` for remote-transfer workflows.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DoltRemoteRow {
    pub name: String,
    pub url: String,
    pub fetch_specs: String,
    pub params: String,
}

/// Executes a Dolt SQL function whose scalar result only signals whether the command succeeded.
fn run_history_statement(
    conn: &GraphConnection,
    query: &str,
    params: &[&dyn rusqlite::ToSql],
) -> SqlResult<()> {
    conn.query_row(query, params, |row| row.get_ref(0).map(|_| ()))?;
    Ok(())
}

/// A borrowed, backend-neutral history facade over a Dolt-backed graph connection.
///
/// The optional config connection is used only when an operation needs Gen-level defaults, such as
/// choosing the commit author. Callers that only need graph history can construct the store without
/// it.
pub struct DoltHistoryStore<'connection> {
    graph: &'connection GraphConnection,
    config: Option<&'connection ConfigConnection>,
}

impl<'connection> DoltHistoryStore<'connection> {
    /// Binds history operations to a graph connection without Gen configuration defaults.
    pub fn new(graph: &'connection GraphConnection) -> Self {
        Self {
            graph,
            config: None,
        }
    }

    /// Binds history operations to both the graph and Gen config connections.
    ///
    /// Use this form for commits that should inherit the configured default committer identity.
    pub fn new_with_config(
        graph: &'connection GraphConnection,
        config: &'connection ConfigConnection,
    ) -> Self {
        Self {
            graph,
            config: Some(config),
        }
    }
}

// These connection-oriented functions are also used by `DoltHistoryStore` below. Keeping the SQL
// operations here lets direct database callers and `HistoryStore` callers share the same behavior.
pub fn commit_author_name(conn: &GraphConnection) -> SqlResult<Option<String>> {
    conn.query_row("SELECT dolt_config('user.name')", [], |row| row.get(0))
}

pub fn commit_author_email(conn: &GraphConnection) -> SqlResult<Option<String>> {
    conn.query_row("SELECT dolt_config('user.email')", [], |row| row.get(0))
}

pub fn set_commit_author_name(conn: &GraphConnection, name: &str) -> SqlResult<()> {
    conn.query_row("SELECT dolt_config('user.name', ?1)", [name], |row| {
        row.get::<_, i64>(0)
    })?;
    Ok(())
}

pub fn set_commit_author_email(conn: &GraphConnection, email: &str) -> SqlResult<()> {
    conn.query_row("SELECT dolt_config('user.email', ?1)", [email], |row| {
        row.get::<_, i64>(0)
    })?;
    Ok(())
}

fn default_committer_name(config_conn: Option<&ConfigConnection>) -> String {
    config_conn
        .map(Defaults::get_default_committer_name)
        .unwrap_or_else(|| GEN_DEFAULT_COMMITTER_NAME.to_string())
}

fn default_committer_email(config_conn: Option<&ConfigConnection>) -> String {
    config_conn
        .map(Defaults::get_default_committer_email)
        .unwrap_or_else(|| DEFAULT_COMMITTER_EMAIL.to_string())
}

fn should_set_committer_name(name: Option<&str>, email: Option<&str>) -> bool {
    name.is_none()
        || name == Some("")
        || name == Some(GEN_DEFAULT_COMMITTER_NAME)
        || email.is_none()
        || email == Some("")
}

fn should_set_committer_email(email: Option<&str>) -> bool {
    email.is_none() || email == Some("")
}

pub fn set_default_commit_author(
    conn: &GraphConnection,
    config_conn: Option<&ConfigConnection>,
) -> SqlResult<()> {
    let committer_name = commit_author_name(conn)?;
    let committer_email = commit_author_email(conn)?;
    if should_set_committer_name(committer_name.as_deref(), committer_email.as_deref()) {
        set_commit_author_name(conn, &default_committer_name(config_conn))?;
    }
    if should_set_committer_email(committer_email.as_deref()) {
        set_commit_author_email(conn, &default_committer_email(config_conn))?;
    }
    Ok(())
}

#[cfg_attr(feature = "profiling", tracing::instrument(skip(conn, message)))]
pub fn commit_all(conn: &GraphConnection, message: &str) -> SqlResult<DoltHashId> {
    commit_all_with_config(conn, None, message)
}

#[cfg_attr(
    feature = "profiling",
    tracing::instrument(skip(conn, config_conn, message))
)]
pub fn commit_all_with_config(
    conn: &GraphConnection,
    config_conn: Option<&ConfigConnection>,
    message: &str,
) -> SqlResult<DoltHashId> {
    set_default_commit_author(conn, config_conn)?;
    commit_staged_all(conn, message)
}

#[cfg_attr(feature = "profiling", tracing::instrument(skip(conn, message)))]
pub fn commit_staged_all(conn: &GraphConnection, message: &str) -> SqlResult<DoltHashId> {
    conn.query_row("SELECT dolt_commit('-A', '-m', ?1)", [message], |row| {
        row.get(0)
    })
}

pub fn active_branch(conn: &GraphConnection) -> SqlResult<String> {
    conn.query_row("SELECT active_branch()", [], |row| row.get(0))
}

pub fn log_entries(conn: &GraphConnection) -> SqlResult<Vec<DoltLogEntry>> {
    let mut statement = conn.prepare(
        "SELECT commits.commit_hash, ancestors.parent_hash, commits.committer, \
                commits.email, commits.date, commits.message \
         FROM dolt_log AS commits \
         LEFT JOIN dolt_commit_ancestors AS ancestors \
           ON ancestors.commit_hash = commits.commit_hash AND ancestors.parent_index = 0",
    )?;
    let rows = statement.query_map([], |row| {
        Ok(DoltLogEntry {
            commit_hash: row.get(0)?,
            parent_hash: row.get(1)?,
            committer: row.get(2)?,
            email: row.get(3)?,
            date: row.get(4)?,
            message: row.get(5)?,
        })
    })?;
    rows.collect()
}

/// Loads metadata for existing commit hashes in the requested order.
///
/// Dolt omits hashes that do not identify commits. Callers can compare the returned hashes with
/// their request to report the missing commit while still allowing commits from unrelated branches.
///
/// # Arguments
///
/// * `conn` - The graph database containing the Dolt repository.
/// * `commit_hashes` - The commit hashes whose metadata should be loaded.
///
/// # Errors
///
/// Returns an error if Dolt commit metadata cannot be queried.
pub fn log_entries_for_hashes(
    conn: &GraphConnection,
    commit_hashes: &[DoltHashId],
) -> SqlResult<Vec<DoltLogEntry>> {
    if commit_hashes.is_empty() {
        return Ok(Vec::new());
    }
    let commit_hashes = Rc::new(
        commit_hashes
            .iter()
            .map(|commit_hash| Value::Text(commit_hash.to_string()))
            .collect::<Vec<_>>(),
    );
    // A plain dolt_log hash filter only sees commits reachable from the active checkout.
    // Ancestors omits missing hashes and supplies each existing commit as an explicit log
    // revision, so this batch also includes commits from other branches and root commits.
    let mut statement = conn.prepare(
        "WITH requested AS ( \
             SELECT rowid AS position, value AS commit_hash FROM rarray(?1) \
         ) \
         SELECT commits.commit_hash, ancestors.parent_hash, commits.committer, \
                commits.email, commits.date, commits.message \
         FROM requested \
         JOIN dolt_commit_ancestors AS ancestors \
           ON ancestors.commit_hash = requested.commit_hash AND ancestors.parent_index = 0 \
         JOIN dolt_log(ancestors.commit_hash) AS commits \
           ON commits.commit_hash = requested.commit_hash \
         ORDER BY requested.position",
    )?;
    let rows = statement.query_map([commit_hashes], |row| {
        Ok(DoltLogEntry {
            commit_hash: row.get(0)?,
            parent_hash: row.get(1)?,
            committer: row.get(2)?,
            email: row.get(3)?,
            date: row.get(4)?,
            message: row.get(5)?,
        })
    })?;
    rows.collect()
}

/// Loads the commit log selected by a Dolt revision or revision range.
///
/// # Arguments
///
/// * `conn` - The graph database containing the Dolt repository.
/// * `revision` - A Dolt ref or range such as `feature`, `main..feature`, or `main...feature`.
///
/// # Errors
///
/// Returns an error if Dolt cannot resolve or query the revision.
pub fn log_entries_for_revision(
    conn: &GraphConnection,
    revision: &str,
) -> SqlResult<Vec<DoltLogEntry>> {
    let mut statement = conn.prepare(
        "SELECT commits.commit_hash, first_parents.parent_hash, commits.committer, \
                commits.email, commits.date, commits.message \
         FROM dolt_log(?1) AS commits \
         LEFT JOIN dolt_commit_ancestors AS first_parents \
           ON first_parents.commit_hash = commits.commit_hash \
          AND first_parents.parent_index = 0",
    )?;
    let rows = statement.query_map([revision], |row| {
        Ok(DoltLogEntry {
            commit_hash: row.get(0)?,
            parent_hash: row.get(1)?,
            committer: row.get(2)?,
            email: row.get(3)?,
            date: row.get(4)?,
            message: row.get(5)?,
        })
    })?;
    rows.collect()
}

#[cfg_attr(feature = "profiling", tracing::instrument(skip(conn, head_hash)))]
fn head_log_entries(
    conn: &GraphConnection,
    head_hash: &DoltHashId,
    limit: Option<usize>,
) -> SqlResult<Vec<DoltLogEntry>> {
    let commit_hashes: Vec<DoltHashId> = match limit {
        Some(limit) => {
            let max_depth = i64::try_from(limit).map_err(|_| {
                rusqlite::Error::ToSqlConversionFailure(
                    format!("history limit {limit} exceeds i64").into(),
                )
            })?;
            let mut statement = conn.prepare(
                "WITH RECURSIVE ancestry(commit_hash, depth) AS ( \
                     SELECT ?1, 0 \
                     UNION ALL \
                     SELECT ancestors.parent_hash, ancestry.depth + 1 \
                     FROM ancestry \
                     JOIN dolt_commit_ancestors AS ancestors ON ancestors.commit_hash = ancestry.commit_hash \
                     WHERE ancestors.parent_hash IS NOT NULL AND ancestry.depth + 1 < ?2 \
                 ) \
                 SELECT commit_hash \
                 FROM ancestry \
                 GROUP BY commit_hash \
                 ORDER BY MIN(depth) \
                 LIMIT ?2",
            )?;
            let rows = statement.query_map(params![head_hash, max_depth], |row| row.get(0))?;
            rows.collect::<SqlResult<Vec<_>>>()
        }
        None => {
            let mut statement = conn.prepare(
                "WITH RECURSIVE ancestry(commit_hash, depth) AS ( \
                     SELECT ?1, 0 \
                     UNION ALL \
                     SELECT ancestors.parent_hash, ancestry.depth + 1 \
                     FROM ancestry \
                     JOIN dolt_commit_ancestors AS ancestors ON ancestors.commit_hash = ancestry.commit_hash \
                     WHERE ancestors.parent_hash IS NOT NULL \
                 ) \
                 SELECT commit_hash \
                 FROM ancestry \
                 GROUP BY commit_hash \
                 ORDER BY MIN(depth)",
            )?;
            let rows = statement.query_map([head_hash], |row| row.get(0))?;
            rows.collect::<SqlResult<Vec<_>>>()
        }
    }?;

    log_entries_for_hashes(conn, &commit_hashes)
}

#[cfg_attr(feature = "profiling", tracing::instrument(skip(conn, head_hash)))]
fn nth_ancestor_hash(
    conn: &GraphConnection,
    head_hash: &DoltHashId,
    offset: usize,
) -> SqlResult<Option<DoltHashId>> {
    let offset = i64::try_from(offset).map_err(|_| {
        rusqlite::Error::ToSqlConversionFailure(
            format!("ancestor offset {offset} exceeds i64").into(),
        )
    })?;
    conn.query_row(
        "WITH RECURSIVE ancestry(commit_hash, depth) AS ( \
             SELECT ?1, 0 \
             UNION ALL \
             SELECT ancestors.parent_hash, ancestry.depth + 1 \
             FROM ancestry \
             JOIN dolt_commit_ancestors AS ancestors ON ancestors.commit_hash = ancestry.commit_hash \
             WHERE ancestors.parent_hash IS NOT NULL \
               AND ancestors.parent_index = 0 \
               AND ancestry.depth < ?2 \
         ) \
         SELECT commit_hash \
         FROM ancestry \
         WHERE depth = ?2 \
         LIMIT 1",
        params![head_hash, offset],
        |row| row.get(0),
    )
    .optional()
}

#[cfg_attr(feature = "profiling", tracing::instrument(skip(conn)))]
pub fn status_rows(conn: &GraphConnection) -> SqlResult<Vec<DoltStatusRow>> {
    let mut statement = conn.prepare(
        "SELECT table_name, staged, status FROM dolt_status ORDER BY table_name, staged DESC",
    )?;
    let rows = statement.query_map([], |row| {
        Ok(DoltStatusRow {
            table_name: row.get(0)?,
            staged: row.get(1)?,
            status: row.get(2)?,
        })
    })?;
    rows.collect()
}

pub fn create_branch(conn: &GraphConnection, branch_name: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_branch(?1)", &[&branch_name])
}

pub fn checkout(conn: &GraphConnection, target: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_checkout(?1)", &[&target])
}

pub fn connect_branch(conn: &GraphConnection, branch_name: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_connect_branch(?1)", &[&branch_name])
}

fn resolve_created_on_conflicts(
    conn: &GraphConnection,
    conflicts: &[HistoryConflict],
) -> SqlResult<()> {
    // This handles known conflict cases automatically. The cases are:
    // Created_on dates between otherwise identical objects can differ. Automatically use the target branch created_on date for a conflict
    for conflict in conflicts {
        if conflict.num_conflicts == 0 {
            continue;
        }

        let Some(query) = (match conflict.table_name.as_str() {
            "block_groups" => Some(
                "DELETE FROM dolt_conflicts_block_groups \
                 WHERE our_created_on IS NOT their_created_on \
                   AND our_id IS their_id \
                   AND our_collection_name IS their_collection_name \
                   AND our_sample_name IS their_sample_name \
                   AND our_name IS their_name \
                   AND our_parent_block_group_id IS their_parent_block_group_id \
                   AND our_is_default IS their_is_default",
            ),
            "paths" => Some(
                "DELETE FROM dolt_conflicts_paths \
                 WHERE our_created_on IS NOT their_created_on \
                   AND our_id IS their_id \
                   AND our_block_group_id IS their_block_group_id \
                   AND our_name IS their_name \
                   AND our_edge_ids IS their_edge_ids",
            ),
            "block_group_edges" => Some(
                "DELETE FROM dolt_conflicts_block_group_edges \
                 WHERE our_created_on IS NOT their_created_on \
                   AND our_id IS their_id \
                   AND our_block_group_id IS their_block_group_id \
                   AND our_edge_id IS their_edge_id \
                   AND our_chromosome_index IS their_chromosome_index \
                   AND our_phased IS their_phased",
            ),
            "gen_asset_refs" => Some(
                "DELETE FROM dolt_conflicts_gen_asset_refs \
                 WHERE our_created_on IS NOT their_created_on \
                   AND our_id IS their_id \
                   AND our_uri IS their_uri \
                   AND our_file_type IS their_file_type \
                   AND our_checksum IS their_checksum \
                   AND our_size IS their_size \
                   AND our_role IS their_role \
                   AND our_logical_path IS their_logical_path \
                   AND our_name IS their_name \
                   AND our_upstream_asset_ref_id IS their_upstream_asset_ref_id",
            ),
            "gen_operation_log" => Some(
                "DELETE FROM dolt_conflicts_gen_operation_log \
                 WHERE our_created_on IS NOT their_created_on \
                   AND our_id IS their_id \
                   AND our_operation_kind IS their_operation_kind \
                   AND our_command IS their_command",
            ),
            _ => None,
        }) else {
            continue;
        };
        conn.execute(query, [])?;
    }
    Ok(())
}

fn merge_commit(conn: &GraphConnection, message: &str) -> SqlResult<DoltHashId> {
    let result: Value = conn.query_row("SELECT dolt_commit('-A', '-m', ?1)", [message], |row| {
        row.get(0)
    })?;
    let Value::Text(result) = result else {
        return Err(rusqlite::Error::FromSqlConversionFailure(
            0,
            Type::Text,
            "dolt_commit returned a non-text result".into(),
        ));
    };
    DoltHashId::try_from(result.as_str())
        .map_err(|error| rusqlite::Error::FromSqlConversionFailure(0, Type::Text, Box::new(error)))
}

/// Merges a branch or commit reference into the active branch and returns the resulting hash.
///
/// The `dolt_merge('--no-commit', reference)` outcomes are:
///
/// | Result | Meaning |
/// | --- | --- |
/// | `Text("Already up to date")` | No-op; return the current HEAD. |
/// | `Text(commit hash)` | Fast-forward; return the resulting hash. |
/// | `Integer(0)` | Clean non-fast-forward working set; requires `dolt_commit`. |
/// | `SQLITE_ERROR` with data conflicts | Conflict rows materialized for selective resolution before commit. |
///
/// An active SQL transaction is required. Callers must invoke this operation inside
/// [`GraphConnection::with_transaction`] (or another explicit transaction) for the supported
/// workflow: the transaction both rolls back failed merges and keeps DoltLite conflict state
/// available while conflicts are inspected and resolved.
pub fn merge(conn: &GraphConnection, reference: &str) -> SqlResult<DoltHashId> {
    if conn.is_autocommit() {
        return Err(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_MISUSE),
            Some("merge requires an active transaction".to_string()),
        ));
    }

    let target_branch = active_branch(conn)?;
    let merge_message = format!("Merge branch '{reference}' into {target_branch}");

    let merge_result: Result<Value, rusqlite::Error> =
        conn.query_row("SELECT dolt_merge('--no-commit', ?1)", [reference], |row| {
            row.get(0)
        });

    let result = match merge_result {
        Ok(Value::Text(result)) if result == "Already up to date" => {
            return hash_of(conn, "HEAD");
        }
        Ok(Value::Text(result)) => match DoltHashId::try_from(result.as_str()) {
            Ok(commit_hash) => return Ok(commit_hash),
            Err(error) => {
                return Err(rusqlite::Error::FromSqlConversionFailure(
                    0,
                    Type::Text,
                    Box::new(error),
                ));
            }
        },
        Ok(Value::Integer(0)) => None,
        Ok(result) => {
            return Err(rusqlite::Error::FromSqlConversionFailure(
                0,
                Type::Text,
                format!("unexpected dolt_merge result: {result:?}").into(),
            ));
        }
        Err(error) => Some(error),
    };

    let conflicts = conflict_rows(conn)?;
    let had_data_conflicts = conflicts.iter().any(|conflict| conflict.num_conflicts > 0);
    resolve_created_on_conflicts(conn, &conflicts)?;

    if !had_data_conflicts && let Some(error) = result {
        return Err(error);
    }

    merge_commit(conn, &merge_message)
}

pub fn reset_hard(conn: &GraphConnection, target: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_reset('--hard', ?1)", &[&target])
}

pub fn add_remote(conn: &GraphConnection, remote_name: &str, remote_url: &str) -> SqlResult<()> {
    run_history_statement(
        conn,
        "SELECT dolt_remote('add', ?1, ?2)",
        &[&remote_name, &remote_url],
    )
}

pub fn remove_remote(conn: &GraphConnection, remote_name: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_remote('remove', ?1)", &[&remote_name])
}

/// This command is specific to the libdoltlite-sys library. It allows for an in-place update of remote urls
/// for baking in short lived credentials and allowing use with the standard dolt_push/pull/clone commands.
pub fn set_remote_url(
    conn: &GraphConnection,
    remote_name: &str,
    remote_url: &str,
) -> SqlResult<()> {
    run_history_statement(
        conn,
        "SELECT dolt_remote('set-url', ?1, ?2)",
        &[&remote_name, &remote_url],
    )
}

pub fn clone_remote(conn: &GraphConnection, remote_url: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_clone(?1)", &[&remote_url])
}

pub fn branch_rows(conn: &GraphConnection) -> SqlResult<Vec<DoltBranchRow>> {
    // DoltLite exposes an all-zero hash for an uninitialized branch, but its
    // latest_commit_* columns currently try to load that hash as a commit.
    // CASE is lazy in DoltLite and keeps those placeholder rows readable.
    let query = format!("{DOLT_BRANCH_ROW_SELECT} ORDER BY name");
    let mut statement = conn.prepare(&query)?;
    let rows = statement.query_map([], read_branch_row)?;
    rows.collect()
}

/// Reads metadata for an exact branch name, returning `None` when it is absent.
pub fn get_branch(conn: &GraphConnection, branch_name: &str) -> SqlResult<Option<DoltBranchRow>> {
    // Keep the same lazy guards and metadata projection as branch_rows while filtering in SQL.
    let query = format!("{DOLT_BRANCH_ROW_SELECT} WHERE name = ?1");
    conn.query_row(&query, [branch_name], read_branch_row)
        .optional()
}

/// Searches materialized branch names, ranking exact and prefix matches first.
pub fn search_branch_names(conn: &GraphConnection, search_term: &str) -> SqlResult<Vec<String>> {
    let zero_hash = "0000000000000000000000000000000000000000";
    let mut statement = conn.prepare(
        "SELECT name FROM dolt_branches \
         WHERE hash <> ?1 AND LOWER(name) LIKE '%' || LOWER(?2) || '%' \
         ORDER BY CASE \
           WHEN LOWER(name) = LOWER(?2) THEN 0 \
           WHEN LOWER(name) LIKE LOWER(?2) || '%' THEN 1 \
           ELSE 2 \
         END, LOWER(name), name",
    )?;
    let rows = statement.query_map([zero_hash, search_term], |row| row.get(0))?;
    rows.collect()
}

pub fn branch_exists(conn: &GraphConnection, branch_name: &str) -> SqlResult<bool> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM dolt_branches WHERE name = ?1)",
        [branch_name],
        |row| row.get(0),
    )
}

/// Checks whether each distinct requested branch name exists.
///
/// The returned map has one entry per distinct input name, including missing names with a `false`
/// value. Branch names use the same exact equality semantics as [`branch_exists`].
pub fn branches_exist(
    conn: &GraphConnection,
    branch_names: &[&str],
) -> SqlResult<HashMap<String, bool>> {
    if branch_names.is_empty() {
        return Ok(HashMap::new());
    }

    let branch_names = Rc::new(
        branch_names
            .iter()
            .map(|branch_name| Value::Text((*branch_name).to_owned()))
            .collect::<Vec<_>>(),
    );
    let mut statement = conn.prepare(
        "WITH requested AS ( \
             SELECT DISTINCT value AS branch_name FROM rarray(?1) \
         ) \
         SELECT requested.branch_name, branches.name IS NOT NULL \
         FROM requested \
         LEFT JOIN dolt_branches AS branches ON branches.name = requested.branch_name",
    )?;
    let rows = statement.query_map([branch_names], |row| Ok((row.get(0)?, row.get(1)?)))?;
    rows.collect()
}

pub fn branch_hash(conn: &GraphConnection, branch_name: &str) -> SqlResult<Option<DoltHashId>> {
    conn.query_row(
        "SELECT hash FROM dolt_branches WHERE name = ?1",
        [branch_name],
        |row| row.get(0),
    )
    .optional()
}

pub fn hash_of(conn: &GraphConnection, commit_ref: &str) -> SqlResult<DoltHashId> {
    conn.query_row("SELECT dolt_hashof(?1)", [commit_ref], |row| row.get(0))
}

pub fn commit_exists(conn: &GraphConnection, commit_hash: &DoltHashId) -> SqlResult<bool> {
    // Unlike dolt_log, ancestors resolves hashes independently of the active branch.
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM dolt_commit_ancestors WHERE commit_hash = ?1)",
        [commit_hash],
        |row| row.get(0),
    )
}

/// Returns every direct parent of a commit in Dolt's parent order.
pub fn commit_parents(
    conn: &GraphConnection,
    commit_hash: &DoltHashId,
) -> SqlResult<Vec<DoltHashId>> {
    let mut statement = conn.prepare(
        "SELECT parent_hash \
         FROM dolt_commit_ancestors \
         WHERE commit_hash = ?1 AND parent_hash IS NOT NULL \
         ORDER BY parent_index",
    )?;
    let rows = statement.query_map([commit_hash], |row| row.get(0))?;
    rows.collect()
}

/// Returns whether `ancestor_hash` is reachable from `descendant_hash`, including equality.
pub fn is_ancestor(
    conn: &GraphConnection,
    ancestor_hash: &DoltHashId,
    descendant_hash: &DoltHashId,
) -> SqlResult<bool> {
    conn.query_row(
        "WITH RECURSIVE ancestry(commit_hash) AS ( \
             SELECT ?2 \
             WHERE EXISTS( \
                 SELECT 1 FROM dolt_commit_ancestors WHERE commit_hash = ?2 \
             ) \
             UNION \
             SELECT parents.parent_hash \
             FROM ancestry \
             JOIN dolt_commit_ancestors AS parents \
               ON parents.commit_hash = ancestry.commit_hash \
             WHERE parents.parent_hash IS NOT NULL \
         ) \
         SELECT EXISTS( \
             SELECT 1 FROM ancestry WHERE commit_hash = ?1 \
         )",
        [ancestor_hash, descendant_hash],
        |row| row.get(0),
    )
}

/// Finds the closest first-parent commit shared with any verified history head.
///
/// This lets remote asset transfer resume from known-complete history after a branch rewrite. The
/// recursive set deduplicates overlapping histories before matching them against the destination.
pub fn latest_shared_first_parent_ancestor(
    conn: &GraphConnection,
    descendant_hash: &DoltHashId,
    verified_heads: &[DoltHashId],
) -> SqlResult<Option<DoltHashId>> {
    if verified_heads.is_empty() {
        return Ok(None);
    }
    let verified_heads = Rc::new(
        verified_heads
            .iter()
            .map(|commit_hash| Value::Text(commit_hash.to_string()))
            .collect::<Vec<_>>(),
    );
    conn.query_row(
        "WITH RECURSIVE \
         verified_heads(commit_hash) AS ( \
             SELECT value FROM rarray(?1) \
         ), \
         destination_history(commit_hash, depth) AS ( \
             SELECT ?2, 0 \
             UNION ALL \
             SELECT parents.parent_hash, destination_history.depth + 1 \
             FROM destination_history \
             JOIN dolt_commit_ancestors AS parents \
               ON parents.commit_hash = destination_history.commit_hash \
              AND parents.parent_index = 0 \
             WHERE parents.parent_hash IS NOT NULL \
         ), \
         verified_history(commit_hash) AS ( \
             SELECT commit_hash FROM verified_heads \
             UNION \
             SELECT parents.parent_hash \
             FROM verified_history \
             JOIN dolt_commit_ancestors AS parents \
               ON parents.commit_hash = verified_history.commit_hash \
              AND parents.parent_index = 0 \
             WHERE parents.parent_hash IS NOT NULL \
         ) \
         SELECT destination_history.commit_hash \
         FROM destination_history \
         JOIN verified_history USING (commit_hash) \
         ORDER BY destination_history.depth \
         LIMIT 1",
        params![verified_heads, descendant_hash],
        |row| row.get(0),
    )
    .optional()
}

pub fn merge_base(
    conn: &GraphConnection,
    source_ref: &str,
    target_ref: &str,
) -> SqlResult<DoltHashId> {
    conn.query_row(
        "SELECT dolt_merge_base(?1, ?2)",
        [source_ref, target_ref],
        |row| row.get(0),
    )
}

#[cfg_attr(feature = "profiling", tracing::instrument(skip(conn)))]
pub fn is_current_branch_dirty(conn: &GraphConnection) -> SqlResult<bool> {
    conn.query_row(
        "SELECT dirty FROM dolt_branches WHERE name = active_branch() LIMIT 1",
        [],
        |row| row.get::<_, bool>(0),
    )
}

pub fn delete_branch(conn: &GraphConnection, branch_name: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_branch('-d', ?1)", &[&branch_name])
}

pub fn delete_branch_force(conn: &GraphConnection, branch_name: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_branch('-D', ?1)", &[&branch_name])
}

pub fn cherry_pick(conn: &GraphConnection, commit_hash: &str) -> SqlResult<()> {
    run_history_statement(conn, "SELECT dolt_cherry_pick(?1)", &[&commit_hash])
}

pub fn push(conn: &GraphConnection, remote_name: &str, branch_name: &str) -> SqlResult<()> {
    run_history_statement(
        conn,
        "SELECT dolt_push(?1, ?2)",
        &[&remote_name, &branch_name],
    )
}

pub fn push_force(conn: &GraphConnection, remote_name: &str, branch_name: &str) -> SqlResult<()> {
    run_history_statement(
        conn,
        "SELECT dolt_push(?1, ?2, '--force')",
        &[&remote_name, &branch_name],
    )
}

pub fn pull(conn: &GraphConnection, remote_name: &str, branch_name: &str) -> SqlResult<()> {
    run_history_statement(
        conn,
        "SELECT dolt_pull(?1, ?2)",
        &[&remote_name, &branch_name],
    )
}

pub fn fetch(
    conn: &GraphConnection,
    remote_name: &str,
    branch_name: Option<&str>,
) -> SqlResult<()> {
    match branch_name {
        Some(branch_name) => run_history_statement(
            conn,
            "SELECT dolt_fetch(?1, ?2)",
            &[&remote_name, &branch_name],
        ),
        None => run_history_statement(conn, "SELECT dolt_fetch(?1)", &[&remote_name]),
    }
}

pub fn remote_rows(conn: &GraphConnection) -> SqlResult<Vec<DoltRemoteRow>> {
    let mut statement =
        conn.prepare("SELECT name, url, fetch_specs, params FROM dolt_remotes ORDER BY name")?;
    let rows = statement.query_map([], |row| {
        Ok(DoltRemoteRow {
            name: row.get(0)?,
            url: row.get(1)?,
            fetch_specs: row.get(2)?,
            params: row.get(3)?,
        })
    })?;
    rows.collect()
}

pub fn diff_row_count(
    conn: &GraphConnection,
    table_name: &str,
    from_ref: &str,
    to_ref: &str,
) -> SqlResult<i64> {
    if !table_name
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || character == '_')
    {
        return Err(rusqlite::Error::InvalidParameterName(
            table_name.to_string(),
        ));
    }

    let query = format!("SELECT COUNT(*) FROM dolt_diff_{table_name}(?1, ?2)");
    conn.query_row(&query, params![from_ref, to_ref], |row| row.get(0))
}

pub fn conflict_rows(conn: &GraphConnection) -> SqlResult<Vec<HistoryConflict>> {
    let mut statement =
        conn.prepare("SELECT \"table\", num_conflicts FROM dolt_conflicts ORDER BY \"table\"")?;
    let rows = statement.query_map([], |row| {
        Ok(HistoryConflict {
            table_name: row.get(0)?,
            num_conflicts: row.get(1)?,
        })
    })?;
    rows.collect()
}

// This is the self-bound entry point used by code written against `HistoryStore`. Methods delegate
// to the connection-oriented functions above when an equivalent function exists.
impl HistoryStore for DoltHistoryStore<'_> {
    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self)))]
    fn current_head(&self) -> SqlResult<Option<DoltHashId>> {
        self.graph
            .query_row(
                "SELECT hash FROM dolt_branches WHERE name = active_branch()",
                [],
                |row| row.get(0),
            )
            .optional()
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self)))]
    fn current_branch(&self) -> SqlResult<Option<BranchName>> {
        self.graph
            .query_row("SELECT active_branch()", [], |row| row.get::<_, String>(0))
            .optional()
            .map(|branch_name| branch_name.map(BranchName))
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self, reference)))]
    fn resolve_ref(&self, reference: &CommitRef) -> HistoryResult<Option<DoltHashId>> {
        if reference.0 == "HEAD" {
            return self.current_head().map_err(HistoryError::from);
        }

        if let Some((base_reference, offset)) = reference.0.rsplit_once('~') {
            let offset = match offset.parse::<usize>() {
                Ok(offset) => offset,
                Err(_) => return Ok(None),
            };
            let Some(head_hash) = self.resolve_ref(&CommitRef(base_reference.to_string()))? else {
                return Ok(None);
            };
            return nth_ancestor_hash(self.graph, &head_hash, offset).map_err(HistoryError::from);
        }

        let branch_hash = self
            .graph
            .query_row(
                "SELECT hash FROM dolt_branches WHERE name = ?1",
                [&reference.0],
                |row| row.get(0),
            )
            .optional()
            .map_err(HistoryError::from)?;
        if branch_hash.is_some() {
            return Ok(branch_hash);
        }

        let prefix_matches = log_entries(self.graph)
            .map_err(HistoryError::from)?
            .into_iter()
            .filter(|entry| entry.commit_hash.to_string().starts_with(&reference.0))
            .map(|entry| entry.commit_hash)
            .collect::<Vec<_>>();
        if prefix_matches.len() == 1 {
            return Ok(prefix_matches.into_iter().next());
        }
        if prefix_matches.len() > 1 {
            return Err(HistoryError::AmbiguousReference(reference.0.clone()));
        }

        if let Ok(commit_hash) = DoltHashId::try_from(reference.0.as_str()) {
            return Ok(Some(commit_hash));
        }

        Ok(None)
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self, reference)))]
    fn resolve_operation_hash(&self, reference: &CommitRef) -> HistoryResult<DoltHashId> {
        self.resolve_ref(reference)?
            .ok_or_else(|| HistoryError::UnresolvedReference(reference.0.clone()))
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self, reference)))]
    fn log_for_ref(
        &self,
        reference: &CommitRef,
        limit: Option<usize>,
    ) -> HistoryResult<Vec<HistoryEntry>> {
        let head_hash = self
            .resolve_ref(reference)?
            .ok_or_else(|| HistoryError::UnresolvedReference(reference.0.clone()))?;
        let history = head_log_entries(self.graph, &head_hash, limit)?
            .into_iter()
            .map(|entry| HistoryEntry {
                is_head: entry.commit_hash == head_hash,
                commit_hash: entry.commit_hash,
                parent_hash: entry.parent_hash,
                committer: entry.committer,
                email: entry.email,
                date: entry.date,
                message: entry.message,
            })
            .collect::<Vec<_>>();
        Ok(history)
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self)))]
    fn log(&self, limit: Option<usize>) -> SqlResult<Vec<HistoryEntry>> {
        let head_hash = self.current_head()?;
        let history = match head_hash.as_ref() {
            Some(head_hash) => head_log_entries(self.graph, head_hash, limit)?,
            None => Vec::new(),
        }
        .into_iter()
        .map(|entry| HistoryEntry {
            is_head: head_hash.as_ref() == Some(&entry.commit_hash),
            commit_hash: entry.commit_hash,
            parent_hash: entry.parent_hash,
            committer: entry.committer,
            email: entry.email,
            date: entry.date,
            message: entry.message,
        })
        .collect::<Vec<_>>();
        Ok(history)
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self)))]
    fn status(&self) -> SqlResult<Vec<HistoryStatus>> {
        status_rows(self.graph).map(|rows| {
            rows.into_iter()
                .map(|row| HistoryStatus {
                    table_name: row.table_name,
                    staged: row.staged,
                    status: row.status,
                })
                .collect()
        })
    }

    fn conflicts(&self) -> SqlResult<Vec<HistoryConflict>> {
        conflict_rows(self.graph)
    }

    fn commit_exists(&self, commit_hash: &DoltHashId) -> SqlResult<bool> {
        commit_exists(self.graph, commit_hash)
    }

    fn commit_parents(&self, commit_hash: &DoltHashId) -> SqlResult<Vec<DoltHashId>> {
        commit_parents(self.graph, commit_hash)
    }

    fn is_ancestor(
        &self,
        ancestor_hash: &DoltHashId,
        descendant_hash: &DoltHashId,
    ) -> SqlResult<bool> {
        is_ancestor(self.graph, ancestor_hash, descendant_hash)
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(self, message)))]
    fn commit_all(&self, message: &str) -> SqlResult<DoltHashId> {
        commit_all_with_config(self.graph, self.config, message)
    }

    fn checkout_branch(&self, branch_name: &BranchName) -> SqlResult<()> {
        connect_branch(self.graph, &branch_name.0)
    }

    fn checkout_commit(&self, commit_hash: &DoltHashId) -> SqlResult<()> {
        run_history_statement(self.graph, "SELECT dolt_checkout(?1)", &[commit_hash])
    }

    fn create_branch(
        &self,
        branch_name: &BranchName,
        start_ref: Option<&CommitRef>,
    ) -> SqlResult<()> {
        match start_ref {
            Some(start_ref) => run_history_statement(
                self.graph,
                "SELECT dolt_branch(?1, ?2)",
                &[&branch_name.0, &start_ref.0],
            ),
            None => create_branch(self.graph, &branch_name.0),
        }
    }

    fn delete_branch(&self, branch_name: &BranchName) -> SqlResult<()> {
        delete_branch(self.graph, &branch_name.0)
    }

    fn merge_base(&self, source: &CommitRef, target: &CommitRef) -> SqlResult<DoltHashId> {
        merge_base(self.graph, &source.0, &target.0)
    }

    fn merge(&self, reference: &CommitRef) -> SqlResult<DoltHashId> {
        merge(self.graph, &reference.0)
    }

    fn cherry_pick(&self, commit_hash: &DoltHashId) -> SqlResult<()> {
        cherry_pick(self.graph, &commit_hash.to_string())
    }

    fn reset_hard(&self, target: &CommitRef) -> SqlResult<()> {
        reset_hard(self.graph, &target.0)
    }

    fn push(&self, remote_name: &str, branch_name: &BranchName) -> SqlResult<()> {
        push(self.graph, remote_name, &branch_name.0)
    }

    fn pull(&self, remote_name: &str, branch_name: &BranchName) -> SqlResult<()> {
        pull(self.graph, remote_name, &branch_name.0)
    }

    fn fetch(&self, remote_name: &str, branch_name: Option<&BranchName>) -> SqlResult<()> {
        fetch(
            self.graph,
            remote_name,
            branch_name.map(|branch_name| branch_name.0.as_str()),
        )
    }

    fn graph(&self) -> &GraphConnection {
        self.graph
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, path::PathBuf};

    use gen_core::{
        BranchName, CommitRef, DoltHashId, HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand,
    };
    use tempfile::tempdir;

    use super::{
        DoltHistoryStore, active_branch, add_remote, branch_exists, branch_hash, branch_rows,
        branches_exist, checkout, commit_all, commit_exists, commit_parents, commit_staged_all,
        conflict_rows, connect_branch, create_branch, delete_branch_force, diff_row_count,
        get_branch, hash_of, is_ancestor, is_current_branch_dirty,
        latest_shared_first_parent_ancestor, log_entries, log_entries_for_hashes,
        log_entries_for_revision, merge, merge_base, remote_rows, remove_remote, reset_hard,
        search_branch_names, set_commit_author_email, set_commit_author_name, status_rows,
    };
    use crate::{
        annotations::{AnnotationFileChecksumOverrides, add_annotation_file},
        assets::{AssetRef, AssetRole, OperationAsset, OperationKind},
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        db,
        edge::Edge,
        history::{HistoryError, HistoryStore},
        operations::Defaults,
        path::Path,
        sample::{NewSample, Sample},
        test_helpers::{create_bg, get_connection, setup_gen_on_disk},
    };

    #[test]
    fn test_diff_row_count_counts_committed_sample_change() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "main-collection").expect("should insert collection");
        commit_all(&conn, "initial commit").expect("should create initial commit");
        Sample::create(
            &conn,
            NewSample {
                name: "feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert sample");
        commit_all(&conn, "sample commit").expect("should commit sample change");

        let sample_diff_count = diff_row_count(&conn, "samples", "HEAD~1", "HEAD")
            .expect("should diff committed samples");
        assert_eq!(
            sample_diff_count, 1,
            "sample commit should add one sample row"
        );
    }

    #[test]
    fn test_resolve_operation_hash_rejects_an_unresolved_commit_ref() {
        let conn = get_connection(None).expect("should create graph database");
        let history_store = DoltHistoryStore::new(&conn);

        let error = history_store
            .resolve_operation_hash(&CommitRef("missing-commit".to_string()))
            .expect_err("should reject an unresolved commit reference");

        assert!(
            matches!(error, HistoryError::UnresolvedReference(reference) if reference == "missing-commit"),
            "missing commit should produce an unresolved-reference error"
        );
    }

    #[test]
    fn test_branch_rows_include_created_branch() {
        let conn = get_connection(None).expect("should create graph database");

        create_branch(&conn, "feature").expect("should create a feature branch");

        let branches = branch_rows(&conn).expect("should query branches");
        assert!(
            branches.iter().any(|branch| branch.name == "feature"),
            "branch list should include the created feature branch"
        );
        assert!(branch_exists(&conn, "feature").expect("should find feature branch"));
        assert!(!branch_exists(&conn, "missing").expect("should not find missing branch"));
        assert_eq!(
            branch_hash(&conn, "feature").expect("should read feature hash"),
            branches
                .iter()
                .find(|branch| branch.name == "feature")
                .map(|branch| branch.hash)
        );
        assert_eq!(
            Some(hash_of(&conn, "feature").expect("should resolve feature hash")),
            branch_hash(&conn, "feature").expect("should read feature hash")
        );
        assert_eq!(
            branch_hash(&conn, "missing").expect("missing branch should be optional"),
            None
        );
    }

    #[test]
    fn test_get_branch_looks_up_exact_name_and_preserves_metadata() {
        let conn = get_connection(None).expect("should create graph database");
        let quoted_branch_name = "feature'quote";
        create_branch(&conn, "feature").expect("should create feature branch");
        create_branch(&conn, quoted_branch_name).expect("should create quoted branch");
        let branches = branch_rows(&conn).expect("should list branches");

        for name in ["feature", quoted_branch_name] {
            let found = get_branch(&conn, name)
                .expect("should query named branch")
                .expect("should find the branch");
            assert_eq!(found.name, name);
            assert_eq!(
                Some(found),
                branches.iter().find(|branch| branch.name == name).cloned(),
                "named lookup should preserve the full branch metadata row"
            );
        }
        assert_eq!(
            get_branch(&conn, "Feature").expect("should query exact branch name"),
            None,
            "branch lookup should not match a different case"
        );
        assert_eq!(
            get_branch(&conn, "missing").expect("should query missing branch"),
            None,
            "missing branch should be optional"
        );
    }

    #[test]
    fn test_branches_exist_returns_distinct_exact_name_results() {
        let conn = get_connection(None).expect("should create graph database");
        let special_branch = "release%_branch'quote";

        create_branch(&conn, "feature").expect("should create feature branch");
        create_branch(&conn, special_branch).expect("should create special-character branch");

        let requested = [
            "missing",
            "feature",
            "feature",
            special_branch,
            "missing%_branch'quote",
            "Feature",
            "feat%",
        ];
        let found = branches_exist(&conn, &requested).expect("should query branch existence");

        assert_eq!(
            found,
            HashMap::from([
                ("missing".to_string(), false),
                ("feature".to_string(), true),
                (special_branch.to_string(), true),
                ("missing%_branch'quote".to_string(), false),
                ("Feature".to_string(), false),
                ("feat%".to_string(), false),
            ])
        );
        assert_eq!(found.len(), 6, "duplicate input names should collapse");
        for branch_name in requested {
            let single_result =
                branch_exists(&conn, branch_name).expect("should query single branch existence");
            assert_eq!(
                found.get(branch_name).copied(),
                Some(single_result),
                "bulk and single branch existence should agree for {branch_name:?}"
            );
        }
    }

    #[test]
    fn test_branches_exist_returns_empty_for_empty_input() {
        let conn = get_connection(None).expect("should create graph database");

        assert_eq!(
            branches_exist(&conn, &[]).expect("should return an empty result"),
            HashMap::<String, bool>::new()
        );
    }

    #[test]
    fn search_branch_names_ranks_exact_then_prefix_matches() {
        let conn = get_connection(None).expect("should create graph database");
        for name in ["feature", "feature-next", "my-feature"] {
            create_branch(&conn, name).expect("should create branch");
        }

        let branches = search_branch_names(&conn, "feature").expect("should search branches");

        assert_eq!(branches, vec!["feature", "feature-next", "my-feature"]);
    }

    #[test]
    fn test_merge_then_reset_hard_restores_pre_merge_state() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "main-collection").expect("should insert graph row");
        commit_all(&conn, "initial commit").expect("should create initial commit");
        let main_branch = active_branch(&conn).expect("should resolve the active branch");
        create_branch(&conn, "feature").expect("should create a feature branch");
        checkout(&conn, "feature").expect("should checkout feature branch");
        Sample::create(
            &conn,
            NewSample {
                name: "feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert feature branch graph row");
        commit_all(&conn, "feature commit").expect("should commit feature branch changes");
        checkout(&conn, &main_branch).expect("should checkout the original branch");
        Collection::create(&conn, "main-second-collection")
            .expect("should insert a main branch graph row");
        commit_all(&conn, "main branch commit").expect("should commit main branch change");
        conn.with_transaction(|| merge(&conn, "feature"))
            .expect("should merge feature branch");

        let feature_sample_exists_after_merge = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM samples WHERE name = ?1)",
                ["feature-sample"],
                |row| row.get::<_, bool>(0),
            )
            .expect("should query merged sample state");
        assert!(
            feature_sample_exists_after_merge,
            "merge should add rows from the feature branch"
        );

        reset_hard(&conn, "HEAD~1").expect("should hard reset to the pre-merge commit");
        let feature_sample_exists = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM samples WHERE name = ?1)",
                ["feature-sample"],
                |row| row.get::<_, bool>(0),
            )
            .expect("should query reset sample state");
        assert!(
            !feature_sample_exists,
            "hard reset should remove rows introduced by the merge"
        );
    }

    #[test]
    fn test_merge_base_returns_common_ancestor_of_divergent_branches() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "base-collection").expect("should insert base graph row");
        let base = commit_all(&conn, "base commit").expect("should create base commit");
        let main_branch = active_branch(&conn).expect("should resolve the active branch");
        create_branch(&conn, "feature").expect("should create feature branch");

        Collection::create(&conn, "main-collection").expect("should insert main graph row");
        commit_all(&conn, "main commit").expect("should create main commit");

        checkout(&conn, "feature").expect("should checkout feature branch");
        Collection::create(&conn, "feature-collection").expect("should insert feature graph row");
        commit_all(&conn, "feature commit").expect("should create feature commit");

        let common_ancestor =
            merge_base(&conn, &main_branch, "feature").expect("should resolve merge base");
        assert_eq!(
            common_ancestor, base,
            "merge base should be common ancestor"
        );
    }

    #[test]
    fn test_latest_shared_first_parent_ancestor_excludes_merge_second_parent() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "verified-base").expect("should insert verified base row");
        let verified_base =
            commit_all(&conn, "verified base").expect("should commit verified base");
        let main_branch = active_branch(&conn).expect("should resolve main branch");
        create_branch(&conn, "verified-feature").expect("should create first verified branch");
        create_branch(&conn, "verified-other").expect("should create second verified branch");

        checkout(&conn, "verified-feature").expect("should checkout first verified branch");
        Collection::create(&conn, "feature-row").expect("should insert first verified row");
        let feature_head = commit_all(&conn, "feature").expect("should commit feature");

        checkout(&conn, "verified-other").expect("should checkout second verified branch");
        Collection::create(&conn, "other-row").expect("should insert second verified row");
        let other_head = commit_all(&conn, "other").expect("should commit other branch");

        checkout(&conn, &main_branch).expect("should checkout destination branch");
        Collection::create(&conn, "destination-row").expect("should insert destination row");
        let first_parent = commit_all(&conn, "destination first parent")
            .expect("should commit destination first parent");
        let destination = conn
            .with_transaction(|| merge(&conn, "verified-feature"))
            .expect("should merge verified feature into the destination");

        assert_eq!(
            merge_base(&conn, &destination.to_string(), &feature_head.to_string())
                .expect("should resolve merge base through the second parent"),
            feature_head
        );
        assert_eq!(
            commit_parents(&conn, &destination)
                .expect("should read destination parents")
                .first(),
            Some(&first_parent),
            "the merged destination should use its main-side commit as first parent"
        );
        assert_eq!(
            latest_shared_first_parent_ancestor(&conn, &destination, &[feature_head, other_head],)
                .expect("should find coverage shared by verified first-parent histories"),
            Some(verified_base),
            "overlapping verified histories should find their shared base without following the second parent"
        );
        assert_eq!(
            latest_shared_first_parent_ancestor(&conn, &destination, &[first_parent, other_head],)
                .expect("should prefer the closest verified first-parent history"),
            Some(first_parent),
            "the first-parent proof is nearer even when another verified head diverges"
        );
        assert_eq!(
            latest_shared_first_parent_ancestor(&conn, &destination, &[])
                .expect("should handle no verified history"),
            None
        );
        assert_eq!(
            latest_shared_first_parent_ancestor(&conn, &destination, &[DoltHashId([9_u8; 20])],)
                .expect("should handle an unknown verified history"),
            None
        );
    }

    // History order is for presentation, while `parent_hash` and tilde refs
    // represent directed first-parent edges. A merge must preserve both
    // contracts so callers never infer ancestry from adjacent history rows.
    #[test]
    fn test_merge_history_records_first_parents_and_resolves_tilde_refs() {
        let conn = get_connection(None).expect("should create graph database");
        let history_store = DoltHistoryStore::new(&conn);

        Collection::create(&conn, "base-collection").expect("should insert base graph row");
        let base_commit = history_store
            .commit_all("base")
            .expect("should commit base state");
        history_store
            .create_branch(&BranchName("feature".to_string()), None)
            .expect("should create feature branch");
        history_store
            .checkout_branch(&BranchName("feature".to_string()))
            .expect("should checkout feature branch");
        Collection::create(&conn, "feature-collection").expect("should insert feature graph row");
        let feature_commit = history_store
            .commit_all("feature")
            .expect("should commit feature state");

        history_store
            .checkout_branch(&BranchName("main".to_string()))
            .expect("should checkout main branch");
        Collection::create(&conn, "main-collection").expect("should insert main graph row");
        let main_commit = history_store
            .commit_all("main")
            .expect("should commit main state");
        conn.with_transaction(|| history_store.merge(&CommitRef("feature".to_string())))
            .expect("should merge feature branch");
        let merge_commit = history_store
            .current_head()
            .expect("should query merged head")
            .expect("should create a merge commit");
        let entries = history_store.log(None).expect("should load merged history");
        let parent_for = |commit_hash| {
            entries
                .iter()
                .find(|entry| entry.commit_hash == commit_hash)
                .expect("should include commit in merged history")
                .parent_hash
        };

        assert_eq!(
            parent_for(merge_commit),
            Some(main_commit),
            "merge entry should record the main-side first parent"
        );
        assert_eq!(
            parent_for(main_commit),
            Some(base_commit),
            "main commit should retain its direct parent"
        );
        assert_eq!(
            parent_for(feature_commit),
            Some(base_commit),
            "feature commit should retain its direct parent"
        );
        assert!(
            entries.iter().any(|entry| entry.parent_hash.is_none()),
            "merged history should retain its root entry without a parent"
        );
        assert_eq!(
            history_store
                .resolve_ref(&CommitRef("HEAD~1".to_string()))
                .expect("should resolve first parent"),
            Some(main_commit),
            "HEAD~1 should follow the merge's first-parent edge"
        );
        assert_eq!(
            history_store
                .resolve_ref(&CommitRef("HEAD~2".to_string()))
                .expect("should resolve first-parent grandparent"),
            Some(base_commit),
            "HEAD~2 should remain on the main-side first-parent chain"
        );
    }

    #[test]
    fn test_merge_by_commit_returns_all_parents_after_source_branch_deleted() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "base").expect("should create base collection");
        commit_all(&conn, "base").expect("should commit base state");
        create_branch(&conn, "feature").expect("should create feature branch");

        checkout(&conn, "feature").expect("should checkout feature branch");
        Collection::create(&conn, "feature").expect("should create feature collection");
        let source_hash = commit_all(&conn, "feature").expect("should commit feature state");

        checkout(&conn, "main").expect("should checkout main branch");
        Collection::create(&conn, "target").expect("should create target collection");
        let target_hash = commit_all(&conn, "target").expect("should commit target state");

        delete_branch_force(&conn, "feature").expect("should delete the source branch");
        let merge_hash = conn
            .with_transaction(|| merge(&conn, &source_hash.to_string()))
            .expect("should merge the immutable source commit");
        assert_eq!(
            commit_parents(&conn, &merge_hash).expect("should query all merge parents"),
            vec![target_hash, source_hash],
            "merge parents should preserve target then source order"
        );
    }

    #[test]
    fn test_is_ancestor_includes_commit_equality() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "base").expect("should create base collection");
        let base_hash = commit_all(&conn, "base").expect("should commit base state");
        Collection::create(&conn, "descendant").expect("should create descendant collection");
        let descendant_hash =
            commit_all(&conn, "descendant").expect("should commit descendant state");

        assert!(
            is_ancestor(&conn, &base_hash, &descendant_hash)
                .expect("should query descendant ancestry"),
            "a parent commit should be an ancestor of its descendant"
        );
        assert!(
            is_ancestor(&conn, &descendant_hash, &descendant_hash)
                .expect("should query equal ancestry"),
            "a commit should be an ancestor of itself"
        );
        assert!(
            !is_ancestor(&conn, &descendant_hash, &base_hash)
                .expect("should query reverse ancestry"),
            "a descendant should not be an ancestor of its parent"
        );
        let missing_hash = DoltHashId::try_from("0000000000000000000000000000000000000000")
            .expect("should parse a zero hash");
        assert!(
            !is_ancestor(&conn, &missing_hash, &missing_hash)
                .expect("should query missing ancestry"),
            "an unknown hash should not be considered its own ancestor"
        );
    }

    #[test]
    fn test_merge_returns_source_hash_for_fast_forward_and_noop() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "base").expect("should create base collection");
        commit_all(&conn, "base").expect("should commit base state");
        create_branch(&conn, "feature").expect("should create feature branch");
        checkout(&conn, "feature").expect("should checkout feature branch");
        Collection::create(&conn, "feature").expect("should create feature collection");
        let source_hash = commit_all(&conn, "feature").expect("should commit feature state");
        checkout(&conn, "main").expect("should checkout main branch");

        assert_eq!(
            conn.with_transaction(|| merge(&conn, &source_hash.to_string()))
                .expect("should fast-forward to source"),
            source_hash,
            "a fast-forward merge should return the resulting source tip"
        );
        assert_eq!(
            conn.with_transaction(|| merge(&conn, &source_hash.to_string()))
                .expect("should merge an already included source"),
            source_hash,
            "an already included source should be a successful no-op returning the current target"
        );
    }

    #[test]
    fn test_merge_requires_active_transaction_for_clean_non_fast_forward() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "base-collection").expect("should create base collection");
        commit_all(&conn, "base").expect("should commit base state");
        create_branch(&conn, "feature").expect("should create feature branch");

        checkout(&conn, "feature").expect("should checkout feature branch");
        Collection::create(&conn, "feature-only-collection")
            .expect("should create feature collection");
        let source_hash = commit_all(&conn, "feature").expect("should commit feature state");

        checkout(&conn, "main").expect("should checkout main branch");
        Collection::create(&conn, "target-only-collection")
            .expect("should create target collection");
        let target_hash = commit_all(&conn, "target").expect("should commit target state");
        assert_ne!(
            source_hash, target_hash,
            "feature and target must be distinct tips for a non-fast-forward merge"
        );

        let status_before = status_rows(&conn).expect("should read target status before merge");
        assert!(
            status_before.is_empty(),
            "target history should be clean before rejected merge"
        );
        let conflicts_before = conflict_rows(&conn).expect("should read conflicts before merge");
        assert!(
            conflicts_before.is_empty(),
            "target history should have no conflicts before rejected merge"
        );
        let merge_status_before: i64 = conn
            .query_row("SELECT is_merging FROM dolt_merge_status", [], |row| {
                row.get(0)
            })
            .expect("should read merge status before merge");
        assert_eq!(
            merge_status_before, 0,
            "target history should not be merging before rejected merge"
        );
        let target_hash_before = hash_of(&conn, "main").expect("should read target hash");
        assert!(
            Collection::exists(&conn, "target-only-collection"),
            "target data should exist before rejected merge"
        );
        assert!(
            !Collection::exists(&conn, "feature-only-collection"),
            "feature-only data should be absent from target before rejected merge"
        );

        let merge_error =
            merge(&conn, "feature").expect_err("merge should require an active transaction");
        assert!(
            matches!(
                merge_error,
                rusqlite::Error::SqliteFailure(error, Some(message))
                    if error.extended_code == rusqlite::ffi::SQLITE_MISUSE
                        && message == "merge requires an active transaction"
            ),
            "merge should report its active-transaction precondition"
        );
        assert_eq!(
            hash_of(&conn, "main").expect("should read target hash after rejected merge"),
            target_hash_before,
            "rejected merge must not advance the target branch"
        );
        assert!(
            Collection::exists(&conn, "target-only-collection"),
            "rejected merge must preserve target data"
        );
        assert!(
            !Collection::exists(&conn, "feature-only-collection"),
            "rejected merge must not add feature-only data"
        );
        assert_eq!(
            status_rows(&conn).expect("should read target status after rejected merge"),
            status_before,
            "rejected merge must preserve clean working-set status"
        );
        assert_eq!(
            conflict_rows(&conn).expect("should read conflicts after rejected merge"),
            conflicts_before,
            "rejected merge must not leave conflict rows behind"
        );
        assert_eq!(
            conn.query_row("SELECT is_merging FROM dolt_merge_status", [], |row| row
                .get::<_, i64>(0))
                .expect("should read merge status after rejected merge"),
            0,
            "rejected merge must not leave merge state behind"
        );
        assert!(
            conn.is_autocommit(),
            "a rejected merge must not open a transaction"
        );
    }

    #[test]
    fn test_merge_resolves_created_on_conflict_and_merges_independent_row() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "merge-collection").expect("should create merge collection");
        let block_group = create_bg(&conn, "merge-collection", "merge-sample", "chr1");
        let edge = Edge::create(
            &conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .expect("should create merge edge");
        let base_block_group_edge = BlockGroupEdgeData {
            block_group_id: block_group.id,
            edge_id: edge.id,
            chromosome_index: 0,
            phased: 0,
        };
        let base_block_group_edge_id = base_block_group_edge.id_hash();
        BlockGroupEdge::bulk_create(&conn, std::slice::from_ref(&base_block_group_edge));
        conn.execute(
            "UPDATE block_group_edges SET created_on = ?1 WHERE id = ?2",
            rusqlite::params![1_i64, base_block_group_edge_id],
        )
        .expect("should set deterministic base timestamp");
        commit_all(&conn, "base").expect("should commit base state");
        create_branch(&conn, "feature").expect("should create feature branch");

        checkout(&conn, "feature").expect("should checkout feature branch");
        conn.execute(
            "UPDATE block_group_edges SET created_on = ?1 WHERE id = ?2",
            rusqlite::params![2_i64, base_block_group_edge_id],
        )
        .expect("should update feature timestamp");
        let independent_block_group_edge = BlockGroupEdgeData {
            chromosome_index: 1,
            ..base_block_group_edge
        };
        let independent_block_group_edge_id = independent_block_group_edge.id_hash();
        BlockGroupEdge::bulk_create(&conn, std::slice::from_ref(&independent_block_group_edge));
        conn.execute(
            "UPDATE block_group_edges SET created_on = ?1 WHERE id = ?2",
            rusqlite::params![20_i64, independent_block_group_edge_id],
        )
        .expect("should set independent feature timestamp");
        let source_hash = commit_all(&conn, "feature").expect("should commit feature state");

        checkout(&conn, "main").expect("should checkout main branch");
        conn.execute(
            "UPDATE block_group_edges SET created_on = ?1 WHERE id = ?2",
            rusqlite::params![3_i64, base_block_group_edge_id],
        )
        .expect("should update target timestamp");
        let target_hash = commit_all(&conn, "target").expect("should commit target state");

        let merge_hash = conn
            .with_transaction(|| merge(&conn, "feature"))
            .expect("should resolve created_on-only conflict");
        assert_eq!(
            conn.query_row(
                "SELECT created_on FROM block_group_edges WHERE id = ?1",
                [&base_block_group_edge_id],
                |row| row.get::<_, i64>(0),
            )
            .expect("should read the resolved row"),
            3,
            "the target created_on value should win the conflict"
        );
        assert_eq!(
            conn.query_row(
                "SELECT created_on FROM block_group_edges WHERE id = ?1",
                [&independent_block_group_edge_id],
                |row| row.get::<_, i64>(0),
            )
            .expect("should read the independent source row"),
            20,
            "an independent source row should be merged"
        );
        assert_eq!(
            commit_parents(&conn, &merge_hash).expect("should query merge parents"),
            vec![target_hash, source_hash],
            "the resolved merge should retain target then source parents"
        );
        assert!(
            status_rows(&conn)
                .expect("should read merged working-set status")
                .is_empty(),
            "the resolved merge should leave a clean working set"
        );
    }

    #[test]
    fn test_merge_rejects_unhandled_conflicts_atomically() {
        // Currently we do not handle a case where a path between 2 branches has a differing edge_id paths. This shows that
        // conflict emerges and prevents the merge
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "merge-collection").expect("should create merge collection");
        let block_group = create_bg(&conn, "merge-collection", "merge-sample", "chr1");
        let base_edge = Edge::create(
            &conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .expect("should create base edge");
        let feature_edge = Edge::create(
            &conn,
            PATH_START_NODE_ID,
            1,
            Strand::Forward,
            PATH_END_NODE_ID,
            1,
            Strand::Forward,
        )
        .expect("should create feature edge");
        let target_edge = Edge::create(
            &conn,
            PATH_START_NODE_ID,
            2,
            Strand::Forward,
            PATH_END_NODE_ID,
            2,
            Strand::Forward,
        )
        .expect("should create target edge");
        let base_block_group_edge = BlockGroupEdgeData {
            block_group_id: block_group.id,
            edge_id: base_edge.id,
            chromosome_index: 0,
            phased: 0,
        };
        let feature_block_group_edge = BlockGroupEdgeData {
            edge_id: feature_edge.id,
            ..base_block_group_edge
        };
        let target_block_group_edge = BlockGroupEdgeData {
            edge_id: target_edge.id,
            ..base_block_group_edge
        };
        let base_block_group_edge_id = base_block_group_edge.id_hash();
        BlockGroupEdge::bulk_create(
            &conn,
            &[
                base_block_group_edge,
                feature_block_group_edge,
                target_block_group_edge,
            ],
        );
        let path = Path::create(&conn, "chr1", &block_group.id, &[base_edge.id])
            .expect("should create base path");
        conn.execute(
            "UPDATE block_group_edges SET created_on = ?1 WHERE id = ?2",
            rusqlite::params![1_i64, base_block_group_edge_id],
        )
        .expect("should set deterministic base timestamp");
        commit_all(&conn, "base").expect("should commit base state");
        create_branch(&conn, "feature").expect("should create feature branch");

        checkout(&conn, "feature").expect("should checkout feature branch");
        conn.execute(
            "UPDATE block_group_edges SET created_on = ?1 WHERE id = ?2",
            rusqlite::params![2_i64, base_block_group_edge_id],
        )
        .expect("should update feature timestamp");
        conn.execute(
            "UPDATE paths SET edge_ids = ?1 WHERE id = ?2",
            rusqlite::params![feature_edge.id.0.to_vec(), path.id],
        )
        .expect("should update feature path edges");
        let source_hash = commit_all(&conn, "feature").expect("should commit feature conflict");

        checkout(&conn, "main").expect("should checkout main branch");
        conn.execute(
            "UPDATE block_group_edges SET created_on = ?1 WHERE id = ?2",
            rusqlite::params![3_i64, base_block_group_edge_id],
        )
        .expect("should update target timestamp");
        conn.execute(
            "UPDATE paths SET edge_ids = ?1 WHERE id = ?2",
            rusqlite::params![target_edge.id.0.to_vec(), path.id],
        )
        .expect("should update target path edges");
        let target_hash = commit_all(&conn, "target").expect("should commit target conflict");

        let merge_error = conn
            .with_transaction(|| merge(&conn, "feature"))
            .expect_err("should reject created_on plus value conflicts");
        assert!(
            merge_error.to_string().contains("conflict")
                || merge_error.to_string().contains("CONSTRAINT"),
            "merge failure should identify the unresolved conflict: {merge_error}"
        );
        assert_eq!(
            hash_of(&conn, "main").expect("should read target hash after failed merge"),
            target_hash,
            "an aborted merge must not advance the target branch"
        );
        assert_eq!(
            conn.query_row(
                "SELECT created_on FROM block_group_edges WHERE id = ?1",
                [&base_block_group_edge_id],
                |row| row.get::<_, i64>(0),
            )
            .expect("should read target block group edge after failed merge"),
            3,
            "an aborted merge must restore the target block group edge"
        );
        assert_eq!(
            Path::edge_ids_for_path(&conn, &path.id, None),
            vec![target_edge.id],
            "an aborted merge must restore the target path edges"
        );
        assert!(
            status_rows(&conn)
                .expect("should read working-set status after failed merge")
                .is_empty(),
            "an aborted merge must leave the working set clean"
        );

        assert_eq!(
            commit_parents(&conn, &source_hash)
                .expect("should query source parents")
                .len(),
            1,
            "the source commit should remain unchanged after the failed merge"
        );
    }

    #[test]
    fn test_merge_does_not_resolve_conflict_in_custom_table() {
        // Shows we only resolve conflicts in our explicit tables
        let conn = get_connection(None).expect("should create graph database");

        conn.execute(
            "CREATE TABLE custom_created_on_conflict (\
                id INTEGER PRIMARY KEY,\
                value TEXT NOT NULL,\
                created_on INTEGER NOT NULL\
            )",
            [],
        )
        .expect("should create custom conflict fixture table");
        conn.execute(
            "INSERT INTO custom_created_on_conflict (id, value, created_on) \
             VALUES (1, 'same', 1)",
            [],
        )
        .expect("should create base custom row");
        commit_all(&conn, "base").expect("should commit base state");
        create_branch(&conn, "feature").expect("should create feature branch");

        checkout(&conn, "feature").expect("should checkout feature branch");
        conn.execute(
            "UPDATE custom_created_on_conflict SET created_on = 2 WHERE id = 1",
            [],
        )
        .expect("should update feature timestamp");
        let source_hash = commit_all(&conn, "feature").expect("should commit feature state");

        checkout(&conn, "main").expect("should checkout main branch");
        conn.execute(
            "UPDATE custom_created_on_conflict SET created_on = 3 WHERE id = 1",
            [],
        )
        .expect("should update target timestamp");
        let target_hash = commit_all(&conn, "target").expect("should commit target state");

        let merge_error = conn
            .with_transaction(|| merge(&conn, &source_hash.to_string()))
            .expect_err("should reject custom created_on-only conflicts");
        assert!(
            merge_error.to_string().contains("conflict")
                || merge_error.to_string().contains("CONSTRAINT"),
            "merge failure should identify the unresolved conflict: {merge_error}"
        );
        assert_eq!(
            hash_of(&conn, "main").expect("should read target hash after failed merge"),
            target_hash,
            "an aborted merge must not advance the target branch"
        );
        assert_eq!(
            conn.query_row(
                "SELECT value, created_on FROM custom_created_on_conflict WHERE id = 1",
                [],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
            )
            .expect("should read target data after failed merge"),
            ("same".to_string(), 3),
            "an aborted merge must restore the target row"
        );
        assert!(
            status_rows(&conn)
                .expect("should read working-set status after failed merge")
                .is_empty(),
            "an aborted merge must leave the working set clean"
        );
    }

    #[test]
    fn test_merge_conflict_is_atomic_and_preserves_target_hash() {
        let conn = get_connection(None).expect("should create graph database");

        conn.execute(
            "CREATE TABLE merge_conflicts (id INTEGER PRIMARY KEY, value TEXT NOT NULL)",
            [],
        )
        .expect("should create conflict fixture table");
        conn.execute(
            "INSERT INTO merge_conflicts (id, value) VALUES (1, 'base')",
            [],
        )
        .expect("should create base conflict row");
        commit_all(&conn, "base").expect("should commit base state");
        create_branch(&conn, "feature").expect("should create feature branch");

        checkout(&conn, "feature").expect("should checkout feature branch");
        conn.execute(
            "UPDATE merge_conflicts SET value = 'feature' WHERE id = 1",
            [],
        )
        .expect("should update feature conflict row");
        let source_hash =
            commit_all(&conn, "feature conflict").expect("should commit feature conflict");

        checkout(&conn, "main").expect("should checkout main branch");
        conn.execute(
            "UPDATE merge_conflicts SET value = 'target' WHERE id = 1",
            [],
        )
        .expect("should update target conflict row");
        let target_hash =
            commit_all(&conn, "target conflict").expect("should commit target conflict");

        let merge_error = conn
            .with_transaction(|| merge(&conn, &source_hash.to_string()))
            .expect_err("should reject conflicting collection rows");
        assert!(
            merge_error.to_string().contains("conflict")
                || merge_error.to_string().contains("CONSTRAINT"),
            "merge failure should identify the conflicting operation: {merge_error}"
        );
        assert_eq!(
            hash_of(&conn, "main").expect("should read target hash after failed merge"),
            target_hash,
            "an aborted DoltLite merge must not advance the target branch"
        );
        assert_eq!(
            conn.query_row(
                "SELECT value FROM merge_conflicts WHERE id = 1",
                [],
                |row| row.get::<_, String>(0),
            )
            .expect("should read target data after failed merge"),
            "target",
            "an aborted DoltLite merge must restore the target data"
        );
        assert!(
            status_rows(&conn)
                .expect("should read working-set status after failed merge")
                .is_empty(),
            "an aborted DoltLite merge must leave the working set clean"
        );
    }

    #[test]
    fn test_remote_rows_include_added_remote() {
        let conn = get_connection(None).expect("should create graph database");

        let remote_dir = tempdir().expect("should create temporary remote directory");
        let remote_url = remote_dir.path().display().to_string();
        add_remote(&conn, "origin", &remote_url).expect("should add a file remote");
        let remotes = remote_rows(&conn).expect("should query remotes");
        assert!(
            remotes
                .iter()
                .any(|remote| remote.name == "origin" && remote.url == remote_url),
            "dolt_remotes should include the configured file remote"
        );

        remove_remote(&conn, "origin").expect("should remove the file remote");
        assert!(
            remote_rows(&conn).expect("should query remotes").is_empty(),
            "dolt_remotes should not include the removed remote"
        );
    }

    #[test]
    fn test_commit_staged_all_clears_status() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "main-collection").expect("should insert graph row");
        let status_before_commit = status_rows(&conn).expect("should query dolt status");
        assert!(
            !status_before_commit.is_empty(),
            "status should report modified tables before commit"
        );

        let commit_hash =
            commit_staged_all(&conn, "initial commit").expect("should commit staged changes");
        assert!(
            commit_hash != DoltHashId::default(),
            "commit hash should be returned for explicit staged-all commit"
        );

        let clean_status = status_rows(&conn).expect("should query clean dolt status");
        assert!(
            clean_status.is_empty(),
            "explicit staged-all commit should clear dolt status"
        );
    }

    #[test]
    fn test_commit_all_uses_configured_commit_author() {
        let conn = get_connection(None).expect("should create graph database");
        set_commit_author_name(&conn, "Test User").expect("should configure commit author name");
        set_commit_author_email(&conn, "test@example.com")
            .expect("should configure commit author email");

        Collection::create(&conn, "main-collection").expect("should insert graph row");
        commit_all(&conn, "initial commit").expect("should commit staged changes");

        let history = log_entries(&conn).expect("should query Dolt log");
        let head = history.first().expect("should contain committed entry");
        assert_eq!(head.committer, "Test User");
        assert_eq!(head.email, "test@example.com");
    }

    #[test]
    fn test_commit_all_uses_config_default_commit_author() {
        let context = setup_gen_on_disk();
        let graph_conn = context.graph().conn();
        let config_conn = context.config().conn();
        Defaults::set_default_committer_name(config_conn, "Config User")
            .expect("should configure default committer name");
        Defaults::set_default_committer_email(config_conn, "config@example.com")
            .expect("should configure default committer email");

        Collection::create(graph_conn, "main-collection").expect("should insert graph row");
        DoltHistoryStore::new_with_config(graph_conn, config_conn)
            .commit_all("initial commit")
            .expect("should commit staged changes");

        let log = log_entries(graph_conn).expect("should load commit log");
        let head = log.first().expect("should include committed head");
        assert_eq!(head.committer, "Config User");
        assert_eq!(head.email, "config@example.com");
    }

    #[test]
    fn test_commit_all_preserves_configured_commit_author() {
        let context = setup_gen_on_disk();
        let graph_conn = context.graph().conn();
        let config_conn = context.config().conn();
        Defaults::set_default_committer_name(config_conn, "Config User")
            .expect("should configure default committer name");
        Defaults::set_default_committer_email(config_conn, "config@example.com")
            .expect("should configure default committer email");
        set_commit_author_name(graph_conn, "Manual User")
            .expect("should configure graph committer name");
        set_commit_author_email(graph_conn, "manual@example.com")
            .expect("should configure graph committer email");

        Collection::create(graph_conn, "main-collection").expect("should insert graph row");
        DoltHistoryStore::new_with_config(graph_conn, config_conn)
            .commit_all("initial commit")
            .expect("should commit staged changes");

        let log = log_entries(graph_conn).expect("should load commit log");
        let head = log.first().expect("should include committed head");
        assert_eq!(head.committer, "Manual User");
        assert_eq!(head.email, "manual@example.com");
    }

    #[test]
    fn test_commit_staged_all_reports_nothing_to_commit_on_clean_repo() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "main-collection").expect("should insert graph row");
        commit_all(&conn, "initial commit").expect("should commit initial state");

        let err = commit_staged_all(&conn, "second commit")
            .expect_err("clean repo should not produce a second commit");
        let err_text = err.to_string();
        assert!(
            err_text.contains("nothing to commit"),
            "clean repo error should explain no-op commit: {err_text}"
        );
    }

    #[test]
    fn test_is_current_branch_dirty_matches_status_rows() {
        let conn = get_connection(None).expect("should create graph database");

        assert_eq!(
            is_current_branch_dirty(&conn).expect("should query fresh branch dirty flag"),
            !status_rows(&conn)
                .expect("should query fresh dolt status rows")
                .is_empty(),
            "fresh repo dirty flag should match dolt_status emptiness"
        );

        Collection::create(&conn, "main-collection").expect("should insert graph row");
        assert_eq!(
            is_current_branch_dirty(&conn).expect("should query dirty branch flag"),
            !status_rows(&conn)
                .expect("should query dirty dolt status rows")
                .is_empty(),
            "dirty repo dirty flag should match dolt_status emptiness"
        );

        commit_all(&conn, "initial commit").expect("should commit initial state");
        assert_eq!(
            is_current_branch_dirty(&conn).expect("should query clean branch flag"),
            !status_rows(&conn)
                .expect("should query clean dolt status rows")
                .is_empty(),
            "clean repo dirty flag should match dolt_status emptiness"
        );
    }

    #[test]
    fn test_history_store_resolves_refs_and_logs_commits() {
        let conn = get_connection(None).expect("should create graph database");
        let history_store = DoltHistoryStore::new(&conn);

        Collection::create(&conn, "main-collection").expect("should insert graph row");
        let first_commit = history_store
            .commit_all("initial commit")
            .expect("should commit initial graph change");
        history_store
            .create_branch(&BranchName("feature".to_string()), None)
            .expect("should create branch through the history facade");
        history_store
            .checkout_branch(&BranchName("feature".to_string()))
            .expect("should checkout branch through the history facade");
        Sample::create(
            &conn,
            NewSample {
                name: "feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert feature graph row");
        let second_commit = history_store
            .commit_all("feature commit")
            .expect("should commit feature graph change");
        Sample::create(
            &conn,
            NewSample {
                name: "second-feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert second feature graph row");
        let third_commit = history_store
            .commit_all("second feature commit")
            .expect("should commit second feature graph change");

        let current_head = history_store
            .current_head()
            .expect("should resolve current head")
            .expect("should return a head commit");
        assert_eq!(current_head, third_commit);

        let branch_name = history_store
            .current_branch()
            .expect("should resolve current branch")
            .expect("should return a branch name");
        assert_eq!(branch_name, BranchName("feature".to_string()));

        let head_ref = history_store
            .resolve_ref(&CommitRef("HEAD".to_string()))
            .expect("should resolve HEAD")
            .expect("should match current head");
        assert_eq!(head_ref, third_commit);

        let previous_ref = history_store
            .resolve_ref(&CommitRef("HEAD~1".to_string()))
            .expect("should resolve HEAD~1")
            .expect("should match parent commit");
        assert_eq!(previous_ref, second_commit);

        let grandparent_ref = history_store
            .resolve_ref(&CommitRef("HEAD~2".to_string()))
            .expect("should resolve HEAD~2")
            .expect("should match grandparent commit");
        assert_eq!(grandparent_ref, first_commit);

        let branch_ref = history_store
            .resolve_ref(&CommitRef("feature".to_string()))
            .expect("should resolve branch name")
            .expect("should match branch head");
        assert_eq!(branch_ref, third_commit);

        let third_commit_hex = third_commit.to_string();
        let short_hash = &third_commit_hex[..12];
        let prefix_ref = history_store
            .resolve_ref(&CommitRef(short_hash.to_string()))
            .expect("should resolve unique hash prefix")
            .expect("should match the prefixed commit");
        assert_eq!(prefix_ref, third_commit);

        let head_operation_hash = history_store
            .resolve_operation_hash(&CommitRef("HEAD".to_string()))
            .expect("should resolve HEAD as an operation hash");
        assert_eq!(head_operation_hash, third_commit);

        let history = history_store
            .log(Some(2))
            .expect("should query history through the facade");
        assert_eq!(history.len(), 2, "history log should honor the limit");
        assert!(
            history[0].is_head,
            "the newest history entry should be flagged as HEAD"
        );
        assert_eq!(history[0].message, "second feature commit");
        assert_eq!(history[1].message, "feature commit");
    }

    #[test]
    fn test_log_for_ref_reads_non_current_branch_without_changing_checkout() {
        let conn = get_connection(None).expect("should create graph database");
        let history_store = DoltHistoryStore::new(&conn);

        Collection::create(&conn, "main-collection").expect("should insert main graph row");
        history_store
            .commit_all("main commit")
            .expect("should commit main graph change");
        history_store
            .create_branch(&BranchName("feature".to_string()), None)
            .expect("should create feature branch");
        history_store
            .checkout_branch(&BranchName("feature".to_string()))
            .expect("should checkout feature branch");
        Sample::create(
            &conn,
            NewSample {
                name: "feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert feature graph row");
        history_store
            .commit_all("feature commit")
            .expect("should commit feature graph change");
        history_store
            .checkout_branch(&BranchName("main".to_string()))
            .expect("should restore main before the history lookup");

        let feature_history = history_store
            .log_for_ref(&CommitRef("feature".to_string()), None)
            .expect("should load history from a non-current branch");

        assert_eq!(feature_history[0].message, "feature commit");
        assert_eq!(
            history_store
                .current_branch()
                .expect("should read current branch"),
            Some(BranchName("main".to_string())),
            "history lookup should not change the checkout"
        );
    }

    #[test]
    fn test_log_entries_for_hashes_loads_commits_across_branches_and_omits_missing_hashes() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "base-collection").expect("should insert base graph row");
        let base_commit = commit_all(&conn, "base commit").expect("should commit base change");
        create_branch(&conn, "feature").expect("should create feature branch");

        Collection::create(&conn, "main-collection").expect("should insert main graph row");
        let main_commit = commit_all(&conn, "main commit").expect("should commit main change");

        checkout(&conn, "feature").expect("should checkout feature branch");
        Collection::create(&conn, "feature-collection").expect("should insert feature graph row");
        let feature_commit =
            commit_all(&conn, "feature commit").expect("should commit feature change");
        checkout(&conn, "main").expect("should restore main branch");

        Collection::create(&conn, "uncommitted-collection")
            .expect("should insert an uncommitted graph row");
        let dirty_status = status_rows(&conn)
            .expect("should read dirty status")
            .into_iter()
            .map(|row| (row.table_name, row.staged, row.status))
            .collect::<Vec<_>>();
        assert!(!dirty_status.is_empty(), "checkout should be dirty");
        let missing_commit = DoltHashId::try_from("1111111111111111111111111111111111111111")
            .expect("should parse a missing nonzero hash");
        assert!(commit_exists(&conn, &feature_commit).expect("should find the feature commit"));
        assert!(!commit_exists(&conn, &missing_commit).expect("should query missing commit"));
        assert!(!commit_exists(&conn, &DoltHashId::default()).expect("should query zero hash"));

        let entries = log_entries_for_hashes(
            &conn,
            &[
                feature_commit,
                main_commit,
                base_commit,
                DoltHashId::default(),
                missing_commit,
                feature_commit,
            ],
        )
        .expect("should load requested commits from all repository branches");

        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.commit_hash)
                .collect::<Vec<_>>(),
            vec![feature_commit, main_commit, base_commit, feature_commit],
            "all existing commits should be returned in request order while missing hashes are omitted"
        );
        assert_eq!(
            entries[0].parent_hash,
            Some(base_commit),
            "the feature commit should retain its first parent"
        );
        assert_eq!(
            entries[0].message, "feature commit",
            "the requested commit metadata should include its message"
        );
        assert_eq!(
            status_rows(&conn)
                .expect("should read status after lookup")
                .into_iter()
                .map(|row| (row.table_name, row.staged, row.status))
                .collect::<Vec<_>>(),
            dirty_status,
            "commit metadata lookup should preserve uncommitted changes"
        );
        assert!(
            Collection::exists(&conn, "uncommitted-collection"),
            "commit metadata lookup should preserve the uncommitted graph row"
        );
        assert_eq!(
            active_branch(&conn).expect("should read active branch"),
            "main",
            "commit metadata lookup should not change the active checkout"
        );
    }

    #[test]
    fn test_commit_metadata_lookup_includes_root_commit() {
        let conn = get_connection(None).expect("should create graph database");
        let root_commit = log_entries(&conn)
            .expect("should load initialized history")
            .into_iter()
            .find(|entry| entry.parent_hash.is_none())
            .expect("should contain a root commit");

        assert!(commit_exists(&conn, &root_commit.commit_hash).expect("should find root commit"));
        assert_eq!(
            log_entries_for_hashes(&conn, &[root_commit.commit_hash])
                .expect("should load root metadata"),
            vec![root_commit],
            "a commit without parents should retain its metadata"
        );
    }

    #[test]
    fn test_log_entries_for_revision_uses_dolt_commit_ranges() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "base-collection").expect("should insert base graph row");
        let base_commit = commit_all(&conn, "base commit").expect("should commit base change");
        create_branch(&conn, "feature").expect("should create feature branch");

        Collection::create(&conn, "main-collection").expect("should insert main graph row");
        let main_commit = commit_all(&conn, "main commit").expect("should commit main change");

        checkout(&conn, "feature").expect("should checkout feature branch");
        Collection::create(&conn, "feature-collection").expect("should insert feature graph row");
        let feature_commit =
            commit_all(&conn, "feature commit").expect("should commit feature change");
        checkout(&conn, "main").expect("should restore main branch");

        let feature_entries = log_entries_for_revision(&conn, "main..feature")
            .expect("should query the feature-only Dolt log range");
        assert_eq!(
            feature_entries
                .iter()
                .map(|entry| entry.commit_hash)
                .collect::<Vec<_>>(),
            vec![feature_commit],
            "Dolt range should return only commits unique to feature"
        );

        let main_entries = log_entries_for_revision(&conn, "feature..main")
            .expect("should query the main-only Dolt log range");
        assert_eq!(
            main_entries
                .iter()
                .map(|entry| entry.commit_hash)
                .collect::<Vec<_>>(),
            vec![main_commit],
            "reversing the Dolt range should return only commits unique to main"
        );

        let feature_from_base = log_entries_for_revision(&conn, &format!("{base_commit}..feature"))
            .expect("should query a hash-to-branch Dolt log range");
        assert_eq!(
            feature_from_base
                .iter()
                .map(|entry| entry.commit_hash)
                .collect::<Vec<_>>(),
            vec![feature_commit],
            "two-dot Dolt ranges should exclude the left revision"
        );
    }

    #[test]
    fn test_resolve_ref_errors_for_ambiguous_hash_prefix() {
        let conn = get_connection(None).expect("should create graph database");
        let history_store = DoltHistoryStore::new(&conn);
        Collection::create(&conn, "main-collection").expect("should insert initial graph row");
        let first_commit = history_store
            .commit_all("initial commit")
            .expect("should commit initial graph change");

        let mut commits = vec![first_commit];
        for index in 1..=16 {
            let sample_name = format!("sample-{index}");
            Sample::create(
                &conn,
                NewSample {
                    name: &sample_name,
                    is_reference: false,
                },
            )
            .expect("should insert graph row");
            let commit = history_store
                .commit_all(&format!("commit {index}"))
                .expect("should commit graph change");
            commits.push(commit);
        }

        let ambiguous_prefix = commits
            .iter()
            .fold(
                std::collections::HashMap::<char, usize>::new(),
                |mut counts, commit| {
                    let first_char = commit
                        .to_string()
                        .chars()
                        .next()
                        .expect("should contain at least one hex digit");
                    *counts.entry(first_char).or_default() += 1;
                    counts
                },
            )
            .into_iter()
            .find_map(|(character, count)| (count >= 2).then(|| character.to_string()))
            .expect("should find an ambiguous one-digit prefix after 17 commits");

        let err = history_store
            .resolve_ref(&CommitRef(ambiguous_prefix.clone()))
            .expect_err("ambiguous prefix should be reported as an error");
        let err_text = err.to_string();
        assert!(
            err_text.contains("ambiguous"),
            "ambiguous prefix should mention ambiguity: {err_text}"
        );
    }

    #[test]
    fn test_doltlite_sample_diff_contract() {
        let conn = get_connection(None).expect("should create graph database");

        Collection::create(&conn, "main-collection").expect("should insert collection");
        commit_all(&conn, "initial commit").expect("should commit initial graph change");
        Sample::create(
            &conn,
            NewSample {
                name: "feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert sample");
        commit_all(&conn, "sample commit").expect("should commit sample change");

        let mut statement = conn
            .prepare("SELECT to_name, from_name, diff_type FROM dolt_diff_samples(?1, ?2)")
            .expect("should prepare dolt diff query");
        let mut rows = statement
            .query(["HEAD~1", "HEAD"])
            .expect("should query dolt diff rows");
        let row = rows
            .next()
            .expect("should yield a result row")
            .expect("should decode dolt diff row");
        let to_name: String = row.get(0).expect("should include the added sample name");
        let from_name: Option<String> = row.get(1).expect("should decode nullable from_name");
        let diff_type: String = row.get(2).expect("should decode diff_type");
        assert_eq!(to_name, "feature-sample");
        assert_eq!(from_name, None);
        assert_eq!(
            diff_type, "added",
            "dolt_diff_samples should label the inserted row as added"
        );
    }

    #[test]
    fn test_doltlite_annotation_asset_diff_contract() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/simple.gff");

        let operation_summary = add_annotation_file(
            &context,
            fixture_path.to_str().expect("should encode fixture path"),
            None,
            None,
            Some("fixture-track"),
            Some("annotation diff contract"),
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should record annotation-file asset refs");
        let annotation_commit = commit_all(conn, &operation_summary.summary)
            .expect("should commit annotation-file asset refs");
        assert_eq!(
            DoltHistoryStore::new(conn).current_head().unwrap(),
            Some(annotation_commit),
            "the caller should advance history for the recorded annotation metadata"
        );

        let mut log_statement = conn
            .prepare(
                "SELECT to_id, to_operation_kind, diff_type \
                 FROM dolt_diff_gen_operation_log(?1, ?2)",
            )
            .expect("should prepare operation log diff query");
        let log_rows = log_statement
            .query_map(["HEAD~1", "HEAD"], |row| {
                Ok((
                    row.get::<_, Option<Vec<u8>>>(0)?,
                    row.get::<_, Option<OperationKind>>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })
            .expect("should query operation log diffs")
            .collect::<Result<Vec<_>, _>>()
            .expect("should decode operation log diff rows");
        let log_id = log_rows
            .iter()
            .find_map(|(log_id, operation_kind, diff_type)| {
                (operation_kind.as_ref() == Some(&OperationKind::AnnotationFile)
                    && diff_type == "added")
                    .then(|| log_id.clone())
                    .flatten()
            });
        assert!(
            log_id.is_some(),
            "annotation-file commit should add a graph operation log row: {log_rows:?}"
        );
        let log_id = log_id.expect("should locate the committed log id");
        let log_id = HashId::try_from(log_id.as_slice()).expect("should decode log id");

        let mut asset_ref_statement = conn
            .prepare("SELECT diff_type FROM dolt_diff_gen_asset_refs(?1, ?2)")
            .expect("should prepare asset ref diff query");
        let asset_ref_rows = asset_ref_statement
            .query_map(["HEAD~1", "HEAD"], |row| row.get::<_, String>(0))
            .expect("should query asset ref diffs")
            .collect::<Result<Vec<_>, _>>()
            .expect("should decode asset ref diff rows");
        assert!(
            asset_ref_rows.iter().any(|diff_type| diff_type == "added"),
            "annotation-file commit should add an asset ref row: {asset_ref_rows:?}"
        );

        let committed_assets = OperationAsset::by_log_id(conn, &log_id)
            .into_iter()
            .filter_map(|asset| {
                AssetRef::select(conn)
                    .get_by_id(asset.asset_ref_id)
                    .expect("should query asset reference")
            })
            .map(|asset_ref| (asset_ref.file_type, asset_ref.role, asset_ref.name))
            .collect::<Vec<_>>();
        assert!(
            committed_assets.iter().any(|(file_type, role, name)| {
                file_type == "gff3"
                    && *role == AssetRole::Annotation
                    && name.as_deref() == Some("fixture-track")
            }),
            "committed log should resolve to the annotation asset metadata: {committed_assets:?}"
        );
    }

    #[test]
    fn test_connect_branch_restores_clean_status_after_reopen() {
        let temp_dir = tempdir().expect("should create temporary repo directory");
        let db_path = temp_dir.path().join("default.db");
        let conn = db::get_connection(&db_path).expect("should open graph database");

        Collection::create(&conn, "main-collection").expect("should insert graph row");
        commit_all(&conn, "initial commit").expect("should create initial commit");
        create_branch(&conn, "feature").expect("should create a feature branch");
        checkout(&conn, "feature").expect("should checkout feature branch");
        Sample::create(
            &conn,
            NewSample {
                name: "feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert feature sample");
        commit_all(&conn, "feature commit").expect("should commit feature branch graph change");
        checkout(&conn, "main").expect("should switch back to main");
        let clean_status = status_rows(&conn).expect("should query clean status");
        assert!(
            clean_status.is_empty(),
            "checkout back to main should leave a clean working tree before reopen: {clean_status:?}"
        );
        drop(conn);

        let reopened = db::get_connection(&db_path).expect("should reopen graph database");
        connect_branch(&reopened, "main").expect("should reconnect main branch state");
        let reopened_status = status_rows(&reopened).expect("should query reopened status");
        assert!(
            reopened_status.is_empty(),
            "reopening main should keep a clean working tree: {reopened_status:?}"
        );
    }

    #[test]
    fn test_checkout_branch_created_from_relative_ref_after_copy() {
        let temp_dir = tempdir().expect("should create temporary repo directory");
        let db_path = temp_dir.path().join("default.db");
        let conn = db::get_connection(&db_path).expect("should open graph database");

        Collection::create(&conn, "main-collection").expect("should insert initial collection");
        commit_all(&conn, "initial commit").expect("should create initial commit");
        Sample::create(
            &conn,
            NewSample {
                name: "feature-sample",
                is_reference: false,
            },
        )
        .expect("should insert sample on main");
        commit_all(&conn, "sample commit").expect("should create second commit");

        let copied_dir = tempdir().expect("should create copied repo directory");
        let copied_path = copied_dir.path().join("default.db");
        std::fs::copy(&db_path, &copied_path).expect("should copy graph database");

        let copied = db::get_connection(&copied_path).expect("should open copied graph database");
        connect_branch(&copied, "main").expect("should reconnect copied main branch");
        let copied_history = DoltHistoryStore::new(&copied);
        copied_history
            .create_branch(
                &BranchName("snapshot".to_string()),
                Some(&CommitRef("main~1".to_string())),
            )
            .expect("should create a snapshot branch at the prior main commit");
        copied_history
            .checkout_branch(&BranchName("snapshot".to_string()))
            .expect("should checkout the copied snapshot branch");

        let feature_sample_exists = copied
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM samples WHERE name = ?1)",
                ["feature-sample"],
                |row| row.get::<_, bool>(0),
            )
            .expect("should query copied reset sample state");
        assert!(
            !feature_sample_exists,
            "snapshot branch checkout should expose the prior commit state"
        );
    }
}

use std::collections::BTreeSet;
#[cfg(feature = "remote")]
use std::{fs, path::PathBuf};

use r#gen::{get_config_connection, get_connection_for_branch};
use gen_core::{DoltHashId, HashId, config::Workspace};
#[cfg(all(
    feature = "remote",
    feature = "browser-cloud",
    target_os = "emscripten"
))]
use gen_models::operations::{Remote as ModelRemote, RemoteBranch};
use gen_models::{
    block_group::BlockGroup,
    db::{DbContext, graph_write_transaction_behavior},
    errors::OperationError,
    history::{
        HistoryStore,
        dolt::{DoltHistoryStore, set_commit_author_email, set_commit_author_name},
    },
    operations::{Defaults, OperationSummary, commit_operation_summary, record_operation_summary},
    sample::Sample,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
#[cfg(feature = "remote")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rusqlite::Transaction;

use super::{
    block_group::PySequenceGraph,
    hash_id::PyHashId,
    sample::PySample,
    utils::{block_group_err_to_pyerr, listed, path_to_py_path, py_query, sqlite_err_to_pyerr},
};

mod alignment;
pub mod exports;
pub mod graph_ops;
pub mod history;
pub mod imports;
pub mod remote;
pub mod search;
pub mod stitch;
pub mod updates;

/// Copy a remote Gen repository to this computer and open it.
///
/// Parameters
/// ----------
/// url : str
///     Address of the remote repository, such as a GenHub repository URL.
/// path : str or os.PathLike, optional
///     Folder to clone into. It may be an empty folder, or one that only holds an empty ``.gen``
///     workspace, for example from an earlier ``Repository(path)``. Defaults to a folder named
///     after the remote repository in the current directory.
/// committer : str, optional
///     Name recorded on the operations you make in the clone.
/// email : str, optional
///     Email recorded on the operations you make in the clone.
///
/// Returns
/// -------
/// Repository
///     The cloned repository, with the remote registered as ``origin``.
///
/// Raises
/// ------
/// RuntimeError
///     If the remote cannot be reached or the destination is not empty.
///
/// Examples
/// --------
/// >>> repo = gen.clone("https://genhub.bio/namespace/plasmids", "plasmids")
/// >>> repo.branches
#[cfg(feature = "remote")]
#[gen_stub_pyfunction]
#[pyfunction(name = "clone")]
#[pyo3(signature = (url, path=None, committer=None, email=None))]
pub fn clone_repository(
    python: Python<'_>,
    url: &str,
    path: Option<PathBuf>,
    committer: Option<&str>,
    email: Option<&str>,
) -> PyResult<PyRepository> {
    let workspace = match path {
        Some(path) => Workspace::new(path),
        None => {
            let parent = Workspace::from_current_dir();
            let destination =
                r#gen::commands::remote::operations::clone_destination_path(&parent, url)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            Workspace::new(destination)
        }
    };
    discard_untouched_workspace(&workspace)?;
    python.detach(|| {
        r#gen::commands::clone::clone_to_workspace(url, &workspace)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    })?;
    let repository = PyRepository::open_workspace(workspace)?;
    repository.set_committer(committer, email)?;
    Ok(repository)
}

#[cfg(feature = "remote")]
const INITIALIZATION_OPERATION_COUNT: usize = 2;

/// Removes a destination's `.gen` directory when it is the only entry and holds no graph data or
/// operations, so agents that opened `Repository(path)` before cloning do not hit a spurious
/// "not an empty directory" error. Anything with content is left for the clone to reject.
#[cfg(feature = "remote")]
fn discard_untouched_workspace(workspace: &Workspace) -> PyResult<()> {
    let destination = workspace.base_dir();
    let Ok(mut entries) = fs::read_dir(destination) else {
        return Ok(());
    };
    let only_gen_dir = match (entries.next(), entries.next()) {
        (Some(Ok(entry)), None) => entry.file_name() == ".gen",
        _ => false,
    };
    if !only_gen_dir {
        return Ok(());
    }
    let untouched = {
        let repository = PyRepository::open_workspace(Workspace::new(destination))?;
        let conn = repository.context.graph().conn();
        let has_graphs = !BlockGroup::select(conn)
            .load()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .is_empty();
        // Initialization itself records the schema-migration and repository-init operations.
        let has_user_operations = DoltHistoryStore::new(conn)
            .log(Some(INITIALIZATION_OPERATION_COUNT + 1))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .len()
            > INITIALIZATION_OPERATION_COUNT;
        !has_graphs && !has_user_operations
    };
    if untouched {
        fs::remove_dir_all(destination.join(".gen"))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    }
    Ok(())
}

/// Records one graph operation in the connection's current transaction mode.
///
pub(crate) fn run_context_operation_write<F, T, M>(
    context: &DbContext,
    op: F,
    map_operation_error: M,
) -> PyResult<T>
where
    F: FnOnce(&DbContext) -> PyResult<(T, OperationSummary)>,
    M: FnOnce(OperationError) -> PyErr,
{
    let graph = context.graph().conn();
    if !graph.is_autocommit() {
        context.begin_savepoint().map_err(sqlite_err_to_pyerr)?;
        let result = (|| {
            let changes_before = graph.total_changes();
            let (value, operation_summary) = op(context)?;
            let changed = graph.total_changes() != changes_before;
            if changed {
                record_operation_summary(context, &operation_summary)
                    .map_err(map_operation_error)?;
            }
            Ok((value, changed))
        })();
        return match result {
            Ok((value, true)) => Ok(value),
            Ok((value, false)) => {
                context.rollback_savepoint().map_err(sqlite_err_to_pyerr)?;
                Ok(value)
            }
            Err(error) => {
                context.rollback_savepoint().map_err(|rollback_error| {
                    PyRuntimeError::new_err(format!(
                        "{error}; additionally failed to roll back the edit: {rollback_error}"
                    ))
                })?;
                Err(error)
            }
        };
    }

    // dolt_commit seals the SQL transaction after recording the operation. Keep
    // the guard alive until then so failures also roll back the graph mutations.
    let _transaction =
        Transaction::new_unchecked(graph, graph_write_transaction_behavior(context.workspace()))
            .map_err(sqlite_err_to_pyerr)?;
    let (value, operation_summary) = op(context)?;
    commit_operation_summary(context, &operation_summary).map_err(map_operation_error)?;

    Ok(value)
}

/// Runs one metadata or asset mutation in a savepoint.
pub(crate) fn run_context_savepoint_write<F, T>(
    context: &DbContext,
    operation: F,
) -> PyResult<(T, Option<DoltHashId>)>
where
    F: FnOnce() -> PyResult<(T, Option<OperationSummary>)>,
{
    let graph = context.graph().conn();
    let was_autocommit = graph.is_autocommit();
    let _transaction = if was_autocommit {
        Some(
            Transaction::new_unchecked(
                graph,
                graph_write_transaction_behavior(context.workspace()),
            )
            .map_err(sqlite_err_to_pyerr)?,
        )
    } else {
        None
    };
    context.begin_savepoint().map_err(sqlite_err_to_pyerr)?;
    let changes_before = graph.total_changes();
    match operation() {
        Ok((value, operation_summary)) => {
            if graph.total_changes() == changes_before {
                context.rollback_savepoint().map_err(sqlite_err_to_pyerr)?;
                return Ok((value, None));
            }
            let Some(operation_summary) = operation_summary else {
                context.rollback_savepoint().map_err(sqlite_err_to_pyerr)?;
                return Err(PyRuntimeError::new_err(
                    "a changed repository write has no operation summary",
                ));
            };

            if was_autocommit {
                match DoltHistoryStore::new_with_config(graph, context.config().conn())
                    .commit_all(&operation_summary.summary)
                {
                    Ok(commit_hash) => Ok((value, Some(commit_hash))),
                    Err(error) => {
                        let error = sqlite_err_to_pyerr(error);
                        if !graph.is_autocommit() {
                            context.rollback_savepoint().map_err(|rollback_error| {
                                PyRuntimeError::new_err(format!(
                                    "{error}; additionally failed to roll back the edit: {rollback_error}"
                                ))
                            })?;
                        }
                        Err(error)
                    }
                }
            } else {
                Ok((value, None))
            }
        }
        Err(error) => {
            context.rollback_savepoint().map_err(|rollback_error| {
                PyRuntimeError::new_err(format!(
                    "{error}; additionally failed to roll back the edit: {rollback_error}"
                ))
            })?;
            Err(error)
        }
    }
}

/// A Gen repository: sequence graphs, their history, branches and remotes.
///
/// ``Repository(path)`` opens the repository at ``path``, creating it if needed. Import sequences
/// with the ``import_*`` methods, which return the new `Sample` or `SequenceGraph`, then read and
/// edit them through those objects. Every import and edit is recorded as an `Operation`, so the
/// repository can list its history, branch, merge, reset and sync with remotes.
///
/// Parameters
/// ----------
/// path : str, optional
///     The workspace folder. Gen opens or creates ``.gen`` inside it. If omitted, Gen uses
///     the current directory, even when a parent directory already contains a repository.
/// committer : str, optional
///     Name recorded on the operations made through this object.
/// email : str, optional
///     Email recorded on the operations made through this object.
///
/// Examples
/// --------
/// >>> import gen
/// >>> repo = gen.Repository("my-project", committer="Ada", email="ada@example.org")
/// >>> sample = repo.import_fasta("reference.fa", sample="reference")
/// >>> graph = sample[0]
/// >>> repo.get_operations(limit=1)[0].message
#[gen_stub_pyclass]
#[pyclass(name = "Repository", unsendable)]
pub struct PyRepository {
    pub context: DbContext,
}

impl PyRepository {
    fn open_workspace(workspace: Workspace) -> PyResult<Self> {
        let gen_dir = workspace.ensure_gen_dir();
        let config_path = gen_dir.join("gen.db");
        let config_conn = get_config_connection(Some(config_path))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let intended_branch = Defaults::get_current_branch(&config_conn);
        let db_path = gen_dir.join("default.db");
        let graph_conn = get_connection_for_branch(db_path.clone(), intended_branch.as_deref())
            .map_err(|error| {
                PyRuntimeError::new_err(format!(
                    "Failed to open database '{}': {error}",
                    db_path.display()
                ))
            })?;

        Ok(Self {
            context: DbContext::new(workspace, graph_conn, config_conn)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
        })
    }

    /// Reopens the graph connection after orchestration performed work through another connection.
    #[cfg(feature = "remote")]
    pub(crate) fn refresh_graph_connection(&mut self) -> PyResult<()> {
        let intended_branch = Defaults::get_current_branch(self.context.config().conn());
        let graph_connection = r#gen::get_workspace_graph_connection_for_branch(
            self.context.workspace(),
            intended_branch.as_deref(),
        )
        .map_err(|error| {
            PyRuntimeError::new_err(format!("Failed to reopen graph database: {error}"))
        })?;
        self.context
            .set_graph(graph_connection)
            .map_err(sqlite_err_to_pyerr)?;
        Ok(())
    }

    pub(crate) fn get_default_collection(&self) -> String {
        Defaults::get(self.context.config().conn())
            .and_then(|d| d.collection_name)
            .unwrap_or_else(|| "default".to_string())
    }

    pub(crate) fn to_py_block_group(&self, bg: BlockGroup) -> PySequenceGraph {
        PySequenceGraph {
            id: bg.id,
            collection_name: bg.collection_name,
            sample_name: bg.sample_name,
            name: bg.name,
            context: Some(self.context.clone()),
        }
    }

    /// Sample views are scoped to a collection, even when the name is used elsewhere.
    fn sample_has_graphs(&self, collection_name: &str, sample_name: &str) -> PyResult<bool> {
        BlockGroup::select(self.context.graph().conn())
            .collection_name(collection_name)
            .sample_name(sample_name)
            .limit(1)
            .load()
            .map(|graphs| !graphs.is_empty())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// All block groups currently in `(collection, sample)`.
    pub(crate) fn block_groups_in_sample(
        &self,
        collection_name: &str,
        sample_name: &str,
    ) -> PySample {
        PySample::new(
            collection_name.to_string(),
            sample_name.to_string(),
            self.context.clone(),
        )
    }

    /// Look up a single block group by its deterministic (collection, sample, name) id.
    pub(crate) fn get_block_group(
        &self,
        collection_name: &str,
        sample_name: &str,
        name: &str,
    ) -> PyResult<PySequenceGraph> {
        Sample::get_block_groups(
            self.context.graph().conn(),
            collection_name,
            sample_name,
            None,
        )
        .into_iter()
        .find(|bg| bg.name == name)
        .map(|bg| self.to_py_block_group(bg))
        .ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "Block group '{}' not found in sample '{}'",
                name, sample_name
            ))
        })
    }

    /// Sets the Dolt commit identity for operations recorded from now on. It applies to this
    /// repository only, not to the `gen defaults` config, so it is set once at construction or
    /// clone.
    fn set_committer(&self, committer: Option<&str>, email: Option<&str>) -> PyResult<()> {
        if let Some(committer) = committer {
            if committer.is_empty() {
                return Err(PyValueError::new_err("committer must not be empty"));
            }
            set_commit_author_name(self.context.graph().conn(), committer)
                .map_err(sqlite_err_to_pyerr)?;
        }
        if let Some(email) = email {
            if email.is_empty() {
                return Err(PyValueError::new_err("email must not be empty"));
            }
            set_commit_author_email(self.context.graph().conn(), email)
                .map_err(sqlite_err_to_pyerr)?;
        }
        Ok(())
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRepository {
    /// Open the repository at ``path``, creating it if it does not exist.
    #[new]
    #[pyo3(signature = (path = Option::<String>::None, committer = None, email = None))]
    fn new(path: Option<String>, committer: Option<&str>, email: Option<&str>) -> PyResult<Self> {
        let workspace = match path {
            Some(path_str) => Workspace::new(path_str),
            None => Workspace::from_current_dir(),
        };

        let repository = Self::open_workspace(workspace)?;
        repository.set_committer(committer, email)?;
        Ok(repository)
    }

    /// Opens a GenHub graph directly through a scoped read capability, without cloning it.
    ///
    /// ``path`` holds local Gen configuration and the credential-free name of the registered graph
    /// VFS. The graph's bearer URL stays inside its connection owner for the lifetime of this
    /// repository. This entry point is available to the browser-cloud build.
    ///
    /// # Errors
    ///
    /// Raises `ValueError` if the workspace already contains a ``.gen`` directory, or
    /// `RuntimeError` if capability acquisition, graph opening, or branch selection fails.
    #[cfg(feature = "remote")]
    #[staticmethod]
    #[pyo3(signature = (repository_url, path, branch=None, committer=None, email=None))]
    fn open_remote_graph(
        python: Python<'_>,
        repository_url: &str,
        path: PathBuf,
        branch: Option<&str>,
        committer: Option<&str>,
        email: Option<&str>,
    ) -> PyResult<Self> {
        #[cfg(all(feature = "browser-cloud", target_os = "emscripten"))]
        {
            if path.join(".gen").exists() {
                return Err(PyValueError::new_err(
                    "open_remote_graph requires a workspace without an existing .gen directory",
                ));
            }
            let repository_url = repository_url.to_string();
            let branch = branch.map(str::to_string);
            let opened = python.detach(|| {
                r#gen::commands::remote::operations::open_browser_graph(
                    &repository_url,
                    branch.as_deref(),
                )
            });
            let opened = opened.map_err(PyRuntimeError::new_err)?;
            let anchor = opened.anchor;
            let graph = opened.graph;
            let workspace = Workspace::new(path)
                .with_graph_db_path_override(opened.graph_path)
                .with_asset_reader_source(opened.asset_reader_source);
            let gen_dir = workspace.ensure_gen_dir();
            let config_connection = get_config_connection(Some(gen_dir.join("gen.db")))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            ModelRemote::create(&config_connection, "origin", &opened.canonical_remote_url)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            Defaults::set_default_remote(&config_connection, Some("origin"))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            Defaults::set_current_branch(&config_connection, Some(&opened.branch))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            RemoteBranch::set_remote_validated(&config_connection, &opened.branch, Some("origin"))
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;

            let mut context = DbContext::new(workspace, graph, config_connection)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            context.set_graph_anchor(std::sync::Arc::new(std::sync::Mutex::new(anchor)));
            let repository = Self { context };
            repository.set_committer(committer, email)?;
            Ok(repository)
        }

        #[cfg(not(all(feature = "browser-cloud", target_os = "emscripten")))]
        {
            let _ = (python, repository_url, path, branch, committer, email);
            Err(PyRuntimeError::new_err(
                "open_remote_graph requires Gen's browser-cloud build",
            ))
        }
    }

    /// Path of the ``.gen`` folder that holds this repository's data.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "pathlib.Path", imports = ("pathlib")))]
    fn get_gen_dir(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        path_to_py_path(py, &self.context.workspace().ensure_gen_dir())
    }

    /// Path of the graph database file.
    #[getter(_db_path)]
    #[gen_stub(skip)]
    fn get_db_path(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let path = self
            .context
            .workspace()
            .graph_db_path()
            .unwrap_or_else(|_| self.context.workspace().ensure_gen_dir().join("default.db"));
        path_to_py_path(py, &path)
    }

    /// Pins lazy browser asset reads to a verified published branch and graph snapshot.
    ///
    /// Direct browser repositories use this when their published graph ref advances. It does not
    /// issue a network request; the next missing asset read obtains a transfer manifest for the
    /// selected immutable snapshot. Ordinary repositories without a direct source are unchanged.
    ///
    /// # Errors
    ///
    /// Raises `RuntimeError` if the branch/hash is invalid or the direct asset source has closed.
    #[cfg(feature = "remote")]
    fn set_browser_asset_source(&self, branch: &str, snapshot_hash: &str) -> PyResult<()> {
        if let Some(source) = self.context.workspace().asset_reader_source() {
            source
                .set_ref(branch, snapshot_hash)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        }
        Ok(())
    }

    /// Prevents future lazy reads from obtaining or renewing signed asset URLs.
    ///
    /// Ordinary repositories without a direct browser source are unchanged.
    #[cfg(feature = "remote")]
    fn clear_browser_asset_source(&self) {
        if let Some(source) = self.context.workspace().asset_reader_source() {
            source.close();
        }
    }

    /// Returns the provider, bucket, endpoint origin, and path style for browser asset URLs.
    ///
    /// This is only a storage identity hint for validating signed file URLs. Credentials and
    /// signed URLs remain owned by the graph and asset-reader connections.
    #[cfg(feature = "remote")]
    #[getter(_browser_asset_storage_scope)]
    #[gen_stub(skip)]
    fn browser_asset_storage_scope(&self) -> Option<(String, String, String, bool)> {
        self.context
            .workspace()
            .asset_reader_source()
            .and_then(|source| source.public_storage_scope())
            .map(|scope| {
                (
                    scope.bucket,
                    scope.origin,
                    scope.provider.as_str().to_string(),
                    scope.bucket_in_path,
                )
            })
    }

    // Raw database access

    /// Run raw SQL against the graph database. Low-level: prefer the editing and import APIs, which
    /// record operations.
    #[gen_stub(skip)]
    fn execute(&self, query: &str) -> PyResult<()> {
        self.context
            .graph()
            .conn()
            .execute(query, [])
            .map_err(sqlite_err_to_pyerr)?;
        Ok(())
    }

    /// Run raw SQL against the graph database and return rows. Low-level: prefer `graph.search()`,
    /// `graph.region()` and the typed getters.
    #[gen_stub(skip)]
    fn query(&self, py: Python<'_>, query: &str) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        py_query(py, self.context.graph().conn(), query)
    }

    // SequenceGraph queries

    /// The sequence graph with a given id.
    ///
    /// Use it to get a graph again from its `SequenceGraph.id`, for example in another thread,
    /// which needs its own `Repository`.
    ///
    /// Parameters
    /// ----------
    /// id : HashId or str
    ///     The graph's `HashId`, or its hex string.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The sequence graph.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``id`` is a string that is not a hex hash.
    /// RuntimeError
    ///     If no sequence graph has this id.
    fn get_sequence_graph(
        &self,
        #[gen_stub(override_type(type_repr = "HashId | str", imports = ()))] id: &Bound<'_, PyAny>,
    ) -> PyResult<PySequenceGraph> {
        let hash_id = match id.extract::<PyRef<PyHashId>>() {
            Ok(hash_id) => hash_id.gen_hash_id()?,
            Err(_) => HashId::try_from(id.extract::<&str>()?)
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        };
        let conn = self.context.graph().conn();
        let block_group =
            BlockGroup::get_by_id(conn, &hash_id, None).map_err(block_group_err_to_pyerr)?;
        Ok(self.to_py_block_group(block_group))
    }

    /// An existing sample, by name.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of the sample.
    /// collection : str, optional
    ///     Collection to look in. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The sample.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the sample has no sequence graphs in that collection. The message names any other
    ///     collections that have a sample of this name.
    ///
    /// See Also
    /// --------
    /// new_sample : Get an empty view before importing the first graph.
    ///
    /// Examples
    /// --------
    /// >>> chromosome = repo.get_sample("S288C")["chrI"]
    #[pyo3(signature = (name, collection=None))]
    fn get_sample(&self, name: &str, collection: Option<&str>) -> PyResult<PySample> {
        let collection = collection
            .map(str::to_string)
            .unwrap_or_else(|| self.get_default_collection());
        if !self.sample_has_graphs(&collection, name)? {
            let mut message =
                format!("sample '{name}' has no sequence graphs in collection '{collection}'");
            let elsewhere: BTreeSet<String> = self
                .samples()?
                .into_iter()
                .filter(|sample| sample.sample_name == name)
                .map(|sample| sample.collection_name)
                .collect();
            if !elsewhere.is_empty() {
                message.push_str(&format!(
                    "; pass collection= to use the one in: {}",
                    listed(elsewhere.iter().map(|collection| format!("'{collection}'")))
                ));
            }
            return Err(PyValueError::new_err(message));
        }
        Ok(self.block_groups_in_sample(&collection, name))
    }

    /// Return an empty sample view for a name with no graphs in this collection.
    ///
    /// This checks the name only when called. It writes nothing and reserves no name.
    /// Repeated calls before the first import return live views of the same sample.
    /// Once the sample holds a graph, use `get_sample` to look it up.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of the sample.
    /// collection : str, optional
    ///     Collection of the sample. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The sample.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``name`` is empty or the sample already has graphs in this collection.
    ///
    /// Examples
    /// --------
    /// >>> designs = repo.new_sample("designs")
    /// >>> for name, sequence in [("v1", "ATGAAA"), ("v2", "ATGCCC")]:
    /// ...     repo.import_sequence(sequence, name=name, sample=designs)
    /// >>> len(designs)
    /// 2
    #[pyo3(signature = (name, collection=None))]
    fn new_sample(&self, name: &str, collection: Option<&str>) -> PyResult<PySample> {
        if name.is_empty() {
            return Err(PyValueError::new_err("sample name must not be empty"));
        }
        let collection = collection
            .map(str::to_string)
            .unwrap_or_else(|| self.get_default_collection());
        if self.sample_has_graphs(&collection, name)? {
            return Err(PyValueError::new_err(format!(
                "sample '{name}' already has sequence graphs in collection '{collection}'. Use repo.get_sample() to access it"
            )));
        }
        Ok(self.block_groups_in_sample(&collection, name))
    }

    /// The sequence graphs in the repository, optionally filtered.
    ///
    /// With no arguments, every sequence graph of every sample and collection is returned.
    ///
    /// Parameters
    /// ----------
    /// name : str, optional
    ///     Keep only graphs with this name, such as a chromosome name.
    /// sample : str or Sample, optional
    ///     Keep only graphs of this sample.
    /// collection : str, optional
    ///     Keep only graphs of this collection.
    ///
    /// Returns
    /// -------
    /// list of SequenceGraph
    ///     The matching sequence graphs.
    ///
    /// Examples
    /// --------
    /// >>> chr1_in_every_sample = repo.get_sequence_graphs(name="chr1")
    #[pyo3(signature = (name=None, sample=None, collection=None))]
    fn get_sequence_graphs(
        &self,
        name: Option<&str>,
        #[gen_stub(override_type(type_repr = "str | Sample | None", imports = ()))] sample: Option<
            &Bound<'_, PyAny>,
        >,
        collection: Option<&str>,
    ) -> PyResult<Vec<PySequenceGraph>> {
        let (sample_name, sample_collection) = match sample {
            Some(sample) => match sample.extract::<PyRef<PySample>>() {
                Ok(sample) => (
                    Some(sample.sample_name.clone()),
                    Some(sample.collection_name.clone()),
                ),
                Err(_) => (Some(sample.extract::<String>()?), None),
            },
            None => (None, None),
        };
        let collection = collection.map(str::to_string).or(sample_collection);
        let conn = self.context.graph().conn();
        Ok(BlockGroup::select(conn)
            .load()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .into_iter()
            .filter(|bg| {
                name.is_none_or(|name| bg.name == name)
                    && sample_name
                        .as_ref()
                        .is_none_or(|sample| bg.sample_name == *sample)
                    && collection
                        .as_ref()
                        .is_none_or(|collection| bg.collection_name == *collection)
            })
            .map(|bg| self.to_py_block_group(bg))
            .collect())
    }

    /// Every sample in the repository that holds at least one sequence graph.
    #[getter]
    fn samples(&self) -> PyResult<Vec<PySample>> {
        let conn = self.context.graph().conn();
        let mut samples: Vec<PySample> = Vec::new();
        for bg in BlockGroup::select(conn)
            .load()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
        {
            let py_bg = self.to_py_block_group(bg);
            if !samples.iter().any(|sample| {
                sample.collection_name == py_bg.collection_name
                    && sample.sample_name == py_bg.sample_name
            }) {
                samples.push(PySample::new(
                    py_bg.collection_name.clone(),
                    py_bg.sample_name.clone(),
                    self.context.clone(),
                ));
            }
        }
        Ok(samples)
    }
}

#[cfg(test)]
mod python_tests {
    use std::{
        ffi::{CStr, c_char, c_int, c_void},
        fs, ptr,
    };

    use r#gen::test_helpers::{TestContext, setup_gen_on_disk};
    use gen_models::{
        collection::Collection,
        db::DbContext,
        history::{HistoryStore, dolt::DoltHistoryStore},
        operations::{OperationInfo, OperationSummary},
    };
    use pyo3::{PyTypeInfo, exceptions::PyRuntimeError, prelude::*, py_run};
    use tempfile::tempdir;

    #[cfg(all(unix, feature = "remote"))]
    use crate::python_api::repository::clone_repository;
    use crate::python_api::repository::{PyRepository, run_context_operation_write};

    fn make_repo(py: Python<'_>) -> (TestContext, Py<PyRepository>) {
        let ctx = setup_gen_on_disk();
        let repository = Py::new(
            py,
            PyRepository {
                context: ctx.db_context().clone(),
            },
        )
        .unwrap();
        (ctx, repository)
    }

    fn write_fasta(
        dir: &tempfile::TempDir,
        name: &str,
        seq_name: &str,
        sequence: &str,
    ) -> std::path::PathBuf {
        let path = dir.path().join(name);
        fs::write(&path, format!(">{seq_name}\n{sequence}\n")).unwrap();
        path
    }

    fn write_collection(context: &DbContext, name: &str, message: &str) -> PyResult<()> {
        run_context_operation_write(
            context,
            |context| {
                Collection::create(context.graph().conn(), name)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                Ok((
                    (),
                    OperationSummary::new(
                        OperationInfo {
                            files: vec![],
                            description: "test write".to_string(),
                        },
                        message.to_string(),
                    ),
                ))
            },
            |error| PyRuntimeError::new_err(error.to_string()),
        )
    }

    unsafe extern "C" fn deny_dolt_commit(
        _user_data: *mut c_void,
        action: c_int,
        _first_argument: *const c_char,
        second_argument: *const c_char,
        _database: *const c_char,
        _trigger: *const c_char,
    ) -> c_int {
        let is_dolt_commit = action == rusqlite::ffi::SQLITE_FUNCTION
            && !second_argument.is_null()
            && unsafe { CStr::from_ptr(second_argument) }.to_bytes() == b"dolt_commit";
        if is_dolt_commit {
            rusqlite::ffi::SQLITE_DENY
        } else {
            rusqlite::ffi::SQLITE_OK
        }
    }

    #[test]
    fn test_failed_commit_rolls_back_write_and_reuses_connection() {
        Python::initialize();
        Python::attach(|python| {
            let (_test_context, py_repository) = make_repo(python);
            let repository = py_repository.borrow(python);
            let context = &repository.context;
            let graph = context.graph().conn();
            let head_before = DoltHistoryStore::new(graph)
                .current_head()
                .expect("should read HEAD before the test write");
            let authorizer_result = unsafe {
                rusqlite::ffi::sqlite3_set_authorizer(
                    graph.handle(),
                    Some(deny_dolt_commit),
                    ptr::null_mut(),
                )
            };
            assert_eq!(
                authorizer_result,
                rusqlite::ffi::SQLITE_OK,
                "the authorizer should reject only Dolt commits"
            );

            let rejected_write = write_collection(context, "rejected-collection", "rejected write");

            let authorizer_result = unsafe {
                rusqlite::ffi::sqlite3_set_authorizer(graph.handle(), None, ptr::null_mut())
            };
            assert_eq!(
                authorizer_result,
                rusqlite::ffi::SQLITE_OK,
                "the authorizer should be removed"
            );
            let error = rejected_write.expect_err("should reject the Dolt commit");
            assert!(
                error.to_string().contains("not authorized"),
                "the write should return the commit failure: {error}"
            );
            assert!(
                graph.is_autocommit(),
                "the failed write should close its transaction"
            );
            assert_eq!(
                Collection::all(graph)
                    .expect("should read collections after the failed write")
                    .iter()
                    .filter(|collection| collection.name == "rejected-collection")
                    .count(),
                0,
                "the failed commit should roll back the collection"
            );
            assert_eq!(
                DoltHistoryStore::new(graph)
                    .current_head()
                    .expect("should read HEAD after the failed write"),
                head_before,
                "a rejected commit should leave HEAD unchanged"
            );

            write_collection(context, "recovered-collection", "recovered write")
                .expect("should reuse the connection for the next write");
            assert!(
                Collection::all(graph)
                    .expect("should read collections after the next write")
                    .iter()
                    .any(|collection| collection.name == "recovered-collection"),
                "the next write should commit successfully"
            );
            assert_ne!(
                DoltHistoryStore::new(graph)
                    .current_head()
                    .expect("should read HEAD after the successful write"),
                head_before,
                "the next write should advance HEAD"
            );
        });
    }

    #[test]
    fn test_repository_creation() {
        Python::initialize();
        Python::attach(|py| {
            let tmp_dir = tempdir().unwrap();
            // Escape backslashes so a Windows path (e.g. `C:\Users\...`) survives
            // interpolation into a double-quoted Python string literal; otherwise
            // Python reads `\U...` as a truncated unicode escape.
            let path = tmp_dir.path().to_str().unwrap().replace('\\', "\\\\");
            let repository = PyRepository::type_object(py);
            py_run!(
                py,
                repository,
                &format!(
                    r#"
                    repo = repository("{path}")
                    assert hasattr(repo, "gen_dir")
                    assert hasattr(repo, "_db_path")
                    "#
                )
            );
        });
    }

    #[cfg(all(unix, feature = "remote"))]
    #[test]
    fn test_clone_returns_open_repository() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, source) = make_repo(py);
            let fasta_dir = tempdir().unwrap();
            let fasta = write_fasta(&fasta_dir, "test.fa", "chr1", "ACGTACGT");
            source
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();
            let source_root = source.borrow(py).context.workspace().repo_root().unwrap();
            drop(source);

            let destination_parent = tempdir().unwrap();
            let destination = destination_parent.path().join("clone");
            let remote_url = format!("file://{}", source_root.display());
            let cloned = clone_repository(py, &remote_url, Some(destination), None, None)
                .expect("should clone and open repository");

            let block_groups = cloned.get_sequence_graphs(None, None, None).unwrap();
            assert_eq!(
                block_groups.len(),
                1,
                "clone should contain the source sequence graph"
            );
            assert_eq!(
                block_groups[0].name, "chr1",
                "clone should preserve the source sequence graph name"
            );
        });
    }

    #[test]
    fn test_import_fasta_creates_block_group() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGT");

            py_repo
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();

            let block_groups = py_repo
                .borrow(py)
                .get_sequence_graphs(None, None, None)
                .unwrap();
            assert_eq!(block_groups.len(), 1);
            assert_eq!(block_groups[0].name, "chr1");
        });
    }

    #[test]
    fn test_import_fasta_accepts_explicit_fai_and_gzi_keywords() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGT");
            let fasta = fasta.to_str().unwrap().replace('\\', "\\\\");
            let fai = dir
                .path()
                .join("missing.fai")
                .to_str()
                .unwrap()
                .replace('\\', "\\\\");
            let gzi = dir
                .path()
                .join("missing.gzi")
                .to_str()
                .unwrap()
                .replace('\\', "\\\\");

            py_run!(
                py,
                py_repo,
                &format!(
                    r#"
                    try:
                        py_repo.import_fasta("{fasta}", sample="fai", fai="{fai}")
                    except RuntimeError as error:
                        assert "could not read supplied FAI index" in str(error), str(error)
                    else:
                        raise AssertionError("explicit FAI path should be read")

                    try:
                        py_repo.import_fasta("{fasta}", sample="gzi", gzi="{gzi}")
                    except RuntimeError as error:
                        assert "GZI index can only be used" in str(error), str(error)
                    else:
                        raise AssertionError("explicit GZI path should be validated")
                    "#
                )
            );
        });
    }

    #[test]
    fn test_import_fasta_duplicate_gives_specific_error() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGT");
            let path = fasta.to_str().unwrap().to_string();

            py_repo
                .borrow(py)
                .import_fasta(path.clone(), Some("test".to_string()), None, None, None)
                .unwrap();

            let err = match py_repo.borrow(py).import_fasta(
                path,
                Some("test".to_string()),
                None,
                None,
                None,
            ) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("expected duplicate import to fail"),
            };
            assert!(
                err.contains("already exist"),
                "Expected 'already exist' in error: {err}"
            );
        });
    }

    #[test]
    fn test_import_sequence_returns_graph_and_builds_sample_in_a_loop() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            py_run!(
                py,
                py_repo,
                r#"
                first = py_repo.import_sequence("ACGTACGT", "chr1", sample="wt")
                assert first.name == "chr1" and first.sample.name == "wt"
                wt = next(sample for sample in py_repo.samples if sample.name == "wt")
                second = py_repo.import_sequence("TTTT", "chr2", sample=wt)
                assert second.sample.name == "wt"
                third = py_repo.import_sequence("GGGG", "chr3", sample="wt")
                samples = {sample.name: sample for sample in py_repo.samples}
                assert sorted(graph.name for graph in samples["wt"]) == ["chr1", "chr2", "chr3"]
                other = py_repo.import_sequence("GGGG", "chrA", sample="other")
                assert len(py_repo.get_sequence_graphs()) == 4
                for not_a_sample in (42, first):
                    try:
                        py_repo.import_sequence("ACGT", "x", sample=not_a_sample)
                    except TypeError as error:
                        assert "sample must be" in str(error), str(error)
                    else:
                        raise AssertionError(f"expected TypeError for {not_a_sample!r}")
                "#
            );
        });
    }

    #[test]
    fn test_import_sequence_rejects_bad_input() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            py_run!(
                py,
                py_repo,
                r#"
                for args, message in [
                    (("ACGT",), "name is required"),
                    (("ACGT", ""), "must not be empty"),
                    (("", "chr1"), "is empty"),
                    ((42, "chr1"), "must be a string"),
                ]:
                    try:
                        py_repo.import_sequence(*args)
                    except ValueError as error:
                        assert message in str(error), str(error)
                    else:
                        raise AssertionError(f"expected ValueError for {args!r}")
                assert len(py_repo.get_sequence_graphs(None, None, None)) == 0
                "#
            );
        });
    }

    #[test]
    fn test_import_sequence_duplicate_gives_specific_error() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            py_run!(
                py,
                py_repo,
                r#"
                py_repo.import_sequence("ACGT", "chr1", sample="a")
                try:
                    py_repo.import_sequence("ACGT", "chr1", sample="a")
                except RuntimeError as error:
                    assert "already exist" in str(error), str(error)
                else:
                    raise AssertionError("expected duplicate import to fail")
                "#
            );
        });
    }

    #[test]
    fn test_import_sequence_reusing_a_name_with_new_contents_fails() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            py_run!(
                py,
                py_repo,
                r#"
                py_repo.import_sequence("ACGT", "chr1", sample="a")
                try:
                    py_repo.import_sequence("TTTT", "chr1", sample="a")
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("expected reusing a name in a sample to fail")
                assert len(py_repo.get_sequence_graphs(None, None, None)) == 1
                "#
            );
        });
    }

    #[test]
    fn test_import_sequence_circular_and_reference() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            py_run!(
                py,
                py_repo,
                r#"
                graph = py_repo.import_sequence("ACGTAC", "plasmid", circular=True)
                assert graph.name == "plasmid"
                reference = py_repo.import_reference_sequence("GGCC", "ref", name="ring", circular=True)
                assert reference.name == "ring" and reference.sample.name == "ref"
                try:
                    py_repo.import_reference_sequence("TTTT", "ref", name="ring")
                except RuntimeError as error:
                    assert "already exists" in str(error), str(error)
                else:
                    raise AssertionError("expected reusing a name in a reference sample to fail")
                "#
            );
        });
    }

    #[test]
    fn test_search_finds_exact_match() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGTACGT");

            py_repo
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();

            let hits = py_repo.borrow(py).search("ACGT", None, "dna").unwrap();
            assert!(!hits.is_empty(), "Expected at least one match for 'ACGT'");
            assert_eq!(hits.len(), 1);
            let (_, loci) = &hits[0];
            assert!(!loci.is_empty(), "Expected at least one locus for 'ACGT'");
        });
    }

    #[test]
    fn test_search_no_match() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGTACGT");

            py_repo
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();

            let hits = py_repo.borrow(py).search("ZZZZ", None, "dna").unwrap();
            assert!(hits.is_empty(), "Expected no matches for 'ZZZZ'");
        });
    }

    #[test]
    fn test_build_index_creates_file() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGTACGT");

            py_repo
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();

            let block_groups = py_repo
                .borrow(py)
                .get_sequence_graphs(None, None, None)
                .unwrap();
            let bg = &block_groups[0];

            py_repo.borrow(py).build_index("dna", 4).unwrap();

            let index_dir = py_repo
                .borrow(py)
                .context
                .workspace()
                .ensure_gen_dir()
                .join("search_index");
            let index_file = index_dir.join(format!("{}.bin", bg.id));
            assert!(
                index_file.exists(),
                "Index file should exist after build_index"
            );
        });
    }

    #[test]
    fn test_search_with_index_finds_match() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGTACGT");

            py_repo
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();

            py_repo.borrow(py).build_index("dna", 4).unwrap();
            let hits = py_repo.borrow(py).search("ACGT", None, "dna").unwrap();
            assert!(!hits.is_empty(), "Expected match when searching with index");
        });
    }

    #[test]
    fn test_clear_index_removes_file() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGTACGT");

            py_repo
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();

            let block_groups = py_repo
                .borrow(py)
                .get_sequence_graphs(None, None, None)
                .unwrap();
            let bg = &block_groups[0];

            py_repo.borrow(py).build_index("dna", 4).unwrap();
            let index_dir = py_repo
                .borrow(py)
                .context
                .workspace()
                .ensure_gen_dir()
                .join("search_index");
            let index_file = index_dir.join(format!("{}.bin", bg.id));
            assert!(index_file.exists(), "Index should exist before clear");

            py_repo.borrow(py).clear_index(None).unwrap();
            assert!(
                !index_file.exists(),
                "Index should be gone after clear_index"
            );
        });
    }

    #[test]
    fn test_blockgroup_build_and_clear_index() {
        Python::initialize();
        Python::attach(|py| {
            let (_context, py_repo) = make_repo(py);
            let dir = tempdir().unwrap();
            let fasta = write_fasta(&dir, "test.fa", "chr1", "ACGTACGTACGT");

            py_repo
                .borrow(py)
                .import_fasta(
                    fasta.to_str().unwrap().to_string(),
                    Some("test".to_string()),
                    None,
                    None,
                    None,
                )
                .unwrap();

            let block_groups = py_repo
                .borrow(py)
                .get_sequence_graphs(None, None, None)
                .unwrap();
            let bg = &block_groups[0];
            let bg_id = bg.id;

            let index_dir = py_repo
                .borrow(py)
                .context
                .workspace()
                .ensure_gen_dir()
                .join("search_index");
            let index_file = index_dir.join(format!("{}.bin", bg_id));

            bg.build_index("protein", 4).unwrap();
            assert!(
                index_file.exists(),
                "Index should exist after PySequenceGraph::build_index"
            );

            bg.clear_index().unwrap();
            assert!(
                !index_file.exists(),
                "Index should be gone after PySequenceGraph::clear_index"
            );
        });
    }
}

use std::{
    fs::{self, File},
    io::copy,
    path::PathBuf,
};

use flate2::read::MultiGzDecoder;
use gen_core::{BranchName, CommitRef, DoltHashId, config::Workspace};
use gen_models::{
    assets::{AssetRef, Assets, OperationLog},
    db::{DbContext, graph_write_transaction_behavior},
    errors::{AddFilesOperationError, FileAdditionError, OperationError},
    history::{
        HistoryEntry, HistoryStore,
        dolt::{DoltBranchRow, DoltHistoryStore, branch_exists, branch_rows, get_branch, hash_of},
    },
    operations::{OperationFile, RemoteBranch, add_files_operation},
};
use pyo3::{
    exceptions::{PyFileExistsError, PyFileNotFoundError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyAny,
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use super::{PyRepository, run_context_savepoint_write};
use crate::python_api::{
    hash_id::PyHashId,
    jupyter_widget::{PyGraphController, Renderer, WidgetOptions, build_widget},
    utils::{absolute_path, path_to_py_path},
};

fn history_err_to_pyerr(error: impl ToString) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn add_files_err_to_pyerr(path: &str, error: AddFilesOperationError) -> PyErr {
    match error {
        AddFilesOperationError::OperationError(OperationError::NoChanges) => {
            PyRuntimeError::new_err(format!("'{path}': this file is already in the repository"))
        }
        AddFilesOperationError::FileAdditionError(FileAdditionError::FileNotFound(missing)) => {
            PyFileNotFoundError::new_err(missing)
        }
        other => PyRuntimeError::new_err(format!("Failed to add '{path}': {other}")),
    }
}

/// A branch of the repository's history.
///
/// A branch is a line of operations that can be edited independently of other branches, then
/// merged. Get branches from `Repository.branches`, `Repository.current_branch`,
/// `Repository.create_branch` or `Repository.checkout`. Methods that take a branch accept either a
/// `Branch` or its name. ``str(branch)`` is its name.
///
/// Examples
/// --------
/// >>> repo.current_branch.name
/// 'main'
#[gen_stub_pyclass]
#[pyclass(name = "Branch", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyBranch {
    /// Branch name.
    #[pyo3(get)]
    pub name: String,
    pub head: DoltHashId,
    /// Name of the remote this branch tracks, or ``None``.
    #[pyo3(get)]
    pub remote: Option<String>,
    /// Whether this branch is checked out.
    #[pyo3(get)]
    pub is_current: bool,
    /// Whether the branch has changes that are not committed yet, such as inside a transaction.
    #[pyo3(get)]
    pub dirty: bool,
}

impl PyBranch {
    fn from_row(
        row: DoltBranchRow,
        current_branch: Option<&BranchName>,
        remote: Option<String>,
    ) -> Self {
        Self {
            is_current: current_branch.is_some_and(|branch| branch.0 == row.name),
            name: row.name,
            head: row.hash,
            remote,
            dirty: row.dirty,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyBranch {
    /// Hash of the newest operation on the branch.
    #[getter]
    fn head(&self) -> PyHashId {
        PyHashId::from_dolt(self.head)
    }

    fn __str__(&self) -> &str {
        &self.name
    }

    fn __repr__(&self) -> String {
        format!(
            "Branch(name={:?}, head={:?}, current={})",
            self.name,
            self.head.to_string(),
            self.is_current
        )
    }
}

/// One recorded change in the repository's history, such as an import or an edit.
///
/// Get operations from `Repository.get_operations`. Pass one, or its `id`, to `Repository.reset`,
/// `Repository.apply` or `Repository.create_branch`.
///
/// Examples
/// --------
/// >>> for operation in repo.get_operations(limit=5):
/// ...     print(operation.date, operation.message)
#[gen_stub_pyclass]
#[pyclass(name = "Operation", from_py_object)]
#[derive(Clone)]
pub struct PyOperation {
    pub id: DoltHashId,
    pub parent_id: Option<DoltHashId>,
    /// Name of the person who made the operation.
    #[pyo3(get)]
    pub committer: String,
    /// Email of the person who made the operation.
    #[pyo3(get)]
    pub email: String,
    /// When the operation was recorded, as ``"YYYY-MM-DD HH:MM:SS"``.
    #[pyo3(get)]
    pub date: String,
    /// The operation's message, such as the ``message`` given to an edit.
    #[pyo3(get)]
    pub message: String,
    /// Whether this is the newest operation of the branch.
    #[pyo3(get)]
    pub is_head: bool,
}

/// A group of changes that is recorded as one operation, or discarded.
///
/// Start one with `Repository.transaction` or `SequenceGraph.transaction`. Imports and edits made
/// while it is open are not recorded one by one. Leaving a ``with`` block normally commits them as
/// a single operation, and leaving it with an exception discards them. Outside a ``with`` block,
/// call `commit` or `rollback` yourself.
///
/// The operation's message is the one given to `commit`, otherwise the one given when the
/// transaction started, otherwise the messages of the changes it holds, one per line.
///
/// Transactions can be nested. An inner transaction only commits into the outer one, and only the
/// outermost commit records an operation. While a transaction is open, methods that would return an
/// operation hash, such as `Repository.import_annotations`, return ``None``.
///
/// Examples
/// --------
/// >>> with repo.transaction("Swap the promoter") as transaction:
/// ...     replacement = graph.replace((promoter.start, promoter.end), new_promoter)
/// ...     graph.add_annotation(replacement.locus, "pTet")
/// >>> transaction = repo.transaction()
/// >>> graph.delete((graph[4], graph[7]))
/// >>> transaction.rollback()  # nothing is recorded
#[gen_stub_pyclass]
#[pyclass(name = "Transaction", unsendable)]
pub struct PyTransaction {
    context: DbContext,
    outermost: Option<bool>,
    message: Option<String>,
}

impl PyTransaction {
    pub(crate) fn new(context: DbContext, message: Option<String>) -> PyResult<Self> {
        let outermost = context.begin_transaction().map_err(history_err_to_pyerr)?;
        Ok(Self {
            context,
            outermost: Some(outermost),
            message,
        })
    }
}

impl Drop for PyTransaction {
    fn drop(&mut self) {
        if let Some(is_outermost) = self.outermost.take() {
            let _ = self.context.rollback_transaction(is_outermost);
        }
    }
}

impl From<HistoryEntry> for PyOperation {
    fn from(entry: HistoryEntry) -> Self {
        Self {
            id: entry.commit_hash,
            parent_id: entry.parent_hash,
            committer: entry.committer,
            email: entry.email,
            date: entry.date,
            message: entry.message,
            is_head: entry.is_head,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyOperation {
    /// Hash identifying this operation.
    #[getter]
    fn id(&self) -> PyHashId {
        PyHashId::from_dolt(self.id)
    }

    /// Hash of the operation before this one, or ``None`` for the first operation.
    #[getter]
    fn parent_id(&self) -> Option<PyHashId> {
        self.parent_id.map(PyHashId::from_dolt)
    }

    fn __str__(&self) -> String {
        self.id.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "Operation(id={:?}, message={:?})",
            self.id.to_string(),
            self.message
        )
    }

    fn __hash__(&self, python: Python<'_>) -> PyResult<isize> {
        Bound::new(python, PyHashId::from_dolt(self.id))?.hash()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<PyOperation>>()
            .is_ok_and(|other| other.id == self.id)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTransaction {
    /// Return this transaction, for use in a ``with`` block.
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Commit the transaction, or roll it back if the block raised an exception.
    fn __exit__(
        &mut self,
        exception_type: Option<&Bound<'_, PyAny>>,
        _exception: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if let Some(is_outermost) = self.outermost {
            if exception_type.is_none() {
                self.commit(None)?;
            } else {
                self.outermost.take();
                self.context
                    .rollback_transaction(is_outermost)
                    .map_err(history_err_to_pyerr)?;
            }
        }
        Ok(false)
    }

    /// Discard the changes made in this transaction.
    ///
    /// In a nested transaction only the inner changes are discarded, and the outer transaction
    /// stays open.
    fn rollback(&mut self) -> PyResult<()> {
        let is_outermost = self
            .outermost
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("transaction is not active"))?;
        self.context
            .rollback_transaction(is_outermost)
            .map_err(history_err_to_pyerr)?;
        Ok(())
    }

    /// Undo the most recent change made in the transaction.
    ///
    /// Returns
    /// -------
    /// bool
    ///     Whether there was a change to undo.
    fn undo(&self) -> PyResult<bool> {
        self.context.undo_savepoint().map_err(history_err_to_pyerr)
    }

    /// Record the changes made in this transaction.
    ///
    /// The outermost transaction records them as one operation. An inner transaction passes its
    /// changes to the transaction around it.
    ///
    /// Parameters
    /// ----------
    /// message : str, optional
    ///     Message for the recorded operation.
    ///
    /// Returns
    /// -------
    /// Operation or None
    ///     The recorded operation, or ``None`` for an inner transaction or one without changes.
    #[pyo3(signature = (message=None))]
    fn commit(&mut self, message: Option<&str>) -> PyResult<Option<PyOperation>> {
        let is_outermost = self
            .outermost
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("transaction is not active"))?;
        let history_store = DoltHistoryStore::new_with_config(
            self.context.graph().conn(),
            self.context.config().conn(),
        );
        let operation_hash = self
            .context
            .commit_transaction(is_outermost, || match message.or(self.message.as_deref()) {
                Some(message) => history_store.commit_all(message),
                None => {
                    let messages = OperationLog::get_working_messages(self.context.graph().conn())?;
                    let default_message = if messages.is_empty() {
                        "Update repository".to_string()
                    } else {
                        messages.join("\n")
                    };
                    history_store.commit_all(&default_message)
                }
            })
            .map_err(history_err_to_pyerr)?;
        match operation_hash {
            Some(_) => history_store
                .log(Some(1))
                .map_err(history_err_to_pyerr)?
                .into_iter()
                .next()
                .map(|entry| Some(PyOperation::from(entry)))
                .ok_or_else(|| PyRuntimeError::new_err("committed operation was not found")),
            None => Ok(None),
        }
    }
}

/// A file stored in the repository, such as notes, a protocol or an imported FASTA or GenBank file.
///
/// Add one with `Repository.add_file`, and list them with `Repository.get_assets` or
/// `Repository.get_working_assets`. The content is stored once inside ``.gen`` under a hashed name,
/// and text files are kept compressed, so use `save_as` to get a readable copy under the name you
/// choose. ``str(asset)`` is its name.
///
/// Examples
/// --------
/// >>> asset = repo.add_file("protocol.md", message="Add the cloning protocol")
/// >>> asset.save_as("protocol-copy.md")
#[gen_stub_pyclass]
#[pyclass(name = "Asset", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PyAsset {
    asset: AssetRef,
    workspace: Workspace,
}

impl PyAsset {
    fn new(asset: AssetRef, context: &DbContext) -> Self {
        Self {
            asset,
            workspace: context.workspace().clone(),
        }
    }

    fn stored_path(&self) -> PyResult<PathBuf> {
        self.asset
            .versioned_store_path(&self.workspace)
            .map_err(|error| match error {
                FileAdditionError::FileNotFound(path) => PyFileNotFoundError::new_err(format!(
                    "the stored copy of this asset is not on disk ({path}); fetch or pull to download it"
                )),
                other => PyRuntimeError::new_err(other.to_string()),
            })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyAsset {
    /// Hash of the file's contents.
    #[getter]
    fn id(&self) -> PyHashId {
        PyHashId::new(self.asset.id)
    }

    /// The file's original name, or ``None`` if it is not known.
    #[getter]
    fn name(&self) -> Option<String> {
        self.asset.name.clone()
    }

    /// Repository-relative path used for this asset in the materialized workspace, including
    /// parent directories. Unlike `name`, it identifies the checked-out file in the
    /// workspace; `path` continues to identify the archived copy inside ``.gen``.
    #[getter]
    fn logical_path(&self) -> Option<&str> {
        self.asset.logical_path.as_deref()
    }

    /// The asset's recorded size in bytes, if known.
    #[getter]
    fn size(&self) -> Option<i64> {
        self.asset.size
    }

    /// The time this asset reference was recorded, in nanoseconds since the Unix epoch.
    #[getter]
    fn created_on(&self) -> i64 {
        self.asset.created_on
    }

    /// Whether the archived bytes are BGZF encoded and must be decoded for logical content.
    #[getter]
    fn archive_needs_decode(&self) -> bool {
        self.asset.materialized_checksum.is_some()
    }

    /// Where the stored copy is inside ``.gen``.
    ///
    /// The file name is a hash and the contents may be compressed, so use `save_as` for a copy you
    /// can read and share, and treat this copy as read-only.
    ///
    /// Raises
    /// ------
    /// FileNotFoundError
    ///     If the contents have not been downloaded to this repository yet.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "pathlib.Path", imports = ("pathlib")))]
    fn path(&self, python: Python<'_>) -> PyResult<Py<PyAny>> {
        path_to_py_path(python, &self.stored_path()?)
    }

    /// Write a readable copy of the file.
    ///
    /// Parameters
    /// ----------
    /// destination : str or os.PathLike
    ///     Path to write to. If it is a folder, the copy is named after `name`. Relative paths are
    ///     resolved against the current working directory.
    /// overwrite : bool, default False
    ///     Replace an existing file.
    ///
    /// Returns
    /// -------
    /// pathlib.Path
    ///     Path of the copy.
    ///
    /// Raises
    /// ------
    /// FileExistsError
    ///     If the destination exists and ``overwrite`` is not set.
    #[pyo3(signature = (destination, *, overwrite=false))]
    #[gen_stub(override_return_type(type_repr = "pathlib.Path", imports = ("pathlib")))]
    fn save_as(
        &self,
        python: Python<'_>,
        #[gen_stub(override_type(type_repr = "str | os.PathLike[str]", imports = ("os")))]
        destination: PathBuf,
        overwrite: bool,
    ) -> PyResult<Py<PyAny>> {
        let source = self.stored_path()?;
        let target = if destination.is_dir() {
            let name = self.asset.name.as_deref().ok_or_else(|| {
                PyValueError::new_err("this asset has no name; give save_as() a file path")
            })?;
            destination.join(name)
        } else {
            destination
        };
        if target.exists() && !overwrite {
            return Err(PyFileExistsError::new_err(format!(
                "{} already exists; pass overwrite=True to replace it",
                target.display()
            )));
        }
        // Text inputs are archived as BGZF; a recorded materialized checksum means the stored bytes
        // differ from the original file, so restore the original bytes for the user.
        let saved = if self.asset.materialized_checksum.is_some() {
            File::open(&source)
                .and_then(|file| copy(&mut MultiGzDecoder::new(file), &mut File::create(&target)?))
        } else {
            fs::copy(&source, &target)
        };
        saved.map_err(|error| PyRuntimeError::new_err(format!("Failed to save asset: {error}")))?;
        path_to_py_path(python, &target)
    }

    fn __str__(&self) -> String {
        self.asset.id.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "Asset(id={:?}, name={:?})",
            self.asset.id.to_string(),
            self.asset.name
        )
    }

    fn __hash__(&self, python: Python<'_>) -> PyResult<isize> {
        Bound::new(python, PyHashId::new(self.asset.id))?.hash()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<PyAsset>>()
            .is_ok_and(|other| other.asset.id == self.asset.id)
    }
}

pub(super) fn branch_name(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(branch) = value.extract::<PyRef<'_, PyBranch>>() {
        Ok(branch.name.clone())
    } else {
        value.extract::<String>()
    }
}

fn operation_ref(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(operation) = value.extract::<PyRef<'_, PyOperation>>() {
        Ok(operation.id.to_string())
    } else if let Ok(hash_id) = value.extract::<PyRef<'_, PyHashId>>() {
        Ok(hash_id.__str__())
    } else {
        value.extract::<String>()
    }
}

fn resolve_existing_operation(
    history_store: &impl HistoryStore,
    reference: &str,
) -> PyResult<DoltHashId> {
    let commit_hash = history_store
        .resolve_operation_hash(&CommitRef(reference.to_string()))
        .map_err(history_err_to_pyerr)?;
    if !history_store
        .commit_exists(&commit_hash)
        .map_err(history_err_to_pyerr)?
    {
        return Err(PyValueError::new_err(format!(
            "operation '{reference}' not found"
        )));
    }
    Ok(commit_hash)
}

impl PyRepository {
    fn branch_from_row(&self, row: DoltBranchRow, current_branch: Option<&BranchName>) -> PyBranch {
        let remote = if row.remote.is_empty() {
            RemoteBranch::get_remote(self.context.config().conn(), &row.name)
        } else {
            Some(row.remote.clone())
        };
        PyBranch::from_row(row, current_branch, remote)
    }

    fn find_branch(&self, name: &str) -> PyResult<PyBranch> {
        let row = get_branch(self.context.graph().conn(), name)
            .map_err(history_err_to_pyerr)?
            .ok_or_else(|| PyRuntimeError::new_err(format!("branch '{name}' not found")))?;
        let current_branch = DoltHistoryStore::new(self.context.graph().conn())
            .current_branch()
            .map_err(history_err_to_pyerr)?;
        Ok(self.branch_from_row(row, current_branch.as_ref()))
    }

    fn head_operation(&self) -> PyResult<PyOperation> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        history_store
            .log(Some(1))
            .map_err(history_err_to_pyerr)?
            .into_iter()
            .next()
            .map(PyOperation::from)
            .ok_or_else(|| PyRuntimeError::new_err("repository has no operations"))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRepository {
    /// Start a transaction, to record several changes as one operation.
    ///
    /// Parameters
    /// ----------
    /// message : str, optional
    ///     Message for the recorded operation.
    ///
    /// Returns
    /// -------
    /// Transaction
    ///     The open transaction, also usable as a context manager.
    ///
    /// Examples
    /// --------
    /// >>> with repo.transaction("Import the strain collection"):
    /// ...     for path in ["strain1.fa", "strain2.fa"]:
    /// ...         repo.import_fasta(path, sample=path.removesuffix(".fa"))
    #[pyo3(signature = (message=None))]
    fn transaction(&self, message: Option<String>) -> PyResult<PyTransaction> {
        PyTransaction::new(self.context.clone(), message)
    }

    /// Resolves a Dolt ref, including a remote-tracking ref, to its immutable commit hash.
    ///
    /// Remote-tracking refs are not returned by `branches`. Use the fully qualified form,
    /// such as ``refs/remotes/origin/main``, to distinguish one from a local branch with the same
    /// shorthand name. The returned hash stays fixed even when the ref later advances.
    ///
    /// # Errors
    ///
    /// Raises `RuntimeError` when Dolt cannot resolve the provided ref.
    fn resolve_ref(&self, reference: &str) -> PyResult<PyHashId> {
        let conn = self.context.graph().conn();
        if let Some(remote_ref) = reference.strip_prefix("refs/remotes/") {
            let remote_ref = format!("remotes/{remote_ref}");
            conn.query_row(
                "SELECT hash FROM dolt_remote_branches WHERE name = ?1",
                [&remote_ref],
                |row| row.get(0),
            )
            .map(PyHashId::from_dolt)
            .map_err(history_err_to_pyerr)
        } else {
            hash_of(conn, reference)
                .map(PyHashId::from_dolt)
                .map_err(history_err_to_pyerr)
        }
    }

    /// Every branch of the repository, ordered by name.
    ///
    /// Returns
    /// -------
    /// list of Branch
    ///     The branches, including the one checked out.
    #[getter]
    fn branches(&self) -> PyResult<Vec<PyBranch>> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let current_branch = history_store
            .current_branch()
            .map_err(history_err_to_pyerr)?;
        branch_rows(self.context.graph().conn())
            .map_err(history_err_to_pyerr)
            .map(|rows| {
                rows.into_iter()
                    .map(|row| self.branch_from_row(row, current_branch.as_ref()))
                    .collect()
            })
    }

    /// The checked-out branch, or ``None`` if there is none.
    #[getter]
    fn current_branch(&self) -> PyResult<Option<PyBranch>> {
        self.branches()
            .map(|branches| branches.into_iter().find(|branch| branch.is_current))
    }

    /// Create a branch, without switching to it.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name of the new branch.
    /// start : str or HashId or Operation, optional
    ///     Operation to start the branch at. Defaults to the newest operation of the current
    ///     branch.
    ///
    /// Returns
    /// -------
    /// Branch
    ///     The new branch.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If a branch of this name already exists.
    ///
    /// See Also
    /// --------
    /// checkout : Switch to a branch, optionally creating it.
    #[pyo3(signature = (name, start=None))]
    fn create_branch(
        &self,
        name: &str,
        #[gen_stub(override_type(type_repr = "str | HashId | Operation | None", imports = ()))]
        start: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyBranch> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let start_ref = start.map(operation_ref).transpose()?.map(CommitRef);
        history_store
            .create_branch(&BranchName(name.to_string()), start_ref.as_ref())
            .map_err(history_err_to_pyerr)?;
        self.find_branch(name)
    }

    /// Delete a branch.
    ///
    /// Parameters
    /// ----------
    /// branch : str or Branch
    ///     The branch to delete.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the branch does not exist or is checked out.
    fn delete_branch(
        &self,
        #[gen_stub(override_type(type_repr = "str | Branch", imports = ()))] branch: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<()> {
        let name = branch_name(branch)?;
        DoltHistoryStore::new(self.context.graph().conn())
            .delete_branch(&BranchName(name))
            .map_err(history_err_to_pyerr)
    }

    /// Switch to a branch, optionally creating it first.
    ///
    /// Parameters
    /// ----------
    /// branch : str or Branch
    ///     The branch to switch to.
    /// create : bool, default False
    ///     Create the branch first, at the newest operation or at ``start``.
    /// exist_ok : bool, default False
    ///     With ``create``, switch to the branch if it already exists instead of raising.
    /// start : str or HashId or Operation, optional
    ///     With ``create``, the operation to start the new branch at. It cannot be combined with an
    ///     existing branch.
    /// materialize_assets : bool, default True
    ///     Restore asset files into the workspace when checking out the branch.
    ///
    /// Returns
    /// -------
    /// Branch
    ///     The checked-out branch.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the branch does not exist and ``create`` is not set, or exists and ``exist_ok`` is
    ///     not set.
    ///
    /// Examples
    /// --------
    /// >>> repo.checkout("golden-gate-site", create=True)
    /// >>> graph.replace((site.start, site.end), "GGTCTC")
    /// >>> repo.checkout("main")
    /// >>> repo.merge("golden-gate-site")
    #[pyo3(signature = (branch, *, create=false, exist_ok=false, start=None, materialize_assets=true))]
    fn checkout(
        &self,
        #[gen_stub(override_type(type_repr = "str | Branch", imports = ()))] branch: &Bound<
            '_,
            PyAny,
        >,
        create: bool,
        exist_ok: bool,
        #[gen_stub(override_type(type_repr = "str | HashId | Operation | None", imports = ()))]
        start: Option<&Bound<'_, PyAny>>,
        materialize_assets: bool,
    ) -> PyResult<PyBranch> {
        let name = branch_name(branch)?;
        let already_exists =
            branch_exists(self.context.graph().conn(), &name).map_err(history_err_to_pyerr)?;
        let start_hash = match start {
            Some(_) if !create => {
                return Err(PyValueError::new_err(
                    "start can only be used when create=True",
                ));
            }
            Some(_) if already_exists => {
                return Err(PyValueError::new_err(format!(
                    "branch '{name}' already exists; start can only be used for a new branch"
                )));
            }
            Some(start) => {
                let reference = operation_ref(start)?;
                let history_store = DoltHistoryStore::new(self.context.graph().conn());
                Some(resolve_existing_operation(&history_store, &reference)?)
            }
            None => None,
        };
        if create && already_exists && !exist_ok {
            return Err(PyRuntimeError::new_err(format!(
                "branch '{name}' already exists; use checkout('{name}') to switch to it, or pass exist_ok=True"
            )));
        }
        if create && !already_exists {
            let history_store = DoltHistoryStore::new(self.context.graph().conn());
            let start_ref = start_hash.as_ref().map(|hash| CommitRef(hash.to_string()));
            history_store
                .create_branch(&BranchName(name.clone()), start_ref.as_ref())
                .map_err(history_err_to_pyerr)?;
        }
        r#gen::commands::checkout::execute_with_asset_materialization(
            self.context.graph().conn(),
            self.context.config().conn(),
            self.context.workspace(),
            None,
            Some(&name),
            materialize_assets,
        )
        .map_err(history_err_to_pyerr)?;
        self.find_branch(&name)
    }

    /// The history of a branch, newest operation first.
    ///
    /// Parameters
    /// ----------
    /// branch : str or Branch, optional
    ///     The branch to list. Defaults to the current branch.
    /// limit : int, optional
    ///     Return at most this many operations.
    ///
    /// Returns
    /// -------
    /// list of Operation
    ///     The operations.
    #[pyo3(signature = (branch=None, limit=None))]
    fn get_operations(
        &self,
        #[gen_stub(override_type(type_repr = "str | Branch | None", imports = ()))] branch: Option<
            &Bound<'_, PyAny>,
        >,
        limit: Option<usize>,
    ) -> PyResult<Vec<PyOperation>> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let entries = match branch {
            Some(branch) => history_store
                .log_for_ref(&CommitRef(branch_name(branch)?), limit)
                .map_err(history_err_to_pyerr)?,
            None => history_store.log(limit).map_err(history_err_to_pyerr)?,
        };
        Ok(entries.into_iter().map(PyOperation::from).collect())
    }

    /// The files stored on a branch.
    ///
    /// Parameters
    /// ----------
    /// branch : str or Branch, optional
    ///     The branch to list. Defaults to the current branch.
    ///
    /// Returns
    /// -------
    /// list of Asset
    ///     The committed files.
    #[pyo3(signature = (branch=None))]
    fn get_assets(
        &self,
        #[gen_stub(override_type(type_repr = "str | Branch | None", imports = ()))] branch: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Vec<PyAsset>> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let name = match branch {
            Some(branch) => branch_name(branch)?,
            None => {
                history_store
                    .current_branch()
                    .map_err(history_err_to_pyerr)?
                    .ok_or_else(|| PyRuntimeError::new_err("repository has no current branch"))?
                    .0
            }
        };
        let assets = Assets::get_branch_assets(self.context.graph().conn(), &name)
            .map_err(history_err_to_pyerr)?;
        Ok(assets
            .into_values()
            .map(|asset| PyAsset::new(asset, &self.context))
            .collect())
    }

    /// The files stored on the current branch, including those added or replaced but not committed
    /// yet.
    ///
    /// Inside a `transaction`, files added since it started are only listed here.
    ///
    /// Returns
    /// -------
    /// list of Asset
    ///     The files.
    fn get_working_assets(&self) -> PyResult<Vec<PyAsset>> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let branch = history_store
            .current_branch()
            .map_err(history_err_to_pyerr)?
            .ok_or_else(|| PyRuntimeError::new_err("repository has no current branch"))?;
        let mut assets = Assets::get_branch_assets(self.context.graph().conn(), &branch.0)
            .map_err(history_err_to_pyerr)?;
        let mut pending_assets = Assets::get_added_working_assets(self.context.graph().conn())
            .map_err(history_err_to_pyerr)?;
        // Match the committed materialized view's timestamp and ID tie-breaking order.
        pending_assets.sort_by(|left, right| {
            left.created_on
                .cmp(&right.created_on)
                .then_with(|| right.id.cmp(&left.id))
        });
        for asset in pending_assets {
            if !asset.uri.starts_with("file://") {
                continue;
            }
            if let Some(logical_path) = asset.logical_path.as_ref() {
                assets.retain(|_, current| current.logical_path.as_ref() != Some(logical_path));
            }
            assets.insert(asset.id, asset);
        }
        Ok(assets
            .into_values()
            .map(|asset| PyAsset::new(asset, &self.context))
            .collect())
    }

    /// Store a file in the repository, as its own operation.
    ///
    /// The file is kept as it is, not imported as sequence data. Use it for notes, protocols, plate
    /// maps or any other file that belongs with the sequences. `Asset.save_as` writes a readable
    /// copy under a name you choose. Adding an unchanged file again fails unless
    /// ``allow_no_changes=True``, which returns the existing asset.
    ///
    /// Parameters
    /// ----------
    /// filename : str or os.PathLike
    ///     Path of the file. Relative paths are resolved against the current working directory.
    /// message : str, optional
    ///     Message for the recorded operation.
    /// allow_no_changes : bool, optional
    ///     Return the existing asset when its content is already stored.
    ///
    /// Returns
    /// -------
    /// Asset
    ///     The stored file.
    ///
    /// Raises
    /// ------
    /// FileNotFoundError
    ///     If there is no file at ``filename``.
    /// RuntimeError
    ///     If the same file is already stored and ``allow_no_changes`` is false.
    #[pyo3(signature = (filename, message=None, *, allow_no_changes=false))]
    fn add_file(
        &self,
        #[gen_stub(override_type(type_repr = "str | os.PathLike[str]", imports = ("os")))]
        filename: PathBuf,
        message: Option<&str>,
        allow_no_changes: bool,
    ) -> PyResult<PyAsset> {
        let filename = absolute_path(&filename)?;
        let path = filename
            .to_str()
            .ok_or_else(|| PyValueError::new_err("filename must be valid UTF-8"))?;
        if !filename.is_file() {
            return Err(PyFileNotFoundError::new_err(format!("no file at '{path}'")));
        }
        let file = OperationFile::new(path);
        let asset_name = file.filename.clone();
        let (asset_ref, _) =
            run_context_savepoint_write(&self.context, || {
                match add_files_operation(&self.context, &[file], message) {
                    Ok(operation_summary) => {
                        let asset_ref = operation_summary
                            .prepared_asset_refs
                            .as_ref()
                            .ok_or_else(|| {
                                PyRuntimeError::new_err(
                                    "the added file was not recorded as an asset",
                                )
                            })?
                            .iter()
                            .find(|asset| asset.name.as_deref() == Some(asset_name.as_str()))
                            .cloned()
                            .ok_or_else(|| {
                                PyRuntimeError::new_err(
                                    "the added file was not recorded as an asset",
                                )
                            })?;
                        Ok((asset_ref, Some(operation_summary)))
                    }
                    Err(AddFilesOperationError::OperationError(OperationError::NoChanges))
                        if allow_no_changes =>
                    {
                        let connection = self.context.graph().conn();
                        let mut assets = Assets::get_added_working_assets(connection)
                            .map_err(history_err_to_pyerr)?;
                        let history_store = DoltHistoryStore::new(connection);
                        let branch = history_store
                            .current_branch()
                            .map_err(history_err_to_pyerr)?
                            .ok_or_else(|| {
                                PyRuntimeError::new_err("repository has no current branch")
                            })?;
                        assets.extend(
                            Assets::get_branch_assets(connection, &branch.0)
                                .map_err(history_err_to_pyerr)?
                                .into_values(),
                        );
                        let asset_ref = assets
                            .into_iter()
                            .filter(|asset| asset.name.as_deref() == Some(asset_name.as_str()))
                            .max_by_key(|asset| asset.created_on)
                            .ok_or_else(|| {
                                PyRuntimeError::new_err(
                                    "the existing file was not recorded as an asset",
                                )
                            })?;
                        Ok((asset_ref, None))
                    }
                    Err(error) => Err(add_files_err_to_pyerr(path, error)),
                }
            })?;
        Ok(PyAsset::new(asset_ref, &self.context))
    }

    /// Merge another branch into the current branch.
    ///
    /// Parameters
    /// ----------
    /// branch : str or Branch
    ///     The branch to merge in.
    ///
    /// Returns
    /// -------
    /// Operation
    ///     The newest operation of the current branch after the merge.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the branch does not exist or the merge has conflicts.
    fn merge(
        &self,
        #[gen_stub(override_type(type_repr = "str | Branch", imports = ()))] branch: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<PyOperation> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let name = branch_name(branch)?;
        // Direct graph views reserve the write transaction before reading; local workspaces keep
        // their previous deferred transaction behavior through the shared policy helper.
        self.context
            .graph()
            .conn()
            .with_transaction_behavior(
                graph_write_transaction_behavior(self.context.workspace()),
                || history_store.merge(&CommitRef(name)),
            )
            .map_err(|error| r#gen::history::history_action_error("Merge", &error))
            .map_err(history_err_to_pyerr)?;
        self.head_operation()
    }

    /// Apply one operation, such as an edit from another branch, to the current branch.
    ///
    /// Parameters
    /// ----------
    /// operation : str or HashId or Operation
    ///     The operation to apply.
    ///
    /// Returns
    /// -------
    /// Operation
    ///     The newest operation of the current branch afterwards.
    fn apply(
        &self,
        #[gen_stub(override_type(type_repr = "str | HashId | Operation", imports = ()))] operation: &Bound<'_, PyAny>,
    ) -> PyResult<PyOperation> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let reference = operation_ref(operation)?;
        let commit_hash = resolve_existing_operation(&history_store, &reference)?;
        history_store
            .cherry_pick(&commit_hash)
            .map_err(|error| r#gen::history::history_action_error("Apply", &error))
            .map_err(history_err_to_pyerr)?;
        self.head_operation()
    }

    /// Move the current branch back to an earlier operation, discarding the operations after it.
    ///
    /// Parameters
    /// ----------
    /// operation : str or HashId or Operation
    ///     The operation to return to.
    ///
    /// Returns
    /// -------
    /// Operation
    ///     The operation the branch now ends at.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the operation cannot be found.
    ///
    /// Examples
    /// --------
    /// >>> before = repo.get_operations(limit=1)[0]
    /// >>> graph.delete((graph[4], graph[7]))
    /// >>> repo.reset(before)  # the deletion is gone
    fn reset(
        &self,
        #[gen_stub(override_type(type_repr = "str | HashId | Operation", imports = ()))] operation: &Bound<'_, PyAny>,
    ) -> PyResult<PyOperation> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let reference = operation_ref(operation)?;
        let target = resolve_existing_operation(&history_store, &reference)?;
        history_store
            .reset_hard(&CommitRef(target.to_string()))
            .map_err(|error| history_err_to_pyerr(format!("Operation reset failed: {error}")))?;
        self.head_operation()
    }

    /// Plot changes introduced by a committed operation relative to its first parent.
    /// Pass a base ref to show the changes since the merge base of the two revisions.
    /// Page through changed graphs or use ``renderer="image"`` for the first page as a PNG.
    #[pyo3(signature = (query, base=None, *, rows=None, cols=None, renderer=None, scale=2))]
    fn plot_diff(
        &self,
        #[gen_stub(override_type(type_repr = "str | HashId | Operation", imports = ()))]
        query: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "str | HashId | Operation | None", imports = ()))]
        base: Option<&Bound<'_, PyAny>>,
        rows: Option<u32>,
        cols: Option<u32>,
        #[gen_stub(override_type(type_repr = "typing.Literal['text', 'image', 'widget'] | None", imports = ("typing")))]
        renderer: Option<&str>,
        scale: usize,
    ) -> PyResult<Py<PyAny>> {
        let py = query.py();
        let base = base.map(operation_ref).transpose()?;
        let controller = PyGraphController::for_revision(
            &self.context,
            &operation_ref(query)?,
            base.as_deref(),
        )?;
        build_widget(
            py,
            Py::new(py, controller)?,
            WidgetOptions {
                rows,
                cols,
                renderer: Renderer::resolve(py, renderer)?,
                scale,
                colors: None,
                go_to: None,
            },
            &[],
        )
    }
}

#[cfg(test)]
mod tests {
    use gen_core::HashId;
    #[cfg(feature = "remote")]
    use gen_core::config::Workspace;
    #[cfg(feature = "remote")]
    use gen_models::history::dolt::hash_of;
    use gen_models::{
        assets::{AssetRef, AssetRole},
        collection::Collection,
        history::{HistoryStore, dolt::DoltHistoryStore},
    };
    use pyo3::{IntoPyObject as _, Py, Python, types::PyAnyMethods as _};
    #[cfg(feature = "remote")]
    use tempfile::tempdir;

    use super::{PyAsset, PyRepository};
    #[cfg(feature = "remote")]
    use crate::python_api::repository::clone_repository;

    fn make_repository() -> (r#gen::test_helpers::TestContext, PyRepository) {
        let context = r#gen::test_helpers::setup_gen_on_disk();
        let repository = PyRepository {
            context: context.db_context().clone(),
        };
        (context, repository)
    }

    #[cfg(feature = "remote")]
    fn commit_collection(repository: &PyRepository, name: &str) {
        Collection::create(repository.context.graph().conn(), name)
            .expect("should create collection");
        DoltHistoryStore::new(repository.context.graph().conn())
            .commit_all(&format!("add {name}"))
            .expect("should commit collection");
    }

    #[test]
    fn test_branch_merge_and_reset_workflow() {
        Python::initialize();
        Python::attach(|python| {
            let (_context, repository) = make_repository();
            Collection::create(repository.context.graph().conn(), "base")
                .expect("should create base collection");
            DoltHistoryStore::new(repository.context.graph().conn())
                .commit_all("base operation")
                .expect("should commit base operation");
            let base_operation = repository
                .get_operations(None, None)
                .expect("should list base operation")
                .remove(0);

            let feature = repository
                .create_branch("feature", None)
                .expect("should create feature branch");
            assert!(!feature.is_current, "new branch should not be current");
            let feature_object = Py::new(python, feature).expect("should create Python branch");
            let checked_out = repository
                .checkout(
                    feature_object.bind(python).as_any(),
                    false,
                    false,
                    None,
                    true,
                )
                .expect("should checkout Branch object");
            assert!(
                checked_out.is_current,
                "checked-out branch should be current"
            );

            Collection::create(repository.context.graph().conn(), "feature")
                .expect("should create feature collection");
            DoltHistoryStore::new(repository.context.graph().conn())
                .commit_all("feature operation")
                .expect("should commit feature operation");
            let feature_operations = repository
                .get_operations(Some(feature_object.bind(python).as_any()), None)
                .expect("should list operations for Branch object");
            assert_eq!(
                feature_operations[0].message, "feature operation",
                "feature history should start with its operation"
            );

            let main = "main"
                .into_pyobject(python)
                .expect("should create Python branch name");
            repository
                .checkout(main.as_any(), false, false, None, true)
                .expect("should checkout branch name");
            assert!(
                Collection::all(repository.context.graph().conn())
                    .expect("should list collections")
                    .iter()
                    .all(|collection| collection.name != "feature"),
                "main should not contain feature state before merge"
            );

            let merged = repository
                .merge(feature_object.bind(python).as_any())
                .expect("should merge Branch object");
            assert!(merged.is_head, "merge result should describe HEAD");
            assert!(
                Collection::all(repository.context.graph().conn())
                    .expect("should list collections")
                    .iter()
                    .any(|collection| collection.name == "feature"),
                "merge should bring feature state into main"
            );

            let base_operation_object =
                Py::new(python, base_operation).expect("should create Python operation");
            let reset = repository
                .reset(base_operation_object.bind(python).as_any())
                .expect("should reset to Operation object");
            assert_eq!(
                reset.message, "base operation",
                "reset result should describe the selected operation"
            );
            assert!(
                Collection::all(repository.context.graph().conn())
                    .expect("should list collections")
                    .iter()
                    .all(|collection| collection.name != "feature"),
                "reset should restore graph state from the selected operation"
            );
        });
    }

    #[test]
    fn test_asset_size_and_creation_time_are_read_only_python_properties() {
        Python::initialize();
        Python::attach(|python| {
            let (_context, repository) = make_repository();
            let created_on = 1_790_000_000_123_456_789;
            let asset_ref = AssetRef {
                id: HashId([1; 16]),
                uri: "file:///reference.fa".to_string(),
                file_type: "fasta".to_string(),
                checksum: None,
                size: Some(42),
                role: AssetRole::Input,
                logical_path: Some("reference.fa".to_string()),
                name: Some("reference.fa".to_string()),
                created_on,
                upstream_asset_ref_id: None,
                materialized_checksum: None,
            };
            let asset = Py::new(python, PyAsset::new(asset_ref, &repository.context))
                .expect("should create Python asset");
            let asset = asset.bind(python);

            assert_eq!(
                asset
                    .getattr("size")
                    .expect("should read asset size")
                    .extract::<Option<i64>>()
                    .expect("should convert asset size"),
                Some(42),
                "the asset size should be exposed without reading its bytes"
            );
            assert_eq!(
                asset
                    .getattr("created_on")
                    .expect("should read asset creation time")
                    .extract::<i64>()
                    .expect("should convert asset creation time"),
                created_on,
                "asset timestamps should retain their stored nanosecond precision"
            );
            assert!(
                asset.setattr("size", 43).is_err(),
                "asset metadata should remain read-only"
            );
        });
    }

    #[cfg(feature = "remote")]
    #[test]
    fn test_resolve_ref_pins_remote_head_after_pull_with_local_edits() {
        Python::initialize();
        Python::attach(|python| {
            let remote_dir = tempdir().expect("should create remote directory");
            let remote_repository = PyRepository::open_workspace(Workspace::new(remote_dir.path()))
                .expect("should initialize remote repository");
            commit_collection(&remote_repository, "base");

            let local_parent = tempdir().expect("should create local parent directory");
            let local_path = local_parent.path().join("local");
            let remote_url = format!("file://{}", remote_dir.path().display());
            let mut local_repository =
                clone_repository(python, &remote_url, Some(local_path), None, None)
                    .expect("should clone remote repository");

            let tracking_ref = "refs/remotes/origin/main";
            let initial_remote_hash = hash_of(remote_repository.context.graph().conn(), "main")
                .expect("should resolve initial remote head");
            assert_eq!(
                local_repository
                    .resolve_ref(tracking_ref)
                    .expect("should resolve the canonical tracking ref")
                    .__str__(),
                initial_remote_hash.to_string(),
                "the initial tracking ref should name the cloned remote head"
            );

            commit_collection(&local_repository, "local-only");
            let local_only_hash = hash_of(local_repository.context.graph().conn(), "HEAD")
                .expect("should resolve local-only commit");
            local_repository
                .create_branch("origin/main", None)
                .expect("should create a local branch that collides with shorthand remote name");
            assert_eq!(
                gen_models::history::dolt::branch_hash(
                    local_repository.context.graph().conn(),
                    "origin/main",
                )
                .expect("should read the colliding local branch")
                .expect("should find the colliding local branch"),
                local_only_hash,
                "the local shorthand collision should point to local work"
            );

            commit_collection(&remote_repository, "remote-only");
            let published_hash = hash_of(remote_repository.context.graph().conn(), "main")
                .expect("should resolve newly published remote head");

            r#gen::commands::remote::operations::execute_pull_with_assets(
                local_repository.context.workspace(),
                None,
                None,
                false,
            )
            .expect("should pull graph history without assets");
            local_repository
                .refresh_graph_connection()
                .expect("should refresh the graph after pull");

            assert_eq!(
                local_repository
                    .resolve_ref(tracking_ref)
                    .expect("should resolve the advanced canonical tracking ref")
                    .__str__(),
                published_hash.to_string(),
                "pull should advance the tracking ref to the published remote head"
            );
            assert_eq!(
                gen_models::history::dolt::branch_hash(
                    local_repository.context.graph().conn(),
                    "origin/main",
                )
                .expect("should read the colliding local branch after pull")
                .expect("should find the colliding local branch after pull"),
                local_only_hash,
                "pull should leave the same-named local branch unchanged"
            );
            assert_ne!(
                hash_of(local_repository.context.graph().conn(), "HEAD",)
                    .expect("should resolve the merged local head"),
                published_hash,
                "the local head should retain local edits independently of the remote head"
            );
        });
    }
}

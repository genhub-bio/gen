#[cfg(feature = "remote")]
use core::fmt::Display;

use gen_models::{
    history::{HistoryStore as _, dolt::DoltHistoryStore},
    operations::{Defaults, Remote as ModelRemote, RemoteBranch},
};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyAny};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use super::PyRepository;
#[cfg(feature = "remote")]
use super::history::branch_name;

/// Another copy of the repository to push changes to and pull changes from.
///
/// Add one with `Repository.add_remote` and list them with `Repository.remotes`. Methods that take
/// a remote accept either a `Remote` or its name. ``str(remote)`` is its name.
#[gen_stub_pyclass]
#[pyclass(name = "Remote", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyRemote {
    /// Name of the remote, such as ``"origin"``.
    #[pyo3(get)]
    pub name: String,
    /// Address of the remote.
    #[pyo3(get)]
    pub url: String,
}

impl From<ModelRemote> for PyRemote {
    fn from(remote: ModelRemote) -> Self {
        Self {
            name: remote.name,
            url: remote.url,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRemote {
    fn __str__(&self) -> &str {
        &self.name
    }

    fn __repr__(&self) -> String {
        format!("Remote(name={:?}, url={:?})", self.name, self.url)
    }
}

fn remote_name(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(remote) = value.extract::<PyRef<'_, PyRemote>>() {
        Ok(remote.name.clone())
    } else {
        value.extract::<String>()
    }
}

fn optional_remote_name(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<String>> {
    value.map(remote_name).transpose()
}

#[cfg(feature = "remote")]
fn optional_branch_name(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<String>> {
    value.map(branch_name).transpose()
}

impl PyRepository {
    /// Refreshes the live graph connection even when a partially completed remote workflow fails.
    #[cfg(feature = "remote")]
    fn finish_remote_operation(
        &mut self,
        action: &str,
        operation_result: Result<(), impl Display>,
    ) -> PyResult<()> {
        let refresh_result = self.refresh_graph_connection();
        match (operation_result, refresh_result) {
            (Ok(()), refresh_result) => refresh_result,
            (Err(error), Ok(())) => Err(PyRuntimeError::new_err(error.to_string())),
            (Err(error), Err(refresh_error)) => Err(PyRuntimeError::new_err(format!(
                "{action} failed: {error}; the repository connection also could not be refreshed: {refresh_error}"
            ))),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRepository {
    /// Every configured remote, ordered by name.
    #[getter(remotes)]
    fn get_remotes(&self) -> Vec<PyRemote> {
        ModelRemote::list_all(self.context.config().conn())
            .into_iter()
            .map(PyRemote::from)
            .collect()
    }

    /// The remote that `push`, `pull` and `fetch` use when none is given and the branch tracks
    /// none, or ``None``.
    #[getter]
    fn default_remote(&self) -> PyResult<Option<PyRemote>> {
        Defaults::get_default_remote(self.context.config().conn())
            .map(|name| ModelRemote::get_by_name(self.context.config().conn(), &name))
            .transpose()
            .map(|remote| remote.map(PyRemote::from))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Add a remote.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Name to refer to the remote by, such as ``"origin"``.
    /// url : str
    ///     Address of the remote: an HTTP(S) or SSH URL, such as a GenHub repository, or a local
    ///     folder.
    ///
    /// Returns
    /// -------
    /// Remote
    ///     The new remote.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the URL is not valid or a remote of this name exists.
    ///
    /// Examples
    /// --------
    /// >>> repo.add_remote("origin", "https://genhub.bio/namespace/plasmids")
    /// >>> repo.set_default_remote("origin")
    /// >>> repo.push()
    fn add_remote(&self, name: &str, url: &str) -> PyResult<PyRemote> {
        ModelRemote::create(self.context.config().conn(), name, url)
            .map(PyRemote::from)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Remove a remote, and stop branches from tracking it.
    ///
    /// Parameters
    /// ----------
    /// remote : str or Remote
    ///     The remote to remove.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If there is no such remote.
    fn remove_remote(
        &self,
        #[gen_stub(override_type(type_repr = "str | Remote", imports = ()))] remote: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<()> {
        let name = remote_name(remote)?;
        r#gen::commands::remote::remove_remote(self.context.config().conn(), &name)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Set the remote used when none is given and the branch tracks none.
    ///
    /// Parameters
    /// ----------
    /// remote : str or Remote, optional
    ///     The new default remote. Omit it to clear the default.
    #[pyo3(signature = (remote=None))]
    fn set_default_remote(
        &self,
        #[gen_stub(override_type(type_repr = "str | Remote | None", imports = ()))] remote: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<()> {
        let remote = optional_remote_name(remote)?;
        Defaults::set_default_remote(self.context.config().conn(), remote.as_deref())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Make the current branch track a remote, or stop tracking one.
    ///
    /// Parameters
    /// ----------
    /// remote : str or Remote, optional
    ///     The remote to track. Omit it to stop tracking.
    #[pyo3(signature = (remote=None))]
    fn set_branch_remote(
        &self,
        #[gen_stub(override_type(type_repr = "str | Remote | None", imports = ()))] remote: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<()> {
        let history_store = DoltHistoryStore::new(self.context.graph().conn());
        let branch = history_store
            .current_branch()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .ok_or_else(|| PyRuntimeError::new_err("no current branch is checked out"))?;
        let remote = optional_remote_name(remote)?;
        RemoteBranch::set_remote_validated(
            self.context.config().conn(),
            &branch.0,
            remote.as_deref(),
        )
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Send a branch's new operations to a remote.
    ///
    /// Remotes that need authentication, such as GenHub, use the ``GENHUB_API_KEY`` environment
    /// variable when it is set, and otherwise the login of the ``gen`` command-line client.
    ///
    /// Parameters
    /// ----------
    /// remote : str or Remote, optional
    ///     Where to push. Defaults to the branch's remote, then the default remote.
    /// branch : str or Branch, optional
    ///     The branch to push. Defaults to the current branch.
    /// force : bool, default False
    ///     Overwrite the remote branch even if its history has diverged from yours. This discards
    ///     the operations only the remote has.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If no remote is given or configured, or the push is rejected.
    #[cfg(feature = "remote")]
    #[pyo3(signature = (remote=None, branch=None, force=false))]
    fn push(
        &mut self,
        python: Python<'_>,
        #[gen_stub(override_type(type_repr = "str | Remote | None", imports = ()))] remote: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "str | Branch | None", imports = ()))] branch: Option<
            &Bound<'_, PyAny>,
        >,
        force: bool,
    ) -> PyResult<()> {
        let remote = optional_remote_name(remote)?;
        let branch = optional_branch_name(branch)?;
        let workspace = self.context.workspace().clone();
        let result = python.detach(|| {
            r#gen::commands::remote::operations::execute_push(
                &workspace,
                remote.as_deref(),
                branch.as_deref(),
                force,
            )
            .map_err(|error| error.to_string())
        });
        self.finish_remote_operation("push", result)
    }

    /// Fetch a branch from a remote and merge it into the local branch.
    ///
    /// Remotes that need authentication, such as GenHub, use the ``GENHUB_API_KEY`` environment
    /// variable when it is set, and otherwise the login of the ``gen`` command-line client.
    ///
    /// Parameters
    /// ----------
    /// remote : str or Remote, optional
    ///     Where to pull from. Defaults to the branch's remote, then the default remote.
    /// branch : str or Branch, optional
    ///     The branch to pull. Defaults to the current branch.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If no remote is given or configured, or the pull fails.
    #[cfg(feature = "remote")]
    /// Pull the selected branch, optionally materializing its assets locally.
    ///
    /// The default downloads referenced asset files as part of the pull.
    ///
    /// Parameters
    /// ----------
    /// include_assets : bool, default True
    ///     Download the referenced immutable assets. Set to ``False`` when a caller will use a
    ///     lazy or separately scoped storage path.
    #[pyo3(signature = (remote=None, branch=None, *, include_assets=true))]
    fn pull(
        &mut self,
        python: Python<'_>,
        #[gen_stub(override_type(type_repr = "str | Remote | None", imports = ()))] remote: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "str | Branch | None", imports = ()))] branch: Option<
            &Bound<'_, PyAny>,
        >,
        include_assets: bool,
    ) -> PyResult<()> {
        let remote = optional_remote_name(remote)?;
        let branch = optional_branch_name(branch)?;
        let workspace = self.context.workspace().clone();
        let result = python.detach(|| {
            r#gen::commands::remote::operations::execute_pull_with_assets(
                &workspace,
                remote.as_deref(),
                branch.as_deref(),
                include_assets,
            )
            .map_err(|error| error.to_string())
        });
        self.finish_remote_operation("pull", result)
    }

    /// Download a branch from a remote without changing the local branch.
    ///
    /// Remotes that need authentication, such as GenHub, use the ``GENHUB_API_KEY`` environment
    /// variable when it is set, and otherwise the login of the ``gen`` command-line client.
    ///
    /// Parameters
    /// ----------
    /// remote : str or Remote, optional
    ///     Where to fetch from. Defaults to the branch's remote, then the default remote.
    /// branch : str or Branch, optional
    ///     The branch to fetch. Defaults to the current branch.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If no remote is given or configured, or the fetch fails.
    #[cfg(feature = "remote")]
    /// Fetch the selected branch without changing the checkout.
    ///
    /// The default downloads referenced asset files as part of the fetch.
    ///
    /// Parameters
    /// ----------
    /// include_assets : bool, default True
    ///     Download the referenced immutable assets. Set to ``False`` when a caller will use a
    ///     lazy or separately scoped storage path.
    #[pyo3(signature = (remote=None, branch=None, *, include_assets=true))]
    fn fetch(
        &mut self,
        python: Python<'_>,
        #[gen_stub(override_type(type_repr = "str | Remote | None", imports = ()))] remote: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "str | Branch | None", imports = ()))] branch: Option<
            &Bound<'_, PyAny>,
        >,
        include_assets: bool,
    ) -> PyResult<()> {
        let remote = optional_remote_name(remote)?;
        let branch = optional_branch_name(branch)?;
        let workspace = self.context.workspace().clone();
        let result = python.detach(|| {
            r#gen::commands::remote::operations::execute_fetch_with_assets(
                &workspace,
                remote.as_deref(),
                branch.as_deref(),
                include_assets,
            )
            .map_err(|error| error.to_string())
        });
        self.finish_remote_operation("fetch", result)
    }
}

#[cfg(all(test, unix, feature = "remote"))]
mod tests {
    use std::path::Path;

    use gen_core::{BranchName, DoltHashId, config::Workspace};
    use gen_models::{
        collection::Collection,
        history::{
            HistoryStore as _,
            dolt::{DoltHistoryStore, active_branch, hash_of},
        },
        operations::RemoteBranch,
    };
    use pyo3::{Py, Python};
    use tempfile::tempdir;

    use super::PyRepository;
    use crate::python_api::repository::{clone_repository, history::PyBranch};

    fn create_repository(path: &Path) -> PyRepository {
        PyRepository::open_workspace(Workspace::new(path))
            .expect("should create and open repository")
    }

    fn commit_collection(repository: &PyRepository, name: &str) {
        Collection::create(repository.context.graph().conn(), name)
            .expect("should create collection");
        DoltHistoryStore::new(repository.context.graph().conn())
            .commit_all(&format!("add {name}"))
            .expect("should commit collection");
    }

    fn has_collection(repository: &PyRepository, name: &str) -> bool {
        Collection::all(repository.context.graph().conn())
            .expect("should list collections")
            .iter()
            .any(|collection| collection.name == name)
    }

    #[test]
    fn test_remote_configuration_accepts_remote_objects() {
        Python::initialize();
        Python::attach(|python| {
            let repository_dir = tempdir().expect("should create repository directory");
            let repository = create_repository(repository_dir.path());
            let remote = repository
                .add_remote("origin", "file:///tmp/example")
                .expect("should add remote");
            assert_eq!(
                repository.get_remotes()[0].url,
                "file:///tmp/example",
                "listed remote should preserve its configured URL"
            );

            let remote_object = Py::new(python, remote).expect("should create Python remote");
            repository
                .set_default_remote(Some(remote_object.bind(python).as_any()))
                .expect("should set default from Remote object");
            let default_remote = repository
                .default_remote()
                .expect("should read default remote")
                .expect("should have default remote");
            assert_eq!(
                default_remote.name, "origin",
                "default remote should return its typed configuration"
            );
            repository
                .set_default_remote(None)
                .expect("should clear default remote");
            assert!(
                repository
                    .default_remote()
                    .expect("should read cleared default remote")
                    .is_none(),
                "cleared default remote should be None"
            );
            repository
                .set_default_remote(Some(remote_object.bind(python).as_any()))
                .expect("should restore default remote");
            repository
                .set_branch_remote(Some(remote_object.bind(python).as_any()))
                .expect("should track Remote object");
            assert_eq!(
                RemoteBranch::get_remote(repository.context.config().conn(), "main"),
                Some("origin".to_string()),
                "current branch should track the selected remote"
            );

            repository
                .remove_remote(remote_object.bind(python).as_any())
                .expect("should remove Remote object");
            assert!(
                repository.get_remotes().is_empty(),
                "removed remote should no longer be listed"
            );
            assert_eq!(
                RemoteBranch::get_remote(repository.context.config().conn(), "main"),
                None,
                "removing a remote should clear branch tracking"
            );
            assert!(
                repository
                    .default_remote()
                    .expect("should read default after removal")
                    .is_none(),
                "removing the default remote should clear the default"
            );
        });
    }

    #[test]
    fn test_file_remote_push_pull_and_fetch_refresh_repository_connection() {
        Python::initialize();
        Python::attach(|python| {
            let remote_dir = tempdir().expect("should create remote directory");
            let mut remote_repository = create_repository(remote_dir.path());
            commit_collection(&remote_repository, "base");

            let local_parent = tempdir().expect("should create local parent directory");
            let local_path = local_parent.path().join("local");
            let remote_url = format!("file://{}", remote_dir.path().display());
            let mut local_repository =
                clone_repository(python, &remote_url, Some(local_path), None, None)
                    .expect("should clone remote repository");

            commit_collection(&local_repository, "pushed");
            let remote = local_repository
                .get_remotes()
                .into_iter()
                .next()
                .expect("clone should configure origin");
            let branch = PyBranch {
                name: "main".to_string(),
                head: DoltHashId::default(),
                remote: Some("origin".to_string()),
                is_current: true,
                dirty: false,
            };
            let remote_object = Py::new(python, remote).expect("should create Python remote");
            let branch_object = Py::new(python, branch).expect("should create Python branch");
            local_repository
                .push(
                    python,
                    Some(remote_object.bind(python).as_any()),
                    Some(branch_object.bind(python).as_any()),
                    false,
                )
                .expect("should push with Remote and Branch objects");
            remote_repository
                .refresh_graph_connection()
                .expect("should refresh remote repository");
            assert!(
                has_collection(&remote_repository, "pushed"),
                "push should update the remote branch"
            );

            commit_collection(&remote_repository, "pulled");
            local_repository
                .pull(python, None, None, true)
                .expect("should pull current tracked branch");
            assert!(
                has_collection(&local_repository, "pulled"),
                "the live repository connection should observe pulled graph state"
            );

            let remote_history = DoltHistoryStore::new(remote_repository.context.graph().conn());
            remote_history
                .create_branch(&BranchName("feature".to_string()), None)
                .expect("should create remote feature branch");
            remote_history
                .checkout_branch(&BranchName("feature".to_string()))
                .expect("should checkout remote feature branch");
            commit_collection(&remote_repository, "fetched");
            remote_history
                .checkout_branch(&BranchName("main".to_string()))
                .expect("should restore remote main branch");

            let feature = PyBranch {
                name: "feature".to_string(),
                head: DoltHashId::default(),
                remote: Some("origin".to_string()),
                is_current: false,
                dirty: false,
            };
            let feature_object = Py::new(python, feature).expect("should create Python branch");
            local_repository
                .fetch(
                    python,
                    None,
                    Some(feature_object.bind(python).as_any()),
                    true,
                )
                .expect("should fetch Branch object");
            assert_eq!(
                active_branch(local_repository.context.graph().conn())
                    .expect("should read local active branch"),
                "main",
                "fetch should not change the live checkout"
            );
            assert_eq!(
                hash_of(local_repository.context.graph().conn(), "origin/feature",)
                    .expect("should resolve fetched tracking ref"),
                hash_of(remote_repository.context.graph().conn(), "feature")
                    .expect("should resolve remote feature ref"),
                "the refreshed connection should observe the fetched tracking ref"
            );
        });
    }
}

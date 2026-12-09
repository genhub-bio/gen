//! An owned handle on one graph database, for viewers that outlive any borrowed connection.
//!
//! The TUI borrows its connection from `main`, but the Jupyter widget is a `#[pyclass]` that
//! Python moves between threads and the R widget sits behind an `ExternalPtr` with no
//! lifetime, so neither can hold a `&GraphConnection`. A `GraphDatabase` carries what it takes
//! to open a connection instead (the file, the branch the viewed graph lives on, and the
//! workspace). The controller and lazy sources carry copies of that connection context and
//! each open their own connection on first use.
//!
//! A browser repository opened directly from cloud storage names its graph with a VFS URI on
//! the workspace. Its copies also hold the [`GraphVfsAnchor`] that keeps that VFS registered.
//! Every opened connection on that VFS replays the chunk store's write-ahead log when it first
//! reads, which takes seconds on a genome-sized repository, so those copies share one
//! connection instead of opening their own.

use std::{
    error::Error,
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
};

use gen_core::{HashId, Workspace, errors::ConnectionError};
use gen_models::{
    block_group::BlockGroup,
    db::{GraphConnection, GraphVfsAnchor},
    history::dolt::active_branch,
};
use parking_lot::{ReentrantMutex, ReentrantMutexGuard};

use crate::{
    get_connection_for_branch, get_workspace_graph_connection_for_branch,
    views::{
        gen_graph_widget::PathSequenceSource,
        junction_projection::{ProjectedGraph, project_junctions, project_seed},
        lazy_graph_source::{EagerOrProjectedSource, ProjectedGraphSource, seed_block_group_graph},
    },
};

/// A connection that several viewer consumers use in turn. The lock is re-entrant because a
/// consumer holding the connection can call another that wants it on the same thread.
pub type SharedGraphConnection = Arc<ReentrantMutex<GraphConnection>>;

/// The context needed to reopen the same graph for each lazy viewer consumer.
#[derive(Clone, Debug)]
pub(super) struct ViewerConnection {
    db_path: PathBuf,
    branch: Option<String>,
    workspace: Option<Workspace>,
    /// Kept so the graph stays reachable after the repository that registered its VFS is dropped.
    graph_anchor: Option<GraphVfsAnchor>,
    /// Present for a graph on a cloud VFS: the one connection every copy of this context uses,
    /// opened by whichever consumer asks first.
    shared_connection: Option<Arc<Mutex<Option<SharedGraphConnection>>>>,
}

impl ViewerConnection {
    pub(super) fn for_path(db_path: PathBuf) -> Self {
        Self {
            db_path,
            branch: None,
            workspace: None,
            graph_anchor: None,
            shared_connection: None,
        }
    }

    pub(super) fn with_branch(self, branch: Option<String>) -> Self {
        // A connection is pinned to its branch, so the new branch needs its own shared one.
        let shared_connection = self.shared_connection.map(|_| Arc::new(Mutex::new(None)));
        Self {
            branch,
            shared_connection,
            ..self
        }
    }

    pub(super) fn workspace(&self) -> Option<&Workspace> {
        self.workspace.as_ref()
    }

    /// The connection for one consumer: the shared one when this graph has it, otherwise a new
    /// connection that only this consumer uses.
    pub(super) fn open(&self) -> Result<SharedGraphConnection, ConnectionError> {
        let Some(shared_connection) = &self.shared_connection else {
            return self
                .open_new()
                .map(|connection| Arc::new(ReentrantMutex::new(connection)));
        };
        let mut slot = shared_connection
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(connection) = slot.as_ref() {
            return Ok(Arc::clone(connection));
        }
        let connection = Arc::new(ReentrantMutex::new(self.open_new()?));
        *slot = Some(Arc::clone(&connection));
        Ok(connection)
    }

    fn open_new(&self) -> Result<GraphConnection, ConnectionError> {
        // A VFS URI must be opened as one, without creating a database or running migrations.
        match &self.workspace {
            Some(workspace) if workspace.has_graph_db_path_override() => {
                get_workspace_graph_connection_for_branch(workspace, self.branch.as_deref())
            }
            _ => get_connection_for_branch(&self.db_path, self.branch.as_deref()),
        }
    }
}

#[derive(Debug)]
pub struct GraphDatabase {
    /// The Mutex makes the lazy connection Sync. Access through &mut self avoids contention.
    connection: Mutex<Option<SharedGraphConnection>>,
    viewer_connection: ViewerConnection,
}

/// A clone opens its own connection on first use, since a live connection can't be shared.
impl Clone for GraphDatabase {
    fn clone(&self) -> Self {
        Self {
            connection: Mutex::new(None),
            viewer_connection: self.viewer_connection.clone(),
        }
    }
}

impl GraphDatabase {
    pub fn new(db_path: PathBuf, branch: Option<String>, workspace: Workspace) -> Self {
        let shared_connection = workspace
            .has_graph_db_path_override()
            .then(|| Arc::new(Mutex::new(None)));
        Self {
            connection: Mutex::new(None),
            viewer_connection: ViewerConnection {
                db_path,
                branch,
                workspace: Some(workspace),
                graph_anchor: None,
                shared_connection,
            },
        }
    }

    /// Hold the owner of the graph's VFS for as long as this handle or any source made from it.
    pub fn with_graph_anchor(mut self, graph_anchor: Option<GraphVfsAnchor>) -> Self {
        self.viewer_connection.graph_anchor = graph_anchor;
        self
    }

    /// A handle on the database `conn` is open on, pinned to the branch it has checked out.
    pub fn for_connection(
        conn: &GraphConnection,
        workspace: &Workspace,
    ) -> Result<Self, Box<dyn Error>> {
        let db_path = conn
            .path()
            .map(PathBuf::from)
            .ok_or("graph database has no file path")?;
        Ok(Self::new(
            db_path,
            Some(active_branch(conn)?),
            workspace.clone(),
        ))
    }

    pub fn workspace(&self) -> &Workspace {
        self.viewer_connection
            .workspace()
            .expect("should carry the viewer workspace")
    }

    /// The connection, opened on the pinned branch the first time it's asked for. Hold the guard
    /// only as long as the query needs it, since the viewer's sources share this connection on a
    /// cloud graph.
    pub fn connection(
        &mut self,
    ) -> Result<ReentrantMutexGuard<'_, GraphConnection>, ConnectionError> {
        let slot = self
            .connection
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(self.viewer_connection.open()?);
        }
        Ok(slot
            .as_ref()
            .expect("should have just opened the connection")
            .lock())
    }

    /// A source that crawls `block_group_id` from this database; `prune` leaves out the edges
    /// `BlockGroup::prune_graph` would remove (see `ProjectedGraphSource::new_pruned`).
    pub fn graph_source(&self, block_group_id: HashId, prune: bool) -> ProjectedGraphSource {
        ProjectedGraphSource::for_database(self.viewer_connection.clone(), block_group_id, prune)
    }

    /// A source the renderers read node sequences from.
    pub fn sequence_source(&self) -> PathSequenceSource {
        PathSequenceSource::for_database(self.viewer_connection.clone())
    }
}

/// A block group's graph as a viewer opens it.
pub(crate) struct BlockGroupGraph {
    /// The full graph for a historical view, otherwise just the seed the crawl grows from.
    pub graph: ProjectedGraph,
    /// What the viewer's `LayoutEngine` crawls through.
    pub source: EagerOrProjectedSource,
}

/// Load `block_group_id`'s graph and the source its `LayoutEngine` crawls through.
///
/// A historical view (`history_ref: Some(_)`) always eager-loads the full graph up front:
/// the port queries the lazy path below is built on can only answer for the live graph.
/// Otherwise, the graph is seeded with just its `PATH_START` sentinel and grown lazily from
/// SQLite as the viewer's crawl pushes past its frontier - see `ProjectedGraphSource`, which is what
/// turns opening a large block group from a full-graph-materializing stall into an
/// near-instant open.
pub(crate) fn load_block_group_graph(
    database: &mut GraphDatabase,
    block_group_id: &HashId,
    history_ref: Option<&str>,
    prune_history: bool,
) -> Result<BlockGroupGraph, Box<dyn Error>> {
    if history_ref.is_some() {
        let workspace = database.workspace().clone();
        let graph = BlockGroup::get_graph(
            &*database.connection()?,
            &workspace,
            block_group_id,
            history_ref,
        )?;
        let projection = project_junctions(&graph);
        return Ok(BlockGroupGraph {
            graph: projection.graph,
            source: EagerOrProjectedSource::Eager {
                surviving_routes: projection.surviving_routes,
            },
        });
    }
    let source = database.graph_source(*block_group_id, prune_history);
    let conn = database.connection()?;
    Ok(BlockGroupGraph {
        graph: project_seed(&seed_block_group_graph(&conn, block_group_id)),
        source: EagerOrProjectedSource::Projected(Box::new(source)),
    })
}

#[cfg(test)]
mod tests {
    use std::{
        path::PathBuf,
        sync::{Arc, Mutex},
    };

    use gen_core::HashId;
    use rusqlite::Connection;

    use super::{GraphDatabase, ViewerConnection};
    use crate::test_helpers::setup_gen_on_disk;

    #[test]
    fn test_connection_opens_the_workspace_graph_override() {
        let context = setup_gen_on_disk();
        let graph_path = PathBuf::from(
            context
                .graph()
                .conn()
                .path()
                .expect("should have a graph database path"),
        );
        let workspace = context
            .workspace()
            .clone()
            .with_graph_db_path_override(&graph_path);
        let unused_path = graph_path.with_file_name("missing.db");
        let mut database = GraphDatabase::new(unused_path.clone(), None, workspace);

        let connection = database
            .connection()
            .expect("should open the overriding graph");

        assert_eq!(connection.path().map(PathBuf::from), Some(graph_path));
        assert!(!unused_path.exists());
    }

    #[test]
    fn test_a_cloud_graph_shares_one_connection_across_copies_and_sources() {
        let context = setup_gen_on_disk();
        let graph_path = PathBuf::from(
            context
                .graph()
                .conn()
                .path()
                .expect("should have a graph database path"),
        );
        let workspace = context
            .workspace()
            .clone()
            .with_graph_db_path_override(&graph_path);
        let database = GraphDatabase::new(graph_path.clone(), None, workspace);
        let copy = database.clone();

        let first = database
            .viewer_connection
            .open()
            .expect("should open the shared connection");
        let second = copy
            .viewer_connection
            .open()
            .expect("should reuse the shared connection");
        assert!(Arc::ptr_eq(&first, &second));

        let other_branch = ViewerConnection::clone(&database.viewer_connection)
            .with_branch(Some("other".to_string()));
        assert!(other_branch.shared_connection.is_some());
        assert!(!Arc::ptr_eq(
            other_branch
                .shared_connection
                .as_ref()
                .expect("should have a shared cell"),
            database
                .viewer_connection
                .shared_connection
                .as_ref()
                .expect("should have a shared cell"),
        ));
    }

    #[test]
    fn test_a_local_graph_opens_a_connection_per_consumer() {
        let context = setup_gen_on_disk();
        let database = GraphDatabase::for_connection(context.graph().conn(), context.workspace())
            .expect("should describe the graph database");

        let first = database
            .viewer_connection
            .open()
            .expect("should open a connection");
        let second = database
            .viewer_connection
            .open()
            .expect("should open another connection");
        assert!(!Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn test_sources_keep_the_graph_anchor_alive() {
        let context = setup_gen_on_disk();
        let anchor = Arc::new(Mutex::new(
            Connection::open_in_memory().expect("should open an anchor connection"),
        ));
        let database = GraphDatabase::for_connection(context.graph().conn(), context.workspace())
            .expect("should describe the graph database")
            .with_graph_anchor(Some(Arc::clone(&anchor)));
        let graph_source = database.graph_source(HashId::convert_str("group"), false);
        let sequence_source = database.sequence_source();

        drop(database);
        assert_eq!(Arc::strong_count(&anchor), 3);

        drop(graph_source);
        drop(sequence_source);
        assert_eq!(Arc::strong_count(&anchor), 1);
    }
}

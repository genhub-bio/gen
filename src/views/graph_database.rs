//! An owned handle on one graph database, for viewers that outlive any borrowed connection.
//!
//! The TUI borrows its connection from `main`, but the Jupyter widget is a `#[pyclass]` that
//! Python moves between threads and the R widget sits behind an `ExternalPtr` with no
//! lifetime, so neither can hold a `&GraphConnection`. A `GraphDatabase` carries what it takes
//! to open a connection instead (the file, the branch the viewed graph lives on, and the
//! workspace). The controller and lazy sources carry copies of that connection context and
//! each open their own connection on first use.

use std::{error::Error, path::PathBuf, sync::Mutex};

use gen_core::{HashId, Workspace, errors::ConnectionError};
use gen_models::{block_group::BlockGroup, db::GraphConnection, history::dolt::active_branch};

use crate::{
    get_connection_for_branch,
    views::{
        gen_graph_widget::PathSequenceSource,
        junction_projection::{ProjectedGraph, project_junctions, project_seed},
        lazy_graph_source::{EagerOrProjectedSource, ProjectedGraphSource, seed_block_group_graph},
    },
};

/// The context needed to reopen the same graph for each lazy viewer consumer.
#[derive(Clone, Debug)]
pub(super) struct ViewerConnection {
    db_path: PathBuf,
    branch: Option<String>,
    workspace: Option<Workspace>,
}

impl ViewerConnection {
    pub(super) fn for_path(db_path: PathBuf) -> Self {
        Self {
            db_path,
            branch: None,
            workspace: None,
        }
    }

    pub(super) fn with_branch(self, branch: Option<String>) -> Self {
        Self { branch, ..self }
    }

    pub(super) fn workspace(&self) -> Option<&Workspace> {
        self.workspace.as_ref()
    }

    pub(super) fn open(&self) -> Result<GraphConnection, ConnectionError> {
        get_connection_for_branch(&self.db_path, self.branch.as_deref())
    }
}

#[derive(Debug)]
pub struct GraphDatabase {
    /// The Mutex makes the lazy connection Sync. Access through &mut self avoids contention.
    connection: Mutex<Option<GraphConnection>>,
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
        Self {
            connection: Mutex::new(None),
            viewer_connection: ViewerConnection {
                db_path,
                branch,
                workspace: Some(workspace),
            },
        }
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

    /// The connection, opened on the pinned branch the first time it's asked for.
    pub fn connection(&mut self) -> Result<&GraphConnection, ConnectionError> {
        let slot = self
            .connection
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(self.viewer_connection.open()?);
        }
        Ok(slot
            .as_ref()
            .expect("should have just opened the connection"))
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
            database.connection()?,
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
        graph: project_seed(&seed_block_group_graph(conn, block_group_id)),
        source: EagerOrProjectedSource::Projected(Box::new(source)),
    })
}

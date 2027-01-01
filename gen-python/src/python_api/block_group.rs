use std::{
    collections::{HashMap, HashSet},
    fs,
    path::PathBuf,
    rc::Rc,
};

use r#gen::{
    core::HashId,
    exports::{fasta::export_fasta, genbank::export_genbank, gfa::export_gfa},
    graphs::{
        NodePoint,
        graph_search::{GenGraphMatcher, SeedIndex, SequenceKind},
        translation::{TranslationError, translate_block_group, translate_from_position},
    },
    views::{
        annotation_files::load_annotation_file_entries,
        annotation_track::annotation_segments_from_graph_locus,
        annotations::{AnnotationFileTrackRequest, load_annotation_file_track},
    },
};
use gen_annotations::projection::annotation_segments;
use gen_core::{PATH_END_NODE_ID, PATH_START_NODE_ID, Strand, is_end_node, is_start_node};
use gen_graph::{GenGraph, GraphNode, GraphNodeSlice};
use gen_models::{
    accession::{Accession, AccessionSpan, NewAccession},
    annotations::{Annotation, AnnotationGroupSample},
    block_group::BlockGroup,
    db::DbContext,
    edge::Edge,
    locus::GraphLocus,
    operations::{OperationInfo, OperationSummary},
    path::Path,
    region::Region,
};
use petgraph::{
    Direction::{self, Incoming, Outgoing},
    algo::{dominators::simple_fast, has_path_connecting},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PySlice, PyTuple},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use super::{
    allele::PyAllele,
    annotation::{PyAnnotation, annotation_lookup_error},
    editing::{
        ConnectionEdit, TargetInterval, TargetSite, delete_span, derive_fragment,
        insert_at_positions, junctions, replace_span, set_path, span_between, splice_graph,
    },
    graph_node::PyGraphNode,
    graph_read::{
        LocusTarget, current_graph, current_path, locus_from_coordinates, locus_from_region,
        path_coordinate, shortest_route,
    },
    graph_search::PyGraphLocus,
    hash_id::PyHashId,
    jupyter_widget::{
        PlotOptions, PyGraphController, Renderer, WidgetOptions, build_widget, display_widget,
    },
    locus::GraphLocusExt as _,
    position::{
        Position, PyPosition, PySuperPosition, adjacent_blocks, positions_of, require_blocks,
    },
    repository::{history::PyTransaction, run_context_operation_write},
    reverse_translation::{ReverseTranslationOptions, backtranslate, path_inputs},
    sample::PySample,
    sequence::PySequence,
    subgraph::create_piece,
    translation::build_translation_params,
    utils::{block_group_err_to_pyerr, distinct_sequences, export_all_sequences_fasta},
};

/// Preserve the caller's endpoints before the edit changes which bases are reachable.
fn edit_span<'py>(target: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    if target.is_instance_of::<PyPosition>() {
        PyTuple::new(target.py(), [target, target])
    } else {
        target.cast::<PyTuple>().cloned().map_err(|_| {
            PyTypeError::new_err("span must be a Position or a tuple of two positions")
        })
    }
}

pub(crate) fn parse_sequence_kind(s: &str) -> PyResult<SequenceKind> {
    match s {
        "exact" => Ok(SequenceKind::Exact),
        "dna" => Ok(SequenceKind::Dna),
        "ssdna" => Ok(SequenceKind::SsDna),
        "protein" => Ok(SequenceKind::Protein),
        _ => Err(PyRuntimeError::new_err(format!(
            "Unknown sequence_kind '{s}'; use 'exact', 'dna', 'ssdna', or 'protein'"
        ))),
    }
}

fn run_translation_operation<F>(
    context: &DbContext,
    label: &str,
    translate: F,
) -> PyResult<BlockGroup>
where
    F: FnOnce() -> Result<BlockGroup, TranslationError>,
{
    run_context_operation_write(
        context,
        |_| {
            let protein_block_group = translate().map_err(|error| match error {
                TranslationError::NodeError(_) => PyValueError::new_err(error.to_string()),
                _ => PyRuntimeError::new_err(error.to_string()),
            })?;
            let operation_summary = OperationSummary::new(
                OperationInfo {
                    files: vec![],
                    description: "translate sequence graph".to_string(),
                },
                format!(
                    " {}: protein sequence graph derived from {label}",
                    protein_block_group.name
                ),
            );
            Ok((protein_block_group, operation_summary))
        },
        |error| PyRuntimeError::new_err(error.to_string()),
    )
}

/// One sequence, such as a chromosome, a plasmid or a library, with all of its variants.
///
/// A sequence graph stores sequence in nodes joined by edges. Every route from the start of the
/// graph to its end spells one possible sequence, so a single graph can hold a reference together
/// with its variants, edits and design alternatives. The current path defines the coordinates for
/// indexing and graph regions such as ``"chr1:100-200"``. An edit can shift those coordinates.
/// Read ``graph.current_path`` (shorthand ``graph[:]``) for the entire path as a `Locus`.
/// Use ``graph[i]`` for one `Position` or ``graph[i:j]`` for a slice. Negative indices count
/// from the end.
///
/// Get a sequence graph from a `Repository` import, such as `Repository.import_fasta` or
/// `Repository.import_sequence`, from a `Sample`, or with `Repository.get_sequence_graphs`.
/// Use `replace`, `insert` and `delete` to change existing routes. Use `add_variant`,
/// `add_insertion` and `add_bypass` to keep the originals and leave the current path
/// unchanged. Group related edits with `transaction`.
///
/// A sequence graph keeps a connection to the repository that returned it, so it cannot be passed
/// to another thread. Pass its `id` instead and look it up again from a `Repository` opened in that
/// thread::
///
///     graph_id = graph.id
///     path = str(repo.gen_dir.parent)
///
///     def worker():
///         graph = gen.Repository(path).get_sequence_graph(graph_id)
///         ...
///
/// Examples
/// --------
/// >>> repo = gen.Repository("my-project")
/// >>> graph = repo.import_sequence("ATGAAACCCGGGTTTTAG", name="orf")
/// >>> graph.search("CCCGGG")[0].sequence
/// 'CCCGGG'
// unsendable because DbContext contains Rc (rusqlite::Connection is !Sync)
#[gen_stub_pyclass]
#[pyclass(name = "SequenceGraph", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PySequenceGraph {
    pub id: HashId,
    /// Collection this sequence graph belongs to.
    #[pyo3(get, name = "collection")]
    pub collection_name: String,
    pub sample_name: String,
    /// Name of the graph, such as the FASTA record or chromosome name. Region strings start with it,
    /// as in ``"name:start-end"``.
    #[pyo3(get)]
    pub name: String,
    pub context: Option<DbContext>,
}

impl PySequenceGraph {
    /// The entire current path, shared by graph indexing and allele composition.
    pub(crate) fn current_locus(&self) -> PyResult<PyGraphLocus> {
        let context = self.require_context("graph indexing")?;
        let conn = context.graph().conn();
        let path = current_path(conn, &self.id)?.ok_or_else(|| {
            PyValueError::new_err(format!(
                "cannot index graph '{}' in sample '{}' because it has no current path",
                self.name, self.sample_name
            ))
        })?;
        let edges = Path::edges_for_path(conn, &path.id, None);
        Ok(self.locus_from_path_edges(&edges))
    }

    pub(super) fn locus_from_path_edges<'a>(
        &self,
        edges: impl IntoIterator<Item = &'a Edge>,
    ) -> PyGraphLocus {
        // Read only coordinates. Sentinels and routing blocks do not contribute bases.
        let slices = Path::coordinate_blocks_from_edges(edges)
            .into_iter()
            .filter(|block| block.sequence_start < block.sequence_end)
            .map(|block| {
                GraphNodeSlice::full(
                    GraphNode {
                        node_id: block.node_id,
                        sequence_start: block.sequence_start,
                        sequence_end: block.sequence_end,
                    },
                    block.strand,
                )
            })
            .collect();
        PyGraphLocus::with_context(GraphLocus { slices }, self.context.clone())
            .attached_to(Some(Rc::new(self.clone())))
    }

    fn navigation_graph(&self, nodes: &[GraphNode]) -> PyResult<GenGraph> {
        let context = self.require_context("graph navigation")?;
        let graph = junctions::without_junctions(current_graph(context, &self.id)?);
        // An edit can split a stored node. Matching its ID alone would silently
        // redirect a query on the old slice to one of the new pieces.
        for &node in nodes {
            if !graph.contains_node(node) {
                return Err(PyValueError::new_err(format!(
                    "node {node} is not in the current sequence graph"
                )));
            }
        }
        Ok(graph)
    }

    fn adjacent_nodes(
        &self,
        node: &PyGraphNode,
        direction: Direction,
    ) -> PyResult<Vec<PyGraphNode>> {
        let block = node.block();
        let graph = self.navigation_graph(&[block])?;
        let sequence_graph = Rc::new(self.clone());
        Ok(graph
            .neighbors_directed(block, direction)
            .map(|neighbor| {
                PyGraphNode::new(
                    neighbor.node_id,
                    neighbor.sequence_start,
                    neighbor.sequence_end,
                )
                .attached_to(Some(Rc::clone(&sequence_graph)))
            })
            .collect())
    }

    fn degree(&self, node: &PyGraphNode, direction: Direction) -> PyResult<usize> {
        let block = node.block();
        let graph = self.navigation_graph(&[block])?;
        Ok(graph.neighbors_directed(block, direction).count())
    }

    fn coordinate_locus(&self, start: i64, end: i64) -> PyResult<PyGraphLocus> {
        // GFA graphs can have an empty name, which a region string cannot express.
        let region = Region {
            name: self.name.clone(),
            start: Some(start),
            end: Some(end),
        };
        let context = self.require_context("locus()")?;
        let target =
            locus_from_coordinates(context, &region, &self.collection_name, &self.sample_name)?;
        self.attach_locus(context, target)
    }

    fn attach_locus(&self, context: &DbContext, target: LocusTarget) -> PyResult<PyGraphLocus> {
        if let Some(block_group_id) = target.block_group_id
            && block_group_id != self.id
        {
            return Err(PyValueError::new_err(format!(
                "region resolves outside sequence graph '{}'",
                self.name
            )));
        }
        Ok(
            PyGraphLocus::with_context(target.locus, Some(context.clone()))
                .attached_to(Some(Rc::new(self.clone()))),
        )
    }

    pub(crate) fn sentinel(graph: &GenGraph, node_id: HashId) -> PyResult<GraphNode> {
        let mut blocks = graph.nodes().filter(|block| block.node_id == node_id);
        let (Some(block), None) = (blocks.next(), blocks.next()) else {
            return Err(PyValueError::new_err("expected a unique graph sentinel"));
        };
        Ok(block)
    }

    fn boundary(&self, node_id: HashId) -> PyResult<PyPosition> {
        self.require_context("graph boundary")?;
        // The sink remains a valid connection target even when no route reaches it.
        let block = GraphNode {
            node_id,
            sequence_start: 0,
            sequence_end: 0,
        };
        Ok(
            PyPosition::in_block(block, 0, Strand::Forward)
                .attached_to(Some(Rc::new(self.clone()))),
        )
    }

    /// Features of every annotation file in the repository that land on this graph.
    ///
    /// Unlike the widget, which reads indexed files a viewport at a time, this reads each file
    /// across the whole graph so callers can filter by name. A file that can't be read is
    /// skipped so one missing file doesn't hide the database annotations.
    fn file_annotations(&self, context: &DbContext) -> PyResult<Vec<PyAnnotation>> {
        let sequence_graph = Rc::new(self.clone());
        let conn = context.graph().conn();
        let graph = BlockGroup::get_graph(conn, context.workspace(), &self.id, None)
            .map_err(block_group_err_to_pyerr)?;
        let node_filter: HashSet<HashId> = graph
            .nodes()
            .filter(|node| !is_start_node(node.node_id) && !is_end_node(node.node_id))
            .map(|node| node.node_id)
            .collect();
        let Some(start) = graph
            .nodes()
            .filter(|node| node_filter.contains(&node.node_id))
            .map(|node| node.sequence_start)
            .min()
        else {
            return Ok(Vec::new());
        };
        let end = graph
            .nodes()
            .filter(|node| node_filter.contains(&node.node_id))
            .map(|node| node.sequence_end)
            .max()
            .unwrap_or(start);
        let mut annotations = Vec::new();
        for entry in load_annotation_file_entries(conn, None) {
            let Ok(loaded) = load_annotation_file_track(&AnnotationFileTrackRequest {
                conn,
                history_ref: None,
                workspace: context.workspace(),
                collection_name: &self.collection_name,
                sample_name: &self.sample_name,
                block_group_name: Some(&self.name),
                query_window: Some((start, end)),
                node_filter: &node_filter,
                entry: &entry,
            }) else {
                continue;
            };
            annotations.extend(loaded.track.annotations.iter().map(|span| {
                PyAnnotation::from_file_span(span, &entry.display_name, &sequence_graph)
            }));
        }
        Ok(annotations)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySequenceGraph {
    #[new]
    #[gen_stub(skip)]
    pub fn new(id: HashId, collection_name: String, name: String, sample_name: String) -> Self {
        PySequenceGraph {
            id,
            collection_name,
            sample_name,
            name,
            context: None,
        }
    }

    /// Identifier for this graph in its sample and collection.
    ///
    /// The id stays the same when you edit the graph. Use `Repository.get_sequence_graph`
    /// to retrieve it again and `Repository.get_operations` to inspect its history.
    #[getter]
    fn id(&self) -> PyHashId {
        PyHashId::new(self.id)
    }

    /// The `Sample` this sequence graph belongs to.
    #[getter]
    fn sample(&self) -> PyResult<PySample> {
        let context = self.require_context("sample")?;
        Ok(PySample::new(
            self.collection_name.clone(),
            self.sample_name.clone(),
            context.clone(),
        ))
    }

    /// Start a transaction on this graph's repository.
    ///
    /// Use this form of `Repository.transaction` when you only have a graph. It starts
    /// immediately and covers every graph on the same repository connection. A separate
    /// `Repository` opened on the same folder has its own transaction.
    ///
    /// Use ``with graph.transaction("Edit and annotate"):`` to commit on normal exit
    /// and roll back if an exception leaves the block.
    ///
    /// Parameters
    /// ----------
    /// message : str, optional
    ///     Message for the operation the transaction records.
    ///
    /// Returns
    /// -------
    /// Transaction
    ///     The open transaction, also usable as a context manager.
    #[pyo3(signature = (message=None))]
    fn transaction(&self, message: Option<String>) -> PyResult<PyTransaction> {
        let context = self.require_context("transaction()")?;
        PyTransaction::new(context.clone(), message)
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "SequenceGraph({}, collection={:?}, sample={:?}, name={:?})",
            self.id, self.collection_name, self.sample_name, self.name
        ))
    }

    fn __hash__(&self) -> PyResult<isize> {
        let mut hash: isize = 0;
        for &b in &self.id.0 {
            hash = hash.wrapping_mul(31).wrapping_add(b as isize);
        }
        Ok(hash)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(other_bg) = other.extract::<PyRef<PySequenceGraph>>() {
            Ok(self.id == other_bg.id
                && self.collection_name == other_bg.collection_name
                && self.sample_name == other_bg.sample_name
                && self.name == other_bg.name)
        } else {
            Ok(false)
        }
    }

    /// Draw this sequence graph as an interactive widget, as text or as a PNG image.
    ///
    /// Use ``print(graph.plot(renderer="text"))`` in a terminal. Read the drawing
    /// from left to right. Nodes hold sequence fragments, lines show connections
    /// and ellipses stand for omitted bases.
    ///
    /// The interactive and text widgets share the :doc:`/api/widgets` controls.
    /// Use ``go_to()`` to navigate, ``show()`` to highlight, then ``save_png(path)``
    /// to capture the view. After editing the sequence, call `plot` again to load
    /// the updated graph.
    ///
    /// Parameters
    /// ----------
    /// rows : int, optional
    ///     Height of the view in text rows. Text defaults to 24. The widget follows the shape of
    ///     the page unless this is set. An image is cropped to its content, so this only limits how
    ///     much of the graph fits, by default 400 rows.
    /// cols : int, optional
    ///     Width of the view in text columns. Text defaults to 60, and an image to a canvas of 400
    ///     before cropping. The widget fills the width of the notebook cell, or ``cols`` if that is
    ///     narrower. To fit more of the graph in the widget, lower ``font_size`` or ``detail``.
    /// detail : {"minimal", "compact", "normal", "full"}, optional
    ///     How much of each node to show. ``"minimal"`` shows the smallest representation,
    ///     ``"compact"`` shortened nodes without annotation names, ``"normal"`` shortened nodes
    ///     with annotation names, and ``"full"`` every base. Defaults to ``"normal"``.
    /// colors : callable or dict or list, optional
    ///     Colors for the annotations drawn from the repository.
    ///
    ///     - A callable ``(annotation) -> str | None`` is called once per `Annotation` and returns
    ///       a CSS hex color such as ``"#1f77b4"``, or ``None`` to hide that annotation.
    ///     - A dict ``{name: color}`` colors annotations by name and hides the ones it leaves out.
    ///     - A list of colors is used in turn.
    ///
    ///     Defaults to the theme's palette.
    /// show_history : bool, default False
    ///     Include dimmed alternatives and dashed connections retired by edits.
    ///     This shows previous routes. Use `Repository.get_operations` for the edit history.
    /// align_path : bool, default True
    ///     Draw the current path as one straight row, with variants branching above and below it
    ///     and annotations below the sequence. The scale follows the current path,
    ///     which edits can change. Set to ``False`` for a centered layout.
    ///     Without a current path, no row is aligned.
    /// renderer : {"widget", "text", "image"}, optional
    ///     What to return. ``"widget"`` is the interactive Jupyter widget, ``"text"`` a drawing in
    ///     characters to print and navigate, and ``"image"`` a PNG image that notebooks display
    ///     and ``save_png(path)`` writes to a file. Text and images work anywhere and need no
    ///     Jupyter packages. Defaults to the environment variable ``GEN_PLOT_RENDERER`` if it is
    ///     set, and otherwise to ``"widget"`` in Jupyter and ``"text"`` elsewhere.
    /// go_to : Position or SuperPosition or Locus or Annotation, optional
    ///     Move the view to this target before drawing, with any renderer.
    /// font_size : float, default 13
    ///     Text size of the interactive widget in pixels, from 8 to 24. Smaller text fits more of
    ///     the graph in the same space. Text and images ignore it.
    ///
    /// Returns
    /// -------
    /// GraphWidget or TextGraphWidget or PngImage
    ///     The drawing made by the ``"widget"``, ``"text"`` or ``"image"`` renderer.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``renderer="widget"`` is used outside a live Jupyter kernel.
    /// ImportError
    ///     If the widget is drawn in Jupyter without the ``jupyter`` extra.
    ///
    /// Examples
    /// --------
    /// >>> [hit] = graph.search("CCCGGG", sequence_kind="ssdna")
    /// >>> widget = graph.plot(renderer="text", detail="full", go_to=hit)
    /// >>> widget.save_png("orf.png")
    /// >>> print(graph.plot(renderer="text"))
    /// >>> graph.plot(renderer="image").save_png("graph.png")
    #[pyo3(signature = (rows=None, cols=None, detail=None, colors=None, show_history=false, align_path=true, *, renderer=None, go_to=None, font_size=13.0))]
    #[expect(
        clippy::too_many_arguments,
        reason = "keyword arguments of the Python method"
    )]
    fn plot(
        slf: &Bound<'_, PySequenceGraph>,
        rows: Option<u32>,
        cols: Option<u32>,
        detail: Option<&str>,
        colors: Option<Py<PyAny>>,
        show_history: bool,
        align_path: bool,
        #[gen_stub(override_type(type_repr = "typing.Literal['text', 'image', 'widget'] | None", imports = ("typing")))]
        renderer: Option<&str>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | Locus | Annotation | None", imports = ()))]
        go_to: Option<Py<PyAny>>,
        font_size: f32,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let renderer = Renderer::resolve(py, renderer)?;
        let mut ctrl = PyGraphController::for_sequence_graph(
            &slf.borrow(),
            PlotOptions {
                show_history,
                align_path,
            },
        )?;
        if let Some(node_detail) = detail {
            ctrl.set_detail(node_detail)?;
        }
        build_widget(
            py,
            ctrl,
            WidgetOptions {
                rows,
                cols,
                colors,
                renderer,
                go_to,
                font_size,
            },
            &[slf.borrow().clone()],
        )
    }

    /// Find every occurrence of a sequence in this sequence graph.
    ///
    /// Matches can run across node boundaries and through every variant, so a hit can lie on an
    /// alternative that the current path does not take.
    ///
    /// With the default ``"dna"`` kind, a palindromic query, such as the EcoRI site, is found once
    /// on each strand. Check the number and strand of hits before choosing an edit
    /// target. To require a single forward hit, unpack the result as
    /// ``[hit] = graph.search("GAATTC", sequence_kind="ssdna")``.
    ///
    /// Parameters
    /// ----------
    /// query : str
    ///     The sequence to find.
    /// sequence_kind : {"dna", "ssdna", "exact", "protein"}, default "dna"
    ///     How to read the query. ``"dna"`` ignores case, expands IUPAC codes such as ``N`` and
    ///     ``R``, and also finds the reverse complement. ``"ssdna"`` does the same on the given
    ///     strand only. ``"exact"`` matches the characters as given, case included, with no IUPAC
    ///     codes and no reverse complement. ``"protein"`` ignores case.
    ///
    /// Returns
    /// -------
    /// list of Locus
    ///     One `Locus` per hit. ``locus.sequence`` is the text it covers, and ``locus.start`` and
    ///     ``locus.end`` are its first and last `Position`. A hit on the reverse strand reads in
    ///     that direction.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``sequence_kind`` is not one of the values above.
    ///
    /// See Also
    /// --------
    /// Repository.search : Search several sequence graphs at once.
    /// build_index : Speed up repeated searches of a large graph.
    ///
    /// Examples
    /// --------
    /// >>> graph = repo.import_sequence("AAAGAATTCAAA", name="demo")
    /// >>> [(hit.sequence, hit.strand) for hit in graph.search("GAATTC")]
    /// [('GAATTC', '+'), ('GAATTC', '-')]
    /// >>> [hit.sequence for hit in graph.search("gaNttc", sequence_kind="ssdna")]
    /// ['GAATTC']
    #[pyo3(signature = (query, sequence_kind="dna"))]
    pub fn search(
        &self,
        query: &str,
        sequence_kind: &str,
    ) -> PyResult<Vec<crate::python_api::graph_search::PyGraphLocus>> {
        let kind = parse_sequence_kind(sequence_kind)?;
        let context = self.context.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "search() requires a Repository context; obtain SequenceGraph via Repository",
            )
        })?;
        let conn = context.graph().conn();
        let graph = current_graph(context, &self.id)?;
        let matcher =
            GenGraphMatcher::new_with_sequence_kind(conn, context.workspace(), graph, kind);

        let gen_dir = context.workspace().ensure_gen_dir();
        let index_path = gen_dir
            .join("search_index")
            .join(format!("{}.bin", self.id));
        let index = fs::read(&index_path)
            .ok()
            .and_then(|bytes| SeedIndex::from_bytes_with_header(&bytes, 16).ok())
            .filter(|index| index.is_valid_for(&matcher));

        let query_bytes = query.as_bytes();
        let matches = match index {
            Some(idx) => matcher
                .find_all_with_seed_index(&idx, query_bytes)
                .unwrap_or_else(|_| matcher.find_all(query_bytes)),
            None => matcher.find_all(query_bytes),
        };

        // A hit that crosses a zero-width routing block lists an empty slice for it, and routes
        // that differ only in the routing blocks they cross find the same hit again. Neither
        // changes what the hit reads, so each hit is reported once, without empty slices. An
        // insertion inside a node loops its routing block back onto the node, and a hit that
        // wraps around that loop reads a block twice, which no route of the graph does.
        let mut hits: Vec<GraphLocus> = vec![];
        for mut locus in matches {
            locus.slices.retain(|slice| slice.end > slice.start);
            let revisits = locus.slices.iter().enumerate().any(|(index, slice)| {
                locus.slices[..index]
                    .iter()
                    .any(|earlier| earlier.block == slice.block)
            });
            if !revisits && !hits.contains(&locus) {
                hits.push(locus);
            }
        }
        let sequence_graph = Rc::new(self.clone());
        Ok(hits
            .into_iter()
            .map(|locus| {
                PyGraphLocus::from_search_hit(locus, context.clone())
                    .attached_to(Some(Rc::clone(&sequence_graph)))
            })
            .collect())
    }

    /// A `Locus` snapshot of the current path at the time of access.
    ///
    /// Later edits leave this snapshot unchanged. Read ``graph.current_path`` again
    /// for the updated path. ``graph[:]`` is shorthand for this read-only property.
    /// An empty path gives a locus of length zero. A missing path raises `ValueError`.
    /// Use `all_sequences` for distinct sequences across routes, or `set_path` to
    /// choose a complete route for indexing and default FASTA export.
    #[getter]
    fn current_path(&self) -> PyResult<PyGraphLocus> {
        self.current_locus()
    }

    /// Read a `Position` or a slice of the graph's current path.
    ///
    /// Slice bounds are zero-based and half-open. ``graph[:]`` returns the entire path,
    /// even when it has no bases. Other empty slices and out-of-range indices
    /// raise `IndexError`. A missing current path or a step other than 1 raises `ValueError`.
    #[gen_stub(override_return_type(type_repr = "Position | Locus", imports = ()))]
    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let path = self.current_locus()?;
        // A whole path can be empty, while a slice selecting no bases is invalid.
        if let Ok(slice) = key.cast::<PySlice>()
            && slice.getattr("start")?.is_none()
            && slice.getattr("stop")?.is_none()
            && slice.getattr("step")?.is_none()
        {
            return Py::new(key.py(), path).map(Py::into_any);
        }
        path.__getitem__(key)
    }

    /// Make a complete forward `Locus` the current path without changing any graph edges.
    ///
    /// This changes the coordinates used by indexing, `region` and plots with
    /// ``align_path=True``, as well as the default FASTA output. To inspect a route
    /// without selecting it, use `compose`.
    ///
    /// The locus omits the zero-width sentinels. Its first base must follow
    /// ``graph.source`` and its last base must lead to ``graph.sink``. Every join
    /// must still exist. A partial or disconnected route raises ``ValueError``.
    /// An empty locus is valid only for a direct source-to-sink bypass.
    ///
    /// Examples
    /// --------
    /// >>> original = graph.current_path
    /// >>> variant = graph.add_variant(graph[2], "TT")
    /// >>> graph.set_path(path=graph.compose([variant]))
    /// >>> graph.set_path(path=original)
    fn set_path(&self, path: &PyGraphLocus) -> PyResult<()> {
        set_path(self, path)
    }

    /// The `Locus` between two coordinates of the current path.
    ///
    /// Integer bounds are zero-based and half-open. ``graph.locus(4, 8)`` covers
    /// offsets 4 through 7, even on an unnamed graph. Both bounds must be in range.
    /// Use ``graph[4:8]`` for Python slice clipping.
    ///
    /// Two `Position` arguments include **both** bases. For example,
    /// ``graph.locus(graph[4], graph[7])`` covers the same four bases. Supply positions
    /// in reading order on the current path's strand. This returns a single route.
    /// Use `subgraph` to keep alternatives between the endpoints.
    ///
    /// Parameters
    /// ----------
    /// start : int or Position
    ///     First base of the span.
    /// end : int or Position
    ///     Base just past the end of the span for an int, or the last base of the span for a
    ///     `Position`. Pass two ints or two positions, not a mix.
    ///
    /// Returns
    /// -------
    /// Locus
    ///     Read its sequence or pass its endpoints to an edit. The locus itself
    ///     can be used with `Repository.stitch` or a widget's ``go_to()``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the span is empty, lies outside the current path, or covers more than one route, or
    ///     a position is not on the current path or comes after the end position.
    /// TypeError
    ///     If the arguments are not two ints or two positions.
    ///
    /// Examples
    /// --------
    /// >>> graph = repo.import_sequence("AAAACCCCGGGGTTTT", name="demo")
    /// >>> graph.locus(4, 8).sequence
    /// 'CCCC'
    /// >>> first = graph.locus(4, 5).start
    /// >>> graph.locus(first, first + 3).sequence
    /// 'CCCC'
    // A `backbone` argument naming another path to count along belongs here once named paths are
    // supported; until then coordinates always follow the current path.
    pub fn locus(
        &self,
        #[gen_stub(override_type(type_repr = "int | Position", imports = ()))] start: &Bound<
            '_,
            PyAny,
        >,
        #[gen_stub(override_type(type_repr = "int | Position", imports = ()))] end: &Bound<
            '_,
            PyAny,
        >,
    ) -> PyResult<PyGraphLocus> {
        if let (Ok(first), Ok(last)) = (
            start.extract::<PyRef<PyPosition>>(),
            end.extract::<PyRef<PyPosition>>(),
        ) {
            let context = self.require_context("locus()")?;
            let first = path_coordinate(context, &self.id, &first.position)?;
            let last = path_coordinate(context, &self.id, &last.position)?;
            if last < first {
                return Err(PyValueError::new_err(
                    "locus needs the start position to come before the end position on the current path",
                ));
            }
            return self.coordinate_locus(first, last + 1);
        }
        let (Ok(start), Ok(end)) = (start.extract::<i64>(), end.extract::<i64>()) else {
            return Err(PyTypeError::new_err(
                "locus needs two integers or two Positions",
            ));
        };
        if start < 0 || end <= start {
            return Err(PyValueError::new_err(format!(
                "locus needs 0 <= start < end, got start={start}, end={end}"
            )));
        }
        self.coordinate_locus(start, end)
    }

    /// The `Locus` a region string names, without editing anything.
    ///
    /// Use ``"name:start-end"`` with a graph, path or annotation name. Coordinates are
    /// zero-based and exclude the end. A graph name uses its current path when present,
    /// so upstream edits can shift the bases under the same region string. Use `locus`
    /// for an unnamed graph.
    ///
    /// Parameters
    /// ----------
    /// region : str
    ///     The region, such as ``"chr1:100-110"``.
    ///
    /// Returns
    /// -------
    /// Locus
    ///     The span the region covers.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the name cannot be resolved, belongs to another graph, or the interval
    ///     is empty, out of range or ambiguous across routes.
    ///
    /// Examples
    /// --------
    /// >>> graph.region("demo:4-8").sequence
    /// 'CCCC'
    pub fn region(&self, region: &str) -> PyResult<PyGraphLocus> {
        let context = self.require_context("region()")?;
        let target = locus_from_region(context, region, &self.collection_name, &self.sample_name)?;
        self.attach_locus(context, target)
    }

    /// Every distinct sequence that a route through the graph spells.
    ///
    /// Routes that spell the same bases are listed once. On a circular graph,
    /// each route stops at the origin before another pass. The whole list is built at once, so a
    /// graph with a very large number of routes, such as a big combinatorial library, takes time
    /// and memory.
    ///
    /// Returns
    /// -------
    /// list of Sequence
    ///     The sequences, sorted by their bases. ``str(sequence)`` gives the bases.
    ///
    /// Examples
    /// --------
    /// >>> graph = repo.import_sequence("AAAACCCCGGGGTTTT", name="alternatives")
    /// >>> hit = graph.locus(4, 8)
    /// >>> variant = graph.add_variant((hit.start, hit.end), "AAAA")
    /// >>> [str(sequence) for sequence in graph.all_sequences()]
    /// ['AAAAAAAAGGGGTTTT', 'AAAACCCCGGGGTTTT']
    fn all_sequences(&self) -> PyResult<Vec<PySequence>> {
        let context = self.require_context("all_sequences()")?;
        Ok(distinct_sequences(context, &self.id)?
            .into_iter()
            .map(PySequence::unnamed)
            .collect())
    }

    /// IPython display hook — called when a cell ends with a SequenceGraph.
    #[gen_stub(skip)]
    fn _ipython_display_(slf: &Bound<'_, PySequenceGraph>) -> PyResult<()> {
        display_widget(slf.as_any())
    }

    /// Build a search index for this sequence graph.
    ///
    /// The index stores k-mers, including those that span node junctions, and is saved under the
    /// repository's ``.gen/search_index`` folder. `search` and `Repository.search` load it
    /// automatically, which speeds up repeated searches of a large graph.
    ///
    /// Parameters
    /// ----------
    /// sequence_kind : {"dna", "ssdna", "exact", "protein"}, default "dna"
    ///     How sequences are read, as in `search`. Searches only use an index built with the same
    ///     kind.
    /// k : int, default 16
    ///     Length of the indexed k-mers.
    ///
    /// See Also
    /// --------
    /// Repository.build_index : Index every sequence graph in the repository.
    /// clear_index : Remove the index again.
    #[pyo3(signature = (sequence_kind="dna", k=16))]
    pub fn build_index(&self, sequence_kind: &str, k: usize) -> PyResult<()> {
        let kind = parse_sequence_kind(sequence_kind)?;
        let context = self.context.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "build_index() requires a Repository context; obtain SequenceGraph via Repository",
            )
        })?;
        let gen_dir = context.workspace().ensure_gen_dir();
        let index_dir = gen_dir.join("search_index");
        fs::create_dir_all(&index_dir)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create index dir: {e}")))?;
        let conn = context.graph().conn();
        let graph = BlockGroup::get_graph(conn, context.workspace(), &self.id, None)
            .map_err(block_group_err_to_pyerr)?;
        let matcher =
            GenGraphMatcher::new_with_sequence_kind(conn, context.workspace(), graph, kind);
        let normalized = kind != SequenceKind::Exact;
        let index = SeedIndex::build(&matcher, k, normalized);
        let path = index_dir.join(format!("{}.bin", self.id));
        let bytes = index
            .to_bytes_with_header()
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to serialize index: {e}")))?;
        fs::write(&path, bytes)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to write index: {e}")))?;
        Ok(())
    }

    /// Remove this sequence graph's search index, if it has one.
    pub fn clear_index(&self) -> PyResult<()> {
        let context = self.context.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(
                "clear_index() requires a Repository context; obtain SequenceGraph via Repository",
            )
        })?;
        let gen_dir = context.workspace().ensure_gen_dir();
        let path = gen_dir
            .join("search_index")
            .join(format!("{}.bin", self.id));
        if path.exists() {
            fs::remove_file(&path)
                .map_err(|e| PyRuntimeError::new_err(format!("Failed to delete index: {e}")))?;
        }
        Ok(())
    }

    /// The distinct nodes immediately upstream of ``node``, including the start if adjacent.
    ///
    /// Follows the current routes through zero-width junctions without changing the graph.
    /// Raises ``ValueError`` if the node is absent or has been split by an edit.
    fn predecessors(&self, node: &PyGraphNode) -> PyResult<Vec<PyGraphNode>> {
        self.adjacent_nodes(node, Incoming)
    }

    /// The distinct nodes immediately downstream of ``node``, including the end if adjacent.
    ///
    /// Follows the current routes through zero-width junctions without changing the graph.
    /// Raises ``ValueError`` if the node is absent or has been split by an edit.
    ///
    /// Examples
    /// --------
    /// >>> first_nodes = graph.successors(graph.source.node)
    fn successors(&self, node: &PyGraphNode) -> PyResult<Vec<PyGraphNode>> {
        self.adjacent_nodes(node, Outgoing)
    }

    /// Alias for `successors`, following NetworkX's directed graph convention.
    /// Returns downstream neighbors only. Use `predecessors` for upstream neighbors.
    fn neighbors(&self, node: &PyGraphNode) -> PyResult<Vec<PyGraphNode>> {
        self.successors(node)
    }

    /// Number of distinct predecessors of ``node``, counting parallel connections once.
    fn in_degree(&self, node: &PyGraphNode) -> PyResult<usize> {
        self.degree(node, Incoming)
    }

    /// Number of distinct successors of ``node``, counting parallel connections once.
    fn out_degree(&self, node: &PyGraphNode) -> PyResult<usize> {
        self.degree(node, Outgoing)
    }

    /// Whether a directed path leads from ``source`` to ``target`` in the current graph.
    ///
    /// A node reaches itself in zero steps. Indirect routes count. To test whether
    /// two bases are directly adjacent in reading order, use ``right in (left + 1)``
    /// on their positions. Raises ``ValueError`` if either node is absent.
    fn has_path(&self, source: &PyGraphNode, target: &PyGraphNode) -> PyResult<bool> {
        let source = source.block();
        let target = target.block();
        let graph = self.navigation_graph(&[source, target])?;
        Ok(has_path_connecting(&graph, source, target, None))
    }

    /// The graph as a Python dict, for analysis with your own code.
    ///
    /// This snapshot includes junctions and connections before pruning. A route in it
    /// may be absent from the current graph. Use `successors` and `predecessors` to
    /// navigate current routes through junctions.
    ///
    /// Editing the dictionary leaves the repository unchanged. Refresh it after edits.
    /// The `Node` objects still use the repository to read sequence and positions.
    /// Each ``edge_id`` is a hashable `HashId` you can compare across snapshots.
    ///
    /// The dict has two keys:
    ///
    /// - ``nodes``: a list of every `Node`.
    /// - ``edges``: a dict from a ``(source, target)`` pair of nodes to a list of the connections
    ///   between them. Each connection is a dict with ``edge_id``, ``source_strand`` and
    ///   ``target_strand`` (``"+"`` or ``"-"``, the strand on which it leaves the source and enters
    ///   the target), ``chromosome_index`` and ``phased``.
    ///
    /// Returns
    /// -------
    /// dict
    ///     The nodes and connections of the graph.
    ///
    /// Examples
    /// --------
    /// >>> graph_dict = graph.to_dict()
    /// >>> for (source, target), connections in graph_dict["edges"].items():
    /// ...     print(source.sequence, "->", target.sequence, len(connections))
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.require_context("to_dict()")?;
        let conn = context.graph().conn();
        let graph = BlockGroup::get_graph(conn, context.workspace(), &self.id, None)
            .map_err(block_group_err_to_pyerr)?;
        let dict = PyDict::new(py);
        let sequence_graph = Rc::new(self.clone());
        let nodes: Vec<PyGraphNode> = graph
            .nodes()
            .map(|node| {
                PyGraphNode::new(node.node_id, node.sequence_start, node.sequence_end)
                    .attached_to(Some(Rc::clone(&sequence_graph)))
            })
            .collect();
        dict.set_item("nodes", nodes)?;
        let edges = PyDict::new(py);
        for (src, dst, edge_weights) in graph.all_edges() {
            let weights: PyResult<Vec<_>> = edge_weights
                .iter()
                .map(|w| {
                    let d = PyDict::new(py);
                    d.set_item("edge_id", PyHashId::new(w.edge_id))?;
                    d.set_item("source_strand", w.source_strand.to_string())?;
                    d.set_item("target_strand", w.target_strand.to_string())?;
                    d.set_item("chromosome_index", w.chromosome_index)?;
                    d.set_item("phased", w.phased)?;
                    Ok(d)
                })
                .collect();
            edges.set_item(
                (
                    PyGraphNode::new(src.node_id, src.sequence_start, src.sequence_end)
                        .attached_to(Some(Rc::clone(&sequence_graph))),
                    PyGraphNode::new(dst.node_id, dst.sequence_start, dst.sequence_end)
                        .attached_to(Some(Rc::clone(&sequence_graph))),
                ),
                weights?,
            )?;
        }
        dict.set_item("edges", edges)?;
        Ok(dict.into_pyobject(py)?.into_any().unbind())
    }

    /// The nodes that every path from ``start`` to ``end`` goes through, in path order.
    ///
    /// These are the *dominators* of ``end``: a node ``d`` dominates a node ``n`` when every path
    /// from the source to ``n`` goes through ``d``. A node on one branch of a fork is not on the
    /// list, because another branch avoids it.
    ///
    /// Paths follow the direction of the graph's connections and cover the routes that sequence
    /// reading sees, so a route removed by an edit does not count, while an alternative kept with
    /// `add_variant` does. Each position stands for the whole node it is on, whatever its strand.
    /// Both boundary nodes are excluded in full, even when a bound lies midway through
    /// a node. Nodes without sequence are omitted too.
    ///
    /// Use this to find possible cut sites shared by all designs without enumerating
    /// a library. Equal bases on separate branches can be conserved without belonging
    /// to a shared node. A part annotation may also span several nodes.
    ///
    /// Parameters
    /// ----------
    /// start : Position, optional
    ///     A position on the node the paths leave. Defaults to the start of the graph.
    /// end : Position, optional
    ///     A position on the node the paths arrive at. Defaults to the end of the graph.
    ///
    /// Returns
    /// -------
    /// list of Node
    ///     The nodes, nearest to ``start`` first. Empty if there are none or if ``end`` cannot be
    ///     reached from ``start``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If this graph does not hold the base at a given position.
    ///
    /// Examples
    /// --------
    /// >>> [node.sequence for node in graph.mandatory_nodes()]
    /// >>> [left] = graph.search("GAATTC", sequence_kind="ssdna")
    /// >>> [right] = graph.search("GGATCC", sequence_kind="ssdna")
    /// >>> shared = graph.mandatory_nodes(start=left.end, end=right.start)
    #[pyo3(signature = (start=None, end=None))]
    fn mandatory_nodes(
        &self,
        start: Option<PyRef<'_, PyPosition>>,
        end: Option<PyRef<'_, PyPosition>>,
    ) -> PyResult<Vec<PyGraphNode>> {
        let context = self.require_context("mandatory_nodes()")?;
        let graph = current_graph(context, &self.id)?;
        let endpoint = |position: Option<PyRef<'_, PyPosition>>,
                        is_sentinel: fn(HashId) -> bool| {
            match position {
                Some(position) => require_blocks(&graph, &[position.position])
                    .map(|blocks| blocks.first().copied()),
                None => Ok(graph.nodes().find(|block| is_sentinel(block.node_id))),
            }
        };
        let (Some(source), Some(target)) =
            (endpoint(start, is_start_node)?, endpoint(end, is_end_node)?)
        else {
            return Ok(vec![]);
        };
        // Petgraph walks from the target back to the source, and yields nothing when the target
        // is unreachable.
        let sequence_graph = Rc::new(self.clone());
        let mut mandatory = simple_fast(&graph, source)
            .dominators(target)
            .into_iter()
            .flatten()
            .filter(|&node| node != source && node != target && node.length() > 0)
            .map(|node| {
                PyGraphNode::new(node.node_id, node.sequence_start, node.sequence_end)
                    .attached_to(Some(Rc::clone(&sequence_graph)))
            })
            .collect::<Vec<_>>();
        mandatory.reverse();
        Ok(mandatory)
    }

    /// The graph as a `rustworkx.PyDiGraph`.
    ///
    /// This snapshot includes junctions and unpruned connections. Rebuild it after edits.
    /// Each node's data is a dict whose ``key`` is the `Node`. Each edge's data is the list of
    /// connection dicts described in `to_dict`. Requires the optional ``rustworkx`` package.
    ///
    /// Returns
    /// -------
    /// rustworkx.PyDiGraph
    ///     A directed graph of the sequence graph's nodes and connections.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If ``rustworkx`` is not installed.
    fn to_rustworkx(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.require_context("to_rustworkx()")?;
        let conn = context.graph().conn();
        let graph = BlockGroup::get_graph(conn, context.workspace(), &self.id, None)
            .map_err(block_group_err_to_pyerr)?;
        {
            let rustworkx = PyModule::import(py, "rustworkx").map_err(|_| {
                pyo3::exceptions::PyModuleNotFoundError::new_err(
                    "rustworkx is not installed. Run: pip install rustworkx",
                )
            })?;
            let py_digraph = rustworkx.getattr("PyDiGraph")?.call0()?;
            let sequence_graph = Rc::new(self.clone());
            let mut node_map: HashMap<GraphNode, usize> = HashMap::new();
            for node in graph.nodes() {
                let node_data = PyDict::new(py);
                node_data.set_item(
                    "key",
                    PyGraphNode::new(node.node_id, node.sequence_start, node.sequence_end)
                        .attached_to(Some(Rc::clone(&sequence_graph))),
                )?;
                let index: usize = py_digraph
                    .call_method1("add_node", (node_data,))?
                    .extract()?;
                node_map.insert(node, index);
            }
            for (src, dst, edge_weights) in graph.all_edges() {
                let weights: PyResult<Vec<_>> = edge_weights
                    .iter()
                    .map(|w| {
                        let d = PyDict::new(py);
                        d.set_item("edge_id", PyHashId::new(w.edge_id))?;
                        d.set_item("source_strand", w.source_strand.to_string())?;
                        d.set_item("target_strand", w.target_strand.to_string())?;
                        d.set_item("chromosome_index", w.chromosome_index)?;
                        d.set_item("phased", w.phased)?;
                        Ok(d)
                    })
                    .collect();
                py_digraph.call_method1("add_edge", (node_map[&src], node_map[&dst], weights?))?;
            }
            Ok(py_digraph.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// The graph as a `networkx.DiGraph`.
    ///
    /// This snapshot includes junctions and unpruned connections. Rebuild it after edits.
    /// Nodes are `Node` objects. Each edge's ``attr_dict`` is the list of connection dicts
    /// described in `to_dict`. Requires the optional ``networkx`` package.
    ///
    /// Returns
    /// -------
    /// networkx.DiGraph
    ///     A directed graph of the sequence graph's nodes and connections.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If ``networkx`` is not installed.
    ///
    /// Examples
    /// --------
    /// >>> import networkx
    /// >>> nx_graph = graph.to_networkx()
    /// >>> networkx.is_directed_acyclic_graph(nx_graph)
    /// True
    fn to_networkx(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.require_context("to_networkx()")?;
        let conn = context.graph().conn();
        let graph = BlockGroup::get_graph(conn, context.workspace(), &self.id, None)
            .map_err(block_group_err_to_pyerr)?;
        {
            let networkx = PyModule::import(py, "networkx").map_err(|_| {
                pyo3::exceptions::PyModuleNotFoundError::new_err(
                    "networkx is not installed. Run: pip install networkx",
                )
            })?;
            let nx_digraph = networkx.getattr("DiGraph")?.call0()?;
            let sequence_graph = Rc::new(self.clone());
            for node in graph.nodes() {
                nx_digraph.call_method(
                    "add_node",
                    (
                        PyGraphNode::new(node.node_id, node.sequence_start, node.sequence_end)
                            .attached_to(Some(Rc::clone(&sequence_graph))),
                    ),
                    None,
                )?;
            }
            for (src, dst, edge_weights) in graph.all_edges() {
                let weights: PyResult<Vec<_>> = edge_weights
                    .iter()
                    .map(|w| {
                        let d = PyDict::new(py);
                        d.set_item("edge_id", PyHashId::new(w.edge_id))?;
                        d.set_item("source_strand", w.source_strand.to_string())?;
                        d.set_item("target_strand", w.target_strand.to_string())?;
                        d.set_item("chromosome_index", w.chromosome_index)?;
                        d.set_item("phased", w.phased)?;
                        Ok(d)
                    })
                    .collect();
                let kwargs = PyDict::new(py);
                kwargs.set_item("attr_dict", weights?)?;
                nx_digraph.call_method(
                    "add_edge",
                    (
                        PyGraphNode::new(src.node_id, src.sequence_start, src.sequence_end)
                            .attached_to(Some(Rc::clone(&sequence_graph))),
                        PyGraphNode::new(dst.node_id, dst.sequence_start, dst.sequence_end)
                            .attached_to(Some(Rc::clone(&sequence_graph))),
                    ),
                    Some(&kwargs),
                )?;
            }
            Ok(nx_digraph.into_pyobject(py)?.into_any().unbind())
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySequenceGraph {
    /// Write the sequence graphs of this graph's sample to a FASTA file.
    ///
    /// This writes the **whole sample** in this collection. The default export follows
    /// current paths, so newly added alternatives may be absent. For just one graph's
    /// current sequence, read ``graph.current_path.sequence``.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the FASTA file to write.
    /// all_sequences : bool, default False
    ///     Enumerate distinct sequences as in `all_sequences`, with headers such as
    ///     ``chr1.1`` and ``chr1.2``. Large libraries can produce exponentially many records.
    #[pyo3(signature = (filename, all_sequences=false))]
    fn export_fasta(&self, filename: String, all_sequences: bool) -> PyResult<()> {
        let ctx = self.require_context("export_fasta()")?;
        if all_sequences {
            return export_all_sequences_fasta(
                ctx,
                &self.collection_name,
                Some(&self.sample_name),
                &PathBuf::from(&filename),
            );
        }
        let conn = ctx.graph().conn();
        export_fasta(
            conn,
            ctx.workspace(),
            &self.collection_name,
            Some(&self.sample_name),
            &PathBuf::from(&filename),
            None,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to export FASTA '{}': {e}", filename)))
    }

    /// Write the sequence graphs of this graph's sample to a GFA file.
    ///
    /// This writes nodes, edges and paths for the **whole sample** in this collection.
    /// The file can include retired connections after edits. Use `export_fasta` for
    /// the sequences of current paths.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the GFA file to write.
    /// node_max : int, optional
    ///     Split nodes longer than this many bases into several segments.
    #[pyo3(signature = (filename, node_max=None))]
    fn export_gfa(&self, filename: String, node_max: Option<i64>) -> PyResult<()> {
        let ctx = self.require_context("export_gfa()")?;
        let conn = ctx.graph().conn();
        export_gfa(
            conn,
            ctx.workspace(),
            &self.collection_name,
            &PathBuf::from(&filename),
            &self.sample_name,
            node_max,
            None,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to export GFA '{}': {e}", filename)))
    }

    /// Write the sequence graphs of this graph's sample to a GenBank file, with their annotations.
    ///
    /// This writes current paths for the **whole sample** in this collection. Only
    /// stored annotations that project onto those paths are included. Tracks attached
    /// with `Repository.import_annotations` are visible in `annotations` but omitted
    /// from GenBank output.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the GenBank file to write.
    fn export_genbank(&self, filename: String) -> PyResult<()> {
        let ctx = self.require_context("export_genbank()")?;
        let conn = ctx.graph().conn();
        let writer = fs::File::create(&filename).map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to create '{}': {e}", filename))
        })?;
        export_genbank(
            conn,
            ctx.workspace(),
            &self.collection_name,
            &self.sample_name,
            writer,
            None,
        )
        .map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to export GenBank '{}': {e}", filename))
        })
    }

    /// Every annotation on this sequence graph.
    ///
    /// Annotations stored in the repository, such as GenBank features and those added with
    /// `add_annotation`, come first. The features of files recorded with
    /// `Repository.import_annotations` follow, read in full. Their `Annotation.track`
    /// uses the display name supplied at import or the file name. Check the current
    /// path before using file features as edit targets. An upstream insertion or
    /// deletion can shift the bases under the file's fixed coordinates.
    ///
    /// Returns
    /// -------
    /// list of Annotation
    ///     The annotations.
    ///
    /// See Also
    /// --------
    /// get_annotation : The one annotation with a given name.
    /// get_annotations : The annotations with a given name, kind or track.
    ///
    /// Examples
    /// --------
    /// >>> names = [annotation.name for annotation in graph.annotations]
    // PyO3 derives its wrapper names from the Rust name, so a getter called `annotations` would
    // clash with the `get_annotations` method.
    #[getter(annotations)]
    fn all_annotations(&self) -> PyResult<Vec<PyAnnotation>> {
        let ctx = self.require_context("annotations")?;
        let conn = ctx.graph().conn();
        let bg_id = self.id;
        let annotations = Annotation::query_with_lineage(
            conn,
            &self.collection_name,
            &self.sample_name,
            &self.name,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let sequence_graph = Rc::new(self.clone());
        let mut result: Vec<PyAnnotation> = annotations
            .into_iter()
            .map(|a| PyAnnotation {
                file_kind: None,
                ann_segments: annotation_segments(conn, &a, None),
                inner: a,
                context: Some(ctx.clone()),
                source_block_group_id: Some(bg_id),
                locus: None,
                sequence_graph: Some(Rc::clone(&sequence_graph)),
            })
            .collect();
        // Lineage selects by graph name, so it also finds annotations wholly
        // outside a derived piece. Compare node-local slices before exposing them.
        if !result.is_empty() {
            let graph = current_graph(ctx, &self.id)?;
            let mut ranges = HashMap::new();
            for block in graph.nodes() {
                ranges
                    .entry(block.node_id)
                    .or_insert_with(Vec::new)
                    .push(block.sequence_start..block.sequence_end);
            }
            result.retain(|annotation| {
                annotation.ann_segments.iter().any(|segment| {
                    ranges.get(&segment.node_id).is_some_and(|slices| {
                        slices.iter().any(|slice| {
                            slice.start < segment.range.end && segment.range.start < slice.end
                        })
                    })
                })
            });
        }
        result.extend(self.file_annotations(ctx)?);
        Ok(result)
    }

    /// The annotations of this sequence graph that match every given filter.
    ///
    /// With no arguments, this is the same list as `annotations`.
    ///
    /// Parameters
    /// ----------
    /// name : str, optional
    ///     Keep only annotations with exactly this name.
    /// kind : str, optional
    ///     Keep only annotations of this feature type, such as ``"CDS"``. See `Annotation.kind`.
    /// track : str, optional
    ///     Keep only annotations in this track, such as the name of an imported file.
    ///
    /// Returns
    /// -------
    /// list of Annotation
    ///     The matching annotations. Empty when nothing matches.
    ///
    /// See Also
    /// --------
    /// get_annotation : The one annotation with a given name.
    ///
    /// Examples
    /// --------
    /// >>> coding = plasmid.get_annotations(kind="CDS")
    #[pyo3(signature = (name=None, *, kind=None, track=None))]
    fn get_annotations(
        &self,
        name: Option<&str>,
        kind: Option<&str>,
        track: Option<&str>,
    ) -> PyResult<Vec<PyAnnotation>> {
        let mut annotations = self.all_annotations()?;
        annotations.retain(|annotation| annotation.matches(name, kind, track));
        Ok(annotations)
    }

    /// The one annotation with a given name.
    ///
    /// Names often repeat within a graph. In pUC19, for example, ``bla`` names both a gene and its
    /// signal peptide. Rather than pick one of several matches, this raises an error that lists
    /// them. Narrow the choice with ``kind`` or ``track``, or take the whole list from
    /// `get_annotations`.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Exact name of the annotation.
    /// kind : str, optional
    ///     Feature type it must have, such as ``"CDS"``. See `Annotation.kind`.
    /// track : str, optional
    ///     Track it must be in, such as the name of an imported file.
    ///
    /// Returns
    /// -------
    /// Annotation
    ///     The annotation.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If no annotation matches, or more than one does.
    ///
    /// Examples
    /// --------
    /// >>> bla = plasmid.get_annotation("bla", kind="gene")
    /// >>> plasmid.replace((bla.locus.start, bla.locus.end), "ATGTAA")
    #[pyo3(signature = (name, *, kind=None, track=None))]
    fn get_annotation(
        &self,
        name: &str,
        kind: Option<&str>,
        track: Option<&str>,
    ) -> PyResult<PyAnnotation> {
        let annotations = self.all_annotations()?;
        let mut matches = annotations
            .iter()
            .filter(|annotation| annotation.matches(Some(name), kind, track));
        match (matches.next(), matches.next()) {
            (Some(annotation), None) => Ok(annotation.clone()),
            _ => Err(PyValueError::new_err(annotation_lookup_error(
                &annotations,
                &self.name,
                name,
                kind,
                track,
            ))),
        }
    }

    /// Add a named annotation over a span of this sequence graph.
    ///
    /// The annotation is stored in the repository and recorded as an operation. It is drawn by
    /// `plot` and listed in `annotations`, and it keeps covering the same bases after later edits
    /// elsewhere in the graph.
    ///
    /// Parameters
    /// ----------
    /// target : Locus
    ///     The span to annotate. It must cover at least one base of this sequence graph.
    ///     For introduced sequence, pass ``allele.locus``. Deletions and bypasses
    ///     introduce no bases to annotate. For a temporary label, construct an
    ///     `Annotation` directly.
    /// name : str
    ///     Name of the annotation.
    /// track : str, default "default"
    ///     Group to add it to. Plots can show and hide groups by name.
    ///
    /// Returns
    /// -------
    /// Annotation
    ///     The stored annotation.
    ///
    /// Examples
    /// --------
    /// >>> promoter = graph.add_annotation(graph.locus(0, 35), "promoter", track="parts")
    #[pyo3(signature = (target, name, track="default"))]
    fn add_annotation(
        &self,
        #[gen_stub(override_type(type_repr = "Locus", imports = ()))] target: &Bound<'_, PyAny>,
        name: &str,
        track: &str,
    ) -> PyResult<PyAnnotation> {
        let target = target.extract::<PyRef<PyGraphLocus>>().map_err(|_| {
            let introduced = target
                .extract::<PyRef<PyAllele>>()
                .map(|allele| allele.is_introduced());
            PyTypeError::new_err(match introduced {
                Ok(true) => "annotation target must be a Locus; pass allele.locus",
                Ok(false) => {
                    "annotation target must be a Locus; deletions have no bases to annotate"
                }
                Err(_) if target.is_none() => {
                    "annotation target must be a Locus, not None; deletions have no bases to annotate"
                }
                Err(_) => "annotation target must be a Locus",
            })
        })?;
        let target_locus = target.graph_locus();
        if target_locus.slices.is_empty() || target_locus.length() == 0 {
            return Err(PyValueError::new_err(
                "annotation target must cover at least one base",
            ));
        }
        let context = self.require_context("add_annotation()")?;
        let annotation_segments = annotation_segments_from_graph_locus(&target_locus);

        run_context_operation_write(
            context,
            |context| {
                let conn = context.graph().conn();
                let spans: Vec<AccessionSpan> = annotation_segments
                    .iter()
                    .map(|segment| AccessionSpan {
                        node_id: segment.node_id,
                        range: segment.range,
                        strand: segment.strand,
                    })
                    .collect();
                let accession = Accession::get_or_create(
                    conn,
                    &NewAccession {
                        name: name.to_string(),
                        block_group_id: self.id,
                        parent_accession_id: None,
                        spans,
                    },
                )
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                let annotation = Annotation::get_or_create(conn, name, track, &accession.id, None)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                AnnotationGroupSample::create(conn, track, &self.sample_name)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                let result = PyAnnotation {
                    file_kind: None,
                    inner: annotation,
                    context: Some(context.clone()),
                    ann_segments: annotation_segments.clone(),
                    source_block_group_id: Some(self.id),
                    locus: Some(target_locus),
                    sequence_graph: Some(Rc::new(self.clone())),
                };
                Ok((
                    result,
                    OperationSummary::new(
                        OperationInfo {
                            files: vec![],
                            description: "add_annotation".to_string(),
                        },
                        format!("add annotation '{name}' to track '{track}'"),
                    ),
                ))
            },
            |error| PyRuntimeError::new_err(format!("failed to add annotation: {error}")),
        )
    }

    /// Translate the whole graph or start at one base and follow every route from it.
    ///
    /// Each route ends at its first in-frame stop (included as ``*``) or the graph boundary.
    /// A frameshift can therefore shorten one protein and extend another. Translation from
    /// ``feature.locus.start`` follows the graph past the feature's end if necessary and
    /// does not splice separate segments.
    ///
    /// Parameters
    /// ----------
    /// start : Position, optional
    ///     First base to read, on its own strand. Omit to include every starting branch.
    ///     ``graph[0]`` selects only the first base of the current path.
    /// strand : {"forward", "reverse"}, optional
    ///     Direction for whole-graph translation. Defaults to forward. Use ``"reverse"``
    ///     to read from the opposite end. Omit this argument when supplying ``start``.
    /// frame : {0, 1, 2}, default 0
    ///     Number of bases already read in the initial codon. With ``0``, translation
    ///     begins at the first base. With ``1``, skip two bases to finish the partial
    ///     codon. With ``2``, skip one. A trailing incomplete codon is dropped.
    /// codon_table : int, default 1
    ///     NCBI genetic code number.
    /// name : str, optional
    ///     Name of the protein graph. Defaults to ``"{graph.name} (protein)"``.
    /// output_collection : str, optional
    ///     Collection for the protein graph. Defaults to this graph's collection.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     A new protein graph with the same sample name. Choose a different graph
    ///     name when translating another region into the same sample and collection.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``start`` is a `SuperPosition` or any other value besides a single `Position` or None.
    /// ValueError
    ///     If the start is a graph terminal, the base cannot be found, or both
    ///     ``start`` and ``strand`` are given.
    /// RuntimeError
    ///     If the strand, frame or genetic code is unknown, or the destination name is taken.
    ///
    /// Examples
    /// --------
    /// >>> protein = graph.translate()
    /// >>> gene = graph.get_annotation("bla", kind="gene")
    /// >>> protein = graph.translate(start=gene.locus.start, name="Bla")
    #[pyo3(signature = (start=None, *, strand=None, frame=0, codon_table=1, name=None, output_collection=None))]
    fn translate(
        &self,
        start: Option<PyRef<'_, PyPosition>>,
        strand: Option<&str>,
        frame: u8,
        codon_table: u8,
        name: Option<&str>,
        output_collection: Option<&str>,
    ) -> PyResult<PySequenceGraph> {
        if start.is_some() && strand.is_some() {
            return Err(PyValueError::new_err(
                "start already specifies the reading direction, omit strand",
            ));
        }
        let context = self.require_context("translate()")?;
        let conn = context.graph().conn();
        let workspace = context.workspace();
        let params = build_translation_params(
            output_collection.unwrap_or(&self.collection_name),
            name,
            strand,
            frame,
            codon_table,
        )?;
        let protein = run_translation_operation(context, &self.name, || match start {
            Some(start) => {
                let position = start.position;
                let point = NodePoint {
                    id: position.node_id,
                    coordinate: position.coordinate,
                    strand: position.strand,
                };
                translate_from_position(conn, workspace, &self.id, &point, params)
            }
            None => translate_block_group(conn, workspace, &self.id, params),
        })?;
        Ok(self.to_py_block_group(protein))
    }

    /// Reverse translate a protein graph into DNA with DNA Chisel.
    ///
    /// Install the optional dependency with ``python -m pip install "gen[codon]"``.
    /// Import ``gen.codon_optimization`` to check it is available. Gen reads the
    /// graph as amino acids and preserves translation automatically. It satisfies
    /// required constraints before optimizing preferences.
    ///
    /// Gen optimizes the current path first. Without a live current path, it favors
    /// chromosome-zero edges, then fewer edges. Shared residues keep their assigned
    /// codons as Gen covers remaining residues and deletions with representative paths.
    /// These paths can cover every residue without visiting every combination.
    ///
    /// Use `SequenceGraph.reverse_translate_with_paths` to check specific
    /// combinations and get their DNA sequences in order. If DNA Chisel
    /// raises ``NoSolutionError`` or a check fails, Gen saves no DNA graph.
    ///
    /// Parameters
    /// ----------
    /// constraints : iterable, optional
    ///     Required `DNA Chisel specifications <https://edinburgh-genome-foundry.github.io/DnaChisel/ref/builtin_specifications.html>`__
    ///     from ``gen.codon_optimization``.
    ///     Locations use DNA coordinates on each complete path. Only whole-sequence
    ///     ``AvoidPattern`` constraints with ``EnzymeSitePattern`` get an additional
    ///     graph-wide check, including junctions on unselected paths. For other constraints
    ///     such as GC content or plain motifs, supply all intended combinations to
    ///     `reverse_translate_with_paths` to check each one.
    /// objectives : iterable, optional
    ///     Preferences to optimize while satisfying the constraints. For codon usage,
    ///     pass ``CodonOptimize`` with a species or a custom ``codon_usage_table``.
    ///     Objectives guide the search and carry no guarantee for every route.
    /// codon_table : int, default 1
    ///     NCBI genetic code number. Choose host codon preferences in ``objectives``.
    /// output_collection : str, optional
    ///     Destination collection. Defaults to this graph's collection.
    /// name : str, optional
    ///     Name of the DNA graph. Defaults to ``"{graph.name} (DNA)"``. Choose a
    ///     distinct name to keep multiple results in the same sample and collection.
    /// seed : int, optional
    ///     Unsigned 32-bit integer to replay the starting codons and DNA Chisel
    ///     search with the same inputs and dependency versions. Omit for a fresh run.
    ///     Each call makes one attempt and restores NumPy's global random state.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     A new DNA graph with the same sample name and all live variants.
    ///     Gen stores only the reference as a named path.
    ///
    /// Raises
    /// ------
    /// ImportError
    ///     If DNA Chisel is missing.
    /// ValueError
    ///     For an unsupported residue, unknown genetic code or failed graph-wide check.
    ///
    /// Examples
    /// --------
    /// >>> from gen.codon_optimization import CodonOptimize
    /// >>> protein = repo.import_sequence("MKKW", name="peptide", sequence_type="AA")
    /// >>> dna = protein.reverse_translate(
    /// ...     objectives=[CodonOptimize(species="s_cerevisiae")], seed=42
    /// ... )
    #[pyo3(signature = (*, constraints=None, objectives=None, codon_table=1, output_collection=None, name=None, seed=None))]
    fn reverse_translate<'py>(
        slf: PyRef<'py, Self>,
        #[gen_stub(override_type(type_repr = "collections.abc.Iterable[typing.Any] | None", imports = ("collections.abc", "typing")))]
        constraints: Option<Bound<'py, PyAny>>,
        #[gen_stub(override_type(type_repr = "collections.abc.Iterable[typing.Any] | None", imports = ("collections.abc", "typing")))]
        objectives: Option<Bound<'py, PyAny>>,
        codon_table: u8,
        output_collection: Option<&str>,
        name: Option<&str>,
        seed: Option<u32>,
    ) -> PyResult<Self> {
        let (graph, _) = backtranslate(
            slf.py(),
            &slf,
            ReverseTranslationOptions {
                constraints,
                objectives,
                codon_table,
                output_collection: output_collection.unwrap_or(&slf.collection_name),
                name,
                seed,
            },
            &[],
        )?;
        Ok(slf.to_py_block_group(graph))
    }

    /// Reverse translate the graph and return the DNA graph and its projected paths.
    ///
    /// Pass an iterable of nonempty, live forward `Locus` objects from this
    /// graph, for example the result of `SequenceGraph.compose_many`. After the
    /// reference, Gen processes the loci in caller order. If you need both a double
    /// variant and its single variants, put the double variant first so its two new
    /// codons can be optimized together. Earlier assignments stay fixed. Gen checks
    /// each distinct combination, then covers remaining residues and deletions with
    /// representative routes. An empty list uses the same representatives as
    /// `SequenceGraph.reverse_translate` and returns no projected loci.
    ///
    /// Partial loci retain their chosen variants. Gen checks complete routes
    /// with reference flanks where possible, then clips the result. A locus
    /// that also forms a complete terminal bypass counts as complete.
    /// Only global restriction enzyme site constraints get a graph-wide check.
    ///
    /// The DNA graph retains all live variants and stores only the reference
    /// as a named path. A failed check leaves no derived graph.
    ///
    /// Unpack the result as ``dna, projected = protein.reverse_translate_with_paths(paths)``.
    /// Keep ``projected`` to match each input locus to its DNA in order, including
    /// duplicates. Each residue maps to three bases, so ``projected[0][3:6]`` is the
    /// second codon of the first selection. Calling ``dna.all_sequences()`` would
    /// collapse identical strings and could include additional combinations.
    ///
    /// Accepts the same options as `SequenceGraph.reverse_translate`, including ``seed`` for
    /// reproducible starting codons and optimization. For constraints and objectives,
    /// see the `DNA Chisel specifications <https://edinburgh-genome-foundry.github.io/DnaChisel/ref/builtin_specifications.html>`__.
    /// Install DNA Chisel with ``python -m pip install "gen[codon]"``.
    ///
    /// Examples
    /// --------
    /// >>> protein = repo.import_sequence("MKKW", name="toy", sequence_type="AA")
    /// >>> variant = protein.add_variant(protein[1], "F")
    /// >>> paths = protein.compose_many([[], [variant]])
    /// >>> dna, (original, edited) = protein.reverse_translate_with_paths(paths, seed=42)
    /// >>> original == dna[:]
    /// True
    #[expect(
        clippy::too_many_arguments,
        reason = "PyO3 exposes paths and the six reverse_translate options as separate arguments"
    )]
    #[pyo3(signature = (paths, *, constraints=None, objectives=None, codon_table=1, output_collection=None, name=None, seed=None))]
    fn reverse_translate_with_paths<'py>(
        &self,
        #[gen_stub(override_type(type_repr = "collections.abc.Iterable[Locus]", imports = ("collections.abc")))]
        paths: &Bound<'py, PyAny>,
        #[gen_stub(override_type(type_repr = "collections.abc.Iterable[typing.Any] | None", imports = ("collections.abc", "typing")))]
        constraints: Option<Bound<'py, PyAny>>,
        #[gen_stub(override_type(type_repr = "collections.abc.Iterable[typing.Any] | None", imports = ("collections.abc", "typing")))]
        objectives: Option<Bound<'py, PyAny>>,
        codon_table: u8,
        output_collection: Option<&str>,
        name: Option<&str>,
        seed: Option<u32>,
    ) -> PyResult<(PySequenceGraph, Vec<PyGraphLocus>)> {
        let (graph, projected) = backtranslate(
            paths.py(),
            self,
            ReverseTranslationOptions {
                constraints,
                objectives,
                codon_table,
                output_collection: output_collection.unwrap_or(&self.collection_name),
                name,
                seed,
            },
            &path_inputs(paths)?,
        )?;
        Ok(self.to_py_block_group(graph).with_loci(projected))
    }
}

impl PySequenceGraph {
    pub(super) fn with_loci(self, loci: Vec<GraphLocus>) -> (Self, Vec<PyGraphLocus>) {
        let owner = Rc::new(self.clone());
        let paths = loci
            .into_iter()
            .map(|locus| {
                PyGraphLocus::with_context(locus, self.context.clone())
                    .attached_to(Some(Rc::clone(&owner)))
            })
            .collect();
        (self, paths)
    }
}

impl PySequenceGraph {
    pub(crate) fn require_context(&self, method: &str) -> PyResult<&DbContext> {
        self.context.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "{method} requires a Repository context; obtain SequenceGraph via Repository"
            ))
        })
    }

    /// Wraps a sequence graph model with this sequence graph's database context.
    fn to_py_block_group(&self, bg: BlockGroup) -> Self {
        PySequenceGraph {
            id: bg.id,
            collection_name: bg.collection_name,
            sample_name: bg.sample_name,
            name: bg.name,
            context: self.context.clone(),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySequenceGraph {
    /// The zero-width position before every route's first base.
    ///
    /// Use ``graph.insert("N", after=graph.source)`` to prepend on every route.
    /// ``graph.start`` gives the first bases themselves, so ``after=graph.start`` inserts
    /// after the first base.
    #[getter]
    fn source(&self) -> PyResult<PyPosition> {
        self.boundary(PATH_START_NODE_ID)
    }

    /// The zero-width position after every route's last base.
    ///
    /// Use ``graph.insert("N", before=graph.sink)`` to append on every route.
    /// ``graph.end`` gives the last bases themselves, so ``before=graph.end`` inserts
    /// before the last base.
    #[getter]
    fn sink(&self) -> PyResult<PyPosition> {
        self.boundary(PATH_END_NODE_ID)
    }

    /// The first base of every route, the same as ``graph.source + 1``.
    ///
    /// A `Position` when all routes share their first base and a `SuperPosition` otherwise.
    /// Use ``graph.delete((graph.start, x))`` to delete every prefix through ``x``.
    /// A route without bases contributes ``graph.sink``.
    ///
    /// Examples
    /// --------
    /// >>> graph[0] in graph.start
    /// True
    #[getter]
    #[gen_stub(override_return_type(type_repr = "Position | SuperPosition", imports = ()))]
    fn start(&self, python: Python<'_>) -> PyResult<Py<PyAny>> {
        self.source()?.stepped(python, 1)
    }

    /// The last base of every route, the same as ``graph.sink - 1``.
    ///
    /// A `Position` when all routes share their last base and a `SuperPosition` otherwise.
    /// Use ``graph.delete((x, graph.end))`` to delete every suffix from ``x``.
    /// A route without bases contributes ``graph.source``.
    ///
    /// Examples
    /// --------
    /// >>> graph[-1] in graph.end
    /// True
    #[getter]
    #[gen_stub(override_return_type(type_repr = "Position | SuperPosition", imports = ()))]
    fn end(&self, python: Python<'_>) -> PyResult<Py<PyAny>> {
        self.sink()?.stepped(python, -1)
    }

    /// Debugging only. Store direct connections through the selected junctions
    /// and return the number resolved. A nonzero result records an operation.
    #[pyo3(name = "_resolve_junctions", signature = (*, after=None, before=None, message=None))]
    #[gen_stub(skip)]
    fn resolve_junctions(
        &self,
        after: Option<&Bound<'_, PyAny>>,
        before: Option<&Bound<'_, PyAny>>,
        message: Option<&str>,
    ) -> PyResult<usize> {
        if after.is_none() && before.is_none() {
            return Err(PyTypeError::new_err(
                "_resolve_junctions() needs after= or before=",
            ));
        }
        let after = after.map(positions_of).transpose()?.unwrap_or_default();
        let before = before.map(positions_of).transpose()?.unwrap_or_default();
        junctions::resolve(self, &after, &before, message)
    }

    /// Split a graph into ordered pieces in one transaction.
    ///
    /// Returns one more graph than there are breakpoints, in traversal order.
    /// An empty list copies the whole graph. Supply ``new_sample``, ``new_name`` or
    /// both. Each sample and graph name pair must be unique and available.
    ///
    /// Parameters
    /// ----------
    /// breakpoints : list of int or list of Position or list of Locus
    ///     Use one kind of breakpoint throughout, in traversal order.
    ///
    ///     - Increasing integer offsets cut inside the current path. A cut at 4
    ///       starts the next piece at ``graph[4]``.
    ///     - A forward `Position` starts the next piece and needs one preceding base.
    ///     - A nonempty forward `Locus` is included in both neighboring pieces.
    ///       Overlaps must be unbranched and disjoint. Use separate samples for them.
    /// new_sample : str or list of str, optional
    ///     One sample for all pieces or one name per piece. Defaults to the source sample.
    /// new_name : list of str, optional
    ///     One graph name per piece. Required when several pieces share a sample.
    ///     Keeping the source name lets pieces inherit later parent annotations.
    ///     Renaming copies a snapshot of stored annotations, excluding file tracks.
    ///     A permanent ``..`` prefix or suffix marks a clipped end in feature reading order.
    ///
    /// Examples
    /// --------
    /// Keep the graph name across three samples, or name three parts in one sample.
    ///
    /// >>> pieces = graph.chunks([4, 8], new_sample=["left", "middle", "right"])
    /// >>> parts = graph.chunks([4, 8], new_sample="parts", new_name=["x", "y", "z"])
    #[pyo3(signature = (breakpoints, *, new_sample=None, new_name=None))]
    #[gen_stub(override_return_type(type_repr = "list[SequenceGraph]", imports = ()))]
    fn chunks<'py>(
        slf: &Bound<'py, PySequenceGraph>,
        #[gen_stub(override_type(type_repr = "typing.Sequence[int] | typing.Sequence[Position] | typing.Sequence[Locus]", imports = ("typing")))]
        breakpoints: &Bound<'py, PyAny>,
        #[gen_stub(override_type(type_repr = "str | typing.Sequence[str] | None", imports = ("typing")))]
        new_sample: Option<&Bound<'py, PyAny>>,
        #[gen_stub(override_type(type_repr = "typing.Sequence[str] | None", imports = ("typing")))]
        new_name: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        PyModule::import(slf.py(), "gen._chunks")?
            .call_method1("chunks", (slf, breakpoints, new_sample, new_name))
    }

    /// Copy every route between the selected starts and ends into a new sample.
    ///
    /// The copy keeps the graph name. Pass two integers for a half-open interval,
    /// or pass forward positions separately to include both endpoints. In the
    /// position form, use ``None`` for an open end or a `SuperPosition` for several
    /// arms. Every endpoint must participate in a route, but parallel arms can
    /// remain separate.
    ///
    /// The copy has a current path only when the source's path crosses both
    /// boundaries. On an off-path copy, use `search` to find a route. To return
    /// an edited piece to its parent with `splice`, save the positions just
    /// outside the selected interval before editing.
    ///
    /// Parameters
    /// ----------
    /// new_sample : str
    ///     Name of the sample for the copy.
    /// start : Position, SuperPosition, int or None
    ///     First bases to include, or ``None`` for the graph start. With two integers,
    ///     the first is a zero-based coordinate along the current path.
    /// end : Position, SuperPosition, int or None
    ///     Last bases to include, or ``None`` for the graph end. With two integers,
    ///     the second is the exclusive end, as in a Python slice.
    /// relabel_nodes : bool, default False
    ///     Give each backing node a fresh identity, keeping its sequence hash and
    ///     coordinates. Stored annotations are copied and clipped to the selected
    ///     bases. A permanent ``..`` prefix or suffix on a copied annotation
    ///     marks a clipped start or end in feature reading order. By default
    ///     the subgraph shares nodes and inherits annotations unchanged.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The new sequence graph.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If a position is missing or on the reverse strand, a boundary occurs
    ///     twice on one route, or an endpoint has no route to the other side.
    ///
    /// Examples
    /// --------
    /// >>> graph = repo.import_sequence("AAAACCCCGGGG", name="parent")
    /// >>> piece = graph.subgraph("middle", 4, 8)
    /// >>> piece.current_path.sequence
    /// 'CCCC'
    /// >>> independent = graph.subgraph("copy", graph[4], graph[7], relabel_nodes=True)
    /// >>> independent.current_path.sequence
    /// 'CCCC'
    // Integer coordinates follow the current path. A `backbone` argument naming another path to
    // count along can be added once named paths are supported.
    #[pyo3(signature = (new_sample, start, end, *, relabel_nodes=false))]
    fn subgraph(
        &self,
        new_sample: &str,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | int | None", imports = ()))]
        start: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | int | None", imports = ()))]
        end: &Bound<'_, PyAny>,
        relabel_nodes: bool,
    ) -> PyResult<PySequenceGraph> {
        if start.extract::<i64>().is_ok() && end.extract::<i64>().is_ok() {
            let locus = self.locus(start, end)?;
            let first = Bound::new(start.py(), locus.start()?)?;
            let last = Bound::new(end.py(), locus.end()?)?;
            return self._chunk(
                new_sample,
                &self.name,
                first.as_any(),
                last.as_any(),
                relabel_nodes,
            );
        }
        self._chunk(new_sample, &self.name, start, end, relabel_nodes)
    }

    #[gen_stub(skip)]
    #[pyo3(signature = (new_sample, new_name, start, end, *, relabel_nodes=false))]
    fn _chunk(
        &self,
        new_sample: &str,
        new_name: &str,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        relabel_nodes: bool,
    ) -> PyResult<PySequenceGraph> {
        let context = self.require_context("subgraph()")?;
        run_context_operation_write(
            context,
            |context| {
                let source = BlockGroup::get_by_id(context.graph().conn(), &self.id, None)
                    .map_err(|error| {
                        PyRuntimeError::new_err(format!("Error deriving subgraph: {error}"))
                    })?;
                let block_group =
                    create_piece(context, &source, new_sample, new_name, relabel_nodes)?;
                let piece = self.to_py_block_group(block_group);
                derive_fragment(context, self, &piece, start, end, relabel_nodes)?;
                let summary = OperationSummary::new(
                    OperationInfo {
                        files: vec![],
                        description: "subgraph".to_string(),
                    },
                    format!(" {new_sample}: subgraph of {}", self.name),
                );
                Ok((piece, summary))
            },
            |error| PyRuntimeError::new_err(format!("Error deriving subgraph: {error}")),
        )
    }

    // Checking adjacent blocks avoids walking every base of a long overlap.
    #[gen_stub(skip)]
    fn _check_overlap(
        &self,
        start: &PyPosition,
        end: &PyPosition,
        previous: Option<&PyPosition>,
    ) -> PyResult<()> {
        let graph = current_graph(self.require_context("chunks()")?, &self.id)?;
        let first = PyPosition::located(&graph, start.position)?.block;
        let last = PyPosition::located(&graph, end.position)?.block;
        if let Some(previous) = previous {
            let block = PyPosition::located(&graph, previous.position)?.block;
            if (block == first && previous.position.coordinate >= start.position.coordinate)
                || shortest_route(&graph, block, first).is_none()
            {
                return Err(PyValueError::new_err(
                    "overlaps must be disjoint and in traversal order",
                ));
            }
        }
        let route = shortest_route(&graph, first, last)
            .ok_or_else(|| PyValueError::new_err("overlap endpoints must be in traversal order"))?;
        if first == last && start.position.coordinate > end.position.coordinate {
            return Err(PyValueError::new_err(
                "overlap endpoints must be in traversal order",
            ));
        }
        for pair in route.windows(2) {
            if adjacent_blocks(&graph, pair[0], true)?.len() != 1
                || adjacent_blocks(&graph, pair[1], false)?.len() != 1
            {
                return Err(PyValueError::new_err("overlap must be unbranched"));
            }
        }
        Ok(())
    }
}

impl PySequenceGraph {
    fn edited_allele(&self, python: Python<'_>, locus: GraphLocus) -> PyResult<PyAllele> {
        let locus = PyGraphLocus::with_context(locus, self.context.clone())
            .attached_to(Some(Rc::new(self.clone())));
        PyAllele::introduced(python, locus)
    }

    fn remove_span(&self, target: &Bound<'_, PyAny>, stack: bool) -> PyResult<PyAllele> {
        let span = edit_span(target)?;
        delete_span(self, TargetInterval::from_tuple(&span)?, stack)?;
        Ok(PyAllele::deleted(span))
    }

    fn insert_sequence(
        &self,
        python: Python<'_>,
        sequence: &str,
        before: Option<&Bound<'_, PyAny>>,
        after: Option<&Bound<'_, PyAny>>,
        stack: bool,
    ) -> PyResult<PyAllele> {
        let before = before.map(positions_of).transpose()?;
        let after = after.map(positions_of).transpose()?;
        let name = if stack { "add_insertion" } else { "insert" };
        let site = TargetSite::new(after.as_deref(), before.as_deref(), name)?;
        insert_at_positions(self, site, sequence, stack)
            .and_then(|locus| self.edited_allele(python, locus))
    }

    fn attach_graph(
        &self,
        donor: &PySequenceGraph,
        span: Option<&Bound<'_, PyTuple>>,
        before: Option<&Bound<'_, PyAny>>,
        after: Option<&Bound<'_, PyAny>>,
        stack: bool,
    ) -> PyResult<()> {
        let before = before.map(positions_of).transpose()?;
        let after = after.map(positions_of).transpose()?;
        let name = if stack { "add_subgraph" } else { "splice" };
        let site = TargetSite::new(after.as_deref(), before.as_deref(), name)?;
        let interval = span.map(TargetInterval::from_tuple).transpose()?;
        splice_graph(self, donor, interval.as_ref(), site, stack)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySequenceGraph {
    /// Replace a single position or an inclusive span with one shared sequence.
    ///
    /// Pass one `Position` for a single base or one tuple ``(hit.start, hit.end)``
    /// for a whole locus. Both endpoints are included. Give them in reading order
    /// on one strand and supply the new sequence as read on that strand.
    ///
    /// An edit affects every route between the endpoints, including alternatives
    /// added since you found the hit. To edit one fork arm, keep both endpoints
    /// on that arm. Each endpoint can be a `SuperPosition`. Choose at most one
    /// start and one end per route. A side entrance or exit raises `ValueError`.
    ///
    /// One replacement joins every incoming flank to every outgoing flank. Edit
    /// independent arms separately to preserve their pairings. The current path
    /// changes if it crosses the span. Use `add_variant` to retain the original
    /// routes or `delete` to remove the span without introducing bases.
    ///
    /// Returns an `Allele` whose ``locus`` covers the new sequence.
    ///
    /// Examples
    /// --------
    /// >>> [hit] = graph.search("GAATTC", sequence_kind="ssdna")
    /// >>> with graph.transaction("Replace and label the site"):
    /// ...     new = graph.replace((hit.start, hit.end), "GAGTTC")
    /// ...     label = graph.add_annotation(new.locus, "replacement")
    fn replace(
        &self,
        #[gen_stub(override_type(type_repr = "Position | tuple[Position | SuperPosition, Position | SuperPosition]", imports = ()))]
        span: &Bound<'_, PyAny>,
        sequence: &str,
    ) -> PyResult<PyAllele> {
        replace_span(
            self,
            TargetInterval::from_tuple(&edit_span(span)?)?,
            sequence,
            false,
        )
        .and_then(|locus| self.edited_allele(span.py(), locus))
    }

    /// Add a sequence as an alternative to an inclusive span, retaining all existing paths.
    ///
    /// Pass a single position or a pair as for `replace`. Existing routes and the
    /// current path stay intact. To add bases without an alternative span, use
    /// `add_insertion`.
    ///
    /// Returns an `Allele` whose ``locus`` covers the new sequence.
    ///
    /// Examples
    /// --------
    /// >>> [hit] = graph.search("GAATTC", sequence_kind="ssdna")
    /// >>> variant = graph.add_variant((hit.start, hit.end), "GAGTTC")
    /// >>> alternative = graph.compose([variant])
    fn add_variant(
        &self,
        #[gen_stub(override_type(type_repr = "Position | tuple[Position | SuperPosition, Position | SuperPosition]", imports = ()))]
        span: &Bound<'_, PyAny>,
        sequence: &str,
    ) -> PyResult<PyAllele> {
        replace_span(
            self,
            TargetInterval::from_tuple(&edit_span(span)?)?,
            sequence,
            true,
        )
        .and_then(|locus| self.edited_allele(span.py(), locus))
    }

    /// Remove one position or an inclusive span and join every incoming flank to every outgoing flank.
    ///
    /// Pass a `Position` or a tuple ``(start, end)`` in reading order, as for `replace`.
    /// Both endpoints are removed. A span across a fork removes the enclosed alternatives
    /// too. To keep independent pairs of flanks, delete each arm separately.
    ///
    /// The current path changes if it crosses the span. Use `add_bypass` to retain
    /// the original routes. The returned `Allele` holds the requested endpoints in
    /// ``span`` and has no ``locus``.
    ///
    /// Examples
    /// --------
    /// >>> removed = graph.delete(hit[0])
    /// >>> removed.span == (hit[0], hit[0])
    /// True
    fn delete(
        &self,
        #[gen_stub(override_type(type_repr = "Position | tuple[Position | SuperPosition, Position | SuperPosition]", imports = ()))]
        span: &Bound<'_, PyAny>,
    ) -> PyResult<PyAllele> {
        self.remove_span(span, false)
    }

    /// Add a route skipping the inclusive span, retaining all existing paths.
    ///
    /// Pass a single position or a pair as for `delete`. The current path stays
    /// unchanged. The returned `Allele` records the requested ``span`` and has no
    /// ``locus``. Pass it to `compose` to read the route that skips those bases.
    ///
    /// Examples
    /// --------
    /// >>> skip = graph.add_bypass((graph[2], graph[4]))
    /// >>> shorter = graph.compose([skip])
    fn add_bypass(
        &self,
        #[gen_stub(override_type(type_repr = "Position | tuple[Position | SuperPosition, Position | SuperPosition]", imports = ()))]
        span: &Bound<'_, PyAny>,
    ) -> PyResult<PyAllele> {
        self.remove_span(span, true)
    }

    /// Return the inclusive span strictly between two flanks in reading order.
    ///
    /// Both flanks are preserved. Step inward on this graph, collecting parallel
    /// bases into a `SuperPosition`. The returned pair can be passed directly to
    /// `replace` or `delete`. Adjacent boundaries have no span and raise `ValueError`.
    /// Use `insert` to put new bases between adjacent flanks.
    ///
    /// Examples
    /// --------
    /// >>> graph.delete(graph.span_between(after=graph[1], before=graph[5]))
    #[gen_stub(override_return_type(type_repr = "tuple[Position | SuperPosition, Position | SuperPosition]", imports = ()))]
    fn span_between(
        &self,
        python: Python<'_>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition", imports = ()))]
        after: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition", imports = ()))]
        before: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let graph = current_graph(self.require_context("span_between")?, &self.id)?;
        let span = span_between(&graph, &positions_of(after)?, &positions_of(before)?)?;
        let owner = Rc::new(self.clone());
        let endpoint = |points: Vec<Position>| {
            let positions = points
                .into_iter()
                .map(|point| PyPosition::located(&graph, point))
                .collect::<PyResult<_>>()?;
            PySuperPosition::attached(positions, Rc::clone(&owner)).into_endpoint(python)
        };
        Ok((endpoint(span.starts)?, endpoint(span.ends)?))
    }

    /// Connect every ``after`` position directly to every ``before`` position.
    ///
    /// Supply both keywords in reading order on one strand. The positions can be on
    /// different branches. With superpositions this adds every missing pairing.
    /// Use separate calls to allow only specific pairs.
    /// To close the ends and mark the graph as circular, use `circularize`.
    ///
    /// Existing routes and the current path stay intact. To skip a span and get an
    /// `Allele` for `compose`, use `add_bypass`. If no pair changes, `connect` raises
    /// `ValueError` and records no operation.
    ///
    /// Examples
    /// --------
    /// >>> graph.connect(after=graph[1], before=graph[5])
    #[pyo3(signature = (*, before, after))]
    fn connect(
        &self,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition", imports = ()))]
        before: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition", imports = ()))]
        after: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        ConnectionEdit::Connect.apply(self, &positions_of(after)?, &positions_of(before)?)
    }

    /// Retire the direct connections from ``after`` to ``before`` in reading order.
    ///
    /// Supply both keywords on the same strand. With superpositions this cuts all
    /// existing pairs between the sets, affecting every route that uses those steps.
    /// No bypass is created. Use `delete` to remove a span and join its flanks.
    /// If no pair changes, `disconnect` raises `ValueError` and records no operation.
    ///
    /// The saved current path stays unchanged even if it uses a removed connection.
    /// Use `set_path` to select a remaining route for indexing and default FASTA export.
    ///
    /// Examples
    /// --------
    /// >>> left, right = graph[1], graph[5]
    /// >>> graph.connect(after=left, before=right)
    /// >>> graph.disconnect(after=left, before=right)
    #[pyo3(signature = (*, before, after))]
    fn disconnect(
        &self,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition", imports = ()))]
        before: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition", imports = ()))]
        after: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        ConnectionEdit::Disconnect.apply(self, &positions_of(after)?, &positions_of(before)?)
    }

    /// Insert a sequence next to a position.
    ///
    /// Update the current path if it crosses the insertion and keep the reference intact.
    /// Give ``after``, ``before``, or both. ``after=a`` reads ``a`` and then the new sequence, and
    /// ``before=b`` reads the new sequence and then ``b``. On the reverse strand, "after" is toward
    /// the start of the node and the sequence is read on that strand.
    ///
    /// With one side specified, the other side is whatever reads next to the given position. Where ``a``
    /// forks into ``b`` and ``c``, ``after=a.end`` joins ``a`` to the new sequence and the new
    /// sequence to both ``b`` and ``c``. To tag only the connection from ``a`` to ``b``,
    /// give both ``after=a.end`` and ``before=b.start``.
    ///
    /// To prepend or append to the whole graph, use ``after=graph.source`` or
    /// ``before=graph.sink``. ``after=graph.start`` inserts after the first base instead.
    ///
    /// A `SuperPosition` chooses which routes share the insertion. Suppose ``a1``, ``a2``
    /// and ``a3`` each read into ``b1``, ``b2`` and ``b3``. Each example below starts
    /// from that same library::
    ///
    ///     graph.insert("ACGT", after=a1.end)                  # a1 -> new -> b1, b2, b3
    ///     graph.insert("ACGT", before=b1.start)               # a1, a2, a3 -> new -> b1
    ///     graph.insert("ACGT", after=a1.end | a2.end)       # a1, a2 -> new -> b1, b2, b3
    ///     graph.insert("ACGT", before=b1.start | b2.start)  # a1, a2, a3 -> new -> b1, b2
    ///
    ///     graph.insert("ACGT", after=a1.end, before=b1.start)  # only a1 -> b1
    ///
    /// You can insert beside the original sequence of a variant without
    /// changing the alternative.
    ///
    /// One call creates one shared node. Each named position needs an adjacent
    /// match. Every selected source can reach every selected destination through
    /// the new node, even when the original routes were separate. For example,
    /// if only a → b and c → d exist, this also joins a to d and c to b::
    ///
    ///     tag = graph.insert("ACGT", after=a.end | c.end)
    ///
    /// To preserve the original pairings, use separate calls instead::
    ///
    ///     for left in (a.end, c.end):
    ///         graph.insert("ACGT", after=left)
    ///
    /// Parameters
    /// ----------
    /// sequence : str
    ///     The sequence to insert.
    /// before : Position or SuperPosition, optional
    ///     Insert just before this position.
    /// after : Position or SuperPosition, optional
    ///     Insert just after this position.
    ///
    /// Returns
    /// -------
    /// Allele
    ///     Its locus covers the inserted node shared by all selected routes.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If neither ``before`` nor ``after`` is given.
    /// ValueError
    ///     If the positions mix strands, a position has no adjacent match, or
    ///     joining successive sites would create a cycle.
    ///
    /// Examples
    /// --------
    /// >>> [hit] = graph.search("ATG", sequence_kind="ssdna")
    /// >>> tag = graph.insert("AC", after=hit.end)
    /// >>> tag.locus.sequence
    /// 'AC'
    #[pyo3(signature = (sequence, *, before=None, after=None))]
    fn insert(
        &self,
        python: Python<'_>,
        sequence: &str,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        before: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyAllele> {
        self.insert_sequence(python, sequence, before, after, false)
    }

    /// Insert a sequence next to a position as an alternative, retaining all existing paths.
    ///
    /// As with `insert`, supply ``after``, ``before`` or both. When both are given,
    /// each position needs an adjacent match on the other side. One shared insertion
    /// can create new pairings between branches. Use separate calls for independent
    /// insertions. Existing routes and the current path stay intact. To offer an
    /// alternative to existing bases, use `add_variant`.
    ///
    /// Returns an `Allele` whose ``locus`` covers the new sequence.
    ///
    /// Examples
    /// --------
    /// >>> tag = graph.add_insertion("TT", after=graph[1])
    #[pyo3(signature = (sequence, *, before=None, after=None))]
    fn add_insertion(
        &self,
        python: Python<'_>,
        sequence: &str,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        before: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyAllele> {
        self.insert_sequence(python, sequence, before, after, true)
    }

    /// Insert the donor graph or its inclusive span, including all selected routes.
    ///
    /// Edit this graph in place and return ``None``. Supply one forward flank
    /// for an insertion, or both to replace only the bases strictly between them.
    /// For example, ``after=graph[3], before=graph[8]`` keeps both flanks and
    /// replaces ``graph[4:8]`` on a linear graph. Adjacent flanks give an insertion.
    ///
    /// The destination flanks must enclose all affected routes. With both sides,
    /// every left flank must reach every right flank. With one `SuperPosition`,
    /// its members must have identical neighbors on the insertion side.
    /// Use `add_subgraph` to keep the original routes or `Repository.stitch` to
    /// create a new graph without editing either input. To close a linear
    /// assembly after splicing, call `circularize`.
    ///
    /// If the current path crosses the site, it follows the donor's current
    /// path through the selected span. A missing donor path then raises
    /// `ValueError`. The reference path stays intact.
    ///
    /// Both graphs must belong to the same repository. Omit ``span`` to select
    /// the entire donor. Supply a pair of inclusive forward endpoints on the donor
    /// for a partial insert, even for one base ``(p, p)``.
    /// Gen reuses donor nodes unless a selected position also occurs on a
    /// retained route. In that case it copies the entire selection and its
    /// stored annotations. Returning a piece to its original span can
    /// preserve inherited annotations across both joins.
    ///
    /// Examples
    /// --------
    /// >>> graph = repo.import_sequence("AAAACCCCGGGG", name="target")
    /// >>> donor = repo.import_sequence("GTA", name="part", sample="parts")
    /// >>> graph.splice(donor, after=graph[3], before=graph[8])
    /// >>> graph.current_path.sequence
    /// 'AAAAGTAGGGG'
    #[pyo3(signature = (donor, span=None, *, before=None, after=None))]
    fn splice(
        &self,
        donor: &PySequenceGraph,
        #[gen_stub(override_type(type_repr = "tuple[Position | SuperPosition, Position | SuperPosition] | None", imports = ()))]
        span: Option<&Bound<'_, PyTuple>>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        before: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.attach_graph(donor, span, before, after, false)
    }

    /// Add the donor graph or its inclusive span as an alternative route.
    ///
    /// Edit this graph in place and return ``None``. Use the same exclusive forward
    /// flanks as `splice`. One flank offers an optional insertion. With two flanks,
    /// the donor offers a route between them. All existing routes and the current
    /// path stay intact. The selected donor routes may have no designated path.
    ///
    /// When adding a library, keep the donor in its own sample for separate exports.
    /// To find nodes shared by every library route, call `mandatory_nodes` on the
    /// donor. The unchanged route in the destination can bypass the entire library.
    ///
    /// Both graphs must belong to the same repository. Omit ``span`` to select
    /// the entire donor. Supply a pair of inclusive forward endpoints on the donor
    /// for a partial insert, even for one base ``(p, p)``.
    /// Gen reuses donor nodes unless a selected position already occurs
    /// anywhere in this graph. In that case it copies the entire selection
    /// and its stored annotations.
    ///
    /// Examples
    /// --------
    /// >>> graph = repo.import_sequence("AACCTT", name="target")
    /// >>> donor = repo.import_sequence("GG", name="part", sample="parts")
    /// >>> graph.add_subgraph(donor, after=graph[1], before=graph[4])
    /// >>> [str(s) for s in graph.all_sequences()]
    /// ['AACCTT', 'AAGGTT']
    #[pyo3(signature = (donor, span=None, *, before=None, after=None))]
    fn add_subgraph(
        &self,
        donor: &PySequenceGraph,
        #[gen_stub(override_type(type_repr = "tuple[Position | SuperPosition, Position | SuperPosition] | None", imports = ()))]
        span: Option<&Bound<'_, PyTuple>>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        before: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | None", imports = ()))]
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.attach_graph(donor, span, before, after, true)
    }
}

#[cfg(test)]
mod tests {
    use r#gen::test_helpers::{create_bg, setup_block_group, setup_gen_on_disk};
    use gen_core::{HashId, NO_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
    use gen_models::{
        block_group::BlockGroup,
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        db::DbContext,
        edge::Edge,
        node::Node,
        path::Path,
        sequence::Sequence,
    };
    use pyo3::{IntoPyObject as _, Py, Python, exceptions::PyTypeError};

    use super::PySequenceGraph;
    use crate::python_api::locus::GraphLocusExt as _;

    /// Wraps `sequence_graph_id` as the `PySequenceGraph` a `Repository` would hand back.
    fn sequence_graph(context: &DbContext, block_group_id: HashId, name: &str) -> PySequenceGraph {
        PySequenceGraph {
            id: block_group_id,
            collection_name: "test".to_string(),
            sample_name: "test".to_string(),
            name: name.to_string(),
            context: Some(context.clone()),
        }
    }

    /// A second, unrelated sequence graph named "chr2" with a single-node path.
    fn second_sequence_graph(context: &DbContext) -> HashId {
        let conn = context.graph().conn();
        let block_group = create_bg(conn, "test", "test", "chr2");
        let sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("GGGGG")
            .save(conn)
            .expect("should save sequence");
        let node_id = Node::create(conn, &sequence.hash, &HashId::convert_str("chr2-node"))
            .expect("should create node");
        let edge0 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            node_id,
            0,
            Strand::Forward,
        )
        .expect("should create edge");
        let edge1 = Edge::create(
            conn,
            node_id,
            5,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .expect("should create edge");
        BlockGroupEdge::bulk_create(
            conn,
            &[
                BlockGroupEdgeData {
                    block_group_id: block_group.id,
                    edge_id: edge0.id,
                    chromosome_index: 0,
                    phased: 0,
                },
                BlockGroupEdgeData {
                    block_group_id: block_group.id,
                    edge_id: edge1.id,
                    chromosome_index: 0,
                    phased: 0,
                },
            ],
        );
        Path::create(conn, "chr2", &block_group.id, &[edge0.id, edge1.id])
            .expect("should create current path");
        block_group.id
    }

    #[test]
    fn test_navigation_prunes_a_superseded_connection_between_live_nodes() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let (block_group_id, _) = setup_block_group(conn);
        let graph = sequence_graph(&context, block_group_id, "chr1");
        let nodes = graph
            .mandatory_nodes(None, None)
            .expect("should read the original linear path");
        let (first, second, third) = (&nodes[0], &nodes[1], &nodes[2]);
        // Supersede first -> second on chromosome 0 while keeping second
        // reachable from the start on a separate route.
        let edges = [
            (first.node_id, first.sequence_end, third, 0),
            (PATH_START_NODE_ID, 0, second, NO_CHROMOSOME_INDEX),
        ]
        .map(|(source, coordinate, target, chromosome_index)| {
            let edge = Edge::create(
                conn,
                source,
                coordinate,
                Strand::Forward,
                target.node_id,
                target.sequence_start,
                Strand::Forward,
            )
            .expect("should create an alternative connection");
            BlockGroupEdgeData {
                block_group_id,
                edge_id: edge.id,
                chromosome_index,
                phased: 0,
            }
        });
        BlockGroupEdge::bulk_create(conn, &edges);
        assert!(
            !graph
                .has_path(first, second)
                .expect("should find both nodes")
        );
        let successors = graph.successors(first).expect("should read successors");
        assert_eq!(successors.len(), 1);
        assert_eq!(successors[0].block(), third.block());
    }

    #[test]
    fn test_mandatory_nodes_with_cycles_self_loops_and_parallel_edges() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        // Creates the collection and sample the looping graph goes into.
        setup_block_group(conn);
        let block_group = create_bg(conn, "test", "test", "loops");
        let [first, second, third] = ["AAAAA", "CCCCC", "GGGGG"].map(|bases| {
            let sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence(bases)
                .save(conn)
                .expect("should save sequence");
            Node::create(conn, &sequence.hash, &HashId::convert_str(bases))
                .expect("should create node")
        });
        let forward = Strand::Forward;
        let edges = [
            (PATH_START_NODE_ID, 0, first, forward),
            (first, 5, second, forward),
            (first, 5, second, Strand::Reverse),
            (second, 5, second, forward),
            (second, 5, third, forward),
            (third, 5, second, forward),
            (third, 5, PATH_END_NODE_ID, forward),
        ]
        .map(|(source, source_coordinate, target, target_strand)| {
            let edge = Edge::create(
                conn,
                source,
                source_coordinate,
                forward,
                target,
                0,
                target_strand,
            )
            .expect("should create edge");
            BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: edge.id,
                chromosome_index: NO_CHROMOSOME_INDEX,
                phased: 0,
            }
        });
        BlockGroupEdge::bulk_create(conn, &edges);
        let graph = sequence_graph(&context, block_group.id, "loops");

        let nodes = graph
            .mandatory_nodes(None, None)
            .expect("should find mandatory nodes");
        assert_eq!(
            nodes.iter().map(|node| node.node_id).collect::<Vec<_>>(),
            vec![first, second, third]
        );
        assert_eq!(
            graph
                .out_degree(&nodes[0])
                .expect("should count distinct targets"),
            1
        );
        assert_eq!(
            graph
                .in_degree(&nodes[1])
                .expect("should include the self-loop"),
            3
        );
        assert!(
            graph
                .has_path(&nodes[2], &nodes[1])
                .expect("should follow the cycle")
        );
    }

    #[test]
    fn test_region_resolves_locus_read_only() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let (block_group_id, _path) = setup_block_group(conn);
        let graph = sequence_graph(&context, block_group_id, "chr1");

        // The fixture path reads "AAAAAAAAAA" then "TTTTTTTTTT", so 8-13 covers the
        // last two bases of the first node and the first three of the second.
        let locus = graph.region("chr1:8-13").expect("should resolve region");
        let graph_locus = locus.graph_locus();
        assert_eq!(graph_locus.length(), 5);
        assert_eq!(graph_locus.sequence(conn, context.workspace()), b"AATTT");

        // Resolving is read-only: the current path is untouched.
        assert_eq!(
            BlockGroup::get_current_path(conn, &block_group_id, None)
                .expect("should still have a current path")
                .sequence(conn, context.workspace(), None)
                .expect("should read the current path"),
            "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG"
        );
    }

    #[test]
    fn test_region_outside_sequence_graph_is_a_value_error() {
        Python::initialize();
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let (block_group_id, _path) = setup_block_group(conn);
        second_sequence_graph(&context);
        let graph = sequence_graph(&context, block_group_id, "chr1");

        let error = match graph.region("chr2:0-5") {
            Ok(_) => panic!("region in a different sequence graph should fail"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("resolves outside sequence graph 'chr1'"),
            "unexpected error message: {error}"
        );
    }

    #[test]
    fn test_locus_from_two_positions_includes_both_ends() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let (block_group_id, _path) = setup_block_group(conn);
        let graph = sequence_graph(&context, block_group_id, "chr1");

        // The fixture path reads "AAAAAAAAAA" then "TTTTTTTTTT", so bases 8 and 12 are the
        // last-but-one A and the third T.
        let (first, last) = (
            graph.region("chr1:8-9").expect("should resolve region"),
            graph.region("chr1:12-13").expect("should resolve region"),
        );
        Python::initialize();
        Python::attach(|python| {
            let first = Py::new(python, first.start().expect("should have a start"))
                .expect("should wrap position");
            let last = Py::new(python, last.end().expect("should have an end"))
                .expect("should wrap position");
            let locus = graph
                .locus(first.bind(python), last.bind(python))
                .expect("should build a locus from two positions");
            assert_eq!(
                locus.graph_locus().sequence(conn, context.workspace()),
                b"AATTT"
            );

            let Err(backwards) = graph.locus(last.bind(python), first.bind(python)) else {
                panic!("a start after the end should fail");
            };
            assert!(backwards.to_string().contains("before the end position"));

            let number = 12_i64.into_pyobject(python).expect("should convert an int");
            let Err(mixed) = graph.locus(first.bind(python), number.as_any()) else {
                panic!("mixing a position and an int should fail");
            };
            assert!(mixed.is_instance_of::<PyTypeError>(python));
        });
    }
}

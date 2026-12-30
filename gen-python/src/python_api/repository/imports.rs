use std::{collections::HashSet, path::PathBuf, slice::from_ref};

use r#gen::{
    fasta::FastaError,
    graphs::combinatorial_library::{CombinatorialLibraryCreationError, parse_library},
    imports::{
        fasta::import_fasta,
        genbank::{GenBankImportOptions, import_genbank},
        gfa::{GFAImportError, import_gfa},
        library::{LibraryImportError, LibraryImportOptions, import_library_with_options},
        sequences::{import_sequences, import_sequences_with_type},
    },
};
use gen_core::{
    HashId, NO_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand, is_terminal,
};
use gen_models::{
    annotation_file_source::AnnotationFileSource,
    annotations::{AnnotationFileAddOptions, AnnotationFileChecksumOverrides, add_annotation_file},
    block_group::BlockGroup,
    block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
    db::GraphConnection,
    edge::Edge,
    errors::OperationError,
    node::Node,
    operations::{OperationInfo, OperationSummary},
    path::Path,
    sample::{NewSample, Sample},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
};
use pyo3_stub_gen::derive::gen_stub_pymethods;

use super::{
    PyRepository,
    alignment::{Alignment, import_error},
    run_context_operation_write, run_context_savepoint_write,
};
use crate::python_api::{
    block_group::PySequenceGraph,
    graph_read::current_graph,
    graph_search::PyGraphLocus,
    hash_id::PyHashId,
    sample::PySample,
    sequence::{PySequence, library_parts},
    utils::{absolute_path_string, distinct_sequences},
};

/// Biopython `SeqRecord`s are recognised by shape (`id` and `seq`) so gen never imports Biopython.
pub(super) fn is_seq_record(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(value.hasattr("id")? && value.hasattr("seq")?)
}

/// Plain strings and Biopython `Seq`/`MutableSeq` (recognised by `reverse_complement`) are
/// sequences; anything else is rejected rather than stringified.
pub(super) fn sequence_text(value: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(text) = value.extract::<String>() {
        return Ok(text);
    }
    if value.hasattr("reverse_complement")? {
        return value.str()?.extract();
    }
    Err(PyValueError::new_err(
        "sequence must be a string, a Biopython Seq, or a Biopython SeqRecord",
    ))
}

fn new_sequence_type(sequence_type: Option<&str>) -> PyResult<&str> {
    let sequence_type = sequence_type.unwrap_or("DNA");
    if sequence_type.trim().is_empty() {
        return Err(PyValueError::new_err("sequence_type must not be empty"));
    }
    Ok(sequence_type)
}

/// A sample is given by name or as a `Sample`. Returns the sample name and, for a `Sample`, its
/// collection. A `SequenceGraph` is rejected because it is unclear whether importing "into" one
/// would add to its sample or replace it.
fn sample_reference(sample: &Bound<'_, PyAny>) -> PyResult<(String, Option<String>)> {
    if let Ok(name) = sample.extract::<String>() {
        return Ok((name, None));
    }
    match sample.extract::<PySample>() {
        Ok(sample) => Ok((sample.sample_name, Some(sample.collection_name))),
        Err(_) => Err(PyTypeError::new_err(
            "sample must be a sample name or a Sample",
        )),
    }
}

/// Resolves the `(name, sequence)` pair for one import. A `SeqRecord` supplies its own name
/// (overridable with `name`); plain strings and `Seq`s need one.
fn parse_sequence_entry(
    sequence: &Bound<'_, PyAny>,
    name: Option<String>,
) -> PyResult<(String, String)> {
    let (name, text) = if is_seq_record(sequence)? {
        let name = match name {
            Some(name) => name,
            None => sequence.getattr("id")?.extract()?,
        };
        (name, sequence_text(&sequence.getattr("seq")?)?)
    } else {
        let name = name.ok_or_else(|| {
            PyValueError::new_err("name is required unless sequence is a Biopython SeqRecord")
        })?;
        (name, sequence_text(sequence)?)
    };
    if name.is_empty() {
        return Err(PyValueError::new_err("sequence name must not be empty"));
    }
    if text.is_empty() {
        return Err(PyValueError::new_err(format!("sequence '{name}' is empty")));
    }
    Ok((name, text))
}

fn sequence_import_error(error: FastaError) -> PyErr {
    match error {
        FastaError::OperationError(OperationError::NoChanges) => {
            PyRuntimeError::new_err("sequences: contents already exist")
        }
        _ => PyRuntimeError::new_err(format!("Failed to import sequences: {error}")),
    }
}

/// Close a newly imported path while retaining its linear path for sequence extraction.
fn circularize(conn: &GraphConnection, block_group_id: &HashId) -> PyResult<()> {
    let path = BlockGroup::get_current_path(conn, block_group_id, None)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let edges = Path::edges_for_path(conn, &path.id, None);
    let first_edge = edges
        .first()
        .ok_or_else(|| PyRuntimeError::new_err("Cannot circularize an empty path"))?;
    let last_edge = edges
        .last()
        .ok_or_else(|| PyRuntimeError::new_err("Cannot circularize an empty path"))?;
    let cycle_edge = Edge::create(
        conn,
        last_edge.source_node_id,
        last_edge.source_coordinate,
        last_edge.source_strand,
        first_edge.target_node_id,
        first_edge.target_coordinate,
        first_edge.target_strand,
    )
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let sentinel_edge = Edge::create(
        conn,
        PATH_END_NODE_ID,
        0,
        Strand::Forward,
        PATH_START_NODE_ID,
        0,
        Strand::Forward,
    )
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let closing_edges = [cycle_edge.id, sentinel_edge.id].map(|edge_id| BlockGroupEdgeData {
        block_group_id: *block_group_id,
        edge_id,
        chromosome_index: NO_CHROMOSOME_INDEX,
        phased: 0,
    });
    BlockGroupEdge::bulk_create(conn, &closing_edges);
    Ok(())
}

impl PyRepository {
    /// Importing a name already present in the sample would silently keep the old graph, so
    /// callers get an error instead. With `exist_ok`, a graph holding exactly the requested
    /// sequence is returned as is, which makes repeated notebook cells harmless; a graph holding
    /// anything else is still an error.
    fn existing_graph(
        &self,
        entry: &(String, String),
        collection: &str,
        sample: &str,
        exist_ok: bool,
        sequence_type: Option<&str>,
    ) -> PyResult<Option<PySequenceGraph>> {
        let (name, text) = entry;
        let exists =
            Sample::get_block_groups(self.context.graph().conn(), collection, sample, None)
                .iter()
                .any(|block_group| block_group.name == *name);
        if !exists {
            return Ok(None);
        }
        let graph = self.get_block_group(collection, sample, name)?;
        if exist_ok {
            let sequences = distinct_sequences(&self.context, &graph.id)?;
            if sequences.as_slice() == [text.clone()] {
                // Callers omitting the type keep the original sequence-only reuse check.
                if let Some(expected) = sequence_type {
                    let conn = self.context.graph().conn();
                    let live = current_graph(&self.context, &graph.id)?;
                    for node in live.nodes().filter(|node| !is_terminal(node.node_id)) {
                        let stored = Node::sequence_type(conn, node.node_id)
                            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                        if stored.as_deref() != Some(expected) {
                            return Err(PyRuntimeError::new_err(format!(
                                "sequence graph '{name}' already exists with a different sequence type"
                            )));
                        }
                    }
                }
                return Ok(Some(graph));
            }
            return Err(PyRuntimeError::new_err(format!(
                "sequence graph '{name}' already exists in sample '{sample}' with a different sequence; \
                 edit it with graph.replace(), or choose another name"
            )));
        }
        Err(PyRuntimeError::new_err(format!(
            "sequence graph '{name}' already exists in sample '{sample}'; fetch it from repo.samples, \
             choose another name, or pass exist_ok=True to reuse it when the sequence is identical"
        )))
    }

    fn import_sequence_entry(
        &self,
        entry: &(String, String),
        collection: &str,
        sample: &str,
        circular: bool,
        exist_ok: bool,
        sequence_type: Option<&str>,
    ) -> PyResult<PySequenceGraph> {
        let stored_type = new_sequence_type(sequence_type)?;
        if let Some(graph) =
            self.existing_graph(entry, collection, sample, exist_ok, sequence_type)?
        {
            return Ok(graph);
        }
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary = import_sequences_with_type(
                    ctx,
                    from_ref(entry),
                    collection,
                    sample,
                    stored_type,
                )
                .map_err(sequence_import_error)?;
                let graph = self.get_block_group(collection, sample, &entry.0)?;
                if circular {
                    circularize(ctx.graph().conn(), &graph.id)?;
                }
                Ok((graph, operation_summary))
            },
            |err| sequence_import_error(FastaError::OperationError(err)),
        )
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRepository {
    /// Record a GFF3, BED or GenBank annotation file in the repository.
    ///
    /// The file is stored as part of the repository's history. Its features then appear in
    /// `SequenceGraph.annotations` and in plots of every sequence graph whose name matches a
    /// sequence name in the file; use `add_reference_alias` when the names differ. Large files can
    /// be compressed with bgzip and indexed with tabix, and plots then read only the part in view.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the annotation file, optionally compressed (``.gz`` or ``.bgz``). Relative paths
    ///     are resolved against the current working directory.
    /// format : {"gff3", "bed", "genbank"}, optional
    ///     Format of the file. Inferred from the file name when omitted.
    /// index : str, optional
    ///     Path of a tabix index. A ``.tbi`` file next to ``filename`` is found automatically.
    /// name : str, optional
    ///     Name for the annotation track, used by plots and `Annotation.track`.
    /// message : str, optional
    ///     Message for the recorded operation.
    /// sample : str or Sample, optional
    ///     Sample whose paths define the annotation coordinates.
    ///
    /// Returns
    /// -------
    /// HashId or None
    ///     Hash of the recorded operation, or ``None`` inside a `transaction`, where the operation
    ///     is only recorded when the transaction commits.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the file cannot be read or its format is not recognised.
    ///
    /// Examples
    /// --------
    /// >>> repo.import_annotations("genes.gff3", name="genes", message="Add gene models")
    #[pyo3(signature = (filename, format=None, index=None, name=None, message=None, *, sample=None))]
    fn import_annotations(
        &self,
        filename: &str,
        format: Option<&str>,
        index: Option<&str>,
        name: Option<&str>,
        message: Option<&str>,
        #[gen_stub(override_type(type_repr = "str | Sample | None", imports = ()))] sample: Option<
            &Bound<'_, PyAny>,
        >,
    ) -> PyResult<Option<PyHashId>> {
        let selected_sample = sample.map(sample_reference).transpose()?;
        let source = AnnotationFileSource::for_addition(
            &self.context,
            selected_sample
                .as_ref()
                .and_then(|(_, collection)| collection.as_deref()),
            selected_sample.as_ref().map(|(sample, _)| sample.as_str()),
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let filename = absolute_path_string(filename)?;
        let index = index.map(absolute_path_string).transpose()?;
        let (_, operation_hash) = run_context_savepoint_write(&self.context, || {
            let operation_summary = add_annotation_file(
                &self.context,
                &filename,
                format,
                index.as_deref(),
                name,
                message,
                AnnotationFileAddOptions {
                    source: Some(source),
                    checksum_overrides: AnnotationFileChecksumOverrides::default(),
                    progress: None,
                },
            )
            .map_err(|error| {
                PyRuntimeError::new_err(format!("Failed to import '{filename}': {error}"))
            })?;
            Ok(((), operation_summary))
        })?;
        Ok(operation_hash.map(PyHashId::from_dolt))
    }

    /// Import every record of a FASTA file, each as a sequence graph.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path or URL of the FASTA file, optionally bgzip-compressed. Relative paths are resolved
    ///     against the current working directory.
    /// sample : str, optional
    ///     Sample to import into. Defaults to the default sample, ``"reference"``.
    /// collection : str, optional
    ///     Collection to import into. Defaults to the repository's default collection.
    /// fai : str, optional
    ///     The ``.fai`` index of a remote, indexed, bgzip-compressed FASTA.
    /// gzi : str, optional
    ///     The ``.gzi`` index of a remote, indexed, bgzip-compressed FASTA.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The sample, holding one sequence graph per FASTA record.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the file cannot be read or the same contents were already imported.
    ///
    /// Examples
    /// --------
    /// >>> sample = repo.import_fasta("genome.fa", sample="reference")
    /// >>> [graph.name for graph in sample]
    /// ['chrI', 'chrII']
    #[pyo3(signature = (filename, sample=None, collection=None, fai=None, gzi=None))]
    pub fn import_fasta(
        &self,
        filename: String,
        sample: Option<String>,
        collection: Option<String>,
        fai: Option<String>,
        gzi: Option<String>,
    ) -> PyResult<PySample> {
        let filename = absolute_path_string(&filename)?;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        let sample = sample.unwrap_or_else(|| Sample::DEFAULT_NAME.to_string());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary = import_fasta(
                    ctx,
                    &filename,
                    &collection,
                    &sample,
                    fai.as_deref(),
                    gzi.as_deref(),
                )
                .map_err(|e| match e {
                    FastaError::OperationError(OperationError::NoChanges) => {
                        PyRuntimeError::new_err(format!("'{}': contents already exist", filename))
                    }
                    _ => PyRuntimeError::new_err(format!("Failed to import '{}': {e}", filename)),
                })?;
                Ok((
                    self.block_groups_in_sample(&collection, &sample),
                    operation_summary,
                ))
            },
            |err| match err {
                OperationError::NoChanges => {
                    PyRuntimeError::new_err(format!("'{}': contents already exist", filename))
                }
                _ => PyRuntimeError::new_err(format!("Failed to import '{}': {err}", filename)),
            },
        )
    }

    /// Import a FASTA file as a reference sample.
    ///
    /// Like `import_fasta`, but into a reference sample, which other samples, such as those created
    /// from a VCF file by `update_with_vcf`, are derived from.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path or URL of the FASTA file, optionally bgzip-compressed. Relative paths are resolved
    ///     against the current working directory.
    /// reference : str
    ///     Name of the reference sample.
    /// collection : str, optional
    ///     Collection to import into. Defaults to the repository's default collection.
    /// fai : str, optional
    ///     The ``.fai`` index of a remote, indexed, bgzip-compressed FASTA.
    /// gzi : str, optional
    ///     The ``.gzi`` index of a remote, indexed, bgzip-compressed FASTA.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The reference sample.
    #[pyo3(signature = (filename, reference, collection=None, fai=None, gzi=None))]
    pub fn import_reference_fasta(
        &self,
        filename: String,
        reference: String,
        collection: Option<String>,
        fai: Option<String>,
        gzi: Option<String>,
    ) -> PyResult<PySample> {
        let filename = absolute_path_string(&filename)?;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        run_context_operation_write(
            &self.context,
            |ctx| {
                Sample::get_or_create(
                    ctx.graph().conn(),
                    NewSample {
                        name: &reference,
                        is_reference: true,
                    },
                )
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to create reference sample: {e}"))
                })?;
                let operation_summary = import_fasta(
                    ctx,
                    &filename,
                    &collection,
                    &reference,
                    fai.as_deref(),
                    gzi.as_deref(),
                )
                .map_err(|e| match e {
                    FastaError::OperationError(OperationError::NoChanges) => {
                        PyRuntimeError::new_err(format!("'{}': contents already exist", filename))
                    }
                    _ => PyRuntimeError::new_err(format!("Failed to import '{}': {e}", filename)),
                })?;
                Ok((
                    self.block_groups_in_sample(&collection, &reference),
                    operation_summary,
                ))
            },
            |err| match err {
                OperationError::NoChanges => {
                    PyRuntimeError::new_err(format!("'{}': contents already exist", filename))
                }
                _ => PyRuntimeError::new_err(format!("Failed to import '{}': {err}", filename)),
            },
        )
    }

    /// Import a forward alignment and return its graph and one locus per row.
    ///
    /// Pass a Biopython ``Bio.Align.Alignment`` from ``Align.read()``, a
    /// ``Bio.Align.MultipleSeqAlignment`` from ``AlignIO.read()``, or an iterable
    /// of equal-width strings or ``SeqRecord`` objects. Use ``-`` for gaps.
    /// Every row must contain at least one residue.
    ///
    /// The sequence type defaults to ``"DNA"``. Pass ``"AA"`` for proteins, ``"RNA"`` for RNA,
    /// or any nonblank type label. Gen stores this label for the whole alignment.
    ///
    /// The returned loci preserve row order and duplicates. Only the first row
    /// is stored as the reference path and supplies graph coordinates.
    /// Row labels stay with the alignment.
    #[pyo3(signature = (name, alignment, *, sequence_type=None, sample=None, collection=None))]
    fn import_alignment(
        &self,
        name: &str,
        #[gen_stub(override_type(type_repr = "collections.abc.Iterable[typing.Any]", imports = ("collections.abc", "typing")))]
        alignment: &Bound<'_, PyAny>,
        sequence_type: Option<&str>,
        #[gen_stub(override_type(type_repr = "str | Sample | None", imports = ()))] sample: Option<
            &Bound<'_, PyAny>,
        >,
        collection: Option<String>,
    ) -> PyResult<(PySequenceGraph, Vec<PyGraphLocus>)> {
        let sequence_type = new_sequence_type(sequence_type)?;
        if name.is_empty() {
            return Err(PyValueError::new_err("Graph name must not be empty"));
        }
        let (sample, sample_collection) = match sample {
            Some(sample) => sample_reference(sample)?,
            None => (Sample::DEFAULT_NAME.to_string(), None),
        };
        let collection = collection
            .or(sample_collection)
            .unwrap_or_else(|| self.get_default_collection());
        let alignment = Alignment::read(alignment)?;
        run_context_operation_write(
            &self.context,
            |context| {
                let (graph, loci) = alignment.save(
                    context.graph().conn(),
                    &collection,
                    &sample,
                    name,
                    sequence_type,
                )?;
                let summary = OperationSummary::new(
                    OperationInfo {
                        files: vec![],
                        description: "import alignment".to_string(),
                    },
                    format!(" {name}: {} alignment rows", loci.len()),
                );
                Ok((self.to_py_block_group(graph).with_loci(loci), summary))
            },
            import_error,
        )
    }

    /// Add one sequence, given in Python, as a new sequence graph.
    ///
    /// Use it for sequences you have in hand rather than in a file. Call it repeatedly with the
    /// same ``sample`` to build up a sample from several sequences. For many sequences,
    /// `import_fasta` is faster.
    ///
    /// Parameters
    /// ----------
    /// sequence : str or Bio.Seq.Seq or Bio.SeqRecord.SeqRecord
    ///     The sequence. A Biopython ``SeqRecord`` supplies its id as the name unless ``name`` is
    ///     given.
    /// name : str, optional
    ///     Name of the new sequence graph, used in region strings such as ``"name:0-100"``.
    /// sample : str or Sample, optional
    ///     Sample to add it to. Defaults to the default sample, ``"reference"``.
    /// circular : bool, default False
    ///     Store the sequence as a circular molecule, such as a plasmid.
    /// collection : str, optional
    ///     Collection to add it to. Defaults to the repository's default collection.
    /// exist_ok : bool, default False
    ///     If the sample already holds a graph of this name with exactly this sequence, return it
    ///     instead of raising. An explicitly supplied sequence type must also match.
    /// sequence_type : str, optional
    ///     Molecule type to store with the sequence. Defaults to ``"DNA"``.
    ///     Use ``"AA"`` for a protein.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The new sequence graph.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the sample already holds a sequence graph of this name, unless ``exist_ok`` is set
    ///     and its sequence is the same.
    ///
    /// Examples
    /// --------
    /// >>> plasmid = repo.import_sequence("ATGCGTACGTTAGC", name="demo", circular=True)
    /// >>> from Bio.SeqRecord import SeqRecord
    /// >>> from Bio.Seq import Seq
    /// >>> graph = repo.import_sequence(SeqRecord(Seq("ATGAAATAG"), id="orf1"), sample="designs")
    /// >>> protein = repo.import_sequence("MKKW", name="toy", sequence_type="AA")
    #[expect(
        clippy::too_many_arguments,
        reason = "keep the existing Python arguments and expose sequence_type as a keyword-only option"
    )]
    #[pyo3(signature = (sequence, name=None, sample=None, circular=false, collection=None, *, exist_ok=false, sequence_type=None))]
    pub fn import_sequence(
        &self,
        sequence: &Bound<'_, PyAny>,
        name: Option<String>,
        #[gen_stub(override_type(type_repr = "str | Sample | None", imports = ()))] sample: Option<
            &Bound<'_, PyAny>,
        >,
        circular: bool,
        collection: Option<String>,
        exist_ok: bool,
        sequence_type: Option<&str>,
    ) -> PyResult<PySequenceGraph> {
        let entry = parse_sequence_entry(sequence, name)?;
        let (sample, sample_collection) = match sample {
            Some(sample) => sample_reference(sample)?,
            None => (Sample::DEFAULT_NAME.to_string(), None),
        };
        let collection = collection
            .or(sample_collection)
            .unwrap_or_else(|| self.get_default_collection());
        self.import_sequence_entry(
            &entry,
            &collection,
            &sample,
            circular,
            exist_ok,
            sequence_type,
        )
    }

    /// Add one sequence, given in Python, to a reference sample.
    ///
    /// Like `import_sequence`, but into a reference sample, which other samples are derived from.
    ///
    /// Parameters
    /// ----------
    /// sequence : str or Bio.Seq.Seq or Bio.SeqRecord.SeqRecord
    ///     The sequence.
    /// reference : str or Sample
    ///     The reference sample.
    /// name : str, optional
    ///     Name of the new sequence graph.
    /// circular : bool, default False
    ///     Store the sequence as a circular molecule.
    /// collection : str, optional
    ///     Collection to add it to. Defaults to the repository's default collection.
    /// exist_ok : bool, default False
    ///     Return an existing graph of this name with exactly this sequence instead of raising.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The new sequence graph.
    #[pyo3(signature = (sequence, reference, name=None, circular=false, collection=None, *, exist_ok=false))]
    pub fn import_reference_sequence(
        &self,
        sequence: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "str | Sample", imports = ()))] reference: &Bound<
            '_,
            PyAny,
        >,
        name: Option<String>,
        circular: bool,
        collection: Option<String>,
        exist_ok: bool,
    ) -> PyResult<PySequenceGraph> {
        let entry = parse_sequence_entry(sequence, name)?;
        let (reference, reference_collection) = sample_reference(reference)?;
        let collection = collection
            .or(reference_collection)
            .unwrap_or_else(|| self.get_default_collection());
        if let Some(graph) = self.existing_graph(&entry, &collection, &reference, exist_ok, None)? {
            return Ok(graph);
        }
        run_context_operation_write(
            &self.context,
            |ctx| {
                Sample::get_or_create(
                    ctx.graph().conn(),
                    NewSample {
                        name: &reference,
                        is_reference: true,
                    },
                )
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to create reference sample: {e}"))
                })?;
                let operation_summary =
                    import_sequences(ctx, from_ref(&entry), &collection, &reference)
                        .map_err(sequence_import_error)?;
                let graph = self.get_block_group(&collection, &reference, &entry.0)?;
                if circular {
                    circularize(ctx.graph().conn(), &graph.id)?;
                }
                Ok((graph, operation_summary))
            },
            |err| sequence_import_error(FastaError::OperationError(err)),
        )
    }

    /// Import a GFA file as one sequence graph, keeping its nodes, edges and paths.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the GFA file. Relative paths are resolved against the current working directory.
    /// sample : str, optional
    ///     Sample to import into. Defaults to the default sample, ``"reference"``.
    /// collection : str, optional
    ///     Collection to import into. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The imported sequence graph.
    #[pyo3(signature = (filename, sample=None, collection=None))]
    fn import_gfa(
        &self,
        filename: String,
        sample: Option<String>,
        collection: Option<String>,
    ) -> PyResult<PySequenceGraph> {
        let filename = absolute_path_string(&filename)?;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        let sample = sample.unwrap_or_else(|| Sample::DEFAULT_NAME.to_string());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary = import_gfa(
                    ctx,
                    &PathBuf::from(&filename),
                    &collection,
                    &sample,
                )
                .map_err(|e| match e {
                    GFAImportError::OperationError(OperationError::NoChanges) => {
                        PyRuntimeError::new_err(format!("'{}': already exists", filename))
                    }
                    _ => PyRuntimeError::new_err(format!("Failed to import '{}': {e}", filename)),
                })?;
                Ok((
                    self.get_block_group(&collection, &sample, "")?,
                    operation_summary,
                ))
            },
            |err| match err {
                OperationError::NoChanges => {
                    PyRuntimeError::new_err(format!("'{}': already exists", filename))
                }
                _ => PyRuntimeError::new_err(format!("Failed to import '{}': {err}", filename)),
            },
        )
    }

    /// Import a GenBank file, with its features as annotations.
    ///
    /// The features can be read from `SequenceGraph.annotations` and are drawn by plots.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the GenBank file. Relative paths are resolved against the current working
    ///     directory.
    /// sample : str, optional
    ///     Sample to import into. Defaults to the default sample, ``"reference"``.
    /// collection : str, optional
    ///     Collection to import into. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The sample, holding one sequence graph per GenBank record.
    ///
    /// Examples
    /// --------
    /// >>> plasmid = repo.import_genbank("puc19.gbk")[0]
    /// >>> names = [annotation.name for annotation in plasmid.annotations]
    #[pyo3(signature = (filename, sample=None, collection=None))]
    fn import_genbank(
        &self,
        filename: String,
        sample: Option<String>,
        collection: Option<String>,
    ) -> PyResult<PySample> {
        let filename = absolute_path_string(&filename)?;
        use std::fs::File;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        let sample = sample.unwrap_or_else(|| Sample::DEFAULT_NAME.to_string());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let mut reader: Box<dyn std::io::Read> = if filename.ends_with(".gz") {
                    let file = File::open(&filename).map_err(|e| {
                        PyRuntimeError::new_err(format!("Failed to open '{}': {e}", filename))
                    })?;
                    Box::new(flate2::read::GzDecoder::new(file))
                } else {
                    Box::new(File::open(&filename).map_err(|e| {
                        PyRuntimeError::new_err(format!("Failed to open '{}': {e}", filename))
                    })?)
                };
                let operation_summary = import_genbank(
                    ctx,
                    &mut reader,
                    collection.as_ref(),
                    &sample,
                    gen_models::operations::OperationInfo {
                        files: vec![{
                            let mut f =
                                gen_models::operations::OperationFile::new(filename.clone());
                            f.file_type = gen_models::file_types::FileTypes::GenBank;
                            f
                        }],
                        description: "GenBank Import".to_string(),
                    },
                    GenBankImportOptions::default(),
                )
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to import '{}': {e}", filename))
                })?;
                Ok((
                    self.block_groups_in_sample(&collection, &sample),
                    operation_summary,
                ))
            },
            |err| PyRuntimeError::new_err(format!("Failed to import '{}': {err}", filename)),
        )
    }

    /// Build a combinatorial library as one sequence graph.
    ///
    /// The library is a list of columns, or slots, each holding alternative parts. Every route
    /// through the graph picks one part per column, so the graph holds every combination without
    /// listing them. Read the designs with `SequenceGraph.all_sequences`.
    ///
    /// To attach the library to a target, import it in a separate sample so the donor
    /// stays out of target exports. Use `SequenceGraph.add_subgraph` to keep the target's
    /// original routes or `SequenceGraph.splice` to replace the interval between flanks.
    ///
    /// Parameters
    /// ----------
    /// library_name : str
    ///     Name of the new sequence graph.
    /// parts_list : list of list of Sequence
    ///     The columns in order, each a list of named `Sequence` alternatives.
    ///     Use `Sequence.reverse_complement` to place a DNA part on the reverse strand.
    ///     The graph uses the supplied bases. Reverse-strand annotations read the original
    ///     part in uppercase.
    ///     To reverse a whole design, also reverse the order of the columns.
    /// sample : str, optional
    ///     Sample to add the library to. Defaults to the default sample, ``"reference"``.
    /// collection : str, optional
    ///     Collection to add it to. Defaults to the repository's default collection.
    /// merge_ends : bool, optional
    ///     At each column boundary, store the left alternatives' common suffix and the
    ///     right alternatives' common prefix once each. Fixed columns stay intact.
    ///     Edges use offsets on the first alternative's original node, preserving node IDs.
    ///     Raises ValueError if a part would have no middle. Defaults to False.
    /// annotate_parts : bool, optional
    ///     Create one named annotation per part, including any shared ends on other
    ///     nodes. Set to False to skip part annotations regardless of merge_ends. Defaults to True.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The library.
    ///
    /// Examples
    /// --------
    /// >>> promoters = [gen.Sequence("pTet", "TCCCTATCAGTGATAGAGA"), gen.Sequence("pLac", "TTGACA")]
    /// >>> genes = [gen.Sequence("gfp", "ATGAGTAAAGGAGAA"), gen.Sequence("rfp", "ATGGCTTCCTCC")]
    /// >>> library = repo.import_library("expression", [promoters, genes])
    /// >>> len(library.all_sequences())
    /// 4
    #[pyo3(signature = (library_name, parts_list, sample=None, collection=None, *, merge_ends=false, annotate_parts=true))]
    fn import_library(
        &self,
        library_name: String,
        parts_list: Vec<Vec<PySequence>>,
        sample: Option<String>,
        collection: Option<String>,
        merge_ends: bool,
        annotate_parts: bool,
    ) -> PyResult<PySequenceGraph> {
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        let sample = sample.unwrap_or_else(|| Sample::DEFAULT_NAME.to_string());
        let rust_parts_list = library_parts(&parts_list)?;
        // Only columns with reverse parts need explicit readings. Include forward
        // alternatives there so a palindrome can be annotated on both strands.
        let mut annotation_strands = HashSet::new();
        if annotate_parts {
            for (slot, column) in parts_list.iter().enumerate() {
                if column.iter().any(|part| part.strand == Strand::Reverse) {
                    for (part, original) in rust_parts_list[slot].iter().zip(column) {
                        annotation_strands.insert((slot, part, original.strand));
                    }
                }
            }
        }
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary = import_library_with_options(
                    ctx,
                    &collection,
                    &sample,
                    &library_name,
                    rust_parts_list.clone(),
                    LibraryImportOptions {
                        merge_ends,
                        annotate_parts,
                        annotation_strands,
                        ..Default::default()
                    },
                )
                .map_err(|e| match e {
                    LibraryImportError::LibraryCreation(
                        error @ CombinatorialLibraryCreationError::EmptyMiddle(_),
                    ) => PyValueError::new_err(error.to_string()),
                    LibraryImportError::OperationError(OperationError::NoChanges) => {
                        PyRuntimeError::new_err(format!(
                            "Library '{}': already exists",
                            library_name
                        ))
                    }
                    _ => PyRuntimeError::new_err(format!(
                        "Failed to import library '{}': {e}",
                        library_name
                    )),
                })?;
                Ok((
                    self.get_block_group(&collection, &sample, &library_name)?,
                    operation_summary,
                ))
            },
            |err| match err {
                OperationError::NoChanges => {
                    PyRuntimeError::new_err(format!("Library '{}': already exists", library_name))
                }
                _ => PyRuntimeError::new_err(format!(
                    "Failed to import library '{}': {err}",
                    library_name
                )),
            },
        )
    }

    /// Build a combinatorial library from a parts FASTA file and a layout CSV file.
    ///
    /// The same as `import_library`, with the parts and columns read from files.
    /// Pass the returned graph to `SequenceGraph.add_subgraph` or `SequenceGraph.splice`
    /// in the same repository.
    ///
    /// Parameters
    /// ----------
    /// library_name : str
    ///     Name of the new sequence graph.
    /// parts : str
    ///     Path of a FASTA file of named parts. Relative paths are resolved against the current
    ///     working directory.
    /// library : str
    ///     Path of a CSV file without a header, with one column per slot listing the names of its
    ///     alternative parts in rows.
    /// sample : str, optional
    ///     Sample to add the library to. Defaults to the default sample, ``"reference"``.
    /// collection : str, optional
    ///     Collection to add it to. Defaults to the repository's default collection.
    /// merge_ends : bool, optional
    ///     Share common ends at internal column boundaries as in `import_library`.
    ///     Defaults to False.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The library.
    #[pyo3(signature = (library_name, parts, library, sample=None, collection=None, *, merge_ends=false))]
    fn import_library_files(
        &self,
        library_name: String,
        parts: String,
        library: String,
        sample: Option<String>,
        collection: Option<String>,
        merge_ends: bool,
    ) -> PyResult<PySequenceGraph> {
        let parts = absolute_path_string(&parts)?;
        let library = absolute_path_string(&library)?;
        let parts_list = parse_library(&parts, &library)
            .map_err(|e| PyRuntimeError::new_err(format!("Problem parsing library files: {e}")))?;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        let sample = sample.unwrap_or_else(|| Sample::DEFAULT_NAME.to_string());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary = import_library_with_options(
                    ctx,
                    &collection,
                    &sample,
                    &library_name,
                    parts_list.clone(),
                    LibraryImportOptions {
                        parts_file_path: Some(&parts),
                        library_file_path: Some(&library),
                        merge_ends,
                        ..Default::default()
                    },
                )
                .map_err(|e| match e {
                    LibraryImportError::LibraryCreation(
                        error @ CombinatorialLibraryCreationError::EmptyMiddle(_),
                    ) => PyValueError::new_err(error.to_string()),
                    LibraryImportError::OperationError(OperationError::NoChanges) => {
                        PyRuntimeError::new_err(format!(
                            "Library '{}': already exists",
                            library_name
                        ))
                    }
                    _ => PyRuntimeError::new_err(format!(
                        "Failed to import library '{}': {e}",
                        library_name
                    )),
                })?;
                Ok((
                    self.get_block_group(&collection, &sample, &library_name)?,
                    operation_summary,
                ))
            },
            |err| match err {
                OperationError::NoChanges => {
                    PyRuntimeError::new_err(format!("Library '{}': already exists", library_name))
                }
                _ => PyRuntimeError::new_err(format!(
                    "Failed to import library '{}': {err}",
                    library_name
                )),
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use r#gen::test_helpers::setup_gen_on_disk;
    use gen_core::{NO_CHROMOSOME_INDEX, is_end_node, is_start_node};
    use gen_models::{block_group::BlockGroup, block_group_edge::BlockGroupEdge, path::Path};
    use pyo3::{Python, types::PyString};

    use super::PyRepository;

    #[test]
    fn test_import_sequence_circular_closes_graph_and_preserves_path() {
        Python::initialize();
        Python::attach(|python| {
            let context = setup_gen_on_disk();
            let repository = PyRepository {
                context: context.db_context().clone(),
            };
            let sequence = PyString::new(python, "ATCG");
            for circular in [false, true] {
                let name = if circular { "circular" } else { "linear" };
                let graph = repository
                    .import_sequence(
                        sequence.as_any(),
                        Some(name.to_string()),
                        None,
                        circular,
                        None,
                        false,
                        None,
                    )
                    .unwrap();
                let conn = repository.context.graph().conn();
                let edges = BlockGroupEdge::edges_for_block_group(conn, &graph.id, None);
                let closing_edges = edges
                    .iter()
                    .filter(|edge| edge.chromosome_index == NO_CHROMOSOME_INDEX)
                    .collect::<Vec<_>>();
                assert_eq!(closing_edges.len(), if circular { 2 } else { 0 });
                if circular {
                    assert!(closing_edges.iter().any(|edge| {
                        edge.edge.source_node_id == edge.edge.target_node_id
                            && edge.edge.source_coordinate == 4
                            && edge.edge.target_coordinate == 0
                    }));
                    assert!(closing_edges.iter().any(|edge| {
                        is_end_node(edge.edge.source_node_id)
                            && is_start_node(edge.edge.target_node_id)
                    }));
                }
                let path = BlockGroup::get_current_path(conn, &graph.id, None).unwrap();
                assert_eq!(Path::edges_for_path(conn, &path.id, None).len(), 2);
            }
        });
    }
}

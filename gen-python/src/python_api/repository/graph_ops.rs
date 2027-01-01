use r#gen::commands::graph_operations::{
    derive_chunks::derive_chunks_operation, derive_subgraph::derive_subgraph_operation,
};
use gen_core::{Strand, region::Region};
use gen_models::{
    operations::{OperationInfo, OperationSummary},
    reference_alias::ReferenceAlias,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
};
use pyo3_stub_gen::derive::gen_stub_pymethods;

use super::{
    PyRepository, run_context_operation_write,
    stitch::{StitchSource, stitch_sources},
};
use crate::python_api::{
    block_group::PySequenceGraph, graph_search::PyGraphLocus, sample::PySample,
};

#[gen_stub_pymethods]
#[pymethods]
impl PyRepository {
    /// Declare alternative names for a reference sequence used by `update_with_vcf`.
    ///
    /// Supply the graph name and the VCF contig name as identifiers. The first
    /// argument labels the group. Gen already knows some common aliases, and adding
    /// a duplicate identifier can fail. For tracks attached with `import_annotations`,
    /// use the exact graph name and check that the features appear.
    ///
    /// Matching is forgiving where the naming schemes are: ``refseq_accession_id`` and
    /// ``genbank_id`` also match without their version suffix, and ``ensembl_id``, ``custom_id``
    /// and ``chromosome`` also match with a ``chr``, ``Chr``, ``chrom``, ``Chrom``, ``chromosome``
    /// or ``Chromosome`` prefix. ``ucsc_id`` matches only as given.
    ///
    /// Parameters
    /// ----------
    /// reference_name : str
    ///     A label for this group of names.
    /// refseq_accession_id : str, optional
    ///     RefSeq accession, such as ``"NC_000007.14"``.
    /// genbank_id : str, optional
    ///     GenBank accession, such as ``"CM000669.2"``.
    /// ensembl_id : str, optional
    ///     Ensembl name, such as ``"7"`` or ``"XI"``.
    /// ucsc_id : str, optional
    ///     UCSC name, such as ``"chr7"``.
    /// custom_id : str, optional
    ///     Any other name.
    /// chromosome : int, optional
    ///     Chromosome number, for names such as Roman numerals: 11 for Ensembl's ``"XI"``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If no identifier is given.
    ///
    /// Examples
    /// --------
    /// >>> ref = repo.import_reference_fasta("vector.fa", "ref")  # record named vector
    /// >>> with repo.transaction("Match VCF contigs and import calls"):
    /// ...     repo.add_reference_alias("vector aliases", custom_id="vector", ucsc_id="chrVectorA")
    /// ...     samples = repo.update_with_vcf("variants.vcf", reference=ref.name)
    #[pyo3(signature = (
        reference_name,
        *,
        refseq_accession_id=None,
        genbank_id=None,
        ensembl_id=None,
        ucsc_id=None,
        custom_id=None,
        chromosome=None,
    ))]
    #[expect(clippy::too_many_arguments, reason = "mirrors the CLI flags")]
    fn add_reference_alias(
        &self,
        reference_name: &str,
        refseq_accession_id: Option<String>,
        genbank_id: Option<String>,
        ensembl_id: Option<String>,
        ucsc_id: Option<String>,
        custom_id: Option<String>,
        chromosome: Option<i64>,
    ) -> PyResult<()> {
        if refseq_accession_id.is_none()
            && genbank_id.is_none()
            && ensembl_id.is_none()
            && ucsc_id.is_none()
            && custom_id.is_none()
            && chromosome.is_none()
        {
            return Err(PyValueError::new_err(
                "add_reference_alias() needs at least one alias identifier",
            ));
        }
        run_context_operation_write(
            &self.context,
            |context| {
                ReferenceAlias::create(
                    context.graph().conn(),
                    reference_name,
                    refseq_accession_id,
                    genbank_id,
                    ucsc_id,
                    ensembl_id,
                    custom_id,
                    chromosome,
                )
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                Ok((
                    (),
                    OperationSummary::new(
                        OperationInfo {
                            files: vec![],
                            description: "add_reference_alias".to_string(),
                        },
                        format!("add aliases for reference '{reference_name}'"),
                    ),
                ))
            },
            |error| PyRuntimeError::new_err(format!("failed to add reference alias: {error}")),
        )
    }

    /// Split the region of `sample` into chunks, either at `breakpoints` or every `chunk_size`
    /// bases, and store them in `new_sample`. Returns the new `Sample`. See also `graph.chunks()`.
    #[pyo3(name = "_derive_chunks")]
    #[gen_stub(skip)]
    #[pyo3(signature = (sample, new_sample, region, backbone=None, breakpoints=None, chunk_size=None, collection=None))]
    #[expect(clippy::too_many_arguments, reason = "mirrors underlying API")]
    fn derive_chunks(
        &self,
        sample: String,
        new_sample: String,
        region: String,
        backbone: Option<String>,
        breakpoints: Option<Vec<i64>>,
        chunk_size: Option<i64>,
        collection: Option<String>,
    ) -> PyResult<PySample> {
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        derive_chunks_operation(
            &self.context,
            Some(collection.clone()),
            sample,
            new_sample.clone(),
            region,
            backbone,
            breakpoints,
            chunk_size,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("Error deriving chunks: {e}")))?;
        Ok(self.block_groups_in_sample(&collection, &new_sample))
    }

    /// Copy the region of `sample` into `new_sample` as a smaller sequence graph and return the new
    /// `Sample`. See also `graph.subgraph()`.
    #[pyo3(name = "_derive_subgraph")]
    #[gen_stub(skip)]
    #[pyo3(signature = (sample, new_sample, region, backbone=None, collection=None))]
    fn derive_subgraph(
        &self,
        sample: String,
        new_sample: String,
        region: String,
        backbone: Option<String>,
        collection: Option<String>,
    ) -> PyResult<PySequenceGraph> {
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        let parsed_region = Region::parse(&region).map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to parse region '{region}': {e}"))
        })?;
        derive_subgraph_operation(
            &self.context,
            Some(collection.clone()),
            sample,
            new_sample.clone(),
            region,
            backbone,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("Error deriving subgraph: {e}")))?;
        self.get_block_group(&collection, &new_sample, &parsed_region.name.to_string())
    }

    /// Join sequence graphs, or parts of them, end to end into a new sequence graph.
    ///
    /// This leaves the inputs intact. Use `SequenceGraph.splice` when an existing
    /// graph should receive the insert. A whole graph contributes all its routes.
    /// A `Locus` contributes every route between its endpoints, including variants
    /// outside the selected route. For a locus from a circular graph, stitching
    /// omits the closing links and leaves the source circular.
    ///
    /// The new current path concatenates each whole graph's current path and each
    /// locus's selected route. Stored annotations are clipped to each part. A feature
    /// that spans two parts remains split in the result. If you split a graph with
    /// overlaps, include each overlap only once. To close the assembly, call
    /// `SequenceGraph.circularize` on the result.
    ///
    /// Parameters
    /// ----------
    /// parts : list of SequenceGraph or Locus
    ///     The parts, in order. They must come from one collection, read on the forward strand and
    ///     not overlap. A `SequenceGraph` part needs a current path, which a subgraph taken off the
    ///     current path may lack; pass a `Locus` of such a graph instead.
    /// new_sample : str
    ///     Sample to put the new sequence graph in.
    /// new_region : str
    ///     Name of the new sequence graph.
    ///
    /// Returns
    /// -------
    /// SequenceGraph
    ///     The joined sequence graph.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If there are no parts, they come from different collections or a locus is reversed.
    /// RuntimeError
    ///     If a whole graph has no current path, appears twice or shares internal edges
    ///     with another whole graph.
    ///
    /// Examples
    /// --------
    /// >>> construct = repo.stitch(
    /// ...     [vector.region("vector:0-100"), insert, vector.region("vector:150-400")],
    /// ...     new_sample="assembly",
    /// ...     new_region="construct",
    /// ... )
    fn stitch(
        &self,
        #[gen_stub(override_type(type_repr = "typing.Sequence[SequenceGraph | Locus]", imports = ("typing")))]
        parts: Vec<Bound<'_, PyAny>>,
        new_sample: String,
        new_region: String,
    ) -> PyResult<PySequenceGraph> {
        let mut collection: Option<String> = None;
        let mut sources = Vec::with_capacity(parts.len());
        for part in &parts {
            let (part_collection, source) = if let Ok(graph) =
                part.extract::<PyRef<PySequenceGraph>>()
            {
                (
                    graph.collection_name.clone(),
                    StitchSource::BlockGroup(graph.id),
                )
            } else if let Ok(locus) = part.extract::<PyRef<PyGraphLocus>>() {
                let graph = locus.sequence_graph().ok_or_else(|| {
                    PyValueError::new_err(
                        "a locus to stitch must come from a sequence graph, such as graph.region(...)",
                    )
                })?;
                let ranges = locus
                    .graph_locus()
                    .slices
                    .iter()
                    .filter(|slice| slice.start < slice.end)
                    .map(|slice| {
                        if slice.strand == Strand::Reverse {
                            return Err(PyValueError::new_err(
                                "stitch() takes forward-strand loci; reverse loci are not supported",
                            ));
                        }
                        Ok((
                            slice.block.node_id,
                            slice.block.sequence_start + slice.start as i64
                                ..slice.block.sequence_start + slice.end as i64,
                        ))
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                (
                    graph.collection_name.clone(),
                    StitchSource::Locus {
                        block_group_id: graph.id,
                        ranges,
                    },
                )
            } else {
                return Err(PyTypeError::new_err(
                    "stitch() parts must be SequenceGraph or Locus objects",
                ));
            };
            match &collection {
                Some(collection) if *collection != part_collection => {
                    return Err(PyValueError::new_err(format!(
                        "all parts must be in the same collection ('{collection}' vs '{part_collection}')"
                    )));
                }
                _ => collection = Some(part_collection),
            }
            sources.push(source);
        }
        let collection = collection
            .ok_or_else(|| PyValueError::new_err("stitch() requires at least one part"))?;

        let stitched = run_context_operation_write(
            &self.context,
            |context| {
                let block_group =
                    stitch_sources(context, &collection, &new_sample, &new_region, &sources)?;
                let summary = OperationSummary::new(
                    OperationInfo {
                        files: vec![],
                        description: "stitch".to_string(),
                    },
                    format!(
                        " {new_sample}: stitched {} parts into {new_region}",
                        sources.len()
                    ),
                );
                Ok((block_group, summary))
            },
            |error| PyRuntimeError::new_err(format!("Error stitching parts: {error}")),
        )?;
        Ok(self.to_py_block_group(stitched))
    }
}

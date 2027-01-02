use std::path::Path;

use r#gen::{
    fasta::FastaError,
    updates::{
        fasta::update_with_fasta,
        gaf::update_with_gaf,
        genbank::update_with_genbank,
        gfa::update_with_gfa,
        vcf::{VcfError, update_with_vcf},
    },
};
use gen_models::errors::OperationError;
use pyo3::{
    exceptions::{PyFileNotFoundError, PyRuntimeError},
    prelude::*,
};
use pyo3_stub_gen::derive::gen_stub_pymethods;

use super::{PyRepository, run_context_operation_write};
use crate::python_api::{sample::PySample, utils::absolute_path_string};

#[gen_stub_pymethods]
#[pymethods]
impl PyRepository {
    /// Derive a new sample with FASTA alternatives at a region of the parent.
    ///
    /// A single record updates the current path for a named path region. Multiple
    /// records add alternatives and leave the current path unchanged. Inspect the
    /// routes with `SequenceGraph.all_sequences` on a small result. For a literal
    /// replacement that removes the original span, use `Sample.copy` followed by
    /// `SequenceGraph.replace` on the copy.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of a FASTA file holding the new sequence. Relative paths are resolved against the
    ///     current working directory.
    /// sample : str
    ///     The sample to start from.
    /// new_sample : str
    ///     Name of the sample to create for the result.
    /// region_name : str
    ///     Zero-based, half-open region. ``"chr1:100-200"`` covers offsets 100 through 199.
    /// collection : str, optional
    ///     Collection of the samples. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The new sample.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If the file cannot be read or the region cannot be resolved.
    #[pyo3(signature = (filename, sample, new_sample, region_name, collection=None))]
    fn update_with_fasta(
        &self,
        filename: String,
        sample: String,
        new_sample: String,
        region_name: String,
        collection: Option<String>,
    ) -> PyResult<PySample> {
        let filename = absolute_path_string(&filename)?;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary = update_with_fasta(
                    ctx,
                    &collection,
                    &sample,
                    &new_sample,
                    &region_name,
                    &filename,
                    false,
                )
                .map_err(|e| match e {
                    FastaError::OperationError(OperationError::NoChanges) => {
                        PyRuntimeError::new_err(format!("'{}': contents already exist", filename))
                    }
                    _ => PyRuntimeError::new_err(format!(
                        "Failed to update from '{}': {e}",
                        filename
                    )),
                })?;
                Ok((
                    self.block_groups_in_sample(&collection, &new_sample),
                    operation_summary,
                ))
            },
            |err| match err {
                OperationError::NoChanges => {
                    PyRuntimeError::new_err(format!("'{}': contents already exist", filename))
                }
                _ => {
                    PyRuntimeError::new_err(format!("Failed to update from '{}': {err}", filename))
                }
            },
        )
    }

    /// Apply the graph in a GFA file to a sample, as a new sample.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the GFA file. Relative paths are resolved against the current working directory.
    /// sample : str
    ///     The sample to start from.
    /// new_sample : str
    ///     Name of the sample to create for the result.
    /// collection : str, optional
    ///     Collection of the samples. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The new sample.
    #[pyo3(signature = (filename, sample, new_sample, collection=None))]
    fn update_with_gfa(
        &self,
        filename: String,
        sample: String,
        new_sample: String,
        collection: Option<String>,
    ) -> PyResult<PySample> {
        let filename = absolute_path_string(&filename)?;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary =
                    update_with_gfa(ctx, &collection, &sample, &new_sample, &filename).map_err(
                        |e| {
                            PyRuntimeError::new_err(format!(
                                "Failed to update from '{}': {e}",
                                filename
                            ))
                        },
                    )?;
                Ok((
                    self.block_groups_in_sample(&collection, &new_sample),
                    operation_summary,
                ))
            },
            |err| PyRuntimeError::new_err(format!("Failed to update from '{}': {err}", filename)),
        )
    }

    /// Insert sequences at places located by aligning their flanks to the graph.
    ///
    /// Use this when a change cannot be given by coordinates, for example in a heterozygous genome
    /// whose graph already holds several haplotypes. The CSV file lists each change as a row with
    /// the columns ``id``, ``left``, ``sequence`` and ``right``: the sequence to insert between a
    /// left and a right flank. Align the flanks to the graph with a graph aligner such as
    /// minigraph, which writes the GAF file; each change is then placed between where its flanks
    /// align.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the GAF file with the flank alignments. Relative paths are resolved against the
    ///     current working directory.
    /// csv : str
    ///     Path of the CSV file of changes.
    /// sample : str
    ///     Sample to write the result to.
    /// parent_sample : str, optional
    ///     Sample to derive ``sample`` from.
    /// collection : str, optional
    ///     Collection of the samples. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The updated sample.
    #[pyo3(signature = (filename, csv, sample, parent_sample=None, collection=None))]
    fn update_with_gaf(
        &self,
        filename: String,
        csv: String,
        sample: String,
        parent_sample: Option<String>,
        collection: Option<String>,
    ) -> PyResult<PySample> {
        let filename = absolute_path_string(&filename)?;
        let csv = absolute_path_string(&csv)?;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let operation_summary = update_with_gaf(
                    ctx,
                    &filename,
                    &csv,
                    &collection,
                    &sample,
                    parent_sample.as_deref(),
                )
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to update from '{}': {e}", filename))
                })?;
                Ok((
                    self.block_groups_in_sample(&collection, &sample),
                    operation_summary,
                ))
            },
            |err| PyRuntimeError::new_err(format!("Failed to update from '{}': {err}", filename)),
        )
    }

    /// Create or update samples from VCF calls relative to a reference.
    ///
    /// By default each sample column of the VCF becomes a new sample derived from the reference,
    /// with the genotypes of that column, so heterozygous variants become alternative routes.
    /// Variants are matched to sequence graphs by chromosome name; use `add_reference_alias` when
    /// the VCF names chromosomes differently.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the VCF file. Relative paths are resolved against the current working directory.
    /// reference : str or list of str, optional
    ///     The reference sample, or samples, the variants are applied to.
    /// genotype : str, optional
    ///     Fixed genotype, such as ``"0/1"`` or ``"1"``, to use for every variant. Give
    ///     ``sample`` with it. Together these override any genotype columns in the file.
    /// sample : str, optional
    ///     Output sample name for a fixed genotype. Without ``genotype``, Gen processes
    ///     all sample columns. Select the desired sample by name in the returned list.
    /// in_place : bool, default False
    ///     Apply variants using coordinates in the existing target graphs. This does
    ///     not change which samples receive the updates.
    /// collection : str, optional
    ///     Collection of the samples. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// list of Sample
    ///     The samples created or updated, even for a single output. Order can vary.
    ///     Use ``{s.name: s for s in samples}`` to select results by name.
    ///
    /// Raises
    /// ------
    /// FileNotFoundError
    ///     If the VCF file does not exist.
    /// RuntimeError
    ///     If the file cannot be applied, or no variant changed anything, for example because a VCF
    ///     without genotypes was given no ``sample`` and ``genotype``.
    ///
    /// Examples
    /// --------
    /// >>> ref = repo.import_reference_fasta("reference.fa", "ref")
    /// >>> samples = repo.update_with_vcf("calls.vcf", reference=ref.name)
    /// >>> by_name = {s.name: s for s in samples}
    ///
    /// For a file without sample columns, supply both an output name and a genotype.
    ///
    /// >>> [design] = repo.update_with_vcf(
    /// ...     "sites.vcf", reference=ref.name, sample="design", genotype="1"
    /// ... )
    #[pyo3(signature = (filename, reference=None, genotype=None, sample=None, in_place=false, collection=None))]
    fn update_with_vcf(
        &self,
        filename: String,
        #[gen_stub(override_type(type_repr = "str | list[str] | None", imports = ()))]
        reference: Option<Bound<'_, PyAny>>,
        genotype: Option<String>,
        sample: Option<String>,
        in_place: bool,
        collection: Option<String>,
    ) -> PyResult<Vec<PySample>> {
        let filename = absolute_path_string(&filename)?;
        // The VCF reader unwraps a failed open and would panic instead of raising.
        if !Path::new(&filename).is_file() {
            return Err(PyFileNotFoundError::new_err(format!(
                "no file at '{filename}'"
            )));
        }
        let parent_samples = match reference {
            None => vec![],
            Some(ref obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    vec![s]
                } else {
                    obj.extract::<Vec<String>>().map_err(|_| {
                        PyRuntimeError::new_err("reference must be a string or list of strings")
                    })?
                }
            }
        };
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let (operation_summary, output_samples) = update_with_vcf(
                    ctx,
                    &filename,
                    &collection,
                    genotype.clone().unwrap_or_default(),
                    sample.as_deref(),
                    parent_samples.clone(),
                    in_place,
                )
                .map_err(|e| match e {
                    VcfError::OperationError(OperationError::NoChanges) => PyRuntimeError::new_err(
                        "No changes made. Provide sample and genotype if missing from VCF.",
                    ),
                    _ => PyRuntimeError::new_err(format!(
                        "Failed to update from '{}': {e}",
                        filename
                    )),
                })?;
                let samples = output_samples
                    .into_iter()
                    .map(|sample_name| self.block_groups_in_sample(&collection, &sample_name))
                    .collect();
                Ok((samples, operation_summary))
            },
            |err| match err {
                OperationError::NoChanges => PyRuntimeError::new_err(
                    "No changes made. Provide sample and genotype if missing from VCF.",
                ),
                _ => {
                    PyRuntimeError::new_err(format!("Failed to update from '{}': {err}", filename))
                }
            },
        )
    }

    /// Update the named sample with sequences and features from a GenBank file.
    ///
    /// To keep the parent unchanged, first use `Sample.copy` and pass the copy's
    /// ``name`` here. Use `import_genbank` for an initial import.
    ///
    /// Parameters
    /// ----------
    /// filename : str
    ///     Path of the GenBank file. Relative paths are resolved against the current working
    ///     directory.
    /// sample : str
    ///     The sample to update.
    /// create_missing : bool, default False
    ///     Also add records that have no sequence graph in the sample yet.
    /// collection : str, optional
    ///     Collection of the samples. Defaults to the repository's default collection.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The updated sample.
    #[pyo3(signature = (filename, sample, create_missing=false, collection=None))]
    fn update_with_genbank(
        &self,
        filename: String,
        sample: String,
        create_missing: bool,
        collection: Option<String>,
    ) -> PyResult<PySample> {
        let filename = absolute_path_string(&filename)?;
        use std::fs::File;
        let collection = collection.unwrap_or_else(|| self.get_default_collection());
        run_context_operation_write(
            &self.context,
            |ctx| {
                let file = File::open(&filename).map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to open '{}': {e}", filename))
                })?;
                let operation_summary = update_with_genbank(
                    ctx,
                    &file,
                    collection.as_ref(),
                    &sample,
                    create_missing,
                    &gen_models::operations::OperationInfo {
                        files: vec![{
                            let mut f =
                                gen_models::operations::OperationFile::new(filename.clone());
                            f.file_type = gen_models::file_types::FileTypes::GenBank;
                            f
                        }],
                        description: "Update from GenBank".to_string(),
                    },
                )
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to update from '{}': {e}", filename))
                })?;
                Ok((
                    self.block_groups_in_sample(&collection, &sample),
                    operation_summary,
                ))
            },
            |err| PyRuntimeError::new_err(format!("Failed to update from '{}': {err}", filename)),
        )
    }
}

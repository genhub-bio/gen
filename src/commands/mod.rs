use std::path::PathBuf;

use clap::{Parser, Subcommand};
use gen_core::DoltHashId;
use gen_diff::operations::DiffRange;
use gen_models::{
    db::{ConfigConnection, DbContext},
    errors::OperationError,
    history::dolt::reset_hard,
    operations::{Defaults as ModelDefaults, OperationSummary, commit_operation_summary},
};

use crate::views::png_export::{DEFAULT_SCALE, MAX_SCALE};

pub mod cache;
pub mod checkout;
pub mod cli_context;
pub mod clone;
pub mod derive;
pub mod export;
pub mod graph_operations;
pub mod import;
#[cfg(feature = "profiling")]
pub mod profile;
pub mod remote;
pub mod squash;
pub mod update;

/// Creates the Dolt commit after the caller has ended its SQL transaction.
///
/// The command or binding that begins a transaction also owns its commit or
/// rollback. If operation metadata preparation or the Dolt commit fails after
/// that boundary, this restores the graph working set to `HEAD`.
pub fn commit_operation(
    context: &DbContext,
    operation_summary: &OperationSummary,
) -> Result<DoltHashId, OperationError> {
    match commit_operation_summary(context, operation_summary) {
        Ok(commit_hash) => Ok(commit_hash),
        Err(operation_error) => {
            if let Err(reset_error) = reset_hard(context.graph().conn(), "HEAD") {
                return Err(OperationError::SQLError(format!(
                    "{operation_error}; additionally failed to restore the graph working set: {reset_error}"
                )));
            }
            Err(operation_error)
        }
    }
}

pub fn parse_diff_revisions(
    source: &str,
    target: Option<&str>,
) -> Result<(String, String, DiffRange), String> {
    if let Some(target) = target {
        if source.contains("..") {
            return Err("A revision range cannot be combined with a separate target ref.".into());
        }
        return Ok((source.to_string(), target.to_string(), DiffRange::TwoDot));
    }

    let (source, target, range) = if let Some((source, target)) = source.split_once("...") {
        (source, target, DiffRange::ThreeDot)
    } else if let Some((source, target)) = source.split_once("..") {
        (source, target, DiffRange::TwoDot)
    } else {
        return Ok((source.to_string(), "HEAD".to_string(), DiffRange::TwoDot));
    };
    if source.is_empty() || target.is_empty() || target.contains("..") {
        return Err("A diff range must contain exactly two non-empty refs.".into());
    }
    Ok((source.to_string(), target.to_string(), range))
}

#[derive(Subcommand)]
pub enum InstallCommands {
    /// Install the bundled gen-sequences skill, overwriting local edits to bundled files
    Skill {
        /// Parent directory for gen-sequences (default: .agents/skills in the current directory)
        #[arg(value_name = "SKILLS_DIR")]
        skills_directory: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
pub enum Commands {
    Init {},
    /// Install Gen resources
    #[command(subcommand)]
    Install(InstallCommands),
    /// Clone a GenHub repository
    ///
    /// Example: gen clone https://www.genhub.bio/api/repos/david-genhub-bio/addgene-plasmid-122028-genbank-diff
    #[command(arg_required_else_help(true))]
    Clone {
        /// The GenHub repository URL to clone
        #[clap(index = 1)]
        url: String,
    },
    #[cfg(feature = "profiling")]
    /// Profile a command and print cumulative per-function timings.
    #[command(arg_required_else_help(true))]
    Profile(profile::Command),
    /// Commands for importing
    Import(import::Command),
    /// Commands for updating
    Update(update::Command),
    /// Commands for exporting
    Export(export::Command),
    /// Commands for transforming file types for input to Gen.
    #[command(arg_required_else_help(true))]
    Transform {
        /// For update-gaf, this transforms the csv to a fasta for use in alignments
        #[arg(long)]
        format_csv_for_gaf: Option<String>,
    },
    /// Translate coordinates of standard bioinformatic file formats.
    #[command(arg_required_else_help(true))]
    Translate {
        /// Transform coordinates of a BED to graph nodes
        #[arg(long)]
        bed: Option<String>,
        /// Transform coordinates of a GFF to graph nodes
        #[arg(long)]
        gff: Option<String>,
        /// The name of the collection to map sequences against
        #[arg(short, long)]
        collection: Option<String>,
        /// The sample name whose graph coordinates are mapped against
        #[arg(short, long)]
        sample: String,
    },
    /// Show a visual representation of a graph in the terminal
    #[command()]
    View {
        /// The name of the graph to view
        #[clap(index = 1)]
        graph: Option<String>,
        /// Read graph state from a historical ref instead of the current checkout
        #[arg(long = "ref")]
        history_ref: Option<String>,
        /// Name of the sample to open directly. If omitted, choose it in the UI.
        #[arg(short, long, conflicts_with_all = ["query", "base"])]
        sample: Option<String>,
        /// Name of the sample to compare against the base. Needs the graph name and --base.
        /// Green marks what only this sample has
        #[arg(long, requires = "base")]
        query: Option<String>,
        /// Name of the sample the query is compared against. Red marks what only this sample
        /// has; shared sequence is drawn plain
        #[arg(long, requires = "query")]
        base: Option<String>,
        /// Look for the sample (or the query and base samples) in a specific collection
        #[arg(short, long)]
        collection: Option<String>,
        /// Position as "node id:coordinate" to center the graph on
        #[arg(short, long)]
        position: Option<String>,
        /// Show the full TUI explorer instead of the inline preview. Includes sidebar explorer and additional interactive features.
        #[arg(short, long)]
        full: bool,
        /// Number of terminal rows for the inline graph view
        #[arg(long, default_value_t = 16)]
        height: u16,
        /// Write the graph to a PNG file instead of opening a viewer. Needs a graph and sample (or --query and --base).
        #[arg(long, value_name = "PATH")]
        png: Option<PathBuf>,
        /// Width of the PNG plot in terminal columns (10 pixels each at scale 1)
        #[arg(long, default_value_t = 600, requires = "png")]
        png_columns: u16,
        /// Height of the PNG plot in terminal rows (22 pixels each at scale 1)
        #[arg(long, default_value_t = 300, requires = "png")]
        png_rows: u16,
        /// Image pixels drawn per logical pixel, so 2 writes a sharper image twice as wide and tall.
        /// The image is labeled 96 dpi times the scale: 1 is 96 dpi, 2 is 192 dpi, 3 is 288 dpi
        /// (close to a 300 dpi print) and 4 is 384 dpi
        #[arg(
            long,
            default_value_t = DEFAULT_SCALE as u8,
            requires = "png",
            value_parser = clap::value_parser!(u8).range(1..=MAX_SCALE as i64)
        )]
        png_scale: u8,
    },
    /// Show a diff of operations and render the consolidated graph
    #[command(name = "view-diff", arg_required_else_help(true))]
    ViewDiff {
        /// Source ref, or a source..target/source...target revision range
        #[clap(index = 1)]
        source: String,
        /// Target ref for the two-argument form (defaults to HEAD)
        #[clap(index = 2)]
        target: Option<String>,
    },
    /// Export a set of operations to a patch file
    #[command(name = "patch-create", arg_required_else_help(true))]
    PatchCreate {
        /// To create a patch against a non-checked out branch.
        #[arg(short, long)]
        branch: Option<String>,
        /// The patch name
        #[arg(short, long)]
        name: String,
        /// The operation(s) to create a patch from. Dolt ranges use start..end or start...end;
        /// multiple or discontinuous selections use commas. HEAD and HEAD~<number> are supported.
        #[clap(index = 1)]
        operation: String,
    },
    /// Apply changes from a patch file
    #[command(name = "patch-apply", arg_required_else_help(true))]
    PatchApply {
        /// The patch file
        #[clap(index = 1)]
        patch: String,
    },
    /// View a patch in the interactive diff viewer
    #[command(name = "patch-view", arg_required_else_help(true))]
    PatchView {
        /// The patch file
        #[clap(index = 1)]
        patch: String,
    },
    /// Manage and create branches
    #[command(arg_required_else_help(true))]
    Branch {
        /// Create a branch with the given name
        #[arg(long, action)]
        create: bool,
        /// Delete a given branch
        #[arg(short, long, action)]
        delete: bool,
        /// Checkout a given branch
        #[arg(long, action)]
        checkout: bool,
        /// List all branches
        #[arg(short, long, action)]
        list: bool,
        #[arg(short, long, action)]
        merge: bool,
        /// Set the remote for the current branch
        #[arg(long)]
        set_remote: Option<String>,
        /// The branch name
        #[clap(index = 1)]
        branch_name: Option<String>,
        /// The operation hash to start a newly created branch at, instead of the current HEAD
        #[clap(index = 2)]
        start_point: Option<String>,
    },
    /// Merge branches
    #[command(arg_required_else_help(true))]
    Merge {
        /// The branch name to merge
        #[clap(index = 1)]
        branch_name: Option<String>,
    },
    /// Migrate a database to a given operation
    #[command(arg_required_else_help(true))]
    Checkout {
        /// Create and checkout a new branch.
        #[arg(short, long)]
        branch: Option<String>,
        /// The operation hash to move to
        #[clap(index = 1)]
        hash: Option<String>,
    },
    /// Reset a branch to a previous operation
    #[command(arg_required_else_help(true))]
    Reset {
        /// The operation hash to reset to
        #[clap(index = 1)]
        hash: String,
    },
    /// Replace commits after a base with one commit and compact the database
    #[command(
        long_about = "Replace commits after a base with one commit and compact the database by default. This rewrites the active branch while preserving its current data."
    )]
    Squash {
        /// Ancestor to keep as the parent of the squashed commit
        base: String,
        /// Message for the squashed commit
        #[arg(short, long, default_value = "Squash commits")]
        message: String,
        /// Defer database compaction
        #[arg(long)]
        no_gc: bool,
    },
    /// View operations carried out against a database
    #[command()]
    Operations {
        /// Edit operation messages
        #[arg(short, long)]
        interactive: bool,
        /// The branch to list operations for
        #[arg(short, long)]
        branch: Option<String>,
    },
    /// Apply an operation to a branch
    #[command(arg_required_else_help(true))]
    Apply {
        /// The operation hash to apply
        #[clap(index = 1)]
        hash: String,
    },
    /// Configure default options
    #[command(arg_required_else_help(true))]
    Defaults {
        /// The default collection to use
        #[arg(short, long)]
        collection: Option<String>,
        /// The default committer name for Dolt-backed commits
        #[arg(long)]
        committer_name: Option<String>,
        /// The default committer email for Dolt-backed commits
        #[arg(long)]
        committer_email: Option<String>,
    },
    /// Manage remote repositories
    #[command(subcommand)]
    Remote(remote::RemoteCommand),

    /// Push the local repo to the remote
    #[command()]
    Push {
        /// The remote to push to
        #[arg(short, long)]
        remote: Option<String>,
        /// The local branch to push (defaults to the current branch)
        #[arg(short, long)]
        branch: Option<String>,
        /// Allow a non-fast-forward remote branch update
        #[arg(long)]
        force: bool,
    },
    #[command()]
    Pull {
        /// The remote to pull from
        #[arg(short, long)]
        remote: Option<String>,
        /// The remote branch to pull (defaults to the current branch)
        #[arg(short, long)]
        branch: Option<String>,
    },
    /// Fetch a remote branch into a remote-tracking ref without changing the checkout
    #[command()]
    Fetch {
        /// The remote to fetch from
        #[arg(short, long)]
        remote: Option<String>,
        /// The remote branch to fetch (defaults to the current branch)
        #[arg(short, long)]
        branch: Option<String>,
    },
    /// Convert annotation coordinates between two samples
    #[command(arg_required_else_help(true))]
    PropagateAnnotations {
        /// The name of the collection to annotate
        #[arg(short = 'c', long)]
        collection: Option<String>,
        /// The name of the sample the annotations are referenced to (if not provided, the default)
        #[arg(short, long)]
        from_sample: String,
        /// The name of the sample to annotate
        #[arg(short, long)]
        to_sample: String,
        /// The name of the annotation file to propagate
        #[arg(short, long)]
        gff: String,
        /// The name of the output file
        #[arg(short, long)]
        output_gff: String,
    },
    /// Add an annotation and accession for a region
    #[command(name = "add-annotation", arg_required_else_help(true))]
    AddAnnotation {
        /// The annotation name
        #[arg(short, long)]
        name: String,
        /// The annotation group name
        #[arg(short, long)]
        group: Option<String>,
        /// The sample name to annotate (defaults to the collection's default sample)
        #[arg(short, long)]
        sample: String,
        /// The region to annotate (region:start-end)
        #[clap(index = 1)]
        region: String,
    },
    /// Add an annotation file without importing its intervals
    #[command(name = "add-annotation-file", arg_required_else_help(true))]
    AddAnnotationFile {
        /// Collection whose paths define the annotation coordinates (defaults to the configured collection)
        #[arg(short = 'c', long)]
        collection: Option<String>,
        /// Coordinate source sample (defaults to the collection's reference sample)
        #[arg(short = 's', long)]
        sample: Option<String>,
        /// The annotation file path
        #[clap(index = 1)]
        path: String,
        /// The annotation file format (gff3, bed, genbank). If omitted, infer from the file extension.
        #[arg(short, long)]
        format: Option<String>,
        /// Optional tabix index file path for the annotation file
        #[arg(long)]
        index: Option<String>,
        /// Optional annotation file name
        #[arg(short, long)]
        name: Option<String>,
        /// Optional operation summary message
        #[arg(short, long)]
        message: Option<String>,
    },
    /// Add one or more files as an operation
    #[command(name = "add-file", arg_required_else_help(true))]
    AddFile {
        /// Files to add to the operation
        #[clap(index = 1, required = true, num_args = 1..)]
        files: Vec<String>,
        /// Optional operation summary message
        #[arg(short, long)]
        message: Option<String>,
    },
    /// Build a k-mer index for fast sequence search
    #[command(name = "build-index")]
    BuildIndex {
        /// The collection to index (defaults to the configured default)
        #[arg(short, long)]
        collection: Option<String>,
        /// Restrict indexing to a specific sample
        #[arg(short, long)]
        sample: Option<String>,
        /// K-mer size used when building the index
        #[arg(short, long, default_value = "16")]
        kmer_size: usize,
    },
    /// Clear the search index cache
    #[command(name = "clear-index")]
    ClearIndex {
        /// The collection to clear indices for (defaults to the configured default)
        #[arg(short, long)]
        collection: Option<String>,
        /// Restrict clearing to a specific sample
        #[arg(short, long)]
        sample: Option<String>,
    },
    /// Clear cached remote assets
    #[command(name = "cache-clear")]
    CacheClear {},
    /// Search for an exact sequence across all block groups
    ///
    /// Each match is reported with a blocks column formatted as [hash:start-end, ...],
    /// where hash is a 12-character node hash prefix from the original node the block
    /// was carved from at coordinates start/end. The offset column gives the position
    /// within the first block where the match begins.
    #[command(arg_required_else_help(true))]
    Search {
        /// The sequence to search for
        #[clap(index = 1)]
        query: String,
        /// Restrict the search to a specific sample
        #[arg(short, long)]
        sample: Option<String>,
        /// The collection to search in
        #[arg(short, long)]
        collection: Option<String>,
    },
    /// List all samples in the current collection
    ListSamples {
        /// Read graph state from a historical ref instead of the current checkout
        #[arg(long = "ref")]
        history_ref: Option<String>,
    },
    #[command()]
    /// List all regions/contigs in the current collection and given sample
    ListGraphs {
        /// Read graph state from a historical ref instead of the current checkout
        #[arg(long = "ref")]
        history_ref: Option<String>,
        /// The name of the collection to list graphs for
        #[arg(short = 'c', long)]
        collection: Option<String>,
        /// The name of the sample to list graphs for
        #[arg(short, long)]
        sample: String,
    },
    /// Extract a sequence from a graph
    #[command(arg_required_else_help(true))]
    GetSequence {
        /// Read graph state from a historical ref instead of the current checkout
        #[arg(long = "ref")]
        history_ref: Option<String>,
        /// The name of the collection containing the sequence
        #[arg(short = 'c', long)]
        collection: Option<String>,
        /// The name of the sample containing the sequence
        #[arg(short, long)]
        sample: String,
        /// The name of the graph to get the sequence for
        #[arg(short, long)]
        graph: Option<String>,
        /// The start coordinate of the sequence
        #[arg(long)]
        start: Option<i64>,
        /// The end coordinate of the sequence
        #[arg(long)]
        end: Option<i64>,
        /// The region (name:start-end format) of the sequence
        #[arg(long)]
        region: Option<String>,
    },
    /// Output a file representing the diff between a query and base
    Diff {
        /// The name of the collection to diff
        #[arg(short = 'c', long)]
        collection: Option<String>,
        /// Name of the sample whose contents are compared against the base
        #[arg(long, visible_alias = "sample1")]
        query: String,
        /// Name of the sample used as the comparison reference
        #[arg(long, visible_alias = "sample2")]
        base: String,
        /// The name of the output GFA file
        #[arg(long)]
        gfa: String,
    },
    /// Commands for deriving new sequence graphs
    #[command(arg_required_else_help(true))]
    Derive(derive::Command),
    #[command(
        verbatim_doc_comment,
        long_about = "Combine multiple sequence graphs into one. Example:
    gen make-stitch --sample parent_sample --new-sample my_child_sample --regions chr1.2,chr1.3 --new-region spliced_chr1"
    )]
    MakeStitch {
        /// The name of the collection to derive the subgraph from
        #[arg(short = 'c', long)]
        collection: Option<String>,
        /// The name of the parent sample
        #[arg(short, long)]
        sample: String,
        /// The name of the new sample
        #[arg(long)]
        new_sample: String,
        /// The names of the regions to combine
        #[arg(long)]
        regions: String,
        /// The name of the new region
        #[arg(long)]
        new_region: String,
    },
    AddReferenceAliases {
        /// The name of the reference to set up aliases for
        #[arg(long)]
        reference_name: String,
        /// The refseq accession ID
        #[arg(long)]
        refseq_accession_id: Option<String>,
        /// The genbank ID
        #[arg(long)]
        genbank_id: Option<String>,
        /// The ensembl ID
        #[arg(long)]
        ensembl_id: Option<String>,
        /// The UCSC ID
        #[arg(long)]
        ucsc_id: Option<String>,
        /// A custom ID, can be anything
        #[arg(long)]
        custom_id: Option<String>,
        /// The chromosome number (for cases like Roman numberals, eg 11 if the ensembl ID is XI)
        #[arg(long)]
        chromosome: Option<i64>,
    },
}

#[derive(Parser)]
#[command(version, about, long_about = None, arg_required_else_help(true))]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,
}

pub fn get_default_collection(conn: &ConfigConnection) -> String {
    ModelDefaults::get(conn)
        .and_then(|defaults| defaults.collection_name)
        .unwrap_or_else(|| "default".to_string())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use clap::Parser;
    use gen_diff::operations::DiffRange;

    use super::{Cli, Commands, parse_diff_revisions};
    use crate::views::png_export::DEFAULT_SCALE;

    #[test]
    fn test_annotation_file_accepts_coordinate_source() {
        let cli = Cli::try_parse_from([
            "gen",
            "add-annotation-file",
            "genes.gff3",
            "--sample",
            "edited",
            "--collection",
            "genome",
        ])
        .expect("should parse annotation coordinate source");
        let Some(Commands::AddAnnotationFile {
            sample, collection, ..
        }) = cli.command
        else {
            panic!("should parse annotation file command");
        };
        assert_eq!(sample.as_deref(), Some("edited"));
        assert_eq!(collection.as_deref(), Some("genome"));
        let cli = Cli::try_parse_from(["gen", "add-annotation-file", "genes.bed"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Commands::AddAnnotationFile {
                sample: None,
                collection: None,
                ..
            })
        ));
    }

    #[test]
    fn test_import_and_update_variants_accept_commit_messages() {
        let cases: [&[&str]; 11] = [
            &[
                "import", "fasta", "input.fa", "--sample", "sample", "-m", "message",
            ],
            &[
                "import",
                "genbank",
                "input.gb",
                "--sample",
                "sample",
                "--message",
                "message",
            ],
            &[
                "import",
                "gfa",
                "input.gfa",
                "--sample",
                "sample",
                "-m",
                "message",
            ],
            &[
                "import",
                "library",
                "library",
                "parts.fa",
                "library.csv",
                "--sample",
                "sample",
                "--message",
                "message",
            ],
            &[
                "update",
                "fasta",
                "input.fa",
                "--new-sample",
                "updated",
                "--region-name",
                "region",
                "-m",
                "message",
            ],
            &[
                "update",
                "gaf",
                "input.gaf",
                "--csv",
                "changes.csv",
                "--message",
                "message",
            ],
            &["update", "genbank", "input.gb", "-m", "message"],
            &[
                "update",
                "gfa",
                "input.gfa",
                "--new-sample",
                "updated",
                "--message",
                "message",
            ],
            &[
                "update",
                "library",
                "--new-sample",
                "updated",
                "--region-name",
                "region",
                "--library",
                "library.csv",
                "--parts",
                "parts.fa",
                "-m",
                "message",
            ],
            &[
                "update",
                "sequence",
                "ACGT",
                "--new-sample",
                "updated",
                "--region-name",
                "region",
                "--message",
                "message",
            ],
            &[
                "update",
                "vcf",
                "input.vcf",
                "--sample",
                "sample",
                "-m",
                "message",
            ],
        ];

        for case in cases {
            let parsed = Cli::try_parse_from(std::iter::once("gen").chain(case.iter().copied()));
            if let Err(error) = parsed {
                panic!("should parse {:?}: {error}", case);
            }
        }
    }

    #[test]
    fn test_view_diff_accepts_two_ref_form() {
        let cli = Cli::try_parse_from(["gen", "view-diff", "main", "feature"])
            .expect("should parse view-diff command");
        let Some(Commands::ViewDiff { source, target }) = cli.command else {
            panic!("should parse view-diff command");
        };
        assert_eq!(source, "main");
        assert_eq!(target.as_deref(), Some("feature"));
        assert_eq!(
            parse_diff_revisions(&source, target.as_deref()),
            Ok(("main".into(), "feature".into(), DiffRange::TwoDot))
        );
    }

    #[test]
    fn test_view_diff_accepts_dot_ranges() {
        let cli = Cli::try_parse_from(["gen", "view-diff", "main...feature"])
            .expect("should parse three-dot view-diff command");
        let Some(Commands::ViewDiff { source, target }) = cli.command else {
            panic!("should parse view-diff command");
        };
        assert_eq!(target, None);
        assert_eq!(
            parse_diff_revisions(&source, None),
            Ok(("main".into(), "feature".into(), DiffRange::ThreeDot))
        );
        assert_eq!(
            parse_diff_revisions("main..feature", None),
            Ok(("main".into(), "feature".into(), DiffRange::TwoDot))
        );
    }

    #[test]
    fn test_view_accepts_query_and_base() {
        let cli =
            Cli::try_parse_from(["gen", "view", "m123", "--query", "foo", "--base", "unknown"])
                .expect("should parse a sample graph diff");
        let Some(Commands::View {
            graph, query, base, ..
        }) = cli.command
        else {
            panic!("should parse view command");
        };
        assert_eq!(graph.as_deref(), Some("m123"));
        assert_eq!(query.as_deref(), Some("foo"));
        assert_eq!(base.as_deref(), Some("unknown"));
    }

    #[test]
    fn test_view_png_options_parse() {
        let cli = Cli::try_parse_from([
            "gen",
            "view",
            "m123",
            "--sample",
            "s1",
            "--png",
            "plot.png",
            "--png-columns",
            "80",
        ])
        .expect("should parse png export options");
        let Some(Commands::View {
            png,
            png_columns,
            png_rows,
            png_scale,
            ..
        }) = cli.command
        else {
            panic!("should parse view command");
        };
        assert_eq!(png, Some(PathBuf::from("plot.png")));
        assert_eq!(
            (png_columns, png_rows, png_scale),
            (80, 300, DEFAULT_SCALE as u8)
        );
        assert!(Cli::try_parse_from(["gen", "view", "--png-rows", "10"]).is_err());
        assert!(Cli::try_parse_from(["gen", "view", "--png-scale", "2"]).is_err());
        assert!(
            Cli::try_parse_from(["gen", "view", "--png", "plot.png", "--png-scale", "0"]).is_err()
        );
        let scaled = Cli::try_parse_from(["gen", "view", "--png", "plot.png", "--png-scale", "3"])
            .expect("should parse png scale");
        let Some(Commands::View { png_scale, .. }) = scaled.command else {
            panic!("should parse view command");
        };
        assert_eq!(png_scale, 3);
    }

    #[test]
    fn test_view_sample_diff_requires_both_endpoints() {
        let error = match Cli::try_parse_from(["gen", "view", "m123", "--query", "foo"]) {
            Ok(_) => panic!("query without base should fail"),
            Err(error) => error,
        };

        assert!(
            error.to_string().contains("--base"),
            "missing endpoint error should name --base: {error}"
        );
    }

    #[test]
    fn test_collection_option_accepts_long_and_short_forms() {
        for collection_flag in ["--collection", "-c"] {
            let cli = Cli::try_parse_from([
                "gen",
                "list-graphs",
                collection_flag,
                "selected",
                "--sample",
                "default",
            ])
            .expect("should parse the collection selector");
            let Some(Commands::ListGraphs { collection, .. }) = cli.command else {
                panic!("should parse list-graphs command");
            };
            assert_eq!(collection.as_deref(), Some("selected"));
        }
    }

    #[test]
    fn test_gfa_diff_uses_query_and_base_names() {
        let cli = Cli::try_parse_from([
            "gen",
            "diff",
            "--query",
            "foo",
            "--base",
            "unknown",
            "--gfa",
            "sample-diff.gfa",
        ])
        .expect("should parse query and base for a GFA diff");
        let Some(Commands::Diff { query, base, .. }) = cli.command else {
            panic!("should parse diff command");
        };
        assert_eq!(query, "foo");
        assert_eq!(base, "unknown");
    }

    #[test]
    fn test_cache_clear_command_parses() {
        let cli =
            Cli::try_parse_from(["gen", "cache-clear"]).expect("should parse cache-clear command");
        assert!(matches!(cli.command, Some(Commands::CacheClear {})));
    }

    mod commit_tests {
        use gen_models::{
            collection::Collection,
            history::dolt::status_rows,
            operations::{OperationFile, OperationInfo, OperationSummary},
        };

        use super::super::commit_operation;
        use crate::test_helpers::setup_gen_on_disk;

        #[test]
        fn test_commit_operation_restores_graph_state_when_commit_preparation_fails() {
            let context = setup_gen_on_disk();
            let graph = context.graph().conn();
            assert!(
                status_rows(graph)
                    .expect("should read initial Dolt status")
                    .is_empty(),
                "test repository should start with a clean working set"
            );

            graph
                .execute("BEGIN TRANSACTION", [])
                .expect("should begin graph transaction");
            Collection::create(graph, "failed-operation")
                .expect("should create graph state for the failed operation");
            let missing_input = context
                .workspace()
                .base_dir()
                .join("missing-input.fa")
                .to_string_lossy()
                .into_owned();
            let operation_summary = OperationSummary::new(
                OperationInfo {
                    files: vec![OperationFile::new(missing_input)],
                    description: "import fasta".to_string(),
                },
                "operation whose asset preparation fails",
            );

            graph
                .execute("END TRANSACTION", [])
                .expect("should end graph transaction");
            assert!(
                graph.is_autocommit(),
                "the caller should end its transaction before committing the operation"
            );
            let result = commit_operation(&context, &operation_summary);

            assert!(
                result.is_err(),
                "missing input should fail commit preparation"
            );
            let status = status_rows(graph).expect("should read Dolt status after failed commit");
            assert!(
                status.is_empty(),
                "failed commit preparation should restore the pre-operation working set: {status:?}"
            );
        }
    }
}

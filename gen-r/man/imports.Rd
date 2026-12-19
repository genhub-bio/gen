\name{import_fasta}
\alias{import_fasta}
\alias{import_gfa}
\alias{import_genbank}
\alias{import_library_files}
\title{Import Data into a Gen Collection}
\usage{
import_fasta(
  workspace_path = NULL,
  db_path = NULL,
  filename,
  name = NULL,
  sample = "sample",
  fai = NULL,
  gzi = NULL
)

import_gfa(
  workspace_path = NULL,
  db_path = NULL,
  filename,
  name = NULL,
  sample = "sample"
)

import_genbank(
  workspace_path = NULL,
  db_path = NULL,
  filename,
  name = NULL,
  sample = "sample"
)

repo$import_library_files(
  library_name,
  parts,
  library,
  sample = "sample",
  collection = NULL,
  merge_ends = FALSE
)
}
\arguments{
  \item{workspace_path}{Optional path to the workspace root.}

  \item{db_path}{Optional path to a specific SQLite database.}

  \item{filename}{Input filename for FASTA, GFA, or GenBank import.}

  \item{name}{Collection name. Required if no default collection is set.}

  \item{sample}{Sample name to import into.}

  \item{fai}{Optional path or URI for the FASTA index file.}

  \item{gzi}{Optional path or URI for the BGZF index file.}

  \item{library_name}{Library name for combinatorial library imports.}

  \item{parts}{Path to a FASTA file describing parts for \code{import_library_files()}.}

  \item{library}{Path to a CSV library layout file for \code{import_library_files()}.}

  \item{repo}{A \code{Repository}.}

  \item{collection}{Collection name or \code{NULL} for the default.}

  \item{merge_ends}{Share common suffixes and prefixes at internal column boundaries.
  Part annotations span the full route, including shared ends.}
}
\value{
Library imports return a \code{SequenceGraph}.
}
\description{
These functions ingest external sequence representations into a Gen
collection. Depending on the input format, they either create a new collection
or add additional samples and paths to an existing collection. When importing
a BGZF FASTA, pass its ".fai" and ".gzi" files explicitly with the \code{fai}
and \code{gzi} arguments.
}
\examples{
\dontrun{
init()

import_fasta(filename = "reference.fa", name = "demo", sample = "reference")
import_gfa(filename = "graph.gfa", name = "demo", sample = "sample-a")
import_genbank(filename = "record.gb", name = "demo", sample = "sample-a")

parts_list <- list(
  c(`part-a` = "AAAA", `part-b` = "CCCC"),
  c(`part-c` = "GGGG", `part-d` = "TTTT")
)
repo <- Repository()
import_library(repo, "library-a", parts_list, collection = "demo", sample = "sample-a")
repo$import_library_files("library-b", "parts.fa", "design.csv", merge_ends = TRUE)
}
}
\seealso{
\code{\link{import_library}}, \code{\link{update_with_fasta}}, \code{\link{export_fasta}},
\code{\link{Repository}}
}

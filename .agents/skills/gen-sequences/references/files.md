# Importing sequences and alignments, updating from files, and exporting

File APIs take filename strings (`add_file` and `Asset.save_as` also accept `Path` objects). Relative paths
resolve against the current working directory, wherever the repository lives. Exports and `save_as` write relative to it too.

A standalone import or update commits on success. Use `with repo.transaction("..."):`
for related writes and their checks. Let exceptions escape to discard the whole step.
Write exports and asset copies after commit. Rollback cannot undo filesystem writes.

## Choosing an import

| You have | Call | Returns |
|---|---|---|
| a string, `Seq` or `SeqRecord` in memory | `repo.import_sequence()` | `SequenceGraph` |
| a FASTA file of independent records | `repo.import_fasta()` | `Sample`, one graph per record |
| a multiple sequence alignment | `repo.import_alignment()` | one `SequenceGraph` and a list of row loci |
| a FASTA that other samples are derived against (VCF reference) | `repo.import_reference_fasta()` | `Sample` |
| a GenBank file with features | `repo.import_genbank()` | `Sample` |
| a GFA file with nodes and edges | `repo.import_gfa()` | `SequenceGraph` |
| named parts plus a library design | `repo.import_library()` / `import_library_files()` | `SequenceGraph` (see `design.md`) |
| a GFF/BED/GenBank annotation file for existing graphs | `repo.import_annotations()` | operation `HashId` or `None` in a transaction |
| variants in a VCF | `repo.update_with_vcf()` | `list[Sample]` |

## Imports and return types

```text
repo.import_fasta(filename, sample=None, collection=None, fai=None, gzi=None)
repo.import_reference_fasta(filename, reference, collection=None, fai=None, gzi=None)
repo.import_genbank(filename, sample=None, collection=None)
repo.import_gfa(filename, sample=None, collection=None)
repo.import_sequence(sequence, name=None, sample=None, circular=False, collection=None, *, exist_ok=False, sequence_type=None)
repo.import_reference_sequence(sequence, reference, name=None, circular=False, collection=None, *, exist_ok=False)
repo.import_alignment(name, alignment, *, sequence_type=None, sample=None, collection=None)
repo.import_library(library_name, parts_list, sample=None, collection=None, *, merge_ends=False, annotate_parts=True)
repo.import_library_files(library_name, parts, library, sample=None, collection=None, *, merge_ends=False)
```

| Import | Return |
|---|---|
| FASTA, reference FASTA, GenBank | `Sample` |
| GFA, library, library files | `SequenceGraph` |
| sequence, reference sequence | `SequenceGraph` |
| alignment | `tuple[SequenceGraph, list[Locus]]` |

Pass a local FASTA path to Python. `fai` supplies a FASTA index, including for a
plain FASTA. `gzi` requires BGZF compression. FASTA imports have no `shallow=`
argument. For indexed access to a remote BGZF file, use the
[CLI with both indexes](cli.md#importing-genomes-plasmids-and-libraries).

GenBank imports load features into `graph.annotations`.
Records marked circular on the LOCUS line are already closed. Their first base
stays at index zero.

Repeating the same FASTA import into the same sample can fail with "contents already
exist". Reuse the sample or choose a fresh name. With `exist_ok=True`, the sequence
imports reuse a graph only if it spells exactly one distinct sequence matching the
input. An explicit `sequence_type` must also match.

Use `repo.import_sequence("MKKW", name="toy", sequence_type="AA")` for a protein.
The default for new sequences is DNA. See [Codon optimization](codon-optimization.md)
for reverse translation of selected protein variants.

`import_sequence()` accepts a string, Biopython `Seq`, or `SeqRecord`. Strings and
`Seq` values need `name`; a `SeqRecord` supplies its id unless overridden. `circular=True`
stores a circular graph (plasmids). It imports sequence, not the record's feature annotations.
Its `sample` argument (and `import_reference_sequence()`'s `reference`) accepts a name or a
`Sample`; a sample object supplies its collection unless explicitly overridden. Do not
assume file imports or updates also accept sample objects: their sample arguments are strings.

For a fresh sample, call `repo.new_sample(name, collection=None)` once before the
first import. It raises `ValueError` if that collection already has graphs for the
name. Reuse the live view for later imports or call `repo.get_sample(name)` in
the same collection. Use a distinct graph name for each new sequence.
Passing a name directly to `import_sequence()` also works for a new or existing
sample. The default sample name is `"reference"`.

```python
with repo.transaction("Import the parent vector and library parts"):
    parent = repo.new_sample("parent")
    graph = repo.import_sequence("AAAACCCCGGGGTTTT", name="vector", sample=parent)
    assert parent["vector"].id == graph.id
    sample = repo.import_fasta("parts.fa", sample="library_parts")
    for part in sample:
        print(part.name, part[:4].sequence)
```

## Biopython records (import only)

Biopython is for getting records into Gen, not for editing them afterwards. If a
Biopython `Seq` or `SeqRecord` already exists in memory, hand it to Gen as is:

```python
from Bio import SeqIO

with repo.transaction("Import records"):
    for record in SeqIO.parse("input.fa", "fasta"):
        repo.import_sequence(record, sample="records")
```

For a plain FASTA file prefer `repo.import_fasta()`, which imports all records in one
call. After import, use the edit methods in [design.md](design.md).

## Multiple sequence alignments

`repo.import_alignment()` accepts Biopython’s `MultipleSeqAlignment` and
`Alignment` directly. Gen uses the gap positions to build one graph.

```python
from Bio import AlignIO

alignment = AlignIO.read("proteins.fasta", "fasta")
graph, members = repo.import_alignment("proteins", alignment, sequence_type="AA")
for record, member in zip(alignment, members):
    print(record.id, member.sequence)
```

For an `Alignment` from `Align.read()`, use `zip(alignment.sequences, members)`
in the loop to get the record ids.

You can also pass equal-width strings or `SeqRecord` objects. Use forward rows
with `-` for gaps and at least one residue per row.

The first row supplies the reference coordinates. Keep `members` for the exact
input routes in row order, including duplicates. Row labels stay with the
alignment. `graph.all_sequences()` can include combinations absent from the input.

## Annotation files

**Check which sequence the GFF or BED file uses as its reference.** Gen interprets
feature coordinates on the selected graph's current path when it reads the file.
Importing the file before editing does not freeze those coordinates. An upstream
insertion or deletion can silently move a feature onto different bases.

For example, after a two-base insertion before a feature at GFF positions 5–8,
the original bases are now at positions 7–10. Gen still reads positions 5–8.
Even if the contig names match, verify that the current path uses the file's
coordinate system before relying on the annotations.

```python
op = repo.import_annotations(filename, format=None, index=None, name=None, message=None)
graph.annotations        # database and attached-file annotations together
```

`import_annotations()` records an annotation file as an asset and returns the `HashId` of the
operation that recorded it in autocommit mode. Inside a transaction it returns `None`.
The outer commit assigns the history id. Format is inferred from the filename unless supplied (`"gff3"`,
`"bed"` or `"genbank"`); a neighboring tabix index is discovered unless an `index` path is
given. `name` controls the display/track name. File reference names must match the graph
context (the sequence names in the file must match graph or path names) to appear in
`.annotations`; if nothing shows up, compare the file's reference names with `graph.name`.
Annotations you create from Python are in `design.md`.

## Updating a sample from a file

```text
repo.update_with_fasta(filename, sample, new_sample, region_name, collection=None)
repo.update_with_genbank(filename, sample, create_missing=False, collection=None)
repo.update_with_gfa(filename, sample, new_sample, collection=None)
repo.update_with_vcf(filename, reference=None, genotype=None, sample=None,
                     in_place=False, collection=None)
repo.update_with_gaf(filename, csv, sample, parent_sample=None, collection=None)
```

Use `library = repo.import_library_files("cassette", parts_fasta, layout_csv, sample="inserts")`
in the target repository. [Attach the library](assembly.md#replace-a-span-or-insert-a-library)
with `graph.add_subgraph(library, after=left, before=right)` to retain existing routes,
or `graph.splice(library, after=left, before=right)` to replace the interval between the flanks.

VCF returns `list[Sample]`. Other file updates return one `Sample`. FASTA and GFA
derive the named output sample. Use a single FASTA record to update the current
path of a named path region. Multiple records add alternatives and leave the current
path unchanged. Check `graph.all_sequences()` on small results to see retained routes.
For a literal replacement, copy the sample and call `graph.replace(span, sequence)`
on its graph in the same transaction (see [design.md](design.md)).
GenBank updates the specified sample. Use `create_missing=True` to allow new graphs.
Only newly created graphs take their topology from the record.

For VCF, give `reference` as an existing parent sample name or list of names.
With genotype columns Gen processes **all columns**. Passing `sample=` alone does
not filter them. Select returned samples by name because their order can vary.
For a file without genotypes, pass both `sample=` and `genotype=` to specify the
output name and a fixed genotype for all records. This pair overrides column calls.
`in_place=True` changes how coordinates are applied in the target graphs. It does
not redirect the updates to the reference sample.

For a new VCF alias, suppose the graph is called `vector` and the VCF uses
`chrVectorA`. Give the graph name and file identifier together.

```python
repo.add_reference_alias("vector aliases", custom_id="vector", ucsc_id="chrVectorA")
```

The first argument is a label. Supply at least one identifier, including the graph’s
name. The keyword-only identifiers are `refseq_accession_id`, `genbank_id`, `ensembl_id`,
`ucsc_id`, `custom_id` and `chromosome` (an integer). RefSeq and GenBank accessions also
match without their version suffix. Gen already includes some aliases, such as
`NC_000007.14` and `chr7`. Re-registering an existing identifier can fail.
This example records the alias independently. To keep it only if a file update
succeeds, put both calls in one transaction. For attached annotation files, prefer
an exact graph name and verify the feature in `graph.annotations`. A BED record
using this VCF alias can be absent even when the file imports successfully.

A single update can commit on its own when no further checks or edits depend on it.

```python
edited = repo.update_with_fasta(
    "insert.fa", sample="parent", new_sample="file-style-design",
    region_name="vector:4-8",
)
```

For a VCF with a sample column named `sequenced`, check the output before committing.

```python
with repo.transaction("Import the reference and apply VCF calls"):
    repo.import_reference_fasta("ref.fa", "ref")
    variants = repo.update_with_vcf("variants.vcf", reference="ref")
    by_name = {sample.name: sample for sample in variants}
    sequenced = by_name["sequenced"]
```

## Keeping other files

Keep readable originals in the project directory alongside `.gen/`. Add the project
README and final report when ready. Choose files individually. Gen stores imported
files and files you explicitly add as assets, without scanning neighboring files.

`repo.add_file(filename, message=None)` returns an `Asset` snapshot without importing
the file as sequence. Add it again after changing the contents. Adding an unchanged
file twice raises `RuntimeError`. Verify the returned asset so an older version with
the same name cannot pass the check.

```python
asset = repo.add_file(repo.gen_dir.parent / "README.md")
assert asset in repo.get_assets()  # after commit
print(asset.id, asset.name, asset.path)
asset.save_as("copy.md", overwrite=False)
```

Inside a transaction, check `asset in repo.get_working_assets()` before commit.

`Asset` has `id` (`HashId`), `name`
(original file name or `None`), `path` (the stored copy under `.gen`, which has a hashed filename;
raises `FileNotFoundError` if not downloaded yet) and `save_as(destination, *, overwrite=False)`,
which writes a readable copy and returns its `pathlib.Path`. For a directory destination, Gen
uses the asset name. The stored file may be compressed. Pull transfers
assets; see `version-control.md`. `get_assets(branch=None)` reads committed assets for the current or
requested branch; `get_working_assets()` overlays pending additions and replacements for the current
branch.

## Exports

```python
graph.export_fasta("design.fa", all_sequences=False)
graph.export_genbank("design.gb")
graph.export_gfa("design.gfa", node_max=None)
```

All return `None`. Graph-level exports cover the **entire sample**, not just that graph.
FASTA defaults to current named paths; `all_sequences=True` enumerates alternatives
with `"{graph_name}.{index}"` headers (1-based). Use it to inspect stacked edits or
libraries, mindful of the number of combinations. GenBank writes current paths with stored annotations
that project onto them. Features attached only through `import_annotations()` are excluded.
GFA exports graph structure and can include retired connections after edits.
For a single region as text, read `graph.region("name:0-100").sequence` instead of exporting.

| Goal | Use |
|---|---|
| order a synthesized construct or send to a collaborator | `export_fasta` (current paths) or `export_genbank` (with features) |
| list every library design | `export_fasta(all_sequences=True)` or `[str(s) for s in graph.all_sequences()]` |
| preserve the graph itself | `export_gfa` |
| one region as a string | `graph.region(...).sequence` |

## Mistakes to avoid

- Reading a FASTA with Biopython, slicing strings, and writing a new FASTA to "edit" it. Import
  it, `sample.copy()`, edit with `replace`/`insert`/`delete`, and export at the end.
- Exporting default FASTA after adding alternatives and concluding the edit is missing. Default
  FASTA shows current paths. Use `all_sequences=True`.
- Exporting a graph and expecting only that graph. The whole sample is written.
- Repeating an identical FASTA import into the same sample. Reuse the first `Sample`.
- Passing a `Sample` object to a file import or update. Those take sample names as strings.

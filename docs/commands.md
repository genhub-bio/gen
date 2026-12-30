# Install skill

Install the `gen-sequences` skill bundled with this version of Gen. The command
works offline from any directory.

```sh
gen install skill
gen install skill .claude/skills
```

Gen appends `gen-sequences` to the supplied skills directory. The default is
`.agents/skills` in the current directory. The command prints the absolute path
to the installed skill.

The installed `SKILL.md` names the Gen version that supplied it and asks the
agent to refresh that copy if `gen.__version__` differs. Gen keeps no registry
of installations. To customize a copy, replace the refresh line with an
instruction to leave the files alone. Explicitly reinstalling into the same
directory overwrites bundled files, including local edits, and leaves other
files in place.

The Python API returns the absolute path as a `pathlib.Path`.

```python
import gen

path = gen.install_skill()
path = gen.install_skill(".claude/skills")
```

# Defaults

This controls default choices for the `gen` command line

- collection
  - This controls the default collection for `gen` to work on, it is what is passed to the `--collection` (`-c`) argument.

# Apply

Apply operations to the current branch.

Operations for a given branch can be found via `gen operations -b branch_name`. To apply a commit
from a given branch, use `gen apply commit_id`. The changes will be applied to the current state of
the database and recorded as a new operation.

Import and update commands accept `--message` or `-m` to set the operation message used for the
commit and operation metadata. If omitted, the command uses its default operation summary.

```sh
gen import fasta reference.fa --sample reference -m "Import reference genome"
gen update vcf variants.vcf --sample sample1 --message "Apply sample variants"
```

With `--read-metadata`, VCF updates store fields from `##SAMPLE=<ID=sample1,Score=90.68>` header records
as sample metadata. The ID identifies the sample; other field names become metadata keys.
Metadata reading is off by default. Values are inferred as booleans (`true` or
`false`), signed 64-bit integers, finite floating-point numbers, or text.
A later update replaces an existing value for the same sample and key. Only samples
updated by the operation receive metadata; a fixed sample receives fields only from a
matching header ID.

# Library import

Each column of the headerless layout CSV lists alternative names from the parts FASTA.
Every path chooses one part per column.

```sh
gen import library cassette parts.fa layout.csv --sample designs --merge-ends
```

Use the same option when replacing a region in an existing sample. Sharing stays within the library.

```sh
gen update library --sample backbone --new-sample designs --region-name vector:106-539 --parts parts.fa --library layout.csv --merge-ends
```

By default, each part occupies a single block. With `--merge-ends`, the left column's
common suffix and the right column's common prefix are each routed through the first
alternative at that boundary. Original node IDs and all combinations are preserved.
Fixed columns and the two outer ends stay intact. If sharing leaves an alternative
with no middle, the import or update fails. Omit `--merge-ends` for that layout.

Each part gets one annotation covering its entire sequence, including any shared
blocks.

# Sample metadata import

```sh
gen import metadata metadata.tsv
gen import metadata metadata.tsv --message "Update sample metadata"
```

Import TSV files with the same `sample_name`, `key`, `value_type`, and `value`
columns and quoting as metadata exports. Supported types are `text`, `integer`,
`float`, and `boolean`; booleans use `true` or `false`. Samples must already exist.
Matching sample/key values are replaced; other metadata is preserved. Duplicate
sample/key rows use the last value. Invalid rows reject the entire import.
Changes are recorded in repository history. `import sample-metadata` is an alias.

# Sample metadata export

Export all sample metadata as TSV, or select a single sample:

```sh
gen export sample-metadata metadata.tsv
gen export sample-metadata metadata.tsv --sample sample1
gen export sample-metadata metadata.tsv --keys Score,Count
gen export sample-metadata metadata.json --json
gen export --ref HEAD sample-metadata metadata.tsv
```

The columns are `sample_name`, `key`, `value_type`, and `value`, with one row per
sample/key pair, sorted by sample name and key. `value_type` is `text`, `integer`,
`float`, or `boolean`, preserving the value types. Booleans export as `true` or
`false`. Tabs, newlines, and quotes in fields use CSV-style quoting with a tab delimiter.
`--keys` selects exact, case-sensitive keys from a comma-separated list and can
be combined with `--sample`. Omit it to export all keys. Unknown keys are ignored.
An empty selection produces only the header; an unknown sample is an error.
Sample metadata belongs to samples across collections, so this command does not
require a collection option. `--ref` uses the data at a given commit or branch.

With `--json`, the output is an array of sample objects with `name` and `metadata`
fields. Metadata maps keys to JSON strings, numbers, or booleans. The sample, key,
and history filters apply to JSON exports too. Samples without matching metadata
are omitted, and an empty selection produces `[]`. TSV remains the default.

```json
[
  {"name": "sample1", "metadata": {"Score": 90.68, "Enabled": true}}
]
```

# Branches

Creating a new branch can be accomplished via `gen branch --create branch_name`.
Deleting a branch can be accomplished via `gen branch --delete branch_name`.
To list all available branches, `gen branch --list`. The current branch will be marked with a `>` before it.
To checkout a branch, `gen branch --checkout branch_name`. This will migrate the database to the last change
applied in a given branch.
To merge a branch, `gen branch --merge branch_name`, will merge a given branch into the current branch. If there
is no common point between the two branches, this will return an error.

# Reset

This will revert a branch to a given commit ID and detach operations made after this commit ID. This should be
done when work after a given point is no longer desired and you wish to start at a fresh point in the branch.

To reset the database to a given commit, run the command `gen reset commit_id`.

# Squash

This command collapses all commits back to the specified reference into a single
one, similar to the git squash command.  For instance, `gen squash
c1cd7e66273969b53c9e230792b949f6b155bcf5` squashes all the commits from the
specified ref up to the current one.

Alternatively, `gen squash 'HEAD~100' -m 'Batch VCF updates'` replaces the
last 100 commits on the active branch with one commit and compacts the graph
database.

Squashing preserves the current graph, operation records, and asset references.
The replaced commits cease to be checkout points on the active branch. Other
branches and tags can keep those commits and their chunks reachable. If the
branch was already pushed, coordinate the history rewrite before force-pushing it.

For repeated batches, use `gen squash 'HEAD~100' --no-gc` to defer compaction.
Garbage collection copies the chunks still reachable from the retained history,
so running it less often avoids repeatedly rewriting the growing database.
Omit `--no-gc` on a later batch or run
`doltlite .gen/default.db 'SELECT dolt_gc();'` separately to reclaim unused space.

# Operations

Operations are changes that have been made to the database. Commands such as `import` and `update` create a new operation.
To see all operations, `gen operations` will list operations. The operation the database currently is on
will be prefixed with a `>`.

# Cache

Remote annotation indexes and unindexed remote annotation files are cached under
`.gen/cache`. Indexed annotation files are read remotely by range instead of
being downloaded in full when the server supports range requests. Otherwise,
the file is streamed into the cache and reused locally. Run `gen cache-clear` to
remove the cache. Local repository files and `.gen/assets` are not affected.

# Annotation file import

```sh
gen add-annotation-file genes.gff3 --collection genome
gen add-annotation-file genes.bed --collection genome --sample edited-sample
```

The file's source sample and collection define its coordinates. `--sample` defaults to the
collection's reference sample; multiple reference samples require an explicit choice.
`--collection` defaults to the configured collection, or the sole existing collection.
Viewing a descendant keeps using the source sample's current paths. The source association
is recorded in repository history along with the annotation assets.

Adding a local GFF3 or BED file with `gen add-annotation-file` sorts it, builds its CSI coordinate
index as the source is compressed, and records the attribute index used by viewer search. CSI
supports large contigs beyond the TBI coordinate limit. The command reports sorting, compression,
and attribute-index building while it works.

# TUI annotation search

In the full-screen graph viewer, press `g` and type part of an annotation name. Search includes
file-based annotations that are active in the collection explorer. GFF3 files are searchable by
`Name`, `name`, `gene`, `gene_name`, and `db_xref`; BED files are searchable by their name field.
Matching ignores case and finds the typed text anywhere in those values. Use the arrow keys and Enter
to select a result. Suggestions wait briefly after typing stops. Press Enter to center and highlight
the selected region at the current zoom level. Zoom in with `+` to read its bases; the view stays on
the middle of the region. Closing and reopening search retains the query, results, and selected
result; editing or clearing the query updates the suggestions. Append a range such as
`gene-a0001:3-5` to search within a file annotation's relative coordinates.

# FASTA import

Use `gen import fasta <path-or-uri>` to import a FASTA. BGZF-compressed inputs
with FAI and GZI indexes are the most efficient for both local files and remote
URLs. Pass the index locations explicitly with `--fai <path-or-uri>` and
`--gzi <path-or-uri>`.

# VCF update

`gen update vcf` applies the variants in a VCF file to sample graphs and records the update as an operation. It uses
genotypes from the VCF, or a genotype provided with `--genotype`; use `--sample` when assigning calls from a VCF without
sample columns. Use `--reference` or `--parent-samples` to choose the sample or samples that provide the reference
coordinates for new samples.

By default, variant positions are interpreted in the parent sample's reference
coordinates. Use `--inplace` to interpret them against the sample's existing
graph instead.

For a newly created sample, `--create-homozygous-paths` also records a sample
path when its calls are homozygous and unambiguous. The update returns an error
if a path cannot be inferred, including ambiguous calls, conflicting variants,
or unsupported parent paths. Without the flag, the graph
is updated while the stored path remains inherited. Use the VCF header's sample
name with `gen export fasta --sample`.

# FASTA export

`gen export fasta <path> --sample <sample>` exports the sample's current path
sequence for each block group. Exports with a revision selection use the current
path at that revision.

# View diff

Compare one sequence graph between two samples with:

```sh
gen view <graph> --query <query> --base <base>
```

`--query` and `--base` are sample names, looked up in the collection given by
`--collection` (or the current one). The base establishes the reference for the comparison. For
example, `gen view m123 --query foo --base unknown` shows how the sample `foo` differs from the
sample `unknown`. The viewers print this legend in their help lines. Yellow (modified) only
appears when comparing operations with `gen view-diff`, never between two samples. A sequence present only in the query is shown as an addition in
green, while a sequence present only in the base is shown as a removal in red.
Add `--full` to open the comparison in the full-screen viewer.

To export a sample comparison as GFA, use the same endpoint names:

```sh
gen diff --query <query> --base <base> --gfa <output.gfa>
```

The older `--sample1` and `--sample2` names remain aliases for compatibility.

## PNG export

Write a plot to an image file instead of opening the viewer, for scripts, CI and
documents:

```sh
gen view <graph> --sample <sample> --png plot.png
gen view <graph> --query <query> --base <base> --png diff.png
```

The plot is drawn without a terminal, including annotations, then trimmed of
blank rows and columns, leaving a one-cell margin. `--png-columns` (default 600)
and `--png-rows` (default 300) set the canvas size in terminal cells before
trimming, so a larger value shows more of the graph. The default canvas is large enough to
capture most graphs whole. A cell is 10 by 22 logical pixels. `--png-scale` (default 2, up to
8) draws each logical pixel as a square that many image pixels on a side, so the default writes
cells of 20 by 44 image pixels, which stays sharp when a document or screen shows the image at
its logical size. The PNG
is labeled with a density of 96 dpi times the scale, so viewers that honor it show the logical
size: scale 1 is 96 dpi, 2 is 192 dpi, 3 is 288 dpi (close to a 300 dpi print) and 4 is 384 dpi.

## Revision diff

Compare two commits or branches with:

```sh
gen view-diff <source> [target]
gen view-diff <source>..<target>
gen view-diff <source>...<target>
```

The two-ref and `source..target` forms compare the endpoint states. The
`source...target` form compares the source/target merge base with the target,
showing only changes introduced on the target side since the histories
diverged. A single source ref without a range compares it with `HEAD`.

# Patches

Like git, patches are the mechanism for bundling together pieces of work for distribution. Patches can be created via
the `patch-create` command and applied via `patch-apply`. Patch archives are versioned, bundle any tracked asset data
needed to replay the selected operations offline, and can be created from a non-checked-out branch with
`patch-create --branch <branch-name> HEAD` to export the commits reachable from that branch head but not from the
current head.

# Checkout

Checkouts allow a user to migrate the database to different states. To move the database to a given commit, use
`gen checkout -b branch_name commit_id`. If no branch name is specified, the current branch will be used.
The `commit_id` corresponds to a commit listed by `gen operations`.

# Clone

Clone a GenHub repository with `gen clone <repository-url>`. Gen creates a
directory named after the repository, downloads its files and history, and
records the canonical GenHub URL as the `origin` remote.
An existing destination directory must be empty. If cloning fails, an existing
empty directory is preserved; a directory created by the clone is removed.

# Push

Push committed changes from one branch with:

```sh
gen push [--remote <name>] [--branch <name>] [--force]
```

The remote is selected from `--remote`, the branch's tracked remote, or the
repository default, in that order. A missing remote branch is created and
tracked. Non-fast-forward updates are rejected unless `--force` is supplied.
Uncommitted working-tree changes are not transferred.

Push uploads the committed files referenced by the selected branch.

# Fetch

Fetch a remote branch with:

```sh
gen fetch [--remote <name>] [--branch <name>]
```

The remote is selected from `--remote`, the branch's tracked remote, the
repository default, or the only configured remote, in that order. The branch
defaults to the current branch. Fetch downloads the branch history and files
without changing your current branch or working files. Use `gen pull` to apply
remote changes to a local branch.

# Pull

Pull one branch with:

```sh
gen pull [--remote <name>] [--branch <name>]
```

Pull applies remote changes to the selected local branch. It fast-forwards
when possible and merges divergent history when updating the current branch. A
missing local branch is created and associated with the selected remote.
Pulling the current branch updates its files and rejects uncommitted changes;
pulling a non-current branch leaves the current checkout unchanged and requires
a fast-forward.
Pull uses the only configured remote when no explicit, tracked, or default
remote selects one.
Pull requires an existing repository and remote; use `gen clone` to initialize a
workspace from a remote repository.

# Remote authentication

Gen reuses credentials created by `gen remote login [<remote-name>]` and
refreshes expired login tokens when possible. For noninteractive use, set
`GENHUB_API_KEY`; it is sent as an `x-api-key` header. Public repositories can
be cloned and pulled anonymously.

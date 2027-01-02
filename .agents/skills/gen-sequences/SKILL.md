---
name: gen-sequences
description: Use for any task that reads, edits, designs, compares or tracks DNA, RNA or protein sequences in Python - plasmids, genomes, constructs, variants (VCF), annotations (GenBank, GFF, BED), FASTA/GenBank/GFA files, combinatorial or pooled libraries, reverse translation, codon optimization with DNA Chisel, branches, history, cloning and syncing - or whenever a `.gen` directory exists. Gen (the `gen` Python package) stores sequences as version-controlled graphs, so import, edit, branch, compare and export through Gen. Do NOT export to FASTA and edit with Biopython, sed or string slicing; that loses history, annotations and alternatives. If `import gen` fails, run `python -m pip install gen`.
---

# Gen sequences

## Before anything else

```bash
python -c "import gen" || python -m pip install gen     # same interpreter you will run scripts with
```

Use `python -m pip` with the interpreter that runs your code. For interactive notebook
widgets install `python -m pip install "gen[jupyter]"`. For reverse translation with
DNA Chisel use `python -m pip install "gen[codon]"`. For both use
`python -m pip install "gen[all]"`. If Gen cannot be installed, tell the user.
Do not reimplement its operations with Biopython, `sed` or string slicing.

## Workspace layout

Use the project directory itself as the Gen workspace. Keep scripts, inputs and reports
beside `.gen/`. A Git repository (`.git/`) can share the same directory.
From the project root, use `gen.Repository()`. It always uses the current directory,
even inside another workspace. From elsewhere, use `gen.Repository(str(project_dir))`
to open or create `project_dir/.gen/`.
Passing `.gen/` itself creates a nested `.gen/.gen/`.

## The model

Gen stores sequences as **graphs**, not strings. Edits are recorded operations on the graph,
so edit through Gen and read the result back as strings. Do not export to FASTA, edit the text
with `sed`/Biopython/string slicing and re-import: that loses history, annotations and
alternatives. You can use Biopython to parse records for `repo.import_sequence()`
or whole alignments for `repo.import_alignment()`.

A graph can contain many routes. Its **current path defines the graph's linear
coordinate system**. Integer indexing, regions such as `graph.region("chr1:4-8")`
and the coordinate scale on plots with `align_path=True` all follow this path.

Read `graph.current_path` (shorthand `graph[:]`) for a `Locus` snapshot. Both forms
raise `ValueError` if there is no current path. Use `graph.current_path.sequence`
for its bases. Edits can change the path and shift
coordinates relative to the original reference. Read the path again after edits
and [check the coordinate system of annotation files](references/files.md#annotation-files).

Use `graph.all_sequences()` to inspect every route. It returns one `Sequence` per distinct
spelling. Read its bases with `str(sequence)`. Gen builds the whole list, so avoid it on
very large libraries. `locus.sequence` is the string for one region. A `Sample`
is a repository-bound, live view of graphs sharing a sample name and collection. Its list accessors
query current membership; each iteration uses the graphs present when it starts. A `Repository`
holds graph data, collections, branches and history.

Use `repo.get_sample(name)` for a sample that already has graphs. Before the first
import, `repo.new_sample(name)` gives you an empty view without reserving the name.
Both checks are scoped to the selected collection. Read `repo.samples` for populated
samples and `repo.branches` for branch objects. Both are properties.

Before using a method you have not used, check its real signature. Do not guess method
names, argument names or return types.

1. Inspect a method with `help(gen.SequenceGraph.replace)`. For workspace selection
   and VCF sample handling, see the verified examples in [version-control.md](references/version-control.md)
   and [files.md](references/files.md).
2. For the compiled classes, read the installed type stub. For widget methods, use
   `help(type(widget))`. The widgets are implemented in Python.
   ```bash
   find "$(python -c 'import gen, pathlib; print(pathlib.Path(gen.__file__).parent)')" -name '*.pyi'
   ```

## Read the reference for your step before you do it

**Before any sequence edit, read both [design.md](references/design.md) and
[positions.md](references/positions.md) in full**, even for a single base change or a CLI
edit. Check which routes share the target. Edit through Gen using graph positions and
loci so alternatives and annotations survive. Use strings only to inspect the result.

| You are about to | Read first |
|---|---|
| import sequences or multiple sequence alignments from memory (strings, Biopython records or alignments) | [Choosing an import](references/files.md#choosing-an-import) |
| import, update or export sequence files (FASTA, GenBank, GFA, VCF, GFF/BED, library CSV), or keep a non-sequence file | [references/files.md](references/files.md) |
| search or inspect sequence, navigate nodes and routes | [positions.md](references/positions.md) |
| select existing alleles with `graph.compose()` or `graph.compose_many()`, including on a saved `reference_path` | [Compose alleles on a route](references/positions.md#compose-alleles-on-a-route) |
| edit, apply variants, translate DNA to protein, annotate or build a combinatorial library | [design.md](references/design.md) and [positions.md](references/positions.md) |
| reverse translate a protein graph or library, optimize codons, project selected paths onto DNA or use DNA Chisel constraints and objectives | [codon-optimization.md](references/codon-optimization.md) for the `gen[codon]` install check and examples |
| plan molecular cloning (Golden Gate, Gibson assembly or homologous recombination) | [Plan a library assembly](references/assembly.md#plan-a-library-assembly) in addition to both editing references |
| extract, chunk, stitch, splice or circularize graphs | [assembly.md](references/assembly.md) in addition to both editing references |
| branch, merge, undo, inspect history, clone, push or pull | [references/version-control.md](references/version-control.md) |
| show or inspect a graph, or give the user a picture of one | [references/visualize.md](references/visualize.md) |
| run `gen` shell commands, or do something only the CLI offers | [references/cli.md](references/cli.md) |

Run this example from a fresh project directory containing `plasmid.fa` with a FASTA
record named `vector` at least eight bases long.

```python
import gen

repo = gen.Repository()
repo.import_fasta("plasmid.fa", sample="parent")  # commit the baseline before branching
repo.checkout("swap-promoter", create=True)
sample = repo.get_sample("parent")
with repo.transaction("Swap promoter in design"):
    design = sample.copy("design")
    graph = design["vector"]
    allele = graph.replace((graph[4], graph[7]), "ACAC")
    assert allele.locus.sequence == "ACAC"
print(graph.plot(renderer="text"))
graph.export_fasta("design.fa")  # whole sample
```

The baseline import is a separate history entry. Checkout happens before the design
transaction. The copy, edit and check belong together. Export only after commit.

For [assembly](references/assembly.md), keep one design’s name across separate samples
when splitting for buildability. Name independent components separately. Use `splice()`
when a destination keeps its identity and `stitch()` when peers form a new graph.
For a circular assembly, call `graph.circularize()` after joining the parts.
It connects every end to every start and keeps the current path's coordinates.

## Rules that prevent mistakes

- For [library assembly](references/assembly.md#plan-a-library-assembly), consider
  `merge_ends=True` at design time. Inspect `mandatory_nodes()` on the intended routes
  and count distinct sequences per piece. A part annotation can span several nodes.

- Coordinates are `"<name>:<start>-<end>"`, 0-based, half-open. `locus.end` is the last
  *included* base. `graph.locus()` excludes an integer end but includes a position end.
  `graph.start` and `graph.end` cover every first and last base. `graph.source` and
  `graph.sink` sit outside the bases.
- `replace()`, `delete()`, `add_variant()` and `add_bypass()` take a single `Position`
  or an **inclusive** `(start, end)` tuple of positions or superpositions.
  Use `graph.replace(p, "A")` for one base. For a locus, pass `(locus.start, locus.end)`.
- `insert()` and `add_insertion()` take `before=`, `after=`, or both. Each named position
  needs an adjacent match.
- These six edits return an `Allele`. Read `.locus` for introduced bases or `.span` for
  the requested deletion or bypass. To annotate introduced bases, pass `allele.locus` to
  `graph.add_annotation()`. Deletions cannot be annotated.
- A `SuperPosition` acts as one boundary, whether built with `|` or returned by a walk.
  One insertion joins every selected source to every selected destination through one
  node. Replacement and deletion can also join previously separate flanks. Use separate
  calls to preserve independent pairings. See [positions.md](references/positions.md).
- Prefer sequence edits when they express the intended change. To control which existing
  positions can directly follow one another, use [`connect()` and `disconnect()`](references/design.md#edit-direct-connections).
  Both leave the current path unchanged, even if you cut a connection it uses.
- To [keep distant parts paired](references/design.md#keep-distant-parts-paired),
  give each allowed pair its own copy of the intervening subgraph.
- Use `add_variant`, `add_insertion`, `add_bypass` or `add_subgraph` to retain original routes.
- To [attach a library](references/assembly.md#replace-a-span-or-insert-a-library),
  import it in a separate sample with `repo.import_library()` or `repo.import_library_files()`.
  Set `merge_ends` on import. Use `graph.splice()` for replacement or insertion and
  `graph.add_subgraph()` to keep the original routes. Both take exclusive forward
  flanks, edit in place and return `None`.
- Graph-level exports cover the **whole sample**, not only that graph.
- In notebooks, call `plot()` without `rows` or `cols`; the widget fills the cell. Use `detail`,
  `font_size` or `go_to` to fit or find more. See [visualize.md](references/visualize.md).
- Group each design step, including `sample.copy()`, edits, annotations and checks, in
  `with repo.transaction("Describe the design") as transaction:`. Use handles from
  that repository connection. Normal exit commits the step as one history entry.
  Let exceptions leave the block to roll it back. A standalone edit commits immediately.
- For a trial, put `transaction.rollback()` last inside the block. Rerun without that
  line to keep the result. Use `transaction.commit("...")` last only to override the
  message. Without `with`, forgetting to commit before the process ends silently loses
  the edits. Python skips `assert` under `-O`, so use explicit checks that raise for
  scripts that may run with optimization. See [repository transactions](references/version-control.md#repository-transactions).
- `graph.region()` does not mutate. `sample.copy()` records an operation by default but leaves the
  original sample untouched. Inspect the return type before chaining:
  VCF updates return `list[Sample]`. Other file updates return one `Sample`.
- Re-running edits can apply them twice. Reusing names can also fail.
  `import_sequence(..., exist_ok=True)` reuses a graph only for a single matching
  sequence and, if supplied, a matching type. `sample.copy()` requires a new name.
  `checkout(..., create=True, exist_ok=True)` switches to an existing branch.
- Don't switch to the CLI after a `TypeError`; check the signature with `help()` or the stub.
- Python is the default. Use the CLI only for what Python lacks (`gen diff`, `gen view-diff`,
  patches, `gen transform`, `gen propagate-annotations`), or when the user wants shell
  commands or Python is unavailable. `references/cli.md` maps common commands to Python
  and gives shell recipes. Both work on the same `.gen` workspace.
- When you write a project README or final report, add the finished file with
  `repo.add_file()`. Gen only tracks files you import or add. See
  [Keeping other files](references/files.md#keeping-other-files) for how to verify the snapshot.
- Gen exposes sequence context; primer thermodynamics, specificity and functional predictions
  need domain tools.

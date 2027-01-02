# gen Python API

`gen` is the Python package for Gen, a version control system for genetic sequences. It stores
genomes, plasmids, constructs and libraries as sequence graphs, so one repository can hold a
reference together with its variants, edits and design alternatives, along with their history.

In a new workspace, import a plasmid and replace a single forward match. The
{meth}`gen.Repository.transaction` records the replacement and its annotation together.

```python
import gen

repo = gen.Repository("my-project")
plasmid = repo.import_sequence("ATGCGTACGTTAGC", name="demo", circular=True)
[hit] = plasmid.search("CGTACG", sequence_kind="ssdna")
with repo.transaction("Replace and label the site"):
    change = plasmid.replace((hit.start, hit.end), "CGTTCG")
    plasmid.add_annotation(change.locus, "replacement")
print(plasmid.current_path.sequence)  # ATGCGTTCGTTAGC
```

To keep the original sequence as an alternative, use
{meth}`gen.SequenceGraph.add_variant` in place of `replace`. The current path then
stays unchanged. Use {meth}`gen.SequenceGraph.all_sequences` to see both sequences.

Install Gen with `pip install gen`. Use `pip install "gen[jupyter]"` for interactive
notebook widgets, `pip install "gen[codon]"` for reverse translation with
[DNA Chisel](https://edinburgh-genome-foundry.github.io/DnaChisel/),
or `pip install "gen[all]"` for both.

For protein libraries, use {meth}`gen.SequenceGraph.compose_many` to select
allele combinations and {meth}`gen.SequenceGraph.reverse_translate_with_paths`
to obtain the DNA graph and one DNA locus per selection. The
[yeast library example](https://github.com/genhub-bio/gen/blob/main/gen-python/API.md#reverse-translate-a-protein-library-for-yeast)
shows both graphs and explains how DNA Chisel applies constraints and objectives.

Tutorials and worked examples for the Python package and the `gen` command line are at
[genhub.bio/docs](https://www.genhub.bio/docs), and runnable notebooks are in
[`gen-python/examples`](https://github.com/genhub-bio/gen/tree/main/gen-python/examples).

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```

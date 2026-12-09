# gen Python API

`gen` is the Python package for Gen, a version control system for genetic sequences. It stores
genomes, plasmids, constructs and libraries as sequence graphs, so one repository can hold a
reference together with its variants, edits and design alternatives, along with their history.

```python
import gen

repo = gen.Repository("my-project")
plasmid = repo.import_sequence("ATGCGTACGTTAGC", name="demo", circular=True)
hit = plasmid.search("CGTACG")[0]
plasmid.replace(hit, "CGTTCG", message="Remove a restriction site")
print(plasmid.all_sequences())
```

Install it with `pip install gen`, or `pip install "gen[jupyter]"` for the interactive notebook
widget.

Tutorials and worked examples for the Python package and the `gen` command line are at
[genhub.bio/docs](https://www.genhub.bio/docs), and runnable notebooks are in
[`gen-python/examples`](https://github.com/genhub-bio/gen/tree/main/gen-python/examples).

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```

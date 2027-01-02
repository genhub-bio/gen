# Reverse translation and codon optimization

Only reverse translation and the specification helpers need DNA Chisel.
`import gen` alone does not check for it. Run `python -c "import gen.codon_optimization"`
in the interpreter you will use. If Gen reports that DNA Chisel is missing,
run `python -m pip install "gen[codon]"` and repeat the import.
If pip warns that Gen does not provide the extra, check the installed
version and package metadata. For an editable install from a checkout
that declares `codon`, refresh it from the repository root with
`python -m pip install -e ".[codon]"`.

```text
protein.compose_many(combinations, *, reference_path=None)
protein.reverse_translate(*, constraints=None, objectives=None, codon_table=1, output_collection=None, name=None, seed=None)
protein.reverse_translate_with_paths(paths, *, constraints=None, objectives=None, codon_table=1, output_collection=None, name=None, seed=None)
```

Use `dna = protein.reverse_translate()` for a DNA graph. When the user needs
the DNA sequence for each selected protein variant, pass those paths to
`protein.reverse_translate_with_paths(protein_paths)`. It optimizes the graph once and returns
a tuple of the DNA graph and a list of DNA `Locus` objects in input order.
Both methods store a new graph in the source sample’s collection by default. Choose a
distinct `name=` if creating more than one result from the same graph.

## Reverse translate a protein library for yeast

This toy library has three choices at residue 6 and two at residue 9,
including the original residues. Keep the `Allele` objects from
`add_variant()` and compose all six combinations so every path gets
checked. A6V and A6T are alternatives at the same position.

Pass required synthesis checks in `constraints`. Here each path must
avoid XbaI sites, have 30–70% GC overall and contain no run of six or
more identical bases. These limits illustrate the API. Use the user's
requirements for actual limits. Pass preferences in `objectives`.
`CodonOptimize(species="s_cerevisiae")` favors common synonymous codons
in *Saccharomyces cerevisiae* while respecting the constraints.

```python
import gen
from gen.codon_optimization import AvoidPattern, CodonOptimize, EnforceGCContent

repo = gen.Repository("library-example")
with repo.transaction("Reverse translate a toy protein library for yeast"):
    protein = repo.import_sequence("MSRKKAGWP", name="library", sequence_type="AA")
    reference = protein[:]
    a6v = protein.add_variant(reference[5], "V")
    a6t = protein.add_variant(reference[5], "T")
    p9s = protein.add_variant(reference[8], "S")
    selections = {
        "A6V/P9S": [a6v, p9s],
        "A6T/P9S": [a6t, p9s],
        "A6V": [a6v],
        "A6T": [a6t],
        "P9S": [p9s],
        "reference": [],
    }
    protein_paths = protein.compose_many(list(selections.values()), reference_path=reference)
    dna, dna_paths = protein.reverse_translate_with_paths(
        protein_paths,
        constraints=[
            AvoidPattern("XbaI_site"),
            EnforceGCContent(mini=0.30, maxi=0.70),
            AvoidPattern("6xA"),
            AvoidPattern("6xC"),
        ],
        objectives=[CodonOptimize(species="s_cerevisiae")],
        seed=42,
    )
    by_label = dict(zip(selections, dna_paths, strict=True))
    assert by_label["reference"] == dna[:]
    assert len({path.sequence for path in dna_paths}) == 6

print(protein.plot(renderer="text", detail="full"))
print(dna.plot(renderer="text", detail="full"))

for label, source in zip(selections, protein_paths, strict=True):
    print(label, source.sequence, by_label[label].sequence)
```

**Protein** with three choices at residue 6 and two at residue 9 (plot excerpt)

```text
         ╭─t─╮
         │   │    ╭─s──╢
         ├─v─┤    │
         │   │    │
╟──msrkk─┴─a─┴─gw─┴─p──╢
```

**DNA** with the same two forks and one codon per alternative (plot excerpt)

```text
                   ╭─act─╮
                   │     │
                   ├─gtt─┤
                   │     │
╟──atgtctaggaaaaag─┴─gct─┴─ggttgg─┬─cca──╢
                                  │
                                  ╰─tct──╢
```

The S branch appears above the reference in the protein plot and its
TCT codon appears below in the DNA plot. Use the labels to match paths.

With no location, `AvoidPattern` checks both strands by default. The
two homopolymer patterns therefore cover T and G runs too. The
`_site` suffix selects an enzyme pattern for Gen's extra graph-wide
check. GC and homopolymer checks cover all six combinations here
because we supplied them all.

## Override a custom codon preference with a constraint

Keep each point mutation as an `Allele` so it can appear alone and in
combination. Both alternatives have two synonymous codons. The example
prefers `TTT` for F, but that would create the forbidden `ATGTTT` across
the first junction. The hard constraint forces `TTC` instead. For N the
objective can choose its preferred `AAC`.

```python
import gen
from gen.codon_optimization import AvoidPattern, CodonOptimize

repo = gen.Repository("example")
with repo.transaction("Reverse translate selected protein variants"):
    protein = repo.import_sequence("MKKW", name="toy", sequence_type="AA")
    reference = protein[:]
    k2f = protein.add_variant(reference[1], "F")
    k3n = protein.add_variant(reference[2], "N")
    # Solve both new codons together before checking the single variants.
    selections = {"both": [k2f, k3n], "K2F": [k2f], "K3N": [k3n], "original": []}
    protein_paths = protein.compose_many(list(selections.values()))

    usage = {
        "M": {"ATG": 1.0},
        "K": {"AAA": 0.1, "AAG": 0.9},
        "F": {"TTT": 0.8, "TTC": 0.2},
        "N": {"AAT": 0.3, "AAC": 0.7},
        "W": {"TGG": 1.0},
    }
    dna, dna_paths = protein.reverse_translate_with_paths(
        protein_paths,
        constraints=[AvoidPattern("ATGTTT", strand=1)],
        objectives=[CodonOptimize(codon_usage_table=usage)],
        seed=42,
    )
    assert len(dna_paths) == len(selections)
    assert dna_paths[0][3:6].sequence == "TTC"

for label, source, result in zip(selections, protein_paths, dna_paths, strict=True):
    print(label, source.sequence, result.sequence)
```

```text
both MFNW ATGTTCAACTGG
K2F MFKW ATGTTCAAGTGG
K3N MKNW ATGAAGAACTGG
original MKKW ATGAAGAAGTGG
```

Read `dna_paths[0].sequence` for one string or use
`[path.sequence for path in dna_paths]` for all selected strings. Both
`protein_paths` and `dna_paths` contain loci. Each residue maps to three
bases, so `dna_paths[1][3:6]` is the codon for the second residue of K2F.

By default, `protein.compose_many()` starts each selection on the current path.
Pass `reference_path=reference` to [compose on another complete route](positions.md#compose-alleles-on-a-route),
including when the graph has no current path. An empty selection returns that
starting route. If you already have live forward protein loci, including slices
or repeated paths, pass them directly to `reverse_translate_with_paths()`.
Each locus must be nonempty and belong to this graph. The selected paths
stay in memory. Gen saves the DNA graph with all live variants and one
reference path. Enumerating `dna.all_sequences()` can include additional
combinations and collapses identical strings, losing the label mapping.

## Choose a host by taxid

`CodonOptimize(species=...)` accepts a numeric NCBI taxonomy ID as well
as a bundled table name. For example, `CodonOptimize(species=4922)` uses
the [Kazusa *Pichia pastoris* table](https://www.kazusa.or.jp/codon/cgi-bin/showcodon.cgi?species=4922).
Numeric IDs trigger a Kazusa lookup through `python_codon_tables` and
require network access on the first lookup. Verify that Kazusa has a
table for the intended host. For offline use or a strain-specific table,
pass `CodonOptimize(codon_usage_table=usage)` as in the example above.
Keep `codon_table` for the genetic code used to translate DNA.

## Reuse synthesis constraints

Pass `constraints=synthesis_constraints()` to either reverse translation
method. Adjust these example limits to the synthesis provider's requirements.
The GC window must fit the shortest complete DNA route. For the 27-base
yeast example above, use `synthesis_constraints(window=20)`.

```python
from gen.codon_optimization import AvoidPattern, EnforceGCContent, UniquifyAllKmers

def synthesis_constraints(window=50):
    return [
        EnforceGCContent(mini=0.30, maxi=0.65),
        EnforceGCContent(mini=0.25, maxi=0.75, window=window),
        AvoidPattern("6xA"),
        AvoidPattern("6xC"),
        UniquifyAllKmers(k=20),
    ]
```

The two patterns cap runs of any base at five because both strands are
checked. `UniquifyAllKmers` checks for repeated 20-mers within each route,
including reverse complements. Shared sequence across variants is fine.
Pass every intended combination to `reverse_translate_with_paths()` to
check all of them. Add enzyme sites only when the assembly requires it.

## Reproduce a run or vary the starting codons

DNA Chisel randomizes the starting codons for each backing node and can
also use random search during optimization. Both methods accept `seed`
as an integer from 0 to 4,294,967,295. Reuse it with the same inputs and
dependency versions to replay a run. Omit it or pass `seed=None` for a
fresh attempt. Different starts can still converge to the same result.

Gen uses `EnforceTranslation` on each nonempty route and `AvoidChanges`
to keep previously assigned codons fixed. Gen makes one attempt per call.
It restores NumPy's global random state on exit, including when optimization
fails. Avoid concurrent draws from that global generator during the call.

## Choose and check specifications

Both methods accept the same keyword options. Use `name` and
`output_collection` to choose where to save the graph. Use `codon_table`
for the NCBI genetic code (default 1). Set `species` on `CodonOptimize`
to choose a usage table. The custom table in the second example
specifies preferences among synonymous codons. Provide frequencies that
sum to one for each residue and include every residue used by the graph.

Import native DNA Chisel specifications from `gen.codon_optimization`.
Gen preserves translation automatically and resolves constraints before
optimizing objectives. For example, use `EnforceGCContent(mini=0.30, maxi=0.70)`
as a hard bound and `EnforceGCContent(target=0.50)` as a soft objective.
Add `window=` in bases for a sliding check that fits every route.
Check the installed specification's help for supported parameters and roles.

| Task | Specifications |
|---|---|
| Express codon preferences | `CodonOptimize`, `MaximizeCAI`, `MatchTargetCodonUsage`, `HarmonizeRCA` |
| Restrict choices or length | `EnforceChoice`, `AvoidRareCodons`, `SequenceLengthBounds` |
| Check motifs, repeats and composition | `AvoidPattern`, `UniquifyAllKmers`, `EnforceGCContent`, `EnforceTerminalGCContent` |

Gen optimizes the current path first. If there is no live current path,
Gen prefers chromosome-zero edges, then fewer edges. It processes supplied
loci in order, optimizing all new codons on each route together. Earlier
assignments stay fixed. Order can affect the result, and Gen does not
backtrack. Each distinct combination must pass the hard constraints, even
when every codon is already fixed. Identical routes reuse a successful check.

Gen then checks complete routes for any remaining live residues and deletion
bypasses. A bypass can change length or create a junction without adding
residues. Passing an empty list uses the same representative routes as
`reverse_translate()`.

Gen treats a partial locus as a truncation. It retains selected alternatives,
fills in compatible reference flanks where possible, and clips the DNA only
when returning the locus. Specification locations use DNA coordinates on
the complete route. When the same locus could also describe a complete
route via a terminal deletion, Gen checks that complete route.

Only whole-sequence `AvoidPattern` constraints with `EnzymeSitePattern`
(such as `AvoidPattern("FokI_site")`) get an additional graph-wide check,
including junctions on unselected combinations. Plain DNA motifs, repeated
k-mers, homopolymers, local enzyme restrictions and other hard constraints
apply to the reference, supplied routes and generated representatives.
Objectives guide optimization and receive no graph-wide check.

A failed check leaves no derived graph. For `NoSolutionError`, inspect the
reported path, constraint and location. A `ValueError` can indicate an
unsupported residue, invalid path or graph-wide check failure. Report the
failing condition and keep the user's requirements intact.

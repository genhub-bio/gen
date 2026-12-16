# Codon optimization and protein backtranslation

Install the optional dependency in the active interpreter with
`python -m pip install "gen[protein]"`. Use a protein `SequenceGraph`, such as
the result of `translate_annotation()`. Pass native DNA Chisel specifications
to `reverse_translate` and unpack the derived DNA graph and its validation report.

```python
from gen.codon_optimization import AvoidPattern, EnforceGCContent

dna, checks = protein.reverse_translate(
    constraints=[
        AvoidPattern("BsaI_site"),
        EnforceGCContent(mini=3 / 9, maxi=6 / 9, window=9),
    ],
    name="backtranslated",
)
```

BsaI avoidance checks both strands across the graph, including junctions.
The local GC constraint checks the reference and representative variant routes,
including deletion routes. Read `checks["graph_wide"]`,
`checks["representative_paths"]`, and `checks["representative_path_count"]`
to confirm coverage. The reference is optimized first, and shared residues
keep their codons on variants. Specification locations are in DNA bases on
each path. A failed check aborts the derivation before the DNA graph is saved.

For custom usage, pass `CodonOptimize(codon_usage_table=...)` in `objectives`.
Use `kazusa=table_text` to apply a Kazusa usage objective and restrict choices
to codons listed with positive frequency.

## Choosing specifications

Put requirements in `constraints` and preferences in `objectives`. A specification
can support one or both roles. Check its installed docstring before choosing
a role or setting parameters. Gen already restricts each residue to synonymous
codons. Some general DNA Chisel specifications are redundant here or require
extra packages or external programs.

Import these names from `gen.codon_optimization`.

| Goal | Specifications |
|---|---|
| Choose codons by usage | `CodonOptimize` selects a strategy. `MaximizeCAI` favors frequent codons, `MatchTargetCodonUsage` fits a distribution, and `HarmonizeRCA` compares relative usage with a source. `AvoidRareCodons` sets a frequency cutoff. |
| Control motifs and repeats | `AvoidPattern`, `EnforcePatternOccurence`, `UniquifyAllKmers` |
| Control composition or melting temperature | `EnforceGCContent`, `EnforceTerminalGCContent`, `EnforceMeltingTemperature` |
| Restrict sequence choices or changes relative to the starting DNA | `EnforceChoice`, `EnforceSequence`, `AvoidChanges`, `EnforceChanges` |
| Check translation, stops or length | `EnforceTranslation`, `AvoidStopCodons`, `SequenceLengthBounds` |
| Check similarity | `AvoidMatches`, `AvoidBlastMatches` |
| Check structure, primers or region compatibility | `AvoidHairpins`, `AvoidHeterodimerization`, `AllowPrimer`, `EnforceRegionsCompatibility` |

For patterns, start with a string or use `DnaNotationPattern`, `EnzymeSitePattern`,
`HomopolymerPattern` or `RepeatedKmerPattern`. Only whole-path `AvoidPattern`
constraints with these fixed-width pattern types receive the extra graph-wide
check. `SequencePattern` and `MotifPssmPattern` are also available.
Use `Location` or a coordinate tuple for a region. Custom rules can use
`Specification`, `SpecificationSet` and `SpecEvaluation`.

## Handling failures

Catch `NoSolutionError` when the solver fails on a path. The message identifies
the path. Inspect the exception's `constraint` and `location` when available.
Invalid inputs and separate Gen validation failures can raise `ValueError`.
Do not silently relax a requested constraint.

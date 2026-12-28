"""DNA Chisel optimization of shared codon assignments."""

from collections import Counter
from contextlib import contextmanager
from threading import RLock

from ._translation_routes import plan_routes

# The binding loads this module on demand. Check the optional dependency
# before importing its transitive dependencies so callers get the install hint.
from .codon_optimization import _chisel as chisel
from Bio.Data.CodonTable import unambiguous_dna_by_id
from dnachisel.MutationSpace import MutationSpace
import numpy as np

_random_lock = RLock()


@contextmanager
def _random_state(seed):
    # DNA Chisel uses NumPy's global generator for both starting codons and
    # search. Serialize Gen runs and restore the caller's stream even on failure.
    with _random_lock:
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            yield
        finally:
            np.random.set_state(state)


def _specifications(specs):
    for spec in () if specs is None else specs:
        if isinstance(spec, chisel.SpecificationSet):
            yield from _specifications(spec.specifications.values())
        elif isinstance(spec, chisel.Specification):
            yield spec
        else:
            raise TypeError("Expected a DNA Chisel Specification")


def _initial_codons(protein, genetic_table):
    # DNA Chisel accepts ambiguous residues, but Gen requires an exact round trip.
    for offset, residue in enumerate(protein):
        if residue not in "ACDEFGHIKLMNPQRSTVWY*":
            raise ValueError(f"No codon for residue '{residue}' at position {offset}")
    sequence = chisel.reverse_translate(
        protein, table=genetic_table, randomize_codons=True
    )
    return [sequence[i : i + 3] for i in range(0, len(sequence), 3)]


def _path_inputs(path, proteins, codons, genetic_table, assigned):
    # All paths use the same live partition. Freeze a shared or repeated
    # block as one span, expanding only the indices DNA Chisel needs.
    repeats = Counter(path)
    seed, frozen = [], []
    for block in path:
        node, start, end = block
        if block in assigned or repeats[block] > 1:
            first = 3 * len(seed)
            frozen.extend(range(first, first + 3 * (end - start)))
        seed.extend(codons[node][start:end])

    restrictions = []
    if path:
        translation = "".join(proteins[node][start:end] for node, start, end in path)
        restrictions.append(
            chisel.EnforceTranslation(
                translation=translation, genetic_table=genetic_table
            )
        )
    if frozen:
        restrictions.append(chisel.AvoidChanges(indices=frozen))

    return "".join(seed), restrictions, len(frozen) < 3 * len(seed)


def _solve_path(seed, restrictions, constraints, objectives, adjustable):
    path_length = len(seed)
    # DNA Chisel can accept a location extending beyond a sequence via Python
    # slicing. Reject that here because the specified interval was not checked.
    for spec in (*constraints, *objectives):
        location = getattr(spec, "location", None)
        if (
            location is not None
            and not 0 <= location.start <= location.end <= path_length
        ):
            raise ValueError(f"{spec} has a location outside a {path_length}-base path")

    problem = chisel.DnaOptimizationProblem(
        sequence=seed,
        constraints=[*restrictions, *constraints],
        objectives=objectives if adjustable else (),
        # Without an explicit mutation space, initialization can silently
        # replace bases to satisfy nucleotide restrictions before evaluation.
        mutation_space=None if adjustable else MutationSpace([]),
        logger=None,
    )
    if not adjustable and problem.sequence != seed:
        raise ValueError("Initialization changed the fixed DNA")

    # A failure without locations cannot be passed to the local solver.
    # Fixed paths must report even violations normally handled by initialization.
    for failure in problem.constraints_evaluations(autopass=False).filter("failing"):
        spec = failure.specification
        message = f"{spec.label()} failed: {failure.message}"
        if not failure.locations:
            raise ValueError(message)
        if not adjustable:
            raise chisel.NoSolutionError(message, problem, spec, failure.locations[0])
    if not adjustable:
        return seed

    problem.resolve_constraints()
    problem.optimize()
    if not problem.all_constraints_pass(autopass=False):
        raise ValueError("Final DNA failed a constraint on an optimized path")
    return problem.sequence


def _optimize_paths(paths, proteins, genetic_table, constraints, objectives):
    codons = {
        node: _initial_codons(protein, genetic_table)
        for node, protein in proteins.items()
    }
    assigned = set()
    for path, label in paths.items():
        try:
            initial_dna, restrictions, adjustable = _path_inputs(
                path, proteins, codons, genetic_table, assigned
            )
            sequence = _solve_path(
                initial_dna, restrictions, constraints, objectives, adjustable
            )
        except (ValueError, chisel.NoSolutionError) as error:
            message = f"DNA Chisel failed on the {label}: {error}"
            if isinstance(error, chisel.NoSolutionError):
                raise chisel.NoSolutionError(
                    message, error.problem, error.constraint, error.location
                ) from error
            raise ValueError(message) from error

        if adjustable:
            position = 0
            for block in path:
                node, start, end = block
                stop = position + 3 * (end - start)
                if block not in assigned:
                    codons[node][start:end] = [
                        sequence[i : i + 3] for i in range(position, stop, 3)
                    ]
                position = stop
        assigned.update(path)

    return {node: "".join(triplets) for node, triplets in codons.items()}


def optimize(
    proteins,
    codon_table,
    reference,
    links,
    selections,
    termini,
    constraints,
    objectives,
    seed,
):
    # DNA Chisel uses Biopython table names while Gen exposes numeric NCBI IDs.
    genetic_table = unambiguous_dna_by_id[codon_table].names[0]
    constraints = tuple(_specifications(constraints))
    objectives = tuple(_specifications(objectives))
    start, end = ((terminal, 0, 0) for terminal in termini)
    sites = [
        (spec.pattern.name, spec.pattern.sequence, spec.strand)
        for spec in constraints
        if type(spec) is chisel.AvoidPattern
        and spec.location is None
        and type(spec.pattern) is chisel.EnzymeSitePattern
    ]
    paths, inferred_edges = plan_routes(links, reference, start, end, selections)
    with _random_state(seed):
        dna = _optimize_paths(paths, proteins, genetic_table, constraints, objectives)

    return dna, inferred_edges, sites

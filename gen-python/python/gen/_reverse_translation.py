"""DNA Chisel optimization of shared codon assignments."""

from collections import Counter, defaultdict, deque
from heapq import heappop, heappush


_MISSING_DNACHISEL = (
    "Codon optimization requires DNA Chisel. "
    'To include it, install Gen with pip install "gen[protein]".'
)


def _shortest_routes(origin, adjacency):
    """Return scores and predecessors, prioritizing reference edges."""
    scores = {origin: (0, 0)}
    predecessors = {}
    queue = [(0, 0, origin)]
    while queue:
        edits, steps, node = heappop(queue)
        if scores[node] != (edits, steps):
            continue
        for neighbor, off_reference in adjacency[node]:
            score = (edits + off_reference, steps + 1)
            if neighbor not in scores or score < scores[neighbor]:
                scores[neighbor] = score
                predecessors[neighbor] = node
                heappush(queue, (*score, neighbor))
    return scores, predecessors


def _trace(node, predecessors):
    route = [node]
    while node in predecessors:
        node = predecessors[node]
        route.append(node)
    return route


def _simple_route_through(start, end, required, adjacency, suffix_scores):
    """Find an alternative when the two shortest halves revisit a junction."""
    queue = [(*suffix_scores[start], 0, (start,), False)]
    while queue:
        _, _, edits, route, included = heappop(queue)
        if route[-1] == end and included:
            return (edits, len(route) - 1), route
        for neighbor, off_reference in adjacency[route[-1]]:
            if neighbor in route or neighbor not in suffix_scores:
                continue
            traversed = (route[-1], neighbor) == required
            next_included = included or traversed
            if not next_included and required[0] in route:
                continue
            if neighbor == end and not next_included:
                continue
            next_edits = edits + (1 if traversed else off_reference)
            remaining_edits, remaining_steps = suffix_scores[neighbor]
            heappush(
                queue,
                (
                    next_edits + remaining_edits,
                    len(route) + remaining_steps,
                    next_edits,
                    (*route, neighbor),
                    next_included,
                ),
            )
    return None


def _choose_reference(links, start, end):
    """Translation can produce a protein graph without storing a named path."""
    forward = defaultdict(list)
    for source, target, off_reference, _, _ in links:
        forward[source].append((target, off_reference))
    scores, previous = _shortest_routes(start, forward)
    if end not in scores:
        raise ValueError("Protein graph has no complete start-to-end route")
    reference = tuple(reversed(_trace(end, previous)))
    reference_links = set(zip(reference, reference[1:]))
    reference_edges = {
        preferred
        for source, target, _, _, preferred in links
        if (source, target) in reference_links
    }
    links = [
        (
            source,
            target,
            bool(variants) and set(variants).isdisjoint(reference_edges),
            [variant for variant in variants if variant not in reference_edges],
        )
        for source, target, _, variants, _ in links
    ]
    return reference, links


def _representative_routes(links, start, end):
    forward, backward = defaultdict(list), defaultdict(list)
    for source, target, off_reference, _ in links:
        forward[source].append((target, off_reference))
        backward[target].append((source, off_reference))
    prefix_scores, previous = _shortest_routes(start, forward)
    suffix_scores, following = _shortest_routes(end, backward)
    if end not in prefix_scores:
        raise ValueError("Protein graph has no complete start-to-end route")

    representatives = {}
    for source, target, _, variants in links:
        if not variants or source not in prefix_scores or target not in suffix_scores:
            continue
        prefix = _trace(source, previous)
        suffix = _trace(target, following)
        if set(prefix).isdisjoint(suffix):
            score = (
                prefix_scores[source][0] + 1 + suffix_scores[target][0],
                prefix_scores[source][1] + 1 + suffix_scores[target][1],
            )
            candidate = score, (*reversed(prefix), *suffix)
        else:
            candidate = _simple_route_through(
                start, end, (source, target), forward, suffix_scores
            )
            if candidate is None:
                continue
        for variant in variants:
            if variant not in representatives or candidate < representatives[variant]:
                representatives[variant] = candidate
    # Several edges of one edit often select the same route.
    routes = dict.fromkeys(route for _, route in sorted(representatives.values()))
    return routes, forward, suffix_scores


def _residues(route):
    return tuple(
        (node, offset) for node, start, end in route for offset in range(start, end)
    )


def _specifications(specs, chisel):
    for spec in () if specs is None else specs:
        if isinstance(spec, chisel.SpecificationSet):
            yield from _specifications(spec.specifications.values(), chisel)
        elif isinstance(spec, chisel.Specification):
            yield spec
        else:
            raise TypeError("Expected a DNA Chisel Specification")


def _solve_path(chisel, path, proteins, choices, assigned, constraints, objectives):
    # A path may revisit a backing residue through overlapping slices. Give
    # repeated positions a single seed until the optimizer supports tied loci.
    repeats = Counter(path)
    seed, restrictions = [], []
    for index, residue in enumerate(path):
        node, offset = residue
        codons = choices[proteins[node][offset]]
        if residue in assigned:
            codons = (assigned[residue],)
        elif repeats[residue] > 1:
            codons = codons[:1]
        seed.append(codons[0])
        restrictions.append(
            chisel.EnforceChoice(codons, location=(3 * index, 3 * index + 3))
        )

    path_length = 3 * len(path)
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
        sequence="".join(seed),
        constraints=[*restrictions, *constraints],
        objectives=objectives if path else (),
        logger=None,
    )
    for spec in problem.constraints[len(restrictions) :]:
        evaluation = spec.evaluate(problem)
        if not evaluation.passes and not evaluation.locations:
            raise ValueError(f"{spec.label()} failed: {evaluation.message}")
    problem.resolve_constraints()
    if path:
        problem.optimize()
    if not problem.all_constraints_pass(autopass=False):
        raise ValueError("Final DNA failed a constraint on an optimized path")
    for index, residue in enumerate(path):
        assigned[residue] = problem.sequence[3 * index : 3 * index + 3]


def _check_pattern(chisel, spec, start, end, forward, can_finish, components, dna):
    # A fixed-width match only needs the previous width-1 bases, so paths
    # sharing a suffix can merge. Remember visited nodes within a cyclic
    # component to match Gen's simple-path semantics for insertion junctions.
    keep = spec.pattern.size - 1
    queue = deque([(start, "", frozenset(), False)])
    seen = set()
    while queue:
        node, suffix, visited, matched = queue.popleft()
        state = (node, suffix, visited, matched)
        if state in seen:
            continue
        seen.add(state)
        if node == end:
            if matched:
                raise ValueError(
                    f"Forbidden pattern across the DNA graph: {spec.pattern}"
                )
            continue
        node_id, begin, stop = node
        context = suffix + dna.get(node_id, "")[3 * begin : 3 * stop]
        if not matched and len(context) > keep:
            matched = bool(
                spec.pattern.find_matches(
                    context, chisel.Location(0, len(context), spec.strand)
                )
            )
        suffix = context[-keep:] if keep and not matched else ""
        for neighbor, _ in forward[node]:
            if neighbor not in can_finish or neighbor in visited or neighbor == node:
                continue
            same_component = node in components and components[node] == components.get(
                neighbor
            )
            queue.append(
                (
                    neighbor,
                    suffix,
                    visited | {node} if same_component else frozenset(),
                    matched,
                )
            )


def optimize(
    proteins,
    frequencies,
    reference,
    links,
    cyclic_components,
    termini,
    constraints,
    objectives,
    use_kazusa,
):
    # Import lazily so the base Gen package works without the protein extra.
    try:
        import dnachisel as chisel
    except ModuleNotFoundError as error:
        if error.name != "dnachisel":
            raise
        raise ImportError(_MISSING_DNACHISEL) from error

    constraints = tuple(_specifications(constraints, chisel))
    objectives = tuple(_specifications(objectives, chisel))
    choices = {
        residue: tuple(codon for codon, _ in entries)
        for residue, entries in frequencies.items()
    }
    if use_kazusa and frequencies:
        table = {}
        for residue, entries in frequencies.items():
            scale = max(frequency for _, frequency in entries)
            total = sum(frequency / scale for _, frequency in entries)
            table[residue] = {
                codon: (frequency / scale) / total for codon, frequency in entries
            }
        objectives += (chisel.CodonOptimize(codon_usage_table=table),)

    start, end = ((terminal, 0, 0) for terminal in termini)
    if reference is None:
        reference, links = _choose_reference(links, start, end)
    else:
        links = [link[:4] for link in links]
    routes, forward, can_finish = _representative_routes(links, start, end)
    reference_path = _residues(reference)
    paths = dict.fromkeys([reference_path, *map(_residues, routes)])
    assigned = {}
    for index, path in enumerate(paths):
        try:
            _solve_path(
                chisel, path, proteins, choices, assigned, constraints, objectives
            )
        except (ValueError, chisel.NoSolutionError) as error:
            label = "reference" if index == 0 else f"representative path {index}"
            message = f"DNA Chisel failed on the {label}: {error}"
            if isinstance(error, chisel.NoSolutionError):
                raise chisel.NoSolutionError(
                    message, error.problem, error.constraint, error.location
                ) from error
            raise ValueError(message) from error

    dna = {
        node: "".join(
            assigned.get((node, offset), choices[residue][0])
            for offset, residue in enumerate(protein)
        )
        for node, protein in proteins.items()
    }
    components = {
        node: index for index, nodes in enumerate(cyclic_components) for node in nodes
    }
    supported_patterns = (
        chisel.DnaNotationPattern,
        chisel.EnzymeSitePattern,
        chisel.HomopolymerPattern,
        chisel.RepeatedKmerPattern,
    )
    report = {
        "graph_wide": [],
        "representative_paths": [],
        "representative_path_count": len(paths),
    }
    for spec in constraints:
        if (
            type(spec) is chisel.AvoidPattern
            and spec.location is None
            and type(spec.pattern) in supported_patterns
            and spec.pattern.size > 0
        ):
            _check_pattern(
                chisel, spec, start, end, forward, can_finish, components, dna
            )
            report["graph_wide"].append(spec.label())
        else:
            report["representative_paths"].append(spec.label())
    return dna, report

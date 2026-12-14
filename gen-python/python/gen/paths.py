"""Local selections of complete traversals through a sequence graph."""

from collections import defaultdict
from dataclasses import dataclass

from .gen import HashId, Node, SequenceGraph


class PathNotFoundError(ValueError):
    """No complete traversal matches the selection."""


class AmbiguousPathError(ValueError):
    """Several traversals match the selection."""


def _resolve(graph, sequence, nodes, edges, *, representative=False):
    if sum(value is not None for value in (sequence, nodes, edges)) != 1:
        raise ValueError("Supply exactly one of sequence, nodes or edges")
    start, end = graph._path_terminals()
    data = graph._active_graph_dict()
    outgoing = defaultdict(list)
    for (source, target), weights in data["edges"].items():
        for weight in weights:
            if weight["source_strand"] == weight["target_strand"] == "+":
                outgoing[source].append((target, weight["edge_id"]))

    if representative:
        # Graph iteration order can change between reads. Choose a stable route
        # without enumerating every synonymous combination.
        for choices in outgoing.values():
            choices.sort(key=lambda step: step[1].to_bytes())

    if nodes is not None:
        nodes = tuple(nodes)
    if edges is not None:
        edges = tuple(map(str, edges))
    query = sequence if sequence is not None else nodes if nodes is not None else edges
    # Keep one mutable traversal and an iterator per depth, even for long linear graphs.
    stack = [(iter(outgoing[node]), 0) for node in data["nodes"] if node._id == start]
    route = []
    identifiers = []
    active = set()
    match = None
    while stack:
        choices, offset = stack[-1]
        step = next(choices, None)
        if step is None:
            stack.pop()
            if route:
                active.remove((route.pop(), offset))
                identifiers.pop()
            continue
        target, edge = step
        terminal = target._id == end
        if edges is not None:
            if offset >= len(edges) or edges[offset] != str(edge):
                continue
            offset += 1
        elif not terminal:
            if nodes is not None:
                if offset >= len(nodes) or nodes[offset] != target:
                    continue
                offset += 1
            else:
                piece = target.sequence
                if not sequence.startswith(piece, offset):
                    continue
                offset += len(piece)
        if terminal:
            if offset == len(query):
                if match is not None:
                    raise AmbiguousPathError(
                        "Multiple traversals match. Specify nodes or edges."
                    )
                match = tuple(route), (*identifiers, edge)
                if representative:
                    return match
        elif (target, offset) not in active:
            active.add((target, offset))
            route.append(target)
            identifiers.append(edge)
            stack.append((iter(outgoing[target]), offset))
    if match is None:
        raise PathNotFoundError("No complete forward traversal matches")
    return match


@dataclass(frozen=True, init=False)
class Path:
    """A complete forward traversal. Nodes exclude the two graph terminals."""

    graph: SequenceGraph
    nodes: tuple[Node, ...]
    edges: tuple[HashId, ...]
    sequence: str
    name: str | None

    def __init__(self, graph, *, sequence=None, nodes=None, edges=None, name=None):
        self._initialize(graph, name, _resolve(graph, sequence, nodes, edges))

    @classmethod
    def _protein(cls, graph, name, sequence):
        path = cls.__new__(cls)
        path._initialize(
            graph, name, _resolve(graph, sequence, None, None, representative=True)
        )
        return path

    def _initialize(self, graph, name, traversal):
        route, identifiers = traversal
        object.__setattr__(self, "graph", graph)
        object.__setattr__(self, "nodes", route)
        object.__setattr__(self, "edges", identifiers)
        object.__setattr__(self, "sequence", "".join(node.sequence for node in route))
        object.__setattr__(self, "name", name)

    @classmethod
    def reference(cls, graph):
        route = graph._reference_route()
        if route is None:
            raise PathNotFoundError("Graph has no stored reference")
        path = cls.__new__(cls)
        path._initialize(graph, graph.name, tuple(map(tuple, route)))
        return path

    def __len__(self):
        return len(self.sequence)


class PathSet:
    """An ordered, local selection. Only materialize writes selected paths."""

    def __init__(self, graph):
        self.graph = graph
        self._paths = {}
        self._projected_reference = None
        self.provenance = {}

    def _reference(self):
        if self._projected_reference is not None:
            return self._projected_reference
        try:
            return Path.reference(self.graph)
        except PathNotFoundError:
            return None

    def add(self, name, path=None, **selection):
        if (
            not isinstance(name, str)
            or not name.strip()
            or "\n" in name
            or "\r" in name
        ):
            raise ValueError("Expected a non-empty single-line path name")
        if name in self._paths:
            raise ValueError(f"Duplicate path name {name!r}")
        if path is not None:
            if selection or path.graph != self.graph:
                raise ValueError("Supply a single path from this graph")
            # A stored reference can span split nodes or retired edges. Reuse its
            # ordered slices directly instead of searching the live graph again.
            copy = Path.__new__(Path)
            copy._initialize(self.graph, name, (path.nodes, path.edges))
            path = copy
        else:
            path = Path(self.graph, name=name, **selection)
        self._paths[name] = path
        self.provenance[name] = [name]
        return path

    def __iter__(self):
        return iter(self._paths.values())

    def __getitem__(self, name):
        return self._paths[name]

    def __len__(self):
        return len(self._paths)

    def filter(self, predicate):
        result = PathSet(self.graph)
        result._projected_reference = self._projected_reference
        for path in self:
            if predicate(path):
                result._paths[path.name] = path
                result.provenance[path.name] = self.provenance[path.name].copy()
        return result

    def sequences(self):
        return [path.sequence for path in self]

    def export_fasta(self, filename):
        with open(filename, "w", encoding="utf-8") as output:
            for path in self:
                output.write(f">{path.name}\n{path.sequence}\n")

    def translate_to(self, graph, *, codon_table=1):
        """Project full reading frames onto an existing protein graph."""
        result = PathSet(graph)

        def project(sequence):
            protein = self.graph._translate_sequence(sequence, codon_table)
            prefix, stop, _ = protein.partition("*")
            return prefix + stop

        # A protein graph can lack a stored path. Keep its own projected
        # backbone locally, even if the selection omits the wildtype.
        reference = self._reference()
        if reference is not None and graph._reference_route() is None:
            try:
                result._projected_reference = Path._protein(
                    graph, graph.name, project(reference.sequence)
                )
            except PathNotFoundError:
                # A separately provided target can contain only the selected variants.
                pass
        first = {}
        for path in self:
            protein = project(path.sequence)
            if protein in first:
                result.provenance[first[protein]].extend(self.provenance[path.name])
                continue
            result._paths[path.name] = Path._protein(graph, path.name, protein)
            result.provenance[path.name] = self.provenance[path.name].copy()
            first[protein] = path.name
        return result

    def translate(self, *, codon_table=1, name=None, output_collection=None):
        with self.graph.transaction():
            graph = self.graph.translate_annotation(
                name=name, output_collection=output_collection, codon_table=codon_table
            )
            return self.translate_to(graph, codon_table=codon_table)

    def materialize(self, *, reference=None):
        """Create one new sample per selection in one repository operation."""
        rows = []
        for path in self:
            if len(set(path.nodes)) != len(path.nodes):
                raise ValueError("Cannot materialize a repeated node as a linear graph")
            rows.append((path.name, list(path.edges), path.sequence))
        if not rows:
            return []
        if reference is None:
            reference = self._reference()
        if reference is not None and reference.graph != self.graph:
            raise ValueError("Reference must belong to the selected graph")
        return self.graph._materialize_paths(
            rows, list(reference.edges) if reference is not None else []
        )

    @classmethod
    def from_samples(cls, graph, samples):
        result = cls(graph)
        for sample in samples:
            matches = [item for item in sample if item.name == graph.name]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one {graph.name!r} graph in {sample.name!r}"
                )
            result.add(sample.name, edges=matches[0]._linear_edges())
        return result

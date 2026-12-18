"""Breakpoint-based batch extraction for SequenceGraph."""

import typing

from .gen import Locus, Position, SequenceGraph, SuperPosition


def _identifiers(values, count, argument):
    if isinstance(values, str) or not isinstance(values, typing.Sequence):
        raise TypeError(f"{argument} requires a sequence of strings")
    if len(values) != count:
        raise ValueError(f"Expected {count} {argument} values, received {len(values)}")
    if not all(isinstance(value, str) for value in values):
        raise TypeError(f"{argument} requires a sequence of strings")
    return list(values)


def _destinations(graph, count, new_sample, new_name):
    if new_sample is None:
        if new_name is None:
            raise ValueError("Supply new_sample or new_name")
        new_sample = graph.sample.name
    samples = (
        [new_sample] * count
        if isinstance(new_sample, str)
        else _identifiers(new_sample, count, "new_sample")
    )
    if new_name is not None:
        names = _identifiers(new_name, count, "new_name")
    elif len(set(samples)) != count:
        raise ValueError("Supply new_name for multiple chunks in the same sample")
    else:
        names = [graph.name] * count
    destinations = list(zip(samples, names))
    if (
        len(set(destinations)) != count
        or (graph.sample.name, graph.name) in destinations
    ):
        raise ValueError(
            "Each chunk needs a distinct destination different from the source"
        )
    return destinations


def _spans(graph, points, destinations):
    start = None
    if points and all(type(point) is int for point in points):
        if points[0] <= 0 or any(a >= b for a, b in zip(points, points[1:])):
            raise ValueError("Expected strictly increasing interior breakpoints")
        # Resolve both sides on the current path. At a join, stepping back
        # from the cut alone could return several predecessors.
        path = graph.locus(0, points[-1] + 1)
        for cut in points:
            yield start, path[cut - 1]
            start = path[cut]
    elif all(isinstance(point, Locus) for point in points):
        if len({sample for sample, _ in destinations}) != len(destinations):
            raise ValueError("Overlapping chunks require separate samples")
        previous_end = None
        for locus in points:
            if not len(locus) or locus.strand != "+":
                raise ValueError("Expected nonempty top-strand loci")
            first, last = locus.start().on(graph), locus.end().on(graph)
            graph._check_overlap(first, last, previous_end)
            yield start, last
            start, previous_end = first, last
    elif all(isinstance(point, Position) for point in points):
        for point in points:
            if point.strand != "+" or point.is_start or point.is_end:
                raise ValueError("Expected interior top-strand positions")
            cut = point.on(graph)
            end = cut - 1
            if isinstance(end, SuperPosition) or end.is_start:
                raise ValueError("A cut needs one preceding base")
            yield start, end
            start = cut
    else:
        raise TypeError(
            "Supply only integers, only Position objects or only Locus objects"
        )
    yield start, None


def chunks(
    self: SequenceGraph,
    breakpoints: typing.Sequence[int]
    | typing.Sequence[Position]
    | typing.Sequence[Locus],
    *,
    new_sample: str | typing.Sequence[str] | None = None,
    new_name: typing.Sequence[str] | None = None,
) -> list[SequenceGraph]:
    """Split a graph into ordered pieces in one transaction.

    Supply one kind of breakpoint in traversal order. Integers cut at zero-based
    current-path offsets. Forward positions cut before the given base. Each
    forward locus specifies an unbranched overlap shared by two adjacent pieces.
    Overlapping pieces require distinct samples. An empty list gives one piece.

    Pass a string for a shared new_sample or one sample per piece. Supply
    new_name for multiple pieces in one sample. Omitting new_sample uses
    the source sample. Each list must have one entry per piece. Pieces that
    keep the graph name inherit annotations. Renamed pieces copy intersecting
    database annotations.
    """
    points = list(breakpoints)
    destinations = _destinations(self, len(points) + 1, new_sample, new_name)

    spans = list(_spans(self, points, destinations))
    with self.transaction(f"Derive {len(spans)} chunks"):
        return [
            self._chunk(sample, name, start, end)
            for (sample, name), (start, end) in zip(destinations, spans, strict=True)
        ]

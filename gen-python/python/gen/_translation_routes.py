"""Reference and variant route selection independent of DNA Chisel."""

from collections import defaultdict
from heapq import heappop, heappush
from itertools import groupby, pairwise


def _shortest_routes(origin, adjacency, *, routing_only=False):
    """Return scores and predecessors, prioritizing reference edges."""
    scores = {origin: (0, 0)}
    predecessors = {}
    queue = [(0, 0, origin)]
    while queue:
        edits, steps, node = heappop(queue)
        if scores[node] != (edits, steps):
            continue
        if routing_only and node != origin and node[1] != node[2]:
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


def _choose_reference(links, start, end):
    """Translation can produce a protein graph without storing a named path."""
    forward = defaultdict(list)
    for source, target, off_reference, _, _ in links:
        forward[source].append((target, off_reference))
    scores, previous = _shortest_routes(start, forward)
    if end not in scores:
        raise ValueError("Protein graph has no complete start-to-end route")
    reference = tuple(reversed(_trace(end, previous)))
    preferred = {(source, target): edge for source, target, _, _, edge in links}
    # The two sides of a zero-width junction can project the same stored edge.
    edges = [preferred[pair] for pair in pairwise(reference)]
    reference_edges = set(edges)
    links = [
        (
            source,
            target,
            bool(variants) and set(variants).isdisjoint(reference_edges),
            [variant for variant in variants if variant not in reference_edges],
        )
        for source, target, _, variants, _ in links
    ]
    return _blocks(reference), links, [edge for edge, _ in groupby(edges)]


class _Routes:
    """Share the two shortest-path trees across all selections and fallbacks."""

    def __init__(self, links, start, end):
        self.start, self.end = start, end
        self.forward = defaultdict(list)
        backward = defaultdict(list)
        for source, target, off_reference, _ in links:
            self.forward[source].append((target, off_reference))
            backward[target].append((source, off_reference))
        self.prefix, self.previous = _shortest_routes(start, self.forward)
        self.suffix, self.following = _shortest_routes(end, backward)
        if end not in self.prefix:
            raise ValueError("Protein graph has no complete start-to-end route")

    def complete(self, required, edits=0):
        """Join a fixed walk to its preferred flanks without revisiting blocks."""
        first, last = required[0], required[-1]
        if first not in self.prefix or last not in self.suffix:
            return None
        left = _trace(first, self.previous)
        right = _trace(last, self.following)
        route = (*reversed(left[1:]), *required, *right[1:])
        if len(set(route)) == len(route):
            score = self.prefix[first][0] + edits + self.suffix[last][0]
            return (score, len(route) - 1), route
        if len(set(required)) != len(required):
            return None

        # The shortest halves can share a routing junction. Search again,
        # crossing the selected walk as one unit so no allele can change.
        queue = [(*self.suffix[self.start], 0, (self.start,))]
        while queue:
            _, _, cost, route = heappop(queue)
            if route[-1] == first:
                route += required[1:]
                cost += edits
            if route[-1] == self.end and first in route:
                return (cost, len(route) - 1), route
            for neighbor, off_reference in self.forward[route[-1]]:
                if neighbor in route or neighbor not in self.suffix:
                    continue
                if neighbor in required[1:] or (
                    neighbor == self.end and first not in route
                ):
                    continue
                next_cost = cost + off_reference
                remaining_cost, remaining_steps = self.suffix[neighbor]
                heappush(
                    queue,
                    (
                        next_cost + remaining_cost,
                        len(route) + remaining_steps,
                        next_cost,
                        (*route, neighbor),
                    ),
                )
        return None

    def representatives(self, links):
        """Without selections retain the best projection of each stored variant."""
        representatives = {}
        for source, target, _, variants in links:
            if not variants:
                continue
            candidate = self.complete((source, target), edits=1)
            if candidate is None:
                continue
            for variant in variants:
                if (
                    variant not in representatives
                    or candidate < representatives[variant]
                ):
                    representatives[variant] = candidate
        return dict.fromkeys(route for _, route in sorted(representatives.values()))

    def junctions(self):
        """Connect consecutive visible blocks, keeping intervening routing blocks."""
        junctions = {}
        for source in self.prefix:
            if source != self.start and source[1] == source[2]:
                continue
            scores, previous = _shortest_routes(source, self.forward, routing_only=True)
            for target, (edits, _) in scores.items():
                if target != source and (target == self.end or target[1] != target[2]):
                    junctions[source, target] = (
                        tuple(reversed(_trace(target, previous))),
                        edits,
                    )
        return junctions


def _blocks(route):
    # Live blocks partition each backing node at every edge boundary. Routing
    # junctions affect connectivity but contribute no positions to a path.
    return tuple(block for block in route if block[1] < block[2])


class _Selections:
    """Map visible joins to their flanks on the live reference."""

    def __init__(self, routes, reference):
        self.routes = routes
        self.junctions = routes.junctions()
        self.reference = [routes.start, *reference, routes.end]
        before = {block: index for index, block in enumerate(self.reference)}
        after = {block: index + 1 for block, index in before.items()}

        # Substitutions can flank a bypass. Keep the nearest reference
        # neighbors, as compose does, to distinguish replacement from deletion.
        self.before, self.after = before.copy(), after.copy()
        for source, target in self.junctions:
            if source not in after and target in before:
                self.after[source] = min(
                    self.after.get(source, len(before)), before[target]
                )
            if target not in before and source in after:
                self.before[target] = max(self.before.get(target, 0), after[source])
        self.deletions = {
            (source, target): (self.after[source], self.before[target])
            for source, target in self.junctions
            if source in self.after
            and target in self.before
            and self.after[source] < self.before[target]
        }

    def complete(self, blocks, clipped, index):
        start, end = self.routes.start, self.routes.end
        first, last = blocks[0], blocks[-1]
        # An unclipped complete walk wins over an ambiguous truncation.
        terminal = (start, first) in self.junctions and (last, end) in self.junctions
        if terminal and not clipped:
            blocks = [start, *blocks, end]
        else:
            # At an adjacent deletion the shortest flank can skip reference
            # material. Restore the reference up to the selected boundaries.
            left = self.before.get(first, 0)
            right = self.after.get(last, len(self.reference))
            blocks = [*self.reference[:left], *blocks, *self.reference[right:]]
        walk = [blocks[0]]
        for pair in pairwise(blocks):
            if pair not in self.junctions:
                raise ValueError(f"Cannot complete supplied path at index {index}")
            walk.extend(self.junctions[pair][0][1:])
        candidate = self.routes.complete(tuple(walk))
        if candidate is None:
            raise ValueError(f"Cannot complete supplied path at index {index}")
        return candidate[1]

    def fallbacks(self, uncovered, missing):
        # Rank one completion per uncovered block or bypass. One route
        # can cover several needs, so recheck coverage before scheduling.
        candidates = set()
        for block in uncovered:
            candidate = self.routes.complete((block,))
            if candidate is not None:
                candidates.add(candidate)
        for pair, deletion in self.deletions.items():
            if deletion in missing:
                candidate = self.routes.complete(*self.junctions[pair])
                if candidate is not None:
                    candidates.add(candidate)
        for _, route in sorted(candidates):
            yield route

    def bypasses(self, route):
        visible = (
            block
            for block in route
            if block in (self.routes.start, self.routes.end) or block[1] != block[2]
        )
        return {
            self.deletions[pair] for pair in pairwise(visible) if pair in self.deletions
        }


def plan_routes(links, reference, start, end, selections):
    """Plan validations in assignment order, keyed by ordered live blocks."""
    inferred_edges = None
    if reference is None:
        reference, links, inferred_edges = _choose_reference(links, start, end)
    else:
        links = [link[:4] for link in links]
    routes = _Routes(links, start, end)
    paths = {tuple(reference): "reference"}
    uncovered = set(_blocks(routes.prefix)).difference(reference)
    if not selections:
        for index, route in enumerate(routes.representatives(links), 1):
            path = _blocks(route)
            paths.setdefault(path, f"representative path {index}")
            uncovered.difference_update(path)
    else:
        selected = _Selections(routes, reference)
        missing = set(selected.deletions.values())
        for index, (blocks, clipped) in enumerate(selections):
            route = selected.complete(blocks, clipped, index)
            path = _blocks(route)
            missing.difference_update(selected.bypasses(route))
            uncovered.difference_update(path)
            paths.setdefault(path, f"supplied path at index {index}")

        fallback = 0
        for route in selected.fallbacks(uncovered, missing):
            path = _blocks(route)
            bypasses = selected.bypasses(route)
            if uncovered.isdisjoint(path) and missing.isdisjoint(bypasses):
                continue
            uncovered.difference_update(path)
            missing.difference_update(bypasses)
            paths.setdefault(path, f"fallback path at index {fallback}")
            fallback += 1
        if missing:
            raise ValueError("Cannot complete a route through every live deletion")
    if uncovered:
        raise ValueError("Cannot complete a route through every live residue")
    return paths, inferred_edges

"""Route selection on live blocks without a repository or DNA Chisel."""

from itertools import pairwise
from unittest import TestCase

from gen._translation_routes import _Routes, plan_routes


START, END = (0, 0, 0), (1, 0, 0)


def links_for(reference, *alternatives):
    """Mark each join outside the reference as a distinct stored edit."""
    links = {}
    for index, path in enumerate((reference, *alternatives)):
        for source, target in pairwise((START, *path, END)):
            edge = len(links) + 1
            links.setdefault(
                (source, target),
                (source, target, bool(index), [edge] if index else [], edge),
            )
    return list(links.values())


class TranslationRouteTests(TestCase):
    def test_representative_prefers_fewer_edits_then_fewer_edges(self):
        links = [
            ("start", "shortcut", True, []),
            ("shortcut", "junction", False, []),
            ("start", "long1", False, []),
            ("long1", "long2", False, []),
            ("long2", "long3", False, []),
            ("long3", "junction", False, []),
            ("start", "short1", False, []),
            ("short1", "short2", False, []),
            ("short2", "junction", False, []),
            ("junction", "end", True, ["deletion"]),
        ]
        routes = _Routes(links, "start", "end").representatives(links)
        self.assertEqual(
            list(routes), [("start", "short1", "short2", "junction", "end")]
        )

    def test_order_and_coverage_use_blocks_even_for_long_shared_spans(self):
        shared = (2, 0, 100_000)
        choices = [(3, offset, offset + 1) for offset in range(4)]
        reference, first, second, fallback = [(shared, block) for block in choices]
        links = links_for(reference, first, second, fallback)
        selections = [(path, False) for path in (second, second, reference, first)]
        paths, _ = plan_routes(links, reference, START, END, selections)
        self.assertEqual(
            list(paths.items()),
            [
                (reference, "reference"),
                (second, "supplied path at index 0"),
                (first, "supplied path at index 3"),
                (fallback, "fallback path at index 0"),
            ],
        )

    def test_inferred_reference_and_clipped_selection_keep_routing_edges(self):
        left, middle, right = (2, 0, 1), (2, 1, 2), (2, 2, 3)
        junction, variant = (2, 1, 1), (3, 0, 5)
        reference = (left, junction, middle, right)
        alternative = (left, junction, variant, right)
        links = links_for(reference, alternative)
        paths, edges = plan_routes(links, None, START, END, [([variant], True)])
        self.assertEqual(edges, [1, 2, 3, 4, 5])
        self.assertEqual(list(paths), [(left, middle, right), (left, variant, right)])
        self.assertEqual(paths[left, variant, right], "supplied path at index 0")

    def test_bypass_coverage_is_shared_across_variant_flanks(self):
        left, middle, right = (2, 0, 1), (2, 1, 2), (2, 2, 3)
        variant = (3, 0, 1)
        reference = (left, middle, right)
        replacement = (variant, middle, right)
        deletion = (variant, right)
        links = links_for(reference, replacement, deletion, (left, right))
        paths, _ = plan_routes(links, reference, START, END, [(deletion, False)])
        self.assertEqual(list(paths), [reference, deletion])
        paths, _ = plan_routes(links, reference, START, END, [([variant], True)])
        self.assertEqual(list(paths), [reference, replacement, (left, right)])

    def test_empty_bypass_needs_validation_without_uncovered_blocks(self):
        reference = ((2, 0, 3),)
        paths, _ = plan_routes(
            links_for(reference, ()), reference, START, END, [(reference, False)]
        )
        self.assertEqual(paths[()], "fallback path at index 0")

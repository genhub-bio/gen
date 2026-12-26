"""A saved position follows its base as edits change the graph's node boundaries."""

from test_api import RepositoryTestCase


class PositionTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("AAAACCCCGTAC", name="demo")

    def test_position_follows_a_split_without_changing_identity(self):
        position = self.graph[8]
        original_node = position.node
        saved = {position: "G"}
        self.assertEqual(position.offset, 8)

        self.graph.insert("TTA", before=position)

        self.assertEqual(original_node.sequence, "AAAACCCCGTAC")
        self.assertEqual(position.node.sequence, "GTAC")
        self.assertEqual(position.offset, 0)
        self.assertEqual(position.node[position.offset], position)
        self.assertEqual(position, self.graph[11])
        self.assertEqual(saved[self.graph[11]], "G")
        self.assertEqual(repr(position), repr(self.graph[11]))

    def test_stacked_edit_splits_path_and_saved_locus_nodes(self):
        span = self.graph[6:10]
        reverse = span.reverse_complement().start()
        self.graph.insert("TTA", before=span[2], stack=True)

        left, right = span.nodes
        self.assertEqual(span.start().node, left)
        for position in (self.graph[9], span.end(), span[3], reverse):
            self.assertEqual(position.node, right)
            self.assertEqual(position.offset, 1)
        self.assertEqual(reverse.strand, "-")

    def test_deleted_position_is_unreachable_until_rollback(self):
        position = self.graph[8]
        original = position.node
        with self.graph.transaction() as transaction:
            self.graph.delete(self.graph[8:9])
            with self.assertRaises(ValueError):
                position.node
            with self.assertRaises(ValueError):
                position.offset
            transaction.rollback()
        self.assertEqual(position.node, original)
        self.assertEqual(position.offset, 8)

    def test_superposition_members_follow_their_attached_graph(self):
        previous = self.graph[7]
        position = self.graph[9]
        self.graph.insert("TTA", after=previous, stack=True)
        fork = previous + 1
        copied = self.graph.sample.copy("copy")[0]
        projected = (previous | position).on(copied)
        copied.insert("AA", before=position.on(copied))

        self.assertCountEqual(
            [member.node.sequence for member in fork.positions], ["TTA", "GTAC"]
        )
        for member in projected.positions:
            self.assertEqual(member.graph.id, copied.id)
        current = next(member for member in projected.positions if member == position)
        self.assertEqual((current.node.sequence, current.offset), ("TAC", 0))
        self.assertEqual((position.node.sequence, position.offset), ("GTAC", 1))

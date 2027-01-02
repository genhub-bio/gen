"""Highlight selected walks on one shared graph with Gen's PNG renderer."""

from pathlib import Path
from tempfile import TemporaryDirectory

import gen


def plot_combinations(graph):
    reference = graph[:]
    # The Python positions include both ends. These spans meet at port 6.
    left = (reference[4], reference[5])
    right = (reference[6], reference[7])
    left_variants = [graph.add_variant(left, bases) for bases in ("AG", "CT", "TA")]
    right_variants = [graph.add_variant(right, bases) for bases in ("GA", "TC", "AT")]
    skip_left = graph.add_bypass(left)
    skip_right = graph.add_bypass(right)

    selections = {
        "compose_paths": [],
        "compose_ag_tc": [left_variants[0], right_variants[1]],
        "compose_ct_at": [left_variants[1], right_variants[2]],
        "compose_ta_ga": [left_variants[2], right_variants[0]],
        "compose_skip_cc": [skip_left],
        "compose_skip_gg": [skip_right],
        "compose_skip_both": [skip_left, skip_right],
    }
    loci = graph.compose_many(list(selections.values()), reference_path=reference)
    widget = graph.plot(
        renderer="text", detail="full", rows=32, cols=160, align_path=False
    ).hide_path()
    for name, locus in zip(selections, loci, strict=True):
        # Recenter on the same reference after highlighting each walk.
        widget.clear_highlights().show(locus, color="cyan").go_to(reference)
        widget.save_png(Path(__file__).with_name(f"{name}.png"))
        print(name, locus.sequence)


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        repository = gen.Repository(str(Path(root) / "repository"))
        graph = repository.import_sequence("AAAACCGGTTAC", name="example")
        plot_combinations(graph)

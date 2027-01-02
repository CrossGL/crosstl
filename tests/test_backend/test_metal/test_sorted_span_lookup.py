"""First matching source span in the Metal importer's declaration scans."""

import random

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor


@pytest.mark.parametrize(
    "spans",
    [
        [(0, 4), (0, 6), (2, 3), (4, 5), (5, 8), (9, 12)],
        [(-8, -3), (-3, -3), (-3, -7), (2, 5), (2, 5), (5, 6)],
        [(4, 10), (5, 9), (5, 13), (6, 15), (7, 8)],
        [(5, 9), (1, 7), (0, 10), (8, 14)],
    ],
)
def test_first_containing_declaration_in_input_order(spans):
    preprocessor = MetalPreprocessor()
    for position in range(-10, 18):
        first = next((s for s in spans if s[0] <= position < s[1]), None)
        assert preprocessor._containing_span(position, spans) == first


def test_duplicate_starts_and_overlaps_match_a_linear_scan():
    randomizer = random.Random(5419)
    preprocessor = MetalPreprocessor()
    for _ in range(128):
        spans = [
            (randomizer.randrange(32), randomizer.randrange(48)) for _ in range(48)
        ]
        for ordered in (sorted(spans, key=lambda span: span[0]), spans):
            for position in range(-1, 50):
                expected = next((s for s in ordered if s[0] <= position < s[1]), None)
                assert preprocessor._containing_span(position, ordered) == expected


def test_nested_spans_in_source_order_need_no_boundary_table():
    preprocessor = MetalPreprocessor()
    spans = [(i, 8192 - i) for i in range(4096)]
    spans.extend([(4096, 8195), (8195, 8200)])

    for position in (0, 4095, 4096, 8191):
        assert preprocessor._containing_span(position, spans) == spans[0]
    assert preprocessor._containing_span(8192, spans) == spans[-2]
    assert preprocessor._containing_span(8195, spans) == spans[-1]
    assert preprocessor._containing_span(8200, spans) is None
    lookup = preprocessor._containing_span_cache[id(spans)]
    assert lookup.boundaries is None
    assert lookup.containing_spans is None
    assert lookup.prefix_ends is not None


def test_disjoint_span_lookup_reads_the_current_end():
    preprocessor = MetalPreprocessor()
    spans = [(2, 5), (8, 13), (20, 24)]
    assert preprocessor._containing_span(10, spans) == (8, 13)
    spans[1] = (8, 10)
    assert preprocessor._containing_span(10, spans) is None
    spans[1] = (8, 17)
    assert preprocessor._containing_span(14, spans) == (8, 17)

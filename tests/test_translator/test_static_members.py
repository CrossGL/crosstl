"""Static members of structures, which are constants and not part of a value."""

from __future__ import annotations

import pytest

from tests.test_translator.test_memory_views import _results

SOURCE = """shader M {
    struct Item { static constant uint limit = 7; uint first; uint second; }
    generic<U> struct Limits { static constant U largest = max(); }
    compute { buffer Item* items; void main() { items[1].second = items[0].first + 1; } }
}"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_a_static_member_takes_no_place_in_a_buffer(tmp_path, target):
    (words,) = _results(tmp_path, target, SOURCE, ".cgl", [[4, 0, 0, 0, 0, 0]])
    assert words == [4, 0, 0, 5, 0, 0]

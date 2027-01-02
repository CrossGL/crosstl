"""Check two different incoming flag masks with the same procedural hit."""

import os

import pytest

from .hit_queries import check_packed_query


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_incoming_flags_preserve_both_masks_and_the_masked_miss(tmp_path):
    # Cull-front is clear only in 0x11. Cull-back is clear only in 0x24.
    check_packed_query(
        tmp_path,
        "RayFlags",
        "IncomingRayFlagsKHR",
        bits=(32, 16),
        substitute="HitKind()",
    )

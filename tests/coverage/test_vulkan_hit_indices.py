"""Observe four distinct nonzero indices from a procedural hit."""

import os

import pytest

from .hit_queries import check_packed_query


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name,builtin,bits,substitute",
    [
        ("InstanceID", "InstanceCustomIndexKHR", (2, 1), "InstanceIndex()"),
        ("InstanceIndex", "InstanceId", (2, 1), "InstanceID()"),
        ("GeometryIndex", "RayGeometryIndexKHR", (4, 1), "PrimitiveIndex()"),
        ("PrimitiveIndex", "PrimitiveId", (2, 1), "GeometryIndex()"),
    ],
)
def test_hit_indices_change_with_the_scene(tmp_path, name, builtin, bits, substitute):
    # Each forced bit changes just one of the two scenes.
    check_packed_query(tmp_path, name, builtin, bits=bits, substitute=substitute)

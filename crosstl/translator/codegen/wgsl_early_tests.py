"""Depth and stencil tests before a WGSL fragment shader: ``@early_depth_test(force)`` of naga.

WGSL's specification has no attribute that asks for them. naga, the compiler of wgpu, has ``@early_depth_test(force)``
for SPIR-V's ``EarlyFragmentTests`` and what the other shading languages call it. The output left the request out, so
fragments that fail the depth test could write to buffers and images.

Where nobody can tell the order of the two, the attribute is left out, because a browser refuses it: the shader writes
no buffer or image, discards nothing and returns no depth or coverage.
"""

from __future__ import annotations

import re

from .stage_utils import requests_early_fragment_tests

__all__ = ["EARLY_TESTS", "drop_unseen_early_tests", "early_test_attributes"]

EARLY_TESTS = "@early_depth_test(force)"
_SEEN = re.compile(
    r"\bvar<storage, read_write>|\btexture_storage_\w+<\w+, (?!read>)|\bdiscard;|@builtin\((?:frag_depth|sample_mask)\)"
)


def early_test_attributes(stage_node, stage_name):
    """The attribute of the entry point of ``stage_node``, where it asks for early tests."""
    entry = getattr(stage_node, "entry_point", None)
    if stage_name == "fragment" and requests_early_fragment_tests(entry, stage_node):
        return [EARLY_TESTS]
    return []


def drop_unseen_early_tests(lines) -> None:
    """Remove the attribute from the module ``lines`` that give the same result without it."""
    if not any(EARLY_TESTS in line for line in lines):
        return
    # The coverage mask among the parameters is an input.
    text = "\n".join(
        line.partition(" -> ")[2] if line.startswith("fn ") else line
        for line in "\n".join(lines).split("\n")
    )
    if not _SEEN.search(text):
        lines[:] = [line.replace(f"{EARLY_TESTS}\n", "") for line in lines]

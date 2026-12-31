"""Metal's ``assert``: ``NDEBUG`` leaves it out where its header is included, as in C, and other targets refuse it."""

import pytest

import crosstl
from crosstl.translator.semantics.declared_functions import AssertionUnsupportedError

KERNEL = """using namespace metal;
kernel void run(device int* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    assert(i < 5);
    if (i > 2) assert(values[i] > 0); else values[i] = 1;
    values[i] += 1;
}
"""
HEADER = "#include <metal_stdlib>\n"
OTHERS = ["directx", "opengl", "vulkan", "wgsl", "slang"]


def _translate(tmp_path, source, target, **options):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


@pytest.mark.parametrize("target", OTHERS)
def test_an_assertion_is_refused_by_name(tmp_path, target):
    with pytest.raises(AssertionUnsupportedError, match="NDEBUG"):
        _translate(tmp_path, HEADER + KERNEL, target)


@pytest.mark.parametrize("target", ["metal", *OTHERS])
def test_ndebug_leaves_the_assertions_out(tmp_path, target):
    for code in (
        _translate(tmp_path, HEADER + KERNEL, target, defines={"NDEBUG": "1"}),
        _translate(tmp_path, "#define NDEBUG\n" + HEADER + KERNEL, target),
    ):
        assert "assert" not in code


def test_ndebug_after_the_header_changes_nothing(tmp_path):
    source = HEADER + "#define NDEBUG\n" + KERNEL
    with pytest.raises(AssertionUnsupportedError):
        _translate(tmp_path, source, "directx")

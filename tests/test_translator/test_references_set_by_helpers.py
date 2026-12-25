"""Metal pointers that a helper sets for its caller through a reference, in targets without pointers."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]
PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = """
kernel void {name}(device const float* m [[buffer(0)]], device float* o [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {{
{body}
}}
"""
IN = [float(value) for value in range(1, 9)]

TILE = """
struct Tile { device const float* a; device float* out; uint rows; };
inline bool fill(device const float* m, device float* o, uint i, thread Tile& tile) {
  if (i > 2) { return false; }
  tile.rows = i + 1;
  tile.a = m + i * 2;
  tile.out = &o[i];
  return true;
}
inline void use(thread const Tile& tile) {
  device const float* a = tile.a;
  tile.out[0] = a[1] + 100.0f * float(tile.rows);
}
"""
TILE_BODY = "  Tile tile;\n  if (!fill(m, o, i, tile)) { return; }\n  use(tile);"


@pytest.mark.parametrize("target", TARGETS)
def test_a_helper_sets_the_pointers_of_a_structure(tmp_path, target):
    source = PRELUDE + TILE + KERNEL.format(name="run", body=TILE_BODY)
    buffers = [("f", IN), ("f", [0.0] * 4)]
    values = kernel_values(tmp_path, source, target, buffers, 4)
    assert values[1] == [102.0, 204.0, 306.0, 0.0]


@pytest.mark.parametrize("target", ["directx", "vulkan", "wgsl", "slang"])
def test_two_kernels_share_the_helper(tmp_path, target):
    """Each kernel has buffers of its own, so the structure holds an index into the kernel's own buffer."""
    source = PRELUDE + TILE
    for name in ("run", "again"):
        source += KERNEL.format(name=name, body=TILE_BODY)
    path = tmp_path / "kernels.metal"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    assert "nullptr" not in code


CHAIN = """
inline void inner(device const float* m, uint i, device const float* thread& p) { p = m + i; }
inline void outer(uint i, device const float* m, device const float* thread& p) { inner(m, i, p); p += 1; }
"""
CHAIN_BODY = "  device const float* p;\n  outer(i, m, p);\n  o[i] = *p;"


@pytest.mark.parametrize("target", TARGETS)
def test_a_helper_of_a_helper_sets_the_pointer(tmp_path, target):
    source = PRELUDE + CHAIN + KERNEL.format(name="run", body=CHAIN_BODY)
    buffers = [("f", IN), ("f", [0.0] * 4)]
    assert kernel_values(tmp_path, source, target, buffers, 4)[1] == IN[1:5]


EMPTY = """
struct Views { device const float* a; device float* out; device float* spare; };
inline void use(thread const Views& v, uint i) { v.out[i] = v.a[i] * 2.0f; }
"""


@pytest.mark.parametrize("target", TARGETS)
def test_empty_braces_for_a_pointer_member_are_null(tmp_path, target):
    body = "  const Views views{m, o, {}};\n  use(views, i);"
    source = PRELUDE + EMPTY + KERNEL.format(name="run", body=body)
    buffers = [("f", IN), ("f", [0.0] * 4)]
    values = kernel_values(tmp_path, source, target, buffers, 4)
    assert values[1] == [2.0, 4.0, 6.0, 8.0]

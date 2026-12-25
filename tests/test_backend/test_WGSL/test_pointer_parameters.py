"""WGSL functions that take pointers to storage and workgroup memory work on that memory, not on a copy."""

import pytest

import crosstl
from crosstl.backend.WGSL.wgsl_types import WgslImportError

MODULE = """
struct Bins {{ total: atomic<u32>, bins: array<atomic<u32>, 16>, }}
@group(0) @binding(0) var<storage, read_write> a: Bins;
@group(0) @binding(1) var<storage, read_write> values: array<f32>;
var<workgroup> local_bins: array<atomic<u32>, 16>;
{functions}
@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
{body}
}}
"""


def _translate(tmp_path, functions, body, backend="cgl"):
    path = tmp_path / "module.wgsl"
    path.write_text(MODULE.format(functions=functions, body=body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


COUNT = "fn count(p: ptr<{space}>, i: u32) -> u32 {{ return atomicAdd(&(*p)[i], 1u); }}"


def test_an_atomic_array_is_used_in_place(tmp_path):
    crossgl = _translate(
        tmp_path,
        COUNT.format(space="workgroup, array<atomic<u32>, 16>"),
        "  _ = count(&local_bins, id.x);",
    )
    assert "uint count(uint i) {" in crossgl
    assert "atomicAdd(local_bins[i], 1u)" in crossgl
    assert "count(id.x);" in crossgl
    assert "inout" not in crossgl


def test_indices_of_the_pointer_are_passed(tmp_path):
    crossgl = _translate(
        tmp_path,
        "fn hit(p: ptr<storage, atomic<u32>, read_write>) { atomicAdd(p, 1u); }",
        "  let slot = i32(li);\n  hit(&a.bins[slot]);\n  hit(&a.bins[id.x & 15u]);\n  hit(&a.total);\n  hit(&a.bins[3]);",
    )
    # The same memory shares a function; other memory has its own.
    assert crossgl.count("void hit") == 3
    assert "void hit(uint p_index) {" in crossgl
    assert "bins[p_index], 1u)" in crossgl
    assert "hit(uint(slot));" in crossgl
    assert "bins[3], 1u)" in crossgl


def test_a_pointer_passed_on_reaches_the_variable(tmp_path):
    crossgl = _translate(
        tmp_path,
        "fn inner(p: ptr<storage, array<f32>, read_write>, i: u32) { (*p)[i] = f32(arrayLength(p)); }\n"
        "fn outer(q: ptr<storage, array<f32>, read_write>) { inner(q, 2u); }",
        "  let v = &values;\n  outer(v);",
    )
    assert "values[i] = float(buffer_dimensions(values));" in crossgl
    assert crossgl.index("void inner(") < crossgl.index("void outer(")


def test_a_function_variable_is_still_copied_in_and_out(tmp_path):
    crossgl = _translate(
        tmp_path,
        "fn twice(p: ptr<function, f32>) { *p = *p * 2.0; }",
        "  var x = values[0]; twice(&x); values[1] = x;",
    )
    assert "void twice(inout float p)" in crossgl


def test_a_variable_that_hides_the_memory_is_refused(tmp_path):
    with pytest.raises(WgslImportError, match="hides"):
        _translate(
            tmp_path,
            "fn f(p: ptr<storage, array<f32>, read_write>) { let values = 1.0; (*p)[0] = values; }",
            "  f(&values);",
        )


@pytest.mark.parametrize("backend", ["vulkan", "opengl", "directx", "metal", "slang"])
def test_every_target_takes_the_calls(backend, tmp_path):
    output = _translate(
        tmp_path,
        COUNT.format(space="storage, array<atomic<u32>, 16>, read_write"),
        "  _ = count(&a.bins, li);\n  atomicStore(&local_bins[li], 0u);",
        backend,
    )
    assert output


def test_nested_workgroup_arrays_are_cleared_by_loops(tmp_path):
    path = tmp_path / "module.wgsl"
    path.write_text(
        "var<workgroup> tile: array<array<vec3f, 128>, 4>;\n"
        "@compute @workgroup_size(1) fn main() { tile[0][0] = vec3f(1.0); }"
    )
    crossgl = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "tile[zero_index][zero_index_1] = vec3(0.0);" in crossgl


def test_quantize_to_f16_rounds_each_component(tmp_path):
    crossgl = _translate(
        tmp_path,
        "",
        "  values[0] = quantizeToF16(values[1]) + quantizeToF16(vec3f(values[2])).z;",
    )
    assert "unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x" in crossgl
    assert "vec3 wgsl_round_to_f16_3(vec3 v)" in crossgl

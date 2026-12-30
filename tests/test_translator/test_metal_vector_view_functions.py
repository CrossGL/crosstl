"""Metal functions that take pointers to three-component vectors which a cast makes from other memory."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = (
    "kernel void run(device float* o [[buffer(0)]], const device float* b [[buffer(1)]], "
    "const device packed_float3* v [[buffer(2)]], const device float3* w [[buffer(3)]], "
    "uint id [[thread_position_in_grid]]) {{\n{body}\n}}\n"
)
PACKED = (
    "float3 load(const device packed_float3* p, uint i) { float3 v = p[i]; return v; }\n"
    "float total(const device packed_float3* p, uint i) { float3 v = load(p + 1, i); return v.x + v.y * v.z; }\n"
)
ALIGNED = "float sum(const device float3* p, uint i) { float3 v = p[i]; return v.x + v.y + v.z; }\n"
STEPS = """float walk(const device packed_float3* p, int n) {
  float s = 0;
  const device packed_float3* first = p;
  for (int i = 0; i < n; i++) { s += p->y; p++; }
  return s + first[1].x + (*p).z;
}
"""
STORE = """void put(device packed_float3* p, float3 v, uint i) { p[i] = v; p[i + 1].z = v.x; }
"""
PAIR = """float both(const device packed_float3* a, const device float3* c) {
  return a[1].x * 100 + c[1].x;
}
"""

COMPONENTS = """float mid(const device packed_float3* p, uint i) {
  return ((const device float*)p)[3 * i + 1] + p[i].z;
}
float two(const device packed_float3* p, uint i) {
  const device packed_float3* q = p + 1;
  return mid(q, i) + q->x;
}
void put(device packed_float3* p, float3 v) {
  p[1] = v;
  device uint* words = (device uint*)p;
  words[6] = as_type<uint>(7.0f);
}
"""

FORMS = {
    "cast": (
        PACKED,
        "o[0] = total((const device packed_float3*)b, 1);",
        {0: 6 + 7 * 8},
    ),
    "moved_memory": (
        PACKED,
        "o[0] = total((const device packed_float3*)(b + 1), 0);",
        {0: 34},
    ),
    "local": (
        PACKED,
        "const device packed_float3* q = (const device packed_float3*)b; o[0] = total(q + 1, 0);",
        {0: 6 + 7 * 8},
    ),
    "buffer_too": (
        PACKED,
        "o[0] = total(v, 0); o[1] = total(reinterpret_cast<const device packed_float3*>(b), 0);",
        {0: 103 + 104 * 105, 1: 3 + 4 * 5},
    ),
    "aligned": (
        ALIGNED,
        "o[0] = sum((const device float3*)b, 1); o[1] = sum(w, 1);",
        {0: 4 + 5 + 6, 1: 204 + 205 + 206},
    ),
    "steps": (
        STEPS,
        "o[0] = walk((const device packed_float3*)(b + 2), 2); o[1] = walk(v, 2);",
        {0: (3 + 6) + 5 + 10, 1: (101 + 104) + 103 + 108},
    ),
    "stores": (
        STORE,
        "put((device packed_float3*)(o + 1), float3(7, 8, 9), 1);",
        {4: 7, 5: 8, 6: 9, 9: 7},
    ),
    "one_of_two": (
        PAIR,
        "o[0] = both((const device packed_float3*)b, w); o[1] = both(v, (const device float3*)b);\n"
        "o[2] = both((const device packed_float3*)b, (const device float3*)(b + 1)); o[3] = both(v, w);",
        {0: 300 + 204, 1: 10300 + 4, 2: 300 + 5, 3: 10300 + 204},
    ),
    "components": (
        "",
        "o[0] = ((const device float*)v)[3 * id + 1]; o[1] = ((const device float*)w)[4];\n"
        "const device float* p = (const device float*)(v + 1); o[2] = p[1]; o[3] = v[1].y; o[4] = w[1].y;",
        {0: 101, 1: 204, 2: 104, 3: 104, 4: 205},
    ),
    "components_in_functions": (
        COMPONENTS,
        "o[0] = two(v, 1); put((device packed_float3*)(o + 1), v[2]);",
        {0: 107 + 108 + 103, 4: 106, 5: 107, 6: 108, 7: 7},
    ),
}


def _source(name):
    functions, body, expected = FORMS[name]
    return HEADER + functions + KERNEL.format(body=body), expected


@pytest.mark.parametrize("target", [name for name in VALUE_TARGETS if name != "rust"])
@pytest.mark.parametrize("name", FORMS)
def test_a_cast_pointer_reaches_the_vectors_in_its_memory(tmp_path, name, target):
    source, expected = _source(name)
    buffers = [
        ("f", [0] * 12),
        ("f", range(24)),
        ("f", range(100, 124)),
        ("f", range(200, 224)),
    ]
    values = kernel_values(tmp_path, source, target, buffers, 1, dx_layout=True)[0]
    assert list(values) == [expected.get(index, 0) for index in range(12)]


def test_components_of_a_buffer_that_is_written(tmp_path):
    source = (
        HEADER
        + """void raise(device float3* p, uint i) { device float* c = (device float*)p; c[4 * i + 1] += 10; }
kernel void run(device float3* w [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  raise(w, 1); w[0] = w[1]; w[1].z *= 2; raise(w + 1, id);
}
"""
    )
    for target in ("vulkan", "directx", "opengl", "wgsl", "slang"):
        folder = tmp_path / target
        folder.mkdir()
        values = kernel_values(
            folder, source, target, [("f", range(8))], 1, dx_layout=True
        )[0]
        assert list(values) == [4, 15, 6, 3, 4, 25, 12, 7], target


def test_a_reference_to_a_vector_keeps_the_declared_buffer(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(HEADER + """void add(device float3& p) { p.x += 1; }
kernel void run(device float3* w [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  add(w[id]); ((device float*)w)[id] = 1;
}
""")
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert re.search(r"device float3\s*\*\s*w", output)
    assert "add(w[id])" in output


def test_only_the_call_with_a_cast_gets_the_copy(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(_source("buffer_too")[0])
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    kernel = output[output.index("kernel void") :]
    assert re.search(r"= total\(v, 0\)", kernel)
    assert re.search(r"= total_scalars\(", kernel)
    assert output.count("load_scalars(") == 2


def test_the_copy_gets_a_name_of_its_own(tmp_path):
    source, _ = _source("aligned")
    path = tmp_path / "shader.metal"
    path.write_text(
        source.replace(
            HEADER, HEADER + "float sum_scalars(float x) { return x + 1; }\n"
        )
    )
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "sum_scalars2(" in output

"""Pointers and references that a Metal argument buffer holds.

A member of a structure in ``constant`` memory can point or refer to ``device`` memory (MSL 4.0 section 2.13), which
the shader may write although it cannot write the structure. Every target reads ``constant T& member`` as it reads
``constant T* member``: the host encodes the address of a buffer for both.
"""

import textwrap

import pytest

import crosstl
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

REFERENCES = HEADER + textwrap.dedent("""
    struct Uniforms { float3 scale; float bias; };
    struct Args {
        constant Uniforms& uniforms [[id(0)]];
        device float& total [[id(1)]];
        device float* values [[id(2)]];
        device atomic_uint& hits [[id(3)]];
        uint count [[id(4)]];
    };

    float scaled(constant Uniforms& u, float x) { return x * u.scale.y + u.bias; }
    void add(device float& t, float x) { t += x; }
    float apply(constant Args& a, uint i) { return scaled(a.uniforms, a.values[i]) + a.uniforms.scale.z; }

    kernel void probe(constant Args& args [[buffer(0)]], uint id [[thread_position_in_grid]]) {
        constant Uniforms& uniforms = args.uniforms;
        if (id < args.count) {
            args.values[id] = apply(args, id) + uniforms.bias;
            add(args.total, args.values[id]);
            args.total *= 2.0;
            Uniforms copied = args.uniforms;
            args.values[id] += copied.scale.x;
            atomic_fetch_add_explicit(&args.hits, 1u, memory_order_relaxed);
        }
    }
    """)

POINTERS = (
    REFERENCES.replace(
        "constant Uniforms& uniforms [[", "constant Uniforms* uniforms [["
    )
    .replace("device float& total [[", "device float* total [[")
    .replace("device atomic_uint& hits", "device atomic_uint* hits")
    .replace("args.uniforms", "args.uniforms[0]")
    .replace("a.uniforms", "a.uniforms[0]")
    .replace("args.total", "args.total[0]")
    .replace("args.hits", "args.hits[0]")
)

TARGETS = (
    "directx",
    "opengl",
    "vulkan",
    "wgsl",
    "slang",
    "rust",
    "cuda",
    "hip",
    "mojo",
)


def _translate(tmp_path, source, backend):
    path = tmp_path / "probe.metal"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=backend, source_backend="metal", format_output=False
    )


@pytest.mark.parametrize("backend", TARGETS)
def test_a_reference_member_is_the_first_element_of_a_pointer_member(tmp_path, backend):
    output = _translate(tmp_path, REFERENCES, backend)
    assert output == _translate(tmp_path, POINTERS, backend)
    if backend == "directx":
        assert "StructuredBuffer<Uniforms" in output
        assert "RWStructuredBuffer<float> args_total" in output
        assert "args_total[0] *= 2.0" in output


def test_a_reference_member_keeps_its_name_where_other_structures_share_it(tmp_path):
    source = HEADER + textwrap.dedent("""
        struct Local { float total; };
        struct Args { device float& total; };
        kernel void probe(constant Args& args [[buffer(0)]], uint id [[thread_position_in_grid]]) {
            Local local;
            local.total = 3.0;
            args.total = local.total + 1.0;
        }
        """)
    output = _translate(tmp_path, source, "directx")
    assert "args_total[0] = (local.total + 1.0)" in output
    assert "local.total = 3.0" in output


WRITES = HEADER + textwrap.dedent("""
    struct Mesh {{ uint count; float weight; }};
    struct Args {{
        device float4* points [[id(0)]];
        array<device float*, 4> lanes [[id(1)]];
        device Mesh* meshes [[id(5)]];
        device float& total [[id(6)]];
        device atomic_uint* hits [[id(7)]];
        device const float* weights [[id(8)]];
        uint count [[id(9)]];
    }};
    kernel void probe(constant Args& args [[buffer(0)]], uint id [[thread_position_in_grid]]) {{
        {statement}
    }}
    """)


@pytest.mark.parametrize(
    "statement",
    [
        "args.points[id] = float4(1.0);",
        "args.points[id].x += 2.0;",
        "*args.points = float4(3.0);",
        "args.lanes[2][id] = 4.0;",
        "args.meshes[id].count = 5;",
        "args.total = 6.0;",
    ],
)
def test_metal_writes_through_the_pointers_of_a_constant_structure(tmp_path, statement):
    output = _translate(tmp_path, WRITES.format(statement=statement), "metal")
    assert statement in output


def test_metal_changes_atomics_through_the_pointers_of_a_constant_structure(tmp_path):
    statement = "atomic_fetch_add_explicit(&args.hits[id], 1u, memory_order_relaxed);"
    output = _translate(tmp_path, WRITES.format(statement=statement), "metal")
    assert "atomic_fetch_add_explicit(" in output and "&args.hits[id]" in output


@pytest.mark.parametrize("statement", ["args.weights[id] = 1.0;", "args.count = 2;"])
def test_metal_refuses_writes_to_constant_data(tmp_path, statement):
    with pytest.raises(MetalLoweringRefused, match="'args' cannot be written"):
        _translate(tmp_path, WRITES.format(statement=statement), "metal")


@pytest.mark.parametrize(
    "element", ["device float*", "constant float*", "threadgroup float*"]
)
def test_metal_keeps_the_alignment_of_a_structure_with_pointers(tmp_path, element):
    source = HEADER + textwrap.dedent(f"""
        struct Payload {{ uint head; array<{element}, 0> none; uint tail; }};
        kernel void probe(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {{
            out[id] = alignof(Payload);
        }}
        """)
    assert "alignof(Payload)" in _translate(tmp_path, source, "metal")

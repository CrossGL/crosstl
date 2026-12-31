"""The selected overload supplies the type of each Metal writeback temporary."""

import re
import struct

import pytest

import crosstl
from crosstl.translator import ast
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.refusals import MetalRefusal

from .test_byte_address_buffers import _run_metal

HALF = "__device__ void save(half& dst, float src) { dst = __float2half(src); }"
BFLOAT = "__device__ void save(__nv_bfloat16& dst, float src) { dst = __float2bfloat16(src); }"
KERNEL = """
extern "C" __global__ void update(half *a, __nv_bfloat16 *b, const float *x) {
    unsigned i = threadIdx.x;
    float f = x[i];
    save(a[i + 1], f);
    save(b[(size_t)i * 2 + 1], f);
}
"""


def _translate(tmp_path, suffix, overloads, kernel=KERNEL):
    source = "\n".join((*overloads, kernel))
    if suffix == "hip":
        source = source.replace("__nv_bfloat16", "__hip_bfloat16")
    path = tmp_path / ("overloads." + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("overloads", [(HALF, BFLOAT), (BFLOAT, HALF)])
def test_resolve_the_call_before_copying_in_and_out(tmp_path, suffix, overloads):
    code = _translate(tmp_path, suffix, overloads)
    for name, scalar in (("a", "half"), ("b", "bfloat")):
        assert re.search(
            rf"{scalar} (\w+) = {name}\[(\w+)\];\s+"
            rf"save\(\1, f\);\s+{name}\[\2\] = \1;",
            code,
        )
    assert code.count("uint64_t(i) * 2 + 1") == 1


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_shorter_overload_can_precede_the_reference_pair(tmp_path, suffix):
    code = _translate(
        tmp_path, suffix, ("__device__ void save(float value) {}", HALF, BFLOAT)
    )
    assert re.search(r"half \w+ = a\[", code)
    assert re.search(r"bfloat \w+ = b\[", code)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_reference_overloads_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, (HALF, BFLOAT))
    values = [(i - 32) * 0.125 for i in range(64)]
    values[6:10] = [-0.0, 512.0, -256.0, 2**-14]
    raw = struct.pack("<64f", *values)
    # All values are representable in both formats, with different bit patterns.
    guard = bytes.fromhex("3956")
    half = struct.pack("<64e", *values)
    bfloat = b"".join(struct.pack("<f", x)[2:] + guard for x in values)
    buffers = {
        "a": guard + b"\x55" * len(half) + guard,
        "b": guard + (b"\x55" * 2 + guard) * len(values),
        "x": raw,
    }
    assert _run_metal(code, buffers, threads=64) == dict(
        buffers, a=guard + half + guard, b=guard + bfloat
    )


REFERENCE = (
    "__device__ float alter(float& dst, float src) { dst += src; return dst * 2.0f; }"
)
VALUE = "__device__ float alter(int dst, float src) { return float(dst) + src; }"
MIXED = """
extern "C" __global__ void values(float *arr, const int *ids, float *results) {
    unsigned i = threadIdx.x;
    float a = alter(arr[i + 1], 2.0f);
    float b = alter(ids[i], 4.0f);
    results[i] = a + b;
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("overloads", [(REFERENCE, VALUE), (VALUE, REFERENCE)])
def test_only_the_writable_overload_gets_a_temporary(tmp_path, suffix, overloads):
    code = _translate(tmp_path, suffix, overloads, MIXED)
    assert re.search(
        r"uint (\w+) = i \+ 1;\s+float (\w+) = arr\[\1\];\s+"
        r"float a = alter\(\2, 2\.0\);\s+arr\[\1\] = \2;",
        code,
    )
    assert code.count("i + 1") == 1
    assert "float b = alter(ids[i], 4.0);" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("declaration", ["const float *arr", "unsigned int *arr"])
def test_a_reference_cannot_bind_const_data_or_an_integer_conversion(
    tmp_path, suffix, declaration
):
    source = MIXED.replace("float *arr", declaration)
    code = _translate(tmp_path, suffix, (REFERENCE, VALUE), source)
    assert "alter(arr[i + 1], 2.0)" in code
    assert code.count("arr[") == 1


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_literal_cannot_be_copied_back(tmp_path, suffix):
    source = MIXED.replace(
        "alter(ids[i], 4.0f)", "alter(3.0f, 4.0f) + alter(ids[i], 1.0f)"
    )
    code = _translate(tmp_path, suffix, (REFERENCE, VALUE), source)
    assert "alter(3.0, 4.0)" in code
    assert "3.0 =" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_the_conditional_overload_copies_back_only_in_the_taken_arm(tmp_path, suffix):
    source = MIXED.replace(
        "alter(arr[i + 1], 2.0f)", "i > 0u ? alter(arr[i + 1], 2.0f) : 4.0f"
    )
    code = _translate(tmp_path, suffix, (VALUE, REFERENCE), source)
    assert re.search(
        r"\? \((\w+) = i \+ 1, (\w+) = arr\[\1\], (\w+) = alter\(\2, 2\.0\), "
        r"arr\[\1\] = \2, \3\) : 4\.0",
        code,
    )
    assert code.count("i + 1") == 1


def test_an_out_overload_does_not_copy_in_like_its_inout_neighbor(tmp_path):
    source = tmp_path / "update.cgl"
    source.write_text("""
        shader P {
            buffer float* arr;
            buffer int* ids;
            void alter(out float x) { x = 3.5; }
            void alter(inout int x) { x += 1; }
            compute {
                layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
                void main() { alter(arr[0]); alter(ids[0]); }
            }
        }
    """)
    code = crosstl.translate(str(source), backend="metal", format_output=False)
    assert code.count("arr[") == 1
    assert code.count("ids[") == 2
    assert re.search(r"alter\((\w+)\);\s+arr\[\w+\] = \1;", code)
    assert re.search(
        r"int (\w+) = ids\[(\w+)\];\s+alter\(\1\);\s+ids\[\2\] = \1;", code
    )


@pytest.mark.parametrize("owner", ["constant Store&", "const Store"])
@pytest.mark.parametrize("pointer", ["device", "const device", "constant"])
def test_store_uses_the_pointee_not_the_owners_storage(tmp_path, owner, pointer):
    source = tmp_path / "pointer.cgl"
    source.write_text(f"""
        shader P {{
            struct Store {{ {pointer} float* values; }}
            uniform Store state;
            buffer float* results;
            float alter(inout float dst) {{ dst += 1.0; return dst; }}
            float alter(int dst) {{ return float(dst); }}
            float use({owner} store, uint i) {{ return alter(store.values[i]); }}
            compute {{
                layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
                void main() {{
                    uint i = gl_GlobalInvocationID.x;
                    results[i] = use(state, i) + alter(int(i));
                }}
            }}
        }}
    """)
    code = crosstl.translate(str(source), backend="metal", format_output=False)
    if pointer == "device":
        assert re.search(
            r"float (\w+) = store\.values\[i\];\s+float \w+ = alter\(\1\);\s+"
            r"store\.values\[i\] = \1;",
            code,
        )
    else:
        assert "return alter(store.values[i]);" in code
        assert code.count("store.values[i]") == 1


def test_default_argument_forwarding_uses_the_matching_signature(tmp_path):
    source = tmp_path / "indices.cgl"
    source.write_text("""
        shader P {
            buffer float* arr;
            void update(inout float dst, float n = 1.5) { dst += n; }
            void update(int dst) {}
            compute {
                layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
                void main() { uint i = 0u; update(arr[++i]); update(int(i)); }
            }
        }
    """)
    # The index cannot be evaluated twice or moved ahead of this call.
    with pytest.raises(MetalRefusal, match="must be free of side effects"):
        crosstl.translate(str(source), backend="metal", format_output=False)
    source.write_text(source.read_text().replace("++i", "i + 1"))
    code = crosstl.translate(str(source), backend="metal", format_output=False)
    assert code.count("update(dst, 1.5);") == 1
    assert re.search(
        r"uint (\w+) = i \+ 1;\s+float (\w+) = arr\[\1\];\s+"
        r"update\(\2\);\s+arr\[\1\] = \2;",
        code,
    )
    assert "update(int(i));" in code


def test_with_no_argument_type_the_direction_is_ambiguous():
    generator = MetalCodeGen()
    generator.function_overloads_by_name = {
        "update": [
            ast.FunctionNode(
                "update",
                ast.PrimitiveType("void"),
                [
                    ast.ParameterNode(
                        "x", ast.PrimitiveType(scalar), qualifiers=qualifiers
                    )
                ],
            )
            for scalar, qualifiers in (("float", ["inout"]), ("int", []))
        ]
    }
    call = ast.FunctionCallNode(ast.IdentifierNode("update"), [ast.IdentifierNode("x")])
    with pytest.raises(
        MetalRefusal, match="argument 1 of 'update' requires a reference copy"
    ):
        generator.metal_reference_parameter_qualifier(call, 0)


@pytest.mark.parametrize("suffix", ["cu", "hip", "hlsl"])
def test_mixed_reference_overloads_on_metal(tmp_path, suffix):
    if suffix == "hlsl":
        kernel = """
        RWStructuredBuffer<float> arr : register(u0);
        StructuredBuffer<int> ids : register(t1);
        RWStructuredBuffer<float> results : register(u2);
        float alter(int dst, float src) { return float(dst) + src; }
        float alter(inout float dst, float src) { dst += src; return dst * 2.0; }
        [numthreads(64, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            uint i = tid.x;
            float a = alter(arr[i + 1], 2.0);
            float b = alter(ids[i], 4.0);
            results[i] = a + b;
        }
        """
        code = _translate(tmp_path, suffix, (), kernel)
    else:
        code = _translate(tmp_path, suffix, (VALUE, REFERENCE), MIXED)
    values = [(i - 32) * 0.125 for i in range(64)]
    ids = [i % 13 - 6 for i in range(64)]
    guard = bytes.fromhex("fc215681")
    buffers = {
        "arr": guard + struct.pack("<64f", *values) + guard,
        "ids": struct.pack("<64i", *ids),
        "results": b"\x55" * 256 + guard,
    }
    updated = [x + 2 for x in values]
    results = [x * 2 + i + 4 for x, i in zip(updated, ids)]
    assert _run_metal(code, buffers, threads=64) == dict(
        buffers,
        arr=guard + struct.pack("<64f", *updated) + guard,
        results=struct.pack("<64f", *results) + guard,
    )

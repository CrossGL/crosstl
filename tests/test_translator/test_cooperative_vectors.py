"""Slang's cooperative vectors, which every target gets as structures with an array of the elements."""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.cooperative_vectors import (
    CooperativeVectorUnsupportedError,
)
from tests.test_translator.test_memory_views import _results
from tools.coverage import validators

TARGETS = ["vulkan", "opengl", "directx", "wgsl", "slang"]
PRELUDE = """
RWByteAddressBuffer m;
ByteAddressBuffer ro;
RWStructuredBuffer<float> outp;
StructuredBuffer<float> values;
groupshared float shared[8];
typealias C = CoopVecComponentType;
typealias Four = CoopVec<float, 4>;
"""
KERNEL = '[shader("compute")][numthreads(1, 1, 1)]\nvoid main() {{ {} }}\n'


def _floats(*items):
    return list(
        struct.unpack(f"<{len(items)}I", struct.pack(f"<{len(items)}f", *items))
    )


def _halves(*items):
    packed = struct.pack(f"<{len(items)}e", *items)
    return list(struct.unpack(f"<{len(items) // 2}I", packed))


def _run(tmp_path, target, body, declarations="", written=(0,) * 64):
    """The floats of ``outp`` and the bytes of ``m`` after the kernel ``body``."""
    read = _floats(0.5, -1.5, 2.25, 3.0) + [0] * 12
    read += _halves(*[0.25 * index - 1 for index in range(16)])
    values = _floats(*range(10, 18))
    # slangc keeps unused buffers of bytes with "-preserve-params", and then fails to write them.
    source = PRELUDE + declarations + KERNEL.format("m.Store(252, ro.Load(0));" + body)
    memory, _, outp, _ = _results(
        tmp_path, target, source, ".slang", [list(written), read, [0] * 8, values]
    )
    outp = struct.unpack("<8f", struct.pack("<8I", *outp))
    return list(outp), struct.pack(f"<{len(memory)}I", *memory)


@pytest.mark.parametrize("target", TARGETS)
def test_arithmetic_computes_each_element(tmp_path, target):
    declarations = """
    struct Holder { Four v; }
    CoopVec<T, N> scale<T : __BuiltinFloatingPointType, let N : int>(CoopVec<T, N> x, T s) {
        CoopVec<T, N> r = x;
        for (int i = 0; i < N; ++i)
            r[i] = r[i] * s;
        return r;
    }
    """
    body = """
        Four x = Four.load(ro, 0);
        let y = scale(x, 2.0);
        Holder h;
        h.v = y;
        h.v += x;
        h.v[2] -= 1.0;
        x = 2.0 * -x + h.v / Four(1, 2, 3, 4);
        x = clamp(x, Four(-3.0), Four(0.625));
        for (int i = 0; i < x.getCount(); ++i)
            outp[i] = x[i];
        CoopVec<int, 2> n = CoopVec<int, 2>(7, -7) % CoopVec<int, 2>(4);
        outp[4] = float(n[0]);
        outp[5] = float(n[1]);
        outp[6] = max(y, h.v)[2];
        outp[7] = float(CoopVec<half, 4>(y)[1]);
    """
    outp, _ = _run(tmp_path, target, body, declarations)
    assert outp == pytest.approx([0.5, 0.625, -2.583333, -3, 3, -3, 5.75, -3])


@pytest.mark.parametrize("target", TARGETS)
def test_products_read_matrices_of_every_order(tmp_path, target):
    body = """
        CoopVec<half, 4> h = CoopVec<half, 4>(Four.load(ro, 0));
        Four x = Four(0.5, 0.75, -2.5, -200.0);
        let a = coopVecMatMul<half, 3>(h, C.Float16, ro, 64, C.Float16, CoopVecMatrixLayout.RowMajor, false, 8);
        let b = coopVecMatMulAdd<int, 2>(x, C.SignedInt8, m, 0, C.SignedInt8, m, 16, C.SignedInt32,
                                         CoopVecMatrixLayout.ColumnMajor, false, 4);
        CoopVec<uint, 1> bytes = CoopVec<uint, 1>(0x80FF0102);
        let c = coopVecMatMulPacked<int, 2, 1, uint>(
            bytes, C.SignedInt8Packed, 4, m, 0, C.UnsignedInt8, CoopVecMatrixLayout.RowMajor, true, 4);
        for (int i = 0; i < 3; ++i)
            outp[i] = float(a[i]);
        for (int i = 0; i < 2; ++i) {
            outp[3 + i] = float(b[i]);
            outp[5 + i] = float(c[i]);
        }
    """
    words = [0x04030201, 0xF8F70605, 0x0C0B0A09, 0x100F0E0D, 1000, 2**32 - 1000]
    outp, _ = _run(tmp_path, target, body, written=words + [0] * 10)
    # The input is read as signed bytes: 0, 1, -2 and -128, by rounding to even and saturation.
    rows = [5 - 2 * 9 - 128 * 13 + 1000, 6 - 2 * 10 - 128 * 14 - 1000]
    # The packed bytes are 2, 1, -1 and -128; the transposed matrix has the rows 1, 5, 9, 13 and 2, 6, 10, 14.
    packed = [2 + 5 - 9 - 128 * 13, 4 + 6 - 10 - 128 * 14]
    assert outp[:7] == [-1.25, 3.0, 7.25, *rows, *packed]


@pytest.mark.parametrize("target", TARGETS)
def test_training_adds_to_memory(tmp_path, target):
    body = """
        Four x = Four.load(ro, 0);
        CoopVec<half, 2> h = CoopVec<half, 2>(half(1.5), half(-2.0));
        coopVecOuterProductAccumulate(x, x, m, 0, 16, CoopVecMatrixLayout.RowMajor, C.Float32);
        coopVecOuterProductAccumulate(h, CoopVec<half, 2>(half(1.0), half(3.0)), m, 64, 4,
                                      CoopVecMatrixLayout.ColumnMajor, C.Float16);
        coopVecReduceSumAccumulate(x, m, 80);
        coopVecReduceSumAccumulate(x, m, 80);
        x.store(m, 96);
        h.store(m, 112);
    """
    written = _floats(*[1.0] * 16) + _halves(*[0.5] * 4) + [0] * 14
    _, memory = _run(tmp_path, target, body, written=written)
    x = (0.5, -1.5, 2.25, 3.0)
    outer = [1 + a * b for a in x for b in x]
    assert list(struct.unpack_from("<16f", memory, 0)) == outer
    assert struct.unpack_from("<4e", memory, 64) == (2.0, -1.5, 5.0, -5.5)
    assert struct.unpack_from("<4f", memory, 80) == tuple(2 * item for item in x)
    assert struct.unpack_from("<4f", memory, 96) == x
    assert struct.unpack_from("<2e", memory, 112) == (1.5, -2.0)


@pytest.mark.parametrize("target", TARGETS)
def test_vectors_load_from_arrays(tmp_path, target):
    body = """
        for (int i = 0; i < 8; ++i)
            shared[i] = float(i);
        let a = coopVecLoadGroupshared<4, float, 8>(shared, 16);
        let b = coopVecLoad<4>(values, 16);
        outp[0] = a[1];
        outp[1] = b[3];
    """
    outp, _ = _run(tmp_path, target, body)
    assert outp[:2] == [5.0, 17.0]


GLSL = """#version 460
#extension GL_NV_cooperative_vector : enable
#extension GL_EXT_shader_explicit_arithmetic_types : enable
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer M { uint words[]; } m;
layout(set = 0, binding = 1) readonly buffer R { float32_t values[]; } r;
layout(set = 0, binding = 2) buffer O { float outp[]; };
const int N = 4;
void main() {
    coopvecNV<float32_t, N> x;
    coopVecLoadNV(x, r.values, 0);
    coopvecNV<float, 3> y;
    coopVecMatMulAddNV(y, x, gl_ComponentTypeFloat32NV, r.values, 32, gl_ComponentTypeFloat32NV, m.words, 0,
                       gl_ComponentTypeFloat16NV, 3, N, gl_CooperativeVectorMatrixLayoutRowMajorNV, false, 16);
    outp[0] = y[0];
    outp[1] = y[1];
    outp[2] = y[2];
    coopVecMatMulNV(y, x, gl_ComponentTypeSignedInt8NV, m.words, 16, gl_ComponentTypeUnsignedInt8NV, 3, N,
                    gl_CooperativeVectorMatrixLayoutColumnMajorNV, false, 4);
    y = 2.0 * max(y, coopvecNV<float, 3>(-7.0)) + coopvecNV<float, 3>(1.0);
    outp[3] = y[0];
    outp[4] = y[1];
    outp[5] = float(y.length());
    coopVecOuterProductAccumulateNV(y, y, m.words, 64, 12, gl_CooperativeVectorMatrixLayoutRowMajorNV,
                                    gl_ComponentTypeFloat32NV);
    coopVecReduceSumAccumulateNV(y, m.words, 112);
    coopVecStoreNV(y, m.words, 128);
}
"""


def _module(tmp_path):
    """The SPIR-V assembly that glslang writes for ``GLSL``, without the names of the source."""
    if not (shutil.which("glslangValidator") and shutil.which("spirv-dis")):
        pytest.skip("glslangValidator and spirv-dis are not installed")
    path, module = tmp_path / "module.comp", tmp_path / "module.spv"
    path.write_text(GLSL)
    command = ["glslangValidator", "-V", "--target-env", "vulkan1.3", str(path)]
    built = subprocess.run(
        [*command, "-o", str(module)], capture_output=True, text=True
    )
    if "GL_NV_cooperative_vector" in built.stdout:
        pytest.skip("this glslang does not know cooperative vectors")
    assert built.returncode == 0, built.stdout
    assembly = subprocess.run(
        ["spirv-dis", "--raw-id", str(module)], capture_output=True, text=True
    ).stdout
    lines = assembly.splitlines(keepends=True)
    return "".join(line for line in lines if not re.search(r"Op(Member)?Name ", line))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("language", ["glsl", "spirv"])
def test_vectors_are_read_from_the_extension(tmp_path, language, target):
    source, suffix = GLSL, ".comp"
    if language == "spirv":
        source, suffix = _module(tmp_path), ".spvasm"
    words = _halves(1.0, 2.0, 3.0, 4.0) + [0, 0]
    words += [0x04030201, 0x08070605, 0x0C0B0A09, 0x100F0E0D] + [0] * 32
    matrix = [1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
    read = _floats(0.5, -1.5, 2.25, 3.0, 0, 0, 0, 0, *matrix)
    memory, _, outp = _results(tmp_path, target, source, suffix, [words, read, [0] * 8])
    outp = struct.unpack("<8f", struct.pack("<8I", *outp))
    assert outp[:3] == (1.5, 0.5, 7.25)
    # The input is 0, -2, 2 and 3 as signed bytes.
    first, second = -2 * 5 + 2 * 9 + 3 * 13, -2 * 6 + 2 * 10 + 3 * 14
    y = (2.0 * first + 1, 2.0 * second + 1, 2.0 * (-2 * 7 + 2 * 11 + 3 * 15) + 1)
    assert outp[3:6] == (y[0], y[1], 3.0)
    memory = struct.pack(f"<{len(memory)}I", *memory)
    assert struct.unpack_from("<9f", memory, 64) == tuple(a * b for a in y for b in y)
    assert struct.unpack_from("<3f", memory, 112) == y
    assert struct.unpack_from("<3f", memory, 128) == y


def test_a_layer_is_a_structure_with_a_generic_size(tmp_path):
    declarations = """
    struct Layer<let I : int, let O : int> {
        uint weights;
        uint bias;
        CoopVec<float, O> eval(CoopVec<float, I> x) {
            return coopVecMatMulAdd<float, O>(x, C.Float32, ro, weights, C.Float32, ro, bias, C.Float32,
                                              CoopVecMatrixLayout.RowMajor, false, sizeof(float) * I);
        }
    }
    """
    body = """
        Layer<2, 8> a = { 0, 0 };
        Layer<8, 3> b = { 0, 0 };
        var y = b.eval(max(a.eval(CoopVec<float, 2>(0.5, 1.5)), CoopVec<float, 8>(0.0)));
        outp[0] = y[2];
    """
    path = tmp_path / "source.slang"
    path.write_text(PRELUDE + declarations + KERNEL.format(body))
    for target in ("metal", *TARGETS):
        code = crosstl.translate(str(path), backend=target, format_output=False)
        assert "CoopVec<" not in code
        language = {"vulkan": "spirv", "opengl": "glsl", "directx": "hlsl"}.get(
            target, target
        )
        if validators.available(language):
            verdict = validators.validate(language, code, "compute")
            assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "body, reason",
    [
        (
            "coopVecMatMul<float, 4>(x, C.Float32, ro, 0, C.Float32, CoopVecMatrixLayout.InferencingOptimal, false, 0)",
            "the matrix layout 'InferencingOptimal'",
        ),
        (
            "coopVecMatMul<float, 4>(x, C.Float32, ro, 0, C.FloatE4M3, CoopVecMatrixLayout.RowMajor, false, 4)",
            "the component type 'FloatE4M3'",
        ),
        ("normalize(x)", "the function 'normalize'"),
    ],
)
def test_what_a_loop_cannot_compute_is_refused(tmp_path, body, reason):
    path = tmp_path / "source.slang"
    path.write_text(
        PRELUDE + KERNEL.format(f"Four x = Four(1.0); outp[0] = ({body})[0];")
    )
    with pytest.raises(CooperativeVectorUnsupportedError, match=re.escape(reason)):
        crosstl.translate(str(path), backend="vulkan", format_output=False)

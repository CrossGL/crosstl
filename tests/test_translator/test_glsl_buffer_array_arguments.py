"""GLSL output passes one buffer of a structured-buffer array to a helper.

GLSL declares ``StructuredBuffer<float> bufs[2]`` as an array of blocks, so buffer ``k`` is ``bufs[k].data``. GLSL
has no buffer-typed parameter and no unsized array parameter, so a helper taking a ``StructuredBuffer`` is copied to
read the buffer it is given, as for a single buffer. A constant ``k`` names that buffer in the copy; a run-time ``k``
is a parameter of the copy.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import buffer_array_arguments

CONSTANT_ELEMENTS = """
shader Probe {
    StructuredBuffer<float> bufs[2];
    StructuredBuffer<float> one;
    RWStructuredBuffer<float> outp;
    float first(StructuredBuffer<float> v) { return v[0]; }
    int count(StructuredBuffer<float> v) { return v.length(); }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            outp[0] = first(one) + first(bufs[1]) + float(count(bufs[0])) + float(count(one));
        }
    }
}
"""

HLSL_ELEMENTS = """
StructuredBuffer<float> bufs[2] : register(t0);
RWStructuredBuffer<float> outs[2] : register(u0);
float first(StructuredBuffer<float> v, uint i) { return v[i]; }
void put(RWStructuredBuffer<float> v, uint i, float x) { v[i] = x; }
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    put(outs[1], id.x, first(bufs[0], id.x) + first(bufs[1], id.x));
}
"""

RUNTIME_ELEMENT = """
shader Probe {
    StructuredBuffer<float> bufs[2];
    RWStructuredBuffer<float> outp;
    float first(StructuredBuffer<float> v) { return v[0]; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint k = gl_GlobalInvocationID.x & 1u;
            outp[0] = first(bufs[k]);
        }
    }
}
"""

GLSL_TARGETS = ["opengl", "gles"]


@pytest.mark.parametrize("order", ["buffer_first", "scalar_first"])
def test_same_arity_overload_keeps_the_buffer_call_ambiguous(order):
    overload = "float first(float x) { return x; }"
    before = "compute {" if order == "buffer_first" else "float first("
    source = RUNTIME_ELEMENT.replace(before, overload + "\n    " + before)
    program = Parser(Lexer(source).get_tokens()).parse()

    buffer_array_arguments.pass_buffer_array_indices(program, "opengl")

    assert [fn.name for fn in program.functions] == ["first", "first"]


def test_distinct_arity_can_specialize_without_shadowing_a_user_name():
    source = RUNTIME_ELEMENT.replace(
        "compute {", "float first(float x, float y) { return x + y; } compute {"
    ).replace(
        "outp[0] = first(bufs[k]);",
        "float first_bufs = 2.0; outp[0] = first(bufs[k]) + first(1.0, first_bufs);",
    )
    program = Parser(Lexer(source).get_tokens()).parse()

    buffer_array_arguments.pass_buffer_array_indices(program, "opengl")

    assert "first_bufs_2" in {fn.name for fn in program.functions}
    assert any(
        fn.name == "first" and len(fn.parameters) == 2 for fn in program.functions
    )


def test_unused_buffer_helper_skips_whole_program_name_walks(monkeypatch):
    source = RUNTIME_ELEMENT.replace("first(bufs[k])", "bufs[k][0]")
    program = Parser(Lexer(source).get_tokens()).parse()

    def unexpected(*args):
        pytest.fail("no helper to copy or drop")

    monkeypatch.setattr(buffer_array_arguments, "declared_names", unexpected)
    monkeypatch.setattr(buffer_array_arguments, "read_names", unexpected)
    monkeypatch.setattr(A.BlockNode, "walk", unexpected)
    buffer_array_arguments.pass_buffer_array_indices(program, "opengl")
    assert [fn.name for fn in program.functions] == ["first"]


def _translate(tmp_path, name, source, target):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target)


def _validate(tmp_path, code, *flags):
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    shader = tmp_path / "probe.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [glslang, *flags, str(shader)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_constant_buffer_array_element_specializes_the_helper(tmp_path, target):
    code = _translate(tmp_path, "probe.cgl", CONSTANT_ELEMENTS, target)

    assert "float v[]" not in code
    assert "return bufs[1].data[v_offset];" in code
    assert "bufs[0].data.length()" in code
    assert "return one[v_offset];" in code
    assert "first(bufs" not in code and "count(bufs" not in code
    _validate(tmp_path, code)


def test_constant_buffer_array_element_validates_for_vulkan(tmp_path):
    code = _translate(tmp_path, "probe.cgl", CONSTANT_ELEMENTS, "opengl")

    _validate(tmp_path, code, "-V", "-o", str(tmp_path / "probe.spv"))


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_hlsl_buffer_array_elements_read_and_write_through_helpers(tmp_path, target):
    code = _translate(tmp_path, "probe.hlsl", HLSL_ELEMENTS, target)

    assert "bufs[0].data[(v_offset + int(i))]" in code
    assert "bufs[1].data[(v_offset + int(i))]" in code
    assert "outs[1].data[(v_offset + int(i))] = x;" in code
    _validate(tmp_path, code)


@pytest.mark.parametrize("target", GLSL_TARGETS)
def test_runtime_buffer_array_element_argument_passes_its_number(tmp_path, target):
    code = _translate(tmp_path, "probe.cgl", RUNTIME_ELEMENT, target)

    assert "first_bufs(k)" in code
    assert "float first(" not in code
    _validate(tmp_path, code)


PACKED_ELEMENT = """
shader Probe {
    RWStructuredBuffer<uint16_t> counts[2] @ binding(3);
    RWStructuredBuffer<uint> outp @ binding(0);
    uint16_t readOne(RWStructuredBuffer<uint16_t> localCounts, uint index) {
        return buffer_load(localCounts, index);
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() { outp[0] = uint(readOne(counts[1], 0u)); }
    }
}
"""


def test_packed_16_bit_buffer_array_element_reads_its_words(tmp_path):
    code = _translate(tmp_path, "probe.cgl", PACKED_ELEMENT, "opengl")

    assert "uint localCounts[]" not in code
    assert "bitfieldExtract(counts[1].data[(localCounts_offset + int(index))]" in code
    _validate(tmp_path, code)

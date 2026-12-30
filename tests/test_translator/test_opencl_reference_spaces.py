"""OpenCL C devices without generic pointers still accept single-space reference calls."""

import subprocess

import pytest

import crosstl
from tools.coverage import validators

_ES = """#version 320 es
precision highp float;
precision highp int;
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer Inputs { int src[]; };
layout(std430, binding = 1) buffer Outputs { float dst[]; };
void grow(inout float x, int k) { x = x * 2.0 + float(k); }
void main() {
    uint i = gl_GlobalInvocationID.x;
    dst[i] = float(src[i]) * 0.5;
    grow(dst[i], src[i]);
    grow(dst[i], 3);
}
"""

_PROGRAM = """shader Probe { compute {
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    buffer uint* words;
    shared uint localWords[4];
    volatile buffer uint* v;
    buffer uvec4* vecs;
    void bump(inout uint x, out uint y) { x += 1u; y = x; }
    void main() { uint i = gl_GlobalInvocationID.x; uint s = i; %s }
} }"""


def _opencl(tmp_path, source, language="cgl", saved=False):
    path = tmp_path / ("test.cgl" if language == "cgl" else "test.comp")
    path.write_text(source, encoding="utf-8")
    if saved:
        hub = crosstl.translate(
            str(path), backend="cgl", source_backend=language, format_output=False
        )
        return _opencl(tmp_path, hub)
    code = crosstl.translate(
        str(path), backend="opencl", source_backend=language, format_output=False
    )
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code, "compute")
        assert verdict.accepted, verdict.log
    return code


def _without_generic_addresses(code):
    if validators.available("opencl"):
        # Pipes and device enqueue require the optional generic address space.
        result = subprocess.run(
            [
                *validators.command("clang"),
                "-x",
                "cl",
                f"-cl-std={validators.OPENCL_STANDARD}",
                "-target",
                validators.OPENCL_TARGET,
                "-Xclang",
                "-finclude-default-header",
                "-Xclang",
                "-cl-ext=-__opencl_c_generic_address_space,-__opencl_c_pipes,-__opencl_c_device_enqueue",
                "-fsyntax-only",
                "-",
            ],
            input=code,
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("saved", [False, True])
def test_buffer_element_reference_is_global_in_both_declarations(tmp_path, saved):
    code = _opencl(tmp_path, _ES, "glsl-es", saved)
    assert code.count("void grow(__global float* x, int k)") == 2
    assert code.count("grow(&outputs[i],") == 2
    _without_generic_addresses(code)


def test_out_and_inout_are_inferred_independently(tmp_path):
    code = _opencl(tmp_path, _PROGRAM % "bump(words[i++], localWords[0]);")
    assert code.count("void bump(__global uint* x, __local uint* y)") == 2
    assert "bump(&words[(i++)], &localWords[0])" in code
    assert code.count("i++") == 1
    _without_generic_addresses(code)


def test_aliases_still_use_the_original_storage(tmp_path):
    code = _opencl(tmp_path, _PROGRAM % "bump(words[i], words[i]);")
    assert code.count("void bump(__global uint* x, __global uint* y)") == 2
    assert "bump(&words[i], &words[i])" in code
    assert "restrict" not in code
    _without_generic_addresses(code)


@pytest.mark.parametrize("other", ["s", "localWords[0]", "v[i]", "vecs[i].x"])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_or_copied_arguments_keep_the_generic_parameter(tmp_path, other, reverse):
    # Volatile accesses and vector lanes go through a private temporary.
    calls = ["bump(words[i], words[i]);", f"bump({other}, words[i]);"]
    if reverse:
        calls.reverse()
    code = _opencl(tmp_path, _PROGRAM % " ".join(calls))
    assert code.count("void bump(uint* x, __global uint* y)") == 2
    if other in ("v[i]", "vecs[i].x"):
        assert "bump(&cgl_argument" in code


def test_private_temporaries_need_no_generic_address_support(tmp_path):
    code = _opencl(tmp_path, _PROGRAM % "bump(vecs[i].x, s); bump(v[i], s);")
    assert code.count("void bump(uint* x, uint* y)") == 2
    _without_generic_addresses(code)


def test_a_library_keeps_its_external_reference_contract(tmp_path):
    source = """shader Library {
        void grow(inout uint x) { x += 1u; }
        void caller(buffer uint* words) { grow(words[0]); }
    }"""
    code = _opencl(tmp_path, source)
    assert code.count("void grow(uint* x)") == 2
    assert "grow(&words[0]);" in code


def test_buffer_elements_remain_read_only_when_used_as_arguments(tmp_path):
    source = _ES.replace("buffer Outputs", "readonly buffer Outputs").replace(
        "dst[i] = float(src[i]) * 0.5;", ""
    )
    with pytest.raises(ValueError, match="read-only"):
        _opencl(tmp_path, source, "glsl-es")

"""OpenCL C devices without generic pointers still accept single-space reference calls."""

import subprocess
from pathlib import Path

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
    assert "uint index_0 = (i++);" in code
    assert "bump(&words[index_0], &localWords[0])" in code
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


@pytest.mark.parametrize("reverse", [False, True])
def test_workgroup_capture_keeps_both_calls_private(tmp_path, reverse):
    program = _PROGRAM.replace(
        "void main()",
        """
        shared uint other[4];
        void grow(inout uint x) { localWords[0] = 3u; x += 1u; }
        void forward(inout uint y) { grow(y); }
        void main()""",
    )
    calls = ["grow(localWords[0]);", "grow(other[0]);", "forward(other[0]);"]
    if reverse:
        calls.reverse()
    code = _opencl(
        tmp_path, program % ("localWords[0] = s; other[0] = s; " + " ".join(calls))
    )
    assert code.count("grow(&cgl_argument") == 2
    assert "forward(&cgl_argument" in code
    _without_generic_addresses(code)


@pytest.mark.parametrize(
    ("kind", "member", "initial"),
    [("Pair", ".value", "Pair(3.0)"), ("mat2", "[0][0]", "mat2(3.0)")],
)
def test_aggregate_values_and_explicit_shared_references_keep_their_modes(
    tmp_path, kind, member, initial
):
    code = _opencl(
        tmp_path,
        f"""shader Probe {{
            struct Pair {{ float value; }};
            compute {{
                layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
                buffer float* result;
                shared {kind} cells[1];
                float readBefore({kind} p) {{ cells[0]{member} = 5.0; return p{member}; }}
                void direct(inout shared {kind} p) {{ cells[0]{member} = 7.0; p{member} += 1.0; }}
                void main() {{
                    cells[0] = {initial};
                    result[0] = readBefore(cells[0]);
                    direct(cells[0]);
                    result[1] = cells[0]{member};
                }}
            }}
        }}""",
    )
    assert "readBefore(cells[0], cells)" in code
    assert "direct(&cells[0], cells)" in code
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


_CHAIN = _ES.replace("grow(inout", "step1(inout").replace(
    "void main()",
    """
void mid(inout float y, int a) { step1(y, a); }
void grow(inout float t, int h) { mid(t, h); }
void main()""",
)


@pytest.mark.parametrize("saved", [False, True])
def test_two_forwarding_calls_keep_the_buffer_address(tmp_path, saved):
    code = _opencl(tmp_path, _CHAIN, "glsl-es", saved)
    for name, parameter in (("grow", "t"), ("mid", "y"), ("step1", "x")):
        assert code.count(f"void {name}(__global float* {parameter},") == 2
    assert "mid(&(*t), h)" in code
    assert "step1(&(*y), a)" in code
    _without_generic_addresses(code)


def test_forwarded_arguments_follow_the_actual_parameter(tmp_path):
    source = _PROGRAM.replace(
        "void main()",
        """
    void forward(out uint dst, inout uint src) { bump(src, dst); }
    void main()""",
    )
    code = _opencl(tmp_path, source % "forward(localWords[0], words[i++]);")
    assert code.count("void forward(__local uint* dst, __global uint* src)") == 2
    assert code.count("void bump(__global uint* x, __local uint* y)") == 2
    assert code.count("i++") == 1
    _without_generic_addresses(code)


@pytest.mark.parametrize("extra", ["grow", "mid", "step1"])
def test_mixed_reference_stays_generic_downstream_only(tmp_path, extra):
    source = _CHAIN.replace(
        "grow(dst[i], 3);", f"float p = dst[i]; {extra}(p, 3); dst[i] = p;"
    )
    code = _opencl(tmp_path, source, "glsl-es")
    space = "__global "
    for name in ("grow", "mid", "step1"):
        if name == extra:
            space = ""
        assert code.count(f"void {name}({space}float*") == 2


def test_private_local_shadowing_a_parameter_does_not_forward_it(tmp_path):
    source = _CHAIN.replace("mid(t, h);", "if (h > 0) { float t = 1.0; mid(t, h); }")
    code = _opencl(tmp_path, source, "glsl-es")
    assert code.count("void grow(__global float* t,") == 2
    assert code.count("void mid(float* y,") == 2
    assert code.count("void step1(float* x,") == 2
    _without_generic_addresses(code)


def test_uncalled_forwarder_cannot_promise_a_global_address(tmp_path):
    # The unused helper's definition must still type check.
    source = _CHAIN.replace(
        "void main()", "void unused(inout float z) { step1(z, 5); }\nvoid main()"
    )
    code = _opencl(tmp_path, source, "glsl-es")
    assert code.count("void unused(float* z)") == 2
    assert code.count("void mid(__global float* y,") == 2
    assert code.count("void step1(float* x,") == 2


@pytest.mark.parametrize("second", ["words[i]", "s", "localWords[1]"])
def test_all_forwarding_paths_must_agree_before_specializing(tmp_path, second):
    source = _PROGRAM.replace(
        "    void bump",
        """
    void left(inout uint r) { join2(r); }
    void join2(inout uint z) { uint sink; bump(z, sink); }
    void right(inout uint r) { join2(r); }
    void bump""",
    )
    code = _opencl(tmp_path, source % f"left(words[i]); right({second});")
    space = "__global " if second == "words[i]" else ""
    assert code.count(f"void join2({space}uint* z)") == 2
    assert code.count(f"void bump({space}uint* x, uint* y)") == 2
    if space:
        _without_generic_addresses(code)


@pytest.mark.parametrize("language", ["hlsl", "glsl"])
def test_sdk_reduction_helpers_read_shared_storage_in_place(tmp_path, language):
    fixture = (
        Path(__file__).resolve().parents[2]
        / "demos/open-source-porting/cases/opencl-sdk-reduce/crosstl-out"
    )
    path = fixture / (
        "directx/reduce.hlsl" if language == "hlsl" else "opengl/reduce.glsl"
    )
    code = _opencl(tmp_path, path.read_text(encoding="utf-8"), language)
    assert code.count("int read_local(__local const int ") == 2
    assert code.count("read_local(shared_, valid_count,") == 2
    assert "cgl_i0" not in code
    _without_generic_addresses(code)


_ARRAYS = _PROGRAM.replace(
    "    void bump",
    """    uint first(uint data[4]) { return data[0]; }
    uint forward(uint values[4]) { return first(values); }
    void bump""",
)


def test_a_forwarded_shared_array_stays_local(tmp_path):
    code = _opencl(
        tmp_path, _ARRAYS % "localWords[0] = i; words[i] = forward(localWords);"
    )
    assert code.count("uint forward(__local const uint values[4])") == 2
    assert code.count("uint first(__local const uint data[4])") == 2
    _without_generic_addresses(code)


def test_private_array_values_keep_their_existing_declarations(tmp_path):
    code = _opencl(tmp_path, _ARRAYS % "uint a[4]; a[0] = i; words[i] = forward(a);")
    assert code.count("uint forward(uint values[4])") == 2
    assert code.count("uint first(uint data[4])") == 2
    _without_generic_addresses(code)


def test_a_written_shared_array_value_is_forwarded_from_a_private_copy(tmp_path):
    program = _ARRAYS.replace(
        "return first(values);", "values[0] += 1u; return first(values);"
    )
    code = _opencl(
        tmp_path,
        program
        % "for (int j = 0; j < 4; ++j) localWords[j] = i; words[i] = forward(localWords) + localWords[0];",
    )
    assert code.count("uint forward(__local const uint values_value[4])") == 2
    assert "uint values[4];" in code
    assert "values[cgl_i0] = values_value[cgl_i0];" in code
    assert code.count("uint first(uint data[4])") == 2
    _without_generic_addresses(code)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_and_private_arrays_use_the_generic_space_only_where_mixed(
    tmp_path, reverse
):
    calls = ["forward(localWords)", "first(a)"]
    if reverse:
        calls.reverse()
    code = _opencl(
        tmp_path,
        _ARRAYS
        % (
            "uint a[4]; a[0] = i; localWords[0] = i; words[i] = "
            + " + ".join(calls)
            + ";"
        ),
    )
    assert code.count("uint forward(__local const uint values[4])") == 2
    assert code.count("uint first(__generic const uint data[4])") == 2


@pytest.mark.parametrize(
    ("helper", "call"),
    [
        (
            "uint read(uint a[4], inout uint y) { y += 3u; return a[0]; }",
            "read(localWords, localWords[0])",
        ),
        (
            "uint read(uint a[4]) { localWords[0] += 3u; return a[0]; }",
            "read(localWords)",
        ),
        (
            "uint captured(uint v[4]) { localWords[0] += 3u; return v[0]; }"
            "uint read(uint a[4]) { return captured(a); }",
            "read(localWords)",
        ),
        (
            "void write(inout uint v[4]) { v[0] += 3u; }"
            "uint read(uint a[4]) { write(a); return a[0]; }",
            "read(localWords)",
        ),
    ],
)
def test_do_not_borrow_shared_array_values_that_can_be_overwritten(
    tmp_path, helper, call
):
    program = _PROGRAM.replace("    void bump", helper + "\n    void bump")
    with pytest.raises(ValueError, match="shared array .* may alias a write"):
        _opencl(tmp_path, program % f"localWords[0] = i; words[i] = {call};")


def test_two_shared_array_arguments_change_only_the_private_copy(tmp_path):
    program = _PROGRAM.replace(
        "    void bump",
        "uint combine(uint a[4], uint b[4]) { a[0] += 1u; return a[0] + b[0]; }\n    void bump",
    )
    code = _opencl(
        tmp_path,
        program
        % "for (int j = 0; j < 4; ++j) localWords[j] = i; words[i] = combine(localWords, localWords);",
    )
    assert (
        code.count(
            "uint combine(__local const uint a_value[4], __local const uint b[4])"
        )
        == 2
    )
    assert "a[cgl_i0] = a_value[cgl_i0];" in code
    _without_generic_addresses(code)

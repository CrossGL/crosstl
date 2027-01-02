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


@pytest.mark.parametrize("reverse", [False, True])
def test_buffer_capture_keeps_both_calls_private(tmp_path, reverse):
    program = _PROGRAM.replace(
        "void main()",
        """
        buffer uint* other;
        void grow(inout uint x, uint i) { words[i] = 3u; x += 1u; }
        void forward(inout uint y, uint i) { grow(y, i); }
        void main()""",
    )
    calls = ["grow(words[i++], 0u);", "grow(other[0], 0u);", "forward(words[0], 0u);"]
    if reverse:
        calls.reverse()
    code = _opencl(tmp_path, program % " ".join(calls))
    assert code.count("grow(&cgl_argument") == 2
    assert "forward(&cgl_argument" in code
    assert code.count("i++") == 1
    _without_generic_addresses(code)


@pytest.mark.parametrize(
    ("kind", "member"), [("vec2", ".x"), ("Pair", ".lo"), ("mat2", "[0][0]")]
)
def test_captured_buffer_keeps_composite_argument_private(tmp_path, kind, member):
    code = _opencl(
        tmp_path,
        f"""#version 450
        layout(local_size_x=1) in;
        struct Pair {{ float lo; float hi; }};
        layout(std430, binding=0) buffer Output {{ {kind} v[]; }};
        void grow(inout {kind} p, uint i) {{
            v[i]{member} = 3.0;
            p{member} += 1.0;
        }}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            grow(v[i], i);
        }}""",
        "opengl",
    )
    assert "grow(&cgl_argument" in code
    assert "*cgl_address0 = cgl_argument" in code
    _without_generic_addresses(code)


@pytest.mark.parametrize("qualifier", ["device", "storage", "buffer"])
def test_explicit_buffer_reference_keeps_its_address(tmp_path, qualifier):
    program = _PROGRAM.replace(
        "void main()",
        f"""
        void grow(inout {qualifier} uint x) {{ words[0] = 3u; x += 1u; }}
        void main()""",
    )
    code = _opencl(tmp_path, program % "grow(words[0]);")
    assert code.count("void grow(__global uint* x, __global uint* words)") == 2
    assert "grow(&words[0], words);" in code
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


def test_private_captured_array_reads_and_writes_only_its_parameter_mode(tmp_path):
    code = _opencl(
        tmp_path,
        """#version 450
        layout(local_size_x=1) in;
        layout(std430, binding=0) buffer Output { int result[]; };
        int slots[2];
        void reset() { slots[0] = 3; }
        int readFirst(int p[2]) { reset(); return p[0]; }
        void writeBoth(out int p[2]) { p[1] = 5; p[0] = slots[1]; }
        int change(inout int p[2]) { reset(); p[0] += 1; return slots[0]; }
        void nested() { result[1] = change(slots); }
        void main() {
            slots[0] = 1; slots[1] = 2;
            result[0] = readFirst(slots);
            writeBoth(slots);
            nested();
            result[2] = slots[0];
        }""",
        "opengl",
    )
    copy = "cgl_copy_argument_2_int"
    assert code.count("void " + copy + "(") == 1
    assert code.count(copy + "(cgl_argument") == 2  # in and inout
    assert code.count(copy + "(cgl_address") == 2  # out and inout
    assert "readFirst(cgl_argument" in code
    assert "writeBoth(cgl_argument" in code
    assert " = change(cgl_argument" in code
    assert "= &slots" not in code
    _without_generic_addresses(code)


def test_captured_subarray_uses_one_index_and_preserves_the_row_type(tmp_path):
    code = _opencl(
        tmp_path,
        """#version 450
        layout(local_size_x=1) in;
        layout(std430, binding=0) buffer Output { int result[]; };
        int slots[2][2];
        void change(inout int p[2]) { slots[0][0] = 3; p[0] += 1; }
        void grid(inout int p[2][2]) { slots[0][0] = 5; p[1][1] += 2; }
        void main() {
            slots[0][0] = 1; slots[0][1] = 2;
            slots[1][0] = 3; slots[1][1] = 4;
            int k = 0;
            change(slots[k++]);
            grid(slots);
            result[0] = slots[0][0] + slots[1][1] + k;
        }""",
        "opengl",
    )
    assert code.count("= slots[cgl_result") == 1
    assert code.count("postinc(&k)") == 1
    assert "grid(cgl_argument" in code
    assert "dst[cgl_i0][cgl_i1] = src[cgl_i0][cgl_i1]" in code
    assert "int __private (*cgl_address" in code
    _without_generic_addresses(code)


def test_explicit_shared_array_reference_keeps_the_actual_address(tmp_path):
    program = _PROGRAM.replace(
        "    void bump",
        "    void direct(inout shared uint p[4]) { localWords[0] = 7u; p[0] += 1u; }\n    void bump",
    )
    code = _opencl(
        tmp_path,
        program % "localWords[0] = s; direct(localWords); words[i] = localWords[0];",
    )
    assert "direct(localWords, localWords)" in code
    assert "cgl_copy_argument" not in code
    _without_generic_addresses(code)


def test_array_capture_does_not_change_the_pointee_address_space(tmp_path):
    code = _opencl(
        tmp_path,
        """shader Probe {
            ptr<int> slots[2];
            compute {
                layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
                buffer uint* words;
                void swapPair(inout ptr<int> p[2]) { slots[0] = p[1]; p[1] = p[0]; }
                void main() { swapPair(slots); words[0] = 1u; }
            }
        }""",
    )
    assert "int* __private (*cgl_address" in code
    assert "swapPair(cgl_argument" in code
    _without_generic_addresses(code)


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize(
    ("argument", "copy_input"),
    [("slots[0]", True), ("slots[1]", False), ("slots[k]", True)],
)
def test_private_array_input_is_separate_only_for_a_possible_overlapping_row(
    tmp_path, saved, argument, copy_input
):
    code = _opencl(
        tmp_path,
        f"""#version 450
        layout(local_size_x=1) in;
        layout(std430, binding=0) buffer Output {{ int result[]; }};
        int update(int p[2], inout int q[2]) {{ q[0] = 5; return p[0]; }}
        void main() {{
            int slots[2][2];
            slots[0][0] = 1; slots[0][1] = 2;
            slots[1][0] = 3; slots[1][1] = 4;
            uint k = gl_GlobalInvocationID.x & 1u;
            result[0] = update(slots[0], {argument});
        }}""",
        "opengl",
        saved=saved,
    )
    if copy_input:
        assert "update(cgl_argument" in code
        assert "= slots[" not in code
    else:
        assert "update(slots[0], slots[1])" in code
        assert "cgl_copy_argument" not in code
    _without_generic_addresses(code)


def test_read_only_arrays_and_unrelated_outputs_stay_direct(tmp_path):
    program = _PROGRAM.replace(
        "    void bump",
        """
        uint readBoth(uint p[2], uint q[2]) { return p[0] + q[1]; }
        uint update(uint p[2], out uint q) { q = 5u; return p[0]; }
        void bump""",
    )
    code = _opencl(
        tmp_path,
        program % """uint arr[2]; arr[0] = i; arr[1] = i + 1u;
        words[i] = readBoth(arr, arr) + update(arr, s);""",
    )
    assert "readBoth(arr, arr)" in code
    assert "update(arr, &s)" in code
    assert "cgl_copy_argument" not in code
    _without_generic_addresses(code)


@pytest.mark.parametrize("saved", [False, True])
def test_forwarded_array_is_copied_before_the_first_read(tmp_path, saved):
    code = _opencl(
        tmp_path,
        """#version 450
        layout(local_size_x=1) in;
        layout(std430, binding=0) buffer Output { int result[]; };
        void writeOne(out int q) { q = 7; }
        int readBoth(int p[2], int p_value) {
            int before = p[0];
            writeOne(p[0]);
            return before + p[0] + p_value;
        }
        void main() {
            int row[2]; row[0] = 1; row[1] = 2;
            result[0] = readBoth(row, 3);
            result[1] = row[0];
        }""",
        "opengl",
        saved=saved,
    )
    assert code.count("int readBoth(int p_value_[2], int p_value)") == 2
    assert code.index("p[cgl_i0] = p_value_[cgl_i0]") < code.index("before = p[0]")
    assert "writeOne(&p[0])" in code
    _without_generic_addresses(code)


def test_nested_write_uses_the_inner_binding_only(tmp_path):
    code = _opencl(
        tmp_path,
        """#version 450
        layout(local_size_x=1) in;
        layout(std430, binding=0) buffer Output { int result[]; };
        void writeOne(out int q) { q = 7; }
        int readOuter(int p[2]) {
            int value = p[0];
            { int p[2]; writeOne(p[0]); value += p[0]; }
            return value + p[1];
        }
        void main() {
            int row[2]; row[0] = 1; row[1] = 2;
            result[0] = readOuter(row);
        }""",
        "opengl",
    )
    assert code.count("int readOuter(int p[2])") == 2
    assert "cgl_i0" not in code
    _without_generic_addresses(code)


def test_forwarded_input_and_output_keep_their_own_values(tmp_path):
    program = _PROGRAM.replace(
        "    void bump",
        """
        uint change(uint p[2], inout uint q[2]) { q[0] = 7u; return p[0]; }
        uint wrapper(uint data[2]) {
            uint before = change(data, data);
            return before + data[0];
        }
        void bump""",
    )
    code = _opencl(
        tmp_path,
        program
        % "uint arr[2]; arr[0] = i; arr[1] = 0u; words[i] = wrapper(arr) + arr[0];",
    )
    assert code.count("uint wrapper(uint data_value[2])") == 2
    assert "data[cgl_i0] = data_value[cgl_i0];" in code
    assert "change(cgl_argument" in code
    _without_generic_addresses(code)


@pytest.mark.parametrize(
    ("declaration", "read"),
    [
        ("int p_value(int n) { return n; }", "return p_value(p[0]);"),
        ("struct p_value { int n; };", "p_value v = p_value(p[0]); return v.n;"),
    ],
)
def test_hidden_array_parameter_keeps_function_and_type_visible(
    tmp_path, declaration, read
):
    code = _opencl(
        tmp_path,
        f"""#version 450
        layout(local_size_x=1) in;
        layout(std430, binding=0) buffer Output {{ int result[]; }};
        {declaration}
        void writeOne(out int q) {{ q = 7; }}
        int reader(int p[2]) {{ writeOne(p[0]); {read} }}
        void main() {{
            int row[2]; row[0] = 1; row[1] = 2;
            result[0] = reader(row);
        }}""",
        "opengl",
    )
    assert code.count("int reader(int p_value_[2])") == 2
    _without_generic_addresses(code)


@pytest.mark.parametrize("saved", [False, True])
def test_buffer_array_copy_preserves_qualifiers_and_index(tmp_path, saved):
    code = _opencl(
        tmp_path,
        """#version 450
        layout(local_size_x=1) in;
        struct Slot { int p[2]; };
        layout(std430, binding=0) readonly volatile buffer Inp { Slot a[]; };
        layout(std430, binding=1) buffer Outp { Slot b[]; };
        int readValue(int q[2]) { return q[0]; }
        void grow(inout int q[2], int x) { q[1] += x; }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            int x = readValue(a[i].p);
            grow(b[i++].p, x);
        }""",
        "opengl",
        saved=saved,
    )
    assert "__global const volatile int src[2]" in code
    assert "__global int dst[2]" in code
    assert (
        "#if defined(POCL_DEVICE_ADDRESS_BITS) && defined(__clang__)\n"
        "__attribute__((noinline))\n#endif\nvoid cgl_store_argument_2_int" in code
    )
    assert code.count("__attribute__((noinline))") == 1
    assert code.count("i++") == 1
    _without_generic_addresses(code)


@pytest.mark.parametrize("qualifier", ["device", "storage"])
def test_explicit_pointer_to_buffer_member_stays_direct(tmp_path, qualifier):
    code = _opencl(
        tmp_path,
        f"""shader Program {{
            struct Cell {{ int p[2]; }};
            compute {{
                layout(local_size_x=1, local_size_y=1, local_size_z=1) in;
                buffer Cell* result;
                void change(inout {qualifier} int p[2]) {{ p[0] = 5; }}
                void main() {{ change(result[0].p); }}
            }}
        }}""",
    )
    assert "change(result[0].p)" in code
    _without_generic_addresses(code)


@pytest.mark.parametrize(
    ("access", "reason"),
    [("readonly", "read-only"), ("volatile", "discard volatile")],
)
def test_buffer_array_write_cannot_bypass_qualifiers(tmp_path, access, reason):
    with pytest.raises(ValueError, match=reason):
        _opencl(
            tmp_path,
            f"""#version 450
            layout(local_size_x=1) in;
            struct Cell {{ int p[2]; }};
            layout(std430, binding=0) {access} buffer Output {{ Cell a[]; }};
            void setValue(inout int p[2]) {{ p[0] = 5; }}
            void main() {{ setValue(a[0].p); }}""",
            "opengl",
        )

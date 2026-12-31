"""Distinguish volatile accesses from the no-alias contract of a storage binding."""

import re
import subprocess

import pytest

import crosstl
from tools.coverage import validators

_BUFFERS = """#version 320 es
precision highp float;
precision highp int;
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) restrict readonly volatile buffer B0 { uint fin[]; };
layout(std430, binding = 1) restrict volatile buffer B1 { uint outp[]; };
layout(std430, binding = 2) buffer B2 { uint trace[]; };
"""
_REPEATED = _BUFFERS + """
uint read_input(uint i) { return fin[i]; }
uint twice(uint i) { return read_input(i) + read_input(i); }
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint x = twice(i);
    outp[i] = 73u;
    outp[i] = x + 5u;
    trace[i] = x;
}
"""
_STORAGE = """shader Probe { compute {
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    volatile buffer uint* fin;
    restrict buffer uint* outp;
    %s
} }"""


def _translate(tmp_path, source, language="cgl", saved=False):
    suffix = {"opencl": "cl", "glsl": "comp", "glsl-es": "comp", "cgl": "cgl"}[language]
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source, encoding="utf-8")
    if saved:
        hub = crosstl.translate(
            str(path), backend="cgl", source_backend=language, format_output=False
        )
        return _translate(tmp_path, hub)
    code = crosstl.translate(
        str(path), backend="opencl", source_backend=language, format_output=False
    )
    if validators.available("opencl"):
        result = validators.validate("opencl", code, "compute")
        assert result.accepted, result.log
    return code


@pytest.mark.parametrize("language", ["glsl-es", "glsl"])
@pytest.mark.parametrize("saved", [False, True])
def test_both_qualifiers_reach_the_kernel_and_only_volatile_reaches_captures(
    tmp_path, language, saved
):
    source = _REPEATED if language == "glsl-es" else _REPEATED.replace("320 es", "450")
    code = _translate(tmp_path, source, language, saved)
    helpers, kernel = code.split("__kernel")
    assert "restrict" not in helpers
    for helper in ("read_input", "twice"):
        assert f"uint {helper}(uint i, volatile __global const uint* b0) {{" in helpers
    assert (
        "volatile __global const uint* restrict b0, volatile __global uint* restrict b1, __global uint* b2"
        in kernel
    )


def test_optimizer_must_keep_both_reads_and_the_intermediate_store(tmp_path):
    # Keep the optimized IR check independent of any compiler's inlining policy.
    source = _BUFFERS + _REPEATED[_REPEATED.index("void main") :].replace(
        "twice(i)", "fin[i] + fin[i]"
    )
    code = _translate(tmp_path, source, "glsl-es")
    assert code.count("volatile ") == code.count("restrict ") == 2
    if validators.available("opencl"):
        path = tmp_path / "optimized.cl"
        path.write_text(code, encoding="utf-8")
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
                "-O2",
                "-Werror",
                "-S",
                "-emit-llvm",
                str(path),
                "-o",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        kernel = re.search(r"define [^\n]*spir_kernel .*?\n}", result.stdout, re.S)[0]
        assert kernel.splitlines()[0].count("noalias") == 2
        assert kernel.count("load volatile ") == kernel.count("store volatile ") == 2


def test_no_new_noalias_promise_on_two_views_of_one_buffer(tmp_path):
    code = _translate(
        tmp_path,
        _STORAGE % """
        uint touch(buffer uint* v) { v[0] = 7u; return outp[0]; }
        void main() {
            uint* p = &fin[1];
            uint* q = fin;
            uint v = q[0] + p[0];
            outp[1] = touch(outp) + v;
        }
    """,
    )
    assert "touch(__global uint* v, __global uint* outp)" in code
    assert "touch(outp, outp)" in code
    assert code.count("restrict ") == 1
    assert "volatile __global uint* p = (&fin[1])" in code
    assert "volatile __global uint* q = fin" in code


def test_qualifiers_follow_the_address_and_not_the_index(tmp_path):
    code = _translate(
        tmp_path,
        _STORAGE % """
        void main() {
            uint* p = fin[0] != 0u ? outp : fin;
            uint* q = &outp[fin[0]];
            q[0] = p[0];
        }
    """,
    )
    assert "volatile __global uint* p =" in code
    assert "    __global uint* q = (&outp[fin[0]])" in code


@pytest.mark.parametrize("mode", ["inout", "out"])
def test_value_result_saves_the_volatile_address_once(tmp_path, mode):
    op = "+=" if mode == "inout" else "="
    source = _BUFFERS + f"""
    void adjust({mode} uint value) {{ value {op} 1u; }}
    void main() {{
        uint i = gl_GlobalInvocationID.x;
        adjust(outp[i++]);
        trace[i - 1u] = i;
    }}"""
    code = _translate(tmp_path, source, "glsl-es")
    assert code.count("i++") == 1
    address = re.search(r"volatile __global uint\* (\w+);", code)[1]
    copy = re.search(r"adjust\(&(\w+)\)", code)[1]
    index = re.search(r"uint (\w+) = \(i\+\+\);", code)[1]
    expected = [f"{address} = &b1[{index}]"]
    if mode == "inout":
        expected.append(f"{copy} = *{address}")
    expected.extend([f"adjust(&{copy})", f"*{address} = {copy}"])
    assert ", ".join(expected) in code


def test_helper_must_preserve_the_pointee_qualification(tmp_path):
    source = _STORAGE % """
        uint take(volatile buffer uint* src) { return src[0]; }
        void main(){ outp[0] = take(fin); }
    """
    code = _translate(tmp_path, source)
    assert "uint take(volatile __global uint* src)" in code
    with pytest.raises(ValueError, match="would discard volatile"):
        _translate(tmp_path, source.replace("take(volatile ", "take("))


def test_opencl_roundtrip_keeps_access_and_pointer_qualifiers_distinct(tmp_path):
    code = _translate(
        tmp_path,
        """
        __kernel void k(__global const volatile float* restrict fin,
                        __global float* volatile outp) {
            outp[0] = fin[0];
        }
    """,
        "opencl",
        saved=True,
    )
    assert "volatile __global const float* restrict fin, __global float* outp" in code


@pytest.mark.parametrize(
    "body",
    [
        "uint* p = outp; p = fin; outp[1] = p[0];",
        "outp[0] = vload2(0u, fin).x;",
        "vstore2(uvec2(1u), 0u, fin);",
        "shared uint l[8]; event_t e = async_work_group_copy(l, fin, 8, 0); wait_group_events(1, &e);",
    ],
)
def test_unsupported_access_cannot_silently_strip_volatile(tmp_path, body):
    with pytest.raises(ValueError, match="would discard volatile"):
        _translate(tmp_path, _STORAGE % f"void main() {{ {body} }}")


def test_address_queries_and_hints_do_not_change_subsequent_loads(tmp_path):
    code = _translate(
        tmp_path,
        _STORAGE % """
        void main() {
            prefetch(fin, 3u);
            outp[0] = get_fence(fin);
            uint* p = to_global(fin);
            outp[1] = p[0];
        }
    """,
    )
    assert "prefetch((__global const uint*)(fin), 3u)" in code
    assert "get_fence((__global const uint*)(fin))" in code
    assert "volatile __global uint* p = to_global(fin)" in code


def test_read_only_volatile_alias_cannot_be_written(tmp_path):
    source = _STORAGE.replace("volatile buffer", "readonly volatile buffer")
    with pytest.raises(ValueError, match="read-only"):
        _translate(tmp_path, source % "void main() { uint* p = &fin[1]; *p = 4u; }")

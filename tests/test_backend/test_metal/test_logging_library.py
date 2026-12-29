"""Metal's shader log, ``os_log``, as CrossGL's ``printf`` (backend/Metal/logging_library.py)."""

import re

import pytest

import crosstl
from crosstl.translator.refusals import MetalSourceRefusal
from tools.coverage import validators

HEADER = """#include <metal_stdlib>
#include <metal_logging>
using namespace metal;
"""
KERNEL = """
kernel void k(device float* o [[buffer(0)]], constant char& c [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {{
  {body}
  o[i] = 1;
}}
"""

OBJECTS = (
    HEADER
    + """
namespace lib { using os_log = metal::os_log; }
typedef metal::os_log Log;
constant lib::os_log logger("com.example", "culling"), second("com.example" ".b", "x");
constant Log third{"a", "b"};
struct Holder {
  float x;
  void say(constant os_log& log) const { log.log("x %f", x); }
};
template <typename T> void report(constant os_log& log, T value) {
  log.log_debug("value %f", float(value));
}
static void both(constant os_log& log, constant Log* more, float x) {
  log.log_info("log %f", metal::log(x));
  more->log_fault("more");
}
"""
    + KERNEL.format(body="""
  if (i == 3) metal::os_log_default.log("three"); else logger.log_error("not %d", i);
  report(logger, o[i]);
  report(second, 2.0h);
  Holder h; h.x = 3;
  h.say(third);
  both(os_log_default, &second, o[i]);
  constant auto& same = logger;
  same.log_with_type(os_log_type_error, "at %v3hlf"
                                        " end", float3(i));
""")
)


def _translate(tmp_path, source, target):
    path = tmp_path / "logging.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _prints(code):
    return re.findall(r"printf\((.*)\);", code)


def test_objects_and_their_calls_become_prints(tmp_path):
    code = _translate(tmp_path, OBJECTS, "cgl")
    assert not re.search(r"\b(?:os_log|os_log_default|Log|logger|second|third)\b", code)
    assert sorted(_prints(code)) == [
        '"at %v3f end", vec3(i)',
        '"log %f", log(x)',
        '"more"',
        '"not %d", i',
        '"three"',
        '"value %f", float(value)',
        '"x %f", self.x',
    ]


@pytest.mark.parametrize(
    ("target", "language"),
    [("opengl", "glsl"), ("vulkan", "spirv"), ("slang", "slang"), ("metal", "metal")],
)
def test_output_with_prints_is_valid(tmp_path, target, language):
    code = _translate(tmp_path, OBJECTS, target)
    if target == "metal":
        # ``report`` prints for a float and for a half.
        assert code.count("os_log_default.log(") == 8
    if not validators.available(language):
        pytest.skip(f"no compiler for {language}")
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ('"%d %5.2f 100%%", i, o[i]', '"%d %5.2f 100%%", i, buffer_load(o, i)'),
        ('"%hhx", c', '"%x", uint(c) & 0xffu'),
        ('"%hu", short(c)', '"%u", uint(int16(c)) & 0xffffu'),
        ('"%hhd", c', '"%d", int(c)'),
        ('"%.1hf", half(2)', '"%.1f", float(float16(2))'),
        ('"%v2hhd", char2(c)', '"%v2d", ivec2(i8vec2(c))'),
        ('"%v4hlx", uint4(i)', '"%v4x", uvec4(i)'),
        ('"%lu", ulong(i)', '"%lu", uint64(i)'),
        ('"%s of %d", "100%", i', '"100%% of %d", i'),
        ('"a (%d, " "\\"b\\")", i', '"a (%d, \\"b\\")", i'),
    ],
)
def test_formats_name_no_short_lengths(tmp_path, call, expected):
    source = HEADER + KERNEL.format(body=f"os_log_default.log({call});")
    assert _prints(_translate(tmp_path, source, "cgl")) == [expected]


def test_other_variables_with_the_name_of_a_log_stay(tmp_path):
    source = (
        HEADER
        + """
constant os_log logger("com.example", "cat");
static float twice(float logger) { return logger * 2; }
static float add(float x, float logger) { return twice(x) + twice(logger); }
"""
        + KERNEL.format(
            body='logger.log("a"); { float logger = 3; o[2] = twice(logger); } o[3] = add(1, 2); logger.log("b");'
        )
    )
    code = _translate(tmp_path, source, "cgl")
    assert _prints(code) == ['"a"', '"b"']
    assert code.count("twice(logger)") == 2
    assert "float twice(float logger)" in code
    assert "float add(float x, float logger)" in code


def test_a_structure_named_os_log_is_the_programs_own(tmp_path):
    source = HEADER.replace("#include <metal_logging>\n", "") + """
namespace lib {
struct os_log {
  float scale;
  float log(float x) const { return scale * x; }
};
}
""" + KERNEL.format(body="lib::os_log mine; mine.scale = 2; o[2] = mine.log(o[i]);")
    code = _translate(tmp_path, source, "cgl")
    assert not _prints(code)
    assert "struct os_log" in code


def test_a_function_named_printf_is_the_programs_own(tmp_path):
    source = (
        HEADER
        + "static void printf(device float* o, float x) { o[0] = x; }"
        + KERNEL.format(body='printf(o, 1); os_log_default.log("a %d", i);')
    )
    code = _translate(tmp_path, source, "cgl")
    assert 'debugPrintfEXT("a %d", i)' in code


def test_an_unknown_member_function_is_refused(tmp_path):
    source = HEADER + KERNEL.format(body='os_log_default.log_twice("a");')
    with pytest.raises(MetalSourceRefusal, match="log_twice"):
        _translate(tmp_path, source, "cgl")

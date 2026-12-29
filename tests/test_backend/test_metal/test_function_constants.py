"""Metal function constants with a default value import as CrossGL specialization constants.

Metal gives a function constant a default through a second constant,
``constant T x = is_function_constant_defined(raw) ? raw : D;`` (Metal Shading Language Specification, section 5.8.1).
CrossGL's own ``is_function_constant_defined`` is for the other uses of the question.
It now writes the pair as CrossGL's ``const T x @constant_id(N) = D;``, which GLSL writes as
``layout(constant_id = N)`` and Metal output writes back as the same pair.
"""

import shutil
import subprocess

import pytest

import crosstl

KERNEL = """#include <metal_stdlib>
using namespace metal;
DECLARATIONS
kernel void k(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
              uint3 id [[thread_position_in_grid]]) {
    uint i = id.x;
    outp[i] = BODY;
}
"""

SCALE = (
    "constant int scale_value [[function_constant(0)]];\n"
    "constant int scale = is_function_constant_defined(scale_value) ? scale_value : 3;\n"
)


def _source(tmp_path, declarations, body="fin[i] * float(scale)"):
    path = tmp_path / "probe.metal"
    path.write_text(
        KERNEL.replace("DECLARATIONS", declarations).replace("BODY", body),
        encoding="utf-8",
    )
    return str(path)


def _compile_metal(tmp_path, code):
    if not shutil.which("xcrun"):
        return
    found = subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"], capture_output=True
    )
    if found.returncode != 0:
        return
    source = tmp_path / "out.metal"
    source.write_text(code, encoding="utf-8")
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", str(source)]
        + ["-o", str(tmp_path / "out.air")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + code


def test_defaulted_function_constant_is_a_specialization_constant(tmp_path):
    crossgl = crosstl.translate(_source(tmp_path, SCALE), backend="cgl")

    assert "const int scale @constant_id(0) = 3;" in crossgl
    assert "is_function_constant_defined" not in crossgl
    assert "scale_value" not in crossgl


@pytest.mark.parametrize(
    "declarations, expected",
    [
        (
            "constant bool negate_value [[function_constant(2)]];\n"
            "constant bool negate = is_function_constant_defined(negate_value) ? negate_value : true;\n",
            "const bool negate @constant_id(2) = true;",
        ),
        (
            "constant float gain_value [[function_constant(5)]];\n"
            "constant float gain = is_function_constant_defined(gain_value) ? gain_value : 1.5;\n",
            "const float gain @constant_id(5) = 1.5;",
        ),
    ],
)
def test_bool_and_float_defaults(tmp_path, declarations, expected):
    crossgl = crosstl.translate(_source(tmp_path, declarations), backend="cgl")

    assert expected in crossgl


def test_constants_derived_from_the_default_keep_reading_it(tmp_path):
    declarations = SCALE + "constant int2 steps = int2(scale, 1);\n"
    crossgl = crosstl.translate(
        _source(tmp_path, declarations, "fin[i] * float(steps.x + steps.y)"),
        backend="cgl",
    )

    assert "const int scale @constant_id(0) = 3;" in crossgl
    assert "steps = ivec2(scale, 1);" in crossgl


def test_glsl_writes_a_constant_id_layout(tmp_path):
    glsl = crosstl.translate(_source(tmp_path, SCALE), backend="opengl")

    assert "layout(constant_id = 0) const int scale = 3;" in glsl


def test_metal_round_trip_keeps_the_function_constant(tmp_path):
    metal = crosstl.translate(_source(tmp_path, SCALE), backend="metal")

    assert "[[function_constant(0)]]" in metal
    assert "is_function_constant_defined(" in metal
    _compile_metal(tmp_path, metal)


@pytest.mark.parametrize(
    "declarations, body",
    [
        # The raw constant is also read on its own.
        (SCALE, "fin[i] * float(scale + scale_value)"),
        # The default's type differs from the function constant's.
        (
            "constant int scale_value [[function_constant(0)]];\n"
            "constant float scale = is_function_constant_defined(scale_value) ? scale_value : 3.0;\n",
            "fin[i] * scale",
        ),
    ],
)
def test_other_queries_are_kept(tmp_path, declarations, body):
    path = _source(tmp_path, declarations, body)

    metal = crosstl.translate(path, backend="metal", format_output=False)
    slang = crosstl.translate(path, backend="slang", format_output=False)

    assert "constant int scale_value [[function_constant(0)]];" in metal
    assert "is_function_constant_defined(scale_value) ? scale_value : 3" in metal
    assert "[vk::constant_id(0)] const int scale_value = 3" in slang
    _compile_metal(tmp_path, metal)


@pytest.mark.parametrize("index", ["0x41", "(BASE << 1) | 1", "BASE + 33"])
def test_a_default_is_kept_for_every_spelling_of_the_index(tmp_path, index):
    source = _source(
        tmp_path, f"#define BASE 0x20u\n{SCALE.replace('(0)', f'({index})')}"
    )

    code = crosstl.translate(source, backend="opengl", format_output=False)

    assert "layout(constant_id = 65) const int scale = 3;" in code


@pytest.mark.parametrize(
    "target, stride",
    [
        ("wgsl", "@group(0) @binding(2)"),
        ("opengl", "binding = 2) uniform"),
        ("slang", "[[vk::binding(2, 0)]] ConstantBuffer<int> stride"),
        ("directx", "register(b2)"),
        ("rust", "descriptor_set = 0, binding = 2)] stride: &i32"),
    ],
)
def test_an_argument_bound_under_a_function_constant_has_the_next_index(
    tmp_path, target, stride
):
    """Such an argument without a buffer index had no binding: WGSL and GLSL used a name that nothing declared."""
    path = tmp_path / "k.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
constant bool masked [[function_constant(20)]];
kernel void k(device float* o, const device float* mask [[function_constant(masked)]],
              const constant int& stride [[function_constant(masked)]], const constant int& other,
              uint i [[thread_position_in_grid]]) {
  o[i] = other;
  if (masked) o[i] = mask[i * stride];
}
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert stride in code
    crossgl = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "mask @function_constant(masked) @buffer(1)" in crossgl
    assert "other @buffer(3)" in crossgl

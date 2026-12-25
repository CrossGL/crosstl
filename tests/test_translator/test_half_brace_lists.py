"""Each value of a ``half`` vector's brace list is rounded (#3717).

The half lowering used to convert the list itself. WGSL output wrote that as ``vec2<f32>(array(x, 1.0))``, which naga
rejects, and SPIR-V output refused it.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.codegen.wgsl_vector_initializers import (
    WGSLVectorInitializerError,
)
from crosstl.translator.semantics.half import HalfFloatUnsupportedError

PROGRAM = textwrap.dedent("""
    shader Probe {
        buffer float* values;
        compute {
            layout(local_size_x = 1) in;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                float x = values[i];
                int k = int(i);
                half h = half(x);
                %s
            }
        }
    }
""")

VALIDATORS = {
    "wgsl": (["naga", "out"],),
    "vulkan": (
        ["spirv-as", "--target-env", "vulkan1.1", "out", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.1", "out.spv"],
    ),
}


def translate(tmp_path, body, backend):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % body)
    output = crosstl.translate(str(path), backend=backend, format_output=False)
    suffix = ".wgsl" if backend == "wgsl" else ".spvasm"
    (tmp_path / f"out{suffix}").write_text(output)
    for command in VALIDATORS[backend]:
        if shutil.which(command[0]):
            command = [f"out{suffix}" if part == "out" else part for part in command]
            checked = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True
            )
            assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


CASES = [
    (
        "half3 v = {x, 1.0, 2.0};",
        "v.z",
        "vec3<f32>(cgl_half_round(f32(x)), 1.0, 2.0)",
    ),
    ("half3 v = {x};", "v.y", "vec3<f32>(cgl_half_round(f32(x)), f32(), f32())"),
    ("half2 v = {};", "v.y", "vec2<f32>()"),
    ("half2 v = {k, h};", "v.y", "vec2<f32>(cgl_half_round(f32(k)), h)"),
    ("half2 v; v = {x, 1.0};", "v.y", "vec2<f32>(cgl_half_round(f32(x)), 1.0)"),
    (
        "half2 v[2] = {{x, 1.0}, {2.0, x}};",
        "v[1].y",
        "array<vec2<f32>, 2>(vec2<f32>(cgl_half_round(f32(x)), 1.0), "
        "vec2<f32>(2.0, cgl_half_round(f32(x))))",
    ),
]


@pytest.mark.parametrize("declaration, value, expected", CASES)
def test_wgsl_rounds_each_value(tmp_path, declaration, value, expected):
    output = translate(tmp_path, f"{declaration} values[i] = float({value});", "wgsl")
    assert f" = {expected};" in output


@pytest.mark.parametrize("declaration, value, expected", CASES)
def test_spirv_accepts_the_list(tmp_path, declaration, value, expected):
    translate(tmp_path, f"{declaration} values[i] = float({value});", "vulkan")


def test_too_many_values_are_refused_as_for_a_float_vector(tmp_path):
    with pytest.raises(WGSLVectorInitializerError, match="the initializer gives 3"):
        translate(tmp_path, "half2 v = {x, 1.0, 2.0}; values[i] = v.x;", "wgsl")


def test_a_double_value_is_refused(tmp_path):
    # Rounding to float first can give another half than rounding once.
    with pytest.raises(HalfFloatUnsupportedError, match="a double converted to half"):
        translate(
            tmp_path, "half2 v = {double(x), 1.0}; values[i] = float(v.x);", "vulkan"
        )

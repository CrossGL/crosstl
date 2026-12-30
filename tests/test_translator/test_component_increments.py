"""``++`` and ``--`` of matrices, vectors, matrix columns and swizzles, and writes to components of a matrix column.

SPIR-V output added a constant of the operand's own type, and ``OpConstant`` takes scalars only. WGSL has no matrix plus
scalar and assigns to no swizzle. DXC writes invalid SPIR-V for ``m._m01_m11++`` and for a store to a swizzle of a matrix
swizzle, ``m._m02_m12.x = v``. slangc rejects ``transpose(m)[k]++``, and Slang output of ``m[k].zx *= 2.0`` crashed.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

PROGRAM = """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float a[]; };
struct S { mat3 m; mat2x3 n[2]; };
void main() {
    if (gl_GlobalInvocationID.x > 0u) { return; }
    mat3 z = mat3(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    int k = int(a[0]);
    S s;
    s.m = z * 2.0;
    s.n[0] = mat2x3(z);
    s.n[1] = mat2x3(s.m);
    z++;
    mat3 before = z--;
    --before;
    z[1]++;
    z[2].x--;
    z[0].zy++;
    z[k]--;
    z[k].xz++;
    z[k].y++;
    z[k].zx *= 2.0;
    vec3 v = z[1]++;
    v.xy++;
    vec2 w = v.zx--;
    --v;
    uvec3 u = uvec3(v);
    u++;
    z[2].x += 3.0;
    z[2].zy = vec2(1.0, 2.0);
    z[1].yx -= 0.5;
    s.n[k][1].yx *= 4.0;
    s.m[2].xz++;
    z[2] += --s.m[0];
    float e = s.n[k][1].z--;
    for (int c = 0; c < 3; c++) {
        for (int r = 0; r < 3; r++) {
            a[9 + c * 3 + r] = z[c][r];
            a[18 + c * 3 + r] = s.m[c][r];
        }
        a[27 + c] = s.n[1][1][c];
        a[30 + c] = v[c];
        a[33 + c] = float(u[c]);
    }
    a[36] = before[2][1];
    a[37] = w.x;
    a[38] = w.y;
    a[39] = e;
}
"""
FIRST = [float(value) for value in range(1, 10)]
# The values glslang's own SPIR-V computes.
EXPECTED = [
    *(1.0, 3.0, 4.0, 10.5, 6.5, 15.0, 10.0, 5.0, 6.0),
    *(1.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0, 16.0, 19.0),
    *(32.0, 40.0, 11.0, 9.0, 6.0, 12.0, 10.0, 7.0, 13.0),
    *(8.0, 14.0, 11.0, 12.0),
]
OUTPUTS = [
    ("vulkan", "spirv"),
    ("directx", "hlsl"),
    ("slang", "slang"),
    ("wgsl", "wgsl"),
]


def translate(tmp_path, source, target, extension="comp"):
    path = tmp_path / f"program.{extension}"
    path.write_text(source.strip() + "\n", encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(("target", "compiler"), OUTPUTS)
def test_increments_and_component_writes_compute_the_glsl_values(
    tmp_path, target, compiler
):
    code = translate(tmp_path, PROGRAM, target)
    if not (validators.available(compiler) and validators.command("spirv-as")):
        pytest.skip(f"no compiler for {compiler} is installed")
    assembly = execution.as_spirv(compiler, code)
    assert assembly, code
    (tmp_path / "program.spvasm").write_text(assembly, encoding="utf-8")
    binary = tmp_path / "program.spv"
    run_tool(["spirv-as", str(tmp_path / "program.spvasm"), "-o", str(binary)])
    (values,) = run_compute(tmp_path, binary, [("f", FIRST + [0.0] * 31)])
    assert values == pytest.approx(FIRST + EXPECTED)


KERNEL = """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float a[]; };
void main() {
    mat3 m = mat3(a[0]);
    vec4 v = vec4(a[1]);
    int k = int(a[2]);
    %s
    a[3] = m[1][1] + v.x;
}
"""


def main_text(code):
    """The entry point's body, on one line."""
    return re.sub(r"\s+", " ", code[re.search(r"[Mm]ain\(", code).start() :])


@pytest.mark.parametrize(
    ("statement", "target", "written"),
    [
        ("m[1]++;", "directx", "m._m01_m11_m21 += 1.0;"),
        ("m[1].x--;", "directx", "m[0][1]--;"),
        ("m[1].zx = v.xy;", "directx", "m._m21_m01 = v.xy;"),
        ("v.xy++;", "directx", "v.xy += 1.0;"),
        ("v.xy = m[1].zy--;", "directx", "__crossgl_decrement_float2(m._m21_m11)"),
        ("m[k]++;", "slang", "__crossgl_store_float3(m[0][k], m[1][k], m[2][k],"),
        ("m[k].zx *= 2.0;", "slang", "__crossgl_store_float2(m[2][k], m[0][k],"),
        ("v.zx--;", "wgsl", "v.z -= 1; v.x -= 1;"),
        ("m--;", "wgsl", "m = mat3x3<f32>(m[0] - 1, m[1] - 1, m[2] - 1);"),
    ],
)
def test_an_increment_or_component_write_names_what_it_changes(
    tmp_path, statement, target, written
):
    assert written in main_text(translate(tmp_path, KERNEL % statement, target))


@pytest.mark.parametrize(
    ("statement", "target"),
    [
        ("v.xy = m[k].xy++;", "slang"),
        ("v.xy = m[k].xy++;", "directx"),
    ],
)
def test_an_increment_that_needs_a_second_evaluation_is_refused(
    tmp_path, statement, target
):
    with pytest.raises(Exception) as error:
        translate(tmp_path, KERNEL % statement, target)
    assert getattr(error.value, "project_diagnostic_code", None)


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_a_subscript_of_an_incremented_column_is_evaluated_once(tmp_path, target):
    source = (
        KERNEL.replace("mat3(a[0])", "mat3(a[0], a[1], a[2], 4, 5, 6, 7, 8, 9)")
        % "m[k++].xy++; a[0] = m[1].x; a[1] = m[2].x; a[2] = float(k);"
    )
    buffers = [("f", [1.0, 0.0, 1.0, 0.0])]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=".comp")
    assert values == [[5.0, 7.0, 2.0, 6.0]]


VERTEX = """
#version 450
layout(location = 0) in vec4 p;
layout(location = 0) out mat3 frame;
layout(location = 3) out vec2 q[2];
void main() {
    gl_Position = p;
    int i = int(p.x);
    frame = mat3(p.y);
    q[0] = p.xy;
    q[1] = p.zw;
    %s
}
"""


@pytest.mark.parametrize(
    ("statement", "written"),
    [
        ("frame[1] = p.xyz;", "output.frame_1 = input.p.xyz;"),
        ("frame[1].y *= 2.0;", "output.frame_1.y *= 2.0;"),
        ("frame[2]--;", "output.frame_2 -= 1;"),
        (
            "frame[i] = p.xyz;",
            "{ var output_frame: mat3x3<f32> = mat3x3<f32>(output.frame_0, output.frame_1, output.frame_2); "
            "output_frame[i] = input.p.xyz; output.frame_0 = output_frame[0]; "
            "output.frame_1 = output_frame[1]; output.frame_2 = output_frame[2]; }",
        ),
        (
            "q[i].y++;",
            "{ var output_q: array<vec2<f32>, 2> = array<vec2<f32>, 2>(output.q_0, output.q_1); "
            "output_q[i].y += f32(1); output.q_0 = output_q[0]; output.q_1 = output_q[1]; }",
        ),
        ("frame++;", "output.frame_0 += "),
        ("frame[i].zx++;", "output_frame[i].z += "),
    ],
)
def test_part_of_a_split_stage_output_is_written_in_its_own_field(
    tmp_path, statement, written
):
    code = translate(tmp_path, VERTEX % statement, "wgsl", "vert")
    assert written in main_text(code)
    if validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, "vertex")
        assert verdict.accepted, verdict.log


def test_a_run_time_element_of_a_split_output_in_a_loop_header(tmp_path):
    source = VERTEX % "for (int n = 0; n < 2; q[i].x += 1.0) { n++; }"
    code = translate(tmp_path, source, "wgsl", "vert")
    update = code[code.index("continuing {") :]
    assert update.index("output_q[i].x += 1.0;") < update.index("output.q_0 =")
    if validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, "vertex")
        assert verdict.accepted, verdict.log

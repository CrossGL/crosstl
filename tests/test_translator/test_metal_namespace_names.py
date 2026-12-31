"""Functions, constants and structures named like ``metal`` names are renamed in Metal output."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator.codegen import metal_namespace_names as names
from crosstl.translator.codegen.metal_namespace_names import METAL_NAMESPACE_NAMES


def _translate(tmp_path, source, suffix=".cgl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


def _compile(tmp_path, code):
    if shutil.which("xcrun") is None:
        return
    source = tmp_path / "out.metal"
    source.write_text(code)
    result = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(source),
            "-o",
            str(tmp_path / "out.air"),
        ],
        capture_output=True,
        text=True,
    )
    if "unable to find utility" in result.stderr:
        return
    assert result.returncode == 0, result.stderr


def test_the_list_holds_the_sampler_and_sampling_argument_names():
    for name in (
        "bias",
        "level",
        "filter",
        "coord",
        "address",
        "access",
        "quad",
        "gradient2d",
        "int32_t",
    ):
        assert name in METAL_NAMESPACE_NAMES
    # Names the library leaves free, and CrossGL's own spellings of types it maps, are not listed.
    for name in ("main", "color", "ray", "intersector", "light"):
        assert name not in METAL_NAMESPACE_NAMES


@pytest.mark.parametrize("name", ["bias", "level", "filter", "quad", "access", "coord"])
def test_user_function_named_like_a_metal_type_is_renamed(tmp_path, name):
    source = f"""shader S {{
    float {name}(float x) {{ return x * 2.0; }}
    fragment {{
        vec4 main() @gl_FragColor {{
            return vec4({name}(0.25));
        }}
    }}
}}
"""
    code = _translate(tmp_path, source)
    assert not re.search(rf"\b{name}\(", code), code
    assert f"{name}_fn(0.25)" in code
    _compile(tmp_path, code)


GLSL = """#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
const float bias = 0.005;
const int level = 2;
uniform float filter_strength;
struct filter { float w; };
float shade(filter f, float bias) { return f.w + bias; }
void main() {
    filter f = filter(1.0);
    float values[level];
    values[0] = bias;
    values[1] = shade(f, 0.5);
    color = vec4(uv, values[0] + values[1], filter_strength);
}
"""


def test_glsl_constants_and_structures_named_like_metal_types_compile(tmp_path):
    code = _translate(tmp_path, GLSL, suffix=".frag")
    assert re.search(r"constant float bias_ = 0\.005;", code), code
    assert re.search(r"struct filter_ \{", code), code
    assert (
        "filter_ f = filter_{1.0}" in code or "filter_ f = filter_(1.0)" in code
    ), code
    assert re.search(r"values\[0\] = bias_;", code), code
    assert re.search(r"float values\[level_\];", code), code
    # The parameter named bias hides the library name and keeps its own.
    assert re.search(r"float shade\(filter_ f, float bias\)", code), code
    assert "f.w + bias;" in code
    _compile(tmp_path, code)


def test_metal_library_structures_keep_their_names(tmp_path):
    source = """shader S {
    struct MTLDispatchThreadgroupsIndirectArguments {
        uint threadgroupsPerGrid[3];
    };
    compute {
        buffer MTLDispatchThreadgroupsIndirectArguments args[] @buffer(0);
        void main() @workgroup_size(1, 1, 1) {
            args[0].threadgroupsPerGrid[0] = 1u;
        }
    }
}
"""
    code = _translate(tmp_path, source)
    assert "MTLDispatchThreadgroupsIndirectArguments_" not in code, code
    assert "struct MTLDispatchThreadgroupsIndirectArguments {" not in code, code


def test_constants_and_structures_named_like_metal_functions_compile(tmp_path):
    code = _translate(
        tmp_path,
        """static const uint all = 3;
static const float step[2] = {1.0, 2.0};
struct dot { float x; };
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dot d; d.x = 1.0;
    float min = 2.0;
    o[id.x] = step[id.x & 1] + float(all) + d.x + min;
}
""",
        ".hlsl",
    )
    assert re.search(r"\buint all_ = 3;", code)
    assert "step_[id.x & 1" in code
    assert "struct dot_ {" in code
    assert "float min = 2.0;" in code
    _compile(tmp_path, code)


MACROS = """#version 450
layout(local_size_x = 1) in;
struct FLT_MAX { int NAN; };
layout(std430, binding = 0) buffer Output { int o[]; };
layout(binding = 1) uniform Block { int UINT_MAX; int other; };
const int INT_MAX = 2147483647;
const float INFINITY = 1e30;
int M_PI_F(int MAXFLOAT) { return MAXFLOAT + 1; }
void main() {
    int CHAR_BIT = 3;
    FLT_MAX value = FLT_MAX(4);
    o[0] = INT_MAX - CHAR_BIT + M_PI_F(2) + (INFINITY > 2.0 ? 1 : 0) + value.NAN + UINT_MAX + other;
}
"""


def test_names_of_metal_macros_are_not_declared(tmp_path):
    """``<metal_stdlib>`` defines them, and the preprocessor would replace the name in its declaration."""
    code = _translate(tmp_path, MACROS, ".comp")
    names = "FLT_MAX NAN UINT_MAX INT_MAX INFINITY M_PI_F MAXFLOAT CHAR_BIT".split()
    for name in names:
        assert re.search(rf"\b{name}_", code), name
        assert not re.search(rf"\b{name}\b", code), name
    _compile(tmp_path, code)


def test_metal_macros_that_a_program_reads_stay(tmp_path):
    code = _translate(
        tmp_path,
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void f(device float* o [[buffer(0)]]) { o[0] = INFINITY; o[1] = M_PI_F; o[2] = INT_MAX; }\n",
        ".metal",
    )
    assert "INFINITY_" not in code and "M_PI_F_" not in code and "INT_MAX_" not in code
    _compile(tmp_path, code)


@pytest.mark.parametrize("in_place", [False, True])
def test_a_later_kernel_reserves_its_names_before_earlier_constructors_are_renamed(
    in_place,
):
    shared = A.NamedType("filter")
    first = A.VariableNode(
        "a", shared, A.FunctionCallNode(A.IdentifierNode("filter"), [])
    )
    second = A.VariableNode(
        "b", A.PrimitiveType("filter"), A.FunctionCallNode("filter", [])
    )
    kernels = [
        A.FunctionNode("one", A.PrimitiveType("void"), [], A.BlockNode([first])),
        A.FunctionNode(
            "two",
            A.PrimitiveType("void"),
            [A.ParameterNode("filter_", shared)],
            A.BlockNode([second]),
        ),
    ]
    compute = A.ShaderStage.COMPUTE
    program = A.ShaderNode(
        "S",
        A.ExecutionModel.COMPUTE_KERNEL,
        stages={compute: [A.StageNode(compute, fn) for fn in kernels]},
        structs=[A.StructNode("filter", [])],
    )
    renamed = names.rename_metal_namespace_names(program, in_place=in_place)
    assert (renamed is program) is in_place
    assert renamed.structs[0].name == "filter__"
    one, two = (stage.entry_point for stage in renamed.stages.values())
    a, b = one.body.statements[0], two.body.statements[0]
    assert a.var_type is two.parameters[0].param_type
    assert two.parameters[0].name == "filter_"
    assert a.var_type.name == b.var_type.name == "filter__"
    assert a.initial_value.function is a.initial_value.name
    assert (
        a.initial_value.function.name
        == a.initial_value.function.identifier
        == "filter__"
    )
    assert b.initial_value.function == b.initial_value.name == "filter__"
    if not in_place:
        assert shared.name == program.structs[0].name == "filter"
        assert (
            first.initial_value.function.name == second.initial_value.name == "filter"
        )


def test_a_function_collision_needs_no_structure_or_constant_search(monkeypatch):
    function = A.FunctionNode("bias", A.PrimitiveType("void"), [], A.BlockNode([]))
    program = A.ShaderNode("S", A.ExecutionModel.GENERAL_PURPOSE, functions=[function])

    def unexpected(*args):
        pytest.fail("A function-only collision should not need another program walk")

    monkeypatch.setattr(names, "_collect_names", unexpected)
    renamed = names.rename_metal_namespace_names(program)
    assert renamed.functions[0].name == "bias_fn"
    assert function.name == "bias"

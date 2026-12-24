"""Constants that stages declare keep their value and specialization id where all stages share one scope."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.stage_constants import (
    StageSpecializationConstantError,
)

COMPUTE = """
shader Kernel {
    RWStructuredBuffer<int> values @binding(0);
    compute {
        layout(local_size_x = 1) in;
        @constant_id(3) const int count = 4;
        const int factor = 2;
        const int twice = count * factor;
        int read() { return count + twice; }
        void main() { values[0] = read(); }
    }
}
"""
GRAPHICS = """
shader Pair {
    struct Varyings { vec4 position @gl_Position; };
    vertex {
        VERTEX
        Varyings main(vec4 at @location(0)) {
            Varyings o; o.position = at * float(limit); return o;
        }
    }
    fragment {
        FRAGMENT
        vec4 main() @location(0) { return vec4(float(limit)); }
    }
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _graphics(vertex, fragment):
    return GRAPHICS.replace("VERTEX", vertex).replace("FRAGMENT", fragment)


def _run(tmp_path, name, code, *commands):
    path = tmp_path / name
    path.write_text(code)
    for command in commands:
        if shutil.which(command[0]) is None:
            return
        ran = subprocess.run(
            [str(path) if part is None else part for part in command],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr + code


@pytest.mark.parametrize(
    "target, declaration",
    [
        ("directx", r"static const int count = 4;"),
        ("opengl", r"layout\(constant_id = 3\) const int count = 4;"),
        ("vulkan", r"OpDecorate %\w+ SpecId 3"),
        ("wgsl", r"override count: i32 = 4;"),
        ("slang", r"\[vk::constant_id\(3\)\] const int count = 4;"),
    ],
)
def test_a_stage_specialization_constant_is_declared(tmp_path, target, declaration):
    code = _translate(tmp_path, COMPUTE, target)
    assert re.search(declaration, code), code
    binary = str(tmp_path / "out.spv")
    if target == "directx":
        _run(tmp_path, "o.hlsl", code, ["dxc", "-T", "cs_6_0", "-E", "CSMain", None])
    elif target == "opengl":
        _run(tmp_path, "o.comp", code, ["glslangValidator", "-V", None, "-o", binary])
    elif target == "wgsl":
        _run(tmp_path, "o.wgsl", code, ["naga", None])
    elif target == "vulkan":
        _run(
            tmp_path,
            "o.spvasm",
            code,
            ["spirv-as", None, "-o", binary],
            ["spirv-val", binary],
        )


@pytest.mark.parametrize("target", ["directx", "opengl", "wgsl", "slang"])
def test_stages_share_an_equal_specialization_constant(tmp_path, target):
    constant = "@constant_id(1) const int limit = 4;"
    code = _translate(tmp_path, _graphics(constant, constant), target)
    # GLSL declares it once per #if branch.
    assert len(re.findall(r"\blimit\b[^;]*= 4;", code)) == (
        2 if target == "opengl" else 1
    )
    assert "fragment_limit" not in code


def test_one_id_for_different_constants_is_refused(tmp_path):
    source = _graphics(
        "@constant_id(1) const int limit = 4;", "@constant_id(1) const int limit = 5;"
    )
    with pytest.raises(StageSpecializationConstantError, match="same id") as refused:
        _translate(tmp_path, source, "opengl")
    assert (
        refused.value.code
        == "project.translate.stage-specialization-constant-unsupported"
    )


@pytest.mark.parametrize(
    "target", ["directx", "opengl", "wgsl", "slang", "rust", "mojo"]
)
@pytest.mark.parametrize(
    "attributes", [("", ""), ("@constant_id(1) ", "@constant_id(2) ")]
)
def test_each_stage_reads_its_own_constant(tmp_path, target, attributes):
    source = _graphics(
        f"{attributes[0]}const int limit = 4;", f"{attributes[1]}const int limit = 5;"
    )
    code = _translate(tmp_path, source, target)
    declared = r"(?i)\b{0}\b.*= {1}|= {1}.*\b{0}\b"
    assert re.search(declared.format("limit", 4), code)
    assert re.search(declared.format("fragment_limit", 5), code)
    assert len(re.findall(r"(?i)\bfragment_limit\b", code)) >= 2


def test_an_equal_constant_is_declared_once(tmp_path):
    constant = "const int limit = 4;"
    code = _translate(tmp_path, _graphics(constant, constant), "wgsl")
    assert code.count("const limit: i32 = 4;") == 1
    assert "fragment_limit" not in code


def test_computed_constants_of_two_stages_stay_apart(tmp_path):
    source = _graphics(
        "@constant_id(1) const int size = 4; const int limit = size * 2;",
        "@constant_id(1) const int size = 4; const int limit = size * 3;",
    )
    code = _translate(tmp_path, source, "wgsl")
    assert "override limit: i32 = (size * 2);" in code
    assert "override fragment_limit: i32 = (size * 3);" in code
    assert "f32(fragment_limit)" in code
    _run(tmp_path, "o.wgsl", code, ["naga", None])

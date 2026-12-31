"""GLSL output lowers HLSL's ``dx::MaybeReorderThread(hint, bits)`` to ``reorderThreadEXT(hint, bits)`` (#3097).

GL_EXT_shader_invocation_reorder declares ``void reorderThreadEXT(uint hint, uint bits)`` for GLSL 4.60 ray
generation shaders; glslang compiles it to ``OpReorderThreadWithHintEXT``. The hit-object overloads and a reorder in
any stage other than ray generation stay refused. See :mod:`crosstl.translator.codegen.glsl_invocation_reorder`.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused
from crosstl.translator.codegen.stage_refusals import StageUnsupportedError
from crosstl.translator.semantics.hit_objects import HitObjectUnsupportedError
from crosstl.translator.semantics.shader_execution_reordering import (
    ShaderExecutionReorderingUnsupportedError,
)

EXTENSION_LINE = "#extension GL_EXT_shader_invocation_reorder : require"

HLSL_RAYGEN = """RWStructuredBuffer<uint> outp : register(u0);
[shader("raygeneration")]
void main() {
    uint hint = 3u;
    dx::MaybeReorderThread(hint, 2u);
    outp[0] = hint;
}
"""

HLSL_RAYGEN_HELPER = """RWStructuredBuffer<uint> outp : register(u0);
void ReorderThreads(uint hint) {
    dx::MaybeReorderThread(hint, 2u);
}
[shader("raygeneration")]
void main() {
    ReorderThreads(3u);
    outp[0] = 0u;
}
"""

CROSSGL_SIGNED_OPERANDS = """
shader Reorder {
    ray_generation {
        RWStructuredBuffer<uint> outp;
        void main() {
            int hint = 5;
            dx::MaybeReorderThread(hint, 3);
            outp[0] = 1u;
        }
    }
}
"""

CROSSGL_RAYGEN_AND_MISS = """
shader Reorder {
    ray_generation {
        RWStructuredBuffer<uint> outp;
        void main() {
            dx::MaybeReorderThread(3u, 2u);
            outp[0] = 1u;
        }
    }
    ray_miss {
        void main() {
        }
    }
}
"""

CROSSGL_CLOSEST_HIT = """
shader Reorder {
    ray_closest_hit {
        RWStructuredBuffer<uint> outp;
        void main() {
            dx::MaybeReorderThread(3u, 2u);
            outp[0] = 1u;
        }
    }
}
"""

CROSSGL_HIT_OBJECT_OVERLOAD = """
shader Reorder {
    ray_generation {
        RWStructuredBuffer<uint> outp;
        void main() {
            uint hit = 1u;
            dx::MaybeReorderThread(hit{extra});
            outp[0] = 1u;
        }
    }
}
"""


def _translate(tmp_path, source, suffix, backend="opengl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def _assert_glslang_accepts(tmp_path, glsl, stage="rgen"):
    if not shutil.which("glslangValidator"):
        return
    source = tmp_path / f"out.{stage}"
    source.write_text(glsl, encoding="utf-8")
    command = [
        "glslangValidator",
        "-V",
        "--target-env",
        "vulkan1.2",
        "-S",
        stage,
        "-o",
        str(tmp_path / f"out-{stage}.spv"),
        str(source),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr + glsl
    if shutil.which("spirv-dis") and stage == "rgen" and "reorderThreadEXT" in glsl:
        disassembly = subprocess.run(
            ["spirv-dis", str(tmp_path / f"out-{stage}.spv")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "OpReorderThreadWithHintEXT" in disassembly


def test_hlsl_hint_overload_becomes_reorder_thread_ext(tmp_path):
    glsl = _translate(tmp_path, HLSL_RAYGEN, ".hlsl")

    assert "reorderThreadEXT(hint, 2u);" in glsl
    assert "dx::" not in glsl
    assert EXTENSION_LINE in glsl
    assert glsl.index("#extension GL_EXT_ray_tracing") < glsl.index(EXTENSION_LINE)
    assert glsl.startswith("#version 460")
    _assert_glslang_accepts(tmp_path, glsl)


def test_a_reorder_in_a_helper_reached_from_ray_generation_is_lowered(tmp_path):
    glsl = _translate(tmp_path, HLSL_RAYGEN_HELPER, ".hlsl")

    assert "reorderThreadEXT(hint, 2u);" in glsl
    assert glsl.count(EXTENSION_LINE) == 1
    _assert_glslang_accepts(tmp_path, glsl)


def test_signed_operands_convert_implicitly(tmp_path):
    glsl = _translate(tmp_path, CROSSGL_SIGNED_OPERANDS, ".cgl")

    assert "reorderThreadEXT(hint, 3);" in glsl
    _assert_glslang_accepts(tmp_path, glsl)


def test_a_stage_that_does_not_reorder_needs_no_extension(tmp_path):
    program = parse(CROSSGL_RAYGEN_AND_MISS)
    ray_generation = GLSLCodeGen().generate_stage(program, "ray_generation")
    miss = GLSLCodeGen().generate_stage(program, "ray_miss")

    assert "reorderThreadEXT(3u, 2u);" in ray_generation
    assert EXTENSION_LINE in ray_generation
    assert EXTENSION_LINE not in miss
    assert "reorderThreadEXT" not in miss
    _assert_glslang_accepts(tmp_path, ray_generation, "rgen")
    _assert_glslang_accepts(tmp_path, miss, "rmiss")


def test_a_reorder_outside_ray_generation_is_refused(tmp_path):
    with pytest.raises(OpenGLLoweringRefused, match="ray_closest_hit stage"):
        _translate(tmp_path, CROSSGL_CLOSEST_HIT, ".cgl")


@pytest.mark.parametrize("extra", ["", ", 3u, 2u"])
@pytest.mark.parametrize("backend", ["opengl", "vulkan"])
def test_hit_object_overloads_need_a_hit_object(tmp_path, extra, backend):
    source = CROSSGL_HIT_OBJECT_OVERLOAD.replace("{extra}", extra)
    with pytest.raises(HitObjectUnsupportedError, match="MaybeReorderThread"):
        _translate(tmp_path, source, ".cgl", backend=backend)


@pytest.mark.parametrize("extra", ["", ", 3u, 2u"])
def test_generator_refuses_hit_object_overloads_without_the_semantic_pass(extra):
    program = parse(CROSSGL_HIT_OBJECT_OVERLOAD.replace("{extra}", extra))

    with pytest.raises(OpenGLLoweringRefused, match="no such overload"):
        GLSLCodeGen().generate(program)


@pytest.mark.parametrize(
    ("backend", "error"),
    [
        ("webgl", ShaderExecutionReorderingUnsupportedError),
        # GLSL ES has no ray tracing stages, so the stage itself is refused first.
        ("gles", StageUnsupportedError),
    ],
)
def test_glsl_es_targets_still_refuse(tmp_path, backend, error):
    with pytest.raises(error):
        _translate(tmp_path, HLSL_RAYGEN, ".hlsl", backend=backend)


GLSL_RAYGEN = """#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_shader_invocation_reorder : require
layout(std430, binding = 0) buffer outpBuffer { uint outp[]; };
void main() {
  uint hint = 3u;
  reorderThreadEXT(hint, 2u);
  outp[0] = hint;
}
"""


def test_glsl_reorder_thread_imports_as_the_crossgl_spelling(tmp_path):
    crossgl = _translate(tmp_path, GLSL_RAYGEN, ".rgen", backend="cgl")

    assert "dx::MaybeReorderThread(hint, 2u);" in crossgl
    assert "reorderThreadEXT" not in crossgl


def test_glsl_reorder_thread_round_trips(tmp_path):
    glsl = _translate(tmp_path, GLSL_RAYGEN, ".rgen")

    assert "reorderThreadEXT(hint, 2u);" in glsl
    assert glsl.count(EXTENSION_LINE) == 1
    _assert_glslang_accepts(tmp_path, glsl)


def test_glsl_reorder_thread_reaches_hlsl_as_maybe_reorder_thread(tmp_path):
    hlsl = _translate(tmp_path, GLSL_RAYGEN, ".rgen", backend="directx")

    # DXC 1.9 compiles this with -T lib_6_9.
    assert "dx::MaybeReorderThread(hint, 2u);" in hlsl
    assert "reorderThreadEXT" not in hlsl


def test_glsl_reorder_thread_stays_refused_where_no_generator_lowers_it(tmp_path):
    with pytest.raises(ShaderExecutionReorderingUnsupportedError):
        _translate(tmp_path, GLSL_RAYGEN, ".rgen", backend="wgsl")


def test_metal_leaves_glsl_reorder_thread_out(tmp_path):
    metal = _translate(tmp_path, GLSL_RAYGEN, ".rgen", backend="metal")
    assert "kernel void" in metal and "eorder" not in metal


def test_glsl_reorder_thread_reaches_spirv_and_slang(tmp_path):
    spirv = _translate(tmp_path, GLSL_RAYGEN, ".rgen", backend="vulkan")
    assert "OpReorderThreadWithHintEXT" in spirv
    slang = _translate(tmp_path, GLSL_RAYGEN, ".rgen", backend="slang")
    assert "ReorderThread(hint, 2u);" in slang

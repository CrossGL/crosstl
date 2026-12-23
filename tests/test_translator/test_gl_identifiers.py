"""A ``gl_`` name a function body reads or writes must be one GLSL or CrossGL defines."""

import json
from pathlib import Path

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics import UndeclaredIdentifierError
from crosstl.translator.semantics.builtin_names import is_crossgl_gl_builtin
from crosstl.translator.semantics.gl_identifiers import (
    GLSL_BUILTIN_STATE_NAMES,
    is_gl_identifier,
)

TARGETS = ["metal", "directx", "opengl", "slang", "wgsl", "mojo"]
# Generators that refuse a variable they cannot lower with a diagnostic of their own, which takes precedence.
SELF_REFUSING = ["vulkan", "cuda"]
INVENTORY = (
    Path(__file__).parents[1] / "conformance" / "inventory" / "data" / "glsl.json"
)

COMPUTE = """shader Probe {
    compute {
        buffer float* outp;
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = 0u;
            outp[i] = VALUE;
        }
    }
}
"""

CLOSEST_HIT = """shader Probe {
    struct Payload {
        vec4 color;
    }
    ray_closest_hit {
        buffer float* outp;
        void main(Payload payload @ payload, BuiltInTriangleIntersectionAttributes attributes @ hit_attribute) {
            uint i = 0u;
            outp[i] = VALUE;
        }
    }
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
def test_unknown_gl_name_is_refused(tmp_path, backend):
    # A misspelt built-in reached every generator, which copied it into the output.
    source = COMPUTE.replace("VALUE", "float(gl_LocalInvocationIDs.x)")
    with pytest.raises(UndeclaredIdentifierError) as raised:
        _translate(tmp_path, source, backend)
    assert "'gl_LocalInvocationIDs'" in str(raised.value)


@pytest.mark.parametrize("backend", SELF_REFUSING)
def test_unknown_gl_name_is_refused_by_generators_that_check_it(tmp_path, backend):
    source = COMPUTE.replace("VALUE", "float(gl_LocalInvocationIDs.x)")
    with pytest.raises(TranslationDiagnostic) as raised:
        _translate(tmp_path, source, backend)
    assert "gl_LocalInvocationIDs" in str(raised.value)


@pytest.mark.parametrize("backend", ["directx", "slang", "opengl"])
def test_gl_name_crossgl_does_not_define_is_refused(tmp_path, backend):
    # GL_NV_ray_tracing_motion_blur's ray time is no CrossGL built-in: HLSL, Slang and GLSL output wrote it
    # verbatim (GLSL without the extension that declares it).
    source = CLOSEST_HIT.replace("VALUE", "gl_CurrentRayTimeNV")
    with pytest.raises(UndeclaredIdentifierError) as raised:
        _translate(tmp_path, source, backend)
    assert "'gl_CurrentRayTimeNV'" in str(raised.value)


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "vulkan"])
def test_defined_gl_names_are_accepted(tmp_path, backend):
    assert _translate(
        tmp_path, COMPUTE.replace("VALUE", "float(gl_LocalInvocationID.x)"), backend
    )


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan", "slang"])
def test_defined_ray_state_is_accepted(tmp_path, backend):
    assert _translate(tmp_path, CLOSEST_HIT.replace("VALUE", "gl_HitTEXT"), backend)


def test_glsl_builtin_state_names_are_the_inventory_variables_that_are_no_builtin_value():
    items = json.loads(INVENTORY.read_text())["items"]
    variables = {
        item["name"]
        for item in items
        if item.get("category") == "builtin-variable"
        and not is_crossgl_gl_builtin(item["name"])
    }
    assert GLSL_BUILTIN_STATE_NAMES == variables


@pytest.mark.parametrize(
    "name",
    [
        "gl_MaxComputeWorkGroupSize",
        "gl_in",
        "gl_ScopeDevice",
        "gl_MeshVerticesEXT",
        "gl_HitTNV",
        "gl_FragCoord",
        "gl_ClipDistance3",
        "gl_fragcoord",
    ],
)
def test_gl_identifier_set(name):
    assert is_gl_identifier(name)


@pytest.mark.parametrize("name", ["gl_CurrentRayTimeNV", "gl_FragBogus", "gl_"])
def test_gl_identifier_set_excludes(name):
    assert not is_gl_identifier(name)

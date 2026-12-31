"""Mesh block instances use one variable per structure on both sides of the link."""

import pytest

import crosstl
from tests.test_translator.test_mesh_nested_outputs import BLOCKS
from tests.test_translator.test_spirv_struct_varyings import _decorations, _spirv

_INPUT = "CrossGL_fragment_input_input_"


@pytest.mark.parametrize("saved", [False, True])
def test_mesh_block_inputs_match_array_elements_and_frequency(tmp_path, saved):
    source = BLOCKS[".frag"].replace("v_in", "vertices").replace("p_in", "face")
    name = "input.frag"
    if saved:
        path = tmp_path / name
        path.write_text(source)
        source = crosstl.translate(str(path), "cgl", format_output=False)
        name = "saved.cgl"
    code = _spirv(tmp_path, source, name)

    assert _decorations(code, _INPUT) == {
        "vertices": {"Location 0"},
        "face": {"Location 8", "PerPrimitiveEXT"},
    }
    for block, instance in (("VertexData", "vertices"), ("PrimData", "face")):
        assert f"OpTypePointer Input %{block}\n" in code
        assert f"OpLoad %{block} %{_INPUT}{instance}\n" in code
    assert "OpCapability MeshShadingEXT" in code
    assert 'OpExtension "SPV_EXT_mesh_shader"' in code


def test_no_mesh_input_keeps_flattened_vertex_interface(tmp_path):
    # Enabling the extension alone says nothing about the preceding stage.
    source = BLOCKS[".frag"].replace("perprimitiveEXT ", "")
    code = _spirv(tmp_path, source, "ordinary.frag")
    assert _decorations(code, _INPUT) == {
        "v_in_a_uv": {"Location 0"},
        "v_in_a_n": {"Location 1"},
        "v_in_extra": {"Location 2"},
        "v_in_m": {"Location 4"},
        "p_in_c": {"Location 8"},
    }


def test_mesh_block_field_qualifiers_keep_their_variables(tmp_path):
    source = (
        BLOCKS[".frag"]
        .replace("vec3 c;", "flat vec3 c;")
        .replace("vec4 extra[2];", "flat vec4 extra[2];")
    )
    code = _spirv(tmp_path, source, "qualified.frag")
    assert _decorations(code, _INPUT) == {
        "v_in_a_uv": {"Location 0"},
        "v_in_a_n": {"Location 1"},
        "v_in_extra": {"Location 2", "Flat"},
        "v_in_m": {"Location 4"},
        "p_in_c": {"Location 8", "Flat", "PerPrimitiveEXT"},
    }


def test_per_primitive_user_structure_is_not_a_glsl_block_instance(tmp_path):
    path = tmp_path / "input.frag"
    path.write_text(BLOCKS[".frag"])
    saved = crosstl.translate(str(path), "cgl", format_output=False)
    source = saved.replace("@glsl_interface_instance(p_in)", "")
    assert source != saved
    code = _spirv(tmp_path, source)
    assert _decorations(code, _INPUT) == {
        "v_in": {"Location 0"},
        "p_in_c": {"Location 8", "PerPrimitiveEXT"},
    }


def test_integer_inside_mesh_input_still_gets_its_own_flat_variable(tmp_path):
    path = tmp_path / "input.frag"
    path.write_text(BLOCKS[".frag"])
    saved = crosstl.translate(str(path), "cgl", format_output=False)
    source = saved.replace("vec3 n;", "uvec3 n;").replace(
        "input.v_in.a.n.z", "float(input.v_in.a.n.z)"
    )
    code = _spirv(tmp_path, source)
    assert _decorations(code, _INPUT) == {
        "v_in_a_uv": {"Location 0"},
        "v_in_a_n": {"Location 1", "Flat"},
        "v_in_extra": {"Location 2"},
        "v_in_m": {"Location 4"},
        "p_in": {"Location 8", "PerPrimitiveEXT"},
    }

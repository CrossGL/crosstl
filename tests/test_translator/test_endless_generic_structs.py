"""A generic structure that holds an instance of itself has no finite size."""

import pytest

import crosstl
from crosstl.translator.semantics.endless_generic_structs import (
    EndlessGenericStructError,
)

TARGETS = ["metal", "directx", "opengl", "vulkan", "wgsl", "slang", "cuda", "hip"]

SHADER = """
shader main {
  generic<T> struct Box { T value; }
  generic<T> struct Nest { T value; %s }
  compute { void main(RWStructuredBuffer<float> o @buffer(0)) { %s } }
}
"""


def translate(tmp_path, member, body, target):
    shader = tmp_path / "nest.cgl"
    shader.write_text(SHADER % (member, body))
    return crosstl.translate(str(shader), target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("member", ["Nest<Box<T>> inner;", "Box<Nest<T>> inner[2];"])
def test_an_instance_of_an_endless_structure_is_refused(tmp_path, member, target):
    with pytest.raises(EndlessGenericStructError, match="Nest has no finite size"):
        translate(tmp_path, member, "Nest<float> n; o[0] = n.value;", target)


@pytest.mark.parametrize("target", TARGETS)
def test_an_endless_structure_that_nothing_uses_is_left_out(tmp_path, target):
    code = translate(
        tmp_path,
        "Nest<Box<T>> inner;",
        "Box<float> b; b.value = 2.0; o[0] = b.value;",
        target,
    )
    # Slang has generic structures of its own and gets the definition.
    assert target == "slang" or "Nest" not in code


def test_structures_that_hold_others_are_finite(tmp_path):
    code = translate(
        tmp_path,
        "Box<Box<T>> inner;",
        "Nest<float> n; n.value = 2.0; o[0] = n.value;",
        "metal",
    )
    assert "Nest_float n" in code

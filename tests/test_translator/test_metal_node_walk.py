"""The Metal name and resource scans visit aliases once, in stack order."""

from types import SimpleNamespace

import pytest

from crosstl.translator.ast import (
    ExecutionModel,
    FunctionCallNode,
    IdentifierNode,
    ShaderNode,
)
from crosstl.translator.codegen import metal_hlsl_resources
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.metal_nodes import iter_metal_nodes


def test_values_in_containers_and_metadata():
    first = IdentifierNode("first")
    last = IdentifierNode("last")
    hidden = IdentifierNode("hidden")
    root = SimpleNamespace(
        tail=(last, first),
        ignored=[None, False, 123, 4.5, "name", object()],
        mapping={hidden: [last], "alias": {first}},
        parent=hidden,
        annotations=[hidden],
    )
    first.owner = root
    assert list(iter_metal_nodes(root)) == [root, first, last]


def test_edits_to_a_yielded_object_are_visible():
    before = IdentifierNode("before")
    after = IdentifierNode("after")
    pending = []
    root = SimpleNamespace(pending=pending, value=before)
    nodes = iter_metal_nodes(root)
    assert next(nodes) is root
    root.value = after
    assert next(nodes) is after
    pending.append(before)
    assert list(nodes) == [before]


@pytest.mark.parametrize(
    "image, store, expected",
    [
        (IdentifierNode("texture0"), True, {"texture0"}),
        (IdentifierNode("local"), True, True),
        (IdentifierNode("local"), False, set()),
        (FunctionCallNode("choose", []), False, True),
    ],
)
def test_resource_setup_checks_fences_and_all_names_in_one_walk(
    monkeypatch, image, store, expected
):
    program = ShaderNode("S", ExecutionModel.COMPUTE_KERNEL)
    program.global_variables = [IdentifierNode("texture0")]
    # The stack visits the load first, even when it requires fencing all images.
    program.uses = [IdentifierNode("later")]
    if store:
        program.uses.append(
            FunctionCallNode("imageStore", [IdentifierNode("texture0")])
        )
    program.uses.append(FunctionCallNode(IdentifierNode("imageLoad"), [image]))
    generator = MetalCodeGen()
    names = generator.collect_metal_program_identifier_names(program)
    assert "later" in names
    assert generator.collect_metal_read_after_write_images(program) == expected

    walks = []

    def counted(root):
        walks.append(root)
        return iter_metal_nodes(root)

    monkeypatch.setattr(metal_hlsl_resources, "iter_metal_nodes", counted)
    generator.reset_metal_program_resource_state(program)
    assert walks == [program]
    assert generator.metal_program_identifier_names == names
    assert generator.metal_fenced_image_names == expected

    program.uses.clear()
    generator.reset_metal_program_resource_state(program)
    assert "later" not in generator.metal_program_identifier_names
    assert generator.metal_fenced_image_names == set()


def test_custom_collectors_still_run_in_order():
    class Custom(MetalCodeGen):
        def collect_metal_read_after_write_images(self, ast):
            return {"custom"}

        def collect_metal_program_identifier_names(self, ast):
            return (
                super().collect_metal_program_identifier_names(ast)
                | self.metal_fenced_image_names
            )

    generator = Custom()
    program = ShaderNode("S", ExecutionModel.COMPUTE_KERNEL)
    names = MetalCodeGen().collect_metal_program_identifier_names(program)
    generator.reset_metal_program_resource_state(program)
    assert generator.metal_program_identifier_names == names | {"custom"}

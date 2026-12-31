"""Cloning a pattern or a shader gives every mapped child its own subtree."""

from collections import defaultdict

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.semantics import apply_rule_carrying
from crosstl.translator.semantics.rewrite import clone, separate_shared_nodes, set_child
from crosstl.translator.semantics.subroutines import lower_subroutines
from tests.kernel_value_helpers import run_code

PROBE = """
    shader Matched {
        struct Pair { int left; int right; };
        int difference(Pair pair) {
            int value = 0;
            match pair {
                Pair { left, right } => { value = left - right; }
            }
            return value;
        }
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer int* inputData;
            buffer int* outputData;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                outputData[i] = difference(Pair(inputData[i], 7));
            }
        }
    }
"""


def _fields(node):
    return next(n for n in node.walk() if isinstance(n, A.StructPatternNode))


def test_cloned_pattern_bindings_do_not_change_the_original():
    program = parse(PROBE)
    original = _fields(program)
    original.alias = original.field_patterns
    duplicate = _fields(clone(program.functions[0]))
    assert duplicate.field_patterns is duplicate.alias
    assert list(duplicate.field_patterns) == ["left", "right"]
    set_child(duplicate, "field_patterns", "left", A.IdentifierPatternNode("first"))
    assert original.field_patterns["left"].name == "left"
    assert duplicate.field_patterns["left"].name == "first"
    assert duplicate.field_patterns["right"] is not original.field_patterns["right"]
    assert duplicate.field_patterns["right"].parent is None


def test_flipping_a_copied_subtraction_keeps_the_original_results(tmp_path):
    program = parse(PROBE)
    other = parse(PROBE)
    other.functions[0] = clone(program.functions[0])
    pattern = _fields(other.functions[0])
    for field, binding in (("left", "right"), ("right", "left")):
        set_child(pattern, "field_patterns", field, A.IdentifierPatternNode(binding))

    values = [1, -2, 3, 4, -12, 17, 10, 11]
    guards = [-123, 91, 72]
    for shader, sign in ((program, 1), (other, -1)):
        apply_rule_carrying(shader, "cgl", "vulkan")
        assembly = VulkanSPIRVCodeGen().generate(shader)
        buffers = [("i", values), ("i", [800] * len(values) + guards)]
        source, output = run_code(tmp_path, None, assembly, buffers, len(values))
        assert source == values
        assert output == [(value - 7) * sign for value in values] + guards


def test_separate_shared_patterns_in_two_arguments():
    binding = A.IdentifierPatternNode("x")
    pattern = A.StructPatternNode("Point", {"x": binding})
    pair = A.ConstructorPatternNode("Pair", [pattern, pattern])
    separate_shared_nodes(pair)
    first, second = pair.arguments
    assert first is not second
    assert first.field_patterns["x"] is not second.field_patterns["x"]
    second.field_patterns["x"].name = "y"
    assert first.field_patterns["x"].name == "x"


def test_mapped_children_keep_the_dictionary_type_and_non_node_values():
    fields = defaultdict(A.WildcardPatternNode, x=A.IdentifierPatternNode("x"))
    pattern = A.StructPatternNode("Point", fields)
    pattern.extra = {"binding": fields["x"], "metadata": object()}
    duplicate = clone(pattern)
    assert isinstance(duplicate.field_patterns["missing"], A.WildcardPatternNode)
    assert "missing" not in fields
    assert duplicate.extra["binding"] is not fields["x"]
    assert duplicate.extra["metadata"] is pattern.extra["metadata"]


def test_a_binding_copy_can_change_the_source_dictionary():
    class Binding(A.IdentifierPatternNode):
        def __copy__(self):
            fields["added"] = A.IdentifierPatternNode("extra")
            fields["right"] = A.IdentifierPatternNode("updated")
            return A.IdentifierPatternNode(self.name)

    fields = {"left": Binding("left"), "right": A.IdentifierPatternNode("right")}
    duplicate = clone(A.StructPatternNode("Pair", fields))
    assert fields["right"].name == "updated"
    assert list(duplicate.field_patterns) == ["left", "right"]
    assert duplicate.field_patterns["right"].name == "right"


def test_cloning_a_shader_keeps_every_entry_of_the_same_stage():
    program = parse("""
        shader Probe {
            compute { @stage_entry void first() {} }
            compute { @stage_entry void second() {} }
        }
    """)
    duplicate = clone(program)
    stage = A.ShaderStage.COMPUTE
    original = program.stages.all_for_stage(stage)
    copied = duplicate.stages.all_for_stage(stage)
    assert [s.entry_point.name for s in copied] == ["first", "second"]
    assert duplicate.stages[stage] is copied[0]
    assert all(a is not b for a, b in zip(copied, original))
    copied[1].entry_point.name = "third"
    assert original[1].entry_point.name == "second"


def test_subroutine_selectors_are_added_once_to_each_copied_call():
    shader = parse("""
        shader Choice {
            @subroutine int Number();
            @subroutine(Number) int one() { return 1; }
            @subroutine(Number) int two() { return 2; }
            Number pick @subroutine;
            int combine(int a, int b) { return a + b; }
            int sum() { return combine(pick(), pick()); }
        }
    """)
    function = next(f for f in shader.functions if f.name == "sum")
    call = next(n for n in function.walk() if isinstance(n, A.FunctionCallNode))
    call.arguments[1] = call.arguments[0]
    separate_shared_nodes(shader)
    lower_subroutines(shader, "vulkan")
    first, second = call.arguments
    assert first is not second
    assert first.args is first.arguments and second.args is second.arguments
    assert [argument.name for argument in first.args] == ["pick"]
    assert [argument.name for argument in second.args] == ["pick"]


def test_adding_the_first_stage_or_binding_does_not_change_the_source():
    shader = parse("shader Empty { void main() {} }")
    duplicate = clone(shader)
    stage = A.ShaderStage.COMPUTE
    duplicate.stages.append(stage, A.StageNode(stage, duplicate.functions[0]))
    assert not shader.stages

    pattern = A.StructPatternNode("Pair", {}, has_rest=True)
    duplicate = clone(pattern)
    duplicate.field_patterns["left"] = A.IdentifierPatternNode("x")
    assert not pattern.field_patterns

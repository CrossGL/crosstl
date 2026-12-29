"""GLSL output types each node of an expression a bounded number of times.

Generating ``max(z, max(z, ...))`` typed the arguments of each call more than once per level, which made
GLSL output exponential in the nesting depth, and a long ``a + b + ...`` sum retyped the whole left operand
at every operator, which made it quadratic. The tests count the uncached type computations, so they are
independent of the machine's speed, and check that the memoised types leave the output unchanged.
"""

import pytest

import crosstl.translator.codegen.opengl_call_arguments as call_arguments
import crosstl.translator.codegen.opengl_resource_bindings as bindings
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.opengl_values import OpenGLArithmeticConversionError
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def test_plain_types_skip_generic_specialization(monkeypatch):
    generator = GLSLCodeGen()
    generator.enforce_concrete_glsl_types = True

    def unexpected(*args):
        pytest.fail("a type without arguments has no specialization")

    monkeypatch.setattr(bindings, "generic_enum_specialized_type_name", unexpected)
    monkeypatch.setattr(bindings, "generic_struct_specialized_type_name", unexpected)
    monkeypatch.setattr(generator, "materialized_generic_type_name", unexpected)
    assert generator.map_type("float") == "float"
    assert generator.map_type("vec3") == "vec3"
    assert generator.map_type("uint[4]") == "uint[4]"


def test_type_arguments_after_alias_resolution_and_substitution():
    generator = GLSLCodeGen()
    generator.enforce_concrete_glsl_types = True
    generator.current_type_aliases = {"Position": "vec<float, 3>"}
    generator.generic_type_parameter_names = {"T"}
    assert generator.map_type("Position") == "vec3"
    assert generator.map_type("Node_float<float>") == "Node_float"
    with pytest.raises(
        bindings.OpenGLTemplateTypeError, match="unresolved template type 'T'"
    ):
        generator.map_type("T")
    generator.current_generic_function_substitutions = {"T": "vec<float, 2>"}
    assert generator.map_type("T") == "vec2"


@pytest.mark.parametrize("profile", [None, "gles"])
def test_value_type_info_resolves_and_maps_each_query_once(monkeypatch, profile):
    generator = GLSLCodeGen(target_profile=profile)
    generator.current_type_aliases = {}
    normalization, mapping = [], []
    normalize = generator.glsl_normalized_source_type
    map_type = generator.map_type

    def normalized(name):
        normalization.append(name)
        return normalize(name)

    def mapped(name):
        mapping.append(name)
        return map_type(name)

    monkeypatch.setattr(generator, "glsl_normalized_source_type", normalized)
    monkeypatch.setattr(generator, "map_type", mapped)
    for source, target, signed in [
        ("short", "int", True),
        ("ushort", "uint", False),
        ("float", "float", None),
    ]:
        normalization.clear()
        mapping.clear()
        generator.current_type_aliases["Count"] = f"const {source} &"
        info = generator.glsl_value_type_info("Count")
        assert info["source"] == source
        assert info["family"] == info["mapped"] == target
        assert normalization == ["Count"]
        assert mapping == [source]
        if signed is None:
            assert info["narrow"] is None
        else:
            assert info["narrow"] == {
                "signed": signed,
                "bits": 16,
                "width": 1,
                "mapped": target,
            }


def test_alias_cycles_through_qualifiers_still_name_the_chain():
    generator = GLSLCodeGen()
    generator.current_type_aliases = {"A": "const B &", "B": "volatile A"}
    with pytest.raises(
        bindings.OpenGLRefusal, match="Cyclic OpenGL type alias: A -> B -> A"
    ):
        generator.glsl_value_type_info("A")


def test_string_subclasses_with_type_information_still_use_the_node_name():
    class NamedType(str):
        name = "Count"

    generator = GLSLCodeGen()
    generator.current_type_aliases = {"Count": "short"}
    assert generator.map_type(NamedType("float")) == "int"
    assert generator.map_type("float") == "float"


def _program(expression):
    return f"""
shader Probe {{
    compute {{
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        float helper(float a, float b) {{ return a * b + 1.0; }}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            float z = data[i];
            data[i] = {expression};
        }}
    }}
}}
"""


def _nested(form, depth):
    expression = "z"
    for level in range(depth):
        expression = form.format(inner=expression, level=level)
    return expression


def _sum(terms):
    return " + ".join(f"data[{index}]" for index in range(terms))


FORMS = {
    "max": "max(z * {level}.0, {inner})",
    "clamp": "clamp({inner}, z, 2.0)",
    "mix": "mix(z, {inner}, 0.5)",
    "helper": "helper({inner}, z)",
    "vector": "vec3(z, {inner}, 1.0).y",
    "integer-max": "max(1, int({inner}))",
}


def _generate(source):
    ast = Parser(Lexer(source).get_tokens()).parse()
    return GLSLCodeGen().generate(ast)


def _counted_generation(monkeypatch, source):
    calls = [0]
    uncached = GLSLCodeGen.glsl_source_expression_type_uncached

    def counting(self, expression):
        calls[0] += 1
        return uncached(self, expression)

    monkeypatch.setattr(GLSLCodeGen, "glsl_source_expression_type_uncached", counting)
    code = _generate(source)
    monkeypatch.undo()
    return code, calls[0]


def _uncached_generation(monkeypatch, source):
    monkeypatch.setattr(
        call_arguments,
        "cached_glsl_source_expression_type",
        lambda generator, expression, compute: compute(expression),
    )
    code = _generate(source)
    monkeypatch.undo()
    return code


@pytest.mark.parametrize("form", sorted(FORMS))
def test_nested_call_typing_grows_linearly(monkeypatch, form):
    _, shallow = _counted_generation(monkeypatch, _program(_nested(FORMS[form], 6)))
    _, deep = _counted_generation(monkeypatch, _program(_nested(FORMS[form], 12)))
    # Linear growth doubles the count; the exponential form multiplied it by about 2**6.
    assert deep <= 3 * shallow, (form, shallow, deep)


def test_long_sum_typing_grows_linearly(monkeypatch):
    _, shallow = _counted_generation(monkeypatch, _program(_sum(20)))
    _, deep = _counted_generation(monkeypatch, _program(_sum(40)))
    assert deep <= 3 * shallow, (shallow, deep)


@pytest.mark.parametrize("form", sorted(FORMS))
def test_memoised_types_leave_the_output_unchanged(monkeypatch, form):
    source = _program(_nested(FORMS[form], 5))
    assert _generate(source) == _uncached_generation(monkeypatch, source)


def test_memoised_sum_leaves_the_output_unchanged(monkeypatch):
    source = _program(_sum(12))
    assert _generate(source) == _uncached_generation(monkeypatch, source)


def test_mapped_numeric_types_keep_aliases_and_user_names_in_scope():
    generator = GLSLCodeGen()
    generator.current_type_aliases = {"Count": "const short &"}
    signed = generator.glsl_value_type_info("Count")
    assert signed["narrow"]["signed"] is True
    assert signed["mapped"] == "int"
    generator.current_type_aliases["Count"] = "volatile ushort"
    other = generator.glsl_value_type_info("Count")
    assert other["narrow"]["signed"] is False
    assert other["mapped"] == "uint"
    assert generator.map_type("uint") == "uint"
    generator.current_generic_function_substitutions = {"uint": "vec<float, 2>"}
    assert generator.map_type("uint") == "vec2"
    generator.current_generic_function_substitutions = {}
    generator.enum_type_names = {"uint"}
    assert generator.map_type("uint") == "int"
    generator.enum_type_names.clear()
    generator.glsl_type_identifier_names["uint"] = "uint_record"
    assert generator.map_type("uint") == "uint_record"


@pytest.mark.parametrize("profile", [None, "gles"])
def test_binary_conversion_queries_map_each_operand_once_in_its_scope(
    monkeypatch, profile
):
    generator = GLSLCodeGen(target_profile=profile)
    mapped = []
    map_type = generator.map_type

    def count(name):
        mapped.append(name)
        return map_type(name)

    monkeypatch.setattr(generator, "map_type", count)
    for left, right, operator, common, targets in [
        ("short", "short", "+", "int", ("int", "int")),
        ("int", "uint", "+", "uint", ("uint", "uint")),
        ("half", "int2", "+", "half2", ("float", "half2")),
        ("half", "float", "+", "float", ("float", "float")),
        ("bfloat16", "bfloat16", "*", "bfloat16", ("float", "float")),
        ("int64_t", "uint64_t", "<<", "int64_t", ("int64_t", "uint")),
    ]:
        generator.current_type_aliases = {
            "L": f"const {left} &",
            "R": f"volatile {right}",
        }
        for query, expected in [
            (generator.glsl_common_arithmetic_type, common),
            (generator.glsl_binary_operand_conversion_types, targets),
        ]:
            mapped.clear()
            assert query("L", "R", operator) == expected
            assert mapped == [left, right]


def test_resolved_operands_keep_source_names_in_conversion_refusals():
    generator = GLSLCodeGen()
    generator.current_type_aliases = {"L": "float4", "R": "uint3"}
    assert generator.glsl_common_arithmetic_type("L", "R", "+") is None
    with pytest.raises(OpenGLArithmeticConversionError) as caught:
        generator.glsl_binary_operand_conversion_types("L", "R", "+", fail_closed=True)
    assert caught.value.reason == "vector-width-mismatch"
    assert caught.value.operand_types == ("L", "R")
    assert caught.value.operator == "+"


def test_plain_numeric_types_skip_resource_and_matrix_resolution(monkeypatch):
    generator = GLSLCodeGen()

    def unexpected(*args):
        pytest.fail("a mapped numeric type needs no resource or emulated matrix")

    monkeypatch.setattr(generator, "canonical_resource_type", unexpected)
    monkeypatch.setattr(generator, "glsl_emulated_matrix_mapped_type", unexpected)
    for source, expected in [
        ("float", "float"),
        ("u32", "uint"),
        ("bfloat16", "float"),
        ("float3", "vec3"),
    ]:
        assert generator.map_type(source) == expected


def test_numeric_spellings_skip_unrelated_alias_and_generic_lookups(monkeypatch):
    generator = GLSLCodeGen()
    generator.current_type_aliases["Count"] = "int"
    generator.current_generic_function_substitutions["T"] = "vec2"

    def unexpected(*args):
        pytest.fail("unshadowed numeric names need no alias or generic resolution")

    monkeypatch.setattr(generator, "resolve_glsl_type_alias", unexpected)
    monkeypatch.setattr(bindings, "substitute_generic_type_name", unexpected)
    assert generator.map_type("i32") == "int"
    assert generator.map_type("uint") == "uint"
    assert generator.map_type("float3") == "vec3"


def test_numeric_name_checks_follow_live_aliases_and_nested_substitutions():
    generator = GLSLCodeGen()
    assert generator.map_type("int") == "int"
    generator.current_generic_function_substitutions["int"] = "uint"
    assert generator.map_type("int") == "uint"
    assert generator.map_type("atomic<int>") == "uint"
    generator.current_type_aliases["int"] = "vec2"
    assert generator.map_type("int") == "vec2"
    generator.current_type_aliases.update({"int": "uint", "uint": "int"})
    with pytest.raises(bindings.OpenGLRefusal, match="int -> uint -> int"):
        generator.map_type("int")
    generator.current_type_aliases.clear()
    generator.current_generic_function_substitutions.clear()
    assert generator.map_type("int") == "int"


def test_an_unbounded_expression_needs_no_operand_range_checks(monkeypatch):
    from crosstl.translator.ast import BinaryOpNode, IdentifierNode

    generator = GLSLCodeGen()
    expression = BinaryOpNode(IdentifierNode("i"), "+", IdentifierNode("j"))

    def unnecessary(*args, **kwargs):
        pytest.fail("an unbounded result cannot be used for a pointer offset")

    monkeypatch.setattr(generator, "glsl_integer_type_domain", unnecessary)
    for strict in (False, True):
        assert (
            generator.glsl_checked_private_pointer_interval(
                expression, {}, {}, require_arithmetic_types=strict
            )
            is None
        )
    monkeypatch.setattr(generator, "glsl_congruent_storage_interval", unnecessary)
    assert (
        generator.glsl_checked_private_pointer_interval(
            expression, {}, {}, destination_type="uint"
        )
        is None
    )


def test_only_stores_can_recover_a_provably_congruent_unsigned_wrap():
    from crosstl.translator.ast import BinaryOpNode, IdentifierNode

    generator = GLSLCodeGen()
    generator.local_variable_source_types = {"i": "uint", "j": "uint"}
    expression = BinaryOpNode(IdentifierNode("i"), "-", IdentifierNode("j"))
    facts = {"i": (0, 2), "j": (1, 4)}
    checked = generator.glsl_checked_private_pointer_interval
    assert checked(expression, facts, {}) is None
    assert checked(expression, facts, {}, destination_type="uint") == (-4, 1)
    assert checked(expression, facts, {}, destination_type="uint64_t") is None


@pytest.mark.parametrize("strict", [False, True])
def test_range_checks_still_reject_intermediate_overflow(monkeypatch, strict):
    from crosstl.translator.ast import (
        BinaryOpNode,
        IdentifierNode,
        LiteralNode,
        PrimitiveType,
    )

    generator = GLSLCodeGen()
    generator.local_variable_source_types = {"i": "int"}
    one = LiteralNode(1, PrimitiveType("int"))
    inner = BinaryOpNode(IdentifierNode("i"), "+", one)
    expression = BinaryOpNode(inner, "-", one)
    original = generator.glsl_private_pointer_interval
    roots = []

    def traced(node, *args, **kwargs):
        if node is expression:
            roots.append(node)
        return original(node, *args, **kwargs)

    monkeypatch.setattr(generator, "glsl_private_pointer_interval", traced)
    for value, expected in [(3, (3, 3)), (2**31 - 1, None)]:
        roots.clear()
        assert (
            generator.glsl_checked_private_pointer_interval(
                expression, {"i": (value, value)}, {}, require_arithmetic_types=strict
            )
            == expected
        )
        assert roots == [expression]


def test_interval_annotation_uses_the_scanned_functions_lexical_bindings(monkeypatch):
    annotate = GLSLCodeGen.annotate_glsl_control_flow_intervals
    reused = set()

    def record(self, function, *, lexical=None):
        if lexical is not None:
            assert lexical == self.glsl_scalar_array_view_lexical_bindings(function)
            reused.add(function.name)
        return annotate(self, function, lexical=lexical)

    monkeypatch.setattr(GLSLCodeGen, "annotate_glsl_control_flow_intervals", record)
    source = _program("helper(z, data[i + 2u])")
    assert "helper(" in _generate(source)
    assert {"main", "helper"} <= reused

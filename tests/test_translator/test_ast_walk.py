"""The iterative AST walk and the binding allocator keep their previous results.

``walk_ast_values`` replaced four copies of a recursive generator, and the GLSL
binding search replaced a rescan-until-stable loop. The references below are the
previous implementations, kept verbatim.
"""

import enum
import random
from collections import OrderedDict, defaultdict

import pytest

from crosstl.translator.ast import (
    AST_CHILD_FIELD_EXCLUSIONS,
    ASTNode,
    ConstructorPatternNode,
    FunctionCallNode,
    IdentifierNode,
    IdentifierPatternNode,
    StructPatternNode,
    iter_ast_child_nodes,
)
from crosstl.translator.codegen.ast_walk import walk_ast_values
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def reference_walk(root):
    visited = set()

    def walk(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return
        if isinstance(value, dict):
            for item in value.values():
                yield from walk(item)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                yield from walk(item)
            return

        value_id = id(value)
        if value_id in visited:
            return
        visited.add(value_id)
        yield value

        if hasattr(value, "__dict__"):
            for child in vars(value).values():
                yield from walk(child)

    yield from walk(root)


def reference_iter_ast_child_nodes(value):
    if isinstance(value, ASTNode):
        yield value
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from reference_iter_ast_child_nodes(item)
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from reference_iter_ast_child_nodes(item)


def reference_child_nodes(node):
    yielded_fields = []
    for field_name, value in vars(node).items():
        if field_name in AST_CHILD_FIELD_EXCLUSIONS:
            continue
        if isinstance(value, (ASTNode, list, tuple, dict, set)):
            if any(value is earlier for earlier in yielded_fields):
                continue
            yielded_fields.append(value)
        yield from reference_iter_ast_child_nodes(value)


def reference_next_binding(used_bindings, namespace, binding, count):
    count = max(count or 1, 1)
    ranges = used_bindings.get(namespace, [])
    while True:
        end = binding + count - 1
        conflict_end = None
        for used_start, used_end, _ in ranges:
            if binding <= used_end and used_start <= end:
                conflict_end = (
                    used_end if conflict_end is None else max(conflict_end, used_end)
                )
        if conflict_end is None:
            return binding
        binding = conflict_end + 1


class Node:
    def __init__(self, label):
        self.label = label


class Slotted:
    __slots__ = ("child",)

    def __init__(self, child):
        self.child = child


def random_graph(seed, size=60):
    rng = random.Random(seed)
    nodes = [Node(index) for index in range(size)]

    def value(depth):
        roll = rng.random()
        if depth > 3 or roll < 0.25:
            return rng.choice([None, 1, 2.5, True, "text", rng.choice(nodes)])
        if roll < 0.45:
            return [value(depth + 1) for _ in range(rng.randint(0, 3))]
        if roll < 0.55:
            return tuple(value(depth + 1) for _ in range(rng.randint(0, 3)))
        if roll < 0.65:
            return {f"k{i}": value(depth + 1) for i in range(rng.randint(0, 3))}
        if roll < 0.72:
            return {rng.choice(nodes) for _ in range(rng.randint(0, 3))}
        if roll < 0.8:
            return Slotted(value(depth + 1))
        return rng.choice(nodes)

    for node in nodes:
        for field in range(rng.randint(0, 4)):
            setattr(node, f"field{field}", value(0))
    return [nodes[0], nodes[1:5], {"rest": nodes[5:]}]


@pytest.mark.parametrize("seed", range(25))
def test_walk_matches_recursive_reference(seed):
    root = random_graph(seed)
    assert [id(value) for value in walk_ast_values(root)] == [
        id(value) for value in reference_walk(root)
    ]


class Flavor(enum.IntEnum):
    PLAIN = 1


class Label(str):
    pass


class Hybrid:
    __slots__ = ("child", "__dict__")

    def __init__(self, child):
        self.child = child


def test_walk_classifies_container_and_scalar_subclasses_like_reference():
    # The walk decides per type whether a value is skipped, unpacked or yielded.
    # Subclasses of the scalar and container types, values without a
    # ``__dict__`` and values of types first met deep inside a graph must still
    # be treated exactly as the instance checks of the reference treat them.
    shared = Node("shared")
    tail = defaultdict(list, {"a": [shared, Flavor.PLAIN]})
    root = Node("root")
    root.fields = OrderedDict(
        [
            ("enum", Flavor.PLAIN),
            ("label", Label("text")),
            ("bytes", b"raw"),
            ("frozen", frozenset({shared})),
            ("slotted", Slotted(Node("hidden"))),
            ("hybrid", Hybrid(Node("hybrid-child"))),
            ("tail", tail),
            ("again", [shared, (Label("x"), shared)]),
        ]
    )
    root.method = Node.__init__
    assert [id(value) for value in walk_ast_values(root)] == [
        id(value) for value in reference_walk(root)
    ]


def test_child_nodes_match_generator_reference():
    ast = Parser(Lexer(SHADER).get_tokens()).parse()
    nodes = list(ast.walk())
    assert len(nodes) > 20
    first, second = IdentifierNode("a"), IdentifierNode("b")
    synthetic = IdentifierNode("synthetic")
    shared_list = [first, {"nested": (second, [first])}, "text", None]
    synthetic.left = shared_list
    synthetic.right = shared_list
    synthetic.target = first
    synthetic.lookup = {"x": {second}, "y": OrderedDict(z=[synthetic])}
    synthetic.annotations = {"skip": second}
    nodes.append(synthetic)
    for node in nodes:
        assert [id(child) for child in node.child_nodes()] == [
            id(child) for child in reference_child_nodes(node)
        ]
    for value in (shared_list, synthetic.lookup, first, "text", None, 3):
        assert [id(child) for child in iter_ast_child_nodes(value)] == [
            id(child) for child in reference_iter_ast_child_nodes(value)
        ]


def test_scalar_nodes_in_call_fields_are_visited_once():
    class LabelNode(str, ASTNode):
        pass

    class CountNode(int, ASTNode):
        pass

    callee, argument = LabelNode(""), CountNode(0)
    call = FunctionCallNode(callee, [argument])
    call.value = argument
    call.value_alias = call.value
    # A direct field and a list element are distinct uses. The aliases
    # function/name, arguments/args and value/value_alias are not.
    expected = [callee, argument, argument]
    assert list(reference_child_nodes(call)) == expected
    assert list(call.child_nodes()) == expected
    assert list(call.walk()) == [call, callee, argument]


def test_structural_fields_do_not_require_a_truth_value():
    class Expression(ASTNode):
        def __bool__(self):
            raise AssertionError("expressions cannot be used as Python conditions")

    root, child = ASTNode(), Expression()
    root.expression = child
    root.alias = child
    assert list(root.child_nodes()) == [child]


def test_pattern_container_aliases_do_not_require_a_truth_value():
    class Members(dict):
        def __bool__(self):
            raise AssertionError("members cannot be used as Python conditions")

    class Arguments(list):
        def __bool__(self):
            raise AssertionError("arguments cannot be used as Python conditions")

    leaf = IdentifierPatternNode("value")
    variant = ConstructorPatternNode("Some", Arguments([leaf]))
    variant.alias = variant.arguments
    record = StructPatternNode("Record", Members(payload=variant))
    record.alias = record.field_patterns
    assert list(record.child_nodes()) == [variant]
    assert list(variant.child_nodes()) == [leaf]
    assert list(record.walk()) == [record, variant, leaf]
    assert list(walk_ast_values(record)) == [record, variant, leaf]


@pytest.mark.parametrize("container", [list, tuple, set])
def test_codegen_walk_uses_custom_iterators_even_if_the_container_looks_empty(
    container,
):
    leaf = IdentifierNode("value")

    class Children(container):
        def __iter__(self):
            yield leaf

    other = IdentifierNode("other")
    assert list(walk_ast_values([Children(), other, leaf])) == [leaf, other]


@pytest.mark.parametrize("codegen", [GLSLCodeGen, HLSLCodeGen])
def test_selected_entry_keeps_calls_inside_a_false_valued_statement_list(codegen):
    class Statements(list):
        def __bool__(self):
            return False

    source = """shader Demo {
        RWStructuredBuffer<int> data @set(0) @binding(0);
        int twice(int x) { return x * 2; }
        int unused(int x) { return x + 17; }
        @compute void first() { data[2] = twice(data[1]); }
        @compute void second() { data[2] = unused(data[1]); }
    }"""
    program = Parser(Lexer(source).get_tokens()).parse()
    plain = codegen().generate_entry(program, "first")
    first = next(f for f in program.functions if f.name == "first")
    first.body.statements = Statements(first.body.statements)
    scoped = codegen().entry_scoped_ast(program, "first")
    assert [f.name for f in scoped.functions] == ["twice", "first"]
    assert codegen().generate_entry(program, "first") == plain


def test_child_snapshot_survives_layout_reuse_and_field_replacement():
    root = ASTNode()
    first, second = IdentifierNode("a"), IdentifierNode("b")
    root.head = first
    root.tail = [second]
    root.alias = root.tail
    snapshot = root.child_nodes()

    root.head = "label"
    root.tail[:] = [first]
    assert list(snapshot) == [first, second]
    assert list(root.child_nodes()) == [first]
    root.last = second
    assert list(root.walk()) == [root, first, second]


def test_walk_reads_children_after_resuming():
    def pruned(walk):
        root = Node("root")
        root.keep = Node("keep")
        root.drop = Node("drop")
        labels = []
        for node in walk(root):
            labels.append(node.label)
            if node is root:
                del node.drop
        return labels

    assert pruned(walk_ast_values) == pruned(reference_walk) == ["root", "keep"]


def test_unset_fields_do_not_hide_children_or_test_their_truth_value():
    class Expression:
        def __bool__(self):
            raise AssertionError("a node is not a Python condition")

    root, child, tail = Expression(), Expression(), Expression()
    root.value = None
    root.operands = [None, child, None, child]
    child.parent = root
    walk = walk_ast_values([None, root, None])
    assert next(walk) is root
    assert next(walk) is child
    child.result = tail
    assert list(walk) == [tail]


def test_walk_handles_nesting_deeper_than_the_recursion_limit():
    root = node = Node(0)
    for index in range(1, 20000):
        node.next = Node(index)
        node = node.next
    assert [value.label for value in walk_ast_values(root)] == list(range(20000))


SHADER = """
shader WalkShader {
    struct Data { vec4 value; };
    cbuffer Params { float scale; };
    float helper(float x) { return x * scale + 1.0; }
    compute {
        @workgroup_size(8, 1, 1)
        void main() {
            float total = 0.0;
            for (int i = 0; i < 4; i++) { total += helper(float(i)); }
        }
    }
}
"""


@pytest.mark.parametrize(
    ("codegen", "method"),
    [
        (GLSLCodeGen, "walk_ast"),
        (HLSLCodeGen, "walk_ast"),
        (SlangCodeGen, "walk_ast"),
        (VulkanSPIRVCodeGen, "walk_ast_nodes"),
    ],
)
def test_codegen_walkers_match_reference_on_a_parsed_shader(codegen, method):
    ast = Parser(Lexer(SHADER).get_tokens()).parse()
    walker = getattr(codegen.__new__(codegen), method)
    assert [id(value) for value in walker(ast)] == [
        id(value) for value in reference_walk(ast)
    ]


@pytest.mark.parametrize("seed", range(40))
def test_next_binding_matches_rescanning_reference(seed):
    rng = random.Random(seed)
    used = {"space": []}
    for _ in range(rng.randint(0, 30)):
        start = rng.randint(0, 40)
        used["space"].append((start, start + rng.randint(-1, 6), "name"))
    generator = GLSLCodeGen.__new__(GLSLCodeGen)
    for binding in range(0, 50, 3):
        for count in (None, 0, 1, 2, 5, 9):
            for namespace in ("space", "other"):
                assert generator.next_available_resource_binding_from(
                    used, namespace, binding, count
                ) == reference_next_binding(used, namespace, binding, count)


@pytest.mark.parametrize("codegen", [GLSLCodeGen, HLSLCodeGen])
def test_lowered_program_scans_each_body_once_and_leaves_other_roots_live(
    monkeypatch, codegen
):
    from crosstl.translator.ast import FunctionNode
    from crosstl.translator.codegen import ast_walk

    shader = Parser(Lexer(SHADER).get_tokens()).parse()
    function = next(
        item
        for item in reference_walk(shader)
        if isinstance(item, FunctionNode) and item.body is not None
    )
    body = function.body
    visited = []

    def count(root):
        visited.append(id(root))
        return walk_ast_values(root)

    monkeypatch.setattr(ast_walk, "walk_ast_values", count)
    generator = codegen()
    if codegen is HLSLCodeGen:
        generator.keep_program_functions(shader)
    else:
        generator.glsl_lowered_program = ast_walk.WalkedProgram(shader)
    for _ in range(2):
        assert list(generator.walk_ast(shader)) == list(reference_walk(shader))
    assert visited.count(id(shader)) == 1
    first = generator.walk_ast(body)
    second = generator.walk_ast(body)
    expected = [id(item) for item in reference_walk(body)]
    assert [id(node) for node in second] == expected
    assert [id(node) for node in first] == expected
    assert visited.count(id(body)) == 1
    function.body = [IdentifierNode("replacement")]
    assert [node.name for node in generator.walk_ast(function.body)] == ["replacement"]
    function.body.append(IdentifierNode("appended"))
    assert [node.name for node in generator.walk_ast(function.body)] == [
        "replacement",
        "appended",
    ]


def test_shared_body_descendants_cannot_multiply_the_program_walk():
    from crosstl.translator.ast import FunctionNode
    from crosstl.translator.codegen.ast_walk import WalkedProgram

    shared = [IdentifierNode(str(index)) for index in range(100)]
    functions = [
        FunctionNode(f"f{i}", "void", [], [*shared, IdentifierNode("local")])
        for i in range(10)
    ]
    lowered = WalkedProgram(functions)
    for function in functions:
        for _ in range(2):
            assert list(lowered.walk(function.body)) == list(
                reference_walk(function.body)
            )
    assert sum(map(len, lowered._walks.values())) <= len(
        list(reference_walk(functions))
    )


def test_spirv_metadata_shares_walks_only_until_the_pass_ends(monkeypatch):
    from crosstl.translator.codegen import ast_walk

    shader = Parser(Lexer(SHADER).get_tokens()).parse()
    generator = VulkanSPIRVCodeGen()
    functions = generator.collect_ast_functions(shader)
    function = next(node for node in functions if node.body is not None)
    body = function.body
    visited = []

    def count(root):
        visited.append(id(root))
        return walk_ast_values(root)

    scans = []
    original = generator.walk_ast_nodes

    def scan(root):
        if root is shader:
            scans.append(root)
        return original(root)

    def inspect(program):
        for _ in range(2):
            # Each caller can filter its own list and iterate the same body.
            found = generator.collect_ast_functions(program)
            assert found == functions
            found.clear()
            assert list(generator.walk_ast_nodes(body)) == list(reference_walk(body))
        assert visited.count(id(shader)) == visited.count(id(body)) == 1
        assert scans == [shader]
        raise ValueError("stop after inspecting metadata")

    monkeypatch.setattr(ast_walk, "walk_ast_values", count)
    monkeypatch.setattr(generator, "walk_ast_nodes", scan)
    monkeypatch.setattr(
        generator, "collect_resource_array_parameter_type_hints", inspect
    )
    with pytest.raises(ValueError, match="stop after inspecting metadata"):
        generator.collect_spirv_function_metadata(shader, functions)
    # An aborted generation must leave subsequent queries live, even for
    # an in-place change to the very same list.
    marker = IdentifierNode("later")
    body.statements.append(marker)
    assert marker in list(generator.walk_ast_nodes(body))
    assert marker in list(generator.walk_ast_nodes(shader))
    assert generator._metadata_functions is None
    from crosstl.translator.ast import FunctionNode

    extra = FunctionNode("later_function", "void", [], [])
    shader.functions.append(extra)
    assert extra in generator.collect_ast_functions(shader)


def test_spirv_metadata_reuses_only_the_original_function_list(monkeypatch):
    from crosstl.translator.ast import FunctionNode

    # A back link can make the list walk visit "second" before "nested".
    # The program walk visits the nested function first.
    nested = FunctionNode("nested", "void", [], [])
    first = FunctionNode("first", "void", [], [nested])
    second = FunctionNode("second", "void", [], [])
    shader = ASTNode()
    shader.functions = [first, second]
    first.parent = shader
    generator = VulkanSPIRVCodeGen()
    functions = generator.collect_ast_functions(shader)
    assert functions == [first, nested, second]
    visits = []
    walk = generator.walk_ast_nodes

    def counted(root):
        if root is functions:
            visits.append(root)
        return walk(root)

    def inspect(program, group):
        for _ in range(2):
            found = generator.collect_ast_functions(group)
            assert found == [first, second, nested]
            found.clear()
        assert len(visits) == 1

        # A new specialization and edits to its body must be visible.
        generated = FunctionNode("specialized", "void", [], [])
        group[-1] = generated
        assert generated in generator.collect_ast_functions(group)
        extra = FunctionNode("extra", "void", [], [])
        generated.body.append(extra)
        assert extra in generator.collect_ast_functions(group)
        group[-1] = second

    monkeypatch.setattr(generator, "walk_ast_nodes", counted)
    monkeypatch.setattr(generator, "_collect_spirv_function_metadata", inspect)
    generator.collect_spirv_function_metadata(shader, functions)
    first.body.clear()
    shader.functions.pop()
    assert generator.collect_ast_functions([first]) == [first]
    assert generator._metadata_list_functions is None


def test_fragment_interlock_search_uses_the_metadata_walk(monkeypatch):
    from crosstl.translator.ast import FunctionCallNode
    from crosstl.translator.codegen import spirv_fragment_interlock as interlock

    shader = Parser(Lexer(SHADER).get_tokens()).parse()
    shader.functions[0].body.statements.append(
        FunctionCallNode(IdentifierNode("beginInvocationInterlockARB"), [])
    )
    generator = VulkanSPIRVCodeGen()

    def inspect(program, functions):
        interlock.plan_fragment_interlock(generator, program)
        assert generator.fragment_interlock_calls

    def repeated_walk(root):
        pytest.fail("fragment interlock started a separate program walk")

    monkeypatch.setattr(interlock, "walk_ast_values", repeated_walk)
    monkeypatch.setattr(generator, "_collect_spirv_function_metadata", inspect)
    generator.collect_spirv_function_metadata(
        shader, generator.collect_ast_functions(shader)
    )


def test_spirv_call_index_keeps_stage_and_global_overloads_separate():
    source = """
    shader Program {
        float helper(float a) { return a; }
        float helper(float a, float b, float c) { return a * b * c; }
        compute {
            float helper(float a, float b) { return a + b; }
            @workgroup_size(1, 1, 1)
            void main() { float n = helper(2.0) + helper(3.0, 4.0); }
        }
    }
    """
    shader = Parser(Lexer(source).get_tokens()).parse()
    generator = VulkanSPIRVCodeGen()
    stage = next(iter(shader.stages.values()))
    first, unused = shader.functions
    (local,) = stage.local_functions
    local._generic_source_name = "before_specialization"
    models = generator.collect_function_execution_models(shader)
    assert models[id(first)] == models[id(local)] == models[id(stage.entry_point)]
    assert id(unused) not in models

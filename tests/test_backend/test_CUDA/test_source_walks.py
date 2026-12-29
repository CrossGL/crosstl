"""Traversal contracts shared by the CUDA, HIP and OpenCL C importers."""

from types import SimpleNamespace

import pytest

import crosstl
from crosstl.backend.common_ast import (
    BinaryOpNode,
    FunctionCallNode,
    FunctionNode,
    VariableNode,
)
from crosstl.backend.CUDA import record_templates, struct_methods
from crosstl.backend.CUDA.keyword_renames import (
    source_identifier_names,
    unused_identifier_name,
)
from crosstl.backend.CUDA.library_functions import define_library_functions
from crosstl.backend.CUDA.record_types import walk
from crosstl.backend.CUDA.unreferenced_functions import _names_in


def test_walk_reads_rewritten_fields_but_snapshots_siblings():
    first = VariableNode("int", "x")
    second = VariableNode("int", "x")
    call = FunctionCallNode("f", [first, second, first])
    extra = SimpleNamespace(parent=call)
    root = BinaryOpNode("old", "+", [])
    nodes = walk(root)
    assert next(nodes) is root
    root.left = call
    assert next(nodes) is call
    call.expansion = (extra,)
    assert next(nodes) is first
    # The argument list has been entered. The other operand has not.
    call.args.clear()
    root.right.append(VariableNode("float", "y"))
    assert next(nodes) is second
    assert next(nodes) is extra
    assert next(nodes) is root.right[0]
    assert list(nodes) == []


def test_record_walk_and_reserved_names_see_different_metadata():
    class Token(str):
        pass

    leaf = VariableNode("const T*", "let")
    meta = SimpleNamespace(
        entries={"let_": (Token("ns::let__"), {"left"}, frozenset({"right"}))}
    )
    leaf.details = [meta, meta]
    meta.back = leaf
    leaf.extra = {"let___": VariableNode("U", "other")}
    assert list(walk(leaf)) == [leaf, meta]
    names = source_identifier_names(leaf)
    assert names == {
        "const",
        "T",
        "let",
        "let_",
        "let__",
        "let___",
        "ns",
        "left",
        "right",
        "U",
        "other",
    }
    assert unused_identifier_name("let", names) == "let____"
    leaf.name = "changed"
    assert source_identifier_names(leaf) == (names - {"let"}) | {"changed"}


def test_deep_source_expression_is_walked_iteratively():
    expr = "value"
    for _ in range(2500):
        expr = BinaryOpNode(expr, "+", "1")
    assert sum(1 for _ in walk(expr)) == 2500
    assert source_identifier_names(expr) == {"value"}


def test_reachability_preserves_token_text_and_identifier_boundaries():
    class Token(str):
        def __str__(self):
            return "decorated"

    body = {"left": [Token("right"), "left", "int", "invoke<T>"]}
    body["again"] = body
    assert _names_in(body) == {"left", "right", "int", "invoke", "T", "again"}


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_placement_and_method_scans_follow_nested_receivers(
    tmp_path, monkeypatch, suffix
):
    path = tmp_path / ("nested" + suffix)
    path.write_text("""
        template<typename T> struct Inner {
            T value;
            __device__ T get() { return value; }
        };
        struct Outer {
            Inner<int> inner;
            __device__ int twice() { return inner.get() * 2; }
        };
        __device__ int plus(int x) { return x + 1; }
        __global__ void eval(int* out) {
            Outer x;
            x.inner.value = out[0];
            out[0] = plus(x.twice());
        }
    """)
    visits = []
    words = record_templates._words
    rewrite = struct_methods._StructMethodLowering.rewrite_calls

    def dependencies(node):
        if getattr(node, "name", None) == "eval":
            visits.append(node)
        return words(node)

    def rewrite_calls(lowering, function):
        assert function.name != "plus"
        return rewrite(lowering, function)

    monkeypatch.setattr(record_templates, "_words", dependencies)
    monkeypatch.setattr(
        struct_methods._StructMethodLowering, "rewrite_calls", rewrite_calls
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert len(visits) == 1
    assert "plus(Outer_twice(x))" in code
    assert "Inner_int_get(this_.inner)" in code


def test_library_lookup_only_types_operands_of_known_intrinsics():
    ordinary = FunctionCallNode("ordinary", ["skip"])
    half = FunctionCallNode("__hadd_sat", ["a", "a"])
    bfloat = FunctionCallNode("::__hadd_sat", ["b", "b"])
    function = FunctionNode("void", "run", [], [ordinary, half, bfloat])
    program = SimpleNamespace(functions=[function])
    sources = []

    def type_of(operand, caller):
        assert caller is function
        return {"a": "__half", "b": "__nv_bfloat16"}[operand]

    def parse(source):
        sources.append(source)
        return []

    define_library_functions(program, type_of, parse)
    assert ordinary.name == "ordinary"
    assert half.name == "cgl_hadd_sat"
    assert bfloat.name == "cgl_hadd_sat_bf16"
    assert "__half cgl_hadd_sat(" in sources[0]
    assert "__nv_bfloat16 cgl_hadd_sat_bf16(" in sources[0]


def test_walk_finishes_operands_once_in_source_order_without_recursing():
    first = VariableNode("int", "x")
    second = VariableNode("int", "y")
    call = FunctionCallNode("f", [first, (second, first)])
    second.detail = SimpleNamespace(parent=call)
    # Shared operands and metadata cycles must not lead to repeated rewrites.
    assert list(walk(call, operands_first=True)) == [first, second.detail, second, call]

    root = call
    for _ in range(2500):
        root = BinaryOpNode(root, "+", "1")
    nodes = list(walk(root, operands_first=True))
    assert len(nodes) == 2504
    assert nodes[3] is call
    assert nodes[-1] is root

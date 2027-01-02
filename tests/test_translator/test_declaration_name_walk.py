"""Name collection follows variable reads and declarations through structural fields."""

from crosstl.translator import ast as A
from crosstl.translator.semantics import declaration_scopes as scopes


class _Arguments(list):
    def __bool__(self):
        raise AssertionError("an extension list need not have a truth value")


def test_name_walk_snapshots_fields_once_without_testing_container_truth():
    call = A.FunctionCallNode(A.IdentifierNode("callee"), [])
    empty_arguments, empty_types = call.arguments, call.generic_args
    before = scopes._children(call)
    call.args = call.arguments = [A.IdentifierNode("first")]
    call.generic_args = _Arguments([A.IdentifierNode("second")])
    call.more = [A.IdentifierNode("third")]
    call.alias = call.more
    assert [id(c) for c in before] == [id(empty_arguments), id(empty_types)]
    fields = scopes._children(call)
    assert [id(c) for c in fields] == [
        id(call.arguments),
        id(call.generic_args),
        id(call.more),
    ]
    assert scopes.read_names(call) == {"first", "second", "third"}


def test_declared_names_only_reserve_variable_reads_in_their_scope():
    receiver = A.MemberAccessNode(A.IdentifierNode("samples"), "length")
    argument = A.IdentifierNode("item")
    argument.bound = A.VariableNode(
        "outer", A.PrimitiveType("int"), A.IdentifierNode("other_initializer")
    )
    argument.expression_type = A.IdentifierNode("metadata")
    call = A.FunctionCallNode(receiver, [argument])
    call.annotations["debug"] = A.IdentifierNode("debug")
    stages = A.StageMap()
    stages.append("compute", call)
    stages.append("compute", A.ParameterNode("slot", A.PrimitiveType("uint")))
    assert scopes.read_names(stages) == {"samples", "item"}
    assert scopes.declared_names(stages) == {"slot", "outer"}
    assert scopes.declared_names(stages, include_reads=True) == {
        "samples",
        "item",
        "slot",
        "outer",
    }


def test_deep_name_collection_rechecks_replaced_operands():
    expr = A.FunctionCallNode(A.IdentifierNode("f"), [A.IdentifierNode("before")])
    root = expr
    for _ in range(2000):
        root = A.FunctionCallNode(A.IdentifierNode("f"), [root])
    assert scopes.read_names(root) == {"before"}
    expr.arguments[0] = A.IdentifierNode("after")
    assert scopes.read_names(root) == {"after"}

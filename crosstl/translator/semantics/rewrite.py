"""Structural traversal, replacement and cloning of CrossGL AST nodes for the rule passes.

AST nodes keep legacy alias attributes (``AssignmentNode.left`` is ``target``, ``IfNode.if_body`` is
``then_branch``, ``FunctionCallNode.args`` is ``arguments``). A child is therefore visited once per distinct object,
and a replacement updates every attribute that referred to the old object, so emitters that read either spelling
see the same tree.
"""

from __future__ import annotations

import copy
from typing import NamedTuple

from .. import ast as A
from .hub_types import call_name, is_pure_callee


class StageSlot(NamedTuple):
    """The slot of one stage in a :class:`~crosstl.translator.ast.StageMap`.

    A CrossGL module may declare several blocks of one stage kind (two ``vertex`` blocks, each with its own entry
    point), and the stage map keeps every one under the same key. The key alone names only the first, so a slot of
    a stage map carries the block's position among the blocks of its kind too.
    """

    stage: object
    index: int


# Attributes that hold types, metadata or back links rather than structural children.
SKIPPED_FIELDS = frozenset(
    {
        "parent",
        "annotations",
        "source_location",
        "semantic",
        "name",
        "expression_type",
        "vtype",
        "var_type",
        "param_type",
        "return_type",
        "const_type",
        "member_type",
        "literal_type",
        "target_type",
        "constructor_type",
        "binding_type",
        "generic_args",
        "generic_params",
        "attributes",
        "qualifiers",
        "resource_qualifiers",
        "layout_qualifiers",
        "execution_config",
    }
)

# The field kinds that hold replaceable children: tuples, sets and plain values hold none.
_SLOT_KINDS = frozenset({A.FIELD_NODE, A.FIELD_LIST, A.FIELD_STAGES, A.FIELD_DICT})
_LEAF = A.FIELD_LEAF
_NODE, _LIST, _STAGES, _DICT = A.FIELD_NODE, A.FIELD_LIST, A.FIELD_STAGES, A.FIELD_DICT

# The fields a node with a given attribute layout (its attribute names, in order) may hold children in: every
# attribute but the :data:`SKIPPED_FIELDS`. A program's nodes have a few dozen layouts, and most of a node's
# attributes are types and metadata the walk skips, so one lookup of the layout replaces a test per attribute.
_FIELD_PLAN_LIMIT = 256
_FIELD_PLANS: dict[tuple, tuple] = {}
_BINARY_FIELDS = ("left", "operator", "right", "op")
_SUBSCRIPT_FIELDS = ("array_expr", "index_expr", "array", "index")


def _field_plan(attributes):
    layout = tuple(attributes)
    plan = _FIELD_PLANS.get(layout)
    if plan is None:
        plan = tuple(field for field in layout if field not in SKIPPED_FIELDS)
        # Recognize these two layouts once. Whether they still hold a pair
        # of operands depends on the current values, even on a cache hit.
        if plan == _BINARY_FIELDS:
            plan = _BINARY_FIELDS
        elif plan == _SUBSCRIPT_FIELDS:
            plan = _SUBSCRIPT_FIELDS
        # Extensions can add a unique field to every node. Limit retention
        # on misses so repeated walks only pay for a dictionary lookup.
        if len(_FIELD_PLANS) >= _FIELD_PLAN_LIMIT:
            _FIELD_PLANS.clear()
        _FIELD_PLANS[layout] = plan
    return plan


def _operand_snapshot(node, plan, fields, values):
    """Read two ordinary operands, or defer changed aliases and containers to the general walk."""
    # Extension nodes may run custom attribute accessors on each read.
    if plan is _BINARY_FIELDS and type(node) is A.BinaryOpNode:
        left, right = fields["left"], fields["right"]
        operator = fields["operator"]
        if type(operator) is not str or operator is not fields["op"]:
            return None
        if isinstance(left, A.ASTNode) and isinstance(right, A.ASTNode):
            if values:
                return [node.left] if left is right else [node.left, node.right]
            return (
                [("left", None)] if left is right else [("left", None), ("right", None)]
            )
    elif plan is _SUBSCRIPT_FIELDS and type(node) is A.ArrayAccessNode:
        array, index = fields["array_expr"], fields["index_expr"]
        if array is not fields["array"] or index is not fields["index"]:
            return None
        if isinstance(array, A.ASTNode) and isinstance(index, A.ASTNode):
            if values:
                return (
                    [node.array_expr]
                    if array is index
                    else [node.array_expr, node.index_expr]
                )
            return (
                [("array_expr", None)]
                if array is index
                else [("array_expr", None), ("index_expr", None)]
            )
    return None


def child_slot_list(node):
    """:func:`child_slots` as a list, read at once: for a caller that takes every slot before changing the node.

    It is the cheaper form for the walks that visit every node of a program once per pass.
    """
    attributes = node.__dict__
    plan = _FIELD_PLANS.get(tuple(attributes))
    if plan is None:
        plan = _field_plan(attributes)
    if not plan or (
        len(plan) == 1 and A.FIELD_KINDS.get(type(attributes[plan[0]])) == _LEAF
    ):
        return []
    if plan is _BINARY_FIELDS or plan is _SUBSCRIPT_FIELDS:
        pair = _operand_snapshot(node, plan, attributes, False)
        if pair is not None:
            return pair
    slots = []
    kinds = A.FIELD_KINDS
    node_type = A.ASTNode
    # Most nodes have at most two distinct children, often under several names.
    # Compare those by identity without building tuples of ids.
    first = second = None
    seen = None
    for field in plan:
        value = attributes[field]
        kind = kinds.get(type(value))
        if kind is None:
            kind = A.field_kind(value)
        # Scalar metadata and literals need no alias check or container dispatch.
        if kind not in _SLOT_KINDS:
            continue
        if first is None:
            first = value
        elif value is first:
            continue
        elif second is None:
            second = value
        elif value is second:
            continue
        else:
            value_id = id(value)
            if seen is None:
                seen = set()
            elif value_id in seen:
                continue
            seen.add(value_id)
        if kind == _NODE:
            slots.append((field, None))
        elif kind == _LIST:
            index = 0
            for item in value:
                if isinstance(item, node_type):
                    slots.append((field, index))
                index += 1
        else:
            slots.extend(_container_slots(field, kind, value))
    return slots


def child_values(node):
    """Read the children of every slot now, before visiting any of them.

    This is the snapshot for a walk that would immediately look up every
    child. Walks that replace later siblings must keep using child_slot_list.
    """
    attributes = node.__dict__
    plan = _FIELD_PLANS.get(tuple(attributes))
    if plan is None:
        plan = _field_plan(attributes)
    if not plan or (
        len(plan) == 1 and A.FIELD_KINDS.get(type(attributes[plan[0]])) == _LEAF
    ):
        return []
    if plan is _BINARY_FIELDS or plan is _SUBSCRIPT_FIELDS:
        pair = _operand_snapshot(node, plan, attributes, True)
        if pair is not None:
            return pair
    children = []
    kinds = A.FIELD_KINDS
    # As in child_slot_list, compare the first two fields by identity.
    # A unary or binary expression often stores each child twice.
    first = second = None
    seen = None
    for field in plan:
        value = attributes[field]
        kind = kinds.get(type(value))
        if kind == _LEAF:
            continue
        if kind is None:
            kind = A.field_kind(value)
        if kind not in _SLOT_KINDS:
            continue
        if first is None:
            first = value
        elif value is first:
            continue
        elif second is None:
            second = value
        elif value is second:
            continue
        else:
            if seen is None:
                seen = set()
            key = id(value)
            if key in seen:
                continue
            seen.add(key)
        if kind == _NODE:
            children.append(getattr(node, field))
        elif kind == _LIST:
            for index, item in enumerate(value):
                if isinstance(item, A.ASTNode):
                    children.append(value[index])
        else:
            for slot in _container_slots(field, kind, value):
                children.append(get_child(node, *slot))
    return children


def child_slots(node):
    """Yield ``(field, key)`` once per distinct structural child; ``key`` is ``None`` for a direct attribute.

    A list field is read as the walk reaches each item, so an item the caller puts in the list before the walk
    reaches its index is the one visited; :func:`child_slot_list` reads every slot first.
    """
    attributes = node.__dict__
    plan = _FIELD_PLANS.get(tuple(attributes))
    if plan is None:
        plan = _field_plan(attributes)
    if not plan:
        return
    # Most identifiers and literals have a single scalar field. There is nothing to snapshot
    # for a leaf, but a field of the same name on another node can hold a child.
    if len(plan) == 1 and A.FIELD_KINDS.get(type(attributes[plan[0]])) == _LEAF:
        return
    # Snapshot field references together before yielding. Items in each list remain live.
    snapshot = attributes.copy()
    kinds = A.FIELD_KINDS
    node_type = A.ASTNode
    # Keep the same identity checks as child_slot_list on this streaming path.
    first = second = None
    seen = None
    for field in plan:
        value = snapshot[field]
        kind = kinds.get(type(value))
        if kind is None:
            kind = A.field_kind(value)
        if kind not in _SLOT_KINDS:
            continue
        if first is None:
            first = value
        elif value is first:
            continue
        elif second is None:
            second = value
        elif value is second:
            continue
        else:
            value_id = id(value)
            if seen is None:
                seen = set()
            elif value_id in seen:
                continue
            seen.add(value_id)
        if kind == _NODE:
            yield field, None
        elif kind == _LIST:
            for index, item in enumerate(value):
                if isinstance(item, node_type):
                    yield field, index
        else:
            yield from _container_slots(field, kind, value)


def _container_slots(field, kind, value):
    """The slots of a stage map or dictionary field, read at once."""
    node_type = A.ASTNode
    if kind == _STAGES:
        return [
            (field, StageSlot(stage, index))
            for stage in list(value.keys())
            for index, item in enumerate(value.all_for_stage(stage))
            if isinstance(item, node_type)
        ]
    return [
        (field, key) for key, item in list(value.items()) if isinstance(item, node_type)
    ]


def get_child(node, field, key):
    value = getattr(node, field)
    if key is None:
        return value
    if key.__class__ is StageSlot:
        return value.stage_at(key.stage, key.index)
    return value[key]


def field_slots(node, field):
    """``(field, key)`` for each node held in ``node.field``: one slot for a node, one per item for a list.

    A ``for`` header's update is a list when it has several comma-separated expressions (``++i, ++j``).
    """
    value = getattr(node, field, None)
    if isinstance(value, list):
        return [(field, index) for index, item in enumerate(value) if item is not None]
    return [] if value is None else [(field, None)]


def set_child(node, field, key, new):
    """Replace a child, updating every alias attribute that referred to the same object."""
    if isinstance(key, StageSlot):
        getattr(node, field).replace_stage(key.stage, key.index, new)
        return
    if key is not None:
        getattr(node, field)[key] = new
        return
    old = getattr(node, field)
    for name, value in list(vars(node).items()):
        if value is old and name not in ("parent", "annotations", "source_location"):
            setattr(node, name, new)


def _clone_mapping(mapping):
    # A child's copy hook can change the source before we reach its siblings.
    entries = list(mapping.items())
    # StageMap.items() includes repeated keys. Assigning by key would drop
    # all but one entry point of each stage.
    if isinstance(mapping, A.StageMap):
        return A.StageMap((stage, clone(block)) for stage, block in entries)

    # Keep the mapping type and its state (for example a default factory).
    result = copy.copy(mapping)
    for key, item in entries:
        if isinstance(item, A.ASTNode):
            result[key] = clone(item)
    return result


def clone(node):
    """Copy a structural subtree; types and metadata are shared, back links are cleared."""
    duplicate = copy.copy(node)
    duplicate.annotations = dict(getattr(node, "annotations", None) or {})
    duplicate.parent = None
    copies = {}
    for field, value in list(vars(node).items()):
        if field in SKIPPED_FIELDS:
            continue
        if id(value) in copies:
            setattr(duplicate, field, copies[id(value)])
        elif isinstance(value, A.ASTNode):
            copies[id(value)] = clone(value)
            setattr(duplicate, field, copies[id(value)])
        # An empty argument list or stage map may receive entries later.
        # Never ask a container subclass for a Python truth value here.
        elif isinstance(value, list) and (
            (type(value) is list and not value)
            or any(isinstance(v, A.ASTNode) for v in value)
        ):
            copies[id(value)] = [
                clone(v) if isinstance(v, A.ASTNode) else v for v in value
            ]
            setattr(duplicate, field, copies[id(value)])
        elif isinstance(value, dict) and (
            (type(value) in (dict, A.StageMap) and not value)
            or any(isinstance(item, A.ASTNode) for item in value.values())
        ):
            copies[id(value)] = _clone_mapping(value)
            setattr(duplicate, field, copies[id(value)])
    if isinstance(duplicate, A.FunctionCallNode):
        duplicate.name = duplicate.function
        duplicate.args = duplicate.arguments
    return duplicate


def separate_shared_nodes(root) -> None:
    """Give every place of the tree ``root`` a node of its own: a pass that rewrites a shared one does so twice."""
    seen, pending = {id(root)}, [root]
    while pending:
        node = pending.pop()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode) or isinstance(child, A.TypeNode):
                continue
            if id(child) in seen:
                child = clone(child)
                set_child(node, field, key, child)
            seen.add(id(child))
            pending.append(child)


def replace_identifier(node, name, value) -> None:
    """Put a copy of ``value`` in the place of each read of ``name`` under ``node``, whatever a scope declares."""
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode):
            callee = isinstance(node, A.FunctionCallNode) and field == "function"
            if child.name == name and not callee:
                set_child(node, field, key, clone(value))
        else:
            replace_identifier(child, name, value)


def call(name, arguments):
    node = A.FunctionCallNode(A.IdentifierNode(name), list(arguments))
    return node


def is_pure(expr, pure_functions=frozenset()) -> bool:
    """True when evaluating ``expr`` twice is equivalent to evaluating it once.

    ``pure_functions`` names user functions already known to be side-effect free
    (see :func:`pure_user_function_names`); a call to one of them is repeatable
    like a call to a pure built-in.
    """
    if isinstance(expr, (A.IdentifierNode, A.LiteralNode)):
        return True
    if isinstance(expr, A.MemberAccessNode):
        return is_pure(expr.object_expr, pure_functions)
    if isinstance(expr, A.PointerAccessNode):
        return is_pure(expr.pointer_expr, pure_functions)
    if isinstance(expr, A.SwizzleNode):
        return is_pure(expr.vector_expr, pure_functions)
    if isinstance(expr, A.ArrayAccessNode):
        return is_pure(expr.array_expr, pure_functions) and is_pure(
            expr.index_expr, pure_functions
        )
    if isinstance(expr, A.BinaryOpNode):
        return is_pure(expr.left, pure_functions) and is_pure(
            expr.right, pure_functions
        )
    if isinstance(expr, A.UnaryOpNode):
        return expr.op not in ("++", "--") and is_pure(expr.operand, pure_functions)
    if isinstance(expr, A.TernaryOpNode):
        return all(
            is_pure(operand, pure_functions)
            for operand in (expr.condition, expr.true_expr, expr.false_expr)
        )
    if isinstance(expr, (A.CastNode, A.PointerReinterpretNode)):
        return is_pure(expr.expression, pure_functions)
    if isinstance(expr, A.FunctionCallNode):
        name = call_name(expr)
        # ``buffer_load(b, i)`` reads an element as ``b[i]`` does, and the size of a texture never changes.
        repeatable = is_pure_callee(name) or name in ("buffer_load", "textureSize")
        return (repeatable or name in pure_functions) and all(
            is_pure(argument, pure_functions) for argument in expr.arguments or []
        )
    return False


def iter_subtree_nodes(root):
    """Yield every AST node under ``root`` once, in pre-order."""
    stack = [root]
    seen = set()
    while stack:
        node = stack.pop()
        if not isinstance(node, A.ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(child_values(node))


def pure_user_function_names(functions) -> frozenset:
    """Names of the user functions whose bodies have no observable side effects.

    A function is pure when its body contains no assignment, no ``++``/``--``,
    no ``discard``, and no call except to a pure built-in (:func:`is_pure_callee`) or to another
    pure user function. Overloads share a name, so a name is pure only when
    every function with that name is pure; a recursive call is impure, as is a
    call to a function with no body here. Reading memory is fine: skipping a
    read changes nothing observable, only skipping a write would.
    """
    by_name = {}
    for function in functions or []:
        name = getattr(function, "name", None)
        if name:
            by_name.setdefault(name, []).append(function)
    decided = {}

    def name_is_pure(name, visiting):
        if name in decided:
            return decided[name]
        if name in visiting:
            return False
        visiting = visiting | {name}
        pure = all(
            _function_body_is_pure(function, visiting)
            for function in by_name.get(name, [])
        )
        decided[name] = pure
        return pure

    def _function_body_is_pure(function, visiting):
        body = getattr(function, "body", None)
        if body is None:
            return False
        for node in iter_subtree_nodes(body):
            if isinstance(node, A.AssignmentNode):
                return False
            # ``discard`` ends the invocation, so a call that may discard cannot
            # move under a condition.
            if isinstance(node, A.IdentifierNode) and node.name == "discard":
                return False
            if isinstance(node, A.UnaryOpNode) and str(
                getattr(node, "op", getattr(node, "operator", ""))
            ) in {"++", "--"}:
                return False
            if isinstance(node, A.FunctionCallNode):
                callee = call_name(node)
                if is_pure_callee(callee):
                    continue
                if callee in by_name and name_is_pure(callee, visiting):
                    continue
                return False
        return True

    return frozenset(name for name in by_name if name_is_pure(name, frozenset()))

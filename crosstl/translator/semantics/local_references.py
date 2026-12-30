"""Local references (``thread float& r = values[i];``) written as the objects they name.

A C++ reference is another name for an object ([dcl.ref]): ``r += 1.0`` writes ``values[i]``. Most targets have none.
Their generators declared ``r`` as a variable of its own, so writes through it were lost and reads missed later writes
to the object, or refused the program, and CUDA and HIP output declared a ``const float&``. Metal output keeps the
references that name their address space.

:func:`lower_local_references` replaces every use of such a name with the expression it was bound to:

.. code-block:: c

    thread float& r = values[j++];      int r_index = j++;
    r += 1.0;                           values[r_index] += 1.0;

The binding happens once, at the declaration. An index that may change afterwards, or that has an effect, is therefore
stored in a local there, and so is a pointer that the function moves. A reference bound to a value (``const float& r =
a * b;``) extends the lifetime of a temporary object ([class.temporary]) and becomes a constant.

A reference to the variable that a conditional chooses keeps the choice, ``bool r_chosen = left;``, and names
``(r_chosen ? low : high)``. :mod:`.conditional_places` then writes to the one that was chosen.

What a call returns has no such expression. A reference to it is refused with :class:`LocalReferenceUnsupportedError`
where the generator would copy the object instead.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declaration_scopes import BindingRenamer, _repeats, declared_names, read_names
from .hub_types import (
    INT32,
    UINT32,
    TypeScope,
    call_name,
    element_type_node,
    is_pure_callee,
    iter_functions,
)
from .rewrite import call, child_slots, clone, get_child, is_pure, set_child

__all__ = [
    "LocalReferenceUnsupportedError",
    "lower_local_references",
    "replace_references",
]

_KEEPING = frozenset({"cgl", "crossgl", ""})
# These generators refuse the references to private and buffer memory that the pass leaves.
_REFUSING = frozenset({"directx", "opengl"})
_WORKGROUP_SPACES = frozenset({"threadgroup", "workgroup", "groupshared"})


class LocalReferenceUnsupportedError(TranslationDiagnostic):
    """A local reference to an object that no expression of the function names."""

    def __init__(self, target, name, *, source_location=None):
        self.source_location = source_location
        super().__init__(
            f"the local reference '{name}' is bound to an object that cannot be named again, such as the result of a "
            "call",
            target=target,
            code=f"{CODE_PREFIX}{target}-local-reference-unsupported",
        )


class _Unnamed(Exception):
    """The initializer of a reference has no form that can be repeated."""


def _none_of(value_type):
    """The value of an index or a choice that is not used."""
    if value_type.name == "bool":
        return A.LiteralNode(False, A.PrimitiveType("bool"))
    return call(value_type.name, [A.LiteralNode(0, A.PrimitiveType("int"))])


def _is_reference(node):
    return (
        isinstance(node, A.VariableNode)
        and isinstance(node.var_type, A.ReferenceType)
        and node.initial_value is not None
    )


def _roots(node):
    """The variables that the lvalue or pointer ``node`` may start from: a conditional chooses one of two."""
    while node is not None and not isinstance(node, A.IdentifierNode):
        if isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        elif isinstance(node, A.MemberAccessNode):
            node = node.object_expr
        elif isinstance(node, A.PointerAccessNode):
            node = node.pointer_expr
        elif isinstance(node, A.SwizzleNode):
            node = node.vector_expr
        elif isinstance(node, A.UnaryOpNode):
            node = node.operand
        elif isinstance(node, A.TernaryOpNode):
            return _roots(node.true_expr) | _roots(node.false_expr)
        else:
            return set()
    return set() if node is None else {node.name}


def _writable_positions(functions):
    """The arguments of each function of the program that it may change."""
    positions = {}
    for function in functions:
        written = positions.setdefault(function.name, set())
        for index, parameter in enumerate(function.parameters or []):
            qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
            if qualifiers & {"out", "inout"} or isinstance(
                parameter.param_type, (A.ReferenceType, A.PointerType)
            ):
                written.add(index)
    return positions


def _changed_names(body, writable):
    """The variables that a statement of ``body`` may change after their declaration."""
    changed = set()
    references = []
    for node in body.walk():
        if _is_reference(node):
            references.append((node.name, _roots(node.initial_value)))
        elif isinstance(node, A.AssignmentNode):
            changed |= _roots(node.target)
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            changed |= _roots(node.operand)
        elif isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in ("buffer_load", "buffer_store"):
                continue
            for index, argument in enumerate(node.arguments or []):
                if index in writable.get(name, ()) or (
                    name not in writable and not is_pure_callee(name)
                ):
                    changed |= _roots(argument)
    # `thread int& step = i; step += 1;` changes `i`. Later references can refer to earlier ones.
    for name, referenced in reversed(references):
        if name in changed:
            changed |= referenced
    return changed


class _Binder:
    """Replaces the local references of one function."""

    def __init__(self, function, scope, changed, renamer, target, is_replaced):
        self.scope, self.changed = scope, changed
        self.renamer, self.target = renamer, target
        self.is_replaced = is_replaced
        self.objects = {}  # Reference -> the expression that names its object.
        self.chosen = 0  # How many of them are conditionals.
        self.fixed = {
            parameter.name
            for parameter in function.parameters or []
            if not isinstance(parameter.param_type, A.ReferenceType)
        }
        self.fixed.update(
            node.name
            for node in function.body.walk()
            if isinstance(node, A.VariableNode)
        )

    # Statements ---------------------------------------------------------------------------------------------------

    def statements(self, items):
        self.scope.push()
        written = []
        for item in items:
            if _is_reference(item) and self.is_replaced(item):
                written.extend(self.bind(item))
                continue
            self.visit(item)
            written.append(item)
            if isinstance(item, A.VariableNode):
                self.scope.declare(item.name, item.var_type)
        self.scope.pop()
        return written

    def visit(self, node):
        """Name the objects of the references used below ``node``."""
        loop = isinstance(node, A.ForNode)
        if loop:
            self.scope.push()
            for first in node.init if isinstance(node.init, list) else [node.init]:
                if isinstance(first, A.VariableNode):
                    self.scope.declare(first.name, first.var_type)
        for field, value in list(vars(node).items()):
            if isinstance(value, list) and any(
                isinstance(item, A.VariableNode) for item in value
            ):
                value[:] = self.statements(value)
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if isinstance(child, A.VariableNode) and key is not None:
                continue
            if isinstance(child, A.IdentifierNode):
                if child.name in self.objects:
                    set_child(node, field, key, clone(self.objects[child.name]))
            elif isinstance(child, A.ASTNode):
                self.visit(child)
        if loop:
            self.scope.pop()

    def bind(self, node):
        """The statements that replace the declaration ``node`` of a reference."""
        self.visit(node)
        self.pins = []
        try:
            if self._names_a_value(node):
                return [node]
            self.objects[node.name] = self.place(node, node.initial_value)
        except _Unnamed:
            space = str(node.var_type.address_space or "").lower()
            if self.target in _REFUSING and space not in _WORKGROUP_SPACES:
                return [node]
            raise LocalReferenceUnsupportedError(
                self.target,
                node.name,
                source_location=getattr(node, "source_location", None),
            ) from None
        return self.pins

    def _names_a_value(self, node):
        """Declare a reference to a temporary object as a constant of its own."""
        value = node.initial_value
        if isinstance(value, A.FunctionCallNode):
            name = call_name(value)
            if name == "buffer_load":
                return False
            if isinstance(self.scope.functions.get(name), A.ReferenceType):
                raise _Unnamed
        elif isinstance(value, A.UnaryOpNode):
            if value.operator in ("*", "++", "--"):
                return False
        elif isinstance(value, A.TernaryOpNode):
            constant = node.name not in self.changed and self.is_fixed(value)
            if self._is_object(value) and not constant:
                return False
        elif not isinstance(
            value, (A.BinaryOpNode, A.CastNode, A.ConstructorNode, A.LiteralNode)
        ):
            return False
        declared = node.var_type.referenced_type
        if getattr(declared, "name", None) == "auto":
            raise _Unnamed
        node.var_type = declared
        return True

    # Objects ------------------------------------------------------------------------------------------------------

    def place(self, reference, node):
        """An expression that names the object ``node`` designates now, for as long as ``reference`` lives."""
        if isinstance(node, A.IdentifierNode):
            return node
        if isinstance(node, A.FunctionCallNode) and call_name(node) == "buffer_load":
            node = A.ArrayAccessNode(*node.arguments)
        if isinstance(node, A.ArrayAccessNode):
            held = isinstance(self.scope.node_type(node.array_expr), A.PointerType)
            base = (self.pointer if held else self.place)(reference, node.array_expr)
            return A.ArrayAccessNode(base, self.index(reference, node.index_expr))
        if isinstance(node, A.MemberAccessNode):
            return A.MemberAccessNode(
                self.place(reference, node.object_expr), node.member
            )
        if isinstance(node, A.SwizzleNode):
            return A.SwizzleNode(
                self.place(reference, node.vector_expr), node.components
            )
        if isinstance(node, A.PointerAccessNode):
            return A.PointerAccessNode(
                self.pointer(reference, node.pointer_expr), node.member
            )
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            return A.UnaryOpNode("*", self.pointer(reference, node.operand))
        if isinstance(node, A.TernaryOpNode) and self._is_object(node):
            return self._chosen_place(reference, node)
        raise _Unnamed

    def _is_object(self, node):
        """Whether ``node`` designates a variable or a part of one, and is not a value."""
        if isinstance(node, A.TernaryOpNode):
            arms = (node.true_expr, node.false_expr)
            # Arms of two types are converted, which makes the conditional a value.
            return (
                all(map(self._is_object, arms))
                and len({repr(self.scope.infer(arm)) for arm in arms}) == 1
            )
        if isinstance(node, A.FunctionCallNode):
            return call_name(node) == "buffer_load"
        if isinstance(node, A.UnaryOpNode):
            return node.operator == "*"
        return isinstance(
            node,
            (
                A.IdentifierNode,
                A.ArrayAccessNode,
                A.MemberAccessNode,
                A.SwizzleNode,
                A.PointerAccessNode,
            ),
        )

    def _chosen_place(self, reference, node):
        """The variable that a conditional chooses now, named by a conditional on the choice it made."""
        condition = node.condition
        if not self.is_fixed(condition):
            condition = self._pin(
                reference, "chosen", A.PrimitiveType("bool"), condition
            )
        arms = []
        for arm, unused in ((node.true_expr, False), (node.false_expr, True)):
            first = len(self.pins)
            arms.append(self.place(reference, arm))
            for pin in self.pins[first:]:
                # Only the chosen branch is evaluated.
                if isinstance(pin.var_type, A.PointerType):
                    if not is_pure(pin.initial_value):
                        raise _Unnamed
                    continue
                values = [pin.initial_value, _none_of(pin.var_type)]
                if unused:
                    values.reverse()
                pin.initial_value = A.TernaryOpNode(clone(condition), *values)
        self.chosen += 1
        return A.TernaryOpNode(condition, *arms)

    def pointer(self, reference, node):
        """A pointer expression that keeps the value ``node`` has now."""
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            return A.UnaryOpNode("&", self.place(reference, node.operand))
        if isinstance(node, A.PointerReinterpretNode):
            kept = clone(node)
            kept.expression = self.pointer(reference, node.expression)
            return kept
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            sides = [node.left, node.right]
            held = 1 if element_type_node(self.scope.node_type(sides[0])) is None else 0
            if held and not isinstance(node.right, A.IdentifierNode):
                held = 0
            sides[held] = self.pointer(reference, sides[held])
            sides[1 - held] = self.index(reference, sides[1 - held])
            return A.BinaryOpNode(sides[0], node.operator, sides[1])
        declared = self.scope.node_type(node)
        if isinstance(declared, A.ArrayType):
            return self.place(reference, node)
        if self.is_fixed(node) or (
            isinstance(node, A.IdentifierNode) and node.name not in self.changed
        ):
            return node
        element = element_type_node(declared)
        if element is None:
            raise _Unnamed
        if not isinstance(declared, A.PointerType):
            declared = A.PointerType(element, address_space="device")
        return self._pin(reference, "base", clone(declared), node)

    def index(self, reference, node):
        """An integer expression that keeps the value ``node`` has now."""
        if self.is_fixed(node):
            return node
        value_type = self.scope.infer(node)
        if value_type == UINT32:
            return self._pin(reference, "index", A.PrimitiveType("uint"), node)
        if value_type != INT32:
            node = call("int", [node])
        return self._pin(reference, "index", A.PrimitiveType("int"), node)

    def _pin(self, reference, role, value_type, value):
        name = f"{reference.name}_{role}"
        if name in self.renamer.taken:
            name = self.renamer.fresh(name)
        self.renamer.taken.add(name)
        self.pins.append(A.VariableNode(name, value_type, value))
        self.scope.declare(name, value_type)
        self.fixed.add(name)
        return A.IdentifierNode(name)

    def is_fixed(self, node):
        """Whether ``node`` has the same value wherever the function evaluates it."""
        if not is_pure(node):
            return False
        for part in (node, *node.walk()):
            if isinstance(part, (A.PointerAccessNode, A.ArrayAccessNode)) or (
                isinstance(part, A.UnaryOpNode) and part.operator == "*"
            ):
                return False
            if isinstance(part, A.IdentifierNode) and not (
                part.name.startswith("gl_")
                or (part.name in self.fixed and part.name not in self.changed)
                or is_pure_callee(part.name)
            ):
                return False
        return True


def lower_local_references(program, target) -> int:
    """Replace the local references of ``program`` with the objects they name, for targets without references.

    Returns how many of the objects a conditional chooses.
    """
    target = str(target or "").lower()
    if target in _KEEPING or not isinstance(program, A.ShaderNode):
        return 0

    def is_replaced(node):
        return target != "metal" or not node.var_type.address_space

    return _replace(program, target, iter_functions(program), is_replaced)


def replace_references(
    program, target, function, nodes, *, reserved_names=None
) -> None:
    """Replace just the references declared by ``nodes`` of ``function``.

    A caller creating several helpers can share its set of all declarations and
    reads. Names introduced during replacement are reserved there too.
    """
    wanted = {id(node) for node in nodes}
    _replace(
        program, target, [function], lambda node: id(node) in wanted, reserved_names
    )


def _replace(program, target, chosen, is_replaced, reserved_names=None):
    functions = [
        function
        for function in iter_functions(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
    ]
    chosen = {id(function) for function in chosen}
    renamer = writable = scope = None
    conditionals = 0
    for function in functions:
        if id(function) not in chosen:
            continue
        references = [node for node in function.body.walk() if _is_reference(node)]
        if not any(is_replaced(node) for node in references):
            continue
        if renamer is None:
            if reserved_names is None:
                reserved_names = declared_names(program, include_reads=True)
            renamer = BindingRenamer(reserved_names, None)
            writable = _writable_positions(functions)
            scope = TypeScope(program)
            module = _module_variables(program)
            for name, declared in module:
                scope.declare(name, declared)
        names = {node.name for node in references}.union(
            *(read_names(node.initial_value) for node in references)
        )
        parameters = [parameter.name for parameter in function.parameters or []]
        renamer.is_renamed = _repeats(
            names, [*parameters, *(name for name, _ in module)]
        )
        renamer.statements(function.body.statements or [], {})
        scope.push()
        for parameter in function.parameters or []:
            scope.declare(parameter.name, parameter.param_type)
        changed = _changed_names(function.body, writable)
        binder = _Binder(function, scope, changed, renamer, target, is_replaced)
        function.body.statements = binder.statements(function.body.statements)
        conditionals += binder.chosen
        scope.pop()
    return conditionals


def _module_variables(program):
    """``(name, type)`` of the variables declared outside functions."""
    stages = getattr(program, "stages", None) or {}
    stages = stages.values() if hasattr(stages, "values") else stages
    declarations = list(getattr(program, "global_variables", None) or [])
    for stage in stages:
        declarations.extend(getattr(stage, "local_variables", None) or [])
    return [
        (node.name, node.var_type)
        for node in declarations
        if isinstance(node, A.VariableNode)
    ]

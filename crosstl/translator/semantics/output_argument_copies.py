"""Output arguments that Mojo cannot pass by reference: a function that copies them in and out makes the call.

GLSL passes an ``out`` or ``inout`` argument by value-result (GLSL 4.60 section 6.1.1): each parameter has a value of its
own, which is stored in the argument when the call returns. Mojo output declares such a parameter ``mut``, a reference.
A swizzle of several components, ``v.zx``, is a new value that a reference cannot name, and Mojo refuses a call that
passes one variable to two ``mut`` parameters. Shared memory is behind a pointer with an address space of its own, which
a ``mut`` parameter does not take.

:func:`copy_output_arguments` calls a function of its own there, which takes the variables themselves, so the call can
stay where it is in an expression::

    float f_copied(inout vec3 p, float x) {
        vec2 c = p.zx;
        float result = f(c, x);
        p.zx = c;
        return result;
    }

The indices of an argument are parameters as well, so they are evaluated once, before the call. Arguments of one variable
that name different members or constant elements stay references. A shared variable is named by the function itself.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.c_reference_parameters import is_output_parameter, output_argument_root
from .hub_types import call_name, iter_functions, iter_structs
from .rewrite import call, clone
from .scoped_walk import ScopedWalker
from .static_locals import _declared_names, _fresh_name

__all__ = ["copy_output_arguments"]

TARGETS = frozenset({"mojo"})
_SHARED = frozenset({"shared", "groupshared", "threadgroup", "workgroup"})
_COMPONENTS = frozenset("xyzwrgbastpq")


def copy_output_arguments(program, target) -> int:
    """Write the calls whose output arguments ``target`` cannot reference; returns how many functions were added."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    walker = _Calls(program)
    walker.run_program()
    for owner, callee, function in walker.added:
        owner.insert(owner.index(callee) + 1, function)
    return len(walker.added)


def _program_variables(program):
    yield from getattr(program, "global_variables", None) or []
    for stage in (getattr(program, "stages", None) or {}).values():
        yield from getattr(stage, "local_variables", None) or []


def _function_lists(program):
    yield program.functions
    for stage in (getattr(program, "stages", None) or {}).values():
        if getattr(stage, "local_functions", None):
            yield stage.local_functions


class _Calls(ScopedWalker):
    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.taken = _declared_names(program) | {s.name for s in iter_structs(program)}
        self.taken |= {function.name for function in iter_functions(program)}
        self.functions = {}
        for owner in _function_lists(program):
            for function in owner or []:
                if isinstance(function, A.FunctionNode):
                    self.functions.setdefault(function.name, []).append(
                        (owner, function)
                    )
        self.added = []
        self.memory = {
            variable.name
            for variable in _program_variables(program)
            if _SHARED & {str(q).lower() for q in variable.qualifiers or []}
        }

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        declared = self.functions.get(call_name(node)) or []
        if len(declared) != 1 or getattr(declared[0][1], "generic_params", None):
            return
        owner, callee = declared[0]
        arguments = node.arguments or []
        parameters = callee.parameters or []
        outputs = [
            index
            for index, parameter in enumerate(parameters)
            if index < len(arguments) and is_output_parameter(parameter)
        ]
        shared = {
            output_argument_root(arguments[index])
            for index in outputs
            for other in outputs
            if index < other and _may_overlap(arguments[index], arguments[other])
        }
        copied = [
            index
            for index in outputs
            if _is_swizzle(arguments[index], self.scope)
            or output_argument_root(arguments[index]) in shared | self.memory
        ]
        if not copied or len(arguments) != len(parameters):
            return
        written = _Wrapper(
            self, callee, arguments, copied, shared | self.memory
        ).write()
        if written is None:
            return
        function, passed = written
        self.added.append((owner, callee, function))
        node.function = A.IdentifierNode(function.name)
        node.name = function.name
        node.arguments = passed
        node.args = passed


def _steps(place):
    """The member names and indices of ``place`` from its root on."""
    steps = []
    while isinstance(place, (A.ArrayAccessNode, A.MemberAccessNode)):
        if isinstance(place, A.ArrayAccessNode):
            steps.append(place.index_expr)
            place = place.array_expr
        else:
            steps.append(place.member)
            place = place.object_expr
    return steps[::-1]


def _may_overlap(first, second):
    root = output_argument_root(first)
    if root is None or root != output_argument_root(second):
        return False
    for left, right in zip(_steps(first), _steps(second)):
        if isinstance(left, str) and isinstance(right, str):
            swizzles = set(left) <= _COMPONENTS and set(right) <= _COMPONENTS
            if set(left).isdisjoint(right) if swizzles else left != right:
                return False
        elif isinstance(left, A.LiteralNode) and isinstance(right, A.LiteralNode):
            if left.value != right.value:
                return False
        else:
            return True
    return True


def _is_swizzle(place, scope):
    if not isinstance(place, A.MemberAccessNode) or len(place.member) < 2:
        return False
    owner = scope.infer(place.object_expr)
    return owner is not None and owner.lanes > 1 and set(place.member) <= _COMPONENTS


class _Wrapper:
    """The function that makes one call, and the arguments the call passes to it."""

    def __init__(self, calls, callee, arguments, copied, shared):
        self.calls = calls
        self.callee = callee
        self.arguments = arguments
        self.copied = copied
        self.shared = shared
        self.parameters = []
        self.passed = []
        self.variables = {}

    def write(self):
        inner = [None] * len(self.arguments)
        stores, body = [], []
        for index, argument in enumerate(self.arguments):
            parameter = self.callee.parameters[index]
            if index in self.copied:
                continue
            inner[index] = self.parameter(
                parameter.param_type, argument, parameter.qualifiers, parameter
            )
        for index in self.copied:
            place = self.place(self.arguments[index])
            if place is None:
                return None
            name = self.fresh("cgl_copy")
            body.append(
                A.VariableNode(
                    name,
                    clone(self.callee.parameters[index].param_type),
                    initial_value=place,
                )
            )
            inner[index] = A.IdentifierNode(name)
            stores.append(
                A.ExpressionStatementNode(
                    A.AssignmentNode(clone(place), A.IdentifierNode(name))
                )
            )
        result = call(self.callee.name, inner)
        returned = self.callee.return_type
        if getattr(returned, "name", None) == "void":
            body += [A.ExpressionStatementNode(result), *stores]
        else:
            name = self.fresh("cgl_result")
            body.append(A.VariableNode(name, clone(returned), initial_value=result))
            body += [*stores, A.ReturnNode(A.IdentifierNode(name))]
        function = A.FunctionNode(
            self.fresh(f"{self.callee.name}_copied"),
            clone(returned),
            self.parameters,
            A.BlockNode(body),
        )
        return function, self.passed

    def fresh(self, base):
        return _fresh_name(base, self.calls.taken)

    def parameter(self, declared, argument, qualifiers=(), original=None):
        """A new parameter that receives ``argument``, as the name the body uses for it."""
        name = self.fresh(getattr(original, "name", None) or "cgl_place")
        parameter = A.ParameterNode(name, clone(declared), qualifiers=list(qualifiers))
        parameter.attributes = list(getattr(original, "attributes", None) or [])
        self.parameters.append(parameter)
        self.passed.append(argument)
        return A.IdentifierNode(name)

    def place(self, argument):
        """``argument`` as the body names it, over parameters for its variable and its indices."""
        whole = output_argument_root(argument) in self.shared
        if isinstance(argument, A.MemberAccessNode) and (
            whole or _is_swizzle(argument, self.calls.scope)
        ):
            owner = self.place(argument.object_expr)
            return owner and A.MemberAccessNode(owner, argument.member)
        if isinstance(argument, A.ArrayAccessNode) and whole:
            owner = self.place(argument.array_expr)
            index = argument.index_expr
            if owner is None:
                return None
            if not isinstance(index, A.LiteralNode):
                known = self.calls.scope.infer(index)
                unsigned = known is not None and known.kind == "u"
                index = self.parameter(
                    A.PrimitiveType("uint" if unsigned else "int"), index
                )
            return A.ArrayAccessNode(owner, index)
        key = output_argument_root(argument) if whole else None
        if key in self.calls.memory:
            return A.IdentifierNode(key)
        if key in self.variables and whole:
            return A.IdentifierNode(self.variables[key])
        declared = self.calls.scope.node_type(argument)
        if declared is None:
            # A matrix's column has no declaration of its own.
            column = self.calls.scope.infer(argument)
            if column is None or column.lanes == 1 or column.kind != "f":
                return None
            scalar = {16: "half", 64: "double"}.get(column.bits, "float")
            declared = A.VectorType(A.PrimitiveType(scalar), column.lanes)
        name = self.parameter(declared, argument, ["inout"])
        self.variables[key] = name.name
        return name

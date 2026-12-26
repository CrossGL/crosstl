"""Atomics on doubles, for targets that exchange 64-bit integers only.

CUDA and HIP add doubles atomically (``atomicAdd(double*, double)``), as reductions do that several threads sum into
one element. Vulkan has an instruction for it. HLSL, GLSL, Slang and rust-gpu have none, but exchange 64-bit integers::

    atomicAdd(sums[i], x);    // cgl_atomic_add_f64(sums, u32(i), x);

where ``sums`` is declared as the 64-bit integers that hold the same bytes, and ``cgl_atomic_add_f64`` exchanges the
element until no other invocation changed it since it was read. Everything else that reads or writes ``sums`` goes
through ``longBitsToDouble`` and ``doubleBitsToLong``. Pointers that are assigned or passed to one another change
together. The program stays as it is, and the generator refuses it, where one of them is cast, kept in a structure's
list, bound to a reference or given to a library function.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hub_types import call_name, element_type_node, iter_functions, iter_structs
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, program_stages
from .structured_layouts import _parse_helpers

__all__ = ["exchange_doubles"]

_TARGETS = frozenset({"directx", "hlsl", "opengl", "glsl", "slang", "rust"})
_GLSL = frozenset({"opengl", "glsl"})
_CHANGES = {
    "atomicAdd": ("add", "{0} + value"),
    "atomicSub": ("sub", "{0} - value"),
    "atomicMin": ("min", "value < {0} ? value : {0}"),
    "atomicMax": ("max", "value > {0} ? value : {0}"),
}
_COMPARE = frozenset({"atomicCompSwap", "atomicCompareExchange"})
_ATOMICS = frozenset(_CHANGES) | _COMPARE | {"atomicExchange", "atomicLoad"}
_BITS, _VALUE = "doubleBitsToLong", "longBitsToDouble"
_HELPER = """
f64 {name}({parameters}u32 at, f64 value) {{
    i64 seen = {cells}[at];
    i64 old = seen;
    bool done = false;
    while (!done) {{
        old = seen;
        f64 held = longBitsToDouble(old);
        f64 next = {next};
        seen = atomicCompareExchange({cells}[at], old, doubleBitsToLong(next));
        done = seen == old;
    }}
    return longBitsToDouble(old);
}}
"""
_POINTER_OPERATORS = frozenset({"+", "-", "==", "!=", "<", "<=", ">", ">=", "&&", "||"})
_SHARED = frozenset({"workgroup", "threadgroup", "groupshared", "shared", "local"})


def exchange_doubles(program, target, source) -> None:
    """Write the atomics on doubles of ``program`` as exchanges of 64-bit integers for a ``target`` without them.

    A GLSL ``source`` has them from GL_EXT_shader_atomic_float, which it names, so GLSL output keeps them.
    """
    target, source = str(target or "").lower(), str(source or "").lower()
    if target not in _TARGETS or (target in _GLSL and source in _GLSL):
        return
    if not any(
        isinstance(node, A.FunctionCallNode) and call_name(node) in _ATOMICS
        for node in program.walk()
    ):
        return
    links = _Links(program)
    links.run_program()
    cells = links.changed()
    if not cells:
        return
    writer = _Exchanges(program, links.defined, cells)
    writer.run_program()
    for owner, field in _declarations(program):
        declared = getattr(owner, field, None)
        if id(_double_element(declared)) in cells:
            setattr(owner, field, _as_integers(declared))
    program.functions[:0] = writer.helpers.values()


def _is_double(type_node):
    return isinstance(type_node, A.PrimitiveType) and str(type_node.name) in (
        "f64",
        "double",
    )


def _double_element(declared):
    """The double that a pointer, buffer or array of the type ``declared`` leads to, or ``None``."""
    element = element_type_node(declared) if declared is not None else None
    return element if _is_double(element) else None


def _as_integers(declared):
    """A copy of ``declared`` with 64-bit integers for its doubles."""
    if _is_double(declared):
        return A.PrimitiveType("i64")
    made = copy.copy(declared)
    for field, key in child_slot_list(made):
        part = get_child(made, field, key)
        if isinstance(part, A.TypeNode):
            if key is not None:
                setattr(made, field, copy.copy(getattr(made, field)))
            set_child(made, field, key, _as_integers(part))
    for field in ("element_type", "pointee_type", "referenced_type"):
        part = getattr(made, field, None)
        if isinstance(part, A.TypeNode):
            setattr(made, field, _as_integers(part))
    arguments = getattr(made, "generic_args", None)
    if arguments:
        made.generic_args = [
            _as_integers(part) if isinstance(part, A.TypeNode) else part
            for part in arguments
        ]
    return made


def _declarations(program):
    """Each declaration of ``program`` and the field with its type."""
    for structure in iter_structs(program):
        for member in structure.members or []:
            yield member, "member_type"
    variables = list(program.global_variables or [])
    for stage in program_stages(program):
        variables += getattr(stage, "local_variables", None) or []
    for variable in variables:
        yield variable, "var_type"
    for function in iter_functions(program):
        yield function, "return_type"
        for parameter in function.parameters or []:
            yield parameter, "param_type"
        for node in function.body.walk() if function.body is not None else ():
            if isinstance(node, A.VariableNode):
                yield node, "var_type"


class _Doubles(ScopedWalker):
    """A walk that knows the pointers to doubles."""

    def cell(self, expr):
        """The type node of the doubles that the pointer ``expr`` leads to, or ``None``."""
        if isinstance(expr, A.UnaryOpNode) and expr.operator == "&":
            found = self.scope.node_type(expr.operand)
            return found if _is_double(found) else None
        if isinstance(expr, A.UnaryOpNode) and expr.operator in ("++", "--"):
            return self.cell(expr.operand)
        if isinstance(expr, A.TernaryOpNode):
            return self.cell(expr.true_expr) or self.cell(expr.false_expr)
        return _double_element(self.scope.node_type(expr))

    def place(self, node):
        """The type node of the double in memory that ``node`` names, or ``None``."""
        if isinstance(node, A.ArrayAccessNode) or (
            isinstance(node, A.UnaryOpNode) and node.operator == "*"
        ):
            found = self.scope.node_type(node)
            return found if _is_double(found) else None
        return None


class _Links(_Doubles):
    """Which pointers lead to the same memory, and which ones cannot change their type."""

    def __init__(self, program):
        super().__init__(program)
        self.defined = {}
        for function in iter_functions(program):
            self.defined.setdefault(function.name, []).append(function)
        self.linked = {}
        self.seeds, self.fixed = set(), set()
        self.returned = None
        # A pointer of the output leads into buffers, so memory shared by a workgroup is only named directly.
        self.shared = {
            id(_double_element(variable.var_type))
            for variable in program.global_variables or []
            if _is_shared(variable)
        }

    def run(self, function, stage):
        self.returned = function.return_type
        for parameter in function.parameters or []:
            if _is_shared(parameter):
                self.fixed.add(id(_double_element(parameter.param_type)))
        super().run(function, stage)

    def changed(self):
        """The ids of the element types that become integers."""
        found, waiting = set(), list(self.seeds)
        while waiting:
            cell = waiting.pop()
            if cell not in found:
                found.add(cell)
                waiting += self.linked.get(cell, ())
        return set() if found & self.fixed else found

    def link(self, left, right):
        """``left`` and ``right`` are the elements of pointers to one memory."""
        if left is None or right is None:
            self.fix(left if right is None else right)
            return
        if self.shared & {id(left), id(right)}:
            self.fix(left)
        self.linked.setdefault(id(left), set()).add(id(right))
        self.linked.setdefault(id(right), set()).add(id(left))

    def fix(self, cell):
        if cell is not None:
            self.fixed.add(id(cell))

    def visit_declaration(self, node):
        value = node.initial_value
        if _is_shared(node):
            self.fix(_double_element(node.var_type))
        if value is None:
            return
        if isinstance(node.var_type, A.ReferenceType):
            self.fix(self.place(value))
        cell = _double_element(node.var_type)
        if cell is not None:
            self.link(cell, self.cell(value))

    def visit(self, node):
        if isinstance(node, A.FunctionCallNode):
            self.visit_call(node)
            return
        if isinstance(node, A.AssignmentNode):
            pointer = self.cell(node.target)
            if pointer is not None and node.operator == "=":
                self.link(pointer, self.cell(node.value))
            if self.place(node.target) and not (
                node.operator == "=" or is_pure(node.target)
            ):
                self.fix(self.place(node.target))
            return
        if isinstance(node, A.ReturnNode):
            if node.value is not None and self.cell(node.value) is not None:
                self.link(self.cell(node.value), _double_element(self.returned))
            return
        if isinstance(node, A.UnaryOpNode):
            if node.operator in ("++", "--"):
                self.fix(self.place(node.operand))
            return
        if isinstance(node, A.TernaryOpNode):
            arms = self.cell(node.true_expr), self.cell(node.false_expr)
            if arms != (None, None):
                self.link(*arms)
            return
        if isinstance(node, A.BinaryOpNode) and node.operator in _POINTER_OPERATORS:
            return
        if isinstance(node, (A.ArrayAccessNode, A.StatementNode)):
            return
        for field, key in child_slot_list(node):
            self.fix(self.cell(get_child(node, field, key)))

    def visit_call(self, node):
        name, arguments = call_name(node), node.arguments or []
        if name in _ATOMICS and name not in self.defined and arguments:
            cell = self.place(arguments[0])
            if cell is not None:
                self.seeds.add(id(cell))
                if not isinstance(arguments[0], A.ArrayAccessNode):
                    self.fix(cell)
            return
        functions = [
            function
            for function in self.defined.get(name, ())
            if len(function.parameters or []) == len(arguments)
        ]
        for index, argument in enumerate(arguments):
            cell = self.cell(argument)
            if not functions:
                self.fix(cell)
            for function in functions:
                parameter = function.parameters[index]
                if cell is not None:
                    self.link(cell, _double_element(parameter.param_type))
                elif _by_reference(parameter):
                    self.fix(self.place(argument))


def _is_shared(declaration):
    qualifiers = getattr(declaration, "qualifiers", None) or []
    return bool(_SHARED & {str(qualifier).lower() for qualifier in qualifiers})


def _by_reference(parameter):
    qualifiers = {str(q).lower() for q in getattr(parameter, "qualifiers", None) or []}
    return isinstance(parameter.param_type, A.ReferenceType) or bool(
        qualifiers & {"out", "inout"}
    )


class _Exchanges(_Doubles):
    """Rewrites what reads and writes the doubles whose element types are in ``cells``."""

    def __init__(self, program, defined, cells):
        super().__init__(program)
        self.defined, self.cells = defined, cells
        self.helpers = {}
        # The walk has declared nothing but the program's own variables here.
        self.buffers = {
            name: found
            for name in _atomic_roots(program)
            if (found := self.scope.lookup(name)) is not None
        }

    def is_changed(self, node):
        cell = self.place(node)
        return cell is not None and id(cell) in self.cells

    def visit_declaration(self, node):
        self.replace_values(node)

    def visit(self, node):
        self.replace_values(node)
        if isinstance(node, A.AssignmentNode) and self.is_changed(node.target):
            value = node.value
            if node.operator != "=":
                held = call(_VALUE, [clone(node.target)])
                value = A.BinaryOpNode(held, node.operator[:-1], value)
                node.operator = "="
            set_child(node, "value", None, call(_BITS, [call("f64", [value])]))

    def replace_values(self, node):
        for field, key in list(child_slot_list(node)):
            child = get_child(node, field, key)
            if self.is_changed(child):
                if not self.is_place_of(node, field, key):
                    set_child(node, field, key, call(_VALUE, [child]))
            elif isinstance(child, A.AssignmentNode):
                if self.is_changed(child.target) and not isinstance(
                    node, A.StatementNode
                ):
                    set_child(node, field, key, call(_VALUE, [child]))
            elif isinstance(child, A.FunctionCallNode):
                made = self.exchanged(child)
                if made is not None:
                    set_child(node, field, key, made)

    def is_place_of(self, node, field, key):
        """Whether ``node`` takes this child as a place in memory, not as a value."""
        if isinstance(node, A.UnaryOpNode):
            return node.operator == "&"
        if isinstance(node, A.AssignmentNode):
            return field == "target"
        return isinstance(node, A.FunctionCallNode) and (
            field == "arguments" and key == 0 and self.is_atomic(node)
        )

    def is_atomic(self, node):
        name = call_name(node)
        return name in _ATOMICS and name not in self.defined

    def exchanged(self, node):
        """What replaces the atomic call ``node``, or ``None``."""
        if not (self.is_atomic(node) and self.is_changed(node.arguments[0])):
            return None
        name, place = call_name(node), node.arguments[0]
        if name in _CHANGES:
            root = place.array_expr
            buffer = self.buffer(root)
            arguments = [call("u32", [place.index_expr]), node.arguments[1]]
            if buffer is None:
                arguments.insert(0, root)
            made = call(self.helper(name, buffer), arguments)
        else:
            values = [
                call(_BITS, [call("f64", [value])]) for value in node.arguments[1:]
            ]
            made = call(_VALUE, [call(name, [place, *values])])
        made.source_location = node.source_location
        return made

    def buffer(self, root):
        """The text of ``root`` where it is a variable of the program or a member of one, or ``None``.

        A function can use one without a parameter.
        """
        base = root.object_expr if isinstance(root, A.MemberAccessNode) else root
        if not isinstance(base, A.IdentifierNode) or base.name not in self.buffers:
            return None
        if self.scope.lookup(base.name) is not self.buffers[base.name]:
            return None
        return base.name if base is root else f"{base.name}.{root.member}"

    def helper(self, name, buffer):
        """The function that makes the change ``name`` to an element of ``buffer``, or of the pointer it takes."""
        key = name, buffer
        if key not in self.helpers:
            short, change = _CHANGES[name]
            helper = f"cgl_atomic_{short}_f64"
            if buffer:
                helper += "_" + buffer.replace(".", "_")
            while helper in self.defined:
                helper += "_"
            text = _HELPER.format(
                name=helper,
                parameters="" if buffer else "ptr<i64> cells, ",
                cells=buffer or "cells",
                next=change.format("held"),
            )
            self.helpers[key] = _parse_helpers([text])[0]
        return self.helpers[key].name


def _atomic_roots(program):
    """The names of the arrays whose elements ``program`` changes atomically."""
    for node in program.walk():
        if isinstance(node, A.FunctionCallNode) and call_name(node) in _ATOMICS:
            root = getattr((node.arguments or [None])[0], "array_expr", None)
            root = getattr(root, "object_expr", root)
            if isinstance(root, A.IdentifierNode):
                yield root.name

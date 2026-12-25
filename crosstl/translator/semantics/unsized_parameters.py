"""Parameters that take an array of any size get the type of the array or buffer their callers pass.

Rust's ``fn total(values: &[f32])`` and Slang's ``float total(float values[])`` take an array of any size. No other
target has such a parameter, and the size that ``values.length()`` returns is the caller's.

:func:`resolve_unsized_parameters` writes one copy of the function for each combination of types its calls pass:
``float values[3]`` for an array and ``StructuredBuffer<float> values`` for a storage buffer. The first keeps the
function's name; OpenCL C and Mojo take a pointer instead of the buffer. A buffer is memory and no value, so its parameter is not ``inout``. A function with a call whose
argument has no known type stays as it is, and the passes after this one refuse it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import call, child_slots, clone, get_child
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["resolve_unsized_parameters"]

_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})
# Targets whose functions take the address of a buffer and have no buffer type.
_POINTER_TARGETS = frozenset({"opencl", "mojo"})
_COPIED = {"inout", "in", "out"}


def resolve_unsized_parameters(program, target) -> int:
    """Type the parameters that take an array of any size; returns how many functions were written."""
    if not isinstance(program, A.ShaderNode) or target in ("cgl", "crossgl"):
        return 0
    definitions = {}
    for function in iter_functions(program):
        definitions.setdefault(function.name, []).append(function)
    open_functions = {
        name: positions
        for name, functions in definitions.items()
        if len(functions) == 1
        and not functions[0].generic_params
        and functions[0].body is not None
        and (positions := _open_positions(functions[0], target))
    }
    if not open_functions:
        return 0
    return _Resolver(
        program, open_functions, set(definitions), target in _POINTER_TARGETS
    ).resolve()


def _open_positions(function, target):
    """The positions of the parameters of ``function`` that take an array of any size, or a buffer in OpenCL C and Mojo."""
    return [
        index
        for index, parameter in enumerate(function.parameters or [])
        if (
            (
                isinstance(parameter.param_type, A.ArrayType)
                and parameter.param_type.size is None
            )
            or (target in _POINTER_TARGETS and _is_buffer(parameter.param_type))
        )
        and not parameter.attributes
        and "buffer" not in {str(q) for q in parameter.qualifiers or []}
    ]


def _is_buffer(found):
    return (
        isinstance(found, A.NamedType)
        and found.name in _BUFFERS
        and len(found.generic_args) == 1
    )


def _nodes(root):
    stack = [root]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        yield node
        stack.extend(get_child(node, *slot) for slot in child_slots(node))


class _Resolver(ScopedWalker):
    def __init__(self, program, open_functions, names, pointers):
        super().__init__(program)
        self.open = open_functions
        self.pointers = pointers
        self.names = names | {
            node.name
            for node in _nodes(program)
            if isinstance(getattr(node, "name", None), str)
        }
        # name -> (the list that holds the function, the function, its stage)
        self.homes = {}
        for holder, stage in [(program, None)] + [
            (stage, stage) for stage in program_stages(program)
        ]:
            field = "functions" if stage is None else "local_functions"
            functions = getattr(holder, field, None) or []
            for function in functions:
                if getattr(function, "name", None) in self.open:
                    self.homes[function.name] = (functions, function, stage)
        self.copies = {name: {} for name in self.homes}
        self.pending = []
        self.failed = set()

    def resolve(self):
        for function, stage in self._callers():
            self.run(function, stage)
        while self.pending:
            self.run(*self.pending.pop())
        written = 0
        for name, copies in self.copies.items():
            functions, original, _ = self.homes[name]
            if name in self.failed or not copies:
                continue
            at = functions.index(original)
            functions[at : at + 1] = [copied for copied, _ in copies.values()]
            for copied, calls in copies.values():
                for node in calls:
                    node.function.name = copied.name
            written += len(copies)
        return written

    def _callers(self):
        for function in self.program.functions or []:
            if function.name not in self.homes:
                yield function, None
        for stage in program_stages(self.program):
            for function in stage.local_functions or []:
                if function.name not in self.homes:
                    yield function, stage
            if isinstance(stage.entry_point, A.FunctionNode):
                yield stage.entry_point, stage

    def _measure(self, node):
        """Write ``values.length()`` of a parameter that became a buffer as the number of the buffer's elements."""
        callee = node.function
        if (
            not isinstance(callee, A.MemberAccessNode)
            or callee.member != "length"
            or node.arguments
        ):
            return
        measured = self.scope.node_type(callee.object_expr)
        if isinstance(measured, A.NamedType) and measured.name in (*_BUFFERS, "ptr"):
            count = call("buffer_dimensions", [callee.object_expr])
            node.function = node.name = A.IdentifierNode("int")
            node.arguments = node.args = [count]

    def visit(self, node):
        if isinstance(node, A.FunctionCallNode):
            self._measure(node)
        if (
            not isinstance(node, A.FunctionCallNode)
            or call_name(node) not in self.homes
        ):
            return
        name = call_name(node)
        _, original, stage = self.homes[name]
        types = {}
        for index in self.open[name]:
            taken = original.parameters[index].param_type
            passed = (
                self.scope.node_type(node.arguments[index])
                if index < len(node.arguments)
                else None
            )
            if not _fits(passed, taken):
                self.failed.add(name)
                return
            types[index] = passed
        key = tuple(repr(passed) for passed in types.values())
        copies = self.copies[name]
        if key not in copies:
            copies[key] = (self._copy(original, types, bool(copies)), [])
            self.pending.append((copies[key][0], stage))
        copies[key][1].append(node)

    def _copy(self, original, types, renamed):
        copied = clone(original)
        if renamed:
            number = 2
            while f"{original.name}_{number}" in self.names:
                number += 1
            copied.name = f"{original.name}_{number}"
            self.names.add(copied.name)
        for index, passed in types.items():
            parameter = copied.parameters[index]
            if _is_buffer(passed) and self.pointers:
                passed = A.NamedType("ptr", passed.generic_args)
            parameter.param_type = parameter.vtype = clone(passed)
            if not isinstance(passed, A.ArrayType):
                parameter.qualifiers = [
                    q for q in parameter.qualifiers or [] if str(q) not in _COPIED
                ]
        return copied


def _fits(passed, taken):
    """Whether an argument of type ``passed`` gives the parameter type ``taken`` its size."""
    element = taken.generic_args[0] if _is_buffer(taken) else taken.element_type
    if isinstance(passed, A.ArrayType):
        return passed.size is not None and repr(passed.element_type) == repr(element)
    return (
        isinstance(passed, A.NamedType)
        and (passed.name in _BUFFERS or passed.name == "ptr")
        and len(passed.generic_args) == 1
        and repr(passed.generic_args[0]) == repr(element)
    )

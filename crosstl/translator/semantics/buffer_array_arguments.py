"""Pointers into one buffer of an array that a kernel passes to a function.

GLSL and Slang have no object that stands for one buffer of an array whose index is only known at run time, so
:func:`pass_buffer_array_indices` gives a call that passes one a copy of the function. The copy takes the array and
the numbers, and starts with the pointer:

.. code-block:: c

    total(args.grads[t] + 1, n)                        total_args_grads(n, args, t, 1)

    float total(device float* v, uint n) {             float total_args_grads(uint n, device Args& args,
        ... v[i] ...                                                         uint v_buffer, uint v_at) {
    }                                                      device float* v = args.grads[v_buffer] + v_at;
                                                           ... v[i] ...
                                                       }

:mod:`.buffer_array_pointers` writes the pointer out then, also where the copy passes it to a further function, whose
call gets a copy in the next round.
"""

from __future__ import annotations

from .. import ast as A
from .buffer_array_pointers import (
    PointerRewrite,
    index_buffer_array_pointers,
    is_buffer_of_array,
    is_buffer_type,
    keeps_its_buffers,
    kind_name,
    pointer_terms,
    root_of,
    set_subscript,
    subscripts_of,
    sum_of,
)
from .declaration_scopes import declared_names, read_names
from .hub_types import call_name, iter_functions
from .non_uniform_indices import without_non_uniform_qualifier
from .rewrite import clone
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["pass_buffer_array_indices"]

# HLSL passes ``args_grads[NonUniformResourceIndex(t)]`` itself. GLSL output copies a function for a buffer that a
# constant names, and Slang passes a structured buffer.
_GLSL_TARGETS = frozenset({"opengl", "glsl", "gles", "essl", "webgl"})
_TARGETS = _GLSL_TARGETS | {"slang", "vulkan", "spirv"}
_MAX_ROUNDS = 8
_MAX_COPIES = 256


def pass_buffer_array_indices(program, target) -> None:
    """Pass arrays of buffers and indices in place of pointers into one of their buffers."""
    target = str(target or "").lower()
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    copies = _Copies(program)
    for _round in range(_MAX_ROUNDS):
        # A copy can itself pass a buffer to another helper in the next round.
        targets = _pointer_parameters(program)
        if not targets:
            break
        walker = _PassedBuffers(program, targets, target)
        walker.run_program()
        if not copies.replace(walker.found):
            break
        index_buffer_array_pointers(program, target, passed=True)
    copies.drop_replaced()


def _pointer_parameters(program):
    """Index the unique definitions each call can use, including stage-local functions."""
    definitions = {}
    for function in iter_functions(program):
        if function.body is None or getattr(function, "generic_params", None):
            continue
        key = (function.name, len(function.parameters or ()))
        # Even an overload taking scalars makes this name and arity ambiguous.
        definitions[key] = None if key in definitions else function

    targets = {}
    for key, function in definitions.items():
        if function is None:
            continue
        positions = []
        for position, parameter in enumerate(function.parameters or ()):
            wanted = parameter_type(parameter)
            if isinstance(wanted, A.PointerType) or is_buffer_type(wanted):
                positions.append(position)
        if positions:
            targets[key] = function, positions
    return targets


def _path(buffer):
    """The spelling of ``args.grads[t]`` with only the literal subscripts, which names the copy."""
    if isinstance(buffer, A.IdentifierNode):
        return buffer.name
    if isinstance(buffer, A.MemberAccessNode):
        return f"{_path(buffer.object_expr)}_{buffer.member}"
    index = buffer.index_expr
    literal = f"_{index.value}" if isinstance(index, A.LiteralNode) else ""
    return _path(buffer.array_expr) + literal


class _PassedBuffers(ScopedWalker):
    """The calls with a buffer of an array for a pointer: ``(call, callee, {position: argument})``."""

    def __init__(self, program, targets, target):
        super().__init__(program)
        self.targets, self.target = targets, target
        self.found, self.function = [], None

    def run(self, function, stage):
        self.function = function
        super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not node.arguments:
            return
        target = self.targets.get((call_name(node), len(node.arguments)))
        if target is None:
            return
        callee, positions = target
        found = {}
        for position in positions:
            buffer, offsets = pointer_terms(node.arguments[position])
            if not is_buffer_of_array(self.scope, buffer, self.target != "slang"):
                continue
            if self.target in _GLSL_TARGETS and not _numbers(buffer):
                continue
            passed = self.passed(buffer, offsets)
            if passed is not None:
                found[position] = passed
        if found:
            self.found.append((node, callee, found))

    def passed(self, buffer, offsets):
        """``(buffer, offsets, its parameter or None, the type of each number)``, or ``None``."""
        if not keeps_its_buffers(self.function, buffer):
            return None
        root = root_of(buffer)
        kinds = [
            self.scope.infer(without_non_uniform_qualifier(node.index_expr))
            for node in subscripts_of(buffer)
        ]
        moves = [self.scope.infer(offset) for offset in offsets]
        if None in kinds or None in moves:
            return None
        parameter = next(
            (p for p in self.function.parameters or [] if p.name == root.name), None
        )
        names = [kind_name([kind]) for kind in kinds]
        return buffer, offsets, parameter, names, kind_name(moves)


def _numbers(buffer):
    """The subscripts of ``args.grads[t]`` that a copy takes as parameters."""
    return [
        node
        for node in subscripts_of(buffer)
        if not isinstance(node.index_expr, A.LiteralNode)
    ]


class _Copies:
    """Copies of the functions of ``program`` that take an array of buffers and numbers."""

    def __init__(self, program):
        self.program, self.made, self.replaced = program, {}, set()
        self.taken = None

    def replace(self, found):
        """Make each call of ``found`` call a copy; returns whether one does."""
        changed = False
        for node, callee, passed in found:
            key = id(callee), tuple(
                (
                    position,
                    _path(buffer),
                    repr(parameter and parameter_type(parameter)),
                    tuple(kinds),
                    bool(offsets) and kind,
                )
                for position, (buffer, offsets, parameter, kinds, kind) in sorted(
                    passed.items()
                )
            )
            if key not in self.made and len(self.made) < _MAX_COPIES:
                self.made[key] = _copy(callee, passed, self.unique)
                if self.made[key] is not None:
                    self.place(callee, self.made[key])
            copied = self.made.get(key)
            if copied is None:
                continue
            node.function = node.name = A.IdentifierNode(copied.name)
            node.arguments = node.args = _arguments(node, passed)
            self.replaced.add(callee.name)
            changed = True
        return changed

    def unique(self, base):
        if self.taken is None:
            self.taken = declared_names(self.program) | read_names(self.program)
        name, count = base, 1
        while name in self.taken:
            count += 1
            name = f"{base}_{count}"
        self.taken.add(name)
        return name

    def _lists(self):
        yield self.program, "functions"
        for stage in program_stages(self.program):
            yield stage, "local_functions"

    def place(self, callee, copied):
        for owner, field in self._lists():
            functions = list(getattr(owner, field, None) or [])
            for position, known in enumerate(functions):
                if known is callee:
                    functions.insert(position + 1, copied)
                    setattr(owner, field, functions)
                    return

    def drop_replaced(self):
        """Drop the functions that only the replaced calls named."""
        if not self.replaced:
            return
        named = {
            node.name
            for function in iter_functions(self.program)
            if function.body is not None
            for node in function.body.walk()
            if isinstance(node, A.IdentifierNode)
        }
        gone = self.replaced - named
        for owner, field in self._lists():
            functions = getattr(owner, field, None)
            if gone and functions:
                kept = [known for known in functions if known.name not in gone]
                setattr(owner, field, kept)


def _arguments(node, passed):
    """The arguments of ``node`` for the copy that takes ``passed`` as numbers."""
    kept = [
        argument
        for position, argument in enumerate(node.arguments)
        if position not in passed
    ]
    roots = set()
    for _position, (buffer, offsets, parameter, _, _) in sorted(passed.items()):
        if parameter is not None and parameter.name not in roots:
            roots.add(parameter.name)
            kept.append(A.IdentifierNode(parameter.name))
        kept += [
            without_non_uniform_qualifier(number.index_expr)
            for number in _numbers(buffer)
        ]
        if offsets:
            kept.append(sum_of(offsets))
    return kept


def _copy(callee, passed, unique):
    """The copy of ``callee`` for ``passed``, or ``None`` where it does more with a pointer than count and read."""
    copied = clone(callee)
    names = {p.name for p in callee.parameters} | {
        node.name
        for node in callee.body.walk()
        if isinstance(node, (A.IdentifierNode, A.VariableNode))
    }

    def fresh(stem):
        name, count = stem, 1
        while name in names:
            count += 1
            name = f"{stem}_{count}"
        names.add(name)
        return name

    roots, added, pointers, types = {}, [], [], {}

    def number(stem, kind):
        added.append(A.ParameterNode(fresh(stem), A.PrimitiveType(kind)))
        return A.IdentifierNode(added[-1].name)

    for position, (buffer, offsets, root, kinds, kind) in sorted(passed.items()):
        pointer, written = copied.parameters[position], clone(buffer)
        if root is not None:
            if root.name not in roots:
                roots[root.name] = fresh(root.name)
                added.append(
                    A.ParameterNode(
                        roots[root.name],
                        parameter_type(root),
                        qualifiers=list(root.qualifiers),
                        resource_qualifiers=list(root.resource_qualifiers),
                    )
                )
            root_of(written).name = roots[root.name]
        for node, subscript_kind in zip(subscripts_of(written), kinds):
            types[id(node)] = subscript_kind
            if not isinstance(node.index_expr, A.LiteralNode):
                index = number(f"{pointer.name}_buffer", subscript_kind)
                set_subscript(node, index.name)
        start = [number(f"{pointer.name}_from", kind)] if offsets else []
        value = A.BinaryOpNode(written, "+", start[0]) if start else written
        declaration = A.VariableNode(
            pointer.name,
            parameter_type(pointer),
            value,
            qualifiers=list(pointer.qualifiers),
        )
        pointers.append((declaration, written, start, kind))
    kept = [p for i, p in enumerate(copied.parameters) if i not in passed]
    copied.parameters = [*kept, *added]
    body = copied.body
    statements = body.statements if isinstance(body, A.BlockNode) else [body]
    copied.body = A.BlockNode([*(entry[0] for entry in pointers), *statements])
    if not PointerRewrite(copied, types).run(pointers, always=True):
        return None
    paths = "_".join(_path(passed[position][0]) for position in sorted(passed))
    copied.name = unique(f"{callee.name}_{paths}")
    return copied

"""Helper parameters that reach an operand the target needs as a constant expression.

.. code-block:: glsl

    vec4 at(sampler2D t, vec2 uv, ivec2 o) { return textureOffset(t, uv, o); }

    at(t, uv, ivec2(1, 0)) + at(t, uv, ivec2(0, 1))

HLSL, GLSL, SPIR-V and WGSL take the offset ``o`` as a constant expression only, and a parameter is none. The calls
all pass one, so each constant gets its own copy of ``at``, with ``const ivec2 o = ivec2(1, 0);`` in the parameter's
place. Calls that pass the same constants share a copy, and a copy that hands ``o`` on makes copies of the helper it
calls in the same way. A function that no call needs any more is dropped.

:class:`ImmediateHelpers` finds such parameters and makes the copies for :mod:`.texel_offsets`, which knows which
arguments are constant. The program keeps a record of the copies in ``annotations["helper_specializations"]``, which
project reports show.
"""

from __future__ import annotations

import contextlib
import contextvars

from .. import ast as A
from .declaration_scopes import declared_names, read_names
from .hub_types import call_name, type_from_node
from .overloaded_functions import fitting_overloads
from .rewrite import clone
from .scoped_walk import parameter_type, program_stages

__all__ = [
    "HELPER_SPECIALIZATIONS",
    "MAX_COPIES",
    "ImmediateHelpers",
    "recording_helper_specializations",
]

# The program annotation with a record of each copy.
HELPER_SPECIALIZATIONS = "helper_specializations"

_RECORDING = contextvars.ContextVar("helper_specializations", default=None)

# Copies made for one program. The calls beyond them keep their argument, which the generators refuse.
MAX_COPIES = 256


@contextlib.contextmanager
def recording_helper_specializations():
    """Within the block, the yielded list holds the records of the copies in the program that was lowered last."""
    records = []
    token = _RECORDING.set(records)
    try:
        yield records
    finally:
        _RECORDING.reset(token)


class ImmediateHelpers:
    """The functions of ``program`` with parameters that a constant operand is made of.

    ``operands(call)`` gives the arguments of a built-in call that the target needs as constants, ``written(body)`` the
    names that a body may write, and ``names(expression)`` the identifiers that an expression reads.
    """

    def __init__(self, program, operands, written, names):
        self.program = program
        self.copies = {}
        self.added = []
        self.constants = {}
        self.records = {}
        self.replaced = set()
        self.taken = None
        self.functions = {}
        for owner, field in self._containers():
            for function in getattr(owner, field, None) or []:
                if isinstance(function, A.FunctionNode) and function.body is not None:
                    self.functions.setdefault(function.name, []).append(
                        (function, owner)
                    )
        self.positions = {}
        self._find(operands, written, names)
        self.names = {
            function.name
            for known in self.functions.values()
            for function, _owner in known
            if id(function) in self.positions
        }

    def _containers(self):
        yield self.program, "functions"
        for stage in program_stages(self.program):
            yield stage, "local_functions"

    # The parameters -----------------------------------------------------------------------------------------------
    def _find(self, operands, written, names):
        """Fill ``positions``: the parameters of each function that constant operands are made of."""
        bodies = [
            (function, _calls(function.body), written(function.body))
            for known in self.functions.values()
            for function, _owner in known
        ]
        changed = True
        while changed:
            changed = False
            for function, calls, changes in bodies:
                read = set()
                for node in calls:
                    arguments = node.arguments or []
                    for index in operands(node) | self._passed_on(node):
                        if index < len(arguments):
                            read |= names(arguments[index])
                if not read:
                    continue
                _follow_locals(function.body, read, names)
                found = {
                    index
                    for index, parameter in enumerate(function.parameters or [])
                    if parameter.name in read
                    and parameter.name not in changes
                    and _is_integer(parameter)
                }
                if found - self.positions.get(id(function), set()):
                    self.positions[id(function)] = found
                    changed = True

    def _passed_on(self, node):
        found = set()
        for function, _owner in self.functions.get(call_name(node), ()):
            if len(function.parameters or []) == len(node.arguments or []):
                found |= self.positions.get(id(function), set())
        return found

    # The calls ----------------------------------------------------------------------------------------------------
    def callee(self, node, scope):
        """``(function, owner)`` of the helper with immediate parameters that ``node`` calls, or ``None``."""
        found = [
            entry
            for entry in self.functions.get(call_name(node), ())
            if len(entry[0].parameters or []) == len(node.arguments or [])
        ]
        if len(found) > 1:
            fits = fitting_overloads([entry[0] for entry in found], node, scope)
            found = [
                entry for entry in found if any(entry[0] is known for known in fits)
            ]
        if len(found) != 1 or id(found[0][0]) not in self.positions:
            return None
        return found[0]

    def call_copy(self, node, callee, constants, caller):
        """Make ``node`` in ``caller`` call the copy of ``callee`` with ``constants``: position -> ``(key, value)``.

        Returns the function that it calls then.
        """
        function, owner = callee
        key = id(function), tuple(
            (index, constants[index][0]) for index in sorted(constants)
        )
        copied = self.copies.get(key)
        if copied is None:
            if len(self.copies) >= MAX_COPIES:
                return function
            copied = self.copies[key] = self._copy(function, owner, constants)
        callers = self.records[id(copied)]["callers"]
        if caller.name not in callers:
            callers.append(caller.name)
        self.replaced.add(id(function))
        node.function = A.IdentifierNode(copied.name)
        node.name = node.function
        node.arguments = node.args = [
            argument
            for index, argument in enumerate(node.arguments)
            if index not in constants
        ]
        return copied

    def _copy(self, function, owner, constants):
        copied = clone(function)
        spelled = "_".join(
            str(lane).replace("-", "m")
            for index in sorted(constants)
            for lane in constants[index][0]
        )
        copied.name = self._unique(f"{function.name}_{spelled}")
        declarations = []
        for index in sorted(constants):
            parameter = copied.parameters[index]
            declarations.append(
                A.VariableNode(
                    parameter.name,
                    parameter_type(parameter),
                    clone(constants[index][1]),
                    qualifiers=["const"],
                    is_mutable=False,
                )
            )
        copied.parameters = [
            parameter
            for index, parameter in enumerate(copied.parameters)
            if index not in constants
        ]
        copied.body = A.BlockNode([*declarations, *_statements(copied.body)])
        self.functions.setdefault(copied.name, []).append((copied, owner))
        # What it still takes as a constant operand: the parameters that this call passed no constant for.
        shift = sorted(self.positions[id(function)] - set(constants))
        self.positions[id(copied)] = {
            index - sum(gone < index for gone in constants) for index in shift
        }
        self.records[id(copied)] = {
            "function": function.name,
            "name": copied.name,
            "arguments": [
                {
                    "parameter": function.parameters[index].name,
                    "value": list(constants[index][0]),
                }
                for index in sorted(constants)
            ],
            "callers": [],
        }
        self.added.append((function, copied, owner))
        self.constants[id(copied)] = declarations
        return copied

    def _unique(self, base):
        if self.taken is None:
            self.taken = (
                declared_names(self.program)
                | read_names(self.program)
                | set(self.functions)
            )
        name, suffix = base, 2
        while name in self.taken:
            name, suffix = f"{base}_{suffix}", suffix + 1
        self.taken.add(name)
        return name

    # The program --------------------------------------------------------------------------------------------------
    def place_copies(self):
        """Put the copies made since the last call beside their originals; returns ``[(copy, stage or None)]``."""
        added, self.added = self.added, []
        for function, copied, owner in added:
            field = "functions" if owner is self.program else "local_functions"
            functions = list(getattr(owner, field))
            position = next(
                index for index, known in enumerate(functions) if known is function
            )
            functions.insert(position, copied)
            setattr(owner, field, functions)
        return [
            (copied, None if owner is self.program else owner)
            for _function, copied, owner in added
        ]

    def drop_unread_constants(self, function, names):
        """Drop the constants of the copy ``function`` that every operand holds itself now."""
        declared = self.constants.pop(id(function), None)
        if declared:
            read = names(function.body)
            function.body.statements = [
                statement
                for statement in function.body.statements
                if not any(statement is constant for constant in declared)
                or statement.name in read
            ]

    def drop_replaced(self, calls):
        """Drop the functions whose calls all name a copy now; returns the ``id`` of each.

        ``calls`` has the ``(caller, callee)`` pairs that stayed as they were, by the ``id`` of the functions.
        """
        gone, size = set(self.replaced), -1
        while size != len(gone):
            size = len(gone)
            gone -= {callee for caller, callee in calls if caller not in gone}
        for owner, field in self._containers():
            functions = getattr(owner, field, None)
            if gone and functions:
                kept = [function for function in functions if id(function) not in gone]
                setattr(owner, field, kept)
        return gone

    def record(self):
        """Keep a record of the copies with the program."""
        annotations = self.program.annotations
        if self.records:
            annotations.setdefault(HELPER_SPECIALIZATIONS, []).extend(
                self.records.values()
            )
        recording = _RECORDING.get()
        if recording is not None:
            recording[:] = annotations.get(HELPER_SPECIALIZATIONS, [])


def _calls(body):
    return [
        node
        for node in (body.walk() if isinstance(body, A.ASTNode) else ())
        if isinstance(node, A.FunctionCallNode)
    ]


def _statements(body):
    if isinstance(body, A.BlockNode):
        return body.statements or []
    return list(body) if isinstance(body, list) else [body]


def _is_integer(parameter):
    qualifiers = {str(q).lower() for q in getattr(parameter, "qualifiers", None) or []}
    declared = type_from_node(parameter_type(parameter))
    return (
        not qualifiers & {"out", "inout"}
        and declared is not None
        and declared.kind in ("i", "u")
        and declared.bits == 32
    )


def _follow_locals(body, read, names):
    """Add to ``read`` what the locals and the loops that it names are computed from."""
    locals_ = [node for node in body.walk() if isinstance(node, A.VariableNode)]
    loops = [node for node in body.walk() if isinstance(node, A.ForNode)]
    size = -1
    while size != len(read):
        size = len(read)
        for node in locals_:
            if node.name in read and node.initial_value is not None:
                read |= names(node.initial_value)
        for loop in loops:
            inits = loop.init if isinstance(loop.init, list) else [loop.init]
            if any(getattr(init, "name", None) in read for init in inits):
                read |= names(loop.condition)

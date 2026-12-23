"""Helper functions with ``buffer T*`` parameters, written once per buffer they are called with.

WGSL declares a CrossGL ``buffer T*`` as ``var<storage, read_write> name: array<T>``. A helper parameter of that
type would be a ``ptr<storage, array<T>, read_write>``, but core WGSL allows pointer parameters only in the
``function`` and ``private`` address spaces (WGSL section 11.3.1); a ``storage`` pointer parameter needs the
``unrestricted_pointer_parameters`` language extension, which naga does not support.

A WGSL function can name a module-scope ``var<storage>`` directly, so :func:`specialize_buffer_parameters` writes
one copy of such a helper for each set of buffers its calls pass, as the GLSL generator does. The copy has no
buffer parameters, reads and writes the buffers by name, and the calls pass only the other arguments:
``first(x, 1u)`` calls ``fn first_x(k: u32)``. A call is refused with :class:`WGSLBufferParameterError` when a
buffer argument is not a whole module-scope buffer (``first(x + 1, ...)``, or an entry point's own parameter),
since no module-scope variable names it. Overloaded and generic helpers with a buffer parameter are refused too.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = ["WGSLBufferParameterError", "specialize_buffer_parameters"]

_BUFFER_QUALIFIERS = frozenset({"buffer", "storage"})
_DECLARATIONS = (
    A.VariableNode,
    A.ParameterNode,
    A.FunctionNode,
    A.StructNode,
    A.ConstantNode,
)


class WGSLBufferParameterError(TranslationDiagnostic):
    """A buffer argument of a helper call that WGSL output cannot bind to a module-scope buffer."""

    def __init__(self, function, parameter, detail):
        self.function_name = function
        self.parameter_name = parameter
        self.missing_capabilities = ("wgsl.storage-pointer-parameter",)
        super().__init__(
            f"WGSL target cannot pass buffer parameter '{parameter}' of '{function}': core WGSL has no storage "
            f"pointer parameters, so the helper is written once per module-scope buffer, and {detail}",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-buffer-parameter",
        )


def _walk(node):
    return node.walk() if hasattr(node, "walk") else ()


def _is_buffer_pointer(node, type_attribute) -> bool:
    return isinstance(getattr(node, type_attribute, None), A.PointerType) and bool(
        _BUFFER_QUALIFIERS.intersection(
            str(qualifier).lower()
            for qualifier in getattr(node, "qualifiers", None) or []
        )
    )


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if hasattr(stages, "values") else list(stages)


def _function_lists(program):
    lists = [program.functions]
    lists.extend(stage.local_functions for stage in _stages(program))
    return lists


def _declared_names(node) -> set:
    return {
        found.name
        for found in _walk(node)
        if isinstance(found, _DECLARATIONS) and isinstance(found.name, str)
    }


def _module_buffers(program) -> dict:
    """The element type of each module-scope buffer, by name."""
    variables = list(getattr(program, "global_variables", None) or [])
    for stage in _stages(program):
        variables.extend(getattr(stage, "local_variables", None) or [])
    return {
        variable.name: variable.var_type.pointee_type
        for variable in variables
        if _is_buffer_pointer(variable, "var_type")
    }


def _helpers(program, entry_stage):
    """Defined non-entry functions with a buffer pointer parameter, by name; refuses overloaded and generic ones."""
    entries = {
        id(stage.entry_point)
        for stage in _stages(program)
        if getattr(stage, "entry_point", None) is not None
    }
    by_name = {}
    for functions in _function_lists(program):
        for function in functions:
            if isinstance(function, A.FunctionNode) and function.body is not None:
                by_name.setdefault(function.name, []).append(function)
    helpers = {}
    for name, functions in by_name.items():
        for function in functions:
            buffers = [
                parameter.name
                for parameter in function.parameters or []
                if _is_buffer_pointer(parameter, "param_type")
            ]
            if not buffers or id(function) in entries or entry_stage(function):
                continue
            if len(functions) != 1 or getattr(function, "generic_params", None):
                raise WGSLBufferParameterError(
                    name,
                    buffers[0],
                    "an overloaded or generic helper is not written per buffer",
                )
            helpers[name] = function
    return helpers


def _rename(body, old, new) -> None:
    for found in _walk(body):
        if isinstance(found, A.IdentifierNode) and found.name == old:
            found.name = new
            found.identifier = new


def _fresh_name(base, taken) -> str:
    name = base
    index = 1
    while name in taken:
        name = f"{base}_{index}"
        index += 1
    taken.add(name)
    return name


class _Specializer:
    def __init__(self, program, helpers, buffers):
        self.helpers = helpers
        self.buffers = buffers
        self.taken = _declared_names(program)
        self.copies = {}
        self.pending = []

    def bind(self, caller, call):
        helper = self.helpers[call.function.name]
        arguments = list(call.arguments or [])
        if len(arguments) != len(helper.parameters):
            raise WGSLBufferParameterError(
                helper.name,
                next(
                    parameter.name
                    for parameter in helper.parameters
                    if _is_buffer_pointer(parameter, "param_type")
                ),
                f"the call passes {len(arguments)} arguments for "
                f"{len(helper.parameters)} parameters",
            )
        local_names = _declared_names(caller)
        bound = []
        kept = []
        for parameter, argument in zip(helper.parameters, arguments):
            if not _is_buffer_pointer(parameter, "param_type"):
                kept.append(argument)
                continue
            if (
                not isinstance(argument, A.IdentifierNode)
                or argument.name not in self.buffers
                or argument.name in local_names
            ):
                raise WGSLBufferParameterError(
                    helper.name,
                    parameter.name,
                    f"a call from '{caller.name}' passes an argument that is not a whole "
                    "module-scope buffer",
                )
            if repr(self.buffers[argument.name]) != repr(
                parameter.param_type.pointee_type
            ):
                raise WGSLBufferParameterError(
                    helper.name,
                    parameter.name,
                    f"a call from '{caller.name}' passes buffer '{argument.name}' of another "
                    "element type",
                )
            bound.append((parameter.name, argument.name))
        name = self.copy_for(helper, tuple(bound))
        call.function.name = name
        call.function.identifier = name
        call.arguments = kept

    def copy_for(self, helper, bound):
        key = (helper.name, tuple(buffer for _, buffer in bound))
        if key in self.copies:
            return self.copies[key].name
        body_names = _declared_names(helper.body) | {
            parameter.name
            for parameter in helper.parameters
            if not _is_buffer_pointer(parameter, "param_type")
        }
        for parameter, buffer in bound:
            if parameter in body_names or buffer in body_names:
                raise WGSLBufferParameterError(
                    helper.name,
                    parameter,
                    f"it declares '{parameter if parameter in body_names else buffer}', "
                    "which would hide the buffer",
                )
        memo = {}
        parent = getattr(helper, "parent", None)
        if parent is not None:
            memo[id(parent)] = parent
        clone = copy.deepcopy(helper, memo)
        clone.parameters = [
            parameter
            for parameter in clone.parameters
            if not _is_buffer_pointer(parameter, "param_type")
        ]
        for parameter, buffer in bound:
            _rename(clone.body, parameter, buffer)
        clone.name = _fresh_name(
            "_".join([helper.name, *(buffer for _, buffer in bound)]), self.taken
        )
        self.copies[key] = clone
        self.pending.append(clone)
        return clone.name

    def visit(self, function):
        calls = [
            found
            for found in _walk(function.body)
            if isinstance(found, A.FunctionCallNode)
            and isinstance(found.function, A.IdentifierNode)
            and found.function.name in self.helpers
        ]
        for call in calls:
            self.bind(function, call)


def specialize_buffer_parameters(program, entry_stage):
    """Return ``program`` with every helper's buffer pointer parameters bound to module-scope buffers.

    ``entry_stage(function)`` names the stage a top-level function is the entry point of, or returns ``None``.
    The program is copied first when it has such a helper, so the caller's AST is left as it was.
    """
    if program is None or not _helpers(program, entry_stage):
        return program
    program = copy.deepcopy(program)
    helpers = _helpers(program, entry_stage)
    specializer = _Specializer(program, helpers, _module_buffers(program))
    helper_ids = {id(helper) for helper in helpers.values()}
    for functions in _function_lists(program):
        for function in list(functions):
            if isinstance(function, A.FunctionNode) and id(function) not in helper_ids:
                specializer.visit(function)
    for stage in _stages(program):
        entry = getattr(stage, "entry_point", None)
        if isinstance(entry, A.FunctionNode) and all(
            entry is not function for function in stage.local_functions
        ):
            specializer.visit(entry)
    while specializer.pending:
        specializer.visit(specializer.pending.pop(0))
    for functions in _function_lists(program):
        placed = []
        for function in functions:
            if (
                isinstance(function, A.FunctionNode)
                and function.name in helpers
                and function.body is None
            ):
                continue  # the prototype of a helper that the copies replace
            if id(function) not in helper_ids:
                placed.append(function)
                continue
            placed.extend(
                clone
                for (name, _), clone in specializer.copies.items()
                if name == function.name
            )
        functions[:] = placed
    return program

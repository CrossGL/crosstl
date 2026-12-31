"""Helper functions with ``buffer T*`` or storage image parameters, written once per resource they are called with.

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

A storage texture takes the same way. WGSL allows one as a parameter, of exactly the format and access of its binding,
but naga writes texels through a module-scope variable only.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = ["WGSLBufferParameterError", "specialize_buffer_parameters"]

_IMAGE = re.compile(r"(?:[iu](?:64)?)?image(1D|2D|3D|Cube)")
_BUFFER_QUALIFIERS = frozenset({"buffer", "storage"})
_DECLARATIONS = (
    A.VariableNode,
    A.ParameterNode,
    A.FunctionNode,
    A.StructNode,
    A.ConstantNode,
)


class WGSLBufferParameterError(TranslationDiagnostic):
    """A resource argument of a helper call that WGSL output cannot bind to a module-scope variable."""

    def __init__(self, function, parameter, detail, image=False):
        self.function_name = function
        self.parameter_name = parameter
        self.missing_capabilities = ("wgsl.storage-pointer-parameter",)
        kind, reason = "buffer", "core WGSL has no storage pointer parameters"
        if image:
            kind, reason = "storage image", "naga writes module-scope textures only"
        super().__init__(
            f"WGSL target cannot pass {kind} parameter '{parameter}' of '{function}': {reason}, so the helper is "
            f"written once per module-scope {kind}, and {detail}",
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


def _image_type(node, type_attribute):
    """The storage image type a declaration names, or ``None``."""
    name = getattr(getattr(node, type_attribute, None), "name", None)
    return name if isinstance(name, str) and _IMAGE.match(name) else None


def _is_resource(parameter) -> bool:
    return _is_buffer_pointer(parameter, "param_type") or bool(
        _image_type(parameter, "param_type")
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


def _module_resources(program) -> dict:
    """The element type of each module-scope buffer and the type of each storage image, by name."""
    variables = list(getattr(program, "global_variables", None) or [])
    for stage in _stages(program):
        variables.extend(getattr(stage, "local_variables", None) or [])
    found = {
        variable.name: variable.var_type.pointee_type
        for variable in variables
        if _is_buffer_pointer(variable, "var_type")
    }
    for variable in variables:
        if _image_type(variable, "var_type"):
            found[variable.name] = variable.var_type
    for stage in _stages(program):
        # An entry point's image parameters are written as module-scope variables of their names.
        for parameter in getattr(stage.entry_point, "parameters", None) or []:
            if _image_type(parameter, "param_type"):
                found.setdefault(parameter.name, parameter.param_type)
    return found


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
                if _is_resource(parameter)
            ]
            if not buffers or id(function) in entries or entry_stage(function):
                continue
            if len(functions) != 1 or getattr(function, "generic_params", None):
                raise WGSLBufferParameterError(
                    name,
                    buffers[0],
                    "an overloaded or generic helper is not written per resource",
                    _is_image(function, buffers[0]),
                )
            helpers[name] = function
    return helpers


def _is_image(function, name) -> bool:
    return any(
        parameter.name == name and _image_type(parameter, "param_type")
        for parameter in function.parameters or []
    )


def _rename(function, names, declared=()) -> None:
    """Rename identifiers of ``function`` at once by ``names``, and the declarations of ``declared``."""
    for found in _walk(function):
        name = getattr(found, "name", None)
        if isinstance(found, A.IdentifierNode) and name in names:
            found.name = found.identifier = names[name]
        elif isinstance(found, _DECLARATIONS) and name in declared:
            found.name = names[name]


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
                    if _is_resource(parameter)
                ),
                f"the call passes {len(arguments)} arguments for "
                f"{len(helper.parameters)} parameters",
            )
        local_names = _declared_names(caller)
        bound = []
        kept = []
        for parameter, argument in zip(helper.parameters, arguments):
            if not _is_resource(parameter):
                kept.append(argument)
                continue
            image = bool(_image_type(parameter, "param_type"))
            kind = "storage image" if image else "buffer"
            if (
                not isinstance(argument, A.IdentifierNode)
                or argument.name not in self.buffers
                or (
                    argument.name in local_names
                    and not _is_image(caller, argument.name)
                )
            ):
                raise WGSLBufferParameterError(
                    helper.name,
                    parameter.name,
                    f"a call from '{caller.name}' passes an argument that is not a whole "
                    f"module-scope {kind}",
                    image,
                )
            passed = self.buffers[argument.name]
            wanted = parameter.param_type
            if (
                getattr(passed, "name", None) != wanted.name
                if image
                else repr(passed) != repr(wanted.pointee_type)
            ):
                raise WGSLBufferParameterError(
                    helper.name,
                    parameter.name,
                    f"a call from '{caller.name}' passes {kind} '{argument.name}' of another "
                    f"{'type' if image else 'element type'}",
                    image,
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
        memo = {}
        parent = getattr(helper, "parent", None)
        if parent is not None:
            memo[id(parent)] = parent
        clone = copy.deepcopy(helper, memo)
        clone.parameters = [
            parameter for parameter in clone.parameters if not _is_resource(parameter)
        ]
        declared = _declared_names(clone.body) | {
            parameter.name for parameter in clone.parameters
        }
        for parameter, buffer in bound:
            if parameter in declared:
                raise WGSLBufferParameterError(
                    helper.name,
                    parameter,
                    f"it declares '{parameter}', which would hide the buffer",
                    _is_image(helper, parameter),
                )
        # A local with the name of a passed resource would hide it.
        hiding = declared & {buffer for _, buffer in bound}
        names = {name: _fresh_name(f"{name}_local", self.taken) for name in hiding}
        _rename(clone, names, hiding)
        _rename(clone, dict(bound))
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
    specializer = _Specializer(program, helpers, _module_resources(program))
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

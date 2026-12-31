"""Overloaded functions given names of their own, for Rust and OpenCL C, which have no overloading.

SPIR-V and WGSL output hold ``half`` values in ``float`` registers (:mod:`.half`), so ``f(half)`` and ``f(float)`` would
become one function, and so would ``f(uint8)`` and ``f(int)``, whose values are ``int`` registers (:mod:`.narrow`).
SPIR-V's generator passes an array by its address and a number by its value, for all functions of one name alike.
HLSL output holds 8-bit integers in 32 bits too, where ``x + x`` is a ``uint`` and not the ``int`` it is in C, and HLSL,
GLSL and WGSL output hold ``bfloat16`` in ``float``.
:func:`rename_small_overloads` names the overloads with such parameters apart for them. An enumeration is a number of
its underlying type in the output for most targets, where ``f(Mode)`` and ``f(int)`` are one function, or ``f(Max)``
calls the second one; :func:`rename_enum_overloads` tells those apart. The passes that write C's pointers for the other
targets find a function by its name, so :func:`rename_pointer_overloads` names overloads that take pointers first, and
:func:`rename_array_overloads` those that take arrays.

SPIR-V output writes a function with a reference parameter into its callers, and looks for the overload there by types
that it derives again. :func:`rename_reference_overloads` tells it which one a call takes.

CrossGL, like GLSL, HLSL, MSL and C++, lets several functions share a name and chooses among them by the types of a
call's arguments. Rust allows one function of a name in a scope, and C one in a program (C17 6.9 paragraph 5).
:func:`rename_overloaded_functions` keeps the name of the first overload, numbers the others (``f_2``), and gives each
call the name of the overload it resolves to: the one whose parameters match the most arguments exactly, where the
others match through a conversion. A call that fits several overloads equally well is refused.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .bfloat16 import bfloat16_type
from .declaration_scopes import declared_names
from .enum_values import enum_values, scalar_enums
from .function_name_collisions import _declared_names
from .hub_types import (
    FLOAT32,
    INT32,
    HubType,
    _is_pointer,
    arithmetic_result,
    call_name,
    element_type_node,
    promote,
    type_from_node,
)
from .match_statements import spelling
from .resource_shadows import _is_image
from .scoped_walk import ScopedWalker, parameter_type, program_stages
from .sized_enums import enum_number_type

__all__ = [
    "OverloadedCallAmbiguousError",
    "enumeration_of",
    "enumeration_types",
    "fitting_overloads",
    "rename_array_overloads",
    "rename_enum_overloads",
    "rename_image_overloads",
    "rename_overloaded_functions",
    "rename_pointer_overloads",
    "rename_reference_overloads",
    "rename_small_overloads",
    "rename_wide_overloads",
    "separates_overloads",
]

TARGETS = frozenset({"rust", "opencl"})
_FLOAT64 = HubType("f", 64)
_MATRIX = re.compile(r"(\w*)mat([234])(?:x([234]))?")
_MATRIX_PREFIXES = {FLOAT32: "", _FLOAT64: "d"}
_EXACT, _PROMOTED, _CONVERTED, _LISTED, _UNKNOWN = 2, 1.5, 1, 0.25, 0
# Their output has the enumerations of the source, which choose between overloads there too.
_ENUM_TARGETS = frozenset({"", "cgl", "crossgl", "cuda"})
# Their functions take pointers, and their compilers choose between them.
_POINTER_TARGETS = _ENUM_TARGETS | {"hip"}
_ARRAY_TARGETS = _ENUM_TARGETS - {"cuda"}
_IMAGE_TARGETS = frozenset(
    {
        "opengl",
        "glsl",
        "gles",
        "essl",
        "webgl",
        "directx",
        "hlsl",
        "metal",
        "vulkan",
        "spirv",
    }
)
_INLINES_REFERENCES = frozenset({"spirv", "vulkan"})
_WRITTEN = frozenset({"inout", "out"})
_NUMBER_OPERATORS = frozenset("+ - * / % & | ^ << >>".split())


class OverloadedCallAmbiguousError(TranslationDiagnostic):
    """A call that several overloads accept, for a target that needs to know which one it is."""

    def __init__(self, target, name, overloads=(), source_location=None):
        self.source_location = source_location
        fits = ", ".join(_declaration(function) for function in overloads)
        super().__init__(
            f"call to overloaded function '{name}' fits several overloads ({fits}), and {target} output cannot "
            "leave the choice to its compiler; convert the arguments to the parameter types",
            target=target,
            code=f"{CODE_PREFIX}overloaded-call-ambiguous",
        )


def _declaration(function):
    types = (spelling(parameter.param_type) for parameter in function.parameters)
    return f"{function.name}({', '.join(types)})"


def rename_overloaded_functions(program, target, source=None) -> int:
    """Give every overload its own name; returns how many functions were renamed."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode) or target not in TARGETS:
        return 0
    return _rename_overloads(program, target, promotes=source in _CPP_SOURCES)


def rename_small_overloads(program, target, source=None) -> int:
    """Give overloads their own names where one takes a value ``target`` holds in 32 bits; returns how many.

    A CUDA, HIP or Metal call ``f(byte)`` takes ``f(int)`` rather than ``f(unsigned)`` too, which a target that holds the
    byte as a ``uint`` would call. ``f(byte + byte)`` takes ``f(int)`` as well, while the targets that have small integers
    add in their type.
    """
    if target not in _WIDENED:
        return 0
    wanted = _WIDENED[target]
    promotes = source in _CPP_SOURCES
    plain = promotes and target in _PLAIN_NARROW_TARGETS
    if plain and target != "opengl" and _has_small_unsigned(program):

        def wanted(group):
            return _WIDENED[target](group) or _takes_int_and_unsigned(group)

    renames = _rename_overloads(program, target, wanted, promotes=promotes)
    if plain:
        # A call inside a generic function has the types of its instances, whose copies the generators write.
        renames += _rename_overloads(
            program,
            target,
            _takes_small_integers,
            resolver_type=_LenientResolver,
            promotes=True,
        )
    return renames


def rename_enum_overloads(program, target) -> int:
    """Give overloads their own names where only an enumeration tells them apart; returns how many were renamed."""
    if target in _ENUM_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    enumerations = enumeration_types(program)
    return _rename_overloads(
        program,
        target,
        lambda group: _become_one(group, enumerations[0]),
        enumerations,
    )


def enumeration_types(program):
    """The number type of each enumeration of ``program`` and the enumeration of each enumerator, by their names."""
    enums = scalar_enums(program)
    needs_values = any(
        enum.underlying_type is None and any(v.value is not None for v in enum.variants)
        for enum in enums
    )
    values = enum_values(program) if needs_values else {}
    numbers = {
        enum.name: type_from_node(
            enum_number_type(enum, values) or A.PrimitiveType("int")
        )
        for enum in enums
    }
    enumerators = {
        f"{enum.name}::{variant.name}": enum.name
        for enum in enums
        for variant in enum.variants
    }
    return numbers, enumerators


def _become_one(group, numbers):
    """Whether functions of ``group`` have the same parameters once an enumeration is a number."""
    signatures = {_signature(function) for function in group}
    written = {
        tuple(numbers[t] if t in numbers else t for t in types) for types in signatures
    }
    return len(written) < len(signatures)


def rename_pointer_overloads(program, target, source=None) -> int:
    """Give overloads with as many parameters their own names where one takes a pointer; returns how many.

    A group of overloads keeps its name when a call of it does not say which one it means.
    """
    if target in _POINTER_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    return _rename_overloads(
        program,
        target,
        wanted=_differs_in_pointers,
        promotes=source in _CPP_SOURCES,
        resolver_type=_LenientResolver,
    )


def _differs_in_pointers(group):
    """Whether one of several functions with as many parameters has a parameter ``ptr<T>``."""
    counts = [len(function.parameters or []) for function in group]
    return any(
        counts.count(len(function.parameters or [])) > 1
        and any(
            isinstance(type_, _Pointer) and type_.space is None
            for type_ in _signature(function)
        )
        for function in group
    )


def rename_array_overloads(program, target, source=None) -> int:
    """Give overloads their own names where only the lengths or elements of an array tell them apart; returns how many.

    In C++ both are pointers, and an argument ``{a, b}`` names no type that a generator could choose by.
    """
    if target in _ARRAY_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    return _rename_overloads(
        program,
        target,
        wanted=_differs_in_arrays,
        promotes=source in _CPP_SOURCES,
        resolver_type=_LenientResolver,
    )


def rename_image_overloads(program, target, source=None) -> int:
    """Separate storage image overloads before the generator infers access by function name."""
    if target not in _IMAGE_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    groups = {}
    # Resolve only names that identify one helper group throughout the shader.
    # Entry point names belong to the host interface.
    stages = program_stages(program)
    seen = {getattr(stage.entry_point, "name", None) for stage in stages}
    scopes = [program.functions, *(stage.local_functions for stage in stages)]
    for functions in scopes:
        names = {f.name for f in functions or () if isinstance(f, A.FunctionNode)}
        for name in names & seen:
            groups.pop(name, None)
        for name, group in _overloads(functions or ()).items():
            if name not in seen and any(
                _is_image(parameter_type(p)) for f in group for p in f.parameters or ()
            ):
                groups[name] = group
        seen.update(names)
    if not groups:
        return 0
    taken = _declared_names(program) | declared_names(program)
    resolver = _LenientResolver(program, target, groups, taken)
    resolver.scope.enumerations = ({}, {})
    resolver.scope.promotes_unsigned = source in _CPP_SOURCES
    resolver.run_program()
    return resolver.rename()


def _differs_in_arrays(group):
    """Whether two of several functions with as many parameters take different arrays at one place."""
    arrays = {}
    for signature in map(_signature, group):
        for index, type_ in enumerate(signature):
            if isinstance(type_, _Array) and type_.element is not None:
                arrays.setdefault((len(signature), index), set()).add(type_)
    return any(len(found) > 1 for found in arrays.values())


def rename_wide_overloads(program, target) -> int:
    """Give overloads their own names where a 64-bit integer's sign tells them apart, which a pair of words lacks."""
    if target not in {"gles", "wgsl"} or not isinstance(program, A.ShaderNode):
        return 0
    return _rename_overloads(program, target, wanted=_differs_in_wide_sign)


def _differs_in_wide_sign(group):
    signatures = {_signature(function) for function in group}
    unsigned = {
        tuple(
            (
                replace(type_, kind="u")
                if isinstance(type_, HubType) and (type_.kind, type_.bits) == ("i", 64)
                else type_
            )
            for type_ in signature
        )
        for signature in signatures
    }
    return len(unsigned) < len(signatures)


def rename_reference_overloads(program, target, source=None) -> int:
    """Give overloads their own names where one takes a reference, for SPIR-V; returns how many were renamed.

    A name keeps its overloads where a call does not say which of them it takes.
    """
    if target not in _INLINES_REFERENCES or not isinstance(program, A.ShaderNode):
        return 0
    return _rename_overloads(
        program,
        target,
        _takes_references,
        resolver_type=_LenientResolver,
        promotes=source in _CPP_SOURCES,
    )


def _takes_references(group):
    return any(
        isinstance(parameter_type(parameter), A.ReferenceType)
        or not _WRITTEN.isdisjoint(
            str(qualifier).lower() for qualifier in parameter.qualifiers or []
        )
        for function in group
        for parameter in function.parameters or []
    )


def separates_overloads(functions, target, enumerations=None) -> bool:
    """Whether :func:`rename_small_overloads` or :func:`rename_enum_overloads` tells some of ``functions`` apart.

    ``enumerations`` is :func:`enumeration_types` of the program.
    """
    groups = _overloads(functions).values()
    if target in _WIDENED and any(_WIDENED[target](group) for group in groups):
        return True
    return (
        bool(enumerations and enumerations[0])
        and target not in _ENUM_TARGETS
        and any(_become_one(group, enumerations[0]) for group in groups)
    )


def _takes_small_values(group):
    """Whether a parameter is a binary16 number, vector or matrix, or an integer of 8 or 16 bits."""
    return any(
        (
            type_.kind in "fiu" and type_.bits < 32
            if isinstance(type_, HubType)
            else re.match(r"half|f16mat|HubType\(kind='f', bits=16", type_)
        )
        for function in group
        for type_ in _signature(function)
    )


def _takes_bytes(group):
    return any(
        isinstance(type_, HubType) and type_.kind in "iu" and type_.bits == 8
        for function in group
        for type_ in _signature(function)
    )


def _takes_narrow_vectors(group):
    return any(
        isinstance(type_, HubType)
        and type_.kind in "iu"
        and type_.bits < 32
        and type_.lanes > 1
        for function in group
        for type_ in _signature(function)
    )


def _takes_bfloat16(group):
    return any(
        isinstance(type_, str) and bfloat16_type(type_) is not None
        for function in group
        for type_ in _signature(function)
    )


def _differs_in_memory(group):
    """Whether one overload takes the address of an argument, for an array or an output, and another its value."""
    taken = {}
    for function in group:
        parameters = function.parameters or []
        for index, parameter in enumerate(parameters):
            qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
            address = isinstance(parameter_type(parameter), A.ArrayType) or bool(
                qualifiers & {"out", "inout"}
            )
            taken.setdefault((len(parameters), index), set()).add(address)
    return any(len(ways) > 1 for ways in taken.values())


def _becomes_one_in_metal(group):
    """Whether two overloads have one signature once Metal output writes ``unsigned char`` as ``uint``."""
    signatures = {_signature(function) for function in group}
    written = {
        tuple(
            replace(known, bits=32) if _is_word_in_metal(known, parameter) else known
            for known, parameter in zip(_signature(function), function.parameters or [])
        )
        for function in group
    }
    return len(written) < len(signatures)


def _is_word_in_metal(known, parameter):
    if not isinstance(known, HubType) or known.kind not in "iu" or known.bits >= 32:
        return False
    # Metal output keeps the types that a Metal source spells ``short`` and ``ushort3``.
    return "short" not in str(getattr(parameter_type(parameter), "name", ""))


# The sources with C++'s integral promotions.
_CPP_SOURCES = frozenset({"cuda", "hip", "metal", "msl"})
# The targets whose own choice among overloads isn't C++'s for small integers.
_PLAIN_NARROW_TARGETS = frozenset({"directx", "metal", "opengl", "slang"})
_WIDENED = {
    "metal": _becomes_one_in_metal,
    "vulkan": lambda group: _takes_small_values(group) or _differs_in_memory(group),
    "wgsl": lambda group: _takes_small_values(group) or _takes_bfloat16(group),
    "directx": lambda group: _takes_bytes(group) or _takes_bfloat16(group),
    # The GLSL generator names the overloads of ``unsigned char`` itself, but not those of ``uchar2``.
    "opengl": lambda group: _takes_narrow_vectors(group) or _takes_bfloat16(group),
    "slang": lambda group: False,
}


def _overloads(functions):
    """The groups of functions of one name with several signatures, none of them generic."""
    groups = {}
    for function in functions:
        if isinstance(function, A.FunctionNode):
            groups.setdefault(function.name, []).append(function)
    # Definitions with one signature are one function (a prototype and its body), not overloads.
    return {
        name: group
        for name, group in groups.items()
        if len(group) > 1
        and not any(getattr(f, "generic_params", None) for f in group)
        and len({_signature(function) for function in group}) > 1
    }


def _takes_int_and_unsigned(group):
    """Whether two overloads differ in ``int`` and ``unsigned`` at one parameter."""
    kinds = {}
    for function in group:
        for position, known in enumerate(_signature(function)):
            if isinstance(known, HubType) and known.bits == 32 and known.lanes == 1:
                kinds.setdefault(position, set()).add(known.kind)
    return any({"i", "u"} <= found for found in kinds.values())


def _takes_small_integers(group):
    """Whether one overload takes an integer of 8 or 16 bits where another takes something else."""
    types = {}
    for function in group:
        for position, known in enumerate(_signature(function)):
            types.setdefault(position, set()).add(known)
    return any(
        len(known) > 1
        and any(
            isinstance(type_, HubType)
            and type_.kind in "iu"
            and type_.bits < 32
            and type_.lanes == 1
            for type_ in known
        )
        for known in types.values()
    )


def _has_small_unsigned(program):
    for node in program.walk():
        if isinstance(node, A.PrimitiveType):
            known = type_from_node(node)
            if known is not None and known.kind == "u" and known.bits < 32:
                return True
    return False


def _rename_overloads(
    program,
    target,
    wanted=None,
    enumerations=({}, {}),
    resolver_type=None,
    promotes=False,
):
    renames = 0
    names = None
    for stage in [None, *program_stages(program)]:
        owner = program if stage is None else stage
        field = "functions" if stage is None else "local_functions"
        groups = {
            name: group
            for name, group in _overloads(getattr(owner, field, None) or []).items()
            if wanted is None or wanted(group)
        }
        if not groups:
            continue
        names = _declared_names(program) if names is None else names
        resolver = (resolver_type or _OverloadResolver)(program, target, groups, names)
        resolver.scope.enumerations = enumerations
        resolver.scope.promotes_unsigned = promotes
        resolver.run_program()
        renames += resolver.rename()
    return renames


def _matrix_name(name):
    """One spelling for each matrix type name: ``mat2`` is ``mat2x2``."""
    found = _MATRIX.fullmatch(name)
    return found and f"{found[1]}mat{found[2]}x{found[3] or found[2]}"


class _Pointer(str):
    """The spelling of a pointer type, with that of the type it points to and its address space, if it has one."""

    element: object
    space: object


def _pointer(element, space=None):
    pointer = _Pointer(f"ptr<{element}, {space}>")
    pointer.element, pointer.space = element, space
    return pointer


class _Array(str):
    """The spelling of an array or a structured buffer, which is also a ``pointer`` to its first element.

    An array has the type of an ``element`` and a ``size``, which is ``None`` when it isn't a number.
    """

    pointer: _Pointer
    element: object = None
    size: object = None


class _List(str):
    """An array ``{a, b}`` without a written type, with the types of its ``elements``."""

    elements: tuple


class _Reference(str):
    """The spelling of a reference to a structure, whose own name is ``referenced``."""

    referenced: str


def _spelled(type_node):
    if isinstance(type_node, A.PointerType):
        return _pointer(_spelled(type_node.pointee_type), type_node.address_space)
    if _is_pointer(type_node):
        return _pointer(_spelled(element_type_node(type_node)))
    element = element_type_node(type_node)
    if element is not None:
        name, held = getattr(type_node, "name", None), _spelled(element)
        if isinstance(type_node, A.ArrayType):
            size = getattr(type_node.size, "value", type_node.size)
            array = _Array(f"{held}[{size}]")
            array.element = held
            array.size = size if isinstance(size, int) else None
        else:
            array = _Array(name if isinstance(name, str) else type_node)
        array.pointer = _pointer(held)
        return array
    if isinstance(type_node, A.MatrixType):
        element = type_from_node(type_node.element_type)
        prefix = _MATRIX_PREFIXES.get(element, f"{element} ")
        return f"{prefix}mat{type_node.cols}x{type_node.rows}"
    known = type_from_node(type_node)
    if known is not None:
        return known
    if bfloat16_type(type_node) is not None:
        return _bfloat16_name(type_node)
    if isinstance(type_node, A.ReferenceType):
        reference = _Reference(type_node)
        reference.referenced = _spelled(type_node.referenced_type)
        return reference
    name = getattr(type_node, "name", None)
    name = name if isinstance(name, str) else str(type_node)
    return _matrix_name(name) or name


def _bfloat16_name(type_):
    """One spelling for each bfloat16 type: ``bfloat`` and ``bfloat16_t`` are ``bfloat16``."""
    lanes = bfloat16_type(type_).lanes
    return "bfloat16" if lanes == 1 else f"bfloat16vec{lanes}"


def _signature(function):
    return tuple(
        _spelled(parameter_type(parameter)) for parameter in function.parameters or []
    )


class _OverloadResolver(ScopedWalker):
    """Gives each call the name of its overload, innermost calls first, so that outer calls see its result type."""

    infers_locals = True

    def __init__(self, program, target, groups, taken):
        super().__init__(program)
        self.target = target
        self.groups = groups
        self.called = {
            call_name(node)
            for node in program.walk()
            if isinstance(node, A.FunctionCallNode)
        }
        self.new_names = {}
        for name, group in groups.items():
            by_signature = {}
            for function in group:
                signature = _signature(function)
                if signature not in by_signature:
                    by_signature[signature] = (
                        self._fresh(name, taken) if by_signature else name
                    )
                self.new_names[id(function)] = by_signature[signature]
        for group in groups.values():
            for function in group:
                self.scope.functions[self.new_names[id(function)]] = (
                    function.return_type
                )

    @staticmethod
    def _fresh(name, taken):
        number = 2
        while f"{name}_{number}" in taken:
            number += 1
        taken.add(f"{name}_{number}")
        return f"{name}_{number}"

    def run(self, function, stage):
        # No generator writes a template that nothing calls.
        parameters = function.generic_params if function.name in self.called else []
        self.type_parameters = {parameter.name for parameter in parameters or []}
        super().run(function, stage)

    def visit(self, node):
        if isinstance(node, A.FunctionCallNode) and call_name(node) in self.groups:
            overload = self._overload(node, call_name(node))
            if overload is None:
                return
            new_name = self.new_names[id(overload)]
            node.function = (
                A.IdentifierNode(new_name)
                if isinstance(node.function, A.IdentifierNode)
                else new_name
            )
            node.name = node.function

    def _overload(self, call, name):
        """The overload ``call`` resolves to, or ``None`` when it takes none of them, as a built-in's name can."""
        fits = fitting_overloads(self.groups[name], call, self.scope)
        if not fits and self.scope.enumerations[0] and self._is_dependent(call):
            # Each instance of the template may call another overload.
            fits = self.groups[name]
        if not fits:
            return None
        if len({self.new_names[id(function)] for function in fits}) != 1:
            raise OverloadedCallAmbiguousError(
                self.target, name, fits, getattr(call, "source_location", None)
            )
        return fits[0]

    def _is_dependent(self, call):
        """Whether the type of an argument is a parameter of the generic function around ``call``."""
        types = [_argument_type(argument, self.scope) for argument in call.arguments]
        return not self.type_parameters.isdisjoint(map(str, types))

    def rename(self):
        renamed = 0
        for group in self.groups.values():
            for function in group:
                renamed += function.name != self.new_names[id(function)]
                function.name = self.new_names[id(function)]
        return renamed


class _LenientResolver(_OverloadResolver):
    """Leaves the overloads of a name alone where one of its calls does not resolve."""

    def __init__(self, program, target, groups, taken):
        super().__init__(program, target, groups, taken)
        self.renamed_calls = []  # (call, its function and name before)
        self.unresolved = set()

    def visit(self, node):
        if isinstance(node, A.FunctionCallNode) and call_name(node) in self.groups:
            self.renamed_calls.append((node, node.function, node.name))
        super().visit(node)

    def _overload(self, call, name):
        try:
            overload = super()._overload(call, name)
        except OverloadedCallAmbiguousError:
            overload = None
        if overload is None:
            self.unresolved.add(name)
        return overload

    def rename(self):
        for call, function, name in self.renamed_calls:
            if call_name(A.FunctionCallNode(function, [])) in self.unresolved:
                call.function, call.name = function, name
        for name in self.unresolved:
            del self.groups[name]
        return super().rename()


class _Enumeration(str):
    """The name of an enumeration, whose values are also numbers of the type ``number``."""

    number: HubType


def _argument_type(node, scope):
    """A :class:`HubType`, the spelling of another type, or ``None`` when it is not known."""
    numbers, enumerators = getattr(scope, "enumerations", ({}, {}))
    if not numbers:
        return _value_type(node, scope)
    name = getattr(node, "name", None)
    if isinstance(node, A.IdentifierNode) and name in enumerators:
        known = enumerators[name]
    elif isinstance(node, A.FunctionCallNode) and call_name(node) in numbers:
        # ``Mode(1)``
        known = call_name(node)
    elif isinstance(node, A.UnaryOpNode) and node.op in {"+", "-", "~"}:
        # Applying a numeric operator to an unscoped enumerator promotes it
        # before overload resolution. The bare enumerator keeps its own type.
        operand = _argument_type(node.operand, scope)
        if isinstance(operand, _Enumeration):
            return promote(operand.number) if operand.number is not None else None
        if isinstance(operand, HubType):
            return promote(operand)
        return operand if node.op != "~" else None
    elif isinstance(node, A.TernaryOpNode):
        left, right = (
            _argument_type(n, scope) for n in (node.true_expr, node.false_expr)
        )
        if left == right:
            return left
        if isinstance(left, _Enumeration) or isinstance(right, _Enumeration):
            return _numeric_result(left, right)
        known = _value_type(node, scope)
    elif isinstance(node, A.BinaryOpNode) and node.op in _NUMBER_OPERATORS:
        known = scope.infer(node)
        if known is None:
            left = _argument_type(node.left, scope)
            right = _argument_type(node.right, scope)
            if node.op in {"+", "-", "*", "/"}:
                narrow = _bfloat16_result((left, right))
                if narrow is not None:
                    return narrow
            return _numeric_result(left, right, shift=node.op in {"<<", ">>"})
    else:
        known = _value_type(node, scope)
    if isinstance(known, str) and known in numbers:
        known = _Enumeration(known)
        known.number = numbers[known]
    return known


def enumeration_of(node, scope):
    """The name of the enumeration whose value ``node`` is, or ``None``."""
    known = _argument_type(node, scope)
    return str(known) if isinstance(known, _Enumeration) else None


def _numeric_result(left, right, *, shift=False):
    """Arithmetic loses the enumeration type. Only the left operand determines a shift's type."""
    left = getattr(left, "number", left)
    right = getattr(right, "number", right)
    if not all(isinstance(t, HubType) and t.lanes == 1 for t in (left, right)):
        return None
    return promote(left) if shift else arithmetic_result(left, right)


def _address_type(node, scope):
    """The pointer type of ``&place`` and of a pointer or an array that an offset moves, or ``None``."""
    if isinstance(node, A.UnaryOpNode) and node.op == "&":
        held = _value_type(node.operand, scope)
        return None if held is None else _pointer(held)
    if isinstance(node, A.BinaryOpNode) and node.op in ("+", "-"):
        left, right = (_moved(side, scope) for side in (node.left, node.right))
        return left if right is None else right if left is None else None
    return None


def _moved(node, scope):
    held = _address_type(node, scope)
    declared = scope.node_type(node) if held is None else None
    held = _spelled(declared) if declared is not None else held
    held = getattr(held, "pointer", held)
    return held if isinstance(held, _Pointer) else None


def _value_type(node, scope):
    pointer = _address_type(node, scope)
    if pointer is not None:
        return pointer
    if isinstance(node, A.ArrayLiteralNode):
        listed = _List(node)
        listed.elements = tuple(
            # The importers write ``uint[2](1, 2)`` as ``{1, 2}``, so a number says nothing.
            (
                None
                if isinstance(element, A.LiteralNode)
                else _argument_type(element, scope)
            )
            for element in node.elements
        )
        return listed
    known = scope.infer(node)
    if known is not None:
        return known
    if isinstance(node, A.UnaryOpNode) and node.op in ("+", "-"):
        return _argument_type(node.operand, scope)
    if isinstance(node, A.BinaryOpNode) and node.op in ("+", "-", "*", "/"):
        return _bfloat16_result(
            (_argument_type(node.left, scope), _argument_type(node.right, scope))
        )
    if isinstance(node, A.ConstructorNode):
        return _spelled(node.constructor_type)
    declared = scope.node_type(node)
    if declared is None and isinstance(node, A.FunctionCallNode):
        name = call_name(node)
        if name in scope.structs:
            return name
        if bfloat16_type(name) is not None:
            return _bfloat16_name(name)
        if name not in scope.functions and _matrix_name(name):
            return _matrix_name(name)
        declared = scope.functions.get(name)
    return None if declared is None else _spelled(declared)


def _bfloat16_result(types):
    """The type of arithmetic with a ``bfloat16`` operand, which :class:`.TypeScope` has no type for."""
    narrow = [t for t in types if isinstance(t, str) and bfloat16_type(t) is not None]
    if not narrow or None in types:
        return None
    wide = [
        t for t in types if isinstance(t, HubType) and t.kind == "f" and t.bits > 16
    ]
    return wide[0] if wide else narrow[0]


def fitting_overloads(functions, call, scope):
    """Those of ``functions`` whose parameters fit the arguments of ``call`` best.

    An argument that is a reference, ``constant Frame& frame``, also fits a parameter of the structure itself. Where
    several overloads fit only that way, the memory of the arguments decides, which this module does not compare.
    """
    arguments = [_argument_type(argument, scope) for argument in call.arguments or []]
    signatures = [_signature(function) for function in functions]
    fits = _best_fits(functions, signatures, arguments, scope)
    if not fits and any(
        isinstance(type_, _Reference)
        for types in (arguments, *signatures)
        for type_ in types
    ):
        fits = _best_fits(
            functions,
            [_values(types) for types in signatures],
            _values(arguments),
            scope,
        )
        return fits if len(fits) == 1 else []
    return fits


def _values(types):
    return [getattr(type_, "referenced", type_) for type_ in types]


def _best_fits(functions, signatures, arguments, scope):
    best, fits = None, []
    for function, parameters in zip(functions, signatures):
        if len(parameters) != len(arguments):
            continue
        promotes = getattr(scope, "promotes_unsigned", False)
        ranks = [_rank(a, p, promotes) for a, p in zip(arguments, parameters)]
        if None in ranks:
            continue
        score = sum(ranks)
        if best is None or score > best:
            best, fits = score, [function]
        elif score == best:
            fits.append(function)
    return fits


def _rank(argument, parameter, promotes_unsigned=False):
    """How well ``argument`` fits a parameter type, or ``None`` when it does not.

    ``short`` is promoted to ``int``, which every source language prefers to a conversion. ``unsigned short`` is too
    in C++, whose rule ``promotes_unsigned`` stands for.
    """
    if argument is None:
        return _UNKNOWN
    if argument == parameter:
        return _EXACT
    if isinstance(argument, _List):
        return _list_rank(argument, parameter, promotes_unsigned)
    if isinstance(argument, _Array) and isinstance(parameter, _Array):
        unknown = None in (argument.size, parameter.size)
        same = argument.element is not None and argument.element == parameter.element
        return _UNKNOWN if unknown and same else None
    if isinstance(parameter, _Pointer):
        pointer = getattr(argument, "pointer", argument)
        same = isinstance(pointer, _Pointer) and pointer.element == parameter.element
        return _PROMOTED if same else None
    if isinstance(argument, _Enumeration):
        rank = _rank(argument.number, parameter)
        return rank and min(rank, _PROMOTED)
    from_bfloat16, to_bfloat16 = _as_bfloat16(argument), _as_bfloat16(parameter)
    if from_bfloat16 is not None:
        is_float = isinstance(parameter, HubType) and parameter.kind == "f"
        argument, parameter = from_bfloat16, parameter if is_float else None
    elif to_bfloat16 is not None:
        parameter = to_bfloat16
    if isinstance(argument, HubType) and isinstance(parameter, HubType):
        if argument.lanes != parameter.lanes:
            return None
        narrow = argument.kind in ("biu" if promotes_unsigned else "bi")
        if narrow and argument.bits < 32 and parameter.scalar == INT32:
            return _PROMOTED
        return _CONVERTED
    return None


def _list_rank(argument, parameter, promotes_unsigned):
    """How well the list ``argument`` fits a parameter: as its elements do on average, better than one with fewer."""
    count = len(argument.elements)
    if not isinstance(parameter, _Array) or parameter.size is None:
        return _UNKNOWN
    if count != parameter.size:
        return _UNKNOWN if count < parameter.size else None
    ranks = [
        _rank(element, parameter.element, promotes_unsigned)
        for element in argument.elements
    ]
    return None if None in ranks else _LISTED + sum(ranks) / max(count, 1)


def _as_bfloat16(type_):
    return bfloat16_type(type_) if isinstance(type_, str) else None

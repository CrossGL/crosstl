"""Functions that return arrays, for CUDA and HIP.

A C++ function cannot return a built-in array ([dcl.fct]/11), while a CrossGL function can. Such a function returns
the structure ``cgl_array<T, N>``, whose only member is the array. The structure converts to a pointer to its first
element, so a call can be subscripted, and passed to an array parameter, where it stands. A call that initializes
or is assigned to an array is copied with ``cgl_array_store``.
"""

from __future__ import annotations

from ..ast import ArrayLiteralNode, FunctionCallNode
from ..semantics.hub_types import call_name

__all__ = [
    "array_call_declaration",
    "array_call_store",
    "is_array_call",
    "returned_array_type",
    "returned_array_value",
]

_ARRAY = "cgl_array"
_STORE = "cgl_array_store"
_ARRAY_TEXT = f"""\
template <typename T, int N>
struct {_ARRAY} {{
    T items[N];
    __host__ __device__ operator T*() {{ return items; }}
}};"""
_STORE_TEXT = f"""\
template <typename T>
__host__ __device__ inline void {_STORE}(T& target, const T& source)
{{
    target = source;
}}

template <typename T, int N>
__host__ __device__ inline void {_STORE}(T (&target)[N], const T (&source)[N])
{{
    for (int i = 0; i < N; ++i) {{
        {_STORE}(target[i], source[i]);
    }}
}}

template <typename T, int N>
__host__ __device__ inline void {_STORE}(T (&target)[N], const {_ARRAY}<T, N>& source)
{{
    {_STORE}(target, source.items);
}}"""


def is_array_call(codegen, value):
    """Whether ``value`` calls a function of the program that returns an array."""
    if not isinstance(value, FunctionCallNode):
        return False
    name = call_name(value)
    return (
        bool(name)
        and codegen.is_user_defined_function(name)
        and _parts(codegen, codegen.expression_result_type(value)) is not None
    )


def returned_array_type(codegen, type_node):
    """The C++ return type of a function that returns the array ``type_node``, or ``None`` for other types."""
    parts = _parts(codegen, type_node)
    if parts is None:
        return None
    element, extent = parts
    codegen.helper_functions.setdefault(_ARRAY, _ARRAY_TEXT)
    return f"{_ARRAY}<{codegen.map_type(element)}, {extent}>"


def returned_array_value(codegen, value):
    """The operand of a ``return`` of the array ``value``, or ``None`` when the function returns no array."""
    from .cuda_hip_array_copies import generate_cpp_array_initializer

    returned = codegen.current_function_return_type
    if value is None or _parts(codegen, returned) is None:
        return None
    if is_array_call(codegen, value):
        return codegen.visit(value)
    if isinstance(value, (ArrayLiteralNode, FunctionCallNode)):
        return f"{{{codegen.visit(value)}}}"
    elements = generate_cpp_array_initializer(codegen, value, returned)
    return None if elements is None else f"{{{elements}}}"


def array_call_store(codegen, target, value):
    """The statement that copies the result of the call ``value`` into the array named by the text ``target``."""
    codegen.helper_functions.setdefault(_ARRAY, _ARRAY_TEXT)
    codegen.helper_functions.setdefault(_STORE, _STORE_TEXT)
    return f"{_STORE}({target}, {codegen.visit(value)})"


def array_call_declaration(codegen, name, declaration, value):
    """``declaration`` of the array ``name`` and the copy of the call ``value`` into it, or ``None``."""
    if not is_array_call(codegen, value):
        return None
    if declaration.startswith("const "):
        # The copy writes the array after its declaration.
        declaration = declaration[len("const ") :]
    return f"{declaration}; {array_call_store(codegen, name, value)}"


def _parts(codegen, type_name):
    from .cuda_hip_array_copies import array_parts

    return array_parts(codegen.type_name_string(type_name)) if type_name else None

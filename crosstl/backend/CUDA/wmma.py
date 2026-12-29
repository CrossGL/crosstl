"""Whole fragments of CUDA's warp matrix API.

A fragment is opaque to the program. Its C++ template names the shape of the
whole product, including the extent that the variable itself does not hold.
The four collective operations below preserve that shape and both memory orders.
"""

from collections import Counter
from dataclasses import dataclass
from math import prod

from ..common_ast import AssignmentNode, FunctionCallNode, TypeAliasNode, VariableNode
from .array_extents import fold_integer_constant
from .record_types import parameter_name
from .static_local_memory import _nodes, _texts

__all__ = ["lower_wmma"]

_OPERATIONS = frozenset(
    {"load_matrix_sync", "store_matrix_sync", "mma_sync", "fill_fragment"}
)
_GENERATED = frozenset(
    {
        "CooperativeMatrix",
        "cooperative_matrix_load",
        "cooperative_matrix_store",
        "cooperative_matrix_multiply_accumulate",
        "cooperative_matrix_fill",
    }
)
_LAYOUTS = ("mem_col_major", "mem_row_major")
_FACTORS = {
    "half": "f16",
    "__half": "f16",
    "nv_bfloat16": "bfloat16",
    "__nv_bfloat16": "bfloat16",
}


@dataclass(frozen=True)
class _Fragment:
    m: int
    n: int
    role: str
    element: str
    column_major: bool = False

    def spelling(self):
        rows = 16 if self.role == "matrix_b" else self.m
        cols = 16 if self.role == "matrix_a" else self.n
        return (
            f"CooperativeMatrix<{self.element}, {rows}, {cols}, subgroup, {self.role}, "
            "unspecified, unspecified, 32, unspecified, cuda_wmma>"
        )


def _name(converter, text):
    if not isinstance(text, str):
        return ""
    return (
        converter.resolve_namespace_alias_name(text.strip())
        .removeprefix("::")
        .removeprefix("nvcuda::wmma::")
    )


def _shape(converter, arguments, constants):
    if len(arguments) not in (5, 6):
        return None
    role, *sizes, component = arguments[:5]
    role = _name(converter, role)
    extent = [fold_integer_constant(value, constants) for value in sizes]
    if not all(extent):
        return None
    m, n, k = (value for value, _unsigned in extent)
    if (m, n, k) not in {(8, 32, 16), (16, 16, 16), (32, 8, 16)}:
        return None
    if role == "accumulator" and component == "float" and len(arguments) == 5:
        return _Fragment(m, n, role, "f32")
    if role not in {"matrix_a", "matrix_b"} or len(arguments) != 6:
        return None
    layout = _name(converter, arguments[5])
    if component in _FACTORS and layout in {"row_major", "col_major"}:
        return _Fragment(m, n, role, _FACTORS[component], layout == "col_major")
    return None


def _operation(converter, name, args, fragments):
    def fragment(i):
        return fragments.get(args[i]) if isinstance(args[i], str) else None

    if (
        name == "fill_fragment"
        and len(args) == 2
        and fragment(0)
        and fragment(0).role == "accumulator"
    ):
        return AssignmentNode(
            args[0], FunctionCallNode("cooperative_matrix_fill", args[1:])
        ), (0,)
    if name == "mma_sync" and len(args) == 4 and all(fragment(i) for i in range(4)):
        d, a, b, c = (fragment(i) for i in range(4))
        if (
            d == c
            and c.role == "accumulator"
            and a.role == "matrix_a"
            and b.role == "matrix_b"
            and a.element == b.element
            and a.m == b.m == c.m
            and a.n == b.n == c.n
        ):
            return FunctionCallNode(
                "cooperative_matrix_multiply_accumulate", args
            ), range(4)
    if (
        name == "load_matrix_sync"
        and len(args) == 3
        and fragment(0)
        and fragment(0).role != "accumulator"
    ):
        extra = ["0", "true"] if fragment(0).column_major else []
        return FunctionCallNode("cooperative_matrix_load", args + extra), (0,)
    if (
        name == "store_matrix_sync"
        and len(args) == 4
        and fragment(1)
        and fragment(1).role == "accumulator"
    ):
        layout = _name(converter, args[3])
        if layout in _LAYOUTS:
            extra = ["0", "true"] if layout == "mem_col_major" else []
            return FunctionCallNode("cooperative_matrix_store", args[:3] + extra), (1,)
    return None


def _function(converter, function):
    nodes = list(_nodes(function.body))
    variables = [item for item in nodes if isinstance(item, VariableNode)]
    declarations = {}
    for item in variables:
        text = str(item.vtype)
        if "fragment<" not in text:
            continue
        base = converter.resolve_namespace_alias_name(text.partition("<")[0])
        if base.removeprefix("::") == "nvcuda::wmma::fragment":
            declarations[item] = converter.parse_cpp_template(text)[1]
    if not declarations:
        return

    def refuse(reason):
        converter.refuse_import(f"CUDA WMMA in '{function.name}': {reason}")

    size = converter.threadgroup_size
    if size is not None and prod(size) % 32:
        return refuse("the block size does not give complete 32-thread warps")
    # A parameter or a local can hide a namespace constant used in a template argument.
    names = Counter(item.name for item in variables)
    names.update(parameter_name(item) for item in function.params)
    names.update(item.name for item in nodes if isinstance(item, TypeAliasNode))
    if not _GENERATED.isdisjoint(converter.source_identifier_names):
        return refuse("a program declaration can hide a generated matrix operation")
    for name in _LAYOUTS:
        if name in names or converter.lookup_variable_type(name):
            return refuse(f"'{name}' names a program declaration")
    constants = converter.integer_constants.new_scope()
    for name in names:
        constants.declare(name)
    fragments = {}
    for item, arguments in declarations.items():
        fragment = _shape(converter, arguments, constants)
        if (
            not fragment
            or names[item.name] != 1
            or item.value is not None
            or item.qualifiers
            or any(
                arg in names or arg != converter.resolve_type_alias(arg)
                for arg in arguments
                if arg in _FACTORS
            )
        ):
            return refuse(
                f"unsupported or shadowed fragment '{item.name}' of type '{item.vtype}'"
            )
        fragments[item.name] = fragment

    replacements = []
    uses = set()
    for body in (item for item in nodes if isinstance(item, list)):
        for index, call in enumerate(body):
            if not isinstance(call, FunctionCallNode):
                continue
            name = _name(converter, call.name)
            if name not in _OPERATIONS or not any(
                isinstance(arg, str) and arg in fragments for arg in call.args
            ):
                continue
            if name in converter.user_function_names or name in names:
                return refuse(f"'{name}' names a program declaration")
            result = _operation(converter, name, call.args, fragments)
            if result is None:
                return refuse(f"unsupported arguments to '{name}'")
            replacement, positions = result
            uses.update((id(call.args), i) for i in positions)
            replacements.append((body, index, replacement))

    # No access to fragment.x, escaping reference, or forwarding through an unknown helper.
    for owner, key, text in _texts(function.body):
        if text in fragments and (id(owner), key) not in uses:
            return refuse(f"'{text}' is used outside a whole-fragment operation")
    for item in declarations:
        item.vtype = fragments[item.name].spelling()
    for body, index, replacement in replacements:
        body[index] = replacement


def lower_wmma(converter, program):
    """Preserve a warp's shape even on targets with a different native subgroup size."""
    if not any(
        getattr(include, "content", None) == "<mma.h>"
        for include in program.includes or []
    ):
        return
    for function in [*program.functions, *program.kernels]:
        if function.body:
            _function(converter, function)

"""CrossGL forms of the CUDA and HIP ``half`` and ``bfloat16`` arithmetic, comparison and math intrinsics.

``cuda_fp16.h`` and ``cuda_bf16.h`` (CUDA Math API, "Half Precision Intrinsics" and "Bfloat16 Precision
Intrinsics") declare each of these functions for ``__half`` and for ``__nv_bfloat16``, and HIP's ``hip_fp16.h`` and
``hip_bf16.h`` declare the same names. CrossGL has ``f16`` and ``bfloat16`` with the IEEE operations, so both
importers write a call as the operator or built-in that computes the same value, which every target declares, where
they used to keep the CUDA call, which no other target declares:

- ``__hadd``, ``__hsub``, ``__hmul``, ``__hdiv`` and their ``_rn`` forms are the operators ``+ - * /``, rounded to
  nearest even; ``__hneg`` is ``-``, ``__habs`` is ``abs`` and ``__hfma`` is ``fma``. The ``_rn`` forms forbid
  contracting the operation into a multiply-add (:mod:`crosstl.backend.no_contraction`). ``__hadd`` is also the
  integer halving add of the Integer Intrinsics, so it is the half form only when an operand has a 16-bit
  floating-point type.
- ``__hmax`` and ``__hmin`` return the other operand when one is NaN, as ``fmax`` and ``fmin`` do; ``__hmax_nan``
  and ``__hmin_nan`` return NaN when either operand is NaN.
- ``__heq``, ``__hne``, ``__hlt``, ``__hle``, ``__hgt`` and ``__hge`` are ordered comparisons, false when an operand
  is NaN; their ``u`` forms (``__hequ`` ...) are the unordered ones, true when an operand is NaN. ``__hisnan`` is
  ``isnan``, and ``__hisinf`` is -1, 1 or 0 for negative infinity, positive infinity and every other value.
- ``hsqrt``, ``hrsqrt``, ``hrcp``, ``hexp``, ``hexp2``, ``hexp10``, ``hlog``, ``hlog2``, ``hlog10``, ``hsin``,
  ``hcos``, ``htanh``, ``hceil``, ``hfloor``, ``hrint`` and ``htrunc`` are the CrossGL built-ins of the same
  function; ``hrint`` rounds halfway cases to even (``roundEven``), and ``hrcp`` is ``1 / x``.
- The ``half2`` and ``__nv_bfloat162`` forms (``__hsub2``, ``__hneg2``, ``__habs2``, ``__hmax2``, ``h2sqrt``,
  ``h2exp`` ...) compute the same function on each lane, which the CrossGL operators and built-ins do on a vector.

A form that reads an operand twice (``__hne``, the unordered comparisons, ``__hmax_nan``, ``__hisinf``) is written
only when that operand has no side effects; otherwise it is refused with the importer's typed diagnostic, because
CrossGL expressions have no temporaries to hold the value. A name a program defines itself is left to the call of
that function unless C++ reserves it (``__h...``).
"""

from __future__ import annotations

import re

from .pointer_math_import import is_pure_expression

__all__ = ["HALF_INTRINSICS", "format_half_intrinsic"]

# CUDA spellings, and the CrossGL ones the HIP importer records for its declarations.
_HALF_TYPES = {"__half": "f16", "half": "f16", "_Float16": "f16", "f16": "f16"}
_BFLOAT16_TYPES = {
    "__nv_bfloat16": "bfloat16",
    "nv_bfloat16": "bfloat16",
    "__hip_bfloat16": "bfloat16",
    "hip_bfloat16": "bfloat16",
    "__bf16": "bfloat16",
    "bfloat16": "bfloat16",
}
_HALF2_TYPES = {
    "__half2": "f16",
    "half2": "f16",
    "__nv_bfloat162": "bfloat16",
    "nv_bfloat162": "bfloat16",
    "__hip_bfloat162": "bfloat16",
    "vec2<f16>": "f16",
    "vec2<bfloat16>": "bfloat16",
}
_SCALAR_TYPES = {**_HALF_TYPES, **_BFLOAT16_TYPES}

_BINARY_OPERATORS = {
    "__hadd": "+",
    "__hsub": "-",
    "__hmul": "*",
    "__hdiv": "/",
    "__hadd_rn": "+",
    "__hsub_rn": "-",
    "__hmul_rn": "*",
    "__hadd2": "+",
    "__hsub2": "-",
    "__hmul2": "*",
    "__h2div": "/",
    "__hdiv2": "/",
    "__hadd2_rn": "+",
    "__hsub2_rn": "-",
    "__hmul2_rn": "*",
}
_ORDERED_COMPARISONS = {
    "__heq": "==",
    "__hlt": "<",
    "__hle": "<=",
    "__hgt": ">",
    "__hge": ">=",
}
# An unordered comparison is the negation of the ordered comparison that is false exactly when it is true.
_UNORDERED_COMPARISONS = {
    "__hltu": ">=",
    "__hleu": ">",
    "__hgtu": "<=",
    "__hgeu": "<",
}
_UNARY_FUNCTIONS = {
    "__habs": "abs",
    "__habs2": "abs",
    "hsqrt": "sqrt",
    "hrsqrt": "inversesqrt",
    "hexp": "exp",
    "hexp2": "exp2",
    "hexp10": "exp10",
    "hlog": "log",
    "hlog2": "log2",
    "hlog10": "log10",
    "hsin": "sin",
    "hcos": "cos",
    "htanh": "tanh",
    "hceil": "ceil",
    "hfloor": "floor",
    "hrint": "roundEven",
    "htrunc": "trunc",
    "h2sqrt": "sqrt",
    "h2rsqrt": "inversesqrt",
    "h2exp": "exp",
    "h2exp2": "exp2",
    "h2exp10": "exp10",
    "h2log": "log",
    "h2log2": "log2",
    "h2log10": "log10",
    "h2sin": "sin",
    "h2cos": "cos",
    "h2tanh": "tanh",
    "h2ceil": "ceil",
    "h2floor": "floor",
    "h2rint": "roundEven",
    "h2trunc": "trunc",
}
_BINARY_FUNCTIONS = {
    "__hmax": "fmax",
    "__hmin": "fmin",
    "__hmax2": "fmax",
    "__hmin2": "fmin",
}

# Intrinsic name -> number of arguments.
HALF_INTRINSICS = {
    **{name: 2 for name in _BINARY_OPERATORS},
    **{name: 2 for name in _ORDERED_COMPARISONS},
    **{name: 2 for name in _UNORDERED_COMPARISONS},
    **{name: 1 for name in _UNARY_FUNCTIONS},
    **{name: 2 for name in _BINARY_FUNCTIONS},
    "__hneg": 1,
    "__hneg2": 1,
    "__hfma": 3,
    "__hfma2": 3,
    "__hne": 2,
    "__hequ": 2,
    "__hneu": 2,
    "__hmax_nan": 2,
    "__hmin_nan": 2,
    "__hisnan": 1,
    "__hisinf": 1,
    "hrcp": 1,
    "h2rcp": 1,
}
# The two-operand forms that read each operand twice.
_READ_TWICE = frozenset({"__hne", "__hequ", "__hmax_nan", "__hmin_nan"})
# The names that may also be an integer intrinsic: they are the half form only for a 16-bit float operand.
_OVERLOADED_WITH_INTEGERS = frozenset({"__hadd"})


def _base_type(text):
    """The type a declaration spells without cv-qualifiers, references and ``__restrict__``."""
    words = re.sub(r"[&]", " ", str(text or "")).split()
    words = [
        word
        for word in words
        if word not in {"const", "volatile", "__restrict__", "__restrict"}
    ]
    return " ".join(words).replace(" *", "*").strip()


def _element_of(array_type):
    """The element type of a pointer, array or CrossGL buffer type, else ``None``."""
    if not array_type:
        return None
    if array_type.endswith("*"):
        return array_type[:-1].strip()
    match = re.fullmatch(r"(?:array|ptr)<\s*(.+?)\s*(?:,\s*\d+\s*)?>", array_type)
    if match is not None:
        return match.group(1)
    match = re.fullmatch(r"(.+?)\s*\[[^\]]*\]", array_type)
    return match.group(1) if match is not None else None


def _operand_type(converter, node):
    """The CUDA type of ``node`` when the importer can tell it from declarations, else ``None``."""
    kind = type(node).__name__
    if isinstance(node, str):
        declared = converter.lookup_variable_type(node)
        return _base_type(declared) if declared else None
    if kind == "ArrayAccessNode":
        return _element_of(_operand_type(converter, node.array))
    if kind == "CastNode":
        return _base_type(node.target_type)
    if kind == "UnaryOpNode" and node.op in {"-", "+"}:
        return _operand_type(converter, node.operand)
    if kind == "FunctionCallNode":
        name = str(node.name or "").lstrip(":")
        if name in {"__float2half", "__float2half_rn", "__double2half"}:
            return "__half"
        if name in {"__float2bfloat16", "__float2bfloat16_rn", "__double2bfloat16"}:
            return "__nv_bfloat16"
        if name == "make_half2" or name.endswith(("2half2", "2half2_rn")):
            return "__half2"
        if HALF_INTRINSICS.get(name) is not None and name not in (
            _OVERLOADED_WITH_INTEGERS
        ):
            for argument in node.args or []:
                found = _operand_type(converter, argument)
                if found in _SCALAR_TYPES or found in _HALF2_TYPES:
                    return found
    return None


def _element_type(converter, nodes):
    """``f16`` or ``bfloat16`` for the first operand whose type names one, else ``None``."""
    for node in nodes:
        found = _operand_type(converter, node)
        if found in _SCALAR_TYPES:
            return _SCALAR_TYPES[found], 1
        if found in _HALF2_TYPES:
            return _HALF2_TYPES[found], 2
    return None


def _constant(converter, value, element, width):
    if width == 1:
        return f"{element}({value})"
    return converter.format_vector_constructor("vec2", [value, value], element)


def format_half_intrinsic(converter, name, nodes, args, language):
    """The CrossGL text of a half or bfloat16 intrinsic call, or ``None`` when ``name`` is not one.

    ``nodes`` are the parsed arguments and ``args`` their CrossGL text. ``language`` (``"CUDA"`` or ``"HIP"``)
    names the source in a refusal, which ``converter.refuse_import`` records. ``converter.lookup_variable_type``
    gives the declared CUDA type of a name.
    """
    if not isinstance(name, str):
        return None
    bare = name[2:] if name.startswith("::") else name
    if HALF_INTRINSICS.get(bare) != len(args) or len(nodes) != len(args):
        return None
    if not bare.startswith("__") and converter.is_user_defined_function(bare):
        return None
    typed = _element_type(converter, nodes)
    if bare in _OVERLOADED_WITH_INTEGERS and typed is None:
        return None

    def impure(*indices):
        """The refusal of a form that reads an operand with side effects twice, or ``None``."""
        for index in indices:
            if not is_pure_expression(nodes[index]):
                return converter.refuse_import(
                    f"{language} {bare}() reads its operand {args[index]!r} twice, and CrossGL has no temporary "
                    "to hold a value with side effects"
                )
        return None

    if bare in _BINARY_OPERATORS:
        return f"({args[0]} {_BINARY_OPERATORS[bare]} {args[1]})"
    if bare in _ORDERED_COMPARISONS:
        return f"({args[0]} {_ORDERED_COMPARISONS[bare]} {args[1]})"
    if bare in _UNORDERED_COMPARISONS:
        return f"(!({args[0]} {_UNORDERED_COMPARISONS[bare]} {args[1]}))"
    if bare in _UNARY_FUNCTIONS:
        return f"{_UNARY_FUNCTIONS[bare]}({args[0]})"
    if bare in _BINARY_FUNCTIONS:
        return f"{_BINARY_FUNCTIONS[bare]}({args[0]}, {args[1]})"
    if bare in {"__hneg", "__hneg2"}:
        return f"(-{args[0]})"
    if bare in {"__hfma", "__hfma2"}:
        return f"fma({args[0]}, {args[1]}, {args[2]})"
    if bare == "__hisnan":
        return f"isnan({args[0]})"
    refusal = impure(0, 1) if bare in _READ_TWICE else None
    if refusal is not None:
        return refusal
    if bare == "__hne":
        return f"(({args[0]} < {args[1]}) || ({args[0]} > {args[1]}))"
    if bare == "__hequ":
        return f"(!(({args[0]} < {args[1]}) || ({args[0]} > {args[1]})))"
    if bare == "__hneu":
        return f"(!({args[0]} == {args[1]}))"
    if bare in {"__hmax_nan", "__hmin_nan"}:
        function = "fmax" if bare == "__hmax_nan" else "fmin"
        # A NaN operand makes the sum NaN, which is the result these forms return for it.
        return (
            f"((isnan({args[0]}) || isnan({args[1]})) ? ({args[0]} + {args[1]}) "
            f": {function}({args[0]}, {args[1]}))"
        )
    if bare == "__hisinf":
        refusal = impure(0)
        if refusal is not None:
            return refusal
        element = typed[0] if typed else "f16"
        return f"(isinf({args[0]}) ? (({args[0]} < {element}(0)) ? -1 : 1) : 0)"
    if bare in {"hrcp", "h2rcp"}:
        if typed is None:
            return converter.refuse_import(
                f"{language} {bare}({args[0]}): the importer cannot tell whether the operand is a half or a "
                "bfloat16 value"
            )
        element, width = typed
        return f"({_constant(converter, '1.0', element, width)} / {args[0]})"
    return None

"""The derivatives of Slang's built-in functions, as slangc defines them.

Each function of numbers that works component by component has one partial derivative per argument. ``a0`` to ``a2`` are
the arguments and ``r`` the result. Both modes use them: forward sums ``partial * differential`` over the arguments,
backward adds ``partial * result's differential`` to each argument. slangc's own choices are kept, such as half the
derivative for each argument of ``min`` when they are equal, and 1e-7 as the least argument of a square root.
"""

from __future__ import annotations

import copy
import functools

from .slang_object_nodes import nodes_below
from .slang_type_names import vector_parts
from .SlangAst import (
    ASTNode,
    CastNode,
    FunctionCallNode,
    TernaryOpNode,
    VariableNode,
)

__all__ = ["PARTIALS", "SOURCES", "WITHOUT_DERIVATIVE", "partial"]

ONE = "one"

PARTIALS = {
    "abs": ["pick(a0 > 0.0, one, pick(a0 == 0.0, zero, -one))"],
    "acos": ["-1.0 / sqrt(1.0 - a0 * a0)"],
    "acosh": ["1.0 / sqrt(a0 * a0 - 1.0)"],
    "asin": ["1.0 / sqrt(1.0 - a0 * a0)"],
    "asinh": ["1.0 / sqrt(a0 * a0 + 1.0)"],
    "atan": ["1.0 / (1.0 + a0 * a0)"],
    "atan2": ["a1 / (a1 * a1 + a0 * a0)", "-a0 / (a1 * a1 + a0 * a0)"],
    "atanh": ["1.0 / (1.0 - a0 * a0)"],
    "clamp": [
        "pick(a0 < a1, zero, pick(a0 > a2, zero, one))",
        "pick(a0 < a1, one, zero)",
        "pick(a0 < a1, zero, pick(a0 > a2, one, zero))",
    ],
    "cos": ["-sin(a0)"],
    "cosh": ["sinh(a0)"],
    "degrees": ["57.29578"],
    "exp": ["r"],
    "exp2": ["r * 0.6931472"],
    "fma": ["a1", "a0", ONE],
    "fmod": [ONE, None],
    "frac": [ONE],
    "lerp": ["1.0 - a2", "a2", "a1 - a0"],
    "log": ["1.0 / a0"],
    "log10": ["1.0 / (a0 * 2.3025851)"],
    "log2": ["1.0 / (a0 * 0.6931472)"],
    "mad": ["a1", "a0", ONE],
    "max": [
        "pick(a0 > a1, one, pick(a0 < a1, zero, half_))",
        "pick(a1 > a0, one, pick(a1 < a0, zero, half_))",
    ],
    "min": [
        "pick(a0 < a1, one, pick(a0 > a1, zero, half_))",
        "pick(a1 < a0, one, pick(a1 > a0, zero, half_))",
    ],
    "pow": [
        "pick(a0 < 0.000001, zero, r * a1 / a0)",
        "pick(a0 < 0.000001, zero, r * log(a0))",
    ],
    "radians": ["0.017453292"],
    "rcp": ["-1.0 / max(a0 * a0, 0.0000001)"],
    "rsqrt": ["-0.5 / (a0 * sqrt(a0))"],
    "saturate": ["pick(a0 < 0.0, zero, pick(a0 > 1.0, zero, one))"],
    "sin": ["cos(a0)"],
    "sinh": ["cosh(a0)"],
    "sqrt": ["0.5 / sqrt(max(a0, 0.0000001))"],
    "tan": ["1.0 / (cos(a0) * cos(a0))"],
    "tanh": ["1.0 / (cosh(a0) * cosh(a0))"],
}

# Functions slangc differentiates like source code. ``T`` is the type of the first argument and ``S`` its component's.
SOURCES = {
    "length": "S length_(T a) { return sqrt(dot(a, a)); }",
    "distance": "S distance_(T a, T b) { T c = a - b; return sqrt(dot(c, c)); }",
    "normalize": "T normalize_(T a) { return a / sqrt(dot(a, a)); }",
    "reflect": "T reflect_(T a, T b) { return a - 2.0 * dot(b, a) * b; }",
    "refract": (
        """T refract_(T a, T b, S e) {
        S c = dot(b, a);
        S k = 1.0 - e * e * (1.0 - c * c);
        if (k < 0.0) { return T(0.0); }
        return e * a - (e * c + sqrt(k)) * b;
    }"""
    ),
    "determinant2": "S determinant_(T m) { return m[0].x * m[1].y - m[0].y * m[1].x; }",
    "determinant3": "S determinant_(T m) { return dot(m[0], cross(m[1], m[2])); }",
}

# Functions whose result does not change with their arguments, or changes in steps.
WITHOUT_DERIVATIVE = frozenset(
    "all any asint asuint asfloat ceil countbits detach floor isfinite isinf isnan round sign step trunc".split()
)


@functools.lru_cache(maxsize=None)
def _template(text):
    from .SlangLexer import SlangLexer
    from .SlangParser import SlangParser

    return SlangParser(SlangLexer(text, preprocess=False).tokenize()).parse_expression()


def number(kind, text):
    """The number ``text`` as a value of ``kind``."""
    return text if kind == "float" else CastNode(kind, text)


def choose(kind, condition, first, second):
    """``first`` or ``second``, component by component when ``kind`` is a vector."""
    if vector_parts(kind):
        return FunctionCallNode("select", [condition, first, second])
    return TernaryOpNode(condition, first, second)


def partial(name, index, arguments, result, kind):
    """The partial derivative of the built-in ``name`` by argument ``index``: ``None`` for zero, ``"one"`` for one."""
    text = PARTIALS[name][index]
    if text in (None, ONE):
        return text
    values = {f"a{position}": item for position, item in enumerate(arguments)}
    values["r"] = result
    values["one"] = number(kind, "1.0")
    values["zero"] = number(kind, "0.0")
    values["half_"] = number(kind, "0.5")

    def filled(node):
        if isinstance(node, VariableNode):
            return copy.deepcopy(values[node.name])
        if not isinstance(node, ASTNode):
            return node
        for field, value in list(vars(node).items()):
            if isinstance(value, ASTNode):
                setattr(node, field, filled(value))
            elif isinstance(value, list):
                setattr(node, field, [filled(item) for item in value])
        if isinstance(node, FunctionCallNode) and node.name == "pick":
            return choose(kind, *node.args)
        return node

    return filled(copy.deepcopy(_template(text)))


def names_in(node):
    """The variables ``node`` reads."""
    return {
        item.name
        for item in nodes_below(node)
        if isinstance(item, VariableNode) and not item.vtype
    }

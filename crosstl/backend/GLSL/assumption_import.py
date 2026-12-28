"""GL_EXT_expect_assume: hints to a compiler, which change no value.

``expectEXT(value, expected)`` is ``value``. ``assumeEXT(condition)`` says nothing the translation needs, but its
condition is still evaluated where it may have an effect.
"""

from .aggregate_equality import is_pure
from .OpenglAst import FunctionCallNode

__all__ = ["import_assumption"]


def import_assumption(importer, node):
    """CrossGL for the statement ``node`` where it is an ``assumeEXT``, otherwise ``None``."""
    if (
        not isinstance(node, FunctionCallNode)
        or importer.function_call_name(node) != "assumeEXT"
        or len(node.args) != 1
    ):
        return None
    condition = node.args[0]
    if is_pure(condition):
        return ""
    return f"if ({importer.generate_expression(condition)}) {{ }}"

"""Copy GLSL structure fields when specialization controls an array length.

GLSL for SPIR-V rejects whole-value initialization and assignment even if
both sides use the same specialization constant. Indexing the array is
legal. Its length remains a specialization expression, so do not unroll
the copy at the default size.
"""

import re

from ..ast import ConstructorNode, FunctionCallNode, IdentifierNode
from .array_utils import split_array_type_suffix

__all__ = ["specialized_struct_copy"]


def _depth(type_name, constants):
    _, suffix = split_array_type_suffix(type_name)
    if not suffix or not constants.intersection(re.findall(r"\w+", suffix)):
        return 0
    return suffix.count("[")


def _constructor(node):
    if isinstance(node, ConstructorNode):
        return getattr(node.constructor_type, "name", node.constructor_type)
    if isinstance(node, FunctionCallNode):
        return getattr(node.function, "name", node.function)
    return None


def specialized_struct_copy(codegen, name, value):
    """A statement copying matching, independent values into a local, or None."""
    constants = codegen.glsl_specialization_dependent_names
    if not constants:
        return None
    struct = codegen.local_variable_types.get(name)
    if not isinstance(struct, str):
        return None
    members = codegen.struct_member_types.get(struct)
    if not members or not all(isinstance(t, str) for t in members.values()):
        return None
    depths = [_depth(t, constants) for t in members.values()]
    if not any(depths):
        return None

    target = codegen.glsl_local_identifier_name(name)
    fields = [codegen.glsl_struct_member_name(struct, field) for field in members]
    if isinstance(value, IdentifierNode):
        if codegen.glsl_source_expression_type(value) != struct:
            return None
        source = codegen.generate_expression(value)
        if not source.isidentifier():
            return None
        sources = [f"{source}.{field}" for field in fields]
    else:
        if _constructor(value) != struct or len(value.arguments) != len(fields):
            return None
        # A loop must not repeat a side effect or observe an earlier field write.
        sources = []
        for arg, expected in zip(value.arguments, members.values()):
            if not isinstance(arg, IdentifierNode) or arg.name == name:
                return None
            if codegen.glsl_source_expression_type(arg) != expected:
                return None
            source = codegen.generate_expression(arg)
            if not source.isidentifier():
                return None
            sources.append(source)

    lines = []
    for field, depth, source in zip(fields, depths, sources):
        dest = f"{target}.{field}"
        prefix = ""
        for _ in range(depth):
            index = codegen.glsl_synthetic_local_identifier("cglArrayIndex")
            prefix += f"for (int {index} = 0; {index} < {dest}.length(); ++{index}) "
            dest += f"[{index}]"
            source += f"[{index}]"
        lines.append(f"{prefix}{dest} = {source};")
    return "\n".join(lines)

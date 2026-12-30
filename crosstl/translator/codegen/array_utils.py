"""Utility functions for array handling in code generators.

This module provides common functions for handling array types, array access,
and type detection across different code generators.
"""

import ast
import re
from typing import Any, Dict, Optional, Tuple


class _UnsignedLiteralInt(int):
    """Integer constant whose unsigned source type must survive lookup."""


class ZeroExtentArrayUnsupportedError(ValueError):
    """A target cannot yet preserve a zero-extent standard array object."""

    project_diagnostic_code = "project.translate.zero-extent-array-unsupported"

    def __init__(self, target, source_type):
        super().__init__(
            f"{target} cannot yet preserve the layout and value semantics of "
            f"zero-extent standard array '{source_type}'"
        )
        self.source_type = source_type
        self.reason = "zero-extent-standard-array"
        self.missing_capabilities = (f"{target}.zero-extent-standard-array",)


def parse_array_type(type_name: str) -> Tuple[str, Optional[int]]:
    """Parse an array type string into base type and size, returning None size for dynamic arrays."""
    if not type_name or "[" not in type_name:
        return type_name, None

    if type_name.endswith("]"):
        open_bracket = type_name.find("[")
        base_type = type_name[:open_bracket]
        size_str = type_name[open_bracket + 1 : -1]

        if not size_str:
            return base_type, None

        try:
            return base_type, int(size_str)
        except ValueError:
            return base_type, None

    return type_name, None


_OUTER_ARRAY_DIMENSION = re.compile(
    r"\s*(?P<base>[^\[\]]+?)\s*\[\s*(?P<count>[^\[\]]*?)\s*\](?P<rest>(?:\s*\[[^\[\]]*\])*)\s*"
)


def split_outer_array_dimension(type_name: str) -> Optional[Tuple[str, str]]:
    """``("float[3]", "2")`` for ``float[2][3]``: the element type and the extent text of the outermost dimension.

    A C-style array spelling lists its dimensions outermost first (``float a[2][3]`` holds two ``float[3]``, as in
    GLSL 4.60 section 4.1.9), so the element type keeps every bracket after the first. ``None`` when ``type_name``
    is not an array spelling.
    """
    match = _OUTER_ARRAY_DIMENSION.fullmatch(str(type_name or ""))
    if match is None:
        return None
    rest = re.sub(r"\s+", "", match.group("rest"))
    return match.group("base") + rest, match.group("count")


def format_array_type(
    base_type: str, size: Optional[int], lang_style: str = "glsl"
) -> str:
    """Format an array type for a target language style ('glsl', 'hlsl', 'metal', 'spirv')."""
    if lang_style == "hlsl":
        if size is None:
            return f"{base_type}[1024]"
        else:
            return f"{base_type}[{size}]"
    elif lang_style == "metal":
        if size is None:
            return f"array<{base_type}, 1024>"
        else:
            return f"array<{base_type}, {size}>"
    elif lang_style == "spirv":
        if size is None:
            return f"array_{base_type}_dynamic"
        else:
            return f"array_{base_type}_{size}"
    else:  # glsl and default
        if size is None:
            return f"{base_type}[]"
        else:
            return f"{base_type}[{size}]"


def _first_top_level_array_bracket(type_name: str) -> int:
    """Index of the first ``[`` outside generic ``<...>`` brackets, or ``-1``."""
    angle_depth = 0
    for index, ch in enumerate(type_name):
        if ch == "<":
            angle_depth += 1
        elif ch == ">" and angle_depth > 0:
            angle_depth -= 1
        elif ch == "[" and angle_depth == 0:
            return index
    return -1


def format_c_style_array_declaration(type_name: str, variable_name: str) -> str:
    """Format a declaration when the type string includes C-style array suffixes.

    Converts "float[4]", "vec3[]", or "float[3][4]" into
    "float name[4]", "vec3 name[]", or "float name[3][4]".
    A reference to an array, "float[4]&", becomes "float (&name)[4]".
    Non-array type strings are returned as "type name".
    """
    if not type_name or "[" not in type_name:
        return f"{type_name} {variable_name}"

    open_bracket = _first_top_level_array_bracket(type_name)
    if open_bracket < 0:
        return f"{type_name} {variable_name}"
    base_type = type_name[:open_bracket]
    array_suffix = type_name[open_bracket:].rstrip()
    if array_suffix.endswith("]&"):
        return f"{base_type} (&{variable_name}){array_suffix[:-1]}"
    return f"{base_type} {variable_name}{array_suffix}"


def split_array_type_suffix(type_name: str) -> Tuple[str, str]:
    """Split an array type string while preserving the full array suffix.

    Unlike parse_array_type(), this keeps non-literal sizes such as
    "float[(2 + 1) * 2]" intact instead of treating them as unsized arrays.
    """
    if not type_name or "[" not in type_name:
        return type_name, ""

    open_bracket = _first_top_level_array_bracket(type_name)
    if open_bracket < 0:
        return type_name, ""
    return type_name[:open_bracket], type_name[open_bracket:]


def prepend_array_dimension(element_type: str, size=None) -> str:
    """The C-style spelling of an array of ``size`` elements of the type spelled ``element_type``.

    The new dimension is the outermost, so its suffix comes first: an array of 2 ``float[3]`` is ``float[2][3]``
    (C, GLSL 4.60 section 4.1.9, HLSL and MSL all read ``T a[2][3]`` as 2 arrays of 3). ``size`` is the spelled
    extent; ``None`` or ``""`` leaves the dimension unsized.
    """
    base_type, array_suffix = split_array_type_suffix(str(element_type))
    extent = "" if size is None else size
    return f"{base_type}[{extent}]{array_suffix}"


def collect_struct_member_types(structs, type_name_string) -> Dict[str, Dict[str, str]]:
    """Collect raw struct member types for expression type inference."""
    member_types = {}
    for struct in structs or []:
        struct_name = getattr(struct, "name", None)
        members = getattr(struct, "members", None)
        if not struct_name or members is None:
            continue
        member_types[struct_name] = {
            member.name: _struct_member_type_name(member, type_name_string)
            for member in members
            if getattr(member, "name", None)
        }
    return member_types


def _struct_member_type_name(member, type_name_string) -> str:
    """Return a string type name for a struct member-like node."""
    if member.__class__.__name__ == "ArrayNode":
        element_type = getattr(
            member, "element_type", getattr(member, "vtype", "float")
        )
        base_type = type_name_string(element_type)
        size = getattr(member, "size", None)
        return f"{base_type}[{size}]" if size else f"{base_type}[]"
    if hasattr(member, "member_type"):
        return type_name_string(member.member_type)
    return type_name_string(getattr(member, "vtype", "float"))


def detect_array_element_type(
    array_type: str, type_mapping: Dict[str, Any] = None
) -> str:
    """Return the element type of an array type string, optionally remapped."""
    base_type, _ = parse_array_type(array_type)

    if type_mapping and base_type in type_mapping:
        return type_mapping[base_type]

    return base_type


def get_array_size_from_node(node) -> Optional[int]:
    """Return the integer array size from an AST ArrayNode, or None for dynamic arrays."""
    if not hasattr(node, "size"):
        return None

    if node.size is None:
        return None

    try:
        return int(node.size)
    except (ValueError, TypeError):
        return None


def _evaluate_unsigned_operation(operator, left: int, right: int) -> Optional[int]:
    """``left`` operator ``right`` of ``uint`` operands, such as ``uint(1024) / 32``, or ``None`` where one wraps."""
    if left < 0 or right < 0 or operator not in {"+", "-", "*", "/", "%"}:
        return None
    value = evaluate_literal_int_expression(f"{left} {operator} {right}")
    if value is None or not 0 <= value <= 0xFFFFFFFF:
        return None
    return _UnsignedLiteralInt(value)


def evaluate_literal_int_expression(
    expr, constants: Optional[Dict[str, int]] = None
) -> Optional[int]:
    """Evaluate a narrow integer-only AST expression.

    This is used for declaration sizing hints where accepting dynamic values would
    be unsafe. It supports integer arithmetic, comparisons, logical operators,
    and conditionals over compile-time values. Named constants are resolved only
    from the explicit constants map supplied by the caller.
    """
    constants = constants or {}

    if expr is None:
        return None

    if isinstance(expr, bool):
        return int(expr)

    if isinstance(expr, int):
        return expr

    if isinstance(expr, str):
        parsed = _parse_decimal_int_literal(expr)
        if parsed is not None:
            return parsed
        if expr in constants:
            return constants[expr]
        return _evaluate_literal_int_text_expression(expr, constants)

    class_name = expr.__class__.__name__
    if "Assignment" in class_name:
        return None  # ``n[0] = 8`` has the value 8, but it also stores it.
    if hasattr(expr, "value"):
        value = getattr(expr, "value")
        parsed = evaluate_literal_int_expression(value, constants)
        if parsed is not None:
            if "Literal" in class_name:
                literal_type = _literal_type_name(getattr(expr, "literal_type", None))
                if literal_type is not None:
                    return _coerce_literal_int(literal_type, parsed)
            return parsed

    name = getattr(expr, "name", None)
    if isinstance(name, str) and name in constants:
        return constants[name]

    if "UnaryOp" in class_name:
        operand = evaluate_literal_int_expression(
            getattr(expr, "operand", None), constants
        )
        if operand is None:
            return None
        operator = getattr(expr, "operator", getattr(expr, "op", None))
        if isinstance(operand, _UnsignedLiteralInt) and operator != "!":
            return None
        if operator == "+":
            return operand
        if operator == "-":
            return -operand
        if operator == "~":
            return ~operand
        if operator == "!":
            return int(not operand)
        return None

    if "TernaryOp" in class_name:
        condition = evaluate_literal_int_expression(
            getattr(expr, "condition", None), constants
        )
        if condition is None:
            return None
        selected = (
            getattr(expr, "true_expr", None)
            if condition != 0
            else getattr(expr, "false_expr", None)
        )
        return evaluate_literal_int_expression(selected, constants)

    if "BinaryOp" in class_name:
        left = evaluate_literal_int_expression(getattr(expr, "left", None), constants)
        operator = getattr(expr, "operator", getattr(expr, "op", None))
        if left is None:
            return None
        if operator in {"&&", "and"}:
            if left == 0:
                return 0
            right = evaluate_literal_int_expression(
                getattr(expr, "right", None), constants
            )
            return None if right is None else int(right != 0)
        if operator in {"||", "or"}:
            if left != 0:
                return 1
            right = evaluate_literal_int_expression(
                getattr(expr, "right", None), constants
            )
            return None if right is None else int(right != 0)
        right = evaluate_literal_int_expression(getattr(expr, "right", None), constants)
        if right is None:
            return None
        if isinstance(left, _UnsignedLiteralInt) or isinstance(
            right, _UnsignedLiteralInt
        ):
            return _evaluate_unsigned_operation(operator, int(left), int(right))
        if operator == "+":
            return left + right
        if operator == "-":
            return left - right
        if operator == "*":
            return left * right
        if operator == "/" and right != 0:
            quotient = abs(left) // abs(right)
            return -quotient if (left < 0) != (right < 0) else quotient
        if operator == "%" and right != 0:
            quotient = abs(left) // abs(right)
            quotient = -quotient if (left < 0) != (right < 0) else quotient
            return left - quotient * right
        if operator == "<<" and right >= 0:
            return left << right
        if operator == ">>" and right >= 0:
            return left >> right
        if operator == "&":
            return left & right
        if operator == "|":
            return left | right
        if operator == "^":
            return left ^ right
        if operator == "==":
            return int(left == right)
        if operator == "!=":
            return int(left != right)
        if operator == "<":
            return int(left < right)
        if operator == "<=":
            return int(left <= right)
        if operator == ">":
            return int(left > right)
        if operator == ">=":
            return int(left >= right)

    if "Cast" in class_name:
        return _evaluate_literal_int_cast(
            getattr(expr, "target_type", None),
            getattr(expr, "expression", None),
            constants,
        )

    if "Constructor" in class_name:
        return _evaluate_literal_int_constructor(
            getattr(expr, "constructor_type", getattr(expr, "vector_type", None)),
            getattr(expr, "arguments", getattr(expr, "args", [])),
            constants,
        )

    if "FunctionCall" in class_name:
        return _evaluate_literal_int_constructor(
            getattr(expr, "function", getattr(expr, "name", None)),
            getattr(expr, "arguments", getattr(expr, "args", [])),
            constants,
        )

    if "MemberAccess" in class_name or "Swizzle" in class_name:
        return _evaluate_literal_int_swizzle(expr, constants)

    return None


_UNSIGNED_DECIMAL = re.compile(r"\b(\d+)[uU]\b")


def _evaluate_literal_int_text_expression(
    expression: str, constants: Dict[str, int]
) -> Optional[int]:
    """Evaluate a parsed integer expression without executing source text.

    An expression with an unsigned literal (``N * 2u``) has a value only when no step leaves the range of ``uint``.
    """
    expression, unsigned = _UNSIGNED_DECIMAL.subn(r"\1", expression)
    try:
        root = ast.parse(expression, mode="eval").body
    except (SyntaxError, ValueError):
        return None

    def evaluate(node):
        value = evaluate_step(node)
        if unsigned and value is not None and not 0 <= value <= 0xFFFFFFFF:
            return None
        return value

    def evaluate_step(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                return None
            return node.value
        if isinstance(node, ast.Name):
            value = constants.get(node.id)
            return (
                value
                if isinstance(value, int) and not isinstance(value, bool)
                else None
            )
        if isinstance(node, ast.UnaryOp):
            operand = evaluate(node.operand)
            if operand is None:
                return None
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.Invert):
                return ~operand
            return None
        if not isinstance(node, ast.BinOp):
            return None
        left = evaluate(node.left)
        right = evaluate(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, (ast.Div, ast.FloorDiv)) and right != 0:
            quotient = abs(left) // abs(right)
            return -quotient if (left < 0) != (right < 0) else quotient
        if isinstance(node.op, ast.Mod) and right != 0:
            quotient = abs(left) // abs(right)
            quotient = -quotient if (left < 0) != (right < 0) else quotient
            return left - quotient * right
        if isinstance(node.op, ast.LShift) and right >= 0:
            return left << right
        if isinstance(node.op, ast.RShift) and right >= 0:
            return left >> right
        if isinstance(node.op, ast.BitAnd):
            return left & right
        if isinstance(node.op, ast.BitOr):
            return left | right
        if isinstance(node.op, ast.BitXor):
            return left ^ right
        return None

    return evaluate(root)


def fold_array_type_counts(
    type_name: str, constants: Optional[Dict[str, int]] = None
) -> str:
    """Rewrite each ``[count]`` of ``type_name`` that is a compile-time integer.

    ``vec4[(12 * 3)]`` becomes ``vec4[36]`` and ``float[N + 1]`` becomes
    ``float[5]`` when ``constants`` maps ``N`` to 4. A count that does not
    evaluate, or evaluates to a negative value, is kept as written so that
    layout planners still refuse it.
    """
    text = str(type_name or "")
    if "[" not in text:
        return text
    constants = constants or {}
    pieces = []
    index = 0
    while index < len(text):
        open_index = text.find("[", index)
        if open_index < 0:
            pieces.append(text[index:])
            break
        depth = 0
        close_index = -1
        for position in range(open_index, len(text)):
            if text[position] == "[":
                depth += 1
            elif text[position] == "]":
                depth -= 1
                if depth == 0:
                    close_index = position
                    break
        if close_index < 0:
            pieces.append(text[index:])
            break
        count_text = text[open_index + 1 : close_index].strip()
        value = None
        if count_text and not count_text.isdigit() and "[" not in count_text:
            value = _evaluate_literal_int_text_expression(count_text, constants)
        pieces.append(text[index:open_index])
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            pieces.append(f"[{int(value)}]")
        else:
            pieces.append(text[open_index : close_index + 1])
        index = close_index + 1
    return "".join(pieces)


def _evaluate_literal_int_cast(target_type, expression, constants) -> Optional[int]:
    """Evaluate a narrow integer cast expression when it is compile-time safe."""
    type_name = _literal_type_name(target_type)
    value = evaluate_literal_int_expression(expression, constants)
    return _coerce_literal_int(type_name, value)


def _evaluate_literal_int_constructor(
    constructor, arguments, constants
) -> Optional[int]:
    """Evaluate scalar integer constructors used as constant integer expressions."""
    type_name = _literal_type_name(constructor)
    args = list(arguments or [])
    if len(args) != 1:
        return None
    value = evaluate_literal_int_expression(args[0], constants)
    return _coerce_literal_int(type_name, value)


def _evaluate_literal_int_swizzle(expr, constants) -> Optional[int]:
    """Evaluate scalar swizzles from literal integer vector constructors."""
    components = getattr(expr, "member", None)
    vector_expr = getattr(expr, "object_expr", None)
    if components is None:
        components = getattr(expr, "components", None)
        vector_expr = getattr(expr, "vector_expr", None)
    if not isinstance(components, str) or len(components) != 1:
        return None

    component_index = _swizzle_component_index(components)
    if component_index is None:
        return None

    class_name = vector_expr.__class__.__name__ if vector_expr is not None else ""
    if "FunctionCall" in class_name:
        type_name = _literal_type_name(
            getattr(vector_expr, "function", getattr(vector_expr, "name", None))
        )
        args = getattr(vector_expr, "arguments", getattr(vector_expr, "args", []))
    elif "Constructor" in class_name:
        type_name = _literal_type_name(getattr(vector_expr, "constructor_type", None))
        args = getattr(vector_expr, "arguments", [])
    else:
        return None

    if not _is_integer_vector_type(type_name):
        return None
    args = list(args or [])
    if len(args) == 1:
        arg_index = 0
    elif component_index < len(args):
        arg_index = component_index
    else:
        return None

    value = evaluate_literal_int_expression(args[arg_index], constants)
    return _coerce_literal_int(_integer_vector_element_type(type_name), value)


def _literal_type_name(node) -> Optional[str]:
    """Return a compact type/function name for literal expression decisions."""
    if isinstance(node, str):
        return node
    if node is None:
        return None
    name = getattr(node, "name", None)
    if isinstance(name, str):
        return name
    identifier = getattr(node, "identifier", None)
    if isinstance(identifier, str):
        return identifier
    return None


def _coerce_literal_int(type_name, value) -> Optional[int]:
    """Return an integer value when the target type preserves integer indexing."""
    if value is None:
        return None
    if type_name == "bool":
        return int(value != 0)
    bits = _narrow_integer_bits(type_name)
    if bits is not None:
        signed = _is_signed_integer_scalar_type(type_name)
        if not -(signed << (bits - 1)) <= value < 1 << (bits - signed):
            return None
    if isinstance(value, _UnsignedLiteralInt) and type_name in ("int", "i32"):
        return int(value) if value < 2**31 else None
    if _is_signed_integer_scalar_type(type_name):
        return None if isinstance(value, _UnsignedLiteralInt) else value
    if _is_unsigned_integer_scalar_type(type_name):
        # Preserve unsigned provenance for direct fixed extents. Arithmetic
        # has a value only where no unsigned type wraps.
        return _UnsignedLiteralInt(value) if value >= 0 else None
    return None


def _narrow_integer_bits(type_name) -> Optional[int]:
    """The width of an 8- or 16-bit integer type, whose values a cast can change."""
    normalized = "".join(str(type_name or "").split()).lower()
    if normalized in ("i8", "u8", "int8_t", "uint8_t") or normalized.endswith("char"):
        return 8
    if normalized in ("i16", "u16", "int16_t", "uint16_t") or normalized.endswith(
        "short"
    ):
        return 16
    return None


def _is_signed_integer_scalar_type(type_name) -> bool:
    normalized = "".join(str(type_name or "").split()).lower()
    return normalized in {
        "bool",
        "i8",
        "i16",
        "i32",
        "i64",
        "char",
        "short",
        "int",
        "long",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "signed",
        "signedchar",
        "signedshort",
        "signedint",
        "signedlong",
        "signedlonglong",
    }


def _is_unsigned_integer_scalar_type(type_name) -> bool:
    normalized = "".join(str(type_name or "").split()).lower()
    return normalized in {
        "u8",
        "u16",
        "u32",
        "u64",
        "uchar",
        "ushort",
        "uint",
        "ulong",
        "size_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "unsigned",
        "unsignedchar",
        "unsignedshort",
        "unsignedint",
        "unsignedlong",
        "unsignedlonglong",
    }


def _is_integer_vector_type(type_name) -> bool:
    return isinstance(type_name, str) and (
        type_name in {"ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4"}
        or type_name in {"int2", "int3", "int4", "uint2", "uint3", "uint4"}
    )


def _integer_vector_element_type(type_name) -> Optional[str]:
    if not isinstance(type_name, str):
        return None
    if type_name.startswith(("ivec", "int")):
        return "int"
    if type_name.startswith(("uvec", "uint")):
        return "uint"
    return None


def _swizzle_component_index(component) -> Optional[int]:
    component_groups = ("xyzw", "rgba", "stpq")
    for group in component_groups:
        index = group.find(component)
        if index != -1:
            return index
    return None


def collect_literal_int_constants(constants) -> Dict[str, int]:
    """Collect resolvable integer compile-time constants by name."""
    resolved = {}
    pending = list(constants or [])

    changed = True
    while changed:
        changed = False
        remaining = []
        for const in pending:
            name = getattr(const, "name", None)
            if not name or name in resolved:
                continue

            const_type = _literal_type_name(getattr(const, "const_type", None))
            signed_type = _is_signed_integer_scalar_type(const_type)
            unsigned_type = _is_unsigned_integer_scalar_type(const_type)
            if const_type is not None and not (signed_type or unsigned_type):
                continue

            value = evaluate_literal_int_expression(
                getattr(const, "value", None), resolved
            )
            if value is None:
                remaining.append(const)
                continue

            if unsigned_type:
                if value < 0:
                    continue
                value = _UnsignedLiteralInt(value)
            elif isinstance(value, _UnsignedLiteralInt):
                continue

            resolved[name] = value
            changed = True
        pending = remaining

    return resolved


def _parse_decimal_int_literal(value: str) -> Optional[int]:
    """Parse a signed decimal integer string, returning ``None`` on failure."""
    value = value.strip()
    if not value:
        return None

    sign = ""
    digits = value
    if value[0] in "+-":
        sign = value[0]
        digits = value[1:]

    if not digits.isdigit():
        return None

    return int(f"{sign}{digits}")

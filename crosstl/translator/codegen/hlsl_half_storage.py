"""Bit-preserving storage for logical HLSL binary16 and bfloat16 values.

A bfloat16 value is a ``uint`` in a register and a ``uint16_t`` in a buffer.
"""

import re

from ..ast import (
    ArrayAccessNode,
    ArrayNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
    PointerAccessNode,
    SwizzleNode,
    UnaryOpNode,
    VariableNode,
)
from ..resource_storage import BINARY16_STORAGE, resource_storage_header
from .array_utils import split_array_type_suffix
from .union_layout import UnionLayoutCollector


class DirectXHalfStorageError(ValueError):
    project_diagnostic_code = "project.translate.directx-half-storage-unsupported"
    missing_capabilities = ("directx.half-storage",)

    def __init__(self, message, *, reason, source_type=None, source_location=None):
        super().__init__(message)
        self.reason = reason
        self.source_type = source_type
        self.source_location = source_location


class HLSLHalfStorage:
    """Keep logical types separate from structured-buffer representations."""

    resource_types = {
        "StructuredBuffer",
        "RWStructuredBuffer",
        "RasterizerOrderedStructuredBuffer",
        "AppendStructuredBuffer",
        "ConsumeStructuredBuffer",
    }

    def __init__(self, generator, ast=None):
        self.generator = generator
        self.structures = {}
        self.resources = {}
        self.updates = {}
        # The function that converts each array type, by its type and direction.
        self.arrays = {}
        self.constant_types = {}
        self.reserved = (
            {
                node.name
                for node in generator.walk_ast(ast)
                if isinstance(getattr(node, "name", None), str)
            }
            if ast is not None
            else set()
        )
        self.visiting = set()
        self.unchanged_structures = set()

    def name(self, stem):
        candidate = stem
        index = 0
        while candidate in self.reserved:
            index += 1
            candidate = f"{stem}_{index}"
        self.reserved.add(candidate)
        return candidate

    def shape(self, value_type):
        mapped = self.generator.map_type(value_type)
        return re.fullmatch(r"float16_t([234]?)", str(mapped))

    def bfloat_lanes(self, value_type):
        """1 for bfloat16, N for an N-lane bfloat16 vector, else ``None``."""
        return self.generator.hlsl_bfloat16_lanes(value_type)

    def bfloat_storage(self, value_type):
        """The buffer type of a bfloat16 scalar, vector or array, else ``None``."""
        g = self.generator
        base, suffix = split_array_type_suffix(str(g.type_name_string(value_type)))
        lanes = self.bfloat_lanes(base)
        if lanes is None:
            return None
        g.validate_hlsl_bfloat16_storage_profile(
            operation="storage declaration", source_type=base
        )
        g.requires_hlsl_bfloat16_storage = True
        return f"uint16_t{lanes if lanes > 1 else ''}{suffix}"

    def member_type(self, member):
        g = self.generator
        if isinstance(member, ArrayNode):
            return f"{g.type_name_string(member.element_type)}[{g.expression_to_string(member.size)}]"
        return g.type_name_string(
            getattr(
                member,
                "member_type",
                getattr(member, "var_type", getattr(member, "vtype", None)),
            )
        )

    def physical_type(self, value_type):
        g = self.generator
        bfloat = self.bfloat_storage(value_type)
        if bfloat is not None:
            return bfloat
        mapped = g.map_type(value_type)
        match = re.fullmatch(r"float16_t([234]?)", str(mapped))
        if match:
            return "uint16_t" + match.group(1)
        if "[" in str(mapped):
            base, suffix = str(mapped).split("[", 1)
            return self.physical_type(base) + "[" + suffix
        if mapped in self.structures:
            return self.structures[mapped]["physical"]
        declaration = getattr(g, "structs_by_name", {}).get(mapped)
        if (
            declaration is None
            # A union is stored as its words, whatever its members are.
            or UnionLayoutCollector.attribute(declaration, "union_layout") is not None
            or (mapped, id(declaration)) in self.unchanged_structures
        ):
            return mapped
        if mapped in self.visiting:
            raise DirectXHalfStorageError(
                "Recursive value structures have no finite buffer layout",
                reason="recursive-storage-structure",
                source_type=mapped,
            )
        self.visiting.add(mapped)
        try:
            members = [
                (
                    member.name,
                    self.member_type(member),
                    g.hlsl_matrix_orientation_prefix(member),
                )
                for member in declaration.members
                if not g.hlsl_static_struct_member(member)
            ]
            fields = [
                (name, logical, self.physical_type(logical), orientation)
                for name, logical, orientation in members
            ]
        finally:
            self.visiting.remove(mapped)
        if all(g.map_type(logical) == physical for _, logical, physical, _ in fields):
            self.unchanged_structures.add((mapped, id(declaration)))
            return mapped
        if any(
            g.hlsl_struct_member_is_resource(logical) for _, logical, _, _ in fields
        ):
            raise DirectXHalfStorageError(
                "Half buffer structures cannot contain resource handles",
                reason="resource-storage-member-unsupported",
                source_type=mapped,
            )
        record = {
            "physical": self.name(f"__crossgl_half_storage_{mapped}"),
            "decode": self.name(f"__crossgl_half_load_{mapped}"),
            "encode": self.name(f"__crossgl_half_store_{mapped}"),
            "fields": fields,
        }
        self.structures[mapped] = record
        return record["physical"]

    def lowered(self, value_type):
        """Whether a buffer of these values is read and written through conversions.

        Buffers of bfloat16 scalars have their own access path in the generator.
        """
        if value_type is None:
            return False
        base, _ = split_array_type_suffix(
            str(self.generator.type_name_string(value_type))
        )
        if self.bfloat_lanes(base) == 1:
            return False
        return self.physical_type(value_type) != self.generator.map_type(value_type)

    def is_bfloat_array(self, value_type):
        base, suffix = split_array_type_suffix(
            str(self.generator.type_name_string(value_type))
        )
        return bool(suffix) and self.bfloat_lanes(base) == 1

    def updatable(self, value_type):
        return bool(self.shape(value_type)) or self.bfloat_lanes(value_type) is not None

    def homogeneous(self, value_type):
        if self.shape(value_type):
            return True
        self.physical_type(value_type)
        record = self.structures.get(self.generator.map_type(value_type))
        return (
            record is not None
            and bool(record["fields"])
            and all(
                self.generator.map_type(logical) == "float16_t"
                for _, logical, _, _ in record["fields"]
            )
        )

    def convert(self, value_type, rendered, *, encode=False):
        g = self.generator
        lanes = self.bfloat_lanes(value_type)
        if lanes is not None:
            base = "uint16_t" if encode else "uint"
            return f"{base}{lanes if lanes > 1 else ''}({rendered})"
        if self.shape(value_type):
            intrinsic = "asuint16" if encode else "asfloat16"
            if (
                g.hlsl_function_name_is_shadowed(intrinsic)
                or intrinsic in g.global_variable_types
            ):
                raise DirectXHalfStorageError(
                    f"Exact half storage requires the unshadowed {intrinsic} intrinsic",
                    source_type=g.type_name_string(value_type),
                    reason="storage-intrinsic-shadowed",
                )
            return f"{intrinsic}({rendered})"
        self.physical_type(value_type)
        record = self.structures.get(g.map_type(value_type))
        if record is not None:
            return f"{record['encode' if encode else 'decode']}({rendered})"
        if self.lowered(value_type):
            return self.convert_array(value_type, rendered, encode)
        return rendered

    def convert_array(self, value_type, rendered, encode):
        """An array through a function that returns it in a structure, since HLSL functions return no arrays."""
        g = self.generator
        source = str(g.type_name_string(value_type))
        if "[]" in source.replace(" ", ""):
            raise DirectXHalfStorageError(
                "Half storage arrays need a size to be converted as one value",
                reason="array-storage-value-unsupported",
                source_type=source,
            )
        name = self.arrays.get((source, encode))
        if name is None:
            name = self.arrays[source, encode] = self.name(
                f"__crossgl_half_{'store' if encode else 'load'}_array"
            )
        return f"{name}({rendered}).elements"

    def binding_type(self, binding):
        if binding is None or binding.get("kind") == "workgroup-pointer":
            return None
        g = self.generator
        if (
            g.hlsl_resource_type_name(binding.get("resource_type"))
            not in self.resource_types
        ):
            return None
        logical = binding.get("source_element_type") or binding.get("element_type")
        return logical if self.lowered(logical) else None

    def holds(self, expression):
        """Whether ``expression`` names a place in a buffer that is read and written through a conversion."""
        g = self.generator
        node = expression
        while True:
            if isinstance(node, ArrayAccessNode):
                pointer = node.array
            elif isinstance(node, MemberAccessNode):
                pointer = node.object
            elif isinstance(node, SwizzleNode):
                pointer = node.vector_expr
            elif isinstance(node, PointerAccessNode):
                pointer = node.pointer_expr
            elif isinstance(node, UnaryOpNode) and node.op == "*":
                pointer = node.operand
            else:
                return False
            if not isinstance(node, (MemberAccessNode, SwizzleNode)):
                binding = g.hlsl_resource_pointer_binding(pointer)
                if self.binding_type(binding) is not None:
                    return self.lowered(g.hlsl_source_expression_type(expression))
            node = pointer

    def access(self, expression, *, write=False):
        """Return the physical lvalue and its logical type without copying storage."""
        g = self.generator
        if isinstance(expression, PointerAccessNode):
            return self.access(
                MemberAccessNode(
                    UnaryOpNode("*", expression.pointer_expr), expression.member
                ),
                write=write,
            )
        if isinstance(expression, SwizzleNode):
            return self.access(
                MemberAccessNode(expression.vector_expr, expression.components),
                write=write,
            )
        if isinstance(expression, MemberAccessNode):
            base = self.access(expression.object, write=write)
            if base is None:
                return None
            raw, logical = base
            if g.hlsl_union_layout_for_type(logical) is not None:
                return None
            if not self.lowered(logical):
                return None  # its members are stored as they are
            value_type = g.hlsl_source_expression_type(expression)
            if value_type is None:
                record = self.structures.get(g.map_type(logical))
                value_type = (
                    next(
                        (
                            field[1]
                            for field in record["fields"]
                            if field[0] == expression.member
                        ),
                        None,
                    )
                    if record
                    else None
                )
            return (
                (f"{raw}.{expression.member}", value_type)
                if value_type is not None
                else None
            )
        if isinstance(expression, FunctionCallNode):
            name = g.function_call_name(expression)
            if (
                name != "buffer_load"
                or g.hlsl_function_name_is_shadowed(name)
                or len(expression.arguments) != 2
            ):
                return None
            pointer, index = expression.arguments
        elif isinstance(expression, ArrayAccessNode):
            base = self.access(expression.array, write=write)
            if base is not None:
                raw, logical = base
                if not self.lowered(logical) and not self.is_bfloat_array(logical):
                    return None  # a matrix of halves is stored as it is
                return (
                    f"{raw}[{g.generate_expression(expression.index)}]",
                    g.hlsl_source_expression_type(expression),
                )
            pointer, index = expression.array, expression.index
        elif isinstance(expression, UnaryOpNode) and expression.op == "*":
            if isinstance(
                expression.operand, UnaryOpNode
            ) and expression.operand.op in {"++", "--"}:
                return None
            pointer, index = expression.operand, 0
        else:
            return None
        binding = g.hlsl_resource_pointer_binding(pointer)
        logical = self.binding_type(binding)
        if logical is None:
            return None
        if isinstance(expression, FunctionCallNode):
            g.validate_buffer_call_access("buffer_load", expression.arguments)
        raw = self.place(logical, pointer, index, write=write)
        return (raw, logical) if raw is not None else None

    def place(self, logical, pointer, index, *, write=False):
        """The element ``pointer[index]`` of a buffer of ``logical`` values as it is stored."""
        g = self.generator
        raw = g.generate_hlsl_resource_pointer_access(
            pointer, index, require_write=write, physical=True
        )
        if raw is None or not split_array_type_suffix(g.type_name_string(logical))[1]:
            return raw
        return f"{raw}.v"  # HlslStorageArrayElements puts an array into a structure

    def read(self, expression):
        if isinstance(expression, (str, IdentifierNode, VariableNode)):
            name = self.generator.hlsl_identifier_name(
                expression if isinstance(expression, str) else expression.name
            )
            logical = self.constant_types.get(name)
            return self.convert(logical, name) if logical is not None else None
        if isinstance(expression, UnaryOpNode) and expression.op in {"++", "--"}:
            access = self.access(expression.operand, write=True)
            if access is None:
                return None
            raw, logical = access
            if not self.updatable(logical) and not self.lowered(logical):
                return None
            self.access(expression.operand)
            if not self.updatable(logical):
                raise DirectXHalfStorageError(
                    "Half storage updates require scalar or vector values",
                    reason="update-shape-unsupported",
                    source_type=logical,
                )
            lanes = self.bfloat_lanes(logical)
            if lanes is not None:
                self.generator.hlsl_bfloat16_decode("", lanes)
                self.generator.hlsl_bfloat16_encode("", lanes)
            key = (
                (
                    self.generator.map_type(logical)
                    if lanes is None
                    else f"bfloat{lanes if lanes > 1 else ''}"
                ),
                expression.op,
                bool(getattr(expression, "is_postfix", False)),
            )
            if key not in self.updates:
                self.updates[key] = self.name("__crossgl_half_storage_update")
            return f"{self.updates[key]}({raw})"
        access = self.access(expression)
        return self.convert(access[1], access[0]) if access else None

    def statement(self, expression):
        g = self.generator
        if not isinstance(expression, FunctionCallNode):
            return None
        name = g.function_call_name(expression)
        arguments = expression.arguments
        if (
            name != "buffer_store"
            or g.hlsl_function_name_is_shadowed(name)
            or len(arguments) != 3
        ):
            return None
        if self.binding_type(g.hlsl_resource_pointer_binding(arguments[0])) is None:
            return None
        return g.generate_buffer_call(name, arguments, statement_context=True)

    def assignment(self, node, target, value, operator, *, statement_context):
        access = self.access(target, write=True)
        if access is None:
            return None
        g = self.generator
        raw, logical = access
        lanes = self.bfloat_lanes(logical)
        if lanes is None and not self.lowered(logical):
            return None
        if operator == "=":
            rhs = g.generate_expression_with_expected(
                value, logical, source_location=getattr(node, "source_location", None)
            )
        elif lanes is not None:
            self.access(target)
            if self.has_side_effects(target) or (
                self.has_side_effects(value)
                and not g.hlsl_minimum_precision_compound_target_is_stable(target)
            ):
                raise DirectXHalfStorageError(
                    "Compound updates of bfloat16 storage require a stable index and value",
                    reason="side-effecting-assignment-target",
                    source_type=logical,
                    source_location=getattr(node, "source_location", None),
                )
            rhs = g.generate_hlsl_bfloat16_compound_assignment(
                node, target, value, operator, target_type=logical, lhs=raw
            ).removeprefix(f"{raw} = ")
        else:
            self.access(target)
            binary_operator = {"+=": "+", "-=": "-", "*=": "*", "/=": "/"}.get(operator)
            if binary_operator is None or not self.shape(logical):
                raise DirectXHalfStorageError(
                    f"Unsupported half storage assignment {operator}",
                    reason="assignment-operator-unsupported",
                    source_type=logical,
                )
            value_type = g.expression_result_type(value)
            contract = g.hlsl_native_16_bit_arithmetic_contract(
                node, binary_operator, logical, value_type
            )
            if contract is None:
                raise DirectXHalfStorageError(
                    "Unresolved half storage arithmetic operands",
                    reason="arithmetic-type-unresolved",
                    source_type=logical,
                )
            if self.has_side_effects(target) or (
                self.has_side_effects(value)
                and not g.hlsl_minimum_precision_compound_target_is_stable(target)
            ):
                raise DirectXHalfStorageError(
                    "Half compound storage updates require a stable index and pointer",
                    reason="side-effecting-assignment-target",
                    source_type=logical,
                    source_location=getattr(node, "source_location", None),
                )
            left = g.hlsl_native_16_bit_arithmetic_operand(
                self.convert(logical, raw),
                contract["left"],
                contract["left_operation_base"],
            )
            right = g.hlsl_native_16_bit_arithmetic_operand(
                g.generate_expression_with_expected(value, None),
                contract["right"],
                contract["right_operation_base"],
            )
            operation = f"({left} {binary_operator} {right})"
            rhs = (
                g.hlsl_contextual_floating_narrowing_expression(
                    operation,
                    logical,
                    contract["operation_type"],
                    source_location=getattr(node, "source_location", None),
                )
                or f"{g.map_type(logical)}({operation})"
            )
        store = f"{raw} = {self.convert(logical, rhs, encode=True)}"
        return store if statement_context else self.convert(logical, f"({store})")

    def has_side_effects(self, expression):
        return self.generator.hlsl_expression_has_observable_side_effects(
            expression,
            allow_bfloat_constructors=True,
            allow_numeric_constructors=True,
            allow_buffer_loads=True,
        )

    def register_resource(self, name, logical_resource, *, array=False):
        g = self.generator
        logical = g.hlsl_typed_buffer_element_type(
            logical_resource, self.resource_types
        )
        if (
            not array
            and logical is not None
            and self.lowered(logical)
            and self.homogeneous(logical)
        ):
            self.resources[name] = dict(BINARY16_STORAGE)

    def header(self):
        if not self.resources:
            return ""
        try:
            return resource_storage_header(self.resources)
        except ValueError as exc:
            raise DirectXHalfStorageError(
                f"DirectX cannot record the binary16 storage of {len(self.resources)} "
                f"buffers in one artifact: {exc}",
                reason="resource-storage-contract-limit",
            ) from exc

    def declarations(self):
        g = self.generator
        lines = []

        def assignment(logical, lhs, rhs, encode, indent=1):
            mapped = g.map_type(logical)
            base, suffix = split_array_type_suffix(str(g.type_name_string(logical)))
            if self.bfloat_lanes(base) is not None:
                mapped = f"{base}{suffix}"
            match = re.fullmatch(r"([^\[]+)\[([^\]]+)\](.*)", mapped)
            if match:
                index = f"element{indent}"
                lines.append(
                    "    " * indent
                    + f"for (uint {index} = 0; {index} < {match.group(2)}; ++{index}) {{"
                )
                assignment(
                    match.group(1) + match.group(3),
                    f"{lhs}[{index}]",
                    f"{rhs}[{index}]",
                    encode,
                    indent + 1,
                )
                lines.append("    " * indent + "}")
            else:
                lines.append(
                    "    " * indent
                    + f"{lhs} = {self.convert(logical, rhs, encode=encode)};"
                )

        def declared(type_text, name):
            base, *suffix = str(type_text).split("[", 1)
            return f"{base} {name}{'[' + suffix[0] if suffix else ''}"

        for logical, record in list(self.structures.items()):
            physical = record["physical"]
            lines.append(f"struct {physical} {{")
            for name, _, field_type, orientation in record["fields"]:
                lines.append(f"    {orientation}{declared(field_type, name)};")
            lines.append("};")
            for encode in (False, True):
                source, target = (logical, physical) if encode else (physical, logical)
                lines.extend(
                    [
                        f"{target} {record['encode' if encode else 'decode']}({source} value) {{",
                        f"    {target} result;",
                    ]
                )
                for name, field_logical, _, _ in record["fields"]:
                    assignment(field_logical, f"result.{name}", f"value.{name}", encode)
                lines.extend(["    return result;", "}"])
        for (logical, encode), name in self.arrays.items():
            source, target = g.map_type(logical), self.physical_type(logical)
            if not encode:
                source, target = target, source
            box = f"{name}_result"
            lines += [
                f"struct {box} {{",
                f"    {declared(target, 'elements')};",
                "};",
                f"{box} {name}({declared(source, 'value')}) {{",
                f"    {box} result;",
            ]
            assignment(logical, "result.elements", "value", encode)
            lines += ["    return result;", "}"]
        for (logical, operator, postfix), name in self.updates.items():
            if self.bfloat_lanes(logical) is not None:
                continue
            old = self.convert(logical, "storage")
            lines.extend(
                [
                    f"{logical} {name}(inout {self.physical_type(logical)} storage) {{",
                    f"    {logical} previous = {old};",
                    f"    {logical} next = {logical}(previous {operator[0]} {logical}(1));",
                    f"    storage = {self.convert(logical, 'next', encode=True)};",
                    f"    return {'previous' if postfix else 'next'};",
                    "}",
                ]
            )
        return "\n".join(lines) + "\n" if lines else ""

    def bfloat_updates(self):
        """The increments of bfloat16 storage, which follow the conversion helpers they call."""
        g = self.generator
        lines = []
        for (logical, operator, postfix), name in self.updates.items():
            lanes = self.bfloat_lanes(logical)
            if lanes is None:
                continue
            storage, value = self.physical_type(logical), g.map_type(logical)
            following = g.hlsl_bfloat16_encode(
                f"{g.hlsl_bfloat16_decode('previous', lanes)} {operator[0]} 1.0", lanes
            )
            lines += [
                f"{value} {name}(inout {storage} storage) {{",
                f"    {value} previous = {self.convert(logical, 'storage')};",
                f"    {value} next = {following};",
                f"    storage = {self.convert(logical, 'next', encode=True)};",
                f"    return {'previous' if postfix else 'next'};",
                "}",
            ]
        return "\n".join(lines) + "\n" if lines else ""

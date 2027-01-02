"""Rust tuples as CrossGL structures.

CrossGL has no tuple type, so ``(f32, u32)`` is imported as a structure that the program declares once::

    struct Tuple_float_uint {
        float field0;
        uint field1;
    };

``(x, 2)`` is ``Tuple_float_uint(x, 2)``, ``t.1`` is ``t.field1``, and ``let (a, b) = f();`` reads the fields of the
result. A tuple expression takes the types its context names, such as a declaration, a parameter or a return type,
and the types of its elements elsewhere (The Rust Reference, "Tuple types" and "Tuple expressions").

An element whose type has no CrossGL counterpart, such as ``&str``, keeps the whole tuple in the ``Tuple<...>`` form,
which the targets refuse.
"""

from __future__ import annotations

import re

from .RustAst import (
    ArrayNode,
    BinaryOpNode,
    BlockNode,
    ConstNode,
    FunctionCallNode,
    IfNode,
    LabeledBlockNode,
    LetNode,
    MatchNode,
    ReferenceNode,
    ReturnNode,
    StaticNode,
    StructInitializationNode,
    TernaryOpNode,
    TupleNode,
    UnaryOpNode,
    UnsafeBlockNode,
)
from .tuple_names import tuple_struct_name
from .value_types import walk_nodes

__all__ = ["RustTupleMixin"]

_ELEMENT = re.compile(
    r"(?:float|double|half|int|uint|bool|u?int(?:8|16|64)_t|[biud]?vec[234]|d?mat[234](?:x[234])?)"
)


class RustTupleMixin:
    """Members of ``RustToCrossGLConverter`` for tuple types, tuple expressions and their elements."""

    def reset_tuples(self):
        self.tuple_structs = {}
        # Structures the importer declares, ``(name, members)`` with Rust types, in the order of their first use.
        self.unwritten_structs = []

    # Types ------------------------------------------------------------------------------------------------------

    def tuple_struct(self, rust_type):
        """The structure for the Rust tuple type ``rust_type``, declared on first use, or ``None``."""
        elements = self.split_tuple_type(rust_type)
        if not elements:
            return None
        mapped = [self.map_type(element) for element in elements]
        if not all(self.is_tuple_element_type(element) for element in mapped):
            return None
        name = tuple_struct_name(mapped)
        if name not in self.tuple_structs:
            self.tuple_structs[name] = elements
            self.unwritten_structs.append(
                (
                    name,
                    {
                        self.tuple_field_member_name(index): element
                        for index, element in enumerate(mapped)
                    },
                )
            )
        return name

    def is_tuple_element_type(self, mapped):
        """Whether the CrossGL type ``mapped`` is one a structure member can have here."""
        array = self.split_array_type(mapped)
        if array is not None:
            return re.fullmatch(
                r"(?:\[\w+\])+", array[1]
            ) is not None and self.is_tuple_element_type(array[0])
        return (
            _ELEMENT.fullmatch(mapped) is not None
            or mapped in self.tuple_structs
            or mapped in self.unit_enums
            or (
                mapped in self.struct_member_types
                and not self.struct_generics.get(mapped)
            )
        )

    def tuple_type_elements(self, type_name):
        """The element types of the Rust tuple type or tuple structure ``type_name``, or ``None``."""
        if not isinstance(type_name, str):
            return None
        type_name = self.normalize_receiver_type(type_name)
        if type_name in self.tuple_structs:
            return self.tuple_structs[type_name]
        elements = self.split_tuple_type(type_name)
        if elements is None:
            target = self.resolve_type_alias_target(type_name)
            elements = self.split_tuple_type(target) if target else None
        if not elements or self.tuple_struct(f"({', '.join(elements)},)") is None:
            return None
        return elements

    def generate_value_structs(self):
        """The declarations of the structures for tuples and variants that are not written yet."""
        code = ""
        while self.unwritten_structs:
            name, members = self.unwritten_structs.pop(0)
            body = "".join(
                f"        {self.format_typed_declarator(rust_type, member)};\n"
                for member, rust_type in members.items()
            )
            code += f"    struct {name} {{\n{body}    }}\n\n"
        return code

    # Values -----------------------------------------------------------------------------------------------------

    def infer_tuple_type(self, node):
        """The Rust type of the tuple expression ``node``, or ``None`` when an element's type is unknown."""
        known = getattr(node, "value_type", None)
        if known is not None:
            return known
        elements = [self.infer_value_type(element) for element in node.elements]
        if not elements or not all(elements):
            return None
        return f"({', '.join(elements)},)"

    def format_tuple(self, node):
        """The structure constructor for the tuple expression ``node``, or ``None``."""
        elements = self.tuple_type_elements(self.infer_tuple_type(node))
        if elements is None or len(elements) != len(node.elements):
            return None
        for element, element_type in zip(node.elements, elements):
            self.expect_type(element, element_type)
        name = self.tuple_struct(f"({', '.join(elements)},)")
        values = ", ".join(self.generate_expression(value) for value in node.elements)
        return f"{name}({values})"

    def generate_tuple_comparison(self, node):
        """``pair == (a, b)``, member by member; None for any other operation."""
        if node.op not in {"==", "!="} or not (
            isinstance(node.left, TupleNode) or isinstance(node.right, TupleNode)
        ):
            return None
        sides = []
        for side in (node.left, node.right):
            if isinstance(side, TupleNode):
                sides.append(list(side.elements))
                continue
            elements = self.tuple_type_elements(self.infer_value_type(side))
            if elements is None or self.expression_has_side_effects(side):
                return None
            value = self.generate_expression(side)
            sides.append(
                [
                    f"{value}.{self.tuple_field_member_name(index)}"
                    for index in range(len(elements))
                ]
            )
        left, right = sides
        if not left or len(left) != len(right):
            return None
        members = [
            self.generate_expression(BinaryOpNode(first, node.op, second))
            for first, second in zip(left, right)
        ]
        return f"({(' && ' if node.op == '==' else ' || ').join(members)})"

    def generate_tuple_assignment(self, stmt, indent, loop_contexts=None):
        """``(a, b) = (b, a);``: the whole right side is evaluated before a target is assigned."""
        code = ""
        if isinstance(stmt.right, TupleNode) and len(stmt.right.elements) == len(
            stmt.left.elements
        ):
            values = []
            for target, element in zip(stmt.left.elements, stmt.right.elements):
                target_type = self.infer_value_type(target) or self.infer_value_type(
                    element
                )
                self.expect_type(element, target_type)
                name = self.next_match_tuple_name()
                declarator = self.result_declarator(target_type, name)
                code += f"{'    ' * indent}{declarator};\n"
                code += self.generate_expression_result(
                    element, indent, name, loop_contexts
                )
                values.append((name, target_type))
        else:
            value_type = self.infer_value_type(stmt.right)
            elements = self.tuple_type_elements(value_type)
            if elements is None or len(elements) != len(stmt.left.elements):
                return "    " * indent + self.refuse_import(
                    "a destructuring assignment of a value whose type the importer cannot tell",
                    placeholder=";\n",
                )
            name = self.next_match_tuple_name()
            code += f"{'    ' * indent}{self.result_declarator(value_type, name)};\n"
            code += self.generate_expression_result(
                stmt.right, indent, name, loop_contexts
            )
            values = [
                (f"{name}.{self.tuple_field_member_name(index)}", element)
                for index, element in enumerate(elements)
            ]
        for target, (value, value_type) in zip(stmt.left.elements, values):
            code += self._assign_tuple_element(target, value, value_type, indent)
        return code

    def _assign_tuple_element(self, target, value, value_type, indent):
        if self.is_discard_pattern(target):
            return ""
        if isinstance(target, TupleNode):
            return "".join(
                self._assign_tuple_element(
                    element,
                    f"{value}.{self.tuple_field_member_name(index)}",
                    element_type,
                    indent,
                )
                for index, (element, element_type) in enumerate(
                    zip(target.elements, self.tuple_type_elements(value_type) or [])
                )
            )
        return f"{'    ' * indent}{self.generate_expression(target)} = {value};\n"

    def expect_type(self, value, type_name):
        """Give the tuples and literals that ``value`` consists of the types of ``type_name``, its context's type."""
        self.note_expected_type(value, type_name)
        self.note_byte_load_type(value, type_name)
        if not isinstance(type_name, str) or self.expect_variant_type(value, type_name):
            return
        if isinstance(value, FunctionCallNode):
            self.note_default_type(value, type_name)
        elif isinstance(value, TupleNode):
            elements = self.tuple_type_elements(type_name)
            if elements is not None and len(elements) == len(value.elements):
                value.value_type = f"({', '.join(elements)},)"
                for element, element_type in zip(value.elements, elements):
                    self.expect_type(element, element_type)
        elif isinstance(value, ArrayNode):
            array = self.split_array_type(self.normalize_receiver_type(type_name))
            if array is not None:
                base, suffix = array
                for element in value.elements:
                    self.expect_type(element, base + re.sub(r"^\[[^\]]*\]", "", suffix))
        elif isinstance(value, ReferenceNode):
            self.expect_type(value.expression, type_name)
        elif isinstance(value, IfNode):
            self.expect_type(value.if_body, type_name)
            self.expect_type(value.else_body, type_name)
        elif isinstance(value, TernaryOpNode):
            self.expect_type(value.true_expr, type_name)
            self.expect_type(value.false_expr, type_name)
        elif isinstance(value, MatchNode):
            for arm in value.arms:
                self.expect_type(arm.body, type_name)
        elif isinstance(value, list):
            if value:
                self.expect_type(value[-1], type_name)
        elif isinstance(value, BlockNode):
            expression = self.get_block_expression(value)
            self.expect_type(
                value.statements if expression is None else expression, type_name
            )
        elif isinstance(value, LabeledBlockNode):
            self.expect_type(value.body, type_name)
        elif isinstance(value, UnsafeBlockNode):
            self.expect_type(value.block, type_name)
        elif isinstance(value, (BinaryOpNode, UnaryOpNode)):
            self.expect_literal_width(value, type_name)

    def expect_body_types(self, body, return_type):
        """Give the tuples of a function body the types its declarations, calls and returns name."""
        self.expect_type(body, return_type)
        self.referenced_bindings = self.collect_referenced_bindings(body)
        for node, _inside_loop in walk_nodes(body):
            self.expect_node_types(node, return_type)

    def expect_node_types(self, node, return_type):
        """Give the values inside ``node`` the types its declaration, call or return names."""
        if isinstance(node, ReturnNode):
            self.expect_type(node.value, return_type)
        elif isinstance(node, (LetNode, ConstNode, StaticNode)):
            self.expect_type(node.value, node.vtype)
        elif isinstance(node, FunctionCallNode):
            signature = self.lookup_user_function_signature(node.name)
            if signature is not None and not signature["generic_names"]:
                for (_name, parameter_type), argument in zip(
                    signature["params"], node.args
                ):
                    self.expect_type(argument, parameter_type)
        elif isinstance(node, StructInitializationNode):
            struct_name = node.struct_name
            if struct_name == "Self" and self.current_impl_type:
                struct_name = self.normalize_receiver_type(
                    "Self", self.current_impl_type
                )
            for field_name, field_value in node.fields:
                self.expect_type(
                    field_value,
                    self.lookup_struct_member_type(struct_name, field_name),
                )

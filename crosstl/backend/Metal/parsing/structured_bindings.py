"""Structured bindings in the Metal parser: ``auto [a, b] = f();``, also in headers and in range-based loops."""

from __future__ import annotations

import copy

from ..MetalAst import (
    ArrayAccessNode,
    AssignmentNode,
    FunctionCallNode,
    MemberAccessNode,
    RangeForNode,
    VariableNode,
)
from ..structured_bindings import BindingPartNode, MetalStructuredBindingError

_REFERENCES = {"BITWISE_AND": "&", "AND": "&"}


def _place_indices(node):
    """The subscripts of a named object in evaluation order, or None for another expression."""
    indices = []
    while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
        if isinstance(node, MemberAccessNode):
            node = node.object
        else:
            indices.append(node)
            node = node.array
    return reversed(indices) if isinstance(node, (str, VariableNode)) else None


class MetalStructuredBindingMixin:
    """Structured binding members of ``MetalParser``."""

    def is_structured_binding(self):
        """Whether ``auto [`` with its qualifiers starts here."""
        index = self.skip_leading_attribute_tokens_at(self.pos)
        while index < len(self.tokens) and self.is_qualifier_token_at(index):
            index += 1
        if index + 2 >= len(self.tokens) or self.tokens[index][1] != "auto":
            return False
        if self.tokens[index + 1][0] in _REFERENCES:
            index += 1
        return [token[0] for token in self.tokens[index + 1 : index + 3]] == [
            "LBRACKET",
            "IDENTIFIER",
        ]

    def parse_structured_binding_names(self):
        """``(qualifiers, reference, names)`` of ``const thread auto &[a, b]``."""
        self.parse_attributes()
        qualifiers = []
        while self.is_qualifier_token_at(self.pos):
            qualifiers.append(self.current_token[1])
            self.eat(self.current_token[0])
        self.eat(self.current_token[0])
        reference = _REFERENCES.get(self.current_token[0], "")
        if reference:
            self.eat(self.current_token[0])
        self.eat("LBRACKET")
        names = [self.current_token[1]]
        self.eat("IDENTIFIER")
        while self.current_token[0] == "COMMA":
            self.eat("COMMA")
            names.append(self.current_token[1])
            self.eat("IDENTIFIER")
        self.eat("RBRACKET")
        return qualifiers, reference, names

    def parse_structured_binding(self):
        """The declarations that ``auto [a, b] = value`` stands for, without its semicolon."""
        qualifiers, reference, names = self.parse_structured_binding_names()
        if self.current_token[0] == "EQUALS":
            self.eat("EQUALS")
            value = self.parse_expression()
        else:
            opening = self.current_token[0]
            self.eat("LBRACE" if opening == "LBRACE" else "LPAREN")
            value = self.parse_expression()
            self.eat("RBRACE" if opening == "LBRACE" else "RPAREN")
        declarations = []
        indices = _place_indices(value)
        if indices is None:
            source = self.structured_binding_object_name()
            declared = VariableNode("auto", source)
            if reference:
                if not isinstance(value, FunctionCallNode):
                    raise MetalStructuredBindingError(
                        "Metal structured reference needs a named object or a call returning a value"
                    )
                declared.structured_binding_temporary = True
            declarations.append(AssignmentNode(declared, value))
            value, reference = VariableNode("", source), ""
        else:
            # Bind to the chosen element, even if evaluating the subscript has
            # effects or the index later changes. Copying it would lose writes.
            for access in indices:
                if isinstance(access.index, str) and access.index.isdigit():
                    continue
                index = self.structured_binding_object_name()
                declarations.append(
                    AssignmentNode(VariableNode("auto", index), access.index)
                )
                access.index = VariableNode("", index)
        return declarations + self.structured_binding_parts(
            names, value, qualifiers, reference
        )

    def structured_binding_parts(self, names, value, qualifiers, reference):
        """One declaration for each of the ``names`` of the parts of ``value``."""
        declarations = []
        for index, name in enumerate(names):
            declared = VariableNode(
                f"auto{reference}", name, qualifiers=list(qualifiers), array_sizes=[]
            )
            if {"const", "constexpr"} & set(qualifiers):
                declared.is_const = True
            self.register_local_variable_name(name)
            declarations.append(
                AssignmentNode(
                    declared, BindingPartNode(copy.deepcopy(value), index, len(names))
                )
            )
        return declarations

    def structured_binding_object_name(self):
        """A name that the source does not use, for the object of a binding."""
        used = {token[1] for token in self.tokens if token[0] == "IDENTIFIER"}
        number = getattr(self, "structured_binding_count", 0)
        name = f"bound_{number}"
        while name in used:
            number += 1
            name = f"bound_{number}"
        self.structured_binding_count = number + 1
        return name

    def parse_structured_binding_loop(self):
        """``for (auto [a, b] : pairs) body`` after its opening parenthesis."""
        qualifiers, reference, names = self.parse_structured_binding_names()
        self.eat("COLON")
        iterable = self.parse_expression(allow_comma=True)
        self.eat("RPAREN")
        element = self.structured_binding_object_name()
        parts = self.structured_binding_parts(
            names, VariableNode("", element), qualifiers, reference
        )
        body = self.parse_statement_body()
        return RangeForNode(
            f"auto{reference}",
            element,
            iterable,
            [*parts, *body],
            qualifiers=qualifiers,
        )

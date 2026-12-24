"""Import of HLSL casts to array and struct types.

HLSL converts the operand of ``(float[3])v`` element by element. A scalar goes into every element, however deeply the
type nests, so ``(float[2][2])x`` holds ``x`` four times and ``(S)x`` stores ``x`` in every member of ``S``. A vector
or a one-dimensional array of scalars gives its leading components to the elements in order. CrossGL has the
constructor ``float[3](a, b, c)``, which takes one argument for each element and leaves the others zero, so the
importer writes every element.

Each element repeats the operand, so an operand with side effects is refused, as is an array cast of a value whose
elements the importer cannot tell. ``(T)0`` keeps the zero value that the plain constructor already gives, except for
an instance of a struct template.
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    InitializerListNode,
    MemberAccessNode,
    VariableNode,
)
from .struct_templates import struct_template_parameters

__all__ = ["HLSLAggregateCastMixin"]

_ARRAY_TYPE = re.compile(r"([^\[\]]+?)\s*((?:\[[^\[\]]*\]\s*)+)")
_MAXIMUM_ELEMENTS = 4096
_MAXIMUM_DEPTH = 16


def _is_zero(value):
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0
    )


def _with_bindings(expression, bindings):
    """``expression`` with the template parameters in ``bindings`` replaced by their arguments."""
    if not bindings:
        return expression
    names = "|".join(map(re.escape, bindings))
    text = str(getattr(expression, "name", expression))
    return re.sub(rf"\b(?:{names})\b", lambda match: str(bindings[match.group()]), text)


class HLSLAggregateCastMixin:
    """Array and struct cast members of ``HLSLToCrossGLConverter``."""

    def aggregate_cast_expression(self, node, is_main):
        """The CrossGL value of the cast ``node``, or ``None`` when the plain constructor already says it."""
        target = str(node.target_type or "").strip()
        value = node.expression
        if isinstance(value, InitializerListNode) or (
            _is_zero(value) and not self._holds_struct_template(target)
        ):
            return None
        array = _ARRAY_TYPE.fullmatch(target)
        if array is None:
            return self._struct_cast(target, value, is_main)
        return self._array_cast(target, array[1], array[2], value, is_main)

    def _holds_struct_template(self, type_name, depth=0):
        """Whether ``type_name`` is ``R<float>`` of a struct template, or a struct with such a member.

        Targets have no zero constructor for those, so ``(R<float>)0`` writes every member.
        """
        struct = getattr(self, "structs_by_name", {}).get(self.raw_type_base(type_name))
        if struct is None or depth > _MAXIMUM_DEPTH:
            return False
        return "<" in type_name or any(
            self._holds_struct_template(str(member.vtype), depth + 1)
            for member in getattr(struct, "members", None) or []
            if isinstance(member, VariableNode)
        )

    def _template_bindings(self, struct, type_name):
        """The arguments of the struct template instance ``type_name`` by parameter name; ``None`` when they don't fit."""
        parameters = struct_template_parameters(struct)
        if parameters is None:
            return {}
        arguments = self.split_generic_arguments(
            type_name[type_name.index("<") + 1 : -1]
        )
        if not parameters or len(arguments) != len(parameters):
            return None
        return {
            parameter.name: argument
            for parameter, argument in zip(parameters, arguments)
        }

    def _struct_cast(self, target, value, is_main):
        if self.raw_type_base(target) not in getattr(self, "structs_by_name", {}):
            return None
        if self._array_rank(value) != 0 or self.hlsl_value_kind(value) != "scalar":
            return self._same_struct(target, value, is_main)
        rendered = self.generate_expression(value, is_main)
        splat = self._splat(target, (), value, rendered)
        if splat is None:
            return self.refuse_import(
                f"HLSL cast of a scalar to '{target}', whose members the importer cannot fill",
                f"{self.map_type(target)}({rendered})",
            )
        return self._repeating(splat, target, value)

    def _same_struct(self, target, value, is_main):
        """``value`` itself when it already has the struct type ``target``, otherwise ``None``."""
        try:
            source = self.expression_value_raw_type(value)
        except ValueError:
            return None
        if self._array_rank(value) != 0 or str(source or "").strip() != target:
            return None
        rendered = self.generate_expression(value, is_main)
        plain = (str, VariableNode, MemberAccessNode, ArrayAccessNode)
        return rendered if isinstance(value, plain) else f"({rendered})"

    def _array_cast(self, target, element_type, suffixes, value, is_main):
        rendered = self.generate_expression(value, is_main)
        sizes = [
            self.evaluate_integer_constant_expression_text(size)
            for size in re.findall(r"\[([^\]]*)\]", suffixes)
        ]
        converted = None
        if all(size is not None and size > 0 for size in sizes):
            if self._array_rank(value) == 0 and self.hlsl_value_kind(value) == "scalar":
                converted = self._splat(element_type, sizes, value, rendered)
            elif len(sizes) == 1:
                converted = self._leading_elements(
                    element_type, sizes[0], value, rendered
                )
        if converted is None:
            return self.refuse_import(
                f"HLSL cast to '{target}' of a value whose elements the importer cannot determine",
                f"{self.map_type(target)}({rendered})",
            )
        return self._repeating(converted, target, value)

    def _repeating(self, converted, target, value):
        """``converted``, which names the operand ``value`` several times, or a refusal when that changes results."""
        if self.matrix_operand_is_pure(value):
            return converted
        return self.refuse_import(
            f"HLSL cast to '{target}' of an expression with side effects", converted
        )

    def _array_rank(self, value):
        """How many array dimensions ``value`` still has, or ``None`` when the importer cannot tell."""
        indexes = 0
        base = value
        while isinstance(base, ArrayAccessNode):
            indexes += 1
            base = base.array
        if not isinstance(base, (str, VariableNode, MemberAccessNode)):
            return 0
        rank = self.expression_resource_array_dims(base)
        return None if rank is None else max(rank - indexes, 0)

    def _element_text(self, target, value, rendered):
        """The scalar ``rendered`` as the type ``target``: a conversion only where the types differ."""
        try:
            source = self.resolve_integer_alias(self.expression_value_raw_type(value))
        except ValueError:
            source = None
        if source == self.resolve_integer_alias(target):
            return rendered
        return f"{self.map_type(target)}({rendered})"

    def _splat(self, type_name, sizes, value, rendered, depth=0):
        """The scalar ``value`` in every element of ``type_name`` with the array ``sizes``."""
        if depth > _MAXIMUM_DEPTH:
            return None
        if sizes:
            element = self._splat(type_name, sizes[1:], value, rendered, depth + 1)
            if element is None or len(element) * sizes[0] > _MAXIMUM_ELEMENTS * 16:
                return None
            suffix = "".join(f"[{size}]" for size in sizes)
            elements = ", ".join([element] * sizes[0])
            return f"{self.map_type(type_name)}{suffix}({elements})"

        type_name = str(type_name or "").strip()
        struct = getattr(self, "structs_by_name", {}).get(self.raw_type_base(type_name))
        if struct is not None:
            bindings = self._template_bindings(struct, type_name)
            if bindings is None:
                return None
            members = []
            for member in getattr(struct, "members", None) or []:
                if not isinstance(member, VariableNode):
                    return None
                member_sizes = [
                    self.evaluate_integer_constant_expression_text(
                        _with_bindings(size, bindings)
                    )
                    for size in getattr(member, "array_sizes", None) or []
                ]
                if any(size is None or size <= 0 for size in member_sizes):
                    return None
                member_type = _with_bindings(member.vtype, bindings)
                text = self._splat(
                    member_type, member_sizes, value, rendered, depth + 1
                )
                if text is None:
                    return None
                members.append(text)
            if not members:
                return None
            name = (
                self.map_type(type_name)
                if "<" in type_name
                else self.render_type_identifier(self.raw_type_base(type_name))
            )
            return f"{name}({', '.join(members)})"

        shape = self.hlsl_matrix_shape(type_name)
        if shape is not None:
            return self.matrix_conversion_expression(shape, value, False)
        if self.vector_element_raw_type(type_name):
            return f"{self.map_type(type_name)}({rendered})"
        if self.hlsl_type_is_scalar(type_name):
            return self._element_text(type_name, value, rendered)
        return None

    def _leading_elements(self, type_name, size, value, rendered):
        """The first ``size`` components of a vector or of a scalar array as elements of ``type_name``."""
        if not self.hlsl_type_is_scalar(type_name):
            return None
        try:
            source = self.resolve_integer_alias(self.expression_value_raw_type(value))
        except ValueError:
            return None
        rank = self._array_rank(value)
        component = self.vector_element_raw_type(source) if source else None
        if rank == 0 and component is not None:
            if size > int(str(source)[-1]):
                return None
        elif rank == 1 and source and self.hlsl_type_is_scalar(source):
            component = source
        else:
            return None
        if not isinstance(
            value, (str, VariableNode, MemberAccessNode, ArrayAccessNode)
        ):
            rendered = f"({rendered})"
        elements = [f"{rendered}[{index}]" for index in range(size)]
        target = self.map_type(type_name)
        if self.resolve_integer_alias(type_name) != component:
            elements = [f"{target}({element})" for element in elements]
        return f"{target}[{size}]({', '.join(elements)})"

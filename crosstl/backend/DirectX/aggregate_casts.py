"""HLSL casts to and from arrays and structures, written out component by component.

HLSL converts between aggregates by their flattened components: ``(float[3])x`` fills every element with ``x``,
``(S)x`` every member of ``S`` with ``x`` converted to the member's type, ``(float[4])v`` spreads a ``float4`` and
``(float2x2)a`` reads a ``float[4]`` by rows. A source with more components than the target is truncated. CrossGL's
constructor with one argument initializes the first component only, so ``float[3](x)`` was ``{x, 0, 0}``. The importer
now writes each component (``float[3](x, x, x)``).

The operand is written once per component, so it must have no side effects; a call of the program's own functions is
refused.
"""

from __future__ import annotations

import re

from .DirectxAst import (
    ArrayAccessNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)
from .struct_templates import struct_template_parameters

__all__ = ["ArrayRank", "HLSLAggregateCastMixin"]

_NUMERIC = re.compile(
    r"(?P<scalar>min16float|min10float|min16uint|min16int|min12int|float16_t|uint16_t|int16_t|uint64_t|int64_t|"
    r"double|float|half|fixed|uint|int|bool|unknown)(?P<first>[1-4])?(?:x(?P<second>[1-4]))?"
)
_UNKNOWN = "unknown"
_ARRAY = re.compile(r"(?P<element>.*?)\s*(?P<sizes>(?:\[[^\[\]]*\]\s*)+)")
# An array this long would write its operand too many times; no shader spreads a scalar that far on purpose.
_MAX_COMPONENTS = 1024

_PURE_NODES = (
    ArrayAccessNode,
    BinaryOpNode,
    CastNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
    VectorConstructorNode,
)


class ArrayRank(int):
    """The number of array dimensions of a variable, which also knows their ``sizes``."""

    def __new__(cls, sizes):
        rank = super().__new__(cls, len(sizes or []))
        rank.sizes = tuple(sizes or [])
        return rank


class _Unwritten(Exception):
    """A type whose components are not known."""


class HLSLAggregateCastMixin:
    """Aggregate cast members of ``HLSLToCrossGLConverter``."""

    def aggregate_cast_expression(self, cast, is_main=False):
        """``cast`` written component by component when its type or its operand is an aggregate, else ``None``."""
        operand = cast.expression
        target = self._aggregate_type(cast.target_type)
        if type(operand) in (int, float) and operand == 0:
            if target[1] or not self._is_aggregate(target):
                return None  # the zero constructor of the type
            # No target has a zero constructor for an instance of a struct template.
            if (
                not self._holds_template(target[0])
                and self.zero_value_expression(cast.target_type) is not None
            ):
                return None
            return self._zero_structure(*target, is_main)
        source = self._aggregate_operand_type(operand)
        if not (self._is_aggregate(target) or self._is_aggregate(source)):
            return None
        if source is None:
            return self._refused_cast(cast, "the type of its operand is not known")
        if source == target:
            return self.generate_expression(operand, is_main)
        if not self._is_repeatable(operand):
            return self._refused_cast(
                cast, "its operand is evaluated once and has side effects"
            )
        try:
            components = list(self._components(operand, *source))
            needed = sum(1 for _ in self._components("", *target))
        except _Unwritten as error:
            return self._refused_cast(cast, str(error))
        if len(components) == 1:
            components *= needed
        if len(components) < needed:
            return self._refused_cast(cast, "its operand has fewer components")
        return self._aggregate_value(iter(components), *target, is_main)

    def _zero_structure(self, type_name, extents, is_main):
        """The zero value of a structure that holds an array, or ``None``."""
        try:
            for _component in self._components("", type_name, extents):
                pass
        except _Unwritten:
            return None
        if not extents and not self._holds_template(type_name):
            return f"{self.render_type_identifier(type_name)}()"
        return self._aggregate_value(None, type_name, extents, is_main)

    def _is_repeatable(self, expr):
        """Whether evaluating ``expr`` once per component is the same as evaluating it once."""
        if isinstance(expr, (list, tuple)):
            return all(map(self._is_repeatable, expr))
        if not hasattr(expr, "__dict__") or isinstance(expr, VariableNode):
            return True
        if isinstance(expr, FunctionCallNode):
            callee = expr.name
            if isinstance(callee, MemberAccessNode):
                # A resource's reads; a structure may declare a method of the same name.
                return (
                    re.match(r"Load|Sample|Gather", str(callee.member)) is not None
                    and not self._is_aggregate(
                        self._aggregate_operand_type(callee.object)
                    )
                    and self._is_repeatable([callee.object, expr.args])
                )
            if (
                not isinstance(expr.name, str)
                or expr.name in self.source_function_names
            ):
                return False
            name = self.normalize_hlsl_intrinsic_name(expr.name)
            return (
                name in self.HLSL_FOLDABLE_INTRINSICS
                or name in self.HLSL_COMPONENTWISE_INTRINSICS
                or name in self.HLSL_SCALAR_RESULT_INTRINSICS
                or _NUMERIC.fullmatch(self.canonical_composite_type(name)) is not None
            ) and self._is_repeatable(expr.args)
        if isinstance(expr, UnaryOpNode) and re.search(r"\+\+|--", str(expr.op)):
            return False
        return isinstance(expr, _PURE_NODES) and self._is_repeatable(
            list(vars(expr).values())
        )

    def _refused_cast(self, cast, reason):
        return self.refuse_import(
            f"HLSL cast to '{cast.target_type}' cannot be written component by component: {reason}",
            "0",
        )

    def _aggregate_type(self, type_name):
        """``(element type, array extents)`` of a type's spelling; an unknown extent is ``None``."""
        text = str(type_name or "").strip()
        match = _ARRAY.fullmatch(text)
        sizes = re.findall(r"\[([^\[\]]*)\]", match["sizes"]) if match else []
        element = match["element"].strip() if match else text
        extents = [self._extent(size) for size in sizes]
        seen = set()
        while element in self.source_type_aliases and element not in seen:
            seen.add(element)
            extents += map(self._extent, self.type_alias_array_sizes.get(element, ()))
            element = str(self.source_type_aliases[element]).strip()
        return self.canonical_composite_type(element), tuple(extents)

    def _aggregate_operand_type(self, operand):
        raw_type = self.expression_value_raw_type(operand)
        if raw_type is None:
            # The components convert to whatever type the target has.
            width = self.hlsl_component_width(operand)
            return None if width is None else (f"{_UNKNOWN}{width}", ())
        element, extents = self._aggregate_type(raw_type)
        rank = self.expression_resource_array_dims(operand)
        depth = 0
        while isinstance(operand, ArrayAccessNode):
            depth += 1
            operand = operand.array
        if isinstance(operand, (str, VariableNode, MemberAccessNode)) and depth < rank:
            sizes = getattr(rank, "sizes", (None,) * rank)[depth:]
            extents = tuple(map(self._extent, sizes)) + extents
        elif depth and extents:
            # The element of a variable whose type alias names an array.
            extents = extents[depth - rank :]
        return element, extents

    def _extent(self, size):
        """The value of an array extent, or ``None``."""
        for _ in range(16):
            if isinstance(size, int):
                return int(size)
            text = str(size).strip()
            if re.fullmatch(r"\d+[uU]?", text):
                return int(text.rstrip("uU"))
            size = self.hlsl_static_const_initializers.get(text)
            if size is None:
                return None
        return None

    def _is_aggregate(self, described):
        return described is not None and bool(
            described[1] or self.raw_type_base(described[0]) in self.structs_by_name
        )

    def _members(self, type_name):
        """The data members of a structure as ``(name, element type, extents)``."""
        struct = self.structs_by_name[self.raw_type_base(type_name)]
        bindings = self._template_arguments(struct, type_name)

        def bound(spelling):
            for name, argument in bindings.items():
                spelling = re.sub(rf"\b{name}\b", argument, spelling)
            return spelling

        for member in struct.members or []:
            if not isinstance(member, VariableNode):
                raise _Unwritten(f"'{type_name}' declares more than data members")
            if getattr(member, "bit_width", None) is not None:
                raise _Unwritten(f"'{type_name}' has bit-fields")
            element, inner = self._aggregate_type(bound(str(member.vtype)))
            sizes = [
                (
                    bound(str(getattr(size, "name", size)))
                    if bindings and not isinstance(size, int)
                    else size
                )
                for size in member.array_sizes or []
            ]
            extents = tuple(map(self._extent, sizes)) + inner
            yield member.name, element, extents

    def _template_arguments(self, struct, type_name):
        """The template arguments of the structure type ``type_name`` by parameter name."""
        parameters = struct_template_parameters(struct) or []
        spelled = type_name.partition("<")[2].rstrip()[:-1]
        arguments = self.split_generic_arguments(spelled) if spelled else []
        if len(arguments) != len(parameters):
            raise _Unwritten(f"'{type_name}' does not give every template argument")
        return {
            parameter.name: argument
            for parameter, argument in zip(parameters, arguments)
        }

    def _holds_template(self, type_name):
        """Whether a structure is an instance of a struct template or has one among its members."""
        if self.raw_type_base(type_name) not in self.structs_by_name:
            return False
        try:
            return "<" in type_name or any(
                self._holds_template(element)
                for _name, element, _extents in self._members(type_name)
            )
        except _Unwritten:
            return False

    def _components(self, value, type_name, extents):
        """The scalars of ``value`` in HLSL's order, each with its type."""
        if extents:
            if extents[0] is None or extents[0] > _MAX_COMPONENTS:
                raise _Unwritten("an array extent is not a small constant")
            for index in range(extents[0]):
                yield from self._components(
                    ArrayAccessNode(value, index), type_name, extents[1:]
                )
            return
        if self.raw_type_base(type_name) in self.structs_by_name:
            for name, element, inner in self._members(type_name):
                yield from self._components(
                    MemberAccessNode(value, name), element, inner
                )
            return
        match = _NUMERIC.fullmatch(type_name)
        if match is None:
            raise _Unwritten(f"'{type_name}' is not a numeric type")
        scalar, first, second = match["scalar"], match["first"], match["second"]
        if second is not None:
            for row in range(int(first)):
                for column in range(int(second)):
                    element = ArrayAccessNode(ArrayAccessNode(value, row), column)
                    yield element, scalar
        elif first is not None and first != "1":
            for index in range(int(first)):
                yield MemberAccessNode(value, "xyzw"[index]), scalar
        else:
            yield value, scalar

    def _converted_component(self, value, source, scalar):
        if source == scalar and type(value) not in (int, float):
            return value
        if type(value) is int and scalar == "int":
            return value
        if type(value) in (int, float) and value == 0:
            return "false" if scalar == "bool" else VectorConstructorNode(scalar, [0])
        return VectorConstructorNode(scalar, [value])

    def _aggregate_value(self, components, type_name, extents, is_main):
        """The CrossGL constructor of a type from the next ``components``, or of its zero value without any."""
        if extents and components is None and _NUMERIC.fullmatch(type_name):
            # The zero constructor, which stays right when a target gives the array another size.
            sizes = "".join(f"[{extent}]" for extent in extents)
            first = "0"
            if len(extents) > 1:
                first = self._aggregate_value(None, type_name, extents[1:], is_main)
            return f"{self.map_type(type_name)}{sizes}({first})"
        if extents:
            elements = [
                self._aggregate_value(components, type_name, extents[1:], is_main)
                for _ in range(extents[0])
            ]
            sizes = "".join(f"[{extent}]" for extent in extents)
            return f"{self.map_type(type_name)}{sizes}({', '.join(elements)})"
        if self.raw_type_base(type_name) in self.structs_by_name:
            members = [
                self._aggregate_value(components, element, inner, is_main)
                for _name, element, inner in self._members(type_name)
            ]
            name = (
                self.map_type(type_name)
                if "<" in type_name
                else self.render_type_identifier(type_name)
            )
            return f"{name}({', '.join(members)})"
        match = _NUMERIC.fullmatch(type_name)
        count = int(match["first"] or 1) * int(match["second"] or 1)
        sources = (
            [(0, None)] * count
            if components is None
            else [next(components) for _ in range(count)]
        )
        if (
            count > 1
            and match["second"] is None
            and all(value is sources[0][0] for value, _type in sources)
        ):
            # One scalar in every component; the constructor converts and repeats it.
            values = [sources[0][0]]
        else:
            values = [
                self._converted_component(value, source, match["scalar"])
                for value, source in sources
            ]
        if match["first"] is None and len(values) == 1:
            return self.generate_expression(values[0], is_main)
        return self.generate_expression(
            VectorConstructorNode(type_name, values), is_main
        )

"""Explicit CrossGL constructors for Rust defaults.

Each field of a struct with ``#[derive(Default)]`` receives its own default. glam matrices and
quaternions use the identity, while vectors and scalar primitives start at zero. Arrays repeat
their element default. A declaration or return type also specifies the target of
``Default::default()``. A hand-written ``impl Default`` supplies an associated function. Generic
structs and members without known defaults are left alone.
"""

from __future__ import annotations

import re

# The CrossGL zero literal of each scalar a Rust scalar primitive maps to.
_SCALAR_ZEROS = {
    "bool": "false",
    "half": "0.0",
    "float": "0.0",
    "double": "0.0",
    "int": "0",
    "uint": "0u",
    "int8_t": "0",
    "int16_t": "0",
    "int64_t": "0",
    "uint8_t": "0u",
    "uint16_t": "0u",
    "uint64_t": "0u",
}
# The scalar of each CrossGL vector or matrix family prefix.
_FAMILY_SCALARS = {
    "": "float",
    "d": "double",
    "h": "half",
    "i": "int",
    "u": "uint",
    "b": "bool",
}
_VECTOR_RE = re.compile(r"^(?P<family>[dhiub]?)vec(?P<count>[234])$")
_MATRIX_RE = re.compile(r"^(?P<family>[dh]?)mat(?P<cols>[234])(?:x(?P<rows>[234]))?$")
_ARRAY_RE = re.compile(r"^\[(?P<count>\d+)\]$")
# Deeper nesting than this is not a value type a kernel declares; such a call is left as written.
_MAX_DEPTH = 16
_DEFAULT_TRAITS = frozenset(
    {"Default", "core::default::Default", "std::default::Default"}
)
_DEFAULT_CALLS = frozenset(f"{path}::default" for path in _DEFAULT_TRAITS)
_ZERO_CALLS = frozenset({"core::mem::zeroed", "std::mem::zeroed"})
_CONTEXT_CALLS = _DEFAULT_CALLS | _ZERO_CALLS
_QUALIFIED_DEFAULT = re.compile(r"<(\w+) as ([\w:]+)>::default")


class RustDefaultValueMixin:
    """Resolve and write ``T::default()`` calls on structs, glam types and scalars."""

    def default_value_type(self, function_name, args):
        """The Rust type whose default ``function_name(args)`` produces, or ``None`` for any other call."""
        if args or not isinstance(function_name, str):
            return None
        function_name = self.normalize_associated_type_path(function_name)
        if "::" not in function_name:
            return None
        type_name, method_name = function_name.rsplit("::", 1)
        if method_name != "default" or not type_name or "<" in type_name:
            return None
        variant = self.variant_type(type_name)
        if variant is not None and variant.kind != "Option":
            return None
        if self._value_constructor(type_name, default=True) is None:
            return None
        return type_name

    def collect_default_types(self, ast):
        """Distinguish the trait from an inherent method also named ``default``."""
        self.derived_defaults = {
            item.name
            for item in getattr(ast, "structs", ())
            if any(
                attr.name == "derive" and "Default" in attr.args
                for attr in getattr(item, "attributes", ())
            )
        }
        self.local_default_trait = any(
            trait.name == "Default" for trait in getattr(ast, "traits", ())
        )

        self.default_impls = {}
        self.default_method_names = {}
        blocks = getattr(ast, "impl_blocks", ())
        defaults = [
            (block, method)
            for block in blocks
            if not block.is_negative
            for method in block.functions
            if method.name == "default"
        ]
        inherent = {block.struct_name for block, _ in defaults if not block.trait_name}
        used = None
        for block, method in defaults:
            if not self.is_default_trait(block.trait_name):
                continue
            owner = block.struct_name
            name = method.name
            if owner in inherent:
                # Both methods otherwise get the same CrossGL name and signature.
                if used is None:
                    used = {function.name for function in ast.functions}
                    used.update(
                        f"{self.impl_function_prefix(item.struct_name)}_{func.name}"
                        for item in blocks
                        for func in item.functions
                    )
                prefix = self.impl_function_prefix(owner)
                name = "trait_default"
                suffix = 2
                while f"{prefix}_{name}" in used:
                    name = f"trait_default_{suffix}"
                    suffix += 1
                used.add(f"{prefix}_{name}")
                self.default_method_names[id(method)] = name
            self.default_impls[owner] = name

    def is_default_trait(self, path):
        return path in _DEFAULT_TRAITS and not (
            path == "Default" and self.local_default_trait
        )

    def qualified_default_type(self, path):
        if isinstance(path, str) and path.startswith("<"):
            match = _QUALIFIED_DEFAULT.fullmatch(path)
            if match and self.is_default_trait(match[2]):
                return match[1]
        return None

    def note_default_type(self, call, type_name):
        """A declaration, parameter or return supplies the omitted type argument."""
        if call.args or not isinstance(call.name, str):
            return
        if call.name in _CONTEXT_CALLS:
            call.default_target = type_name

    def format_default_value_call(self, call, args):
        """An explicit or contextually typed default, after resolving user functions."""
        explicit = self.qualified_default_type(call.name)
        expected = explicit or getattr(call, "default_target", None)
        if not args and expected and (explicit or call.name in _CONTEXT_CALLS):
            if call.name == "Default::default" and (
                self.local_default_trait
                or "Default" in self.struct_member_types
                or "Default" in self.type_aliases
                or "Default" in self.imported_type_aliases
            ):
                return None
            value = self._value_constructor(
                expected, default=call.name not in _ZERO_CALLS, inferred=True
            )
            if value is not None:
                self.add_value_type(value, expected)
            return value
        type_name = self.default_value_type(call.name, args)
        if type_name is None:
            return None
        value = self._value_constructor(type_name, default=True)
        self.add_value_type(value, type_name)
        return value

    def crossgl_zero_value(self, type_name, depth=0):
        """Inactive variant fields are always zero, including matrices and quaternions."""
        return self._value_constructor(type_name, depth, default=False)

    def _value_constructor(self, type_name, depth=0, *, default, inferred=False):
        """A Rust default or an explicit zero, or ``None`` for an unknown type."""
        if not type_name or depth > _MAX_DEPTH:
            return None
        if inferred and type_name.lstrip().startswith(("&", "*")):
            return None
        type_name = self.normalize_receiver_type(type_name)
        resolved = self.resolve_struct_type(type_name)
        if resolved is not None:
            return self._struct_value(type_name, resolved, depth, default, inferred)
        alias = self.resolve_type_alias_target(type_name) if default else None
        if alias and alias != type_name:
            return self._value_constructor(
                alias, depth + 1, default=default, inferred=inferred
            )
        elements = self.tuple_type_elements(type_name)
        if elements is not None:
            values = [
                self._value_constructor(
                    item, depth + 1, default=default, inferred=inferred
                )
                for item in elements
            ]
            if None in values:
                return None
            return f"{self.map_type(type_name)}({', '.join(values)})"
        mapped = self.map_type(type_name)
        if mapped in self.unit_enums:
            return None if inferred else f"{mapped}(0)"
        array_parts = self.split_array_type(mapped)
        if array_parts is not None:
            if default or inferred:
                # Mapping Quat to vec4 loses the element's identity default.
                source = (
                    self.normalize_rust_array_generic_argument(type_name) or type_name
                )
                original = self.split_array_type(source)
                if original is not None:
                    array_parts = original[0], array_parts[1]
            return self._array_value(array_parts, depth, default, inferred)
        if default and (mapped in {"vec4", "dvec4"} or _MATRIX_RE.match(mapped or "")):
            identity = self.format_glam_library_constant(f"{type_name}::IDENTITY")
            if identity:
                return identity
        return self._value_zero(mapped)

    def _struct_value(self, type_name, resolved, depth, default, inferred):
        struct_name, substitutions = resolved
        members = self.struct_member_types.get(struct_name)
        if substitutions or not members:
            return None
        if inferred:
            if not default:
                return None
            if struct_name in self.default_impls:
                return self.format_associated_impl_function_call(
                    f"{struct_name}::{self.default_impls[struct_name]}", []
                )
            if struct_name not in self.derived_defaults:
                return None
        values = []
        for member_type in members.values():
            value = self._value_constructor(
                member_type, depth + 1, default=default, inferred=inferred
            )
            if value is None:
                return None
            values.append(value)
        return f"{self.map_type(type_name)}({', '.join(values)})"

    def _array_value(self, array_parts, depth, default, inferred):
        element_type, suffix = array_parts
        match = _ARRAY_RE.match(suffix.replace(" ", ""))
        if match is None:
            return None
        element = self._value_constructor(
            element_type, depth + 1, default=default, inferred=inferred
        )
        if element is None:
            return None
        return "{" + ", ".join([element] * int(match.group("count"))) + "}"

    @staticmethod
    def _value_zero(mapped):
        scalar = _SCALAR_ZEROS.get(mapped)
        if scalar is not None:
            return scalar
        vector = _VECTOR_RE.match(mapped or "")
        if vector is not None:
            zero = _SCALAR_ZEROS[_FAMILY_SCALARS[vector.group("family")]]
            return f"{mapped}({', '.join([zero] * int(vector.group('count')))})"
        matrix = _MATRIX_RE.match(mapped or "")
        if matrix is not None:
            zero = _SCALAR_ZEROS[_FAMILY_SCALARS[matrix.group("family")]]
            columns = int(matrix.group("cols"))
            rows = int(matrix.group("rows") or columns)
            return f"{mapped}({', '.join([zero] * (columns * rows))})"
        return None

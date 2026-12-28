"""Rust ``Option``, ``Result`` and enumerations with data as CrossGL structures.

CrossGL enumerations carry no data, so each of these types is imported as a structure the program declares once: a
tag, and the members of every variant::

    struct Option_float { bool is_some; float value; };
    struct Result_float_uint { bool is_ok; float value; uint error; };
    struct Shape { uint variant; vec3 Ball_0; float Ball_1; vec3 Plane_n; };

``Some(x)`` is ``Option_float(true, x)``. The members of the other variants are zero, so two equal values are equal
member by member. ``Some(t)`` as a pattern tests ``is_some`` and binds ``value``.

The type of ``None``, ``Ok(x)`` and ``Err(e)`` is the one the context names (see :meth:`expect_type`), and
``Some(x)`` alone has the type of ``x``. A value whose type stays unknown, or whose payload CrossGL has no type for,
is written as the call the program has, which the targets refuse.

Methods that take a closure are ``match`` expressions: ``o.map(|t| t * 2.0)`` is
``match o { Some(t) => Some(t * 2.0), None => None }``.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import NamedTuple

from .RustAst import (
    ArrayAccessNode,
    AssignmentNode,
    BlockNode,
    ClosureNode,
    DereferenceNode,
    FunctionCallNode,
    IfNode,
    LetPatternConditionNode,
    MatchArmNode,
    MatchBindingPatternNode,
    MatchNode,
    MatchOrPatternNode,
    MatchStructPatternNode,
    MemberAccessNode,
    NonePath,
    ReturnNode,
    StructInitializationNode,
    TryNode,
    TupleNode,
)
from .tuple_names import variant_struct_name
from .value_types import walk_nodes

__all__ = ["PLACE", "RustVariantMixin", "VariantType"]

# A variable, a member of one or an element of one.
PLACE = re.compile(r"[A-Za-z_]\w*(?:\.\w+|\[\w+\])*")

_CONSTRUCTORS = {"Some": "Option", "None": "Option", "Ok": "Result", "Err": "Result"}
_CLOSURE_METHODS = frozenset(
    """map map_or map_or_else map_err and_then or_else unwrap_or_else is_some_and is_none_or is_ok_and is_err_and
    filter ok_or_else""".split()
)
_VALUE_METHODS = {
    "is_some": 0,
    "is_none": 0,
    "is_ok": 0,
    "is_err": 0,
    "unwrap": 0,
    "unwrap_unchecked": 0,
    "expect": 1,
    "unwrap_err": 0,
    "expect_err": 1,
    "unwrap_or": 1,
    "unwrap_or_default": 0,
    "or": 1,
    "and": 1,
    "ok_or": 1,
    "ok": 0,
    "err": 0,
    "copied": 0,
    "cloned": 0,
    "clone": 0,
    "as_ref": 0,
}


class VariantType(NamedTuple):
    """The structure of an ``Option``, a ``Result`` or an enumeration with data."""

    name: str
    kind: str
    rust_type: str
    #: The arguments of ``Option<T>`` and ``Result<T, E>``.
    arguments: tuple
    #: Variant name to its test, a format string of the subject.
    tests: dict
    #: Variant name to its payload: field name to (member, Rust type). A tuple variant's fields are ``0``, ``1``, ..
    payloads: dict
    #: Every member after the tag: name to Rust type.
    members: dict


class RustVariantMixin:
    """Members of ``RustToCrossGLConverter`` for ``Option``, ``Result`` and enumerations with data."""

    def reset_variants(self, ast=None):
        self.variant_types = {}
        self.variant_helpers = {}
        self.referenced_bindings = frozenset()
        enums = getattr(ast, "enums", None) or []
        self.data_enums = {
            enum.name: enum
            for enum in enums
            if not getattr(enum, "generics", None)
            and any(variant.kind != "unit" for variant in enum.variants)
        }
        self.glob_variants = {}
        for use in getattr(ast, "use_statements", None) or []:
            path = str(getattr(use, "path", "")).split("::")
            if len(path) > 1 and path[-1] == "*" and path[-2] in self.data_enums:
                enum = self.data_enums[path[-2]]
                for variant in enum.variants:
                    self.glob_variants[variant.name] = enum.name

    # Types ------------------------------------------------------------------------------------------------------

    def variant_type(self, rust_type):
        """The :class:`VariantType` of ``rust_type``, declared on first use, or ``None``."""
        if not isinstance(rust_type, str) or not rust_type:
            return None
        known = self.variant_types.get(rust_type)
        if known is not None:
            return known
        name = self.normalize_receiver_type(rust_type)
        if self.current_impl_type:
            name = re.sub(r"\bSelf\b", self.current_impl_type, name)
        known = self.variant_types.get(name)
        if known is not None:
            return known
        generic = self.parse_generic_type(name)
        if generic is not None:
            base, arguments = generic
            base = base.rsplit("::", 1)[-1]
            if base in self.struct_member_types:
                return None
            if base == "Option" and len(arguments) == 1:
                return self._option_type(arguments)
            if base == "Result" and len(arguments) == 2:
                return self._result_type(arguments)
        elif name.rsplit("::", 1)[-1] in self.data_enums:
            return self._enum_type(self.data_enums[name.rsplit("::", 1)[-1]])
        elif re.fullmatch(r"\w+(?:::\w+)*", name):
            alias = self.resolve_type_alias_target(name)
            if isinstance(alias, str) and alias != name:
                return self.variant_type(alias)
        return None

    def _payload_type(self, rust_type):
        """``rust_type`` when a structure member can have it, ``""`` for the unit type, else ``None``."""
        rust_type = rust_type.strip()
        if rust_type == "()":
            return ""
        if re.match(r"&\s*(?:'\w+\s+)?mut\b", rust_type):
            return None
        mapped = self.map_type(rust_type)
        if (
            not self.is_tuple_element_type(mapped)
            or self.crossgl_zero_value(rust_type) is None
        ):
            return None
        return self.normalize_receiver_type(rust_type)

    def _option_type(self, arguments):
        payload = self._payload_type(arguments[0])
        if payload is None:
            return None
        members = {"value": payload} if payload else {}
        return self._register_variant_type(
            variant_struct_name("Option", self._mapped_payloads([payload])),
            "Option",
            f"Option<{arguments[0]}>",
            tuple(arguments),
            "bool",
            {"Some": "{0}.is_some", "None": "!{0}.is_some"},
            {"Some": {"0": ("value", payload)}, "None": {}},
            members,
        )

    def _result_type(self, arguments):
        value, error = (self._payload_type(argument) for argument in arguments)
        if value is None or error is None:
            return None
        members = {
            name: rust_type
            for name, rust_type in (("value", value), ("error", error))
            if rust_type
        }
        return self._register_variant_type(
            variant_struct_name("Result", self._mapped_payloads([value, error])),
            "Result",
            f"Result<{', '.join(arguments)}>",
            tuple(arguments),
            "bool",
            {"Ok": "{0}.is_ok", "Err": "!{0}.is_ok"},
            {"Ok": {"0": ("value", value)}, "Err": {"0": ("error", error)}},
            members,
        )

    def _mapped_payloads(self, payloads):
        return [self.map_type(payload) if payload else "unit" for payload in payloads]

    def _enum_type(self, enum):
        tests, payloads, members = {}, {}, {}
        for index, variant in enumerate(enum.variants):
            tests[variant.name] = f"({{0}}.variant == {index}u)"
            fields = {}
            for position, field in enumerate(variant.fields):
                if variant.kind == "struct":
                    field_name, rust_type = field.name, field.vtype
                else:
                    field_name = str(position)
                    rust_type = field["type"] if isinstance(field, dict) else field
                payload = self._payload_type(str(rust_type))
                if payload is None:
                    return None
                member = f"{variant.name}_{field_name}"
                fields[field_name] = (member, payload)
                if payload:
                    members[member] = payload
            payloads[variant.name] = fields
        return self._register_variant_type(
            enum.name, "enum", enum.name, (), "u32", tests, payloads, members
        )

    def _register_variant_type(
        self, name, kind, rust_type, arguments, tag, tests, payloads, members
    ):
        known = self.variant_types.get(name)
        if known is None:
            known = VariantType(
                name, kind, rust_type, arguments, tests, payloads, members
            )
            self.variant_types[name] = known
            tag_name = {"Option": "is_some", "Result": "is_ok"}.get(kind, "variant")
            # The members are looked up, zeroed and compared like those of the program's own structures.
            self.struct_member_types[name] = {tag_name: tag, **members}
            self.unwritten_structs.append((name, self.struct_member_types[name]))
        self.variant_types[rust_type] = known
        return known

    def is_variant_value_name(self, name):
        return isinstance(name, str) and name.rsplit("::", 1)[-1] in _CONSTRUCTORS

    # Constructors -----------------------------------------------------------------------------------------------

    def variant_path(self, path):
        """``(enumeration, variant)`` for a path that names one, with ``Option`` and ``Result`` for theirs."""
        if not isinstance(path, str) or not re.fullmatch(
            r"[A-Za-z_]\w*(?:::(?:<.*>|[A-Za-z_]\w*))*", path
        ):
            return None
        segments = [
            segment for segment in re.sub(r"::<.*>", "", path).split("::") if segment
        ]
        name = segments[-1]
        if name in _CONSTRUCTORS and (
            len(segments) == 1 or segments[-2] == _CONSTRUCTORS[name]
        ):
            return _CONSTRUCTORS[name], name
        if not self.data_enums:
            return None
        if len(segments) == 1:
            if name in self.glob_variants:
                return self.glob_variants[name], name
            segments = self.resolve_imported_module_path(path).split("::")
            if len(segments) == 1:
                return None
        owner, name = segments[-2:]
        if owner == "Self":
            owner = self.current_impl_type
        if owner not in self.data_enums:
            alias = self.resolve_type_alias_target(owner) if owner else None
            owner = alias if alias in self.data_enums else None
        if owner is None or name not in {
            variant.name for variant in self.data_enums[owner].variants
        }:
            return None
        return owner, name

    def variant_constructor(self, node):
        """``(owner, variant, fields)`` for a constructor expression, its fields by name, or ``None``."""
        if isinstance(node, str):
            path, fields = node, {}
        elif isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            path = node.name
            fields = {str(index): value for index, value in enumerate(node.args)}
        elif isinstance(node, StructInitializationNode):
            path, fields = node.struct_name, dict(node.fields)
        else:
            return None
        found = self.variant_path(path)
        if found is None or self.is_user_defined_function(path):
            return None
        return (*found, fields)

    def infer_variant_constructor_type(self, node):
        constructor = self.variant_constructor(node)
        if constructor is None:
            return None
        owner, variant, fields = constructor
        if owner not in {"Option", "Result"}:
            return owner
        known = getattr(node, "value_type", None)
        if known is not None:
            return known
        if variant == "Some" and "0" in fields:
            payload = self.infer_value_type(fields["0"])
            return f"Option<{payload}>" if payload else None
        return None

    def is_untyped_variant(self, node):
        """Whether ``node`` is ``None``, ``Ok(..)`` or ``Err(..)`` without a type from its context."""
        constructor = self.variant_constructor(node)
        return (
            constructor is not None
            and constructor[0] in {"Option", "Result"}
            and constructor[1] != "Some"
            and getattr(node, "value_type", None) is None
        )

    def format_variant_constructor(self, node, texts=None):
        """The CrossGL value of the constructor expression ``node``, or ``None``.

        ``texts`` are its operands in CrossGL, where statements before the expression compute them.
        """
        constructor = self.variant_constructor(node)
        if constructor is None:
            return None
        info = self.variant_type(self.infer_variant_constructor_type(node))
        if info is None:
            return None
        _owner, variant, fields = constructor
        payload = info.payloads.get(variant)
        if payload is None or set(fields) != set(payload):
            return None
        values = {}
        for field_name, value in fields.items():
            member, rust_type = payload[field_name]
            if not rust_type:
                continue
            self.expect_type(value, rust_type)
            values[member] = (
                self.generate_expression(value)
                if texts is None
                else texts[list(fields).index(field_name)]
            )
        return self.variant_value(info, variant, values)

    def variant_value(self, info, variant, values):
        """The value of ``variant`` whose members ``values`` gives, and zero for the others."""
        if info.kind == "enum":
            tag = f"{list(info.tests).index(variant)}u"
        else:
            tag = "true" if variant in {"Some", "Ok"} else "false"
        members = [
            values[member] if member in values else self.crossgl_zero_value(rust_type)
            for member, rust_type in info.members.items()
        ]
        return f"{info.name}({', '.join([tag, *members])})"

    def expect_variant_type(self, value, type_name):
        """Give the constructor expression ``value`` the type its context names. False for another expression."""
        lowered = self.variant_match(value)
        if lowered is not None:
            self.expect_type(lowered, type_name)
            return True
        constructor = self.variant_constructor(value)
        if constructor is None:
            return False
        info = self.variant_type(type_name)
        owner, variant, fields = constructor
        if info is None or variant not in info.payloads:
            return False
        if owner in {"Option", "Result"} and not (
            isinstance(value, str) and not isinstance(value, NonePath)
        ):
            value.value_type = info.rust_type
        for field_name, field in fields.items():
            if field_name in info.payloads[variant]:
                self.expect_type(field, info.payloads[variant][field_name][1])
        return True

    def settle_variant_type(self, value):
        """Give the branches of ``value`` the variant type that some of them tell."""
        type_name = self.infer_value_type(value)
        if type_name and self.variant_type(type_name) is not None:
            self.expect_type(value, type_name)
        return type_name

    # Patterns ---------------------------------------------------------------------------------------------------

    def _subject_variant(self, subject, constructor):
        """The type of the matched value ``subject`` and the variant a pattern names, or ``None``."""
        info = self.variant_type(self.lookup_value_type(subject))
        if info is None:
            return None
        names = [
            name
            for name in info.payloads
            if constructor == name or constructor.endswith(f"_{name}")
        ]
        return (info, max(names, key=len)) if names else None

    def generate_variant_test(self, subject, constructor):
        """Whether ``subject`` is the variant ``constructor``, the pattern's path with ``_`` for ``::``.

        Empty for a tuple structure, which every value matches.
        """
        found = self._subject_variant(subject, constructor)
        if found is None:
            if constructor in self.struct_member_types:
                return ""
            return f"is_{constructor}({subject})"
        info, variant = found
        return info.tests[variant].format(subject)

    def generate_variant_payload(self, subject, constructor, field_name):
        """The member of ``subject`` that holds the payload ``field_name``, or ``None``."""
        found = self._subject_variant(subject, constructor)
        if found is None:
            member = self.tuple_field_member_name(field_name)
            rust_type = self.struct_member_types.get(constructor, {}).get(member)
            if rust_type is None or self.struct_generics.get(constructor):
                return None
            self.add_value_type(f"{subject}.{member}", rust_type)
            return f"{subject}.{member}"
        info, variant = found
        payload = info.payloads[variant].get(field_name)
        if payload is None:
            return None
        member, rust_type = payload
        if not rust_type:
            return "()"
        text = f"{subject}.{member}"
        self.add_value_type(text, rust_type)
        return text

    def unit_variant_test(self, subject, pattern):
        """The test of a pattern without a payload, ``None`` or ``Shape::Empty``, or ``None`` for another one."""
        if self.variant_path(pattern) is None:
            return None
        found = self._subject_variant(subject, pattern.replace("::", "_"))
        return found and found[0].tests[found[1]].format(subject)

    @contextmanager
    def binding_references(self, body):
        """Bind the names of a pattern for ``body``: the ones it writes through stand for the matched value."""
        previous = self.referenced_bindings
        self.referenced_bindings = self.collect_referenced_bindings(body)
        self.push_name_alias_scope()
        try:
            yield
        finally:
            self.pop_name_alias_scope()
            self.referenced_bindings = previous

    def collect_referenced_bindings(self, body):
        """The names a body writes through: ``*t = 1.0``, ``t.x = 1.0`` or ``f(t)`` for a ``&mut`` parameter."""
        names = set()
        for node, _inside_loop in walk_nodes(body):
            if isinstance(node, AssignmentNode):
                target = node.left
                written = isinstance(target, DereferenceNode)
                while isinstance(
                    target, (DereferenceNode, MemberAccessNode, ArrayAccessNode)
                ):
                    if isinstance(target, DereferenceNode):
                        target = target.expression
                    elif isinstance(target, MemberAccessNode):
                        target, written = target.object, True
                    else:
                        target, written = target.array, True
                if written and isinstance(target, str):
                    names.add(target)
            elif isinstance(node, FunctionCallNode):
                signature = self.lookup_user_function_signature(node.name)
                if signature is None:
                    continue
                for (_name, parameter_type), argument in zip(
                    signature["params"], node.args
                ):
                    if isinstance(argument, str) and re.match(
                        r"&\s*(?:'\w+\s+)?mut\b", str(parameter_type)
                    ):
                        names.add(argument)
        return frozenset(names)

    # Methods ----------------------------------------------------------------------------------------------------

    def _variant_receiver(self, node):
        if not isinstance(node, FunctionCallNode) or not isinstance(
            node.name, MemberAccessNode
        ):
            return None
        method = node.name.member
        if method not in _CLOSURE_METHODS and method not in _VALUE_METHODS:
            return None
        info = self.variant_type(self.infer_value_type(node.name.object))
        return None if info is None or info.kind == "enum" else info

    def variant_match(self, node):
        """The ``match`` expression a method call with a closure stands for, or ``None``."""
        if not isinstance(node, FunctionCallNode):
            return None
        known = getattr(node, "variant_match", None)
        if known is not None:
            return known
        if not isinstance(node.name, MemberAccessNode) or not node.args:
            return None
        if node.name.member in {"then", "then_some"}:
            node.variant_match = self._lower_bool_then(node)
            return node.variant_match
        if node.name.member not in _CLOSURE_METHODS:
            return None
        info = self._variant_receiver(node)
        if info is None:
            return None
        if any(self._leaves_closure(argument) for argument in node.args):
            return None
        lowered = self._lower_closure_method(info, node.name.member, node)
        node.variant_match = lowered
        return lowered

    @staticmethod
    def _leaves_closure(argument):
        """Whether ``argument`` is a closure with a ``return`` or a ``?``, which leave it early."""
        return isinstance(argument, ClosureNode) and any(
            isinstance(inner, (ReturnNode, TryNode))
            for inner, _inside_loop in walk_nodes(argument.body)
        )

    def _lower_bool_then(self, node):
        """``c.then(|| x)`` and ``c.then_some(x)`` as ``if c { Some(x) } else { None }``."""
        value = node.args[0]
        if node.name.member == "then":
            if not isinstance(value, ClosureNode) or self._leaves_closure(value):
                return None
            value = value.body
        elif self.expression_has_side_effects(value):
            return None
        if self.infer_value_type(node.name.object) != "bool":
            return None
        lowered = IfNode(
            node.name.object,
            BlockNode([], FunctionCallNode("Some", [value])),
            BlockNode([], NonePath("None")),
        )
        self.settle_variant_type(lowered)
        return lowered

    def _path_call(self, path, operand):
        """``path(operand)`` for a function given by its name. ``f32::abs`` is the method ``abs`` of its operand."""
        if isinstance(path, str) and not self.is_user_defined_function(path):
            owner, separator, method = path.rpartition("::")
            if separator and self.map_type(owner) != owner:
                return FunctionCallNode(MemberAccessNode(operand, method), [])
        return FunctionCallNode(path, [operand])

    def _lower_closure_method(self, info, method, node):
        good, bad = ("Some", "None") if info.kind == "Option" else ("Ok", "Err")
        result = info.kind == "Result"
        receiver, args = node.name.object, node.args

        def call(argument, name="crosstl_payload"):
            """The value of ``argument`` for a payload, and the pattern that binds the payload."""
            if not isinstance(argument, ClosureNode):
                return self._path_call(argument, name), name
            if not argument.params:
                return argument.body, "_"
            return argument.body, argument.params[0].pattern

        def arm(variant, pattern, value):
            constructor = (
                NonePath("None")
                if variant == "None"
                else FunctionCallNode(variant, [pattern])
            )
            return MatchArmNode(constructor, None, value)

        def wrap(variant, value):
            return FunctionCallNode(variant, [value])

        def keep_bad():
            if result:
                return arm(bad, "crosstl_error", wrap("Err", "crosstl_error"))
            return arm(bad, None, NonePath("None"))

        def keep_good():
            return arm(good, "crosstl_payload", wrap(good, "crosstl_payload"))

        def bad_call(argument):
            if result:
                value, pattern = call(argument, "crosstl_error")
                return pattern, value
            return "_", (
                argument.body
                if isinstance(argument, ClosureNode)
                else FunctionCallNode(argument, [])
            )

        value = pattern = None
        if method not in {"map_err", "or_else", "unwrap_or_else", "ok_or_else"}:
            value, pattern = call(args[-1])
        arms = None
        if method == "map":
            arms = [arm(good, pattern, wrap(good, value)), keep_bad()]
        elif method == "and_then":
            arms = [arm(good, pattern, value), keep_bad()]
        elif method == "map_or" and len(args) == 2:
            arms = [arm(good, pattern, value), arm(bad, "_", args[0])]
        elif method == "map_or_else" and len(args) == 2:
            bad_pattern, bad_value = bad_call(args[0])
            arms = [arm(good, pattern, value), arm(bad, bad_pattern, bad_value)]
        elif method in {"is_some_and", "is_ok_and"}:
            arms = [arm(good, pattern, value), arm(bad, "_", "false")]
        elif method == "is_none_or":
            arms = [arm(good, pattern, value), arm(bad, "_", "true")]
        elif method == "is_err_and":
            arms = [arm(good, "_", "false"), arm(bad, pattern, value)]
        elif method == "filter" and not result and isinstance(pattern, str):
            arms = [
                MatchArmNode(
                    FunctionCallNode(good, [pattern]), value, wrap(good, pattern)
                ),
                MatchArmNode("_", None, NonePath("None")),
            ]
        elif method == "unwrap_or_else":
            bad_pattern, bad_value = bad_call(args[0])
            arms = [
                arm(good, "crosstl_payload", "crosstl_payload"),
                arm(bad, bad_pattern, bad_value),
            ]
        elif method == "or_else":
            bad_pattern, bad_value = bad_call(args[0])
            arms = [keep_good(), arm(bad, bad_pattern, bad_value)]
        elif method == "map_err" and result:
            bad_pattern, bad_value = bad_call(args[0])
            arms = [keep_good(), arm(bad, bad_pattern, wrap("Err", bad_value))]
        elif method == "ok_or_else" and not result:
            _pattern, bad_value = bad_call(args[0])
            arms = [
                arm(good, "crosstl_payload", wrap("Ok", "crosstl_payload")),
                arm(bad, "_", wrap("Err", bad_value)),
            ]
        if arms is None:
            return None
        lowered = MatchNode(receiver, arms)
        type_name = self._closure_method_type(info, method, value, pattern, args)
        if type_name:
            self.expect_type(lowered, type_name)
            lowered.value_type = type_name
        return lowered

    def _closure_method_type(self, info, method, value, pattern, args):
        """The Rust type of the result of a method with a closure, or ``None`` when the closure does not tell it."""
        payload = info.arguments[0]
        if method in {"is_some_and", "is_ok_and", "is_none_or", "is_err_and"}:
            return "bool"
        if method in {"unwrap_or_else"}:
            return payload
        if method in {"filter", "or_else"} and info.kind == "Option":
            return info.rust_type
        if method == "map_err":
            error = self._closure_value_type(args[0], info.arguments[1])
            return error and f"Result<{payload}, {error}>"
        if method == "ok_or_else":
            error = self._closure_value_type(args[0], None)
            return error and f"Result<{payload}, {error}>"
        if method in {"map", "and_then", "map_or", "map_or_else"}:
            result = self._closure_value_type(args[-1], payload)
            if method != "map" or not result:
                return result
            if info.kind == "Option":
                return f"Option<{result}>"
            return f"Result<{result}, {info.arguments[1]}>"
        return None

    def _closure_value_type(self, closure, payload):
        if not isinstance(closure, ClosureNode):
            with self.inference_scope():
                if payload:
                    self.add_value_type("crosstl_payload", payload)
                return self.infer_value_type(
                    self._path_call(closure, "crosstl_payload")
                )
        if closure.return_type:
            return closure.return_type
        with self.inference_scope():
            if payload and closure.params:
                self.add_pattern_types(closure.params[0].pattern, payload)
            return self.infer_value_type(closure.body)

    def add_pattern_types(self, pattern, type_name):
        """Record the types of the names ``pattern`` binds in a value of ``type_name``."""
        pattern = getattr(pattern, "expression", pattern)
        if isinstance(pattern, str):
            self.add_value_type(pattern, type_name)
        elif isinstance(pattern, TupleNode):
            for element, element_type in zip(
                pattern.elements, self.tuple_type_elements(type_name) or []
            ):
                self.add_pattern_types(element, element_type)
        elif isinstance(pattern, MatchBindingPatternNode):
            self.add_value_type(pattern.name, type_name)
            self.add_pattern_types(pattern.pattern, type_name)
        elif isinstance(pattern, MatchOrPatternNode):
            for alternative in pattern.patterns:
                self.add_pattern_types(alternative, type_name)
        elif isinstance(pattern, MatchStructPatternNode):
            members = self.pattern_member_types(pattern.name, type_name)
            for name, part in pattern.fields:
                if name in members:
                    self.add_pattern_types(part, members[name])
        elif isinstance(pattern, FunctionCallNode):
            info = self.variant_type(type_name)
            found = self.variant_path(pattern.name)
            if info is not None and found is not None:
                for index, argument in enumerate(pattern.args):
                    payload = info.payloads.get(found[1], {}).get(str(index))
                    if payload is not None:
                        self.add_pattern_types(argument, payload[1])

    def pattern_member_types(self, name, type_name):
        """The types of the members that the pattern ``name { .. }`` takes from a value of ``type_name``."""
        info, found = self.variant_type(type_name), self.variant_path(name)
        if info is not None and found is not None:
            payloads = info.payloads.get(found[1], {})
            return {member: payload[1] for member, payload in payloads.items()}
        struct = self.resolve_struct_type(type_name)
        return self.struct_member_types.get(struct[0], {}) if struct else {}

    @contextmanager
    def pattern_types(self, bound):
        """The types of the names that ``bound``, pairs of a pattern and the value it takes apart, gives a body."""
        if not bound:
            yield
            return
        with self.inference_scope():
            for pattern, value in bound:
                value_type = self.infer_value_type(value)
                if value_type:
                    self.add_pattern_types(pattern, value_type)
                known = self.value_type_scopes[-1]
                for name in self.collect_pattern_binding_names(pattern):
                    # A name hides the variable outside that has it, also where its type is unknown.
                    inferred = f"{name} (inferred)"
                    self.current_name_alias_scope()[name] = inferred
                    self.add_value_type(
                        inferred, known[name] if name in known else None
                    )
            yield

    def condition_patterns(self, node):
        """What the branches of ``if let`` bind, else ``None``."""
        bound = [
            (part.pattern, part.expression)
            for part, _inside_loop in walk_nodes(node.condition)
            if isinstance(part, LetPatternConditionNode)
        ]
        return [bound, ()] if bound else None

    def infer_variant_value_type(self, node):
        """The type of a constructor, a method call or a ``?`` on one of these types, or ``None``."""
        if isinstance(node, TryNode):
            info = self.variant_type(self.infer_value_type(node.expression))
            if info is None or info.kind == "enum":
                return None
            return info.arguments[0]
        constructed = self.infer_variant_constructor_type(node)
        if constructed is not None:
            return constructed
        lowered = self.variant_match(node)
        if lowered is not None:
            known = getattr(lowered, "value_type", None)
            if known is None and isinstance(lowered, IfNode):
                return self.infer_value_type(lowered)
            return known
        info = self._variant_receiver(node)
        if info is None:
            return None
        return self._value_method_type(info, node.name.member, node.args)

    def _value_method_type(self, info, method, args):
        if _VALUE_METHODS.get(method) != len(args):
            return None
        payload = info.arguments[0]
        if method in {"is_some", "is_none", "is_ok", "is_err"}:
            return "bool"
        if method in {
            "unwrap",
            "unwrap_unchecked",
            "expect",
            "unwrap_or",
            "unwrap_or_default",
        }:
            return payload
        if method in {"unwrap_err", "expect_err"}:
            return info.arguments[1] if info.kind == "Result" else None
        if method in {"or", "copied", "cloned", "clone", "as_ref"}:
            return info.rust_type
        if method == "and":
            return self.infer_value_type(args[0])
        if method == "ok_or":
            error = self.infer_value_type(args[0])
            return error and f"Result<{payload}, {error}>"
        if info.kind == "Result":
            return f"Option<{payload if method == 'ok' else info.arguments[1]}>"
        return None

    def expect_variant_method_types(self, node):
        """Give the operands of a method call the types of its receiver."""
        info = self._variant_receiver(node)
        if info is None or not node.args:
            return
        method = node.name.member
        if method == "unwrap_or":
            self.expect_type(node.args[0], info.arguments[0])
        elif method in {"or", "and"}:
            self.expect_type(node.args[0], info.rust_type)

    def format_variant_method_call(self, method, obj, args, receiver_type, arg_nodes):
        """The CrossGL of a method of ``Option`` or ``Result``, or ``None``."""
        if _VALUE_METHODS.get(method) != len(args):
            return None
        info = self.variant_type(receiver_type)
        if info is None or info.kind == "enum":
            return None
        option = info.kind == "Option"
        good, bad = ("Some", "None") if option else ("Ok", "Err")
        if method in {"is_some", "is_ok"}:
            return f"{obj}.{method}" if (method == "is_some") == option else None
        if method in {"is_none", "is_err"}:
            return (
                f"(!{info.tests[good].format(obj)})"
                if (method == "is_none") == option
                else None
            )
        if method in {"copied", "cloned", "clone", "as_ref"}:
            return obj
        value = info.payloads[good]["0"][1]
        if method in {"unwrap", "unwrap_unchecked", "expect"}:
            return f"{obj}.value" if value else None
        if method in {"unwrap_err", "expect_err"}:
            return None if option or not info.payloads[bad]["0"][1] else f"{obj}.error"
        if not value:
            return None
        if method == "unwrap_or_default":
            default = self.generate_expression(
                FunctionCallNode(f"{value}::default", [])
            )
            if default.endswith("default()"):
                return None
            method, args = "unwrap_or", [default]
        if method == "unwrap_or":
            return self._variant_helper(
                info,
                "unwrap_or",
                value,
                [value],
                f"value.{'is_some' if option else 'is_ok'} ? value.value : other",
                [obj, *args],
            )
        return self._variant_conversion(info, method, obj, args, arg_nodes)

    def _variant_conversion(self, info, method, obj, args, arg_nodes):
        good = "Some" if info.kind == "Option" else "Ok"
        test = info.tests[good].format("value")
        if method == "or":
            return self._variant_helper(
                info,
                "or",
                info.rust_type,
                [info.rust_type],
                (test, "value", "other"),
                [obj, *args],
            )
        if method == "ok_or" and info.kind == "Option":
            error = self.infer_value_type(arg_nodes[0])
            result = self.variant_type(f"Result<{info.arguments[0]}, {error}>")
            if not error or result is None:
                return None
            return self._variant_helper(
                info,
                f"ok_or_{result.name}",
                result.rust_type,
                [error],
                (
                    test,
                    self.variant_value(result, "Ok", {"value": "value.value"}),
                    self.variant_value(result, "Err", {"error": "other"}),
                ),
                [obj, *args],
            )
        if method in {"ok", "err"} and info.kind == "Result":
            member, wanted = (
                ("value", info.arguments[0])
                if method == "ok"
                else ("error", info.arguments[1])
            )
            result = self.variant_type(f"Option<{wanted}>")
            if result is None or member not in info.members:
                return None
            some = self.variant_value(result, "Some", {"value": f"value.{member}"})
            none = self.variant_value(result, "None", {})
            branches = (some, none) if method == "ok" else (none, some)
            return self._variant_helper(
                info, method, result.rust_type, [], (test, *branches), [obj]
            )
        return None

    def _variant_helper(self, info, name, result, parameters, body, arguments):
        """A call of the function ``name`` for ``info``, which the program declares once."""
        function = self.crossgl_identifier(
            f"{info.name}_{name}", forbidden=set(self.user_function_names)
        )
        if function not in self.variant_helpers:
            declared = [f"{info.name} value"] + [
                self.format_typed_declarator(parameter, "other")
                for parameter in parameters
            ]
            if isinstance(body, str):
                statements = [f"return {body};"]
            else:
                test, first, second = body
                statements = [
                    f"if ({test}) {{ return {first}; }}",
                    f"return {second};",
                ]
            self.variant_helpers[function] = (
                f"{self.map_type(result)} {function}({', '.join(declared)})",
                statements,
            )
        return f"{function}({', '.join(arguments)})"

    def generate_variant_helpers(self, indent=1):
        """The functions of :meth:`_variant_helper` the program calls."""
        outer, inner = "    " * indent, "    " * (indent + 1)
        code = ""
        for header, statements in self.variant_helpers.values():
            lines = "".join(f"{inner}{statement}\n" for statement in statements)
            code += f"{outer}{header} {{\n{lines}{outer}}}\n\n"
        return code

    def format_variant_comparison(self, node, left, right):
        """``==`` and ``!=`` of two of these values, each evaluated once, or ``None``."""
        if node.op not in {"==", "!="}:
            return None
        info = self.variant_type(self.infer_value_type(node.left))
        if info is None:
            return None
        negation = "!" if node.op == "!=" else ""
        for value, text in ((node.right, left), (node.left, right)):
            constructor = self.variant_constructor(value)
            if constructor is not None and constructor[1] == "None":
                test = f"{text}.is_some"
                return test if negation else f"(!{test})"
        if PLACE.fullmatch(left) and PLACE.fullmatch(right):
            return None
        call = self._variant_helper(
            info, "eq", "bool", [info.rust_type], "value == other", [left, right]
        )
        return f"{negation}{call}"

    # The ``?`` operator -----------------------------------------------------------------------------------------

    def generate_variant_propagation(self, subject, indent):
        """``if (!subject.is_some) return None;`` for the type of ``subject``, or ``None``."""
        info = self.variant_type(self.lookup_value_type(subject))
        result = self.variant_type(self.current_function_return_type)
        if info is None or result is None or info.kind != result.kind:
            return None
        if info.kind == "Option":
            test, value = "None", self.variant_value(result, "None", {})
        else:
            test = "Err"
            error, wanted = info.payloads["Err"]["0"][1], result.payloads["Err"]["0"][1]
            if (error and self.map_type(error)) != (wanted and self.map_type(wanted)):
                # ``?`` calls ``From::from`` on the error.
                return None
            values = {"error": f"{subject}.error"} if error else {}
            value = self.variant_value(result, "Err", values)
        outer = "    " * indent
        return (
            f"{outer}if ({info.tests[test].format(subject)}) {{\n"
            f"{outer}    return {value};\n{outer}}}\n"
        )

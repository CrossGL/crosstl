"""Instantiates the HLSL 2021 templates that CrossGL generics cannot express.

A CrossGL generic function or structure takes type and value parameters, and its call sites bind them. HLSL
templates do more: ``vector<T, N>`` has a dimension that a parameter names, ``template <typename T> using V2 =
vector<T, 2>`` is an alias of a family of types, ``P<float>::make(x)`` and ``K<3>::value`` name static members of an
instance, a structure may derive from ``Base<T>`` or have a partial specialization, and ``Op::apply(a, b)`` depends
on the argument bound to ``Op``. When a program holds one of these, every template it uses is instantiated here, as
the HLSL compiler does it (C++17 17.7): each distinct argument list gives one concrete structure or function
(``P_float``, ``sum_float_3``), and the templates themselves leave the program. A program without them keeps its
generics.

Instantiation starts at the declarations that are not templates and follows what they name, so a template that is
never used costs nothing. A file that only declares templates keeps them. A call that does not spell every argument deduces the rest from its argument types
(:mod:`.expression_types`); a call that cannot be resolved is refused by name.
"""

from __future__ import annotations

import copy
import re
import sys
from collections import ChainMap
from dataclasses import dataclass

from ..common_ast import (
    BinaryOpNode,
    CastNode,
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    StructNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)
from .buffer_pointers import (
    is_buffer_pointer,
    pointer_cast_type,
    type_pointer_reads,
    write_pointers_as_addresses,
)
from .DirectxAst import IntegerLiteral
from .expression_types import ExpressionTypes, numeric_shape, numeric_type
from .function_templates import (
    TemplateParameter,
    split_template_arguments,
    split_templated_name,
)
from .namespaces import source_name
from .template_constants import (
    INTEGER_WIDTHS,
    UNSIGNED_TYPES,
    ConstantExpressions,
    StaticMembers,
    converted,
)

__all__ = ["instantiate_templates"]

# DXC stops at this nesting; a recursive template without a terminating specialization would never end.
_DEPTH_LIMIT = 256
_INSTANCE_LIMIT = 4096
# Enough Python frames for _DEPTH_LIMIT nested instances.
_RECURSION_LIMIT = 10000
_NAME = re.compile(r"[A-Za-z_]\w*")
_SKIPPED_FIELDS = frozenset(
    {"parent", "source_location", "op", "operator", "semantic", "register"}
)


class _Unresolved(Exception):
    """A use of a template that cannot be instantiated; the message is the refusal's reason."""


@dataclass(frozen=True)
class _Value:
    """The argument bound to a value parameter: its canonical ``text`` and the parameter's type ``kind``."""

    text: str
    kind: str


def _parameters(node):
    return getattr(node, "template_parameters", None)


def _is_template(node):
    return bool(_parameters(node))


def _is_specialization(node):
    return _parameters(node) == []


def _specialized_arguments(struct):
    """The spelled arguments of a full or partial specialization, ``None`` for a primary template."""
    partial = getattr(struct, "partial_specialization_arguments", None)
    if partial is not None:
        return partial
    arguments = getattr(struct, "specialization_arguments", None)
    return arguments if isinstance(arguments, list) else None


def _fields(node):
    return [
        (name, value)
        for name, value in vars(node).items()
        if name not in _SKIPPED_FIELDS and value is not None
    ]


def _is_node(value):
    return hasattr(value, "__dict__") and not isinstance(
        value, (int, TemplateParameter)
    )


def _strings(value, seen=None):
    """Every string under ``value``."""
    seen = set() if seen is None else seen
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item, seen)
    elif _is_node(value) and id(value) not in seen:
        seen.add(id(value))
        for _, item in _fields(value):
            yield from _strings(item, seen)


def _matching_bracket(text, start):
    """The index of the ``>`` that closes the ``<`` at ``start``, or ``-1``."""
    depth, parentheses = 0, 0
    for index in range(start, len(text)):
        character = text[index]
        if character in "([":
            parentheses += 1
        elif character in ")]":
            parentheses -= 1
        elif parentheses:
            continue
        elif character == "<":
            depth += 1
        elif character == ">":
            depth -= 1
            if depth == 0:
                return index
    return -1


# What needs instantiation ----------------------------------------------------------------------------------------


def _depends(text, names):
    return any(match.group(0) in names for match in _NAME.finditer(str(text or "")))


def _needs_instances(ast):
    """Whether the program uses templates in a way CrossGL generics have no form for."""
    structs = [node for node in ast.structs or [] if isinstance(node, StructNode)]
    templates = {struct.name for struct in structs if _is_template(struct)}
    if any("BufferPointer" in text for text in _strings(ast)):
        return True
    aliases = {
        alias.name
        for alias in getattr(ast, "typedefs", None) or []
        if _parameters(alias)
    }
    if aliases:
        return True
    methods = [
        method
        for struct in structs
        for method in getattr(struct, "methods", None) or []
    ]
    if any(_is_template(method) for method in methods):
        return True
    if any(
        getattr(struct, "partial_specialization_arguments", None) is not None
        for struct in structs
    ):
        return True
    defined = {
        function.name
        for function in ast.functions or []
        if _is_template(function) and not getattr(function, "is_prototype", False)
    }
    for function in ast.functions or []:
        if _is_specialization(function):
            base = split_templated_name(function.name)[0] or function.name
            if base not in defined:
                return True
    for struct in structs:
        # CrossGL structures declare no types, so the names of their member types are replaced.
        if getattr(struct, "type_aliases", None):
            return True
        if not _is_template(struct):
            continue
        if getattr(struct, "base_classes", None):
            return True
        for member in list(struct.members or []) + list(
            getattr(struct, "methods", None) or []
        ):
            if "static" in (getattr(member, "qualifiers", None) or []) or str(
                getattr(member, "name", "")
            ).startswith("operator"):
                return True
    value_names = {
        parameter.name
        for node in structs + list(ast.functions or [])
        for parameter in _parameters(node) or []
        if not parameter.is_type
    }
    for node in structs + list(ast.functions or []):
        names = {parameter.name for parameter in _parameters(node) or []}
        if names and _spells_dependent_form(node, names):
            return True
    if not templates:
        return False
    if any(
        _spells_value_expression(text, structs, value_names)
        for text in _strings([ast.structs, ast.functions, ast.global_variables])
    ):
        return True
    scoped = re.compile(
        r"\b(?:" + "|".join(sorted(map(re.escape, templates))) + r")\s*<.*>\s*::"
    )
    return any(scoped.search(text) for text in _strings(ast.functions))


def _spells_value_expression(text, structs, bound):
    """Whether ``text`` gives a struct template a value that is not a literal or a parameter (``A<int, N - 4>``)."""
    for struct in structs if "<" in text else ():
        if not _is_template(struct):
            continue
        for match in re.finditer(rf"\b{re.escape(struct.name)}\s*<", text):
            end = _matching_bracket(text, match.end() - 1)
            arguments = split_template_arguments(text[match.end() : end])
            for parameter, argument in zip(_parameters(struct), arguments):
                if not (
                    parameter.is_type
                    or argument in bound
                    or argument in {"true", "false"}
                    or re.fullmatch(r"-?\d\w*", argument)
                ):
                    return True
    return False


def _spells_dependent_form(node, names):
    """Whether a template names ``vector<T, N>``, ``matrix<T, R, C>``, ``vk::RawBufferLoad<T>`` or ``T::member``."""
    for text in _strings(node):
        if "::" in text and _depends(text.split("::", 1)[0], names):
            return True
        if text.startswith("vk::") and "<" in text and _depends(text, names):
            return True
        for match in re.finditer(r"\b(vector|matrix)\s*<", text):
            end = _matching_bracket(text, match.end() - 1)
            arguments = split_template_arguments(text[match.end() : end])
            if match[1] == "matrix" and _depends(text, names):
                return True
            if any(_depends(argument, names) for argument in arguments[1:]):
                return True
    return False


# Substitution ----------------------------------------------------------------------------------------------------


def _literal(value):
    """The expression of a bound value argument, typed as its parameter is."""
    if value.text in {"true", "false"}:
        return value.text == "true"
    if not re.fullmatch(r"-?\d+", value.text):
        return CastNode(value.kind, value.text)
    number = int(value.text)
    if value.kind not in INTEGER_WIDTHS:
        return CastNode(value.kind, number)
    suffix = ("u" if value.kind in UNSIGNED_TYPES else "") + (
        "ll" if INTEGER_WIDTHS[value.kind] == 64 else ""
    )
    if number < 0:
        return UnaryOpNode("-", IntegerLiteral(-number, suffix) if suffix else -number)
    return IntegerLiteral(number, suffix) if suffix else number


def _substitute_text(text, bindings):
    def replace(match):
        bound = bindings.get(match.group(0))
        if bound is None:
            return match.group(0)
        before = text[: match.start()].rstrip()
        if before.endswith((".", "::")):
            return match.group(0)
        if isinstance(bound, _Value):
            return f"({bound.text})" if bound.text.startswith("-") else bound.text
        return bound

    return _NAME.sub(replace, text)


def _substitute(value, bindings, seen=None, in_place=False):
    """A copy of ``value`` with the names in ``bindings`` replaced by the arguments bound to them."""
    if not in_place:
        value = copy.deepcopy(value)
    seen = set() if seen is None else seen
    if isinstance(value, str):
        bound = bindings.get(value.strip())
        if isinstance(bound, _Value):
            return _literal(bound)
        return _substitute_text(value, bindings)
    if isinstance(value, TemplateParameter):
        return TemplateParameter(
            _substitute_text(value.kind, bindings),
            value.name,
            _substitute_text(value.default, bindings) if value.default else None,
        )
    if isinstance(value, list):
        value[:] = [_substitute(item, bindings, seen, True) for item in value]
        return value
    if isinstance(value, tuple):
        return tuple(_substitute(item, bindings, seen, True) for item in value)
    if not _is_node(value) or id(value) in seen:
        return value
    seen.add(id(value))
    declares = isinstance(value, (VariableNode, FunctionNode, StructNode))
    for name, item in _fields(value):
        if name in ("member", "name") and isinstance(item, str):
            if name == "member" or declares:
                # Only the template arguments of a member's name are types.
                base, arguments = split_templated_name(item)
                if base is not None and not declares:
                    spelled = ", ".join(
                        _substitute_text(argument, bindings) for argument in arguments
                    )
                    setattr(value, name, f"{base}<{spelled}>")
                continue
            setattr(value, name, _substitute_text(item, bindings))
            continue
        setattr(value, name, _substitute(item, bindings, seen, True))
    return value


# Instantiation ---------------------------------------------------------------------------------------------------


class _Instances(ConstantExpressions):
    def __init__(self, ast):
        super().__init__()
        self.ast = ast
        self.types = ExpressionTypes(self)
        self.struct_templates, self.struct_specializations = {}, {}
        self.function_templates, self.function_specializations = {}, {}
        self.structs, self.functions = {}, {}
        self.new_structs, self.new_functions = [], {}
        self.struct_instances, self.struct_origins = {}, {}
        self.function_instances = {}
        self.pending = []
        self.done = {}
        self.depth = 0
        self.owner = None
        self.aliases = {
            alias.name: alias for alias in getattr(ast, "typedefs", None) or []
        }
        for struct in ast.structs or []:
            if not isinstance(struct, StructNode):
                continue
            if _specialized_arguments(struct) is not None:
                self.struct_specializations.setdefault(struct.name, []).append(struct)
            elif _is_template(struct):
                self.struct_templates[struct.name] = struct
            elif not getattr(struct, "is_forward_declaration", False):
                self.structs[struct.name] = struct
        for function in ast.functions or []:
            if _is_template(function):
                self.function_templates.setdefault(function.name, []).append(function)
            elif _is_specialization(function):
                base = split_templated_name(function.name)[0] or function.name
                self.function_specializations.setdefault(base, []).append(function)
            else:
                self.functions.setdefault(function.name, []).append(function)
        for base in self.function_specializations:
            if base not in self.function_templates:
                raise _Unresolved(
                    f"HLSL explicit specialization '{base}' does not name exactly one function template"
                )
        for base in self.struct_specializations:
            if base not in self.struct_templates:
                raise _Unresolved(
                    f"HLSL struct '{base}' is an explicit specialization of no struct template"
                )
        self.enumerators, self.enums = self._enumerators()
        self.globals = {}
        self.used = {
            match.group(0)
            for collection in ("structs", "functions", "global_variables", "cbuffers")
            for text in _strings(getattr(ast, collection, None) or [])
            for match in _NAME.finditer(text)
        }

    def _enumerators(self):
        values, names = {}, set()
        for enum in getattr(self.ast, "enums", None) or []:
            names.add(enum.name)
            following = 0
            for name, value in enum.members or []:
                if value is not None:
                    following = self.constant(value, values)
                if following is None:
                    break
                values[f"{enum.name}::{name}"] = following
                if not getattr(enum, "is_scoped", False):
                    values[name] = following
                following += 1
        return values, names

    # The program, for ExpressionTypes -------------------------------------------------------------------------

    def canonical(self, type_name):
        """``type_name`` with its aliases expanded and its templates instantiated."""
        text = self.resolve_text(str(type_name).strip())
        shape = numeric_shape(text)
        if shape is not None:
            return numeric_type(*shape)
        alias = self.aliases.get(text)
        if alias is not None and not _parameters(alias) and not alias.array_sizes:
            return self.canonical(alias.alias_type)
        return text

    def declared(self, type_name, array_sizes):
        """The type pair of a declaration, or ``None`` when an array extent is not known."""
        dims = []
        for size in array_sizes or []:
            extent = self.constant(size) if size is not None else 0
            if extent is None:
                return None
            dims.append(extent)
        alias = self.aliases.get(str(type_name).strip())
        if alias is not None and not _parameters(alias) and alias.array_sizes:
            inner = self.declared(alias.alias_type, alias.array_sizes)
            return (inner[0], tuple(dims) + inner[1]) if inner is not None else None
        return self.canonical(type_name), tuple(dims)

    def lineage(self, name):
        """The structure ``name`` and its bases."""
        pending, seen = [name], set()
        while pending:
            struct = self.structs.get(pending.pop())
            if struct is None or struct.name in seen:
                continue
            seen.add(struct.name)
            yield struct
            pending.extend(
                self.canonical(base)
                for base in getattr(struct, "base_classes", None) or []
            )

    def struct_member(self, type_name, name):
        for struct in self.lineage(type_name):
            for member in struct.members or []:
                if isinstance(member, VariableNode) and member.name == name:
                    return self.declared(member.vtype, member.array_sizes)
        return None

    def _methods(self, type_name, name):
        for struct in self.lineage(type_name):
            for method in getattr(struct, "methods", None) or []:
                if isinstance(method, FunctionNode) and method.name == name:
                    yield struct, method

    def method_result(self, type_name, name, arguments):
        return self._common_result(
            [method for _, method in self._methods(type_name, name)], arguments
        )

    def function_result(self, name, arguments):
        pointer = pointer_cast_type(name) or name
        if is_buffer_pointer(self.canonical(pointer)):
            return self.canonical(pointer), ()
        if "::" in name:
            owner, method = name.rsplit("::", 1)
            return self.method_result(owner, method, arguments)
        return self._common_result(self.functions.get(name) or [], arguments)

    def _common_result(self, functions, arguments):
        results = {
            self.canonical(function.return_type)
            for function in functions
            if not _is_template(function)
            and len(function.params or []) >= len(arguments)
        }
        return (results.pop(), ()) if len(results) == 1 else None

    def scoped_value(self, name):
        if name in {"true", "false"}:
            return "bool", ()
        owner, _, member = name.rpartition("::")
        if owner in self.enums:
            return owner, ()
        if owner:
            return self.struct_member(owner, member)
        return ("int", ()) if name in self.enumerators else None

    # Types ----------------------------------------------------------------------------------------------------

    def resolve_text(self, text):
        """``text`` with each template type it spells replaced by the name of its instance."""
        if not isinstance(text, str) or text[:1] in {'"', "'"}:
            return text
        pieces, position = [], 0
        while True:
            match = _NAME.search(text, position)
            if match is None:
                pieces.append(text[position:])
                break
            pieces.append(text[position : match.start()])
            name, position = match.group(0), match.end()
            rest = text[position:]
            opening = position + len(rest) - len(rest.lstrip())
            if text[opening : opening + 1] == "<":
                closing = _matching_bracket(text, opening)
                if closing > 0:
                    arguments = split_template_arguments(text[opening + 1 : closing])
                    pieces.append(self._applied(name, arguments))
                    position = closing + 1
                    continue
            pieces.append(self._bare(name))
        return self._member_types("".join(pieces))

    def _bare(self, name):
        """A template named without arguments, when every parameter has a default."""
        template = self.struct_templates.get(name)
        if template is not None and all(
            parameter.default is not None for parameter in _parameters(template)
        ):
            return self.struct_instance(name, [])
        return name

    def _member_types(self, text):
        """``P_float::element`` replaced by the type that the structure's member alias names."""

        def replace(match):
            for struct in self.lineage(match[1]):
                aliased = (getattr(struct, "type_aliases", None) or {}).get(match[2])
                if aliased is not None:
                    return self.resolve_text(aliased)
            return match.group(0)

        if "::" not in text:
            return text
        return re.sub(r"\b([A-Za-z_]\w*)\s*::\s*([A-Za-z_]\w*)", replace, text)

    def _applied(self, name, arguments):
        if name in ("vector", "matrix"):
            defaults = ["float", "4"] if name == "vector" else ["float", "4", "4"]
            arguments = list(arguments) + defaults[len(arguments) :]
            element = numeric_shape(self.canonical(arguments[0]))
            sizes = tuple(self.constant(argument) for argument in arguments[1:])
            if element is not None and not element[1] and None not in sizes:
                if len(sizes) == len(defaults) - 1 and all(1 <= n <= 4 for n in sizes):
                    return numeric_type(element[0], sizes)
        elif name in self.struct_templates:
            return self.struct_instance(name, arguments)
        elif name in self.aliases and _parameters(self.aliases[name]):
            alias = self.aliases[name]
            if alias.array_sizes:
                raise _Unresolved(
                    f"HLSL alias template '{source_name(alias)}' names an array type where an element type is "
                    "expected"
                )
            bindings = self._alias_bindings(alias, arguments)
            return self.resolve_text(_substitute_text(alias.alias_type, bindings))
        return f"{name}<{', '.join(self.resolve_text(item) for item in arguments)}>"

    def _alias_bindings(self, alias, arguments):
        bound = self.bind(_parameters(alias), arguments, {})
        if bound is None:
            raise _Unresolved(
                f"HLSL alias template '{source_name(alias)}' is used without all its arguments"
            )
        return bound

    def _argument(self, parameter, text, bindings):
        """The canonical binding of ``text`` for ``parameter``."""
        if parameter.is_type:
            return self.canonical(text)
        kind = self.canonical(_substitute_text(parameter.kind, bindings))
        value = converted(self.constant(text), kind)
        if value is None:
            return _Value(self.resolve_text(str(text)).strip(), kind)
        if kind == "bool":
            return _Value("true" if value else "false", kind)
        return _Value(str(value), kind)

    def bind(self, parameters, explicit, deduced):
        """``{name: argument}`` from the spelled arguments, then the deduced ones, then the defaults, or ``None``."""
        if len(explicit) > len(parameters):
            return None
        bindings = {}
        for index, parameter in enumerate(parameters):
            if index < len(explicit):
                bound = self._argument(parameter, explicit[index], bindings)
            elif parameter.name in deduced:
                bound = self._argument(parameter, deduced[parameter.name], bindings)
            elif parameter.default is not None:
                default = _substitute_text(parameter.default, bindings)
                bound = self._argument(parameter, default, bindings)
            else:
                return None
            bindings[parameter.name or f"#{index}"] = bound
        return bindings

    # Matching a pattern of parameters against a type ----------------------------------------------------------

    def deduce(self, pattern, actual, names, found):
        """Match the type ``pattern``, which names the parameters in ``names``, with ``actual``.

        Returns whether they match, recording each parameter's argument in ``found``; the first one recorded stays.
        """
        pattern = pattern.strip()
        if pattern in names:
            found.setdefault(pattern, actual)
            return True
        if not _depends(pattern, names):
            # The argument converts to a parameter type that does not depend on the template.
            return True
        base, arguments = split_templated_name(pattern)
        if base is None:
            return False
        alias = self.aliases.get(base)
        if alias is not None and _parameters(alias) and not alias.array_sizes:
            bindings = dict(zip((item.name for item in _parameters(alias)), arguments))
            expanded = _substitute_text(alias.alias_type, bindings)
            return self.deduce(expanded, actual, names, found)
        shape = numeric_shape(actual)
        if base in ("vector", "matrix"):
            if shape is None or len(shape[1]) != len(arguments) - 1:
                return False
            actuals = [shape[0], *map(str, shape[1])]
        else:
            origin = self.struct_origins.get(actual)
            if origin is None:
                origin = split_templated_name(actual)
            if origin[0] != base:
                return any(
                    self.deduce(pattern, parent, names, found)
                    for struct in self.lineage(actual)
                    for parent in map(
                        self.canonical, getattr(struct, "base_classes", None) or []
                    )
                )
            actuals = origin[1]
            template = self.struct_templates.get(base)
            if template is not None and len(arguments) < len(actuals):
                arguments = arguments + [
                    parameter.default
                    for parameter in _parameters(template)[len(arguments) :]
                ]
        return len(arguments) == len(actuals) and all(
            self._deduce_argument(argument, value, names, found)
            for argument, value in zip(arguments, actuals)
        )

    def _deduce_argument(self, pattern, actual, names, found):
        """Match one template argument; unlike a function parameter's type it has to be the same type."""
        if _depends(pattern, names):
            known = found.get(pattern.strip())
            if known is not None:
                return known == actual
            return self.deduce(pattern, actual, names, found)
        value = self.constant(pattern)
        if value is not None:
            return self.constant(actual) == value
        return self.canonical(pattern) == actual

    # Structures -----------------------------------------------------------------------------------------------

    def _instance_name(self, base, arguments):
        words = [
            re.sub(r"\W+", "_", argument.replace("-", "minus")).strip("_")
            for argument in arguments
        ]
        name = "_".join([re.sub(r"\W+", "_", base).strip("_"), *filter(None, words)])
        if name in self.used and name != base:
            name += "_instance"
        while name in self.used:
            name += "_"
        self.used.add(name)
        if (
            len(self.used)
            and len(self.struct_instances) + len(self.function_instances)
            > _INSTANCE_LIMIT
        ):
            raise _Unresolved(
                f"HLSL template '{base}' needs more than {_INSTANCE_LIMIT} instances"
            )
        return name

    def struct_instance(self, base, arguments):
        """The name of the structure that ``base`` with ``arguments`` instantiates."""
        template = self.struct_templates[base]
        bindings = self.bind(_parameters(template), arguments, {})
        if bindings is None:
            raise _Unresolved(
                f"HLSL struct template '{source_name(template)}' is used without all its arguments"
            )
        canonical = [
            bound.text if isinstance(bound, _Value) else bound
            for bound in bindings.values()
        ]
        key = (base, tuple(canonical))
        if key in self.struct_instances:
            return self.struct_instances[key]
        chosen, bindings = self._specialized(base, template, canonical, bindings)
        name = self._instance_name(base, canonical)
        self.struct_instances[key] = name
        self.struct_origins[name] = (base, canonical)
        instance = copy.copy(chosen)
        # The template's own name means the instance inside it.
        own = _own_name_pattern(base)
        bindings = dict(bindings)
        for field in ("members", "methods", "base_classes", "type_aliases"):
            value = copy.deepcopy(getattr(chosen, field, None))
            if field == "type_aliases":
                value = {
                    alias: _substitute_text(text, bindings)
                    for alias, text in (value or {}).items()
                }
            else:
                value = _substitute(value or [], bindings, in_place=True)
                _rename_own(value, own, name)
            setattr(instance, field, value)
        instance.members = [
            member
            for declared in instance.members
            for member in _enumerators_as_constants(declared)
        ]
        instance.name = name
        instance.template_parameters = None
        instance.specialization_arguments = None
        instance.partial_specialization_arguments = None
        self.structs[name] = instance
        self.depth += 1
        if self.depth > _DEPTH_LIMIT:
            raise _Unresolved(
                f"HLSL struct template '{source_name(template)}' instantiates itself more than {_DEPTH_LIMIT} "
                "levels deep"
            )
        outer, self.member_scope = self.member_scope, StaticMembers(self, name)
        self._resolve_struct(instance)
        self.member_scope = outer
        self.depth -= 1
        self.new_structs.append(instance)
        return name

    def _specialized(self, base, template, canonical, bindings):
        """The template or specialization that ``canonical`` selects, with the bindings of its own parameters."""
        matches = []
        for candidate in self.struct_specializations.get(base, []):
            pattern = self._completed(template, _specialized_arguments(candidate))
            names = {parameter.name for parameter in _parameters(candidate) or []}
            found = {}
            if len(pattern) == len(canonical) and all(
                self._deduce_argument(argument, value, names, found)
                for argument, value in zip(pattern, canonical)
            ):
                bound = self.bind(_parameters(candidate) or [], [], found)
                if bound is not None:
                    matches.append((candidate, pattern, names, bound))
        if not matches:
            return template, bindings
        best = [
            match
            for match in matches
            if all(
                other is match or self._at_least_as_special(match, other)
                for other in matches
            )
        ]
        if len(best) != 1:
            raise _Unresolved(
                f"HLSL struct template '{source_name(template)}' has more than one partial specialization for "
                f"<{', '.join(canonical)}>"
            )
        return best[0][0], best[0][3]

    @staticmethod
    def _completed(template, arguments):
        """A specialization's arguments with the primary's defaults added."""
        return list(arguments) + [
            parameter.default
            for parameter in _parameters(template)[len(arguments) :]
            if parameter.default is not None
        ]

    @staticmethod
    def _at_least_as_special(match, other):
        """Whether ``other``'s pattern leaves open everything that ``match``'s does (C++17 17.5.5.2)."""
        _, pattern, names, _ = match
        _, general, general_names, _ = other

        def covers(broad, narrow, bound):
            broad, narrow = broad.strip(), narrow.strip()
            if broad in general_names:
                return bound.setdefault(broad, narrow) == narrow
            outer, parts = split_templated_name(broad)
            inner, others = split_templated_name(narrow)
            if outer is None or inner is None:
                return broad == narrow and narrow not in names
            return (
                outer == inner
                and len(parts) == len(others)
                and all(covers(a, b, bound) for a, b in zip(parts, others))
            )

        bound = {}
        return all(covers(a, b, bound) for a, b in zip(general, pattern))

    def _resolve_struct(self, struct):
        """Resolve what a structure declares now; the bodies of its member functions follow."""
        struct.base_classes = [
            self.resolve_text(base)
            for base in getattr(struct, "base_classes", None) or []
        ]
        aliases = getattr(struct, "type_aliases", None) or {}
        scope = ChainMap({}, self.globals)
        if aliases:
            bound = {name: self.resolve_text(text) for name, text in aliases.items()}
            struct.type_aliases = bound
            for field in ("members", "methods"):
                _substitute(getattr(struct, field, None) or [], bound, in_place=True)
        struct.members = [
            self.rewrite(member, scope) for member in struct.members or []
        ]
        for method in getattr(struct, "methods", None) or []:
            if isinstance(method, FunctionNode) and not _is_template(method):
                self._schedule(method, struct.name)

    # Functions ------------------------------------------------------------------------------------------------

    def _schedule(self, function, owner=None):
        """Resolve a function's signature now and its body later."""
        if id(function) in self.done:
            return
        self.done[id(function)] = function
        outer, self.member_scope = self.member_scope, self._static_members(owner)
        function.return_type = self.resolve_text(function.return_type)
        scope = ChainMap({}, self.globals)
        function.params = [
            self.rewrite(param, scope) for param in function.params or []
        ]
        self.member_scope = outer
        self.pending.append((function, scope.maps[0], owner))

    def _static_members(self, owner):
        """The constants that the member functions of ``owner`` name without a qualifier."""
        return StaticMembers(self, owner) if owner is not None else None

    def drain(self):
        """Resolve the bodies of the scheduled functions, and of those they instantiate."""
        while self.pending:
            function, parameters, owner = self.pending.pop()
            if owner is None and "::" in str(function.name):
                owner = function.name.rsplit("::", 1)[0]
            members = {}
            for struct in self.lineage(owner) if owner else ():
                members.setdefault("this", (struct.name, ()))
                for member in struct.members or []:
                    if isinstance(member, VariableNode):
                        found = self.declared(member.vtype, member.array_sizes)
                        members.setdefault(member.name, found)
            self.owner, self.member_scope = owner, self._static_members(owner)
            scope = ChainMap(dict(parameters), members, self.globals)
            self.function = function
            function.body = self.rewrite(function.body, scope)
        self.owner = self.member_scope = None

    def _call_name(self, call, env):
        """The name a call by plain name uses after instantiation, else ``None``."""
        name = call.name
        base, explicit = split_templated_name(name)
        if base is None:
            base, explicit = name, []
        owner, _, member = base.rpartition("::")
        if owner:
            owner = self.resolve_text(owner)
            method = self._method_instance(owner, member, explicit, call.args, env)
            return f"{owner}::{method}" if method is not None else None
        if self.owner is not None:
            method = self._method_instance(self.owner, base, explicit, call.args, env)
            if method is not None:
                return method
        templates = self.function_templates.get(base)
        if not templates:
            return None
        if not explicit and self._names_function(base, call.args, env):
            return None
        chosen = self._selected(templates, explicit, call.args, env)
        if chosen is None:
            if not explicit and base in self.functions:
                return None
            raise _Unresolved(
                f"HLSL call of function template '{source_name(templates[0])}' does not determine its template "
                "arguments"
            )
        return self.function_instance(base, *chosen)

    def _names_function(self, name, arguments, env):
        """Whether a function that is not a template takes exactly the argument types of a call."""
        actual = None
        for function in self.functions.get(name) or []:
            params = function.params or []
            if len(params) != len(arguments):
                continue
            if actual is None:
                actual = [self.types.infer(argument, env) for argument in arguments]
            if all(
                found is not None and found == self.declared(p.vtype, p.array_sizes)
                for found, p in zip(actual, params)
            ):
                return True
        return False

    def _selected(self, templates, explicit, arguments, env):
        """The ``(template, bindings)`` that a call selects, or ``None``."""
        found = []
        for template in templates:
            params = template.params or []
            required = sum(1 for p in params if getattr(p, "value", None) is None)
            if not required <= len(arguments) <= len(params):
                continue
            bindings, rank = self._call_bindings(template, explicit, arguments, env)
            if bindings is not None:
                defined = not getattr(template, "is_prototype", False)
                found.append((rank, defined, template, bindings))
        if not found:
            return None
        best = max(found, key=lambda item: item[:2])
        if any(
            item is not best
            and item[:2] == best[:2]
            and [p.vtype for p in item[2].params] != [p.vtype for p in best[2].params]
            and _signature(item) != _signature(best)
            for item in found
        ):
            raise _Unresolved(
                f"HLSL call of function template '{source_name(best[2])}' matches more than one of its overloads"
            )
        return best[2], best[3]

    def _call_bindings(self, template, explicit, arguments, env):
        """The bindings of a call and how many of its parameters are more than a bare template parameter."""
        parameters = _parameters(template)
        if len(explicit) > len(parameters):
            return None, 0
        given = {item.name: text for item, text in zip(parameters, explicit)}
        names = {parameter.name for parameter in parameters}
        deduced, rank = {}, 0
        for param, argument in zip(template.params or [], arguments):
            sizes = list(getattr(param, "array_sizes", None) or [])
            dependent = _depends(param.vtype, names) or any(
                isinstance(size, str) and _depends(size, names) for size in sizes
            )
            if param.vtype.strip() not in names:
                rank += 1
            if not dependent or not names - set(given):
                continue
            actual = self.types.infer(argument, env)
            if actual is None:
                if self._open(param, names - set(given) - set(deduced)):
                    return None, 0
                continue
            type_name, dims = actual
            if len(dims) != len(sizes):
                return None, 0
            for size, extent in zip(sizes, dims):
                if isinstance(size, str) and size.strip() in names:
                    deduced.setdefault(size.strip(), str(extent))
            found = {}
            if not self.deduce(param.vtype, type_name, names, found):
                if self._open(param, names - set(given)):
                    return None, 0
                continue
            for name, bound in found.items():
                deduced.setdefault(name, bound)
        return self.bind(parameters, explicit, deduced), rank

    @staticmethod
    def _open(param, names):
        """Whether ``param``'s type names a parameter that is not bound yet."""
        return _depends(param.vtype, names)

    def function_instance(self, base, template, bindings):
        """The name of the function that ``template`` with ``bindings`` instantiates."""
        canonical = tuple(
            bound.text if isinstance(bound, _Value) else bound
            for bound in bindings.values()
        )
        key = (id(template), canonical)
        if key in self.function_instances:
            return self.function_instances[key]
        specialization = self._function_specialization(base, template, canonical)
        if specialization is None and getattr(template, "is_prototype", False):
            raise _Unresolved(
                f"HLSL function template '{source_name(template)}' has no definition for "
                f"<{', '.join(canonical)}>"
            )
        name = self._instance_name(base, canonical)
        self.function_instances[key] = name
        if specialization is not None:
            instance = copy.deepcopy(specialization)
        else:
            instance = _substitute(template, bindings)
        instance.name = name
        instance.template_parameters = None
        self.functions[name] = [instance]
        self.new_functions.setdefault(id(template), []).append(instance)
        self._schedule(instance)
        return name

    def _function_specialization(self, base, template, canonical):
        parameters = _parameters(template)
        names = {parameter.name for parameter in parameters}
        for candidate in self.function_specializations.get(base, []):
            if getattr(candidate, "is_prototype", False):
                continue
            _, spelled = split_templated_name(candidate.name)
            params, own = template.params or [], candidate.params or []
            if len(params) != len(own):
                continue
            found = {}
            pairs = [(template.return_type, candidate.return_type)]
            pairs += [(a.vtype, b.vtype) for a, b in zip(params, own)]
            if not all(
                self.deduce(pattern, self.canonical(actual), names, found)
                for pattern, actual in pairs
            ):
                continue
            bound = self.bind(parameters, spelled or [], found)
            if bound is not None and canonical == tuple(
                item.text if isinstance(item, _Value) else item
                for item in bound.values()
            ):
                return candidate
        return None

    def _method_instance(self, owner, name, explicit, arguments, env):
        """The instance of a member function template of ``owner`` that a call selects, else ``None``."""
        found = [
            (struct, method)
            for struct, method in self._methods(owner, name)
            if _is_template(method)
        ]
        if not found:
            return None
        struct = found[0][0]
        templates = [method for holder, method in found if holder is struct]
        chosen = self._selected(templates, explicit, arguments, env)
        if chosen is None:
            raise _Unresolved(
                f"HLSL call of member function template '{struct.name}::{name}' does not determine its template "
                "arguments"
            )
        template, bindings = chosen
        canonical = tuple(
            bound.text if isinstance(bound, _Value) else bound
            for bound in bindings.values()
        )
        key = (id(template), canonical)
        if key not in self.function_instances:
            instance = _substitute(template, bindings)
            instance.name = self._instance_name(name, canonical)
            instance.template_parameters = None
            instance.is_template = False
            self.function_instances[key] = instance.name
            struct.methods.append(instance)
            self._schedule(instance, struct.name)
        return self.function_instances[key]

    # The program ----------------------------------------------------------------------------------------------

    def rewrite(self, value, env):
        """``value`` with every template it names instantiated; declarations are added to ``env``."""
        if isinstance(value, str):
            return self.resolve_text(value)
        if isinstance(value, list):
            value[:] = [self.rewrite(item, env) for item in value]
            return value
        if isinstance(value, tuple):
            return tuple(self.rewrite(item, env) for item in value)
        if not _is_node(value):
            return value
        if id(value) in self.done:
            return self.done[id(value)]
        if isinstance(value, VariableNode):
            return self._rewrite_variable(value, env)
        if isinstance(value, FunctionCallNode):
            result = self._rewrite_call(value, env)
        elif isinstance(value, MemberAccessNode):
            value.object = self.rewrite(value.object, env)
            result = value
        else:
            scope = env.new_child()
            for name, item in _fields(value):
                setattr(value, name, self.rewrite(item, scope))
            result = value
        # Keep the node itself, so that its id is not reused.
        self.done[id(value)] = result
        self.done.setdefault(id(result), result)
        self.kept.append(value)
        return result

    def _rewrite_variable(self, variable, env):
        base, arguments = split_templated_name(variable.vtype)
        alias = self.aliases.get(base) if base is not None else None
        if alias is not None and _parameters(alias) and alias.array_sizes:
            bindings = self._alias_bindings(alias, arguments)
            variable.vtype = _substitute_text(alias.alias_type, bindings)
            variable.array_sizes = list(variable.array_sizes or []) + [
                _substitute(size, bindings) for size in alias.array_sizes
            ]
        for name, item in _fields(variable):
            if name != "name":
                setattr(variable, name, self.rewrite(item, env))
        if isinstance(variable.name, str):
            env[variable.name] = self.declared(variable.vtype, variable.array_sizes)
        self.done[id(variable)] = variable
        return variable

    def _rewrite_call(self, call, env):
        call.args = [self.rewrite(argument, env) for argument in call.args]
        if isinstance(call.name, MemberAccessNode):
            callee = call.name
            callee.object = self.rewrite(callee.object, env)
            base, explicit = split_templated_name(callee.member)
            owner = self.types.value(callee.object, env)
            type_pointer_reads(call, owner)
            if owner in self.structs:
                method = self._method_instance(
                    owner, base or callee.member, explicit or [], call.args, env
                )
                if method is not None:
                    callee.member = method
                    return call
            if base is not None:
                spelled = ", ".join(self.resolve_text(item) for item in explicit)
                callee.member = f"{base}<{spelled}>"
            return call
        if not isinstance(call.name, str):
            call.name = self.rewrite(call.name, env)
            return call
        name = self._call_name(call, env)
        call.name = name if name is not None else self.resolve_text(call.name)
        if numeric_shape(call.name) is not None:
            return VectorConstructorNode(call.name, call.args)
        return call

    def run(self):
        ast = self.ast
        self.kept = []
        env = ChainMap(self.globals)
        for variable in getattr(ast, "global_variables", None) or []:
            if isinstance(variable, VariableNode) and variable.value is not None:
                if "const" in (variable.qualifiers or []):
                    value = self.constant(variable.value)
                    if value is not None:
                        self.constants[variable.name] = converted(value, variable.vtype)
        for struct in list(ast.structs or []):
            if isinstance(struct, StructNode):
                if _is_template(struct) or _specialized_arguments(struct) is not None:
                    continue
                self._resolve_struct(struct)
            self.new_structs.append(struct)
        for alias in getattr(ast, "typedefs", None) or []:
            if not _parameters(alias):
                alias.alias_type = self.resolve_text(alias.alias_type)
        ast.typedefs = [
            alias
            for alias in getattr(ast, "typedefs", None) or []
            if not _parameters(alias)
        ]
        for cbuffer in getattr(ast, "cbuffers", None) or []:
            cbuffer.members = [self.rewrite(m, env) for m in cbuffer.members or []]
        for collection in ("global_variables", "global_vars"):
            for index, node in enumerate(getattr(ast, collection, None) or []):
                getattr(ast, collection)[index] = self.rewrite(node, env)
        for functions in list(self.functions.values()):
            for function in functions:
                self._schedule(function)
        self.drain()
        ast.structs = self.new_structs
        write_pointers_as_addresses(ast, self.canonical)
        ast.functions = [
            function
            for declared in ast.functions or []
            for function in (
                # A recursive instance calls the later one.
                reversed(self.new_functions.get(id(declared), []))
                if _is_template(declared)
                else [] if _is_specialization(declared) else [declared]
            )
        ]


def _signature(item):
    """The parameter types of a selected template with its bindings, to tell a redeclaration from an overload."""
    _, _, template, bindings = item
    return [_substitute_text(param.vtype, bindings) for param in template.params or []]


def _own_name_pattern(name):
    return re.compile(rf"(?<![\w.:]){re.escape(name)}\b(?!\s*<)")


def _rename_own(value, pattern, name):
    """Give a template's own name, written without arguments, the instance's name, in place."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, str):
                value[index] = pattern.sub(name, item)
            else:
                _rename_own(item, pattern, name)
    elif _is_node(value):
        declares = isinstance(value, VariableNode)
        for field, item in _fields(value):
            if isinstance(item, str):
                if field != "member" and not (declares and field == "name"):
                    setattr(value, field, pattern.sub(name, item))
            else:
                _rename_own(item, pattern, name)


def _enumerators_as_constants(member):
    """An unnamed enumeration in a template (``enum { value = N }``) as the static constants its instances have."""
    if not isinstance(member, EnumNode) or not str(member.name).startswith(
        "AnonymousEnum_"
    ):
        return [member]
    constants, previous = [], None
    for name, value in member.members or []:
        if value is None:
            value = 0 if previous is None else BinaryOpNode(previous, "+", 1)
        constant = VariableNode("int", name, value=value)
        constant.qualifiers = ["static", "const"]
        constant.array_sizes = []
        constants.append(constant)
        previous = name
    return constants


def instantiate_templates(ast, refuse):
    """Replace ``ast``'s templates by their instances when CrossGL generics cannot express them, in place.

    ``refuse(reason)`` records an import refusal. Returns whether the program was instantiated.
    """
    if all(_parameters(function) is not None for function in ast.functions or []):
        # A library of templates has no use to instantiate them for.
        return False
    if not _needs_instances(ast):
        return False
    limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(limit, _RECURSION_LIMIT))
        _Instances(ast).run()
    except _Unresolved as error:
        refuse(str(error))
    finally:
        sys.setrecursionlimit(limit)
    return True

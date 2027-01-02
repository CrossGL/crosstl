"""Concrete functions for the CUDA and HIP templates that CrossGL's generic functions cannot stand for.

An importer writes a device function template as a CrossGL generic function (:mod:`.function_templates`). Eleven kinds
of template have no such form, and a program that used one was refused:

* a kernel template, ``template <typename T> __global__ void scale(T* d)``: CrossGL has no generic entry point. The
  program names the kernels it needs in its launches, ``scale<float><<<grid, block>>>(d)``, which host templates may
  pass on, and in explicit instantiations, ``template __global__ void scale<float>(float*);`` ([temp.explicit]);
* a template with explicit specializations, ``template <> constexpr uint32_t limit<uint32_t>()`` ([temp.expl.spec]);
* a template that takes a function, ``template <int N, load_t load>``, or a value parameter with a default;
* a template that names a limit of its parameter, ``std::numeric_limits<T>::max()``;
* a template that asks a type trait about its parameter, which :mod:`.type_traits` answers;
* a template that names a type or a value its parameter declares, ``typename H::value_type(3)`` or ``H::N``;
* a template that sizes an array by a constant it computes from a value parameter, ``constexpr int n = rows(N);``;
* a template that calls one of those with its own parameters, and one whose argument is an 8-bit floating-point type,
  which :mod:`.minifloats` rewrites by its uses;
* a template that names a class template, which :mod:`.record_templates` instantiates, and an operator between
  structures that a template defines;
* a template that is called with a pointer: SPIR-V, WGSL and HLSL output have to know the type of its elements.

:func:`instantiate_templates` instantiates these as C++ does ([temp.inst]): from every function that is not a
template it follows the calls and launches, binds the parameters from the explicit arguments, the types of the
operands ([temp.deduct.call]) and the defaults, and adds one copy of the template for each list of arguments, named
``scale_float``. A call whose arguments it cannot tell keeps its form, and so does a template that nothing calls, so
the importer treats them as before.
"""

from __future__ import annotations

import copy
import re
from contextlib import contextmanager
from dataclasses import replace

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CaseNode,
    CastNode,
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    PostfixOpNode,
    ReturnNode,
    StructNode,
    TernaryOpNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
)
from .arithmetic_types import (
    arithmetic_type,
    component_type,
    function_type,
    library_type,
    literal_type,
    promoted_type,
)
from .array_extents import (
    _UNSIGNED_WORDS,
    IntegerConstants,
    fold_integer_constant,
    integer_expression_type,
    integral_constant_declaration_value,
)
from .deduced_types import DeducedTypes
from .function_constants import member_scope, resolve_function_constants
from .function_templates import _split_top_level, template_parameters
from .integer_types import (
    LONG,
    SIZE,
    UNSIGNED,
    TypedText,
    integer_type,
    integer_type_name,
    promoted,
)
from .keyword_renames import source_identifier_names, unused_identifier_name
from .matrix_library import is_unused_library_template
from .member_templates import MemberTemplates, member_templates
from .minifloats import MINIFLOAT
from .numeric_limits import NUMERIC_LIMITS
from .parameter_packs import expanded, pack_length
from .record_reference_calls import exact_record_overload
from .record_sizes import adjusted_parameter
from .record_templates import RecordTemplates, is_record_template, strip_declarator
from .record_types import parameter_type, walk, with_anonymous_members
from .std_array_types import array_parts, extents_spelling
from .type_calls import write_type_calls
from .type_spellings import type_spelling
from .type_traits import (
    fold_traits,
    has_constexpr_branches,
    has_types,
    keep_chosen_branches,
    names_traits,
    stopping_functions,
)
from .unknown_types import names_deduced_types

__all__ = ["TypeReader", "explicit_instantiation_name", "instantiate_templates"]

_PROGRAM_LISTS = ("functions", "kernels", "statements")
_TEMPLATED = re.compile(r"\s*(?P<base>[A-Za-z_]\w*)\s*<(?P<arguments>.*)>\s*", re.S)
_INSTANTIATED = re.compile(
    r"\b(?P<base>[A-Za-z_]\w*)\s*<(?P<arguments>.*?)>\s*\(", re.S
)
_ASKED_SIZE = re.compile(r"\b(?:sizeof|alignof)\(([^()]*)\)")
_EXTENT = re.compile(r"\[\s*([^\]]*?)\s*\]")
_DECLVAL = re.compile(r"(?:::)?std::declval\s*<(.*)>", re.S)
_POINTER_END = re.compile(r"(.*)\*(?:\s*(?:const|volatile)\b)*", re.S)
_ARRAY_SUFFIX = re.compile(r"\[[^\[\]]*\]\s*$")
_TRUTH_OPERATORS = frozenset({"==", "!=", "<", ">", "<=", ">=", "&&", "||"})
_ARITHMETIC_OPERATORS = frozenset({"+", "-", "*", "/", "%", "&", "|", "^"})
_VALUE_WORDS = frozenset(
    {
        *_UNSIGNED_WORDS,
        "bool",
        "char",
        "short",
        "int",
        "long",
        "signed",
        "const",
        "ptrdiff_t",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
    }
)
# One spelling for each fundamental type, so that ``uint32_t`` finds the specialization for ``unsigned int``.
_CANONICAL = {
    "unsigned": "uint32_t",
    "unsigned int": "uint32_t",
    "uint": "uint32_t",
    "int": "int32_t",
    "signed int": "int32_t",
    "short": "int16_t",
    "short int": "int16_t",
    "unsigned short": "uint16_t",
    "ushort": "uint16_t",
    "unsigned char": "uint8_t",
    "uchar": "uint8_t",
    "signed char": "int8_t",
    "long": "int64_t",
    "unsigned long": "uint64_t",
    "size_t": "uint64_t",
    # These have the same values as the two above, and are types of their own ([basic.fundamental]).
    "long long": "long long",
    "unsigned long long": "unsigned long long",
}
# C++ allows the words of these types in any order ([dcl.type.simple]).
_INTEGER_WORDS = frozenset({"signed", "unsigned", "short", "long", "int", "char"})


def _canonical_type(text):
    """The one spelling for the fundamental type ``text``, or ``None`` for another type."""
    name = library_type(text)
    known = _CANONICAL.get(name) or (name if name != text else None)
    words = text.split()
    if known is not None or not words or not _INTEGER_WORDS.issuperset(words):
        return known
    if "char" in words:
        # ``char`` itself is a type of its own.
        return {"signed": "int8_t", "unsigned": "uint8_t"}.get(
            next((word for word in words if word != "char"), None)
        )
    if words.count("long") == 2:
        return "unsigned long long" if "unsigned" in words else "long long"
    bits = 16 if "short" in words else 64 if "long" in words else 32
    return f"{'u' if 'unsigned' in words else ''}int{bits}_t"


_TYPE_NAMES = frozenset(
    {*_CANONICAL, *_CANONICAL.values(), "float", "double", "half", "__half", "bool"}
)
# Text that names no template parameter: members and the parts of a built-in variable.
_FIXED_FIELDS = frozenset({"member", "component", "builtin_name", "op", "operator"})
_EXTENT_TEXT = re.compile(r"\[([^\[\]]*)\]")
_DECLTYPE = re.compile(r"\bdecltype\s*\(")
# How many aliases may name each other in turn.
_MAX_ALIASES = 8
_MAX_INSTANCES = 512


def explicit_instantiation_name(declaration):
    """``scale<float>`` for the text ``__global__ void scale<float>(float* d)``, or ``None``."""
    match = _INSTANTIATED.search(str(declaration))
    if match is None:
        return None
    return f"{match['base']}<{match['arguments'].strip()}>"


def instantiate_templates(program, parsed=None) -> int:
    """Add the instances that ``program`` uses of the templates described above; returns how many.

    ``parsed(source)`` gives the functions of a source text, for the expressions in ``decltype``.
    """
    return _Instances(program, parsed).run()


def _parameter(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("name") or ""), str(parameter.get("type") or "")
    return str(getattr(parameter, "name", "")), str(getattr(parameter, "vtype", ""))


def _operands(node):
    """The operands of an operator, or ``None`` for another expression."""
    if isinstance(node, BinaryOpNode):
        return [node.left, node.right]
    if isinstance(node, UnaryOpNode):
        return [node.operand]
    if isinstance(node, AssignmentNode):
        return [node.left, node.right]
    return None


def node_operator(node):
    return str(getattr(node, "op", None) or getattr(node, "operator", None) or "=")


def _is_launch(node):
    return type(node).__name__ == "KernelLaunchNode"


def _callee(node):
    """The name a call or a launch gives its callee, or ``None``."""
    if _is_launch(node):
        name = node.kernel_name
    elif isinstance(node, FunctionCallNode):
        name = node.name
    else:
        return None
    return name if isinstance(name, str) else None


def _base(name):
    match = _TEMPLATED.fullmatch(name)
    return match["base"] if match else name.strip()


def _is_kernel(function):
    return type(function).__name__ == "KernelNode"


def type_aliases(program):
    """Top-level CUDA or HIP type aliases that name a non-array type."""
    return {
        str(node.name): str(node.alias_type)
        for name in ("typedefs", "statements")
        for node in getattr(program, name, None) or []
        if isinstance(node, TypeAliasNode)
        and not template_parameters(node)
        and not getattr(node, "array_sizes", None)
        and not getattr(node, "declarator_type_suffix", "")
    }


class _Instances:
    def __init__(self, program, parsed=None):
        self.parsed = parsed
        self.program = program
        self.types = TypeReader(program)
        self.lists = [
            value
            for value in (getattr(program, name, None) for name in _PROGRAM_LISTS)
            if isinstance(value, list)
        ]
        self.functions = [
            item
            for items in self.lists
            for item in items
            if isinstance(item, FunctionNode) and isinstance(item.name, str)
        ]
        self.aliases = type_aliases(program)
        self.function_pointers = {
            name for name, text in self.aliases.items() if text.endswith("(*)")
        }
        self.constants = IntegerConstants(getattr(program, "functions", None))
        self.templates, self.special = {}, {}
        self.requested = list(getattr(program, "explicit_instantiations", None) or [])
        for item in self.functions:
            if template_parameters(item):
                self.name_parameters(item)
                if item.body is not None or item.name not in self.templates:
                    self.templates.setdefault(item.name, []).append(item)
        for item in self.functions:
            if "<" not in item.name or _base(item.name) not in self.templates:
                continue
            if item.body is not None:
                self.special.setdefault(_base(item.name), []).append(item)
                if _is_kernel(item):
                    self.requested.append(item.name)
            elif "template" in (getattr(item, "qualifiers", None) or []):
                self.requested.append(item.name)
        self.made, self.instances, self.pending = {}, {}, []
        self.expanded = {}
        self.records = RecordTemplates(program, self)
        self.members = MemberTemplates(self)
        self.trait_queries = {}
        self.stops = self.unused = frozenset()
        # The templates that share their name with a function, and those of them with a call that names no instance.
        self.shared = {
            _base(str(item.name))
            for item in self.functions
            if not template_parameters(item)
            and item.body is not None
            and "<" not in str(item.name)
        } & set(self.templates)
        self.open = set()
        self.needed = self.needed_templates()
        self.operator_templates = any(
            name.startswith("operator") for name in self.templates
        )

    @staticmethod
    def name_parameters(function):
        """Name the parameters that only a condition has, ``typename = std::enable_if_t<...>``."""
        function.template_parameters = [
            (
                item
                if item.name or item.default is None
                else replace(item, name=f"unnamed_parameter_{index}")
            )
            for index, item in enumerate(template_parameters(function))
        ]

    def asks_traits(self, function):
        # Each specialization rewrites a copy. The original declaration and
        # its default arguments are the same for all of them.
        if function not in self.trait_queries:
            self.trait_queries[function] = names_traits(
                function, template_parameters(function)
            )
        return self.trait_queries[function]

    def needed_templates(self):
        """The names of the templates that CrossGL's generic functions cannot stand for."""
        # Which of a template and a function C++ calls depends on types that CrossGL's rules do not look at.
        needed = {*self.special, *self.shared}
        for name, functions in self.templates.items():
            if any(
                _is_kernel(function) or _has_pack(function) or any(
                    i.kind == "template" for i in template_parameters(function)
                ) or any(
                    # A generic parameter of CrossGL has no type of its own: ``int`` or ``bool`` would be lost.
                    not item.is_type
                    for item in template_parameters(function)
                    if item.kind != "template" and not item.pack
                ) for function in functions
            ):
                needed.add(name)
            elif any(
                self.reads_limits(function)
                or self.asks_traits(function)
                or self.sizes_by_constants(function)
                or self.asks_for_sizes(function)
                or self.names_members(function)
                or takes_sized_arrays(function)
                or self.records.mentions(function)
                or names_deduced_types(function)
                for function in functions
            ):
                needed.add(name)
        calls = {
            name: {
                _base(callee)
                for function in functions
                for node in walk(function.body)
                for callee in [_callee(node)]
                if callee is not None
            }
            for name, functions in self.templates.items()
        }
        size = -1
        while size != len(needed):
            size = len(needed)
            needed |= {name for name, names in calls.items() if names & needed}
        return needed

    @staticmethod
    def reads_limits(function):
        """Whether ``function`` names a limit of one of its own parameters, such as ``numeric_limits<T>::max()``."""
        names = {item.name for item in template_parameters(function)}
        return any(
            names & set(re.findall(r"\w+", match["type"]))
            for node in walk(function.body)
            for value in vars(node).values()
            for text in (value if isinstance(value, list) else [value])
            if isinstance(text, str) and "numeric_limits" in text
            for match in NUMERIC_LIMITS.finditer(text)
        )

    @staticmethod
    def asks_for_sizes(function):
        """Whether ``function`` asks for the size of one of its own parameters, ``sizeof(T)``, or of a value of it."""
        names = {item.name for item in template_parameters(function) if item.is_type}
        names |= {
            name
            for name, vtype in map(_parameter, function.params or [])
            if names & set(re.findall(r"\w+", vtype))
        }
        asked = []
        for node in walk(function.body):
            if isinstance(node, FunctionCallNode) and node.name in (
                "sizeof",
                "alignof",
            ):
                asked += [arg for arg in node.args or [] if isinstance(arg, str)]
            # The extent of an array is a text: ``char rest[16 - sizeof(T)];``.
            asked += _ASKED_SIZE.findall(str(getattr(node, "vtype", "")))
        return any(names & set(re.findall(r"\w+", text)) for text in asked)

    @staticmethod
    def names_members(function):
        """Whether ``function`` names a type or a value that one of its own parameters declares: ``T::value_type``."""
        names = {item.name for item in template_parameters(function) if item.is_type}
        return any(
            names & set(re.findall(r"(?<![\w:])(\w+)\s*::", text))
            for node in walk(function)
            for value in vars(node).values()
            for text in (value if isinstance(value, list) else [value])
            if isinstance(text, str) and "::" in text
        )

    def sizes_by_constants(self, function):
        """Whether ``function`` sizes an array by a constant of its own that its value parameters give a value.

        ``constexpr int rows = rows_for(N); float t[rows];`` has an extent in a copy for one ``N`` only.
        """
        nodes = [node for node in walk(function.body) if hasattr(node, "vtype")]
        words = {
            str(node.name)
            for node in nodes
            if "constexpr" in (getattr(node, "qualifiers", None) or [])
            or {"const", "constexpr"} & set(str(node.vtype).split())
        }
        open_names = {
            str(node.name)
            for node in nodes
            if str(node.name) in words
            and getattr(node, "value", None) is not None
            and fold_integer_constant(node.value, self.constants) is None
        }
        open_names |= {name for name, item in self.constants.functions.items() if item}
        return any(
            open_names & set(re.findall(r"[A-Za-z_]\w*", extent))
            for node in nodes
            for extent in re.findall(r"\[([^\]]*)\]", str(node.vtype))
        )

    def run(self):
        if not self.templates and not self.has_records():
            for function in self.functions:
                self.records.rewrite(function)
            return 0
        self.taken = set(source_identifier_names(self.program))
        self.stops = stopping_functions(self.functions)
        self.stops &= self.taken
        # DeducedTypes.rewrite handles decltype and auto pointer casts. Template
        # arguments can introduce either spelling, so check the entire program.
        self.deduced = self.parsed is not None and not self.taken.isdisjoint(
            ("auto", "decltype")
        )
        if self.has_records():
            self.name_records()
        for name in self.requested:
            match = _TEMPLATED.fullmatch(name)
            if match is not None and match["base"] in self.needed:
                self.instance(match["base"], self.explicit(match), [], None)
        for function in self.functions:
            if not template_parameters(function) and (
                function.body is not None or self.records.active
            ):
                self.rewrite(function)
        while self.pending:
            self.rewrite(self.pending.pop(0))
        self.unused = self.unused_templates()
        for items in self.lists:
            items[:] = [
                kept
                for item in items
                for kept in self.kept(item)
                if not self.is_explicit_instantiation(kept)
            ]
        self.records.place()
        return len(self.made) + len(self.records.instances)

    def has_records(self):
        """Whether the program has class templates or structures that declare types."""
        return self.records.pattern is not None or any(
            isinstance(item, StructNode)
            and (
                getattr(item, "member_types", None)
                or member_templates(item)
                or any(isinstance(m, TypeAliasNode) for m in item.members or [])
            )
            for items in self.records.lists
            for item in items
        )

    def name_records(self):
        """Name the instances of class templates in everything but the functions, which :meth:`rewrite` handles."""
        for items in self.records.lists:
            for item in items:
                value = integral_constant_declaration_value(item, self.constants)
                if value is not None and isinstance(item.name, str):
                    self.constants.declare(item.name, value)
        for items in self.records.lists:
            for item in items:
                if (
                    isinstance(item, FunctionNode)
                    or is_record_template(item)
                    or template_parameters(item)
                ):
                    continue
                if isinstance(item, StructNode):
                    self.records.declare_types(item)
                self.records.rewrite(item)
                self.pending.extend(self.member_functions(item))
        self.aliases = {
            name: self.records.resolve(text) for name, text in self.aliases.items()
        }
        self.types = TypeReader(self.program)
        self.types.aliases = self.aliases
        for items in self.records.lists:
            for item in items:
                self.own(item)
                if isinstance(item, StructNode) and not is_record_template(item):
                    self.members.declare(item)
        for item in self.records.instances:
            self.types.add_record(item)
            self.own(item)
            self.members.declare(item)

    def own(self, record):
        """Tell the type reader which structure the names in the member functions of ``record`` belong to."""
        for function in self.member_functions(record):
            self.types.owners[id(function)] = (function, str(record.name))

    @staticmethod
    def member_functions(record):
        """The member functions with a body of the structure ``record``, however its parser keeps them."""
        if not isinstance(record, StructNode):
            return []
        return [
            item
            for field in (
                "members",
                "methods",
                "static_methods",
                "constructors",
                "conversions",
                "friends",
            )
            for item in getattr(record, field, None) or []
            if isinstance(item, FunctionNode)
            and item.body is not None
            and not template_parameters(item)
        ]

    def added(self, record):
        """Take in a new instance of a class template."""
        self.types.add_record(record)
        self.own(record)
        self.members.declare(record)
        self.pending.extend(self.member_functions(record))

    def add_member(self, record, function):
        """Take in a member function made from a member template of ``record``."""
        self.types.add_record(record)
        self.types.owners[id(function)] = (function, str(record.name))
        self.pending.append(function)

    substitute = staticmethod(lambda node, bound: _substitute(node, bound))

    def keep_value_types(self, node, template, bound):
        _keep_value_types(node, template, bound, self.aliases)

    replace_words = staticmethod(lambda text, bound: _replace_words(text, bound))

    def unused_templates(self):
        """The names of the templates that no kernel reaches and that CrossGL's generic functions cannot stand for.

        C++ never compiles one ([temp.inst]p4). A file without kernels may be a library, which keeps them, and a
        kernel template that is not ``static`` may be what the host asks for.
        """
        idle = {
            name
            for name in self.needed
            if not any(
                id(item) in self.instances for item in self.templates.get(name, ())
            )
        }
        functions = [f for made in self.instances.values() for f in made]
        functions += [
            f
            for f in self.functions
            if not template_parameters(f)
            or (_is_kernel(f) and "static" not in (f.qualifiers or []))
        ]
        idle -= {_base(str(f.name)) for f in functions}
        if not idle or not any(_is_kernel(f) and f.body is not None for f in functions):
            return frozenset()
        named = set(source_identifier_names(functions))
        named |= source_identifier_names(
            [
                item
                for items in self.lists
                for item in items
                if not isinstance(item, FunctionNode)
            ]
        )
        found = set()
        while named - found:
            found |= named
            named = {
                name
                for other in found & set(self.templates)
                for item in self.templates[other]
                for name in source_identifier_names(item.body)
            }
        return idle - found

    def kept(self, item):
        """What takes the place of ``item``: its instances, after itself when it stays a template of CrossGL's own."""
        made = self.instances.get(id(item))
        base = _base(str(getattr(item, "name", "")))
        if made is None:
            unused = template_parameters(item) and (
                base in self.unused
                or base in self.shared - self.open
                or is_unused_library_template(item, self.functions)
            )
            return [] if unused else [item]
        return made if base in self.needed - self.open else [item, *made]

    def is_explicit_instantiation(self, item):
        return (
            isinstance(item, FunctionNode)
            and item.body is None
            and "template" in (getattr(item, "qualifiers", None) or [])
            and _base(str(item.name)) in self.needed
        )

    def rewrite(self, function):
        """Name the instance in each call and launch of ``function`` that takes one."""
        self.constants.push()
        try:
            self.declare_locals(function)
            if self.stops or has_constexpr_branches(function):
                keep_chosen_branches(function, self.constants, self.stops)
            if self.deduced:
                DeducedTypes(self.types, self.parsed).rewrite(function)
            self.records.rewrite(function)
            resolve_function_constants(
                function, self.function_pointers, self.records.instances, self.callback
            )
            records = self.records.active or bool(self.members.records)
            for node in walk(function.body, operands_first=records):
                if hasattr(node, "vtype") and (records or _is_made_of_values(node)):
                    self.deduce_auto(node, function)
                if records:
                    if self.operator_templates:
                        self.rewrite_operator(node, function)
                if isinstance(node, FunctionCallNode):
                    if self.members.records:
                        self.members.rewrite_call(node, function)
                    self.rewrite_call(node, function)
                elif _is_launch(node):
                    self.rewrite_call(node, function)
        finally:
            self.constants.pop()

    def declare_locals(self, function):
        """Record the integral constants of ``function``, which its template arguments may name (``f<rows>(x)``)."""
        values = {}
        for parameter in function.params or []:
            values[_parameter(parameter)[0]] = None
        for node in walk(function.body):
            if not hasattr(node, "vtype") or not isinstance(node.name, str):
                continue
            value = integral_constant_declaration_value(node, self.constants)
            # The walk does not follow blocks: a name declared again with another value is not known.
            if node.name in values and values[node.name] != value:
                value = None
            values[node.name] = value
            self.constants.declare(node.name, value)
        for name in values:
            self.constants.declare(name, values[name])

    def callback(self, target, calls, owner):
        """The function named by taking its address, independent of the types at later calls."""
        match = _TEMPLATED.fullmatch(target)
        if not match or len(self.templates.get(match["base"], ())) != 1:
            return None
        template = self.templates[match["base"]][0]
        given = self.explicit(match)
        if (
            _has_pack(template)
            or _is_kernel(template)
            or len(given) != len(template_parameters(template))
            or any(len(call.args or []) != len(template.params or []) for call in calls)
        ):
            return None
        scope = self.constants if owner is None else member_scope(self.constants, owner)
        with self.constant_scope(scope):
            return self.instance(match["base"], given, [], None)

    @contextmanager
    def constant_scope(self, scope):
        """Use the declaration's integral constants until the specialization is complete."""
        previous, self.constants = self.constants, scope
        try:
            yield
        finally:
            self.constants = previous

    def rewrite_call(self, node, function):
        name = _callee(node)
        base = None if name is None else _base(name)
        if base not in self.templates:
            return
        match = _TEMPLATED.fullmatch(name)
        if (
            not match
            and self.types.members
            and exact_record_overload(node, function, self.types)
        ):
            return
        given = self.explicit(match) if match else []
        arguments = node.args or []
        types = [self.types.type_of(item, function) for item in arguments]
        if (
            base not in self.needed
            and not self.takes_minifloat([*given, *types])
            and not any(_pointee(item) for item in types)
            and not self.takes_record([*given, *types])
        ):
            return
        if not match and self.takes_plain_function(base, types):
            return
        made = self.instance(base, given, arguments, function)
        if made is not None:
            setattr(node, "kernel_name" if _is_launch(node) else "name", made)
        elif base in self.shared and (
            None in types
            or any(
                self.bind(item, given, arguments, function) is not None
                for item in self.templates[base]
            )
        ):
            self.open.add(base)

    def takes_plain_function(self, name, types):
        """Whether a function that is no template takes arguments of ``types`` as well as the templates ``name`` do.

        C++ then calls that function ([over.match.best]p2).
        """
        if None in types:
            return False
        given = [self.unqualified(item) for item in types]
        general = [
            [self.unqualified(parameter_type(item)) for item in template.params or []]
            for template in self.templates[name]
        ]
        for function in self.types.functions.get(name, ()):
            declared = [
                self.unqualified(parameter_type(item)) for item in function.params or []
            ]
            if template_parameters(function) or len(declared) != len(given):
                continue
            if all(
                own == passed
                or all(len(other) > index and other[index] == own for other in general)
                or (
                    own == f"const {passed}"
                    and all(other[index].startswith("const ") for other in general)
                )
                for index, (own, passed) in enumerate(zip(declared, given))
            ):
                return True
        return False

    def unqualified(self, text):
        """The type ``text`` of a parameter or an argument without its reference and the ``const`` of the value.

        An array is passed as a pointer to its first element.
        """
        text = re.sub(r"\[[^\]]*\]", "*", str(text), count=1)
        text = " ".join(str(text).replace("&", " ").replace("*", " * ").split())
        base, star, rest = text.partition("*")
        base = base.strip()
        if not star:
            return self.canonical(base.removeprefix("const ").strip())
        const = "const " if re.search(r"\bconst\b", base) else ""
        element = self.canonical(re.sub(r"\bconst\b", "", base).strip())
        return f"{const}{element} *{rest.replace('const', '').replace(' ', '')}"

    def takes_record(self, types):
        """Whether one of ``types`` is made from a class template or has member functions, which no generic calls."""
        names = {strip_declarator(str(item))[0] for item in types if item is not None}
        return any(
            name in self.records.origins or self.types.methods.get(name)
            for name in names
        )

    def deduce_auto(self, node, function):
        """Name the structure that ``auto c = a + b;`` declares, which later calls take."""
        if "auto" in str(getattr(node, "vtype", "")).split() and "value" in vars(node):
            text = self.types.initializer_type(node, function)
            if text is not None and not self.is_open_constant(node, function):
                node.vtype = re.sub(r"\bauto\b", text, str(node.vtype))

    def is_open_constant(self, node, function):
        """Whether the constant ``node`` takes its type from a choice ``c ? a : b`` with an arm of an unknown type.

        A ``static_assert`` depends on that type. The importers know the scopes of the names in the arms.
        """
        words = {*str(node.vtype).split(), *(getattr(node, "qualifiers", None) or ())}
        if not words & {"const", "constexpr"} and not _is_made_of_values(node):
            return False
        return any(
            isinstance(item, TernaryOpNode)
            and arithmetic_type(
                self.types.type_of(item.true_expr, function),
                self.types.type_of(item.false_expr, function),
            )
            is None
            for item in walk(node.value)
        )

    def rewrite_operator(self, node, function):
        """Instantiate the operator template that ``node`` uses between structures."""
        operands = _operands(node)
        name = None if operands is None else f"operator{node_operator(node)}"
        if name in self.templates and self.takes_record(
            [self.types.type_of(item, function) for item in operands]
        ):
            self.instance(name, [], operands, function)

    @staticmethod
    def takes_minifloat(types):
        return any(MINIFLOAT.search(str(item)) for item in types)

    def explicit(self, match):
        return [text.strip() for text in _split_top_level(match["arguments"])]

    # Instances ---------------------------------------------------------------------------------------------------
    def instance(self, name, given, arguments, caller):
        """The name of the instance of the template ``name`` that a call takes, or ``None`` when it is not known."""
        candidates = [
            item
            for item in self.templates[name]
            if (caller is None or len(item.params or []) == len(arguments))
            and not _has_pack(item)
        ] or self.expansions(name, given, arguments)
        found = [
            (item, bound)
            for item in candidates
            for bound in [self.bind(item, given, arguments, caller)]
            if bound is not None and self.is_viable(item, bound)
        ]
        if len(found) != 1 or (
            len(candidates) != 1
            and not self.records.active
            and not any(map(self.asks_traits, candidates))
        ):
            return None
        template, bound = found[0]
        key = (name, len(template.params or []), tuple(map(self.canonical, bound)))
        if len(candidates) != 1:
            key = (*key, id(template))
        if key in self.made:
            return self.made[key]
        if len(self.made) >= _MAX_INSTANCES:
            return None
        special = self.specialization(name, bound)
        if special is None and template.body is None:
            return None
        told = [
            value
            for item, value in zip(template_parameters(template), bound)
            if not item.name.startswith("unnamed_parameter_")
        ]
        spelled = re.sub(r"\W+", "_", "_".join([name, *told])).strip("_")
        if re.match(r"operator\s*\W", name):
            # Operators are found by the types of their operands.
            spelled = name
        elif spelled in self.taken:
            spelled = unused_identifier_name(spelled, self.taken)
        self.taken.add(spelled)
        self.made[key] = spelled
        if special is not None:
            special.name = spelled
            return spelled
        clone = _copy_template(template)
        clone.name, clone.template_parameters = spelled, None
        if not _is_kernel(clone):
            # Like its template, an instance is emitted only where the unit uses it.
            clone.qualifiers = [*(clone.qualifiers or []), "inline"]
        names = [item.name for item in template_parameters(template)]
        values = dict(zip(names, bound))
        self.keep_value_types(clone, template, values)
        _substitute(clone, values)
        self.keep_arrays(clone, template, values, arguments, caller)
        write_type_calls(clone)
        # Arguments have been substituted. The unqualified names left in
        # the signature are looked up where the function was declared.
        with self.constant_scope(self.records.declaration_constants):
            if self.asks_traits(template):
                fold_traits(
                    clone, self.canonical, self.constants, self.types.named_in(clone)
                )
                keep_chosen_branches(clone, self.constants)
            if _is_kernel(clone):
                self.drop_inactive_guard(clone)
            self.records.rewrite(clone.params)
            if self.deduced:
                DeducedTypes(self.types, self.parsed).rewrite(clone)
            clone.return_type = self.records.resolve(
                self.types.returned_type(clone) or str(clone.return_type)
            )
        self.types.functions.setdefault(spelled, []).append(clone)
        self.instances.setdefault(id(template), []).append(clone)
        self.pending.append(clone)
        return spelled

    def keep_arrays(self, clone, template, bound, arguments, caller):
        """Declare the parameters that take an array as a pointer as ``short x[3]``, another spelling of ``short *x``.

        :mod:`.array_parameters` reads from it that the function gets a whole array. A reference keeps the pointer type:
        ``T &x`` refers to the caller's pointer.
        """
        for own, declared, argument in zip(
            clone.params or [], template.params or [], arguments
        ):
            words = _type_words(_parameter(declared)[1])
            given = _array_object(self.types.type_of(argument, caller) or "")
            if (
                len(words) == 1
                and words[0] in bound
                and (pointer := adjusted_parameter(given)) != given
                and _type_words(pointer) == _type_words(bound[words[0]])
            ):
                if isinstance(own, dict):
                    own["type"] = given
                else:
                    own.vtype = given

    def drop_inactive_guard(self, kernel):
        """Remove an initial early return only when this specialization cannot take it.

        Device kernels often diagnose unsupported launch shapes with a string argument.
        A dead call would impose an address space on the string even for valid shapes.
        """
        if not isinstance(kernel.body, list) or not kernel.body:
            return
        guard = kernel.body[0]
        if (
            not isinstance(guard, IfNode)
            or getattr(guard, "is_constexpr", False)
            or guard.if_chain
            or guard.else_if_chain
            or guard.else_body
            or not isinstance(guard.if_body, list)
            or not guard.if_body
            or not isinstance(guard.if_body[-1], ReturnNode)
            or guard.if_body[-1].value is not None
        ):
            return
        parameters = {_parameter(item)[0] for item in kernel.params or []}
        constants = IntegerConstants()

        def known(node, names=None):
            # Keep intermediate values non-negative and in range for int. The array
            # extent evaluator alone does not model overflow or overload resolution.
            if isinstance(node, str):
                if names is not None and node in names:
                    return True
                return (
                    bool(re.fullmatch(r"0|[1-9][0-9]{0,9}", node)) and int(node) < 2**31
                )
            if isinstance(node, BinaryOpNode):
                return (
                    (node.op in _TRUTH_OPERATORS or node.op == "%")
                    and known(node.left, names)
                    and known(node.right, names)
                )
            if isinstance(node, TernaryOpNode):
                return all(
                    known(part, names)
                    for part in (node.condition, node.true_expr, node.false_expr)
                )
            if names is not None or not isinstance(node, FunctionCallNode):
                return False
            name = node.name
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or name in parameters
            ):
                return False
            helpers = self.types.functions.get(name, ())
            if len(helpers) != 1:
                return False
            helper = helpers[0]
            if (
                template_parameters(helper)
                or not {"constexpr", "__device__"}.issubset(helper.qualifiers or [])
                or str(helper.return_type) != "int"
                or not isinstance(helper.body, list)
                or len(helper.body) != 1
                or not isinstance(helper.body[0], ReturnNode)
            ):
                return False
            params = list(map(_parameter, helper.params or []))
            if len(params) != len(node.args or []) or any(
                kind not in ("int", "const int") for _, kind in params
            ):
                return False
            for item in helper.params or []:
                qualifiers = (
                    item.get("qualifiers")
                    if isinstance(item, dict)
                    else getattr(item, "qualifiers", None)
                )
                if "volatile" in (qualifiers or []):
                    return False
            if not known(helper.body[0].value, {key for key, _ in params}):
                return False
            # Evaluate only the checked helpers, normalizing HIP's dictionary parameters.
            if any(isinstance(item, dict) for item in helper.params or []):
                helper = copy.copy(helper)
                helper.params = [VariableNode(kind, key) for key, kind in params]
            constants.functions[name] = helper
            return all(known(arg) for arg in node.args or [])

        try:
            if not known(guard.condition):
                return
        except RecursionError:
            return
        result = fold_integer_constant(guard.condition, constants)
        if result is not None and not result[0]:
            del kernel.body[0]

    def is_viable(self, template, bound):
        """Whether the declaration of ``template`` has a type for every ``std::enable_if`` ([temp.deduct]p8)."""
        parameters = template_parameters(template)
        values = {item.name: text for item, text in zip(parameters, bound)}
        texts = [str(template.return_type), *(str(item.kind) for item in parameters)]
        texts += [str(item.default) for item in parameters if item.default is not None]
        texts += [_parameter(item)[1] for item in template.params or []]
        return has_types(
            [_replace_words(text, values) for text in texts],
            self.canonical,
            self.constants,
        )

    def expansions(self, name, given, arguments):
        """The templates ``name`` with a parameter pack, written for as many elements as a call gives."""
        made = []
        for item in filter(_has_pack, self.templates[name]):
            for written in self.written_out(item, given, arguments):
                self.instances.setdefault(
                    id(written), self.instances.setdefault(id(item), [])
                )
                made.append(written)
        return made

    def written_out(self, item, given, arguments):
        """The template ``item`` alone, or where it has a parameter pack what stands for it in a call, if anything."""
        if not _has_pack(item):
            return [item]
        count = pack_length(item, given, arguments)
        if count is None or self.parsed is None:
            return []
        key = id(item), count
        if key not in self.expanded:
            self.expanded[key] = expanded(item, count, self.parsed)
        return [self.expanded[key]] if self.expanded[key] is not None else []

    def specialization(self, name, bound):
        wanted = list(map(self.canonical, bound))
        for item in self.special.get(name, ()):
            match = _TEMPLATED.fullmatch(item.name)
            if match and list(map(self.canonical, self.explicit(match))) == wanted:
                return item
        return None

    def canonical(self, text):
        for _level in range(8):
            if text not in self.aliases:
                break
            text = self.aliases[text]
        text = re.sub(r"\s*::\s*", "::", " ".join(text.split()))
        canonical = _canonical_type(text)
        return text if canonical is None else canonical

    def bind(self, template, given, arguments, caller):
        """The text of each argument of ``template``, or ``None`` when one is not known."""
        parameters = template_parameters(template)
        if len(given) > len(parameters) or any(
            item.pack or not item.name for item in parameters
        ):
            return None
        bound = {item.name: text for item, text in zip(parameters, given)}
        deduced = {}
        types = {item.name for item in parameters if item.is_type}
        for parameter, argument in zip(template.params or [], arguments):
            declared = _parameter(parameter)[1]
            if self.records.active:
                pairs = self.records.deduce(
                    template, declared, self.types.argument_type(argument, caller)
                )
                if pairs is False:
                    return None
                for name, value in pairs or ():
                    if self.canonical(
                        deduced.setdefault(name, value)
                    ) != self.canonical(value):
                        return None
                    types.add(name)
                if pairs is not None:
                    continue
            pairs = _array_arguments(
                declared, self.types.argument_type(argument, caller)
            )
            if pairs is not None:
                own = {item.name for item in parameters}
                pairs = {name: pairs[name] for name in own & set(pairs)}
                for name, value in pairs.items():
                    if name not in bound and self.canonical(
                        deduced.setdefault(name, value)
                    ) != self.canonical(value):
                        return None
                types |= set(pairs)
                continue
            name, value = self.deduce(declared, argument, caller)
            if name in types and name not in bound and value is not None:
                if self.canonical(deduced.setdefault(name, value)) != self.canonical(
                    value
                ):
                    return None
        bound.update({name: text for name, text in deduced.items() if name in types})
        result = []
        for item in parameters:
            text = bound.get(item.name)
            if text is None and item.default is not None:
                text = _replace_words(item.default, bound)
            if text is None:
                return None
            if not item.is_type and item.kind != "template":
                text = self.value(item, text)
            bound[item.name] = text
            result.append(text)
        return result

    def value(self, parameter, text):
        match = _TEMPLATED.fullmatch(text)
        if match is not None and match["base"] in self.templates:
            # A function template as the argument, ``load<4>``.
            made = self.instance(match["base"], self.explicit(match), [], None)
            return text if made is None else made
        folded = fold_integer_constant(text, self.constants)
        if folded is None or not set(parameter.kind.split()) <= _VALUE_WORDS:
            return text
        if "bool" in parameter.kind.split():
            return "true" if folded[0] else "false"
        unsigned = set(parameter.kind.split()) & _UNSIGNED_WORDS
        return f"{folded[0]}{'u' if unsigned else ''}"

    # Deduction ---------------------------------------------------------------------------------------------------
    def deduce(self, declared, argument, caller):
        """``("T", "float")`` for a parameter ``const T*`` and an argument of type ``float*``."""
        words = _type_words(declared)
        levels = words.count("*")
        names = [word for word in words if word not in ("*", "&", "&&")]
        if len(names) != 1:
            return None, None
        text = self.types.argument_type(argument, caller) or ""
        if not levels:
            if "&" not in words and "&&" not in words:
                # A parameter by value is a pointer to the first element ([temp.deduct.call]p2).
                text = adjusted_parameter(_array_object(text))
            if "(*)" in text:
                return names[0], text
            if "*" in text:
                # What it points to stays ``const``, the pointer itself doesn't.
                constant = "const " if "const" in text.partition("*")[0].split() else ""
                given = [item for item in _type_words(text) if item not in ("&", "&&")]
                return names[0], constant + " ".join(given)
        if levels and "*" not in text and _pointee(text) is not None:
            text = f"{_pointee(text)} *"  # an array decays ([temp.deduct.call]p2)
        given = _type_words(text)
        if given.count("*") < levels:
            return None, None
        given = [word for word in given if word not in ("&", "&&")]
        return names[0], " ".join(given[: len(given) - levels]) or None


def _array_object(text):
    """The type of the object that ``text`` refers to: ``short[3]`` for ``short (&)[3]``."""
    return re.sub(r"\(\s*&&?\s*\)|&&?", "", text).strip()


def takes_sized_arrays(function):
    """Whether a value parameter of ``function`` is the size of an array it takes: ``const T (&values)[N]``."""
    values = {item.name for item in template_parameters(function) if not item.is_type}
    return any(
        values & set(re.findall(r"[A-Za-z_]\w*", extent))
        for parameter in function.params or []
        for extent in _EXTENT.findall(_array_spelling(_parameter(parameter)[1]))
    )


def _array_spelling(text):
    """``text``, or ``T[N]`` where it is the type ``std::array<T, N>``."""
    whole = " ".join(_record_words(text))
    spelled = extents_spelling(whole)
    return text if spelled == whole else spelled


def _array_arguments(declared, given):
    """``{"T": "float", "N": "8"}`` for a parameter ``const T (&)[N]`` and an argument of type ``float[8]``.

    ``None`` where the parameter takes no array by reference and no pointer to one ([temp.deduct.type]p8), or where
    the argument is no such array.
    """
    spelled = _array_spelling(declared)
    if spelled != declared:
        # ``std::array<T, N>`` takes such an array only, by value or by reference.
        if _array_spelling(given or "") == (given or ""):
            return None
        declared, given = f"{spelled} &", _array_spelling(given)
    is_pointer = "(*)" in declared.replace(" ", "")
    if "[" not in declared or not (is_pointer or "&" in declared):
        return None
    extents = _EXTENT.findall(declared)
    found = _EXTENT.findall(given or "")
    if is_pointer and "(" not in (given or ""):
        found = found[1:]  # An array of arrays decays to a pointer to its first one.
    base, element = (
        [
            word
            for word in _type_words(_EXTENT.sub("", text or ""))
            if word not in ("&", "&&", "(", ")", "(*)")
        ]
        for text in (declared, given)
    )
    if len(extents) != len(found) or not element:
        return None
    pairs = {name: size for name, size in zip(extents, found) if name.isidentifier()}
    if len(base) == 1 and base[0].isidentifier():
        pairs[base[0]] = " ".join(element)
    return pairs


# The macros of <math.h>.
# The OpenCL C parser keeps the address space in front of a type, in the spelling of CUDA.
_OPENCL_SPACES = frozenset(
    ("__global__", "__shared__", "__constant__", "__private__", "__device__")
)
_DOUBLE_CONSTANTS = frozenset(
    "M_E M_LOG2E M_LOG10E M_LN2 M_LN10 M_PI M_PI_2 M_PI_4 M_1_PI M_2_PI M_2_SQRTPI M_SQRT2 M_SQRT1_2".split()
)


def global_types(program):
    """The type of each variable and unscoped enumerator that ``program`` declares outside its functions."""
    found = {}
    for name in ("global_variables", "statements", "structs"):
        for item in getattr(program, name, None) or []:
            if isinstance(item, VariableNode):
                found[str(item.name)] = str(item.vtype)
            elif isinstance(item, EnumNode) and not getattr(item, "is_scoped", False):
                found.update((str(member), "int") for member, _value in item.members)
    return found


class TypeReader:
    """The source types of expressions, as the parser kept them in declarations."""

    def __init__(self, program):
        self.functions, self.members, self.methods = {}, {}, {}
        self._declarations, self._deducing = {}, set()
        self.aliases, self.owners, self._local_types = {}, {}, {}
        # The declarations that :attr:`place` sees, for the last one asked about.
        self._seen = (None, {})
        # The aliases of the program, and those of its structures as ``Block::Value``.
        self.named_types = {
            str(node.name): node
            for name in ("typedefs", "statements")
            for node in getattr(program, name, None) or []
            if isinstance(node, TypeAliasNode)
        }
        # What DeducedTypes looks up besides: variables of the program, enumerators, and the declaration it rewrites.
        self.variables, self.enumerators, self.integers = {}, {}, {}
        self.place = None
        # What tells the types of names where a walk of the program is, with ``variable_type`` and ``plain_type``.
        self.names = None
        for name in (*_PROGRAM_LISTS, "structs"):
            for item in getattr(program, name, None) or []:
                if isinstance(item, FunctionNode):
                    self.functions.setdefault(str(item.name), []).append(item)
                elif isinstance(item, StructNode):
                    self.add_record(item)
        self.global_types = global_types(program)

    @staticmethod
    def canonical(text):
        """One spelling for the type ``text``, to compare types with."""
        text = re.sub(r"\s*::\s*", "::", " ".join(text.split()))
        return _canonical_type(text) or text

    def is_type_name(self, text):
        """Whether ``text`` is the name of a type."""
        return text in _TYPE_NAMES or text in self.members or text == "char"

    def add_record(self, record):
        """Know the members and member functions of the structure ``record``."""
        members = getattr(record, "members", None) or []
        for item in [*(getattr(record, "member_types", None) or []), *members]:
            if isinstance(item, TypeAliasNode):
                self.named_types[f"{record.name}::{item.name}"] = item
        self.members[str(record.name)] = with_anonymous_members(
            dict(map(_parameter, members)), self.members
        )
        methods = self.methods[str(record.name)] = {}
        for item in [
            *members,
            *(getattr(record, "methods", None) or []),
            *(getattr(record, "static_methods", None) or []),
        ]:
            if isinstance(item, FunctionNode) and not template_parameters(item):
                methods.setdefault(str(item.name), []).append(item)

    def add_enumeration(self, node):
        """Know the enumerators of ``node``, and what they are promoted to."""
        kind = str(node.name or "")
        if not kind:
            return
        scoped = getattr(node, "is_scoped", False)
        if not scoped:
            self.integers[kind] = promoted_type(
                getattr(node, "underlying_type", None) or "int"
            )
        for member in node.members or ():
            name = str(member[0] if isinstance(member, (list, tuple)) else member)
            self.enumerators[f"{kind}::{name}"] = kind
            if not scoped:
                self.enumerators[name] = kind

    def owner_of(self, function):
        """The structure that has the member function ``function``, or ``None``."""
        known = self.owners.get(id(function))
        return known[1] if known is not None else None

    def method_result(self, owner, name, count):
        """The type that the member function ``name`` of the structure ``owner`` returns, or ``None``."""
        words = _type_words(owner or "")
        results = {
            strip_declarator(str(item.return_type).replace("&", ""))[0]
            for item in self.methods.get(words[0] if words else "", {}).get(name, ())
            if len(item.params or []) == count and "*" not in str(item.return_type)
        }
        return results.pop() if len(results) == 1 else None

    def overload_type(self, node, caller):
        """The type as declared that the function called by ``node`` returns, or ``None`` for an operator of the language."""
        if isinstance(node, FunctionCallNode):
            if not isinstance(node.name, MemberAccessNode):
                return self.type_of(node, caller)
            owner = self.type_of(node.name.object, caller)
            name, count = str(node.name.member), len(node.args or [])
        elif isinstance(node, ArrayAccessNode):
            owner, name, count = self.type_of(node.array, caller), "operator[]", 1
        else:
            owner = self.type_of(node.operand, caller)
            name, count = f"operator{node_operator(node)}", 0
        words = _type_words(owner or "")
        if "*" in words[1:]:
            return None
        results = {
            str(item.return_type)
            for item in self.methods.get(words[0] if words else "", {}).get(name, ())
            if len(item.params or []) == count
        }
        return min(results, key=lambda text: "const" in text, default=None)

    def operator_result(self, node, types):
        """The type of an operator on structures, or ``None`` when no structure is an operand."""
        if not self.members or not any(
            (words := _type_words(text or "")) and words[0] in self.members
            for text in types
        ):
            return None
        name = f"operator{node_operator(node)}"
        found = self.method_result(types[0], name, len(types) - 1)
        if found is not None:
            return found
        wanted = [_record_words(text) for text in types]
        results = {
            _record_words(item.return_type)[0]
            for item in self.functions.get(name, ())
            if not template_parameters(item)
            and _record_words(item.return_type)
            and [_record_words(_parameter(part)[1]) for part in item.params or []]
            == wanted
        }
        return results.pop() if len(results) == 1 else None

    def type_of(self, node, caller):
        """The type of the operand ``node`` in ``caller``, or ``None``."""
        if isinstance(node, TypedText):
            return node.vtype
        if isinstance(node, str):
            text = node.strip()
            return (
                literal_type(text)
                or self.declared_type(text, caller)
                or self.enumerators.get(text)
                or self.global_type(text, caller)
                or ("double" if text in _DOUBLE_CONSTANTS else None)
            )
        if isinstance(node, CastNode):
            return str(node.target_type)
        if isinstance(node, ArrayAccessNode):
            array = self.type_of(node.array, caller)
            return _pointee(array) or self.method_result(array, "operator[]", 1)
        if isinstance(node, MemberAccessNode):
            owner = _type_words(self.type_of(node.object, caller) or "")
            name = owner[0] if owner else ""
            if name in self.members:
                return self.members[name].get(str(node.member))
            return component_type(name, str(node.member)) if len(owner) == 1 else None
        if isinstance(node, TernaryOpNode):
            return self.common_type(node.true_expr, node.false_expr, caller)
        if isinstance(node, AssignmentNode):
            return self.argument_type(node.left, caller)
        if isinstance(node, FunctionCallNode):
            return self.result_type(node, caller)
        # Re-walking the operands after an unsuccessful overload lookup
        # doubles the work at each level of a nested arithmetic expression.
        # Keep types only for this query: another pass can change a declaration.
        if isinstance(node, BinaryOpNode) and node.op == ",":
            return self.argument_type(node.right, caller)
        if isinstance(node, BinaryOpNode):
            left = self.type_of(node.left, caller)
            right = self.type_of(node.right, caller)
            left, right = self.integer_of(left), self.integer_of(right)
            if node.op != "&":
                result = self.operator_result(node, (left, right))
                if result is not None:
                    return result
            return self.operation_type(node, left, right)
        if isinstance(node, UnaryOpNode):
            inner = self.argument_type(node.operand, caller)
            if node.op != "&":
                result = self.operator_result(node, (inner,))
                if result is not None:
                    return result
            if node.op == "*":
                return _pointee(inner)
            if node.op == "&":
                return None if inner is None else f"{inner} *"
            if node.op == "!":
                return "bool"
            if node.op in ("-", "+", "~"):
                inner = self.integer_of(inner)
            if "++" in str(node.op) or "--" in str(node.op):
                return inner
            return (
                (promoted_type(inner) or inner) if node.op in ("-", "+", "~") else None
            )
        if isinstance(node, PostfixOpNode):
            return self.argument_type(node.operand, caller)
        return None

    def common_type(self, first, second, caller):
        """The type of a conditional expression with the operands ``first`` and ``second``, or ``None``."""
        left, right = self.type_of(first, caller), self.type_of(second, caller)
        if isinstance(first, str) and first.strip() == "nullptr":
            # It has the type of the pointer on the other side.
            return right
        if left is None or right is None or _record_words(left) == _record_words(right):
            return left
        # Two different scalars are converted to one type ([expr.cond]p7).
        converted = arithmetic_type(self.integer_of(left), self.integer_of(right))
        return converted or left

    def integer_of(self, text):
        """The integer that a value of the enumeration ``text`` without a scope is promoted to, or ``text``."""
        if self.names is not None and text is not None:
            text = self.names.plain_type(text)
        if not self.integers or text is None:
            return text
        return self.integers.get(" ".join(_record_words(text)), text)

    @staticmethod
    def operation_type(node, left, right):
        """The type of the operator ``node`` on values that are not structures, or ``None``."""
        if node.op in _TRUTH_OPERATORS:
            return "bool"
        if node.op in ("<<", ">>"):
            return promoted_type(left)
        if node.op in ("+", "-"):
            pointer = _pointee(left) is not None and left is not None
            if pointer:
                if node.op == "-" and _pointee(right) is not None:
                    return "long"
                # An array is a pointer to its first element here ([conv.array]).
                return f"{_pointee(left)} *" if left.count("[") == 1 else left
            if node.op == "+" and right is not None and right.endswith("*"):
                return right
            if left == right and promoted_type(left) is None:
                return left
        if node.op in _ARITHMETIC_OPERATORS:
            return arithmetic_type(left, right)
        return None

    def forget(self, caller) -> None:
        """Read the variables of ``caller`` again, whose body has changed."""
        self._declarations.pop(id(caller), None)

    def local_record_aliases(self, caller):
        """The outermost local aliases of records that no nested alias hides."""
        body = getattr(caller, "body", None) or []
        aliases = {
            item.name: item
            for item in body
            if isinstance(item, TypeAliasNode)
            and not getattr(item, "array_sizes", None)
            and not getattr(item, "declarator_type_suffix", "")
        }
        if not aliases:
            return {}
        seen = set(source_identifier_names(caller.params))
        for item in body:
            if isinstance(item, TypeAliasNode) and item.name in seen:
                aliases.pop(item.name, None)
            for inner in walk(item):
                if isinstance(inner, TypeAliasNode) and inner is not aliases.get(
                    inner.name
                ):
                    aliases.pop(inner.name, None)
            seen.update(source_identifier_names(item))
        return aliases

    def declared_type(self, name, caller):
        """The type of the variable ``name`` in ``caller``, or of the member that ``Block::size`` names."""
        owner, _, member = name.rpartition("::")
        # The HIP parser lists a nested structure among the members, without a type.
        vtype = self.members.get(owner.strip(), {}).get(member.strip())
        if vtype:
            return vtype
        if self.names is not None:
            return self.names.variable_type(name)
        # The nodes are kept, not their types, which a pass may rewrite between two questions.
        known = self._declarations.get(id(caller))
        if known is None or known[0] is not caller:
            by_name = {}
            for item in [
                *(getattr(caller, "params", None) or []),
                *(
                    node
                    for node in walk(getattr(caller, "body", None))
                    if hasattr(node, "vtype")
                ),
            ]:
                by_name.setdefault(_parameter(item)[0], []).append(item)
            aliases = self.local_record_aliases(caller) if self.members else {}
            known = self._declarations[id(caller)] = (caller, by_name, aliases)
        if name not in known[1] and id(caller) in self.owners:
            owner = self.owners[id(caller)][1]
            return owner if name == "this" else self.members.get(owner, {}).get(name)
        found = {
            (
                self.initializer_type(item, caller)
                if "auto" in _parameter(item)[1].split()
                else _parameter(item)[1]
            )
            for item in self.visible(known[1].get(name), name, caller)
        }
        if len(found) != 1:
            return None
        vtype = (found.pop() or "auto").strip()
        if known[2]:
            base = re.match(r"(?:(?:const|volatile)\s+)*([A-Za-z_]\w*)\b", vtype)
            if base and base[1] in known[2]:
                target = known[2][base[1]].alias_type
                if target in self.members:
                    return vtype[: base.start(1)] + target + vtype[base.end(1) :]
        if vtype in self.aliases:
            vtype = self.aliases[vtype]
        return None if "auto" in vtype.split() else vtype

    def named_in(self, caller):
        """A function that gives the type for a name that is an alias in ``caller``, ``auto`` for one that is not known."""
        kept = self._local_types.get(id(caller))
        if kept is None or kept[0] is not caller:
            kept = self._local_types[id(caller)] = (caller, {})
            for item in walk(getattr(caller, "body", None)):
                if isinstance(item, TypeAliasNode):
                    kept[1].setdefault(item.name, []).append(item)
        local = kept[1]

        def named(name):
            items = local.get(name)
            if not items:
                known = self.aliases.get(name)
                if known is not None:
                    return known
                owner = self.owners.get(id(caller), (None, ""))[1]
                alias = self.named_types.get(f"{owner}::{name}") or (
                    self.named_types.get(name)
                )
                if alias is None:
                    owner, _, member = name.rpartition("::")
                    known = not owner or name in self.members
                    # A type that an instance of a template, or a structure, declares.
                    return (
                        "auto"
                        if not known and (owner.endswith(">") or owner in self.members)
                        else name
                    )
                items = [alias]
            alias = items[0]
            if len(items) > 1:
                alias = self.place and visible_declaration(caller, items, self.place)
            if (
                not alias
                or getattr(alias, "declarator_type_suffix", "")
                or template_parameters(alias)
            ):
                return "auto"
            text = str(alias.alias_type)
            if re.search(r"\bdecltype\b", text):
                return "auto"
            sizes = getattr(alias, "array_sizes", None) or ()
            extents = "".join(f"[{size}]" for size in sizes)
            spelled = type_spelling(
                text + extents, lambda n: n if n == name else named(n)
            )
            return "auto" if spelled is None else str(spelled)

        return named

    def declaration(self, name, caller):
        """The one declaration of the variable ``name`` that ``caller`` sees, or ``None``."""
        self.declared_type(name, caller)
        known = self._declarations.get(id(caller))
        found = known and self.visible(known[1].get(name), name, caller)
        return found[0] if found and len(found) == 1 else None

    def argument_type(self, node, caller):
        """The type of ``node`` in ``caller``, where a parameter ``short x[3]`` is the pointer that it stands for."""
        text = self.type_of(node, caller)
        if text and "[" in text and isinstance(node, str):
            declaration = self.declaration(node.strip(), caller)
            if any(
                declaration is item for item in getattr(caller, "params", None) or []
            ):
                return adjusted_parameter(text)
        return text

    def visible(self, declarations, name, caller):
        """Those of the ``declarations`` of ``name`` in ``caller`` that :attr:`place` sees, or the one of the program."""
        if not declarations:
            return [self.variables[name]] if name in self.variables else []
        if len(declarations) == 1 or self.place is None:
            return declarations
        if self._seen[0] is not self.place:
            self._seen = (self.place, {})
        found = self._seen[1]
        if name not in found:
            found[name] = visible_declaration(caller, declarations, self.place)
        return declarations if found[name] is None else [found[name]]

    def global_type(self, name, caller):
        """The type of the global variable ``name`` that ``caller`` reads, or ``None``."""
        hidden = name in self._declarations.get(id(caller), ((), ()))[1]
        return None if hidden else self.global_types.get(name) or None

    def initializer_type(self, item, caller):
        """The type of the structure that ``auto c = a + b;`` declares, or ``None``."""
        if getattr(item, "value", None) is None or id(item) in self._deducing:
            return None
        self._deducing.add(id(item))
        try:
            text = self.type_of(item.value, caller)
        finally:
            self._deducing.discard(id(item))
        words = _type_words(text or "")
        if len(words) == 1 and words[0] in self.members:
            return words[0]
        if array_parts(" ".join(_record_words(text))) is not None:
            return " ".join(_record_words(text))
        return promoted_type(text) and " ".join(words)

    def returned_type(self, function):
        """The type that ``function`` returns, from its first ``return`` when it declares ``auto``, or ``None``."""
        declared = str(function.return_type)
        if declared not in ("auto", "decltype(auto)", "auto &", "const auto &"):
            return declared
        if id(function) in self._deducing:
            return None
        self._deducing.add(id(function))
        try:
            values = [
                item.value
                for item in walk(function.body)
                if isinstance(item, ReturnNode) and item.value is not None
            ]
            found = self.type_of(values[0], function) if values else "void"
            if found is None or declared != "const auto &":
                return found
            kind = type_spelling(found)
            return kind and str(kind.with_outer(kind.outer | {"const"}))
        finally:
            self._deducing.discard(id(function))

    def result_type(self, node, caller):
        """The type of a call of a function of the program, or of a conversion such as ``float(x)``."""
        if isinstance(node.name, MemberAccessNode):
            owner = self.type_of(node.name.object, caller)
            return self.method_result(
                owner, str(node.name.member), len(node.args or [])
            )
        name = str(node.name)
        if name == "cuda_comma_expression":
            return self.type_of(node.args[-1], caller)
        if name in ("sizeof", "alignof"):
            return "size_t"
        if name == "__typeof__":
            return (self.type_of(node.args[0], caller) or "").rstrip("& ") or None
        declared = _DECLVAL.fullmatch(name)
        if declared is not None:
            return declared[1].strip()
        if name in self.members:
            return name
        owner, _, member = name.rpartition("::")
        if owner in self.members:
            return self.method_result(owner, member, len(node.args or []))
        if id(caller) in self.owners and name not in self.functions:
            owner = self.owners[id(caller)][1]
            return self.method_result(owner, name, len(node.args or []))
        if name in _TYPE_NAMES or MINIFLOAT.fullmatch(name):
            return name
        if name not in self.functions and library_type(name) != name:
            return library_type(name)
        functions = [
            item
            for item in self.functions.get(name, ())
            if len(item.params or []) == len(node.args or [])
        ]
        if name not in self.functions:
            return function_type(
                name, [self.type_of(item, caller) for item in node.args or []]
            )
        if any(template_parameters(item) for item in functions):
            return self.template_result(functions, node, caller)
        results = {self.returned_type(item) for item in functions}
        if len(results) > 1:
            given = [self.type_of(item, caller) for item in node.args]
            results = {
                self.returned_type(item)
                for item in functions
                if all(
                    _record_words(_parameter(parameter)[1]) == _record_words(text)
                    for parameter, text in zip(item.params, given)
                )
            }
        return results.pop() if len(results) == 1 else None

    def template_result(self, functions, node, caller):
        """The type of a call of the function template in ``functions``, where its arguments tell it, or ``None``."""
        template = functions[0]
        parameters = template_parameters(template)
        if len(functions) > 1 or not parameters:
            return None
        bound = {}
        for parameter, argument in zip(template.params or [], node.args or []):
            declared = _parameter(parameter)[1].replace("*", " * ").split()
            given = " ".join(_record_words(self.type_of(argument, caller)))
            words = [word for word in declared if word not in ("const", "&", "&&")]
            if words[1:] == ["*"] and _pointee(given):
                given = _pointee(given)
            elif len(words) != 1:
                continue
            bound.setdefault(words[0], given)
        names = {item.name for item in parameters if item.name}
        returned = str(template.return_type)
        used = names.intersection(re.findall(r"\w+", returned))
        if (
            {"auto", "decltype", "typename"}.intersection(re.findall(r"\w+", returned))
            or not all(bound.get(name) for name in used)
            or any("[" in bound[name] for name in used)
        ):
            return None
        return _replace_words(returned, {name: bound[name] for name in used})


def visible_declaration(function, declarations, place):
    """The one of ``declarations`` in ``function`` that a use at the node ``place`` names, or ``None``."""
    wanted = {id(item) for item in declarations}
    found = []

    def search(value, seen):
        """Whether ``place`` is in ``value``, where the declaration ``seen`` is visible at its start."""
        if value is place:
            found.append(seen)
            return True
        if isinstance(value, (list, tuple)):
            items = value
        elif isinstance(value, ASTNode):
            items = vars(value).values()
        else:
            return False
        for item in items:
            if search(item, seen):
                return True
            # Declarators that share a type can be a list of their own.
            for declared in item if isinstance(item, list) else [item]:
                if id(declared) in wanted:
                    seen = declared
        return False

    first = next((item for item in function.params or [] if id(item) in wanted), None)
    search(getattr(function, "body", None), first)
    return found[0] if found else None


def _type_words(text):
    text = str(text)
    if "&" in text or "*" in text:
        text = re.sub(r"(&&|[*&])", r" \1 ", text)
    skipped = ("const", "volatile", "__restrict__", "__restrict", "restrict")
    words = [word for word in text.split() if word not in skipped]
    while len(words) > 1 and words[0] in _OPENCL_SPACES and words[1] not in "*&&":
        del words[0]
    return words


def _record_words(text):
    return [word for word in _type_words(text or "") if word not in ("&", "&&")]


def _pointee(text):
    if text is None:
        return None
    text = text.replace("__restrict__", "").replace("__restrict", "")
    text = text.strip().rstrip("& ")
    if "(*)" in text:
        return text.replace("(*)", "", 1)
    pointer = _POINTER_END.fullmatch(text)
    if pointer is not None:
        return pointer[1].strip()
    if _ARRAY_SUFFIX.search(text):
        return _ARRAY_SUFFIX.sub("", text).strip()
    held = array_parts(" ".join(_record_words(text)))
    return None if held is None else held[0]


def _parameter_pattern(bound):
    # ``::M`` and ``Other::M`` name something else than the parameter ``M``.
    return re.compile(rf"(?<!::)\b(?:{'|'.join(map(re.escape, bound))})\b")


def _replace_words(text, bound, pattern=None):
    if not bound or text.startswith('"'):
        return text
    return (pattern or _parameter_pattern(bound)).sub(
        lambda match: bound[match[0]], text
    )


def _has_pack(function):
    return any(item.pack for item in template_parameters(function))


def _typed_parts(text, values, pattern):
    """The type ``text`` with ``values`` in its extents and its ``decltype``, as operands of their types."""

    def operand(match):
        value = values[match[0]]
        kind = integer_type(value.vtype)
        number = re.fullmatch(r"(-?\d+)[uU]?", value)
        if kind is None or number is None:
            return str(value)
        # The promoted value: an ``unsigned short`` is an ``int`` in each operator ([conv.prom]).
        suffix = "u" if promoted(kind) == UNSIGNED else ""
        suffix = {LONG: "l", SIZE: "ul"}.get(kind, suffix)
        spelled = f"{number[1]}{suffix}"
        return f"({spelled})" if spelled.startswith("-") else spelled

    def extent(match):
        inner = match[1].strip()
        return match[0] if inner in values else f"[{pattern.sub(operand, inner)}]"

    kinds = {name: integer_type(value.vtype) for name, value in values.items()}
    text = _EXTENT_TEXT.sub(extent, text)
    done, position = [], 0
    for match in _DECLTYPE.finditer(text):
        end = _closing_parenthesis(text, match.end())
        if match.start() < position or end is None:
            continue
        inner = text[match.end() : end].strip()
        if inner in values:
            named = values[inner].vtype
        elif (kind := integer_expression_type(inner, kinds)) is not None:
            named = integer_type_name(kind)
        else:
            named = f"decltype({pattern.sub(operand, inner)})"
        done += [text[position : match.start()], named]
        position = end + 1
    return "".join([*done, text[position:]])


def _closing_parenthesis(text, start):
    """Where the parenthesis closes whose content starts at ``start``, or ``None``."""
    depth = 1
    for index in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[index], 0)
        if depth == 0:
            return index
    return None


def _is_made_of_values(node):
    """Whether the variable ``node``, which is no reference, starts as an expression with values of template parameters.

    CrossGL does not take the type of each such expression from the casts in it.
    """
    return not {"&", "*"} & set(str(node.vtype)) and any(
        isinstance(value, TypedText)
        for item in walk(getattr(node, "value", None))
        for value in vars(item).values()
    )


def _declare_value_types(node, uses):
    """Write the types that the values of template parameters give to variables, and mark the values converted there."""

    def converted(value):
        return TypedText(value, value.vtype, True)

    # An ``auto`` result has the type of the value.
    names_result = "auto" not in str(getattr(node, "return_type", "auto"))
    for item in uses:
        if isinstance(item, VariableNode):
            value, vtype = item.value, str(item.vtype)
            parts = ()
            if isinstance(value, InitializerListNode):
                parts = value.elements
            elif isinstance(value, FunctionCallNode) and value.name == vtype:
                parts = value.args
            if len(parts) == 1:
                value = parts[0]
                if "auto" in vtype and _is_made_of_values(item):
                    item.value = value
            if not isinstance(value, TypedText):
                continue
            if "auto" not in vtype:
                if item.value is value:
                    item.value = converted(value)
            elif "*" not in vtype and integer_type(value.vtype) is not None:
                # A reference to a value extends its life, as a variable does.
                vtype = vtype.replace("decltype(auto)", "auto").replace("&", " ")
                item.vtype = " ".join(
                    value.vtype if word == "auto" else word for word in vtype.split()
                )
                item.value = converted(value)
        elif isinstance(item, ArrayAccessNode) and isinstance(item.index, TypedText):
            item.index = converted(item.index)
        elif isinstance(getattr(item, "value", None), TypedText) and (
            isinstance(item, CaseNode) or isinstance(item, ReturnNode) and names_result
        ):
            item.value = converted(item.value)


def _keep_value_types(node, template, bound, aliases):
    """Put the values of the value parameters of ``template`` in ``node``, each with the type of its parameter."""
    values = {}
    for item in template_parameters(template) or ():
        if item.is_type or item.kind == "template" or item.name not in bound:
            continue
        vtype = " ".join(
            word for word in _replace_words(item.kind, bound).split() if word != "const"
        )
        for _ in range(_MAX_ALIASES):
            if vtype not in aliases:
                break
            vtype = aliases[vtype]
        if vtype == "auto":
            kind = integer_expression_type(bound[item.name], {})
            vtype = None if kind is None else integer_type_name(kind)
        if vtype is not None:
            values[item.name] = TypedText(bound[item.name], vtype)
    if not values:
        return

    pattern = _parameter_pattern(values)

    def typed(value):
        if type(value) is not str or value[:1] in ('"', "'"):
            return value
        if value in values:
            return values[value]
        if ("decltype" in value or "[" in value) and pattern.search(value):
            return _typed_parts(value, values, pattern)
        return value

    # A declaration can depend on a value in its initializer. Remember the
    # places to convert in tree order, but finish typing all operands first.
    uses = []
    for item in walk(node):
        if isinstance(item, (VariableNode, ArrayAccessNode, CaseNode, ReturnNode)):
            uses.append(item)
        for field, value in vars(item).items():
            if field in _FIXED_FIELDS:
                continue
            if type(value) is list:
                value[:] = map(typed, value)
            elif type(value) is dict:
                value.update({key: typed(part) for key, part in value.items()})
            elif type(value) is str and (made := typed(value)) is not value:
                setattr(item, field, made)
    _declare_value_types(node, uses)


def _substitute(node, bound):
    """Replace the template parameters in every type, name and expression that ``node`` keeps as text."""

    # Every spelling in this instance has the same bindings. Compile the
    # whole-word alternatives once, even for a body with thousands of texts.
    pattern = _parameter_pattern(bound) if bound else None

    spellings = {}

    def replaced(value):
        if type(value) is str:
            if value not in spellings:
                spellings[value] = _replace_words(value, bound, pattern)
            return spellings[value]
        if isinstance(value, TypedText):
            return value
        if isinstance(value, str):
            return _replace_words(value, bound, pattern)
        if isinstance(value, list):
            value[:] = [replaced(item) for item in value]
            return value
        if isinstance(value, tuple):
            return tuple(replaced(item) for item in value)
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = replaced(item)
            return value
        if hasattr(value, "__dict__") and id(value) not in seen:
            seen.add(id(value))
            for field, item in vars(value).items():
                if field not in _FIXED_FIELDS:
                    setattr(value, field, replaced(item))
        return value

    seen = set()
    replaced(node)


def _copy_template(template):
    """Clone a parser tree without invoking the general copy protocol per node.

    CUDA and HIP nodes store their data in instance dictionaries. Keep shared
    operands shared within the new instance. Delegate other values (including
    declaration metadata) to deepcopy with the same memo.
    """
    memo = {}

    def clone(item):
        kind = type(item)
        if item is None or kind is str or kind is bool or kind is int or kind is float:
            return item
        key = id(item)
        if key in memo:
            return memo[key]
        if kind is list:
            copied = memo[key] = []
            for child in item:
                copied.append(clone(child))
            return copied
        if isinstance(item, ASTNode):
            copied = memo[key] = object.__new__(kind)
            for field, child in vars(item).items():
                setattr(copied, field, clone(child))
            return copied
        return copy.deepcopy(item, memo)

    return clone(template)

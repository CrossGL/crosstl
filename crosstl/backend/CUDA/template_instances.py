"""Concrete functions for the CUDA and HIP templates that CrossGL's generic functions cannot stand for.

An importer writes a device function template as a CrossGL generic function (:mod:`.function_templates`). Eight kinds
of template have no such form, and a program that used one was refused:

* a kernel template, ``template <typename T> __global__ void scale(T* d)``: CrossGL has no generic entry point. The
  program names the kernels it needs in its launches, ``scale<float><<<grid, block>>>(d)``, which host templates may
  pass on, and in explicit instantiations, ``template __global__ void scale<float>(float*);`` ([temp.explicit]);
* a template with explicit specializations, ``template <> constexpr uint32_t limit<uint32_t>()`` ([temp.expl.spec]);
* a template that takes a function, ``template <int N, load_t load>``, or a value parameter with a default;
* a template that names a limit of its parameter, ``std::numeric_limits<T>::max()``;
* a template that sizes an array by a constant it computes from a value parameter, ``constexpr int n = rows(N);``;
* a template that calls one of those with its own parameters, and one whose argument is an 8-bit floating-point type,
  which :mod:`.minifloats` rewrites by its uses;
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

from ..common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    StructNode,
    TernaryOpNode,
    TypeAliasNode,
    UnaryOpNode,
)
from .array_extents import (
    _UNSIGNED_WORDS,
    IntegerConstants,
    fold_integer_constant,
    integral_constant_declaration_value,
)
from .function_templates import _split_top_level, template_parameters
from .keyword_renames import source_identifier_names, unused_identifier_name
from .minifloats import MINIFLOAT
from .numeric_limits import NUMERIC_LIMITS

__all__ = ["TypeReader", "explicit_instantiation_name", "instantiate_templates"]

_PROGRAM_LISTS = ("functions", "kernels", "statements")
_TEMPLATED = re.compile(r"\s*(?P<base>[A-Za-z_]\w*)\s*<(?P<arguments>.*)>\s*", re.S)
_INSTANTIATED = re.compile(
    r"\b(?P<base>[A-Za-z_]\w*)\s*<(?P<arguments>.*?)>\s*\(", re.S
)
_ARRAY_SUFFIX = re.compile(r"\[[^\[\]]*\]\s*$")
_FLOAT_LITERAL = re.compile(r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?")
_INTEGER_LITERAL = re.compile(r"(?:0[xX][0-9A-Fa-f]+|\d+)")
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
    "long long": "int64_t",
    "unsigned long": "uint64_t",
    "unsigned long long": "uint64_t",
    "size_t": "uint64_t",
}
_TYPE_NAMES = frozenset(
    {*_CANONICAL, *_CANONICAL.values(), "float", "double", "half", "__half", "bool"}
)
# Text that names no template parameter: members and the parts of a built-in variable.
_FIXED_FIELDS = frozenset({"member", "component", "builtin_name", "op", "operator"})
_MAX_INSTANCES = 512


def explicit_instantiation_name(declaration):
    """``scale<float>`` for the text ``__global__ void scale<float>(float* d)``, or ``None``."""
    match = _INSTANTIATED.search(str(declaration))
    if match is None:
        return None
    return f"{match['base']}<{match['arguments'].strip()}>"


def instantiate_templates(program) -> int:
    """Add the instances that ``program`` uses of the templates described above; returns how many."""
    return _Instances(program).run()


def _parameter(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("name") or ""), str(parameter.get("type") or "")
    return str(getattr(parameter, "name", "")), str(getattr(parameter, "vtype", ""))


def _walk(node):
    """Every object below ``node`` that has fields, once."""
    pending, seen = [node], set()
    while pending:
        current = pending.pop()
        if isinstance(current, (list, tuple)):
            pending.extend(reversed(current))
        elif hasattr(current, "__dict__") and id(current) not in seen:
            seen.add(id(current))
            yield current
            pending.extend(reversed(list(vars(current).values())))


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


class _Instances:
    def __init__(self, program):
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
        self.aliases = {
            str(node.name): str(node.alias_type)
            for name in ("typedefs", "statements")
            for node in getattr(program, name, None) or []
            if isinstance(node, TypeAliasNode)
            and not getattr(node, "array_sizes", None)
            and not getattr(node, "declarator_type_suffix", "")
        }
        self.constants = IntegerConstants(getattr(program, "functions", None))
        self.templates, self.special = {}, {}
        self.requested = list(getattr(program, "explicit_instantiations", None) or [])
        for item in self.functions:
            if template_parameters(item):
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
        self.needed = self.needed_templates()
        self.made, self.instances, self.pending = {}, {}, []

    def needed_templates(self):
        """The names of the templates that CrossGL's generic functions cannot stand for."""
        needed = set(self.special)
        for name, functions in self.templates.items():
            if any(
                _is_kernel(function)
                or any(
                    not item.is_type
                    and (
                        item.default is not None
                        or not set(item.kind.split()) <= _VALUE_WORDS
                    )
                    for item in template_parameters(function)
                    if item.kind != "template" and not item.pack
                )
                for function in functions
            ):
                needed.add(name)
            elif any(
                self.reads_limits(function) or self.sizes_by_constants(function)
                for function in functions
            ):
                needed.add(name)
        calls = {
            name: {
                _base(callee)
                for function in functions
                for node in _walk(function.body)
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
            for node in _walk(function.body)
            for value in vars(node).values()
            for text in (value if isinstance(value, list) else [value])
            if isinstance(text, str) and "numeric_limits" in text
            for match in NUMERIC_LIMITS.finditer(text)
        )

    def sizes_by_constants(self, function):
        """Whether ``function`` sizes an array by a constant of its own that its value parameters give a value.

        ``constexpr int rows = rows_for(N); float t[rows];`` has an extent in a copy for one ``N`` only.
        """
        nodes = [node for node in _walk(function.body) if hasattr(node, "vtype")]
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
        if not self.templates:
            return 0
        self.taken = set(source_identifier_names(self.program))
        for name in self.requested:
            match = _TEMPLATED.fullmatch(name)
            if match is not None and match["base"] in self.needed:
                self.instance(match["base"], self.explicit(match), [], None)
        for function in self.functions:
            if not template_parameters(function) and function.body is not None:
                self.rewrite(function)
        while self.pending:
            self.rewrite(self.pending.pop(0))
        for items in self.lists:
            items[:] = [
                kept
                for item in items
                for kept in self.kept(item)
                if not self.is_explicit_instantiation(kept)
            ]
        return len(self.made)

    def kept(self, item):
        """What takes the place of ``item``: its instances, after itself when it stays a template of CrossGL's own."""
        made = self.instances.get(id(item))
        if made is None:
            return [item]
        return made if _base(str(item.name)) in self.needed else [item, *made]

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
            self.rewrite_calls(function)
        finally:
            self.constants.pop()

    def declare_locals(self, function):
        """Record the integral constants of ``function``, which its template arguments may name (``f<rows>(x)``)."""
        values = {}
        for parameter in function.params or []:
            values[_parameter(parameter)[0]] = None
        for node in _walk(function.body):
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

    def rewrite_calls(self, function):
        for node in _walk(function.body):
            name = _callee(node)
            base = None if name is None else _base(name)
            if base not in self.templates:
                continue
            match = _TEMPLATED.fullmatch(name)
            given = self.explicit(match) if match else []
            arguments = node.args or []
            types = [self.types.type_of(item, function) for item in arguments]
            if (
                base not in self.needed
                and not self.takes_minifloat([*given, *types])
                and not any(_pointee(item) for item in types)
            ):
                continue
            made = self.instance(base, given, arguments, function)
            if made is not None:
                setattr(node, "kernel_name" if _is_launch(node) else "name", made)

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
            if caller is None or len(item.params or []) == len(arguments)
        ]
        if len(candidates) != 1:
            return None
        template = candidates[0]
        bound = self.bind(template, given, arguments, caller)
        if bound is None:
            return None
        key = (name, len(template.params or []), tuple(map(self.canonical, bound)))
        if key in self.made:
            return self.made[key]
        if len(self.made) >= _MAX_INSTANCES:
            return None
        special = self.specialization(name, bound)
        if special is None and template.body is None:
            return None
        spelled = re.sub(r"\W+", "_", "_".join([name, *bound])).strip("_")
        if spelled in self.taken:
            spelled = unused_identifier_name(spelled, self.taken)
        self.taken.add(spelled)
        self.made[key] = spelled
        if special is not None:
            special.name = spelled
            return spelled
        clone = copy.deepcopy(template)
        clone.name, clone.template_parameters = spelled, None
        if not _is_kernel(clone):
            # Like its template, an instance is emitted only where the unit uses it.
            clone.qualifiers = [*(clone.qualifiers or []), "inline"]
        names = [item.name for item in template_parameters(template)]
        _substitute(clone, dict(zip(names, bound)))
        self.instances.setdefault(id(template), []).append(clone)
        self.pending.append(clone)
        return spelled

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
        text = " ".join(text.split())
        canonical = _CANONICAL.get(text)
        return text if canonical is None else canonical

    def bind(self, template, given, arguments, caller):
        """The text of each argument of ``template``, or ``None`` when one is not known."""
        parameters = template_parameters(template)
        if len(given) > len(parameters) or any(
            item.pack or item.kind == "template" or not item.name for item in parameters
        ):
            return None
        bound = {item.name: text for item, text in zip(parameters, given)}
        deduced = {}
        for parameter, argument in zip(template.params or [], arguments):
            name, value = self.deduce(_parameter(parameter)[1], argument, caller)
            if name is not None and name not in bound and value is not None:
                if self.canonical(deduced.setdefault(name, value)) != self.canonical(
                    value
                ):
                    return None
        types = {item.name for item in parameters if item.is_type}
        bound.update({name: text for name, text in deduced.items() if name in types})
        result = []
        for item in parameters:
            text = bound.get(item.name)
            if text is None and item.default is not None:
                text = _replace_words(item.default, bound)
            if text is None:
                return None
            text = text if item.is_type else self.value(item, text)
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
        given = _type_words(self.types.type_of(argument, caller) or "")
        if given.count("*") < levels:
            return None, None
        given = [word for word in given if word not in ("&", "&&")]
        return names[0], " ".join(given[: len(given) - levels]) or None


class TypeReader:
    """The source types of expressions, as the parser kept them in declarations."""

    def __init__(self, program):
        self.functions, self.members = {}, {}
        self._declarations = {}
        for name in (*_PROGRAM_LISTS, "structs"):
            for item in getattr(program, name, None) or []:
                if isinstance(item, FunctionNode):
                    self.functions.setdefault(str(item.name), []).append(item)
                elif isinstance(item, StructNode):
                    self.members[str(item.name)] = dict(
                        map(_parameter, getattr(item, "members", None) or [])
                    )

    def type_of(self, node, caller):
        """The type of the operand ``node`` in ``caller``, or ``None``."""
        if isinstance(node, str):
            text = node.strip()
            if _INTEGER_LITERAL.fullmatch(text):
                return "int"
            if text in ("true", "false"):
                return "bool"
            number = text.rstrip("fF")
            if _FLOAT_LITERAL.fullmatch(number):
                return "double" if number == text else "float"
            return self.declared_type(text, caller)
        if isinstance(node, CastNode):
            return str(node.target_type)
        if isinstance(node, ArrayAccessNode):
            return _pointee(self.type_of(node.array, caller))
        if isinstance(node, MemberAccessNode):
            owner = _type_words(self.type_of(node.object, caller) or "")
            return self.members.get(owner[0] if owner else "", {}).get(str(node.member))
        if isinstance(node, TernaryOpNode):
            return self.type_of(node.true_expr, caller)
        if isinstance(node, FunctionCallNode):
            return self.result_type(node, caller)
        if isinstance(node, UnaryOpNode):
            inner = self.type_of(node.operand, caller)
            if node.op == "*":
                return _pointee(inner)
            if node.op == "&":
                return None if inner is None else f"{inner} *"
            return inner if node.op == "-" else None
        if isinstance(node, BinaryOpNode) and node.op in ("+", "-"):
            left = self.type_of(node.left, caller)
            right = self.type_of(node.right, caller)
            if left is not None and _pointee(left) is not None and right != left:
                return left
            return left if left == right else None
        return None

    def declared_type(self, name, caller):
        # The nodes are kept, not their types, which a pass may rewrite between two questions.
        known = self._declarations.get(id(caller))
        if known is None or known[0] is not caller:
            by_name = {}
            for item in [
                *(getattr(caller, "params", None) or []),
                *(
                    node
                    for node in _walk(getattr(caller, "body", None))
                    if hasattr(node, "vtype")
                ),
            ]:
                by_name.setdefault(_parameter(item)[0], []).append(item)
            known = self._declarations[id(caller)] = (caller, by_name)
        found = {_parameter(item)[1] for item in known[1].get(name, ())}
        if len(found) != 1:
            return None
        vtype = found.pop().strip()
        return None if "auto" in vtype.split() else vtype

    def result_type(self, node, caller):
        """The type of a call of a function of the program, or of a conversion such as ``float(x)``."""
        name = str(node.name)
        if name in _TYPE_NAMES or MINIFLOAT.fullmatch(name):
            return name
        functions = [
            item
            for item in self.functions.get(name, ())
            if len(item.params or []) == len(node.args or [])
        ]
        results = {str(item.return_type) for item in functions}
        if len(results) > 1:
            given = [self.type_of(item, caller) for item in node.args]
            results = {
                str(item.return_type)
                for item in functions
                if all(
                    _type_words(_parameter(parameter)[1]) == _type_words(text)
                    for parameter, text in zip(item.params, given)
                )
            }
        return results.pop() if len(results) == 1 else None


def _type_words(text):
    text = re.sub(r"(&&|[*&])", r" \1 ", str(text))
    skipped = ("const", "volatile", "__restrict__", "__restrict", "restrict")
    return [word for word in text.split() if word not in skipped]


def _pointee(text):
    if text is None:
        return None
    text = text.replace("__restrict__", "").replace("__restrict", "").strip()
    if text.endswith("*"):
        return text[:-1].strip()
    if _ARRAY_SUFFIX.search(text):
        return _ARRAY_SUFFIX.sub("", text).strip()
    return None


def _replace_words(text, bound):
    if not bound or text.startswith('"'):
        return text
    pattern = rf"\b(?:{'|'.join(map(re.escape, bound))})\b"
    return re.sub(pattern, lambda match: bound[match[0]], text)


def _substitute(node, bound):
    """Replace the template parameters in every type, name and expression that ``node`` keeps as text."""

    def replaced(value):
        if isinstance(value, str):
            return _replace_words(value, bound)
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

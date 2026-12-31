"""The types of expressions on structures, and the choice among overloads, in CUDA and HIP programs."""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    EnumNode,
    FunctionCallNode,
    MemberAccessNode,
    PostfixOpNode,
    RangeForNode,
    StructNode,
    TernaryOpNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
)
from .overload_ranks import null_pointer_constant
from .parameter_defaults import parameter_default
from .std_array_types import array_parts

__all__ = [
    "RecordTypes",
    "best_overload",
    "parameter_name",
    "parameter_type",
    "type_words",
    "walk",
]

_NOT_TYPES = frozenset(
    {
        "const",
        "volatile",
        "struct",
        "class",
        "restrict",
        "__restrict__",
        "__restrict",
        "constexpr",
        "static",
        "&",
        "&&",
    }
)
_ARRAY_SUFFIX = re.compile(r"\[[^\[\]]*\]\s*$")
_INTEGER = re.compile(r"(?:0[xX][0-9A-Fa-f]+|\d+)(?P<suffix>[uUlL]*)")
_FLOAT = re.compile(r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?(?P<suffix>[fF]?)")
_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">=", "&&", "||"})
# From the type every other one converts to, to the smallest.
_ARITHMETIC = (
    "double",
    "float",
    "unsigned long long",
    "uint64_t",
    "size_t",
    "long long",
    "int64_t",
    "unsigned int",
    "uint32_t",
    "unsigned",
    "int",
)


# The values that end a walk, most of those a node holds.
_PLAIN = frozenset({str, int, float, bool, type(None)})


def walk(node, *, operands_first=False):
    """Every node with fields under ``node``, once, before or after its operands."""
    finish = object()
    pending, seen = [node], set()
    while pending:
        current = pending.pop()
        if current is finish:
            yield pending.pop()
            continue
        if type(current) is list:
            if not current:
                continue
            values = current
        elif isinstance(current, (list, tuple)):
            values = tuple(current)
        elif isinstance(current, ASTNode) or hasattr(current, "__dict__"):
            key = id(current)
            if key in seen:
                continue
            seen.add(key)
            if operands_first:
                # Visit the node once all its operands have been rewritten.
                pending.extend((current, finish))
            else:
                # A pass can replace fields on the node it just received.
                yield current
            values = current.__dict__.values()
        else:
            continue
        # Queue the children directly in reverse order, before yielding any of them.
        for item in reversed(values):
            if type(item) not in _PLAIN:
                pending.append(item)


def base_names(struct):
    """The names of the base structures of ``struct``: the HIP parser keeps each with its access."""
    return [
        str(base["type"] if isinstance(base, dict) else base)
        for base in getattr(struct, "base_classes", None) or []
    ]


def parameter_name(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("name") or "")
    return str(getattr(parameter, "name", "") or "")


def parameter_type(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("type") or "")
    return str(getattr(parameter, "vtype", "") or "")


def type_words(text):
    """The words of a type without qualifiers and references, as one text: ``const V &`` is ``V``."""
    text = str(text or "")
    if text.isidentifier():
        return "" if text in _NOT_TYPES else text
    if "*" in text or "&" in text:
        text = re.sub(r"(&&|[*&])", r" \1 ", text)
    return " ".join(word for word in text.split() if word not in _NOT_TYPES)


def _template_base(text):
    return text.partition("<")[0].strip()


# How many deduced locals may depend on each other in turn.
_DEDUCTION_DEPTH = 8


# The names of the members that :mod:`.anonymous_members` adds.
ANONYMOUS_PREFIXES = ("cgl_union", "cgl_struct")


def with_anonymous_members(fields, known):
    """``fields``, the types of a structure's members, with those of its unnamed members.

    ``known`` gives the fields of the structures declared so far.
    """
    if not any(name.startswith(ANONYMOUS_PREFIXES) for name in fields):
        return fields
    found = {}
    for name, vtype in fields.items():
        found.setdefault(name, vtype)
        if name.startswith(ANONYMOUS_PREFIXES):
            for inner, text in known.get(type_words(str(vtype)), {}).items():
                found.setdefault(inner, text)
    return found


def type_aliases(declarations) -> dict:
    """The type that each alias among ``declarations`` names."""
    return {
        str(alias.name): str(alias.alias_type)
        for alias in declarations or []
        if isinstance(alias, TypeAliasNode)
    }


def aliased_type(text, aliases):
    """``text`` without qualifiers, and with a type alias replaced by what it names."""
    text = type_words(text)
    for _ in range(8):
        if text not in aliases:
            break
        text = type_words(aliases[text])
    return text


def resolve_aliased_bases(declarations) -> None:
    """Name the structure itself as the base of ``struct D : Alias``."""
    aliases = type_aliases(declarations)
    if not aliases:
        return
    for struct in declarations:
        if aliases.keys().isdisjoint(base_names(struct)):
            continue
        struct.base_classes = [
            (
                {**base, "type": aliased_type(str(base["type"]), aliases)}
                if isinstance(base, dict)
                else aliased_type(base, aliases)
            )
            for base in struct.base_classes
        ]


class RecordTypes:
    """The declared types of a program's structures, functions and globals."""

    def __init__(self, program):
        self.aliases = type_aliases(getattr(program, "typedefs", None))
        self.records = {}
        for struct in getattr(program, "structs", None) or []:
            if isinstance(struct, StructNode) and not isinstance(struct, EnumNode):
                self.records.setdefault(str(struct.name), struct)
        self.fields = {
            name: {
                str(member.name): str(member.vtype)
                for member in getattr(struct, "members", None) or []
                if isinstance(member, VariableNode)
            }
            for name, struct in self.records.items()
        }
        for name, fields in self.fields.items():
            self.fields[name] = with_anonymous_members(fields, self.fields)
        self.methods = {
            name: list(getattr(struct, "methods", None) or [])
            for name, struct in self.records.items()
        }
        self.returns = {}
        for function in getattr(program, "functions", None) or []:
            self.returns.setdefault(str(function.name), []).append(function)
        self.globals = {
            str(variable.name): str(variable.vtype)
            for variable in getattr(program, "global_variables", None) or []
            if isinstance(variable, VariableNode)
        }

    def resolved(self, text):
        """``text`` without qualifiers, and with a type alias replaced by what it names."""
        return aliased_type(text, self.aliases)

    def record_of(self, text):
        """The structure that a value of type ``text`` is, or ``None``; a specialization gives its template."""
        if text is None:
            return None
        name = self.resolved(text)
        if name in self.records:
            return name
        base = _template_base(name)
        return (
            base
            if "<" in name and name.endswith(">") and base in self.records
            else None
        )

    def is_mutable(self, record, name):
        """Whether the member ``name`` of ``record`` is ``mutable``, so that a constant object can change it."""
        for member in getattr(self.records.get(record), "members", None) or []:
            if not isinstance(member, VariableNode):
                continue
            if str(member.name) == name:
                return "mutable" in (member.qualifiers or ())
            if str(member.name).startswith(ANONYMOUS_PREFIXES) and name in (
                self.fields.get(held := self.record_of(member.vtype), ())
            ):
                return self.is_mutable(held, name)
        return False

    def scope(self, function, owner=None):
        """The types of the names that the body of ``function`` can use, a member function's of ``owner`` too."""
        scope = {**self.globals, **self.fields.get(owner, {})}
        if owner is not None:
            scope["this"] = f"{owner} *"
        for parameter in getattr(function, "params", None) or []:
            scope[parameter_name(parameter)] = parameter_type(parameter)
        declared, deduced = {}, []
        for node in walk(getattr(function, "body", None)):
            if not hasattr(node, "vtype") or not isinstance(
                getattr(node, "name", None), str
            ):
                continue
            vtype = str(node.vtype)
            if "auto" in type_words(vtype).split() or "decltype" in vtype:
                deduced.append(node)
            else:
                declared.setdefault(node.name, set()).add(self.resolved(vtype))
        for name, types in declared.items():
            scope[name] = next(iter(types)) if len(types) == 1 else None
        # An initializer may use a deduced name of its own, which the walk need not reach first.
        found = {node.name for node in deduced}
        for name in found:
            scope[name] = None
        for _ in range(min(len(deduced), _DEDUCTION_DEPTH)):
            types = {name: set(declared.get(name, ())) for name in found}
            for node in deduced:
                vtype = (
                    self.element(self.type_of(node.iterable, scope))
                    if isinstance(node, RangeForNode)
                    else self.type_of(getattr(node, "value", None), scope)
                )
                types[node.name].add(None if vtype is None else self.resolved(vtype))
            known = {
                name: next(iter(kinds)) if len(kinds) == 1 else None
                for name, kinds in types.items()
            }
            if all(scope[name] == vtype for name, vtype in known.items()):
                break
            scope.update(known)
        return scope

    @staticmethod
    def element(text):
        """What a pointer or an array of type ``text`` holds, or ``None``."""
        text = type_words(text)
        if _ARRAY_SUFFIX.search(text):
            # The first extent is the outer one: an element of ``V[2][3]`` is a ``V[3]``.
            return re.sub(r"\s*\[[^\[\]]*\]", "", text, count=1)
        if text.endswith("*"):
            return text[:-1].strip()
        held = array_parts(text)
        return None if held is None else held[0]

    def type_of(self, node, scope):
        """The type of the expression ``node`` without qualifiers, or ``None`` when it cannot be told."""
        if isinstance(node, str):
            return self._name_type(node.strip(), scope)
        if isinstance(node, CastNode):
            return self.resolved(node.target_type)
        if isinstance(node, MemberAccessNode):
            owner = self.type_of(node.object, scope)
            if owner is not None and node.is_pointer:
                owner = self.element(owner)
            fields = self.fields.get(self.record_of(owner) or "", {})
            found = fields.get(str(node.member))
            return None if found is None else self.resolved(found)
        if isinstance(node, ArrayAccessNode):
            return self.element(self.type_of(node.array, scope))
        if isinstance(node, TernaryOpNode):
            left = self.type_of(node.true_expr, scope)
            if null_pointer_constant(node.true_expr, left):
                right = self.type_of(node.false_expr, scope)
                if right and (right.endswith("*") or _ARRAY_SUFFIX.search(right)):
                    return right
            return left
        if isinstance(node, AssignmentNode):
            return self.type_of(node.left, scope)
        if isinstance(node, PostfixOpNode):
            return self.type_of(node.operand, scope)
        if isinstance(node, UnaryOpNode):
            inner = self.type_of(node.operand, scope)
            if inner is None:
                return None
            if node.op == "*":
                return self.element(inner)
            if node.op == "&":
                return f"{inner} *"
            return "bool" if node.op == "!" else inner
        if isinstance(node, BinaryOpNode) and node.op == ",":
            return self.type_of(node.right, scope)
        if isinstance(node, FunctionCallNode) and node.name == "cuda_comma_expression":
            return self.type_of(node.args[-1], scope)
        if isinstance(node, BinaryOpNode):
            return self._binary_type(node, scope)
        if isinstance(node, FunctionCallNode):
            return self._call_type(node, scope)
        return None

    def _name_type(self, text, scope):
        if text == "nullptr":
            return "std::nullptr_t"
        number = _FLOAT.fullmatch(text)
        if number is not None:
            return "float" if number["suffix"] else "double"
        number = _INTEGER.fullmatch(text)
        if number is not None:
            suffix = number["suffix"].lower()
            sign = "unsigned " if "u" in suffix else ""
            return sign + ("long long" if "l" in suffix else "int")
        if text in ("true", "false"):
            return "bool"
        found = scope.get(text)
        return None if found is None else self.resolved(found)

    def _binary_type(self, node, scope):
        if node.op in _COMPARISONS:
            return "bool"
        left, right = self.type_of(node.left, scope), self.type_of(node.right, scope)
        if left is None or right is None:
            return None
        if left == right:
            return left
        if self.element(left) is not None:
            return left
        return next((name for name in _ARITHMETIC if name in (left, right)), None)

    def _call_type(self, node, scope):
        callee = node.name
        count = len(node.args or [])
        if isinstance(callee, MemberAccessNode):
            owner = self.type_of(callee.object, scope)
            if owner is not None and callee.is_pointer:
                owner = self.element(owner)
            functions = [
                function
                for function in self.methods.get(self.record_of(owner) or "", [])
                if str(function.name) == str(callee.member)
            ]
        elif isinstance(callee, str):
            if self.record_of(callee) is not None:
                return self.resolved(callee)
            functions = self.returns.get(callee, [])
        else:
            return None
        results = {
            self.resolved(function.return_type)
            for function in functions
            if len(function.params or []) >= count
        }
        if len(results) > 1:
            chosen = best_overload(
                self, functions, [self.type_of(arg, scope) for arg in node.args or []]
            )
            results = {self.resolved(chosen.return_type)} if chosen else set()
        return results.pop() if len(results) == 1 else None


def best_overload(types, functions, given, converts=None):
    """The one of ``functions`` that takes arguments of the types ``given``, or ``None`` when none or several do.

    ``converts(record, type)`` says whether a constructor makes the structure from an argument of that type.
    """
    ranked = []
    for function in functions:
        parameters = list(getattr(function, "params", None) or [])
        required = sum(1 for item in parameters if parameter_default(item) is None)
        if not required <= len(given) <= len(parameters):
            continue
        ranks = [
            _rank(types, parameter_type(parameter), argument)
            for parameter, argument in zip(parameters, given)
        ]
        if converts is not None:
            ranks = [
                (
                    8
                    if rank is None
                    and argument is not None
                    and types.record_of(parameter_type(parameter)) is not None
                    and _takes_value(parameter_type(parameter))
                    and converts(types.record_of(parameter_type(parameter)), argument)
                    else rank
                )
                for rank, parameter, argument in zip(ranks, parameters, given)
            ]
        if None not in ranks:
            ranked.append((sum(ranks), function))
    if not ranked:
        return None
    least = min(rank for rank, _function in ranked)
    chosen = [function for rank, function in ranked if rank == least]
    return chosen[0] if len(chosen) == 1 else None


def _takes_value(text):
    """Whether a parameter of the type ``text`` takes a value that has no name: not a reference to write through."""
    return "*" not in text and ("&" not in text or "const" in text.split())


def _rank(types, wanted, given):
    """How far a ``given`` argument is from a ``wanted`` parameter, or ``None`` when it cannot be passed."""
    if given is None:
        return 4
    wanted, given = types.resolved(wanted), types.resolved(given)
    if wanted == given:
        return 0
    records = types.record_of(wanted), types.record_of(given)
    if records != (None, None):
        # ``V<T>`` takes a ``V<float>``.
        return 1 if records[0] == records[1] and "<" in wanted + given else None
    pointers = types.element(wanted), types.element(given)
    if pointers != (None, None):
        return 1 if pointers[0] == pointers[1] else None
    floating = [
        any(word in ("float", "double", "half", "__half") for word in text.split())
        for text in (wanted, given)
    ]
    return 2 if floating[0] == floating[1] else 3

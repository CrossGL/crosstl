"""Reference parameters of CUDA and HIP functions.

A reference parameter binds the caller's object (C++17 [dcl.init.ref], [expr.call]), so the callee's writes through
it reach the caller. The CUDA and HIP parsers keep a parameter's declarator in its type text, as in ``float &``,
``const Pair &``, ``float & [2]``, ``T &&`` or ``float * &``. :class:`ReferenceParameters` reads that text for every
function of a program and decides how each parameter imports:

* a reference the callee writes, directly, through a member or element, through a local reference or the variable of a
  loop that is bound to a part of it, by ``++``/``--``, by taking its address
  (including an array converted to a writable pointer),
  by passing it to a written reference parameter or, for an lvalue reference, by calling a method on it, imports
  as ``inout``. CrossGL's
  ``inout`` copies the argument in at the call and back out at the return;
* when a pointer and a reference name one private record, a helper accessing the reference solely through its
  array members can take a second pointer to that record, making writes visible during the call;
* a helper that returns the address of its only ``const T&`` parameter can take the caller's address directly.
* a reference the callee only reads imports as a value parameter. A function that takes a pointer output can
  leave the caller with the address of a ``const T&``, so it marks that reference ``in``;
* a reference to a pointer that the callee moves (``T*&``) imports as an ``inout`` pointer; one whose pointee alone is
  written imports as a pointer;
* a written rvalue reference (``T&&``) raises :class:`ReferenceParameterError`: ``inout`` needs an lvalue argument.

Copy-in and copy-out matches a reference only while nothing else reaches the argument's object during the call. A
call that passes an argument to an ``inout`` parameter names either storage of the caller's own (a by-value local or
parameter whose address the caller never takes, a member or element of one, or an ``inout`` parameter of the caller)
or an element or member of shared, global or pointed-to memory, as in ``grow(out[i], k)``. The reference arguments of
a call must not overlap. Memory that other threads and other arguments can reach binds an ``inout`` parameter only
when the call cannot tell a copy from a reference:

* the callee is *isolated*: it and every function it calls take no pointer or array parameter, name no writable
  ``__device__``, ``__shared__`` or ``__managed__`` variable, call no barrier, fence, atomic, warp, clock or
  cache-operator built-in, no method and no namespaced function, and hold no inline assembly. Its only way to the
  argument's memory is then the reference itself, and with no synchronization in the call another thread can observe
  the object only through a data race, whose result the CUDA memory model leaves undefined (CUDA C++ Programming
  Guide, "Memory Consistency"), so a copy written back at the return is one of the behaviours a reference allows;
* every other reference argument of the call is storage of the caller's own, because two pointers may name the same
  object and the copies would then miss each other's writes;
* the argument's indices have no side effects, so the write-back names the element the call read.

A call that breaks these rules is written as the body of the function it calls when :mod:`.reference_inlining` can;
any other raises :class:`ReferenceParameterError`.
"""

from __future__ import annotations

import re

from crosstl.backend.CUDA.record_types import RecordTypes, type_words

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    MemberAccessNode,
    RangeForNode,
    ReturnNode,
    StructNode,
    TernaryOpNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
)
from .arithmetic_types import promoted_type
from .local_scopes import lvalue_roots, scoped_nodes
from .ptx_instructions import is_half_conversion
from .record_ranges import returns_pointer
from .reference_inlining import inline_reference_call, inline_reference_store
from .static_local_memory import _declarations_of, _texts

__all__ = ["ReferenceParameterError", "ReferenceParameters", "reference_kind"]

_DECAY_NODES = (VariableNode, AssignmentNode, FunctionCallNode)
_OPEN = {"<": ">", "(": ")", "[": "]"}
_CLOSE = {">", ")", "]"}
_ALIAS_WORDS = re.compile(r"(\s+|[&*<>(),\[\]])")
_STORAGE_QUALIFIERS = frozenset(
    {"__shared__", "__device__", "__constant__", "__managed__", "static", "extern"}
)
_READ_ONLY_QUALIFIERS = frozenset({"__constant__", "const", "constexpr"})
# Built-in calls through which a callee synchronizes with, or reaches memory of, other threads: barriers, fences,
# atomics, warp and wave collectives, clocks, cache-operator loads and stores, cooperative groups and inline assembly.
_SHARED_STATE_CALL = re.compile(
    r"sync|fence|barrier|atomic|shfl|ballot|vote|match|reduce|activemask|^__any|^__all|lane|wave|warp|permute|"
    r"readfirst|clock|timer|^__ld|^__st|nontemporal|cooperative|grid|group|asm|::",
    re.IGNORECASE,
)
# Statements and expressions through which a callee synchronizes, calls a method or callable value, launches work,
# allocates, declares block-shared storage or runs inline assembly.
_SHARED_STATE_NODE = re.compile(
    r"Sync|Asm(?!Operand)|MethodCall|^CallNode$|Launch|^NewNode$|^DeleteNode$|SharedMemory"
)
# How many calls of one function are inlined, which ends a chain of functions that call each other.
_MAX_INLINED_CALLS = 256
_SIDE_EFFECT_OPS = ("++", "--")
_WORD = re.compile(r"[A-Za-z_]\w*")


class ReferenceParameterError(TranslationDiagnostic):
    """A CUDA or HIP reference parameter or argument that CrossGL cannot express."""

    code = f"{CODE_PREFIX}reference-parameter-unsupported"


def _top_level_tokens(type_text):
    """The ``&``, ``&&``, ``*`` and word tokens of ``type_text`` outside template, call and array brackets."""
    tokens = []
    depth = 0
    word = []
    text = str(type_text or "")
    index = 0

    def flush():
        if word and depth == 0:
            tokens.append("".join(word))
        word.clear()

    while index < len(text):
        char = text[index]
        if char in _OPEN:
            flush()
            depth += 1
        elif char in _CLOSE:
            flush()
            depth = max(depth - 1, 0)
        elif depth:
            pass
        elif char == "&":
            flush()
            if text.startswith("&&", index):
                tokens.append("&&")
                index += 1
            else:
                tokens.append("&")
        elif char == "*":
            flush()
            tokens.append("*")
        elif char.isspace():
            flush()
        else:
            word.append(char)
        index += 1
    flush()
    return tokens


def reference_kind(type_text):
    """``None``, ``"const"``, ``"lvalue"``, ``"rvalue"`` or ``"pointer"`` for a parameter declared ``type_text``."""
    tokens = _top_level_tokens(type_text)
    references = [index for index, token in enumerate(tokens) if token in ("&", "&&")]
    if not references:
        return None
    if len(references) > 1:
        return "rvalue"
    before = tokens[: references[0]]
    if before and before[-1] == "const":
        return "const"
    if tokens[references[0]] == "&&":
        return "rvalue"
    if "*" in before:
        return "pointer"
    if "const" in before:
        return "const"
    return "lvalue"


def _parameter_type(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("type", "") or "")
    return str(getattr(parameter, "vtype", "") or "")


def _parameter_name(parameter):
    if isinstance(parameter, dict):
        return str(parameter.get("name", "") or "")
    return str(getattr(parameter, "name", "") or "")


def _parameters(function):
    return list(getattr(function, "params", None) or [])


def _walk(node, seen=None):
    """Every backend AST node under ``node``, parents first."""
    seen = set() if seen is None else seen
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item, seen)
        return
    if not isinstance(node, ASTNode) or id(node) in seen:
        return
    seen.add(id(node))
    yield node
    for value in vars(node).values():
        if isinstance(value, (ASTNode, list, tuple)):
            yield from _walk(value, seen)


def _program_parts(program):
    """The functions of ``program``, nested ones included, the names it declares outside them, the read-only ones,
    and the records with a pointer or reference member mapped to the record types their members name.
    """
    functions, names, read_only, records = [], set(), set(), {}
    pending = [program]
    seen = set()
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(reversed(node))
            continue
        if not isinstance(node, ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, FunctionNode):
            functions.append(node)
            continue
        if isinstance(node, EnumNode):
            continue
        if isinstance(node, StructNode):
            member_types = [
                str(getattr(member, "vtype", "") or "")
                for member in getattr(node, "members", None) or []
                if isinstance(member, VariableNode)
            ]
            records[str(node.name)] = (
                any(_reaches_memory(text) for text in member_types),
                {word for text in member_types for word in _WORD.findall(text)},
            )
            # Members are not module-scope variables; member functions and nested records still count.
            pending.extend(
                item
                for item in _walk(node)
                if isinstance(item, (FunctionNode, StructNode)) and item is not node
            )
            continue
        if isinstance(node, VariableNode):
            names.add(str(node.name))
            qualifiers = {str(q) for q in getattr(node, "qualifiers", None) or []}
            vtype = str(getattr(node, "vtype", "") or "")
            # A pointer variable is read-only only as a pointer: the memory it points to stays writable.
            if not _reaches_memory(vtype) and (
                getattr(node, "is_const", False)
                or (qualifiers | set(vtype.split())) & _READ_ONLY_QUALIFIERS
            ):
                read_only.add(str(node.name))
        pending.extend(
            value
            for value in vars(node).values()
            if isinstance(value, (ASTNode, list, tuple))
        )
    return functions, names, read_only, records


def _reaches_memory(type_text):
    """Whether a value of type ``type_text`` holds a pointer, a reference or an array, which reach memory."""
    return any(mark in str(type_text) for mark in ("*", "&", "["))


def _is_array(text):
    return (
        bool(text) and text.rstrip().endswith("]") and "*" not in text.partition("[")[0]
    )


def _pointer_mode(text):
    """True for a pointer to writable storage, False for a read-only one, None for a value."""
    if "*" in text:
        tokens = _top_level_tokens(text)
        if "*" in tokens:
            return "const" not in tokens[: tokens.index("*")]
    return None


def _array_sources(value, scope, fields, aliases):
    """The objects whose arrays decay in a pointer expression, never the owner of a pointer field."""
    if isinstance(value, CastNode) and "*" in value.target_type:
        yield from _array_sources(value.expression, scope, fields, aliases)
    elif isinstance(value, BinaryOpNode) and value.op in ("+", "-"):
        yield from _array_sources(value.left, scope, fields, aliases)
        if value.op == "+":
            yield from _array_sources(value.right, scope, fields, aliases)
    elif isinstance(value, TernaryOpNode):
        yield from _array_sources(value.true_expr, scope, fields, aliases)
        yield from _array_sources(value.false_expr, scope, fields, aliases)
    elif isinstance(value, str):
        if value in aliases or _is_array(scope.get(value, "")):
            yield value
    elif isinstance(value, (ArrayAccessNode, MemberAccessNode)):
        path = _path(value)
        if path is None:
            return
        root, steps = path
        text = scope.get(root)
        for kind, name in steps:
            if kind == "member":
                text = fields.get(type_words(text), {}).get(name)
            elif _is_array(text):
                text = RecordTypes.element(text)
            else:
                return
        if _is_array(text):
            yield root


def _pointer_records(records):
    """The record names whose values hold a pointer or reference, directly or through a member of record type."""
    holding = {name for name, (direct, _) in records.items() if direct}
    changed = True
    while changed:
        changed = False
        for name, (_, words) in records.items():
            if name not in holding and words & holding:
                holding.add(name)
                changed = True
    return holding


def _path(argument):
    """``(root, path)`` of an lvalue built from a name, ``.`` members and indices; ``None`` otherwise."""
    path = []
    node = argument
    while True:
        if isinstance(node, str):
            return node.strip(), tuple(reversed(path))
        if isinstance(node, MemberAccessNode):
            if (
                getattr(node, "is_pointer", False)
                or getattr(node, "operator", ".") != "."
            ):
                return None
            path.append(("member", str(node.member)))
            node = node.object
        elif isinstance(node, ArrayAccessNode):
            index = node.index.strip() if isinstance(node.index, str) else None
            path.append(("index", index))
            node = node.array
        else:
            return None


def _root(expression):
    """The name an lvalue expression starts from, through members, elements, ``->`` and ``*``."""
    node = expression
    while True:
        if isinstance(node, str):
            return node.strip()
        if isinstance(node, MemberAccessNode):
            node = node.object
        elif isinstance(node, ArrayAccessNode):
            node = node.array
        elif isinstance(node, UnaryOpNode) and node.op == "*":
            node = node.operand
        else:
            return None


def _overlap(first, second):
    for a, b in zip(first, second):
        if a == b and a[1] is not None:
            continue
        if a[0] == b[0] == "member":
            return False
        if (
            a[0] == b[0] == "index"
            and a[1] is not None
            and b[1] is not None
            and a[1].isdigit()
            and b[1].isdigit()
        ):
            return False
        return True
    return True


def _short_name(name):
    if isinstance(name, MemberAccessNode):
        name = name.member
    if not isinstance(name, str):
        return None
    return name.rsplit("::", 1)[-1].strip()


def _is_storage_type(type_text):
    tokens = _top_level_tokens(type_text)
    return "*" not in tokens and "&" not in tokens and "&&" not in tokens


def _identifiers(node):
    """Every word the nodes under ``node`` hold as text: the names they read, write and call, and their literals."""
    for item in _walk(node):
        for value in vars(item).values():
            values = value if isinstance(value, (list, tuple)) else (value,)
            for text in values:
                if isinstance(text, str):
                    yield from _WORD.findall(text)


def _side_effect_free(expression):
    """Whether evaluating ``expression`` twice reads what evaluating it once does: no call, assignment or ``++``/``--``."""
    for node in _walk(expression):
        if isinstance(node, (FunctionCallNode, AssignmentNode)):
            return False
        if any(step in str(getattr(node, "op", "")) for step in _SIDE_EFFECT_OPS):
            return False
    return True


def _record_pointer_calls(program, caller, callee, index, record):
    """All direct sites passing an already aliased private record, or None."""
    # The local already has its address taken, so no other argument
    # gains an escape. Reject overloads, indirect uses and other callers.
    sites, aliases = [], set()
    for node in _walk(caller.body):
        if not isinstance(node, FunctionCallNode) or node.name != callee.name:
            continue
        if len(node.args) != 2:
            return None
        arg, address = node.args[index], node.args[1 - index]
        if (
            not isinstance(arg, str)
            or not isinstance(address, UnaryOpNode)
            or address.op != "&"
        ):
            return None
        if address.operand == arg:
            aliases.add(arg)
        sites.append(node)
    if not sites or not all(node.args[index] in aliases for node in sites):
        return None
    private = {
        node.name
        for node in _walk(caller.body)
        if type(node) is VariableNode and node.vtype == record and not node.qualifiers
    }
    if any(_parameter_name(param) in aliases for param in _parameters(caller)):
        return None
    if not aliases <= private or any(
        _declarations_of(caller, name) != 1 for name in aliases
    ):
        return None
    if any(text == callee.name for _, _, text in _texts(program)):
        return None
    direct = {id(node) for node in sites}
    if any(
        isinstance(node, FunctionCallNode)
        and _short_name(node.name) == callee.name
        and id(node) not in direct
        for node in _walk(program)
    ):
        return None

    return sites


def _address_place(argument, scope, fields, wanted):
    """An object that binds to a const reference without an implicit temporary."""
    places = [argument]
    while places:
        place = places.pop()
        if isinstance(place, TernaryOpNode):
            places.extend((place.true_expr, place.false_expr))
            continue
        indirect = isinstance(place, UnaryOpNode) and place.op == "*"
        path = _path(place.operand if indirect else place)
        if path is None:
            return False
        root, parts = path
        current = scope.get(root)
        for kind, name in parts:
            if kind == "member":
                member = fields.get(current, {}).get(name)
                current = type_words(member) if member and "&" not in member else None
            else:
                current = RecordTypes.element(current)
        if current != (f"{wanted} *" if indirect else wanted):
            return False
    return True


def _return_statement(function):
    return function.body[0] if isinstance(function.body, list) else function.body


_VALUE_OPERATORS = frozenset("+ - * / % << >> & | ^ == != < <= > >= && ||".split())


def _read_operands(node):
    """Operands that may consume a scalar value. In particular, neither & nor the comma operator does."""
    if isinstance(node, AssignmentNode) and node.operator == "=":
        return ("right",)
    if isinstance(node, (VariableNode, ReturnNode)):
        return ("value",)
    if isinstance(node, BinaryOpNode) and node.op in _VALUE_OPERATORS:
        return ("left", "right")
    if isinstance(node, UnaryOpNode) and node.op in ("+", "-", "!", "~"):
        return ("operand",)
    if isinstance(node, CastNode):
        return ("expression",)
    if isinstance(node, TernaryOpNode) or (
        isinstance(node, IfNode) and not node.if_chain
    ):
        return ("condition",)
    return ()


def _consumes_value(node, field, types, visible, result):
    """Require a built-in operation or scalar copy, with no overload or reference binding to the operand."""
    if isinstance(node, AssignmentNode):
        return promoted_type(types.type_of(node.left, visible)) is not None
    if isinstance(node, BinaryOpNode):
        other = node.right if field == "left" else node.left
        return promoted_type(types.type_of(other, visible)) is not None
    if isinstance(node, VariableNode):
        destination = node.vtype
    elif isinstance(node, ReturnNode):
        destination = result
    elif isinstance(node, CastNode):
        destination = node.target_type
    else:
        return True
    if reference_kind(destination):
        return False
    target = types.resolved(destination)
    return promoted_type(target) is not None or (
        isinstance(node, VariableNode) and target == "auto"
    )


def _scalar_reads(node, pending, types, parameters, scope, result):
    """Immediate *view(x) reads, with no escaping pointer or reference."""
    for field in _read_operands(node):
        read = getattr(node, field)
        if (
            not isinstance(read, UnaryOpNode)
            or read.op != "*"
            or id(read.operand) not in pending
        ):
            continue
        visible = {**parameters, **scope}
        if not _consumes_value(node, field, types, visible, result):
            continue
        call = read.operand
        if promoted_type(types.type_of(call.args[0], visible)) is not None:
            yield field, call


def _address_arguments(program, functions, helpers, record, fields):
    """The places passed to related accessors and any immediate reads of a temporary.

    Check every use before changing the parameters. Do not take the address of a value converted
    to the parameter type, or turn the address of a reference into the address of the caller's own copy.
    """
    pending = set()
    for node in _walk(program):
        if isinstance(node, FunctionCallNode) and _short_name(node.name) in helpers:
            if (
                not isinstance(node.name, str)
                or node.name not in helpers
                or len(node.args or []) != 1
            ):
                return None
            pending.add(id(node))
        elif (
            isinstance(node, (VariableNode, RangeForNode))
            and isinstance(node.name, str)
            and node.name in helpers
        ):
            return None
    # Between these helpers the argument will already be a pointer.
    pending.difference_update(
        id(_return_statement(helper).value) for helper in helpers.values()
    )
    if not pending or any(text in helpers for _, _, text in _texts(program)):
        return None

    def declared(node, scope):
        text = _parameter_type(node)
        # A local reference also hides a parameter of the same name.
        return "" if "&" in text else type_words(text)

    places, members, inferred, reads = [], [], [], []
    types = RecordTypes(program) if promoted_type(record) else None
    if types:
        # HIP also keeps functions in the program's statements. Account
        # for an accessor on each side of a binary operation.
        for name, helper in helpers.items():
            types.returns.setdefault(name, [helper])
    for function in functions:
        if any(_parameter_name(param) in helpers for param in _parameters(function)):
            return None
        if types:
            parameters = {
                _parameter_name(p): _parameter_type(p) for p in _parameters(function)
            }
        for node, scope in scoped_nodes(function.body, {}, declared):
            if types:
                for field, call in _scalar_reads(
                    node, pending, types, parameters, scope, function.return_type
                ):
                    if not _address_place(call.args[0], scope, fields, record):
                        reads.append((node, field, call.args[0]))
                        pending.remove(id(call))
            if isinstance(node, VariableNode) and id(node.value) in pending:
                tokens = _top_level_tokens(node.vtype)
                if [token for token in tokens if token != "const"] in (
                    ["auto"],
                    ["auto", "*"],
                ):
                    # In const auto* the pointee is const, as in the return
                    # type. In const auto and auto* const the pointer is too.
                    fixed = tokens[-2:] == ["*", "const"] or (
                        "*" not in tokens and "const" in tokens
                    )
                    inferred.append((node, fixed))
            if (
                isinstance(node, MemberAccessNode)
                and node.is_pointer
                and id(node.object) in pending
            ):
                arg = node.object.args[0]
                if isinstance(arg, FunctionCallNode) and arg.name == record:
                    # The temporary lives until the end of this expression, but has no address we can take.
                    members.append(node)
                    pending.remove(id(node.object))
            if id(node) not in pending:
                continue
            if not _address_place(node.args[0], scope, fields, record):
                return None
            places.append(node)
            pending.remove(id(node))
    return None if pending else (places, members, inferred, reads)


class ReferenceParameters:
    """How the reference parameters of every function of a CUDA or HIP program import; see the module docstring."""

    def __init__(self, program, *, target="cgl"):
        self.target = target
        self.aliases, self.record_fields = {}, {}
        for node in _walk(program):
            if (
                isinstance(node, TypeAliasNode)
                and not getattr(node, "array_sizes", None)
                and not getattr(node, "declarator_type_suffix", "")
            ):
                self.aliases[str(node.name)] = str(node.alias_type)
            elif isinstance(node, StructNode) and not isinstance(node, EnumNode):
                self.record_fields[str(node.name)] = {
                    str(member.name): str(member.vtype or "")
                    for member in getattr(node, "members", None) or []
                    if isinstance(member, VariableNode)
                }
        self.functions, self.module_names, read_only, records = _program_parts(program)
        self.writable_module_names = self.module_names - read_only
        self.pointer_records = _pointer_records(records)
        self.shadowed_types = self.aliases.keys() | records.keys()
        self.by_name = {}
        self.kinds, self.pointer_arguments = {}, {}
        self.pointer_outputs = set()
        self.resolved_types = {}
        declarators = {}
        instructions = []
        accessors = []
        for function in self.functions:
            if getattr(function, "generated_matrix_instruction", False):
                instructions.append(function)
            name = _short_name(getattr(function, "name", ""))
            self.by_name.setdefault(name, []).append(function)
            parameters = _parameters(function)
            kinds = []
            for index, param in enumerate(parameters):
                raw = self.resolve(_parameter_type(param))
                if raw not in declarators:
                    kind = reference_kind(raw)
                    output = kind == "pointer" or (
                        raw.count("*") >= 2 and _top_level_tokens(raw).count("*") >= 2
                    )
                    declarators[raw] = kind, _pointer_mode(raw), output
                kind, writable, output = declarators[raw]
                if output:
                    self.pointer_outputs.add(id(function))
                kinds.append(kind)
                if writable is not None:
                    pointers = self.pointer_arguments.setdefault(
                        (name, len(parameters)), {}
                    )
                    pointers[index] = pointers.get(index, False) or writable
            self.kinds[id(function)] = kinds
            if len(kinds) == 1 and kinds[0] == "const" and returns_pointer(function):
                accessors.append(function)
        if accessors:
            self._return_addresses(program, accessors)
        self.written = {id(function): set() for function in self.functions}
        self._find_writes()
        self._check_kinds()
        self.isolated = self._find_isolated()
        for function in self.functions:
            self._check_calls(function, program)
        if instructions:
            from .library_functions import drop_inlined_instructions

            drop_inlined_instructions(program, instructions)

    def _return_addresses(self, program, accessors):
        """Preserve the caller's address through a chain of const reference helpers."""
        roots, callers = [], {}
        for function in accessors:
            name = function.name
            param = _parameters(function)[0]
            record = type_words(_parameter_type(param))
            if (
                not isinstance(name, str)
                or not name.isidentifier()
                or len(self.by_name.get(name, ())) != 1
                or getattr(function, "template_parameters", None)
                or getattr(function, "generics", None)
                or (not record.isidentifier() and promoted_type(record) is None)
                or type_words(function.return_type) != f"{record} *"
            ):
                continue
            value = _return_statement(function).value
            if (
                isinstance(value, UnaryOpNode)
                and value.op == "&"
                and value.operand == _parameter_name(param)
            ):
                roots.append((record, function))
            elif (
                isinstance(value, FunctionCallNode)
                and isinstance(value.name, str)
                and value.args == [_parameter_name(param)]
            ):
                callers.setdefault((record, value.name), []).append(function)

        # Start at return &s. Each caller returns just one call on s, so a
        # cycle can never reach a root and is left alone.
        for record, root in roots:
            helpers, work = {}, [root]
            while work:
                helper = work.pop()
                helpers[helper.name] = helper
                work.extend(callers.get((record, helper.name), ()))
            self._return_address(program, helpers, record)

    def _return_address(self, program, helpers, record):
        sites = _address_arguments(
            program, self.functions, helpers, record, self.record_fields
        )
        if sites is None:
            return
        places, members, inferred, reads = sites
        # A reference can bind a converted temporary for the duration of
        # the expression. Read the converted value once, without taking
        # the address of an rvalue or a by-value parameter.
        for owner, field, argument in reads:
            setattr(owner, field, CastNode(record, argument))
        # Pointer lowering needs a pointer type on the local even when the
        # target replaces the call with the caller's address.
        for variable, fixed in inferred:
            result = helpers[variable.value.name].return_type
            variable.vtype = result + (" const" if fixed else "")
        for call in places:
            call.args[0] = UnaryOpNode("&", call.args[0])
        for member in members:
            member.object = member.object.args[0]
            member.is_pointer = False
        for name, function in helpers.items():
            param = _parameters(function)[0]
            if isinstance(param, dict):
                param["type"] = function.return_type
            else:
                param.vtype = function.return_type
            statement = _return_statement(function)
            if isinstance(statement.value, UnaryOpNode):
                statement.value = statement.value.operand
            self.kinds[id(function)][0] = None
            self.pointer_arguments[name, 1] = {0: False}

    def resolve(self, type_text):
        """``type_text`` with the program's type aliases replaced by their declarators, as in ``Ref`` -> ``State &``."""
        text = str(type_text or "")
        if not self.aliases:
            return text
        if text in self.resolved_types:
            return self.resolved_types[text]
        original = text
        for _ in range(8):
            parts = _ALIAS_WORDS.split(text)
            if not any(part in self.aliases for part in parts):
                break
            # Only alias names are replaced; every other word and separator is the rest of the declarator.
            text = "".join(
                self.aliases[part] if part in self.aliases else part for part in parts
            )
        self.resolved_types[original] = text
        return text

    # Modes -------------------------------------------------------------------------------------------------------
    def mode(self, function, index):
        """How to import a write or a reference whose address a pointer output may retain."""
        kinds = self.kinds.get(id(function))
        if kinds is None:
            kind = reference_kind(
                self.resolve(_parameter_type(_parameters(function)[index]))
            )
            if kind == "rvalue":
                self._refuse_rvalue(_parameter_name(_parameters(function)[index]))
            return "inout" if kind in ("lvalue", "pointer") else None
        if (
            kinds[index] in ("lvalue", "pointer")
            and index in self.written[id(function)]
        ):
            return "inout"
        if kinds[index] == "const" and id(function) in self.pointer_outputs:
            # A pointer output can keep the address of this const reference.
            # The inliner needs to distinguish it from a value parameter.
            return "in"
        return None

    def _inout_indices(self, name, count):
        indices = set()
        for candidate in self.by_name.get(_short_name(name), ()):
            if len(_parameters(candidate)) == count:
                indices.update(
                    index
                    for index in self.written[id(candidate)]
                    if self.kinds[id(candidate)][index]
                    in ("lvalue", "rvalue", "pointer")
                )
        return indices

    def _reference_indices(self, name, count):
        indices = set()
        for candidate in self.by_name.get(_short_name(name), ()):
            if len(_parameters(candidate)) == count:
                indices.update(
                    index
                    for index, kind in enumerate(self.kinds[id(candidate)])
                    if kind is not None
                )
        return indices

    # Writes ------------------------------------------------------------------------------------------------------
    def _decays(self, node, scope, *, writes, aliases=()):
        """An implicit array address is subject to the same copy rules as ``&a[0]``."""
        if isinstance(node, FunctionCallNode):
            args = node.args or []
            name = _short_name(node.name)
            if name not in self.by_name:
                # A builtin such as atomicAdd can write its pointer argument.
                for argument in args:
                    yield from _array_sources(
                        argument, scope, self.record_fields, aliases
                    )
            else:
                pointers = self.pointer_arguments.get((name, len(args)), {})
                for index, writable in pointers.items():
                    if writable or not writes:
                        yield from _array_sources(
                            args[index], scope, self.record_fields, aliases
                        )
            return
        if isinstance(node, VariableNode):
            raw = self.resolve(str(node.vtype or ""))
            scope[str(node.name)] = raw
            value = node.value
        elif isinstance(node, AssignmentNode) and isinstance(node.left, str):
            raw = scope.get(node.left, "")
            value = node.right
        else:
            return
        writable = _pointer_mode(raw)
        if (writable is not None and (writable or not writes)) or (
            isinstance(node, VariableNode)
            and "&" in raw
            and reference_kind(raw) == "lvalue"
        ):
            yield from _array_sources(value, scope, self.record_fields, aliases)

    def _direct_writes(self, function):
        """The parameters written in ``function``'s body, and the calls whose arguments may write one.

        Each call comes with the names of the parameters where it is made.
        """
        names = {
            _parameter_name(parameter): frozenset({index})
            for index, parameter in enumerate(_parameters(function))
            if self.kinds[id(function)][index] is not None
        }
        written, calls = set(), []
        if not names:
            return written, calls

        def record(target, names, method=False):
            positions = self._written_positions(function, names, target)
            if not positions:
                # A subscript or indirection through a pointer expression such as *(p + i).
                if isinstance(target, UnaryOpNode) and target.op == "*":
                    pointer = target.operand
                elif isinstance(target, ArrayAccessNode):
                    pointer = target.array
                else:
                    return
                for root in _array_sources(pointer, scope, self.record_fields, aliases):
                    record(root, names)
                return
            # A method call may mutate its object, so it writes an lvalue reference. On a forwarding or rvalue
            # reference it is taken as a call, as for the callables generic code invokes through ``F&& f``.
            written.update(
                position
                for position in positions
                if not method or self.kinds[id(function)][position] == "lvalue"
            )

        scope = {
            _parameter_name(p): self.resolve(_parameter_type(p))
            for p in _parameters(function)
        }
        aliases = set()
        arrays = any(
            _is_array(scope[name]) or type_words(scope[name]) in self.pointer_records
            for name in names
        )

        def decays(node):
            if not arrays or not isinstance(node, _DECAY_NODES):
                return []
            return list(self._decays(node, scope, writes=True, aliases=aliases))

        def bind(node, names):
            """The parameters that a local reference or a view of an array names ([dcl.ref]p5)."""
            if reference_kind(self.resolve(_parameter_type(node))) in (
                "lvalue",
                "rvalue",
                "pointer",
            ):
                bound = node.iterable if isinstance(node, RangeForNode) else node.value
                return self._written_positions(function, names, bound) or None
            view = next((root for root in decays(node) if root in names), None)
            if view is None:
                return None
            aliases.add(node.name)
            return names[view]

        for node, names in scoped_nodes(getattr(function, "body", None), names, bind):
            if isinstance(node, str):
                continue
            roots = decays(node)
            if isinstance(node, VariableNode):
                # Follow a local view to the actual writes, including those made by a callee. Reading through a view
                # needs no copy back.
                view = next((root for root in roots if root in names), None)
                roots = [root for root in roots if root != view]
            for root in roots:
                record(root, names)
            if isinstance(node, AssignmentNode):
                record(node.left, names)
            elif hasattr(node, "operand") and any(
                step in str(getattr(node, "op", "")) for step in ("++", "--")
            ):
                record(node.operand, names)
            elif isinstance(node, UnaryOpNode) and node.op == "&":
                record(node.operand, names)
            elif isinstance(node, FunctionCallNode):
                if isinstance(node.name, MemberAccessNode):
                    record(node.name.object, names, method=True)
                calls.append((node, names))
        return written, calls

    def _written_positions(self, function, names, target):
        """The indices of the parameters that writing ``target`` may write.

        Writing through a reference to a pointer (``p[i]``, ``*p``, ``p->m``) writes the pointee, not the pointer.
        """
        positions = set()
        for root, _access in lvalue_roots(target):
            for position in names.get(root, ()):
                if (
                    isinstance(target, str)
                    or self.kinds[id(function)][position] != "pointer"
                ):
                    positions.add(position)
        return frozenset(positions)

    def _find_writes(self):
        pending = {}
        for function in self.functions:
            written, calls = self._direct_writes(function)
            self.written[id(function)] = written
            pending[id(function)] = calls
        changed = True
        while changed:
            changed = False
            for function in self.functions:
                for node, names in pending[id(function)]:
                    arguments = list(getattr(node, "args", None) or [])
                    inout = self._inout_indices(node.name, len(arguments))
                    for index in inout:
                        if index >= len(arguments):
                            continue
                        positions = self._written_positions(
                            function, names, arguments[index]
                        )
                        if not positions <= self.written[id(function)]:
                            self.written[id(function)] |= positions
                            changed = True

    def _check_kinds(self):
        for function in self.functions:
            for index in sorted(self.written[id(function)]):
                if self.kinds[id(function)][index] == "rvalue":
                    self._refuse_rvalue(_parameter_name(_parameters(function)[index]))

    def _refuse_rvalue(self, name):
        raise ReferenceParameterError(
            f"parameter '{name}' is an rvalue reference the function writes, which CrossGL cannot express",
            target=self.target,
        )

    # Isolated callees --------------------------------------------------------------------------------------------
    def _locally_isolated(self, function):
        """Whether ``function``'s own parameters and body reach no memory but its references (module docstring)."""
        for parameter in _parameters(function):
            raw = self.resolve(_parameter_type(parameter))
            if "*" in _top_level_tokens(raw) or "[" in raw or "volatile" in raw:
                return False
            if set(_WORD.findall(raw)) & self.pointer_records:
                return False
        body = getattr(function, "body", None)
        for node in _walk(body):
            if _SHARED_STATE_NODE.search(type(node).__name__):
                if not (hasattr(node, "template") and is_half_conversion(node)):
                    return False
            if isinstance(node, CastNode) and "*" in str(node.target_type):
                return False
            if isinstance(node, FunctionCallNode):
                name = node.name
                if not isinstance(name, str):
                    return False
                if _short_name(name) not in self.by_name and _SHARED_STATE_CALL.search(
                    name
                ):
                    return False
        return not any(
            word in self.writable_module_names for word in _identifiers(body)
        )

    def _find_isolated(self):
        """The ids of the isolated functions: locally isolated, and calling only isolated functions of the program."""
        isolated = {
            id(function)
            for function in self.functions
            if self._locally_isolated(function)
        }
        changed = True
        while changed:
            changed = False
            for function in self.functions:
                if id(function) not in isolated:
                    continue
                for node in _walk(getattr(function, "body", None)):
                    if not isinstance(node, FunctionCallNode):
                        continue
                    callees = self.by_name.get(_short_name(node.name), ())
                    if any(id(callee) not in isolated for callee in callees):
                        isolated.discard(id(function))
                        changed = True
                        break
        return isolated

    def _copies_shared_argument(self, node, index, arguments, references, local):
        """Whether argument ``index`` of call ``node``, in memory others can reach, may bind its ``inout`` by copy."""
        callees = [
            callee
            for callee in self.by_name.get(_short_name(node.name), ())
            if len(_parameters(callee)) == len(arguments)
        ]
        if not callees or any(id(callee) not in self.isolated for callee in callees):
            return False
        if not _side_effect_free(arguments[index]):
            return False
        for other, argument in enumerate(arguments):
            address = isinstance(argument, UnaryOpNode) and argument.op == "&"
            if other == index or (other not in references and not address):
                continue
            path = _path(argument.operand if address else argument)
            if path is None or path[0] not in local:
                return False
        return True

    # Call sites --------------------------------------------------------------------------------------------------
    def _local_storage(self, function):
        """Names that denote storage only ``function`` itself reaches."""
        local, other = set(), set(self.module_names)
        scope = {}
        for index, parameter in enumerate(_parameters(function)):
            name = _parameter_name(parameter)
            raw = self.resolve(_parameter_type(parameter))
            scope[name] = raw
            if self.mode(function, index) == "inout" or (
                _is_storage_type(raw) and "[" not in raw
            ):
                local.add(name)
            else:
                other.add(name)
        for node in _walk(getattr(function, "body", None)):
            if isinstance(node, _DECAY_NODES):
                other.update(self._decays(node, scope, writes=False))
            if isinstance(node, VariableNode):
                qualifiers = {str(q) for q in getattr(node, "qualifiers", None) or []}
                raw = scope[str(node.name)]
                if (
                    type(node) is VariableNode
                    and not (qualifiers & _STORAGE_QUALIFIERS)
                    and _is_storage_type(raw)
                ):
                    local.add(str(node.name))
                else:
                    other.add(str(node.name))
            elif isinstance(node, RangeForNode):
                raw = self.resolve(str(node.vtype or ""))
                (local if _is_storage_type(raw) else other).add(str(node.name))
            elif isinstance(node, UnaryOpNode) and node.op == "&":
                root = _root(node.operand)
                if root is not None:
                    other.add(root)
        return local - other

    def _own_pointers(self, function):
        """Pointer variables of ``function`` that only it can move, wherever they point."""
        own, other = set(), set()
        for parameter in _parameters(function):
            raw = self.resolve(_parameter_type(parameter))
            if reference_kind(raw) is None and "*" in _top_level_tokens(raw):
                own.add(_parameter_name(parameter))
        for node in _walk(getattr(function, "body", None)):
            if type(node) is VariableNode:
                raw = self.resolve(str(node.vtype or ""))
                tokens = _top_level_tokens(raw)
                plain = "*" in tokens and "&" not in tokens and "[" not in raw
                (own if plain else other).add(str(node.name))
            elif isinstance(node, UnaryOpNode) and node.op == "&":
                other.add(_root(node.operand))
        return own - other

    def _reference_names(self, function):
        """Names ``function`` declares as references, which a copy in and out of the referred object cannot bind."""
        names = {
            _parameter_name(parameter)
            for index, parameter in enumerate(_parameters(function))
            if self.mode(function, index) != "inout"
            and reference_kind(self.resolve(_parameter_type(parameter))) is not None
        }
        for node in _walk(getattr(function, "body", None)):
            if isinstance(node, (VariableNode, RangeForNode)):
                raw = self.resolve(str(getattr(node, "vtype", "") or ""))
                if reference_kind(raw) is not None or "&" in raw:
                    names.add(str(node.name))
        return names

    def _record_pointer(self, program, caller, callee):
        """Pass a record by its address when a second pointer names the same local.

        A helper such as read_after_fill(&s, s) must see the write to s.data
        through both parameters before returning. Only rewrite a helper
        whose reference is used solely to access its array members.
        """
        params = _parameters(callee)
        kinds = self.kinds[id(callee)]
        if (
            callee is caller
            or len(params) != 2
            or kinds.count("lvalue") != 1
            or getattr(callee, "template_parameters", None)
            or getattr(callee, "generics", None)
            or not isinstance(callee.name, str)
            or not callee.name.isidentifier()
            or len(self.by_name[callee.name]) != 1
        ):
            return False
        index = kinds.index("lvalue")
        param = params[index]
        name = _parameter_name(param)
        record = type_words(_parameter_type(param))
        fields = self.record_fields.get(record)
        if (
            not fields
            or not record.isidentifier()
            or _top_level_tokens(_parameter_type(param)) != [record, "&"]
            or _top_level_tokens(_parameter_type(params[1 - index])) != [record, "*"]
            or any(
                isinstance(node, (VariableNode, RangeForNode)) and node.name == name
                for node in _walk(callee.body)
            )
        ):
            return False
        # A nested inout call may already have been checked under the
        # old parameter modes. Do not change the storage it can reach.
        if any(
            isinstance(node, FunctionCallNode)
            and self._inout_indices(node.name, len(node.args or []))
            for node in _walk(callee.body)
        ):
            return False
        members = []
        for owner, key, text in _texts(callee.body):
            if text != name:
                continue
            if (
                not isinstance(owner, MemberAccessNode)
                or key != "object"
                or owner.is_pointer
                or not _is_array(fields.get(owner.member))
            ):
                return False
            members.append(owner)
        if not members:
            return False

        sites = _record_pointer_calls(program, caller, callee, index, record)
        if not sites:
            return False

        if isinstance(param, dict):
            param["type"] = f"{record} *"
        else:
            param.vtype = f"{record} *"
        for member in members:
            member.is_pointer = True
        for node in sites:
            node.args[index] = UnaryOpNode("&", node.args[index])
        kinds[index] = None
        self.written[id(callee)].discard(index)
        self.pointer_arguments[callee.name, 2][index] = True
        return True

    def _check_calls(self, function, program):
        """Refuse the calls in ``function`` that copying, passing a pointer and inlining cannot express."""
        for _count in range(_MAX_INLINED_CALLS):
            refused = self._refused_call(function)
            if refused is None:
                return
            node, reason, local, pointers = refused
            count = len(node.args)
            overloads = self.by_name.get(_short_name(node.name), ())
            matches = [f for f in overloads if len(_parameters(f)) == count]
            references = self._inout_indices(node.name, count)
            if len(matches) == 1:
                if self._record_pointer(program, function, matches[0]):
                    continue
                if not inline_reference_call(
                    function, node, matches[0], references, local
                ):
                    break
            elif (
                len(matches) < 2
                or references != {0}
                or not inline_reference_store(
                    function, node, overloads, local, pointers, self.shadowed_types
                )
            ):
                break
        raise ReferenceParameterError(reason, target=self.target)

    def _refused_call(self, function):
        """The first call in ``function`` that a copy in and out cannot express, and why; ``None`` without one."""
        local = pointers = reference_locals = None
        for node in _walk(getattr(function, "body", None)):
            if not isinstance(node, FunctionCallNode):
                continue
            arguments = list(getattr(node, "args", None) or [])
            inout = self._inout_indices(node.name, len(arguments))
            if not inout:
                continue
            if local is None:
                local = self._local_storage(function)
                pointers = self._own_pointers(function)
                reference_locals = self._reference_names(function)
            references = self._reference_indices(node.name, len(arguments))
            name = _short_name(node.name)
            reached = []
            for index, argument in enumerate(arguments):
                address = isinstance(argument, UnaryOpNode) and argument.op == "&"
                if index not in references and not address:
                    continue
                path = _path(argument.operand if address else argument)
                moved = path is not None and not path[1] and path[0] in pointers
                if (
                    index in inout
                    and not moved
                    and (path is None or path[0] not in local)
                    and (
                        path is None
                        or path[0] in reference_locals
                        or not self._copies_shared_argument(
                            node, index, arguments, references, local
                        )
                    )
                ):
                    return (
                        node,
                        (
                            f"argument {index + 1} of '{name}' binds a reference parameter to storage that other "
                            "threads or other arguments can reach; CrossGL passes it in and out by copy"
                        ),
                        local,
                        pointers,
                    )
                if path is None:
                    continue
                for other in reached:
                    if other[0] == path[0] and _overlap(other[1], path[1]):
                        return (
                            node,
                            (
                                f"arguments of '{name}' pass overlapping parts of '{path[0]}' by reference; CrossGL "
                                "passes each in and out by copy"
                            ),
                            local,
                            pointers,
                        )
                reached.append(path)
        return None

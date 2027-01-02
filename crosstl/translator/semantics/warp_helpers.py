"""Inline the device functions that use CUDA warp intrinsics into the compute entries that call them.

The warp emulation (:mod:`.warp`) rewrites a warp intrinsic only inside a compute entry point: the exchange it writes
is sized and indexed by the entry's workgroup, and in a workgroup of several warps it must prove that every invocation
reaches the intrinsic, which depends on all the control flow from the entry down to it. CUDA code keeps its warp
reductions in device functions (``warp_reduce_sum``, a block-wide softmax or layer norm), so before the emulation runs,
this pass replaces each call that a compute entry makes to such a function with the function's body. The emulation then
sees every intrinsic inside the entry, under every condition that leads to it.

A call becomes, in the caller's statement list and in CUDA's evaluation order:

* one fresh local per by-value parameter, initialized from its argument (CUDA passes those by value);
* the body, with its locals renamed apart and the function's generic parameters replaced by the call's explicit type
  arguments or, failing those, by the types of the arguments that are declared with a bare generic parameter or a
  pointer or array of one;
* for a function that returns a value, a fresh local initialized with the returned value, which replaces the call.

A pointer or array parameter names its argument's storage where the argument is a plain name (a buffer, a workgroup
array or an array local) that the body does not assign. Another pointer initializes a pointer
variable; another array is refused. An ``inout`` or ``out`` parameter is copied in (for
``inout``) and copied back to its argument, which must be a side-effect-free place. A function is inlined when it calls
a warp intrinsic or a function that is inlined; the others stay calls. Once every entry is expanded, the inlined
functions nothing else calls are removed, so a whole-file translation does not write their intrinsics verbatim.

A function that returns early is first written with one ``return`` at its end (:mod:`.single_exit`).

The forms this cannot express keep a refusal: a ``return`` inside a loop or a ``switch``, a recursive call,
a call in an operand that is evaluated conditionally or repeatedly (the right side of ``&&`` or ``||``, a branch of
``?:``, an else-if, loop or update condition), a call whose statement has other side effects, an array argument that
is not a plain name, a call no overload or several overloads accept, and a generic parameter neither the call nor its
arguments bind.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..host_workgroup_size import is_compute_function_entry
from . import rewrite
from .hub_types import TypeScope, call_name, type_from_node
from .rewrite import child_slots, clone, get_child, is_pure, set_child
from .single_exit import can_write_single_exit, single_exit_body

__all__ = [
    "HelperInliner",
    "drop_uncalled_functions",
    "fresh_warp_name",
    "inline_warp_helpers",
    "refuse_returning_warp_helpers",
]

_REFERENCE_QUALIFIERS = frozenset({"inout", "out"})
_POINTER_TYPE_NAMES = frozenset({"ptr", "array"})
# What a pointer parameter says of the memory it points into, which a local pointer says the same way.
_MEMORY_QUALIFIERS = frozenset({"const", "constant", "device", "threadgroup"})


def _split_generic_call(name):
    """``("softmax", ["f32", "f32"])`` for ``softmax<f32, f32>``; ``(name, [])`` without explicit arguments."""
    text = str(name or "").strip()
    if "<" not in text or not text.endswith(">"):
        return text, []
    base, rest = text.split("<", 1)
    arguments, depth, current = [], 0, []
    for char in rest[:-1]:
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        elif char == "," and depth == 0:
            arguments.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if "".join(current).strip():
        arguments.append("".join(current).strip())
    return base.strip(), arguments


def _parse_type(text):
    """The CrossGL type node spelled ``text``, or ``None``."""
    from ..lexer import Lexer
    from ..parser import Parser

    try:
        parser = Parser(Lexer(f"{text} __cgl_type;").tokens)
        return parser.parse_type()
    except Exception:  # noqa: BLE001 - an unparsable spelling binds nothing
        return None


def _type_text(node):
    """A spelling of the type ``node`` that two equal types share, or ``None``."""
    if node is None:
        return None
    if isinstance(node, A.PrimitiveType):
        return str(node.name)
    if isinstance(node, A.VectorType):
        return f"vec{node.size}<{_type_text(node.element_type)}>"
    if isinstance(node, A.NamedType):
        arguments = [_type_text(argument) for argument in node.generic_args or []]
        return (
            f"{node.name}<{', '.join(map(str, arguments))}>" if arguments else node.name
        )
    if isinstance(node, A.ArrayType):
        return f"array<{_type_text(node.element_type)}>"
    if isinstance(node, A.PointerType):
        return f"ptr<{_type_text(node.pointee_type)}>"
    return repr(node)


def _element_type(node):
    """The element of a pointer, array or storage-array type node, or ``None``."""
    if isinstance(node, A.ArrayType):
        return node.element_type
    if isinstance(node, A.PointerType):
        return node.pointee_type
    if (
        isinstance(node, A.NamedType)
        and node.name in _POINTER_TYPE_NAMES
        and len(node.generic_args or []) == 1
    ):
        return node.generic_args[0]
    return None


def _is_pointer(kind):
    return isinstance(kind, A.PointerType) or (
        isinstance(kind, A.NamedType) and kind.name == "ptr"
    )


def _is_reference(parameter):
    """True for a parameter that names its argument's storage: a pointer or an array."""
    kind = getattr(parameter, "param_type", None)
    return isinstance(kind, (A.ArrayType, A.PointerType)) or (
        isinstance(kind, A.NamedType) and kind.name in _POINTER_TYPE_NAMES
    )


# The attributes that hold a type (:data:`.rewrite.SKIPPED_FIELDS`).
_TYPE_FIELDS = (
    "var_type",
    "vtype",
    "param_type",
    "return_type",
    "const_type",
    "member_type",
    "target_type",
    "constructor_type",
)


def _substitute_type(node, bound):
    """A copy of the type ``node`` with each generic parameter in ``bound`` replaced; ``node`` when none occurs."""
    if isinstance(node, (A.NamedType, A.PrimitiveType)) and not getattr(
        node, "generic_args", None
    ):
        concrete = bound.get(node.name)
        return clone(concrete) if concrete is not None else node
    changed = {}
    for field in ("element_type", "pointee_type", "referenced_type"):
        value = getattr(node, field, None)
        if isinstance(value, A.TypeNode):
            replacement = _substitute_type(value, bound)
            if replacement is not value:
                changed[field] = replacement
    arguments = getattr(node, "generic_args", None)
    if isinstance(arguments, list):
        replaced = [
            _substitute_type(item, bound) if isinstance(item, A.TypeNode) else item
            for item in arguments
        ]
        if any(new is not old for new, old in zip(replaced, arguments)):
            changed["generic_args"] = replaced
    if not changed:
        return node
    duplicate = copy.copy(node)
    for field, value in changed.items():
        setattr(duplicate, field, value)
    return duplicate


def _statements_of(body):
    if isinstance(body, A.BlockNode):
        return body.statements or []
    return body if isinstance(body, list) else [body]


def _walk(node):
    pending = [node]
    while pending:
        item = pending.pop()
        yield item
        for field, key in reversed(rewrite.child_slot_list(item)):
            pending.append(get_child(item, field, key))


def _assigned_names(body):
    """The plain names a body assigns, increments or decrements."""
    names = set()
    for node in (item for statement in body for item in _walk(statement)):
        target = None
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.op in ("++", "--"):
            target = node.operand
        if isinstance(target, A.IdentifierNode):
            names.add(target.name)
    return names


def _place_root(node):
    """The name of the variable that ``node`` is, or is a member or an element of."""
    while isinstance(node, (A.MemberAccessNode, A.ArrayAccessNode)):
        node = (
            node.object_expr
            if isinstance(node, A.MemberAccessNode)
            else node.array_expr
        )
    return node.name if isinstance(node, A.IdentifierNode) else None


def fresh_warp_name(stem, taken, next_index):
    """Take the first unused numeric suffix for ``stem`` in a growing set of names.

    Earlier suffixes stay taken, including those occupied by source declarations. Another pass may
    reserve more names in the same set, so the next suffix is a starting point only.
    """
    index = next_index.get(stem, 0)
    while (name := f"{stem}_{index}") in taken:
        index += 1
    taken.add(name)
    next_index[stem] = index + 1
    return name


class HelperInliner:
    """Writes the calls of selected functions out where they stand (module docstring).

    :mod:`.pointer_members` selects the functions that return a structure with pointers, and :mod:`.pointer_outputs`
    those that assign a pointer of their caller.
    """

    # Whether a ``return`` inside a loop may end the loop by itself.
    leaves_loops = False

    def __init__(self, program, is_intrinsic, refuse, names):
        self.program = program
        self.is_intrinsic = is_intrinsic
        self.refuse = refuse
        self.names = names
        self.next_index = {}
        self.scope = TypeScope(program)
        self.local_functions = []

    # Which functions are inlined -------------------------------------------------------------------------------
    def helpers(self, functions):
        """``name -> [function]`` of the functions with a body that are not compute entries."""
        found = {}
        for function in functions:
            if (
                isinstance(function, A.FunctionNode)
                and getattr(function, "body", None) is not None
                and not is_compute_function_entry(function)
            ):
                found.setdefault(function.name, []).append(function)
        return found

    def warp_functions(self, helpers):
        """Ids of the helpers that call a warp intrinsic, directly or through other such helpers."""
        calls, warp, names = [], set(), set()
        for group in helpers.values():
            for function in group:
                # The call graph includes names in types and attributes. Only an
                # intrinsic in a rewritable child selects a helper directly.
                direct, called = False, set()
                for node in function.walk():
                    direct = direct or self.is_intrinsic(node)
                    if isinstance(node, A.FunctionCallNode):
                        called.add(_split_generic_call(call_name(node))[0])
                if direct and any(self.is_intrinsic(node) for node in _walk(function)):
                    warp.add(id(function))
                    names.add(function.name)
                else:
                    calls.append((function, called))
        names = _calling_names(names, ((f.name, called) for f, called in calls))
        # A caller can reach any overload. An unrelated overload itself stays a call.
        warp.update(id(function) for function, called in calls if called & names)
        return warp, names

    # Entries ---------------------------------------------------------------------------------------------------
    def entry(self, entry, helpers, warp, warp_names):
        self.helpers_by_name, self.warp, self.warp_names = helpers, warp, warp_names
        self.scope.push()
        for parameter in entry.parameters or []:
            self.scope.declare(parameter.name, getattr(parameter, "param_type", None))
        if isinstance(entry.body, A.BlockNode):
            entry.body.statements = self.statements(entry.body.statements or [], ())
        elif isinstance(entry.body, list):
            entry.body[:] = self.statements(entry.body, ())
        self.scope.pop()

    def is_helper_call(self, node):
        return (
            isinstance(node, A.FunctionCallNode)
            and _split_generic_call(call_name(node))[0] in self.warp_names
        )

    def mentions(self, node):
        return node is not None and any(
            self.is_helper_call(item) for item in _walk(node)
        )

    def statements(self, items, stack):
        result = []
        for item in items:
            result.extend(self.statement(item, stack))
        return result

    def branch(self, node, stack):
        if node is None or not self.mentions(node):
            return node
        if isinstance(node, list):
            return self.statements(node, stack)
        rewritten = self.statement(node, stack)
        return rewritten[0] if len(rewritten) == 1 else A.BlockNode(rewritten)

    def forbid(self, node, where):
        if self.mentions(node):
            self.refuse(
                f"a call to a device function that uses CUDA warp intrinsics in {where}, "
                "which is not evaluated exactly once",
                "helper-conditional-evaluation",
                node,
            )

    def statement(self, node, stack):
        if isinstance(node, A.BlockNode):
            self.scope.push()
            node.statements = self.statements(node.statements or [], stack)
            self.scope.pop()
            return [node]
        if isinstance(node, A.VariableNode):
            prelude = self.hoist(node, ("initial_value",), stack)
            self.scope.declare(node.name, node.var_type)
            return prelude + [node]
        if isinstance(node, A.ExpressionStatementNode):
            if self.is_helper_call(node.expression):
                before, arguments = self.arguments(node.expression, stack)
                statements, result = self.expand(
                    node.expression, arguments, stack, value=False
                )
                return (
                    before + statements + ([node] if result is node.expression else [])
                )
            return self.hoist(node, ("expression",), stack) + [node]
        if isinstance(node, A.AssignmentNode):
            return self.hoist(node, ("target", "value"), stack) + [node]
        if isinstance(node, A.ReturnNode):
            return self.hoist(node, ("value",), stack) + [node]
        if isinstance(node, A.IfNode):
            prelude = self.hoist(node, ("condition",), stack)
            for condition in node.else_if_conditions or []:
                self.forbid(condition, "an else-if condition")
            set_child(node, "then_branch", None, self.branch(node.then_branch, stack))
            bodies = node.else_if_bodies or []
            bodies[:] = [self.branch(body, stack) for body in bodies]
            if node.else_branch is not None:
                set_child(
                    node, "else_branch", None, self.branch(node.else_branch, stack)
                )
            return prelude + [node]
        if isinstance(node, (A.ForNode, A.WhileNode, A.DoWhileNode)):
            prelude = []
            self.scope.push()
            if isinstance(node, A.ForNode) and isinstance(node.init, list):
                for part in node.init:
                    self.forbid(part, "one of several loop variables")
                    if isinstance(part, A.VariableNode):
                        self.scope.declare(part.name, part.var_type)
            elif isinstance(node, A.ForNode) and node.init is not None:
                init = self.statement(node.init, stack)
                prelude, node.init = init[:-1], init[-1]
            for field in ("condition", "update"):
                value = getattr(node, field, None)
                for part in value if isinstance(value, list) else [value]:
                    self.forbid(part, f"a loop {field}")
            set_child(node, "body", None, self.branch(node.body, stack))
            self.scope.pop()
            # A for-initializer's expansion runs once, before the loop; the loop's own variable stays scoped to it.
            return prelude + [node]
        if isinstance(node, A.SwitchNode):
            prelude = self.hoist(node, ("expression",), stack)
            for case in node.cases or []:
                self.forbid(getattr(case, "value", None), "a case label")
                self.scope.push()
                case.statements = self.statements(case.statements or [], stack)
                self.scope.pop()
            if node.default_case is not None:
                node.default_case = self.branch(node.default_case, stack)
            return prelude + [node]
        if self.mentions(node):
            self.refuse(
                "a call to a device function that uses CUDA warp intrinsics inside a "
                f"{type(node).__name__}",
                "helper-statement",
                node,
            )
        return [node]

    # Expressions -----------------------------------------------------------------------------------------------
    def hoist(self, owner, fields, stack):
        """Expand the helper calls under ``owner.fields`` into statements; each call becomes its result's name."""
        prelude, results = [], set()
        for field in fields:
            child = getattr(owner, field, None)
            if child is not None and self.mentions(child):
                replacement = self.expression(child, prelude, results, stack)
                if replacement is not child:
                    set_child(owner, field, None, replacement)
        if results and not all(
            self.off_path_pure(getattr(owner, field), results)
            for field in fields
            if getattr(owner, field, None) is not None
        ):
            self.refuse(
                "a call to a device function that uses CUDA warp intrinsics in a statement whose other "
                "operands have side effects",
                "helper-evaluation-order",
                owner,
            )
        return prelude

    def off_path_pure(self, node, ids):
        if id(node) in ids:
            return True
        if not any(id(item) in ids for item in _walk(node)):
            return self.is_repeatable(node)
        return all(
            self.off_path_pure(get_child(node, field, key), ids)
            for field, key in child_slots(node)
        )

    def expression(self, node, prelude, results, stack, conditional=False):
        if isinstance(node, (A.FunctionNode, A.LambdaNode)) or not self.mentions(node):
            return node
        if self.is_helper_call(node):
            if conditional:
                self.forbid(node, "a conditionally evaluated operand")
            before, arguments = self.arguments(node, stack, prelude, results)
            prelude.extend(before)
            statements, value = self.expand(node, arguments, stack, value=True)
            prelude.extend(statements)
            results.add(id(value))
            return value
        lazy = set()
        if isinstance(node, A.BinaryOpNode) and node.op in ("&&", "||"):
            lazy = {"right"}
        elif isinstance(node, A.TernaryOpNode):
            lazy = {"true_expr", "false_expr"}
        for field, key in rewrite.child_slot_list(node):
            child = get_child(node, field, key)
            replacement = self.expression(
                child, prelude, results, stack, conditional or field in lazy
            )
            if replacement is not child:
                set_child(node, field, key, replacement)
        return node

    def arguments(self, node, stack, prelude=None, results=None):
        """The statements that evaluate the call's nested helper calls, and its rewritten arguments."""
        before = []
        results = set() if results is None else results
        arguments = [
            self.expression(argument, before, results, stack)
            for argument in node.arguments or []
        ]
        return before, arguments

    # One call --------------------------------------------------------------------------------------------------
    def names_storage(self, parameter):
        """Whether ``parameter`` stands for its argument's name in the body, rather than for a local copy."""
        return _is_reference(parameter)

    def names_variable(self, parameter, argument):
        """Whether ``parameter`` stands for the variable ``argument``, whose changes the body makes in place."""
        return False

    def binds_reference(self, parameter):
        """Whether the parameter must keep the argument's storage even for non-name arguments."""
        return False

    def is_repeatable(self, node):
        """Whether evaluating ``node`` before or after the body of a call makes no difference."""
        return is_pure(node)

    def takes_address(self, body, name, seen=()):
        """Whether ``body`` has ``&name`` or ``&name.member``, or calls a written out function that does so by reference."""
        for node in (item for statement in body for item in _walk(statement)):
            if isinstance(node, A.UnaryOpNode) and node.op == "&":
                if _place_root(node.operand) == name:
                    return True
            elif isinstance(node, A.FunctionCallNode):
                given = [_place_root(argument) == name for argument in node.arguments]
                if not any(given):
                    continue
                base = _split_generic_call(call_name(node))[0]
                for function in self.helpers_by_name.get(base, []):
                    if id(function) not in self.warp or id(function) in seen:
                        continue
                    called = _statements_of(function.body)
                    if any(
                        here
                        and set(parameter.qualifiers or []) & _REFERENCE_QUALIFIERS
                        and self.takes_address(
                            called, parameter.name, (*seen, id(function))
                        )
                        for here, parameter in zip(given, function.parameters or [])
                    ):
                        return True
        return False

    def fresh(self, stem):
        return fresh_warp_name(stem, self.names, self.next_index)

    def resolve(self, node, base, arguments):
        candidates = [
            function
            for function in self.helpers_by_name.get(base, [])
            if len(function.parameters or []) == len(arguments)
        ]
        if len(candidates) > 1:
            exact = [
                function
                for function in candidates
                if all(
                    self.accepts(parameter, argument, function)
                    for parameter, argument in zip(function.parameters, arguments)
                )
            ]
            candidates = exact
        if len(candidates) != 1:
            self.refuse(
                f"a call to {base}, a device function that uses CUDA warp intrinsics, that "
                f"{'no' if not candidates else 'more than one'} overload of {base} accepts",
                "helper-overload",
                node,
            )
        return candidates[0]

    def accepts(self, parameter, argument, function):
        generic = {param.name for param in function.generic_params or []}
        expected = getattr(parameter, "param_type", None)
        if _type_text(expected) in generic:
            return True
        actual = self.scope.node_type(argument)
        if actual is not None and _type_text(actual) == _type_text(expected):
            return True
        wanted, inferred = type_from_node(expected), self.scope.infer(argument)
        return wanted is not None and inferred is not None and wanted == inferred

    def bindings(self, node, function, explicit, arguments):
        """``generic parameter name -> concrete type node`` for one call."""
        names = [param.name for param in function.generic_params or []]
        if len(explicit) > len(names):
            self.refuse(
                f"{len(explicit)} type arguments for {function.name}, which has {len(names)}",
                "helper-generic",
                node,
            )
        bound = {}
        for name, text in zip(names, explicit):
            bound[name] = _parse_type(text)
        for parameter, argument in zip(function.parameters or [], arguments):
            expected = getattr(parameter, "param_type", None)
            actual = self.scope.node_type(argument)
            if _type_text(expected) in names and _type_text(expected) not in bound:
                if actual is None:
                    inferred = self.scope.infer(argument)
                    actual = (
                        A.PrimitiveType(
                            {"i": "i32", "u": "u32", "f": "f32", "b": "bool"}[
                                inferred.kind
                            ]
                        )
                        if inferred is not None
                        and inferred.lanes == 1
                        and inferred.bits == 32
                        else None
                    )
                bound[_type_text(expected)] = actual
            pointee = _element_type(expected)
            if _type_text(pointee) in names and _type_text(pointee) not in bound:
                bound[_type_text(pointee)] = _element_type(actual)
        missing = [name for name in names if bound.get(name) is None]
        if missing:
            self.refuse(
                f"a call to the generic device function {function.name}, which uses CUDA warp intrinsics, "
                f"that binds no type to {', '.join(missing)}",
                "helper-generic",
                node,
            )
        return bound

    def expand(self, node, arguments, stack, value):
        """``(statements, result)`` replacing one call; ``result`` is ``None`` for a call evaluated for effect."""
        base, explicit = _split_generic_call(call_name(node))
        if base in stack:
            self.refuse(
                f"a recursive call to {base}, a device function that uses CUDA warp intrinsics",
                "helper-recursion",
                node,
            )
        function = self.resolve(node, base, arguments)
        if id(function) not in self.warp:
            # An overload without warp intrinsics stays a call, with its nested expansions hoisted out.
            node.arguments[:] = arguments
            return [], node
        bound = self.bindings(node, function, explicit, arguments)
        body = single_exit_body(
            function,
            _statements_of(function.body),
            self.fresh,
            leaves_loops=self.leaves_loops,
        )
        if body is None:
            _refuse_early_return(self.refuse, function)
        final = body[-1] if body and isinstance(body[-1], A.ReturnNode) else None
        return_type = self.substituted(clone(function.return_type), bound)
        void = _type_text(return_type) in (None, "void")
        if value and void:
            self.refuse(
                f"the value of {base}, which returns void", "helper-void-value", node
            )
        renames, statements, copies_back, places = {}, [], [], {}
        assigned = None
        for parameter, argument in zip(function.parameters or [], arguments):
            kind = self.substituted(clone(parameter.param_type), bound)
            qualifiers = set(getattr(parameter, "qualifiers", None) or [])
            if isinstance(argument, A.IdentifierNode) and self.names_variable(
                parameter, argument
            ):
                renames[parameter.name] = argument.name
                continue
            if self.names_storage(parameter):
                named = isinstance(argument, A.IdentifierNode)
                if named and assigned is None:
                    assigned = _assigned_names(body)
                if not named or parameter.name in assigned:
                    if _is_pointer(kind):
                        # The parameter is a pointer variable of the function.
                        local = self.fresh(parameter.name)
                        renames[parameter.name] = local
                        statements.append(A.VariableNode(local, kind, argument))
                        continue
                    self.refuse(
                        f"pointer argument {parameter.name} of {base}, a device function that uses CUDA warp "
                        "intrinsics, which is not a plain name the function leaves unassigned",
                        "helper-pointer-argument",
                        node,
                    )
                renames[parameter.name] = argument.name
                continue
            local = self.fresh(parameter.name)
            renames[parameter.name] = local
            if self.binds_reference(parameter):
                reference = A.ReferenceType(kind, is_mutable="in" not in qualifiers)
                statements.append(A.VariableNode(local, reference, argument))
                continue
            if qualifiers & _REFERENCE_QUALIFIERS:
                if not is_pure(argument):
                    self.refuse(
                        f"argument {parameter.name} of {base} is not a side-effect-free place",
                        "helper-reference-argument",
                        node,
                    )
                if self.takes_address(body, parameter.name):
                    # The pointer may outlive the call, and has to point at the argument and not at a copy.
                    places[local] = argument
                    continue
                copies_back.append(
                    A.ExpressionStatementNode(
                        A.AssignmentNode(clone(argument), A.IdentifierNode(local))
                    )
                )
            initial = None if "out" in qualifiers else argument
            kept = [q for q in parameter.qualifiers or [] if q in _MEMORY_QUALIFIERS]
            statements.append(A.VariableNode(local, kind, initial, qualifiers=kept))
        for statement in body:
            self.substituted(statement, bound)
        body = self.renamed(body, renames)
        for local, argument in places.items():
            for statement in body:
                rewrite.replace_identifier(statement, local, argument)
        result = None
        if final is not None:
            body.pop()
            if final.value is not None and not void:
                name = self.fresh(f"{base}_result")
                body.append(A.VariableNode(name, return_type, final.value))
                result = A.IdentifierNode(name)
        statements.extend(body)
        statements.extend(copies_back)
        if value and result is None:
            self.refuse(
                f"the value of {base}, which has no final return",
                "helper-void-value",
                node,
            )
        return self.statements(statements, stack + (base,)), result

    # Generic substitution and renaming -------------------------------------------------------------------------
    def substituted(self, node, bound):
        """``node`` with each generic parameter in ``bound`` replaced by its concrete type, in place.

        Types are not structural children (:data:`.rewrite.SKIPPED_FIELDS`) and :func:`.rewrite.clone` shares them,
        so each type field gets a substituted copy instead of being edited.
        """
        if not bound or node is None:
            return node
        if isinstance(node, A.TypeNode):
            return _substitute_type(node, bound)
        for field in _TYPE_FIELDS:
            value = getattr(node, field, None)
            if isinstance(value, A.TypeNode):
                replacement = _substitute_type(value, bound)
                if replacement is not value:
                    for name, item in list(vars(node).items()):
                        if item is value:
                            setattr(node, name, replacement)
        if isinstance(getattr(node, "generic_args", None), list):
            node.generic_args = [
                _substitute_type(item, bound) if isinstance(item, A.TypeNode) else item
                for item in node.generic_args
            ]
        if isinstance(node, A.FunctionCallNode):
            base, explicit = _split_generic_call(call_name(node))
            if base in bound and not explicit:
                node.function = A.IdentifierNode(_type_text(bound[base]))
                node.name = node.function
            elif explicit:
                spelled = [
                    _type_text(bound[text]) if text in bound else text
                    for text in explicit
                ]
                node.function = A.IdentifierNode(f"{base}<{', '.join(spelled)}>")
                node.name = node.function
        for field, key in rewrite.child_slot_list(node):
            child = get_child(node, field, key)
            replacement = self.substituted(child, bound)
            if replacement is not child:
                set_child(node, field, key, replacement)
        return node

    def renamed(self, body, renames):
        """``body`` with every local renamed apart and each parameter read through ``renames``."""
        scopes = [dict(renames)]

        def lookup(name):
            for scope in reversed(scopes):
                if name in scope:
                    return scope[name]
            return None

        def visit(node):
            if isinstance(node, A.IdentifierNode):
                target = lookup(node.name)
                if target is not None:
                    node.name = target
                return
            if isinstance(node, (A.FunctionNode, A.LambdaNode)):
                return
            opens = isinstance(
                node, (A.BlockNode, A.ForNode, A.WhileNode, A.DoWhileNode)
            )
            if opens:
                scopes.append({})
            if isinstance(node, A.VariableNode):
                if node.initial_value is not None:
                    visit(node.initial_value)
                for field, key in rewrite.child_slot_list(node):
                    child = get_child(node, field, key)
                    if child is not node.initial_value:
                        visit(child)
                local = self.fresh(node.name)
                scopes[-1][node.name] = local
                node.name = local
                return
            for field, key in rewrite.child_slot_list(node):
                child = get_child(node, field, key)
                if (
                    isinstance(node, A.FunctionCallNode)
                    and field == "function"
                    and isinstance(child, A.IdentifierNode)
                ):
                    continue
                visit(child)
            if opens:
                scopes.pop()

        for statement in body:
            visit(statement)
        return body


def _calling_names(names, calls):
    """The function names that lead to one of ``names``, following each call edge backwards once."""
    if not names:
        return set()
    callers = {}
    for caller, called in calls:
        for name in called:
            callers.setdefault(name, set()).add(caller)
    reached, pending = set(names), list(names)
    while pending:
        for caller in callers.get(pending.pop(), ()):
            if caller not in reached:
                reached.add(caller)
                pending.append(caller)
    return reached


def _references(program, skipped):
    """The names called or read anywhere in ``program`` outside the functions in ``skipped``."""
    names = set()

    def visit(node):
        if id(node) in skipped:
            return
        if isinstance(node, A.FunctionCallNode):
            names.add(_split_generic_call(call_name(node))[0])
        elif isinstance(node, A.IdentifierNode):
            names.add(node.name)
        for field, key in rewrite.child_slot_list(node):
            visit(get_child(node, field, key))

    visit(program)
    return names


def _called_functions(program, helpers, warp):
    """Ids of the ``warp`` functions some code outside them calls, directly or through other ``warp`` functions."""
    # Scan the roots once, then only the bodies reached from those roots. A
    # reference to an overloaded name keeps each of its candidate definitions.
    skipped = set(warp)
    if not skipped:
        return set()
    pending = list(_references(program, skipped))
    remaining, called = dict(helpers), set()
    while pending:
        for function in remaining.pop(pending.pop(), ()):
            key = id(function)
            if key in skipped:
                skipped.remove(key)
                called.add(key)
                pending.extend(_references(function, skipped))
    return called


def _returns_early(function):
    """Whether ``function`` has a ``return`` that cannot be written as its last statement."""
    return not can_write_single_exit(_statements_of(function.body))


def _function_lists(program):
    """The module's list of functions, and the one of each stage."""
    stages = getattr(program, "stages", None) or {}
    stage_list = list(stages.values()) if isinstance(stages, dict) else list(stages)
    lists = [getattr(program, "functions", None) or []]
    lists += [getattr(stage, "local_functions", None) or [] for stage in stage_list]
    return lists, stage_list


def refuse_returning_warp_helpers(program, is_intrinsic, refuse, selected) -> None:
    """Refuse, before the other passes run, the helpers with an early ``return`` that the expansion would refuse.

    A library of kernels is instantiated in full before its passes run, so finding this out in the middle of them
    costs most of a translation. Only helpers without overloads count, because an overload is chosen by its types.
    ``is_intrinsic(name)`` says whether a call of ``name`` is a warp intrinsic.
    """
    lists, stages = _function_lists(program)
    helpers, calls, entries = {}, {}, []
    for function in (function for group in lists for function in group):
        if not isinstance(function, A.FunctionNode) or function.body is None:
            continue
        if is_compute_function_entry(function):
            entries.append((function, function))
            continue
        helpers.setdefault(function.name, []).append(function)
        calls.setdefault(function.name, set()).update(_called_names(function))
    entries += [
        (stage, entry)
        for stage in stages
        if (entry := _compute_entry(stage)) is not None
    ]
    warp = {name for name, called in calls.items() if any(map(is_intrinsic, called))}
    warp = _calling_names(warp, calls.items())
    returning = {
        name: helpers[name][0]
        for name in warp
        if len(helpers[name]) == 1 and _returns_early(helpers[name][0])
    }
    if not returning:
        return
    for _stage, entry in entries:
        if not selected(entry):
            continue
        reached, pending = set(), _called_names(entry)
        while pending:
            reached |= pending
            pending = set().union(*(calls.get(name, ()) for name in pending)) - reached
        for name in sorted(reached & set(returning)):
            _refuse_early_return(refuse, returning[name])


def _refuse_early_return(refuse, function):
    refuse(
        f"{function.name}, a device function that uses CUDA warp intrinsics, returns from "
        "inside a loop or a switch",
        "helper-early-return",
        function,
    )


def _compute_entry(stage):
    """The entry function of ``stage``, or ``None`` when it is no compute stage."""
    entry = getattr(stage, "entry_point", None)
    kind = getattr(stage, "stage", None)
    if str(getattr(kind, "value", kind)) != "compute":
        return None
    return entry if isinstance(entry, A.FunctionNode) else None


def _called_names(function):
    return {
        _split_generic_call(call_name(node))[0]
        for node in function.walk()
        if isinstance(node, A.FunctionCallNode)
    }


def inline_warp_helpers(program, is_intrinsic, refuse, names, selected=None) -> None:
    """Inline into each compute entry the device functions that use CUDA warp intrinsics (module docstring).

    ``is_intrinsic(node)`` says whether a call node is a warp intrinsic, ``refuse(what, reason_code, node)`` raises
    the warp diagnostic, ``names`` is the set of names in use, which the fresh names join, and ``selected(entry)``
    says whether an entry is translated (all are by default); the others are left as they are.
    """
    selected = selected or (lambda function: True)
    inliner = HelperInliner(program, is_intrinsic, refuse, names)
    lists, stage_list = _function_lists(program)
    module = lists[0]
    helpers = inliner.helpers([function for group in lists for function in group])
    warp, warp_names = inliner.warp_functions(helpers)
    if not warp:
        return
    called = _called_functions(program, helpers, warp)
    for function in module:
        if (
            is_compute_function_entry(function)
            and getattr(function, "body", None) is not None
            and selected(function)
        ):
            inliner.entry(function, helpers, warp, warp_names)
    for stage in stage_list:
        entry = _compute_entry(stage)
        if entry is not None and selected(entry):
            inliner.entry(entry, helpers, warp, warp_names)
    # The warp emulation refuses the intrinsics left outside compute entries. A function nothing called before the
    # expansion was not inlined, so it stays, and is refused rather than dropped.
    drop_uncalled_functions(program, lists, helpers, called)


def drop_uncalled_functions(program, lists, helpers, called):
    """Remove the functions with the ids ``called`` that nothing calls any more.

    A function some code still calls stays, and so does every function it calls.
    """
    skipped = set(called)
    skipped -= _called_functions(program, helpers, skipped)
    for group in lists:
        group[:] = [function for function in group if id(function) not in skipped]

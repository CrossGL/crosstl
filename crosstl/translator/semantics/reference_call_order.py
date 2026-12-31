"""Arguments that write what another argument of the call refers to.

A Metal reference names its argument for the whole call (C++14 [dcl.ref]), so the function below sees what ``next``
wrote, and so does a ``const`` method of the structure that ``next`` changes::

    uint mix(thread uint& seed, uint value);    mix(seed, next(seed));
    uint peek(uint value) const;                rng.peek(rng.next());

So do the references of CUDA and HIP. The targets pass values instead: a ``const`` reference as a copy, and the others by
value-result in HLSL and GLSL. They copy ``seed`` before they evaluate ``next(seed)`` (GLSL 4.60 section 6.1.1), use the
old value, and store it over the new one when the call returns. :func:`evaluate_writes_before_references` evaluates the
arguments up to the last one that writes such a variable before the call, in front of the statement where nothing else in
it runs earlier::

    uint argument_0 = next(seed); x = mix(seed, argument_0);

and in a comma expression in other places, such as a branch of ``?:``, the right side of ``&&`` or a loop's condition::

    while ((argument_0 = next(seed), mix(seed, argument_0)) > 4)

The order of the arguments among each other stays: from left to right, as Apple's compiler evaluates them.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions
from .match_values import type_node
from .overloaded_functions import fitting_overloads
from .rewrite import child_slot_list, get_child, iter_subtree_nodes, set_child
from .scoped_walk import ScopedWalker
from .statement_split import StatementSplitter
from .written_stage_inputs import INTRINSIC_OUTPUT_ARGUMENTS

__all__ = [
    "FunctionWrites",
    "ReferenceCallOrderError",
    "argument_reference",
    "evaluate_writes_before_references",
]

# These have references and pointers of their own: only what they pass as a copy, a ``const`` reference, is at stake.
_POINTING = frozenset({"cuda", "hip", "opencl", "rust", "rust-gpu", "mojo"})
_REFERRING = frozenset({"metal"})
# C++ sources whose references name no address space, ``uint& seed``. The importers read them as ``inout``.
_REFERENCE_SOURCES = frozenset({"cuda", "hip"})
_SPACES = frozenset({"thread", "threadgroup", "device", "ray_data", "object_data"})
_BUFFERS = frozenset({"device", "global", "storage", "constant", "uniform"})
_WRITTEN = frozenset({"inout", "out"})
_STEPS = frozenset({"++", "--"})
_CONDITIONAL = frozenset({"&&", "||", "and", "or"})
_NOT_ENTERED = (A.LambdaNode, A.MatchNode, A.BlockNode)
# The expression that a statement evaluates once, before anything it contains runs.
_EVALUATED = (
    (A.ReturnNode, "value"),
    (A.IfNode, "condition"),
    (A.SwitchNode, "expression"),
    (A.VariableNode, "initial_value"),
    (A.ExpressionStatementNode, "expression"),
)
_REPEATED = (
    (A.ForNode, ("init", "condition", "update")),
    (A.WhileNode, ("condition",)),
    (A.DoWhileNode, ("condition",)),
)


class ReferenceCallOrderError(TranslationDiagnostic):
    """An argument that has to be evaluated before its call and has no type that is known."""

    def __init__(self, function_name, position, target, source_location=None):
        super().__init__(
            f"argument {position + 1} of {function_name}() writes a variable that the call also passes by reference, "
            "and its type is not known here; store it in a variable before the call",
            target=target,
            code=f"{CODE_PREFIX}reference-call-order-unsupported",
            source_location=source_location,
        )


def _names(values):
    return {str(getattr(value, "name", value)).lower() for value in values or []}


def _place(expression):
    """The variable that ``expression`` designates a part of, points into or takes the address of, or ``None``."""
    while expression is not None:
        if isinstance(expression, A.IdentifierNode):
            return expression.name
        if isinstance(expression, A.ArrayAccessNode):
            expression = expression.array_expr
        elif isinstance(expression, A.MemberAccessNode):
            expression = expression.object_expr
        elif isinstance(expression, A.SwizzleNode):
            expression = expression.vector_expr
        elif isinstance(expression, A.PointerAccessNode):
            expression = expression.pointer_expr
        elif isinstance(expression, A.UnaryOpNode) and expression.operator in "*&":
            expression = expression.operand
        elif isinstance(expression, A.BinaryOpNode) and expression.operator in "+-":
            expression = expression.left
        elif isinstance(expression, (A.CastNode, A.PointerReinterpretNode)):
            expression = expression.expression
        elif (
            isinstance(expression, A.FunctionCallNode)
            and call_name(expression) == "buffer_load"
        ):
            expression = expression.arguments[0]
        else:
            return None
    return None


class _Reference:
    """How a parameter refers to its argument."""

    def __init__(self, parameter):
        declared = parameter.param_type
        qualifiers = _names(parameter.qualifiers)
        self.pointer = isinstance(declared, A.PointerType)
        self.copied = not self.pointer and not qualifiers & _WRITTEN
        self.type = declared.pointee_type if self.pointer else declared
        spaces = qualifiers & _SPACES
        if self.pointer and declared.address_space:
            spaces = {str(declared.address_space).lower()}
        self.space = next(iter(spaces), None)
        # Without an address space, ``inout`` is the value-result of GLSL and HLSL, which copies at its turn.
        self.names_argument = self.pointer or bool(spaces)
        self.writes = not self.copied and "const" not in qualifiers


def argument_reference(parameter):
    """How ``parameter`` refers to its argument, or ``None`` when it is a value."""
    declared = getattr(parameter, "param_type", None)
    qualifiers = _names(getattr(parameter, "qualifiers", None))
    if (
        isinstance(declared, A.PointerType)
        or qualifiers & _SPACES
        or qualifiers & _WRITTEN
    ):
        return _Reference(parameter)
    return None


class _Write:
    """A variable that evaluating an expression can change."""

    def __init__(self, name, space=None, type_=None):
        self.name = name
        self.space = space
        self.type = type_


class FunctionWrites:
    """What the functions of a program write through their parameters."""

    def __init__(self, program):
        self.groups = {}
        for function in iter_functions(program):
            key = (function.name, len(function.parameters or []))
            self.groups.setdefault(key, []).append(function)
        self.references = {
            key: self._group_references(functions)
            for key, functions in self.groups.items()
        }
        self.structs = {}
        self.written = set()
        self._find_written()

    @staticmethod
    def _group_references(functions):
        found = {}
        for function in functions:
            for position, parameter in enumerate(function.parameters or []):
                reference = argument_reference(parameter)
                if reference is None:
                    continue
                known = found.setdefault(position, reference)
                known.writes = known.writes or reference.writes
        return found

    def key(self, call):
        return call_name(call), len(call.arguments or [])

    def _find_written(self):
        """Fill ``written`` with the parameters, as (key, position), that a call may write through."""
        passed = {}
        for key, functions in self.groups.items():
            references = self.references[key]
            for function in functions:
                own = {
                    parameter.name: (key, position)
                    for position, parameter in enumerate(function.parameters or [])
                    if position in references and references[position].writes
                }
                if not own:
                    continue
                if function.body is None:
                    self.written.update(own.values())
                    continue
                self._read(function, own, passed)
        pending = list(self.written)
        while pending:
            for caller in passed.get(pending.pop(), ()):
                if caller not in self.written:
                    self.written.add(caller)
                    pending.append(caller)

    def _read(self, function, own, passed):
        body = function.body if isinstance(function.body, list) else [function.body]
        given = set()

        def write(expression):
            place = own.get(_place(expression))
            if place is not None:
                self.written.add(place)

        for node in (node for root in body for node in iter_subtree_nodes(root)):
            if isinstance(node, A.AssignmentNode):
                write(node.target)
            elif isinstance(node, A.UnaryOpNode):
                if node.operator in _STEPS:
                    write(node.operand)
                elif node.operator == "&" and id(node) not in given:
                    write(node.operand)
            elif isinstance(node, A.VariableNode):
                if isinstance(node.var_type, (A.PointerType, A.ReferenceType)):
                    write(node.initial_value)
            elif isinstance(node, A.FunctionCallNode):
                arguments = node.arguments or []
                callee = self.key(node)
                if callee not in self.groups:
                    for argument in arguments:
                        if self._changes(node, argument):
                            write(argument)
                    continue
                for position in self.references[callee]:
                    given.add(id(arguments[position]))
                    place = own.get(_place(arguments[position]))
                    if place is not None:
                        passed.setdefault((callee, position), set()).add(place)

    @staticmethod
    def _changes(call, argument):
        """Whether the built-in function of ``call`` may write to ``argument``."""
        name = call_name(call) or ""
        arguments = call.arguments or []
        position = next(i for i, given in enumerate(arguments) if given is argument)
        if position in INTRINSIC_OUTPUT_ARGUMENTS.get(name, ()):
            return True
        if isinstance(argument, A.UnaryOpNode) and argument.operator == "&":
            return True
        return position == 0 and (
            name.lower().startswith(("atomic", "interlocked")) or name == "buffer_store"
        )

    def writes(self, expression, *, reads=None, callees=None):
        """Yield what evaluating ``expression`` can change.

        When collecting expression effects, also record the identifiers and calls
        during this walk. Callers interested only in writes still stream them.
        """
        for node in iter_subtree_nodes(expression):
            if reads is not None and isinstance(node, A.IdentifierNode):
                reads.add(node.name)
            elif isinstance(node, A.AssignmentNode):
                yield _Write(_place(node.target))
            elif isinstance(node, A.UnaryOpNode):
                if node.operator in _STEPS:
                    yield _Write(_place(node.operand))
            elif isinstance(node, A.FunctionCallNode):
                arguments = node.arguments or []
                callee = self.key(node)
                if callees is not None:
                    callees.add(callee[0])
                if callee not in self.groups:
                    for argument in arguments:
                        if self._changes(node, argument):
                            yield _Write(_place(argument))
                    continue
                for position, reference in self.references[callee].items():
                    if (callee, position) in self.written:
                        yield _Write(
                            _place(arguments[position]), reference.space, reference.type
                        )


def _reads(expression):
    return {
        node.name
        for node in iter_subtree_nodes(expression)
        if isinstance(node, A.IdentifierNode)
    }


def _is_constant(expression):
    return all(
        isinstance(node, (A.LiteralNode, A.BinaryOpNode, A.UnaryOpNode))
        for node in iter_subtree_nodes(expression)
    )


class _Calls(ScopedWalker):
    """Finds the calls to change, and the types of the arguments to evaluate before them."""

    infers_locals = True

    def __init__(self, program, target, functions, references=False):
        super().__init__(program)
        self.target = target
        self.all_references = references
        self.functions = functions
        self.found = (
            {}
        )  # id of a call -> [(slots from the call, type)] of what runs before it
        self.calls = []  # The nodes themselves, so that no other one gets their id.
        self.own = {}

    def run(self, function, stage):
        self.own = {
            parameter.name: reference
            for parameter in function.parameters or []
            if (reference := argument_reference(parameter)) is not None
        }
        super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        key = self.functions.key(node)
        references = self.functions.references.get(key)
        if not references or len(node.arguments) < 2:
            return
        copied = {
            position: _place(node.arguments[position])
            for position, reference in references.items()
            if self._is_copied(reference)
        }
        if not copied:
            return
        written = [list(self.functions.writes(a)) for a in node.arguments]
        last = max(
            (
                position
                for position, writes in enumerate(written)
                if any(
                    self._meet(name, references[at], write)
                    for at, name in copied.items()
                    if at != position
                    for write in writes
                )
            ),
            default=None,
        )
        if last is not None:
            steps = self._steps(node, key, references, written, last)
            if steps:
                self.calls.append(node)
                self.found[id(node)] = steps

    def _is_copied(self, reference):
        if not (reference.names_argument or self.all_references):
            return False
        if self.target in _POINTING:
            return reference.copied
        # Buffers are passed as they are, and so is what a pointer into one designates.
        return not reference.pointer or reference.space not in _BUFFERS

    def _meet(self, name, reference, write):
        """Whether ``write`` can change the variable ``name`` that ``reference`` is given."""
        if name is None:
            return False
        if name == write.name:
            return True
        if reference.space and write.space and reference.space != write.space:
            return False
        first, second = self._points(name), self._points(write.name)
        if not first and not second or not (first and second or 2 in (first, second)):
            return False
        return self._may_share(reference.type, write.type or self._type_of(write.name))

    def _points(self, name):
        """0 for a variable of the function, 1 for its reference to one of a caller, 2 for a pointer variable."""
        if name in self.own:
            return 1
        return 2 if isinstance(self.scope.lookup(name or ""), A.PointerType) else 0

    def _type_of(self, name):
        declared = self.scope.lookup(name or "")
        return getattr(declared, "pointee_type", declared)

    def _may_share(self, first, second):
        """Whether memory of one type can be a part of memory of the other."""
        if first is None or second is None:
            return True
        return self._holds(first, second, set()) or self._holds(second, first, set())

    def _holds(self, outer, inner, seen):
        while isinstance(outer, (A.ArrayType, A.VectorType, A.MatrixType)):
            if str(outer) == str(inner):
                return True
            outer = outer.element_type
        if str(outer) == str(inner):
            return True
        name = getattr(outer, "name", None)
        members = self.scope.structs.get(name)
        if members is None or name in seen:
            return False
        seen.add(name)
        return any(
            self._holds(member, inner, seen)
            for member in members.values()
            if member is not None
        )

    def _steps(self, call, key, references, written, last):
        steps = []
        for position, argument in enumerate(call.arguments[: last + 1]):
            later = {
                write.name
                for writes in written[position + 1 : last + 1]
                for write in writes
            }
            if position in references:
                if not references[position].pointer:
                    self._index_steps(argument, ("arguments", position), later, steps)
                continue
            if _is_constant(argument):
                continue
            if not written[position] and not _reads(argument) & later:
                continue
            declared = self._value_type(call, key, position, argument)
            if declared is None:
                raise ReferenceCallOrderError(
                    call_name(call),
                    position,
                    self.target,
                    getattr(call, "source_location", None),
                )
            steps.append(([("arguments", position)], declared))
        return steps

    def _index_steps(self, argument, slot, later, steps):
        """Keep the element that ``argument`` designates at its turn."""
        path = [slot]
        while isinstance(argument, (A.ArrayAccessNode, A.MemberAccessNode)):
            if isinstance(argument, A.MemberAccessNode):
                path = [*path, ("object_expr", None)]
                argument = argument.object_expr
                continue
            index = argument.index_expr
            if not _is_constant(index) and (
                _reads(index) & later or any(self.functions.writes(index))
            ):
                found = self.scope.infer(index)
                if found is not None:
                    steps.append(([*path, ("index_expr", None)], type_node(found)))
            path = [*path, ("array_expr", None)]
            argument = argument.array_expr

    def _value_type(self, call, key, position, argument):
        functions = self.functions.groups[key]
        if len(functions) > 1:
            functions = fitting_overloads(functions, call, self.scope)
        if len(functions) == 1:
            declared = functions[0].parameters[position].param_type
            generics = {p.name for p in functions[0].generic_params or []}
            named = {getattr(n, "name", None) for n in iter_subtree_nodes(declared)}
            if not generics & named:
                return declared
        found = self.scope.infer(argument)
        if found is not None:
            return type_node(found)
        declared = self.scope.node_type(argument)
        if declared is None and isinstance(argument, A.FunctionCallNode):
            declared = self.scope.functions.get(call_name(argument))
        return declared


class _Splitter(StatementSplitter):
    def __init__(self, program, functions, calls):
        super().__init__(program)
        self.functions = functions
        self.found = calls.found

    def parts(self, statement):
        before = []
        assignment = getattr(statement, "expression", statement)
        if isinstance(assignment, A.AssignmentNode):
            if self._contains(assignment):
                # C++17 evaluates the value first, and C++14 leaves the order open.
                self._lower(assignment, "value", None, before, True)
                self._lower(assignment, "target", None, before, False)
            return [*before, statement] if before else None
        for kind, field in _EVALUATED:
            if isinstance(statement, kind):
                self._lower(statement, field, None, before, True)
        for kind, fields in _REPEATED:
            if isinstance(statement, kind):
                for field, key in child_slot_list(statement):
                    if field in fields:
                        self._lower(statement, field, key, before, False)
        return [*before, statement] if before else None

    def _contains(self, node):
        return any(id(inner) in self.found for inner in iter_subtree_nodes(node))

    def _lower(self, parent, field, key, before, ahead):
        """Order the calls under one slot; ``ahead`` tells whether what they need may run before the statement."""
        node = get_child(parent, field, key)
        if (
            not isinstance(node, A.ASTNode)
            or isinstance(node, _NOT_ENTERED)
            or not self._contains(node)
        ):
            return
        steps = self.found.pop(id(node), None)
        if steps is not None:
            assignments = []
            for path, declared in steps:
                self._step(node, path, declared, before, assignments, ahead)
            self._lower_operands(node, before, ahead)
            if assignments:
                ordered = A.CommaExpressionNode([*assignments, node])
                ordered.source_location = getattr(node, "source_location", None)
                set_child(parent, field, key, ordered)
            return
        self._lower_operands(node, before, ahead)

    def _step(self, call, path, declared, before, assignments, ahead):
        """Evaluate the part of ``call`` at ``path`` before it."""
        owner = call
        for slot in path[:-1]:
            owner = get_child(owner, *slot)
        slot = path[-1]
        value = get_child(owner, *slot)
        kept = self.local("argument", declared, value)
        if ahead:
            self._lower(kept, "initial_value", None, before, True)
            before.append(kept)
        else:
            kept.initial_value = None
            before.append(kept)
            step = A.AssignmentNode(A.IdentifierNode(kept.name), value)
            self._lower(step, "value", None, before, False)
            assignments.append(step)
        set_child(owner, *slot, A.IdentifierNode(kept.name))

    def _lower_operands(self, node, before, ahead):
        conditional = isinstance(node, A.TernaryOpNode) or (
            isinstance(node, A.BinaryOpNode) and node.operator in _CONDITIONAL
        )
        earlier = []
        for position, (field, key) in enumerate(child_slot_list(node)):
            child = get_child(node, field, key)
            if self._contains(child):
                may = ahead and not (conditional and position)
                self._lower(
                    node, field, key, before, may and self._independent(earlier, child)
                )
            earlier.append(get_child(node, field, key))

    def _independent(self, earlier, node):
        """Whether evaluating ``node`` before the operands ``earlier`` than it changes nothing."""
        written = {write.name for write in self.functions.writes(node)}
        return not any(
            _reads(operand) & written or any(self.functions.writes(operand))
            for operand in earlier
        )


def evaluate_writes_before_references(program, target, source=None) -> int:
    """Evaluate arguments that write what the same call refers to before it; returns how many calls changed."""
    references = source in _REFERENCE_SOURCES
    if not isinstance(program, A.ShaderNode) or (
        target in _REFERRING and not references
    ):
        return 0
    functions = FunctionWrites(program)
    if not functions.written:
        return 0
    calls = _Calls(program, target, functions, references)
    calls.run_program()
    if calls.found:
        _Splitter(program, functions, calls).run()
    return len(calls.calls)

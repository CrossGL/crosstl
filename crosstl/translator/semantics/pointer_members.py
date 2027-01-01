"""Structures that hold pointers, for targets whose structures cannot.

A view, an iterator or a cursor in a CUDA, OpenCL C or Metal kernel is a structure with a pointer in it::

    struct Cursor { const float* src; int n; };
    float at(Cursor c, int k) { return c.src[k]; }

    Cursor c = {in + i, 2};
    out[i] = at(c, 0) * c.n;

A pointer without an address space has no spelling in the other languages, and WGSL, rust-gpu and a bound Slang buffer
have no pointer that a structure could store. :func:`split_pointer_members` keeps the pointers beside the structure::

    float at(Cursor c, const float* c_src, int k) { return c_src[k]; }

    const float* c_src = in + i;
    Cursor c = {2};
    out[i] = at(c, c_src, 0) * c.n;

:mod:`.memory_pointers` then writes them as the indices it writes every pointer as.

- A structure inside another gives its pointers to the outer one (``view.first.src`` is ``view_first_src``), an array of
  them becomes one array for each pointer, and a structure that holds nothing else disappears.
- A parameter passes its pointers after itself: by value, or by reference where the structure is.
- A call of a function that returns such a structure is replaced by the function's body, since no target returns a
  pointer. That needs a single ``return`` at the end, and a call that is evaluated exactly once
  (:mod:`.warp_helpers`).

A program is left as it is when such a structure lies in memory that other invocations or the host reach (a buffer, a
global variable, a parameter of an entry point) or is used in another way than these.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.generic_pointer_spaces import program_function_nodes
from .builtin_input_reads import stage_entries
from .hub_types import call_name, is_pure_callee, iter_functions, iter_structs
from .memory_places import literal_int, pointee_type
from .memory_pointer_arrays import is_pointer_array
from .memory_pointers import WORD_VIEWS
from .narrow import _is_union_layout
from .rewrite import (
    call,
    child_slots,
    clone,
    get_child,
    is_pure,
    pure_user_function_names,
    set_child,
)
from .scoped_walk import program_stages
from .warp_helpers import HelperInliner

__all__ = ["refused_pointer_members", "split_pointer_members"]

# The targets whose output has no pointer that a structure could hold, whatever memory it points into. OpenCL C has one,
# whose type names an address space that the declaration of a member often does not tell.
_NO_POINTERS = frozenset({"opencl", "rust", "slang", "wgsl"})
# Their generators keep a pointer into device memory in a structure as the number of a buffer and an offset, or (Metal)
# as it is, so only a pointer that names no address space needs this form.
_KNOWN_SPACES = frozenset(
    {
        "directx",
        "hlsl",
        "opengl",
        "glsl",
        "gles",
        "essl",
        "webgl",
        "vulkan",
        "spirv",
        "metal",
    }
)
_SPIRV_TARGETS = frozenset({"vulkan", "spirv"})
_LOCAL_SPACES = frozenset({None, "", "thread", "private", "function"})
_REFERENCES = frozenset({"inout", "out"})
_READS = frozenset({"buffer_load"})
_SHARED = frozenset(
    {
        "threadgroup",
        "groupshared",
        "workgroup",
        "shared",
        "static",
        "device",
        "constant",
    }
)


class _Unsplit(Exception):
    """The program uses a structure with pointers in a way that has no form without them."""


class _Declared:
    """A local variable or a parameter of a split structure: how it holds it, and its pointers' names by path."""

    def __init__(self, struct, form, names):
        self.struct, self.form, self.names = struct, form, names


def _names(items):
    return {str(getattr(item, "name", item)).lower() for item in items or []}


def _nodes(node):
    yield node
    for field, key in child_slots(node):
        yield from _nodes(get_child(node, field, key))


def _type_names(type_node):
    """Every name a type mentions."""
    found = set()
    stack = [type_node]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.add(item)
            continue
        if not isinstance(item, A.TypeNode):
            continue
        found.add(getattr(item, "name", None))
        for field in ("element_type", "pointee_type", "referenced_type"):
            stack.append(getattr(item, field, None))
        stack.extend(getattr(item, "generic_args", None) or [])
    return found


def _index(array, index):
    node = A.ArrayAccessNode(array, index)
    node.array, node.index = node.array_expr, node.index_expr
    return node


def _assign(target, value):
    return A.ExpressionStatementNode(A.AssignmentNode(target, value, "="))


class _ReturnedStructures(HelperInliner):
    """Writes out the calls of the functions that return a split structure."""

    def __init__(self, program, structs, names):
        super().__init__(program, lambda node: False, self._refuse, names)
        self.structs = structs
        self.pure = pure_user_function_names(iter_functions(program))

    @staticmethod
    def _refuse(what, _reason, _node):
        raise _Unsplit(what)

    def names_storage(self, parameter):
        # A pointer parameter becomes a pointer local, which may start at any address and move.
        return isinstance(parameter.param_type, A.ArrayType)

    def is_repeatable(self, node):
        return is_pure(node, self.pure)

    def run(self, functions):
        returning = [
            function
            for function in functions
            if _struct_name(function.return_type, self.structs) is not None
        ]
        if not returning:
            return
        ids = {id(function) for function in returning}
        names = {function.name for function in returning}
        calls = names | self.structs.keys()
        if all(_writes_own_variables(function, calls) for function in returning):
            # What the rest of a statement reads, it reads as well before their bodies as after them.
            self.pure |= calls | _READS
        helpers = self.helpers(functions)
        for function in functions:
            if id(function) not in ids and function.body is not None:
                self.entry(function, helpers, ids, names)
        kept = [function for function in functions if id(function) not in ids]
        if any(
            isinstance(node, A.FunctionCallNode) and call_name(node) in names
            for function in kept
            for node in _nodes(function.body)
            if function.body is not None
        ) and not names.isdisjoint(function.name for function in kept):
            raise _Unsplit("a call of an overload that returns the structure")
        _drop_functions(self.program, ids)


def _writes_own_variables(function, calls):
    """Whether ``function`` changes only its variables, and calls nothing but ``calls`` and built-in functions."""
    own = {
        node.name for node in _nodes(function.body) if isinstance(node, A.VariableNode)
    }
    own |= {
        parameter.name
        for parameter in function.parameters or []
        if not _names(parameter.qualifiers) & _REFERENCES
    }
    for node in _nodes(function.body):
        if isinstance(node, A.FunctionCallNode):
            if call_name(node) not in calls and not is_pure_callee(call_name(node)):
                return False
        changed = None
        if isinstance(node, A.AssignmentNode):
            changed = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            changed = node.operand
        if changed is None:
            continue
        while isinstance(changed, A.MemberAccessNode):
            changed = changed.object_expr
        if not isinstance(changed, A.IdentifierNode) or changed.name not in own:
            return False
    return True


def _struct_name(type_node, structs):
    name = getattr(type_node, "name", None)
    if isinstance(type_node, A.TypeNode) and name in structs:
        return name
    return None


def _held_pointer(member):
    """The type of the pointers that ``member`` is, or is an array of, or ``None``."""
    declared = member.member_type
    if is_pointer_array(declared):
        while isinstance(declared, A.ArrayType):
            declared = declared.element_type
        return declared
    return declared if pointee_type(member, "member_type") is not None else None


def _reads_only(member):
    """Whether the pointer ``member`` points at constant data."""
    declared = _held_pointer(member)
    names = _names(getattr(member, "qualifiers", None)) | _names(member.attributes)
    names.add(getattr(declared, "address_space", None))
    return not getattr(declared, "is_mutable", True) or bool(
        names & {"const", "constant", "readonly"}
    )


def _drop_functions(program, ids):
    program.functions = [f for f in program.functions or [] if id(f) not in ids]
    for stage in program_stages(program):
        local = getattr(stage, "local_functions", None)
        if local:
            stage.local_functions = [f for f in local if id(f) not in ids]


class _Splitter:
    def __init__(self, program, structs, taken):
        self.program, self.structs, self.taken = program, structs, taken
        self.members = {
            name: [m for m in struct.members or [] if hasattr(m, "member_type")]
            for name, struct in structs.items()
        }
        self.pointers = {name: self._pointers(name) for name in structs}
        self.pointers = {name: found for name, found in self.pointers.items() if found}
        self.kept = {name: self._kept(name) for name in self.pointers}
        self.calls = {}
        self.scopes = []

    # The structures ----------------------------------------------------------------------------------------------

    def _pointers(self, name, seen=()):
        """Path -> member declaration, for the pointers that the structure ``name`` holds."""
        if name in seen:
            return {}
        found = {}
        for member in self.members[name]:
            if _held_pointer(member) is not None:
                found[(member.name,)] = member
                continue
            inner = _struct_name(member.member_type, self.structs)
            if inner is not None:
                for path, pointer in self._pointers(inner, (*seen, name)).items():
                    found[(member.name, *path)] = pointer
        return found

    def _held(self, name):
        return self.pointers[name].values()

    def _kept(self, name):
        """The members that ``name`` keeps, which are none when it holds nothing but pointers."""
        kept = []
        for member in self.members[name]:
            if _held_pointer(member) is not None:
                continue
            inner = _struct_name(member.member_type, self.pointers)
            if inner is None or self._kept(inner):
                kept.append(member.name)
        return kept

    def form(self, type_node):
        """``(struct, form)`` of a declared type: ``"value"``, ``"pointer"`` or ``"array"``; ``(None, None)``."""
        name = _struct_name(type_node, self.pointers)
        if name is not None:
            return name, "value"
        if isinstance(type_node, A.ReferenceType):
            name = _struct_name(type_node.referenced_type, self.pointers)
            if name is not None:
                return name, "reference"
        if isinstance(type_node, A.ArrayType):
            name = _struct_name(type_node.element_type, self.pointers)
            if name is not None and literal_int(type_node.size) is not None:
                if any(is_pointer_array(p.member_type) for p in self._held(name)):
                    raise _Unsplit(
                        "an array of structures that hold arrays of pointers"
                    )
                return name, "array"
        pointee = pointee_type(_Holder(type_node), "declared")
        name = _struct_name(pointee, self.pointers)
        if name is not None:
            if getattr(type_node, "address_space", None) not in _LOCAL_SPACES:
                raise _Unsplit("a pointer to a structure in shared memory")
            return name, "pointer"
        if self.pointers.keys() & _type_names(type_node):
            raise _Unsplit("a type made of the structure")
        return None, None

    def declare(self, name, struct, form):
        """The names of the pointers of the variable ``name``, which is now in scope."""
        names = {}
        for path in self.pointers[struct]:
            candidate = base = "_".join((name, *path))
            suffix = 1
            while candidate in self.taken:
                candidate = f"{base}_{suffix}"
                suffix += 1
            self.taken.add(candidate)
            names[path] = candidate
        declared = _Declared(struct, form, names)
        self.scopes[-1][name] = declared
        return declared

    def lookup(self, node):
        if isinstance(node, A.IdentifierNode):
            for scope in reversed(self.scopes):
                if node.name in scope:
                    return scope[node.name]
        return None

    def pointer_variable(self, name, member, size, initial):
        """The declaration of a local that holds the pointer ``member``, or an array of ``size`` of them."""
        declared = clone(member.member_type)
        if size is not None:
            declared = A.ArrayType(declared, clone(size))
        qualifiers = (
            list(member.qualifiers or []) if hasattr(member, "qualifiers") else []
        )
        qualifiers += [
            a.name for a in member.attributes or [] if a.name not in qualifiers
        ]
        # A constant pointer to it would not change; ``const T* p`` is a pointer to constant data.
        return A.VariableNode(name, declared, initial, qualifiers=qualifiers)

    # Expressions that are a split structure -----------------------------------------------------------------------

    def struct_of(self, node):
        """The split structure that ``node`` is, or ``None``."""
        if isinstance(node, A.IdentifierNode):
            declared = self.lookup(node)
            return declared.struct if declared and declared.form == "value" else None
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            return self.pointed(node.operand)
        if isinstance(node, A.ArrayAccessNode):
            declared = self.lookup(node.array_expr)
            if declared is None:
                return None
            if declared.form == "pointer" and literal_int(node.index_expr) != 0:
                raise _Unsplit("an element beside the structure a pointer names")
            return declared.struct if declared.form != "value" else None
        if isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
            outer = self.owner(node)
            return outer and self.member_struct(outer, node.member)
        if isinstance(node, A.TernaryOpNode):
            return self.struct_of(node.true_expr) or self.struct_of(node.false_expr)
        if isinstance(node, A.ConstructorNode):
            return _struct_name(node.constructor_type, self.pointers)
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            return name if name in self.pointers else None
        if isinstance(node, A.CastNode):
            return _struct_name(node.target_type, self.pointers)
        return None

    def pointed(self, node):
        """The split structure that the pointer ``node`` points at, or ``None``."""
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            return self.struct_of(node.operand)
        declared = self.lookup(node)
        return declared.struct if declared and declared.form == "pointer" else None

    def owner(self, node):
        if isinstance(node, A.PointerAccessNode):
            return self.pointed(node.pointer_expr)
        return self.struct_of(node.object_expr)

    def pointer_member(self, node):
        """The declaration of the pointer that ``node`` reads from a split structure, or ``None``."""
        if isinstance(node, A.ArrayAccessNode):
            array = self.pointer_member(node.array_expr)
            return array if array and is_pointer_array(array.member_type) else None
        if not isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
            return None
        return self.pointers.get(self.owner(node), {}).get((node.member,))

    def member_struct(self, outer, name):
        for member in self.members[outer]:
            if member.name == name:
                return _struct_name(member.member_type, self.pointers)
        raise _Unsplit("a member the structure does not declare")

    def parts(self, node, struct):
        """``(rest, path -> pointer)``: ``node`` of type ``struct`` without its pointers, or ``None``, and those."""
        if isinstance(node, A.IdentifierNode):
            declared = self.lookup(node)
            if declared and declared.form == "value" and declared.struct == struct:
                return self._named(node, declared, None)
        elif isinstance(node, A.UnaryOpNode) and node.operator == "*":
            inner = node.operand
            if isinstance(inner, A.UnaryOpNode) and inner.operator == "&":
                return self.parts(inner.operand, struct)
            if self.pointed(inner) == struct:
                return self._named(node, self.lookup(inner), None)
        elif isinstance(node, A.ArrayAccessNode):
            if self.struct_of(node) == struct:
                index = self.expression(node.index_expr)
                if not is_pure(index):
                    raise _Unsplit("an element chosen by an expression with an effect")
                set_child(node, "index_expr", None, index)
                declared = self.lookup(node.array_expr)
                return self._named(
                    node, declared, index if declared.form == "array" else None
                )
        elif isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
            if self.struct_of(node) == struct:
                rest, pointers = self._object(node)
                pointers = {
                    path[1:]: pointer
                    for path, pointer in pointers.items()
                    if path[0] == node.member
                }
                rest = self._member(node, rest) if self.kept[struct] else None
                return rest, pointers
        elif isinstance(node, A.TernaryOpNode):
            return self._choice(node, struct)
        elif isinstance(node, A.CastNode):
            if _struct_name(node.target_type, self.pointers) == struct:
                return self.parts(node.expression, struct)
        elif isinstance(node, A.ArrayLiteralNode):
            return self._constructed(node, node.elements, {}, struct)
        elif self.struct_of(node) == struct:
            named = getattr(node, "named_arguments", None) or {}
            return self._constructed(node, node.arguments or [], named, struct)
        raise _Unsplit(f"a {type(node).__name__} that is the structure")

    def _named(self, node, declared, index):
        pointers = {}
        for path, name in declared.names.items():
            pointer = A.IdentifierNode(name)
            pointers[path] = pointer if index is None else _index(pointer, clone(index))
        return (node if self.kept[declared.struct] else None), pointers

    def _object(self, node):
        if isinstance(node, A.PointerAccessNode):
            inner = node.pointer_expr
            if isinstance(inner, A.UnaryOpNode):
                return self.parts(inner.operand, self.pointed(inner))
            return self._named(node, self.lookup(inner), None)
        return self.parts(node.object_expr, self.struct_of(node.object_expr))

    @staticmethod
    def _member(node, rest):
        """The member that ``node`` names of ``rest``, or of what its pointer points at."""
        if rest is node:
            return node
        return A.MemberAccessNode(rest, node.member)

    def _choice(self, node, struct):
        condition = self.expression(node.condition)
        if not is_pure(condition):
            raise _Unsplit("a choice between structures whose condition has an effect")
        first, second = (
            self.parts(side, struct) for side in (node.true_expr, node.false_expr)
        )

        def choose(one, other):
            return A.TernaryOpNode(clone(condition), one, other)

        rest = choose(first[0], second[0]) if self.kept[struct] else None
        return rest, {
            path: choose(first[1][path], second[1][path]) for path in first[1]
        }

    def _constructed(self, node, arguments, named, struct):
        members = self.members[struct]
        if len(arguments) > len(members):
            raise _Unsplit("more initial values than members")
        given = dict(zip((member.name for member in members), arguments))
        given.update(named)
        rest, rest_named, pointers = [], {}, {}
        for member in members:
            value = given.get(member.name)
            if _held_pointer(member) is not None:
                if value is None and is_pointer_array(member.member_type):
                    raise _Unsplit("an array of pointers without initial values")
                value = self.expression(value) if value else A.IdentifierNode("nullptr")
                pointers[(member.name,)] = value
                continue
            inner = _struct_name(member.member_type, self.pointers)
            if inner is not None:
                value, found = self.parts(value or A.ArrayLiteralNode([]), inner)
                pointers.update({(member.name, *p): v for p, v in found.items()})
                if value is None:
                    continue
            elif value is not None:
                value = self.expression(value)
            if value is None:
                continue
            if member.name in named:
                rest_named[member.name] = value
            else:
                rest.append(value)
        if not self.kept[struct]:
            return None, pointers
        if isinstance(node, A.ConstructorNode):
            node.arguments, node.named_arguments = rest, rest_named
            return node, pointers
        if isinstance(node, A.ArrayLiteralNode):
            return A.ArrayLiteralNode(rest), pointers
        return call(struct, rest), pointers

    # Other expressions --------------------------------------------------------------------------------------------

    def expression(self, node):
        """``node`` with the pointers of split structures named directly."""
        if node is None:
            return None
        if isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
            outer = self.owner(node)
            if outer is not None:
                rest, pointers = self._object(node)
                if (node.member,) in pointers:
                    return pointers[(node.member,)]
                if self.member_struct(outer, node.member) is not None:
                    raise _Unsplit("the value of an inner structure")
                return self._member(node, rest)
        if isinstance(node, A.IdentifierNode):
            if self.lookup(node) is not None or node.name in self.pointers:
                raise _Unsplit("the value of the structure")
            return node
        if isinstance(node, A.AssignmentNode):
            if self.struct_of(node.target):
                raise _Unsplit("the value of an assignment of the structure")
            target, value = map(self.pointer_member, (node.target, node.value))
            if value and _reads_only(value) and target and not _reads_only(target):
                raise _Unsplit("a pointer to constant data that loses its const")
        if isinstance(node, (A.CastNode, A.PointerReinterpretNode)):
            if self.pointers.keys() & _type_names(node.target_type):
                raise _Unsplit("a cast to the structure")
        if isinstance(node, A.LambdaNode):
            raise _Unsplit("a lambda")
        if isinstance(node, A.FunctionCallNode):
            return self.called(node)
        if self.struct_of(node) is not None:
            raise _Unsplit("the value of the structure")
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            new = self.expression(child)
            if new is not child:
                set_child(node, field, key, new)
        return node

    def called(self, node):
        name = call_name(node)
        if name in self.pointers:
            raise _Unsplit("the value of the structure")
        signature = self.calls.get((name, len(node.arguments or [])), {})
        arguments = []
        for position, argument in enumerate(node.arguments or []):
            struct, form = signature.get(position, (None, None))
            if struct is None:
                arguments.append(self.expression(argument))
                continue
            if form == "pointer":
                rest, pointers = self._pointed_argument(argument, struct)
            else:
                rest, pointers = self.parts(argument, struct)
            if form != "value" and not all(map(self._is_place, pointers.values())):
                raise _Unsplit("a reference to a value")
            if rest is not None:
                arguments.append(rest)
            arguments.extend(pointers.values())
        node.arguments = node.args = arguments
        return node

    def _pointed_argument(self, argument, struct):
        if self.pointed(argument) != struct:
            raise _Unsplit("a pointer to the structure that names no variable")
        if isinstance(argument, A.UnaryOpNode):
            rest, pointers = self.parts(argument.operand, struct)
            return rest and A.UnaryOpNode("&", rest), pointers
        return self._named(argument, self.lookup(argument), None)

    @staticmethod
    def _is_place(node):
        while isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        return isinstance(node, A.IdentifierNode)

    # Statements ---------------------------------------------------------------------------------------------------

    def statements(self, nodes):
        return [new for node in nodes for new in self.statement(node)]

    def statement(self, node):
        """The statements that replace ``node``."""
        if isinstance(node, A.BlockNode):
            self.scopes.append({})
            node.statements = self.statements(node.statements or [])
            self.scopes.pop()
            return [node]
        if isinstance(node, A.VariableNode):
            return self.variable(node)
        assignment = (
            node.expression if isinstance(node, A.ExpressionStatementNode) else node
        )
        if isinstance(assignment, A.AssignmentNode):
            struct = self.struct_of(assignment.target)
            if struct is not None:
                if assignment.operator != "=":
                    raise _Unsplit("an operator that changes the structure")
                return self.assignment(assignment, struct)
        if isinstance(node, A.ExpressionStatementNode):
            node.expression = self.expression(node.expression)
            return [node]
        if isinstance(node, A.ForNode):
            return self.loop(node)
        if isinstance(node, A.CaseNode):
            self.scopes.append({})
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if isinstance(child, (A.StatementNode, A.VariableNode, A.CaseNode)):
                new = self.statement(child)
                new = new[0] if len(new) == 1 else A.BlockNode(new)
            else:
                new = self.expression(child)
            if new is not child:
                set_child(node, field, key, new)
        if isinstance(node, A.CaseNode):
            self.scopes.pop()
        return [node]

    def loop(self, node):
        self.scopes.append({})
        before = []
        if node.init is not None:
            several = isinstance(node.init, list)
            declared = node.init if several else [node.init]
            before = self.statements(declared)
            if len(before) == len(declared):
                node.init, before = before if several else before[0], []
            else:
                node.init = None
        for field in ("condition", "update"):
            value = getattr(node, field, None)
            if isinstance(value, list):
                value[:] = [self._step(item) for item in value]
            elif value is not None:
                set_child(node, field, None, self._step(value))
        body = self.statement(node.body)
        set_child(node, "body", None, body[0] if len(body) == 1 else A.BlockNode(body))
        self.scopes.pop()
        return [A.BlockNode([*before, node])] if before else [node]

    def _step(self, node):
        if isinstance(node, A.StatementNode):
            (step,) = self.statement(node) or [node]
            return step
        return self.expression(node)

    def variable(self, node):
        struct, form = self.form(node.var_type)
        if struct is None:
            node.initial_value = self.expression(node.initial_value)
            self.scopes[-1][node.name] = None
            return [node]
        if form in ("pointer", "reference"):
            raise _Unsplit("a local pointer to the structure")
        if _names(node.qualifiers) & _SHARED or _names(node.attributes) & _SHARED:
            raise _Unsplit("a structure in shared memory")
        size = node.var_type.size if form == "array" else None
        rest, pointers = None, {}
        if node.initial_value is not None:
            if form == "array":
                rest, pointers = self.elements(node.initial_value, struct, size)
            else:
                rest, pointers = self.parts(node.initial_value, struct)
        declared = self.declare(node.name, struct, form)
        result = [
            self.pointer_variable(
                name, self.pointers[struct][path], size, pointers.get(path)
            )
            for path, name in declared.names.items()
        ]
        if self.kept[struct]:
            node.initial_value = rest
            result.append(node)
        return result

    def elements(self, node, struct, size):
        """The initial values of an array of ``struct`` and of the arrays of its pointers."""
        if not isinstance(node, A.ArrayLiteralNode):
            raise _Unsplit("a copy of an array of structures")
        if not node.elements:
            return node, {}
        if len(node.elements) != literal_int(size):
            raise _Unsplit("fewer initial values than elements")
        found = [self.parts(element, struct) for element in node.elements]
        rest = A.ArrayLiteralNode([rest for rest, _pointers in found])
        return rest, {
            path: A.ArrayLiteralNode([pointers[path] for _rest, pointers in found])
            for path in self.pointers[struct]
        }

    def assignment(self, node, struct):
        """``c = value`` member by member, each value read before it can change."""
        rest, places = self.parts(node.target, struct)
        value, pointers = self.parts(node.value, struct)
        written, result, held = set(), [], []
        for path, place in places.items():
            written.add(self._root(place))
        later = [*list(pointers.values())[1:], *([value] if value is not None else [])]
        if any(
            isinstance(item, A.IdentifierNode) and item.name in written
            for expression in later
            for item in _nodes(expression)
        ):
            for path, pointer in pointers.items():
                name = self._temporary(self._root(places[path]))
                held.append(
                    self.pointer_variable(
                        name, self.pointers[struct][path], None, pointer
                    )
                )
                pointers[path] = A.IdentifierNode(name)
        updates = [_assign(places[path], pointer) for path, pointer in pointers.items()]
        if value is not None:
            # The structure is written first: its value may read what the pointers point at.
            node.target = node.left = rest
            node.value = node.right = value
            update = A.ExpressionStatementNode(node)
            result = [*held, update, *updates] if held else [*updates, update]
        else:
            result = [*held, *updates]
        return result

    @staticmethod
    def _root(node):
        while isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        return node.name

    def _temporary(self, name):
        candidate, suffix = f"{name}_next", 1
        while candidate in self.taken:
            candidate = f"{name}_next_{suffix}"
            suffix += 1
        self.taken.add(candidate)
        return candidate

    # Functions ----------------------------------------------------------------------------------------------------

    def touches_functions(self):
        """Whether a function may need a split, or would prevent one.

        A header can declare structures with pointers solely for the host.
        Check the types and names that the splitter follows, including a
        cast or a constructor without a declaration. A lambda always makes
        the split fail, even if it never mentions the structure.
        """
        holders = self.pointers.keys()
        for function in program_function_nodes(self.program):
            if holders & _type_names(function.return_type) or any(
                holders & _type_names(p.param_type) for p in function.parameters or []
            ):
                return True
            if function.body is None:
                continue
            if not isinstance(function.body, A.BlockNode):
                return True
            for node in function.body.walk():
                if isinstance(node, A.LambdaNode):
                    return True
                if isinstance(node, A.IdentifierNode) and node.name in holders:
                    return True
                if isinstance(node, A.FunctionCallNode) and call_name(node) in holders:
                    return True
                if isinstance(node, A.VariableNode):
                    declared = node.var_type
                elif isinstance(node, (A.CastNode, A.PointerReinterpretNode)):
                    declared = node.target_type
                elif isinstance(node, A.ConstructorNode):
                    declared = node.constructor_type
                else:
                    continue
                if holders & _type_names(declared):
                    return True
        return False

    def signature(self, function):
        """Parameter position -> ``(struct, form)`` for the parameters of ``function`` that are split."""
        found = {}
        for position, parameter in enumerate(function.parameters or []):
            struct, form = self.form(parameter.param_type)
            if struct is None:
                continue
            if form == "array":
                raise _Unsplit("an array of the structure as a parameter")
            if form == "value" and _names(parameter.qualifiers) & _REFERENCES:
                form = "reference"
            found[position] = (struct, form)
        return found

    def function(self, function, entry):
        signature = self.signature(function)
        if entry and signature:
            raise _Unsplit("a parameter of an entry point")
        self.scopes = [{}]
        parameters = []
        for position, parameter in enumerate(function.parameters or []):
            struct, form = signature.get(position, (None, None))
            if struct is None:
                self.scopes[-1][parameter.name] = None
                parameters.append(parameter)
                continue
            declared = self.declare(
                parameter.name, struct, "pointer" if form == "pointer" else "value"
            )
            if self.kept[struct]:
                parameters.append(parameter)
            for path, name in declared.names.items():
                member = self.pointer_variable(
                    name, self.pointers[struct][path], None, None
                )
                qualifiers = list(member.qualifiers)
                if form != "value" and "const" not in _names(parameter.qualifiers):
                    qualifiers.insert(0, "inout")
                parameters.append(
                    A.ParameterNode(name, member.var_type, qualifiers=qualifiers)
                )
        function.parameters = parameters
        if hasattr(function, "params"):
            function.params = parameters
        body = function.body
        if isinstance(body, A.BlockNode):
            body.statements = self.statements(body.statements or [])
        elif isinstance(body, list):
            function.body = self.statements(body)

    def run(self):
        entries = {
            id(getattr(stage, "entry_point", None))
            for stage in program_stages(self.program)
        }
        functions = list(program_function_nodes(self.program))
        _ReturnedStructures(self.program, self.pointers, self.taken).run(functions)
        functions = list(program_function_nodes(self.program))
        for function in functions:
            key = function.name, len(function.parameters or [])
            signature = self.signature(function)
            if self.calls.setdefault(key, signature) != signature:
                raise _Unsplit("overloads that take the structure differently")
        for function in functions:
            is_entry = id(function) in entries or any(
                name in ("compute", "kernel") for name in _names(function.attributes)
            )
            self.function(function, is_entry)
        self.split_declarations()

    def split_declarations(self):
        """Remove the pointer members and the structures that have no other fields."""
        for name, struct in self.structs.items():
            if name in self.pointers:
                struct.members = [
                    member
                    for member in struct.members
                    if not hasattr(member, "member_type")
                    or member.name in self.kept[name]
                ]
        emptied = {name for name, kept in self.kept.items() if not kept}
        self.program.structs = [
            struct
            for struct in self.program.structs or []
            if getattr(struct, "name", None) not in emptied
        ]


class _Holder:
    """Something declared with a type, for the helpers that take a declaration."""

    def __init__(self, declared):
        self.declared, self.qualifiers = declared, []


def _taken(program):
    names = set()
    stack = [program]
    while stack:
        node = stack.pop()
        name = getattr(node, "name", None)
        if isinstance(name, str):
            names.add(name)
        stack.extend(get_child(node, field, key) for field, key in child_slots(node))
        stack.extend(getattr(node, "parameters", None) or [])
    return names


def _held_pointers(program):
    """The types of the pointers that structures of ``program`` hold."""
    return [
        _held_pointer(member)
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode)
        for member in struct.members or []
        if hasattr(member, "member_type") and _held_pointer(member) is not None
    ]


def _in_shared_memory(program, structs):
    """Whether a global variable or a constant block of ``program`` holds one of ``structs``."""
    blocks = [
        *(getattr(program, "cbuffers", None) or []),
        *(
            block
            for stage in program_stages(program)
            for block in getattr(stage, "local_cbuffers", None) or []
        ),
    ]
    # A constant block is itself a structure. A pointer declared directly in it occupies a host-supplied
    # slot, just like one nested inside another member. Splitting it would leave the slot's reads unbound.
    if any(block.name in structs for block in blocks):
        return True
    declarations = [
        *(getattr(program, "global_variables", None) or []),
        *(
            variable
            for stage in program_stages(program)
            for variable in getattr(stage, "local_variables", None) or []
        ),
        *(
            member
            for block in blocks
            for member in getattr(block, "members", None) or []
        ),
    ]
    return any(
        structs
        & _type_names(
            getattr(declaration, "var_type", None)
            or getattr(declaration, "member_type", None)
        )
        for declaration in declarations
    )


def refused_pointer_members(program, target) -> bool:
    """Whether the generator of ``target`` always refuses ``program`` for the pointers that its structures hold.

    HLSL and SPIR-V output lower private resource aggregates only for a single kernel
    (:mod:`..codegen.resource_aggregates`). A SPIR-V library emits each concrete structure
    and refuses any pointer left in a non-static member.
    """
    if target not in ("directx", "vulkan"):
        return False
    stages = program_stages(program)
    if len(stages) < 2:
        return False
    if target == "vulkan" and any(
        getattr(stage, "stage", None) != A.ShaderStage.COMPUTE for stage in stages
    ):
        return False
    holders = {
        struct.name
        for struct in program.structs or []
        if isinstance(struct, A.StructNode)
        and not getattr(struct, "generic_params", None)
        and not _is_union_layout(struct)
        for member in struct.members or []
        if hasattr(member, "member_type")
        and isinstance(_held_pointer(member), A.PointerType)
        and (
            target != "vulkan"
            or (
                isinstance(member.member_type, A.PointerType)
                and "static" not in _names(getattr(member, "attributes", None))
            )
        )
    }
    if not holders or _in_shared_memory(program, holders):
        return False
    entries = {id(entry) for _, entry, _, _ in stage_entries(program)}
    taken, declared = set(), set()
    for function in iter_functions(program):
        names = taken if id(function) in entries else declared
        for parameter in function.parameters or []:
            names |= _type_names(parameter.param_type)
        if isinstance(function.body, A.BlockNode):
            for node in function.body.walk():
                if isinstance(node, A.VariableNode):
                    declared |= _type_names(node.var_type)
    # The pointers in an argument buffer are resources of their own.
    return bool(holders & declared) and not holders & _with_members(program, taken)


def _with_members(program, names):
    """``names`` and the types that the members of the structures of these names have."""
    structs = {struct.name: struct for struct in iter_structs(program)}
    found, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        for member in getattr(structs.get(name), "members", None) or []:
            pending.extend(_type_names(getattr(member, "member_type", None)))
    return found


def split_pointer_members(program, target, source="") -> None:
    """Keep the pointers of the structures of ``program`` in variables of their own for ``target``."""
    target = str(target or "").lower()
    if target not in _NO_POINTERS | _KNOWN_SPACES or not isinstance(
        program, A.ShaderNode
    ):
        return
    held = _held_pointers(program)
    # The members of an OpenCL C structure name their address spaces, which CrossGL's ``ptr<T>`` does not keep.
    if not held or (source == target and target != "opencl"):
        return
    if (
        target in _KNOWN_SPACES
        and all(isinstance(pointer, A.PointerType) for pointer in held)
        and not program.annotations.get(WORD_VIEWS)
        and not (
            target in _SPIRV_TARGETS
            and any(isinstance(n, A.PointerReinterpretNode) for n in program.walk())
        )
    ):
        # The generator tries its own form first (:mod:`.word_view_fallback`). SPIR-V's has none for a pointer to
        # another type.
        program.annotations.setdefault(WORD_VIEWS, False)
        return
    structs = {s.name: s for s in iter_structs(program) if isinstance(s, A.StructNode)}
    splitter = _Splitter(program, structs, set())
    # A union gives the bytes of its pointer to its other members.
    if _in_shared_memory(program, set(splitter.pointers)) or any(
        _is_union_layout(structs[name]) for name in splitter.pointers
    ):
        return
    if splitter.touches_functions():
        # Function rewriting can refuse partway through. Copy the member
        # tables with the program so both refer to the same declarations.
        splitter = copy.deepcopy(splitter)
        splitter.taken = _taken(splitter.program)
        try:
            splitter.run()
        except _Unsplit:
            return
        vars(program).update(vars(splitter.program))
    else:
        splitter.split_declarations()
    if target in _SPIRV_TARGETS:
        # Its generator has no form for a pointer that is declared without a value or passed by reference.
        program.annotations[WORD_VIEWS] = True

"""Pointers to one local object, for targets whose languages have no pointers to local variables.

C kernels take the address of a local structure and use it by name: ``thread Item* p = &item; p->count += 1;``. Such a
pointer never moves, so it is another name of the object. SPIR-V, HLSL and GLSL output keep moving pointers as an array
and an index, which such a pointer has not, and refused it.

:func:`resolve_object_pointers` writes the object in place of the pointer:

.. code-block:: c

    thread Item* p = &items[i];            int p_index = int(i);
    p->count += 1; bump(p);                items[p_index].count += 1; bump(&items[p_index]);

    void bump(thread Item* q) {            void bump(inout Item q) {
        q->count += 1; }                       q.count += 1; }

The indices are read once, where the pointer is declared. A parameter becomes ``inout`` when each call passes the
address of a local object. ``inout`` copies, so a function that is called with one object for two of its parameters
keeps its pointers.

A pointer cast to another type, ``(thread float*)q``, becomes the address of the object, ``(thread float*)&q``, which
:mod:`.private_views` follows. Such programs are resolved for every target that has no pointers of its own.

A pointer that is assigned, moved, compared or returned is left for the generators, as is one whose name, or whose
object's name, is declared twice in the function.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from ..codegen.generic_pointer_spaces import (
    function_body_nodes,
    program_function_nodes,
)
from .hub_types import call_name, iter_structs
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child

__all__ = ["TARGETS", "resolve_cast_pointers", "resolve_object_pointers"]

TARGETS = frozenset({"directx", "opengl", "vulkan"})
_NATIVE_POINTERS = frozenset({"", "cgl", "crossgl", "cuda", "hip", "metal"})
_THREAD = "thread"
_WRITING_QUALIFIERS = frozenset({"out", "inout"})


def _is_thread_pointer(declared):
    return (
        isinstance(declared, A.PointerType)
        and str(declared.address_space or "").lower() == _THREAD
        and not isinstance(declared.pointee_type, (A.PointerType, A.ArrayType))
    )


def _place_root(place):
    """The variable that the lvalue ``place`` starts from, or ``None`` for another expression."""
    while True:
        if isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        elif isinstance(place, A.PointerAccessNode):
            place = place.pointer_expr
        elif isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
        elif isinstance(place, A.UnaryOpNode) and place.operator == "*":
            place = place.operand
        else:
            return place if isinstance(place, A.IdentifierNode) else None


def _is_zero(node):
    return isinstance(node, A.LiteralNode) and str(node.value) == "0"


def _is_address(node):
    return isinstance(node, A.UnaryOpNode) and node.operator == "&"


def _object_use(parent, node):
    """Whether ``parent`` reads the object that the pointer ``node`` designates."""
    if isinstance(parent, A.PointerAccessNode):
        return parent.pointer_expr is node
    if isinstance(parent, A.UnaryOpNode):
        return parent.operator == "*"
    return (
        isinstance(parent, A.ArrayAccessNode)
        and parent.array_expr is node
        and _is_zero(parent.index_expr)
    )


def _is_cast(holder):
    return isinstance(holder, A.PointerReinterpretNode)


def _written_root(place):
    """:func:`_place_root`, through casts and steps of a pointer."""
    root = _place_root(place)
    while root is None:
        if _is_cast(place):
            place = place.expression
        elif isinstance(place, A.BinaryOpNode):
            place = place.left
        elif isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
        elif isinstance(place, A.PointerAccessNode):
            place = place.pointer_expr
        elif isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        elif isinstance(place, A.UnaryOpNode):
            place = place.operand
        else:
            return None
        root = _place_root(place)
    return root


def _indexes(place):
    """Whether the lvalue ``place`` is an element of an array."""
    while isinstance(place, (A.MemberAccessNode, A.PointerAccessNode)):
        place = getattr(place, "object_expr", None) or place.pointer_expr
    return isinstance(place, A.ArrayAccessNode)


class _Function:
    """The declarations of one function and the nodes that hold each of its identifiers."""

    def __init__(self, node):
        self.node = node
        self.parameters = {p.name: p for p in node.parameters or ()}
        self.locals, self.uses = {}, {}
        declared = Counter(self.parameters.keys())
        captures = False
        for holder in function_body_nodes(node):
            captures = captures or isinstance(holder, A.LambdaNode)
            if isinstance(holder, A.VariableNode):
                self.locals[holder.name] = holder
                declared[holder.name] += 1
            elif isinstance(holder, A.ForInNode):
                declared[holder.pattern] += 1
            for field, key in child_slot_list(holder):
                child = get_child(holder, field, key)
                if isinstance(child, A.IdentifierNode):
                    self.uses.setdefault(child.name, []).append(
                        (holder, field, key, child)
                    )
        # The uses inside a lambda are not seen here.
        self.single = {
            name for name, count in declared.items() if count == 1 and not captures
        }
        self.names = set(declared) | set(self.uses)

    def declarations(self):
        """``(name, type)`` of the parameters and the variables."""
        yield from ((name, p.param_type) for name, p in self.parameters.items())
        yield from ((name, v.var_type) for name, v in self.locals.items())

    def declared_type(self, name):
        if name in self.parameters:
            return self.parameters[name].param_type
        return self.locals[name].var_type if name in self.locals else None

    def is_argument(self, use):
        """Whether ``use`` passes the pointer itself to a function."""
        holder, field, key, _node = use
        return (
            isinstance(holder, A.FunctionCallNode)
            and field in ("arguments", "args")
            and key is not None
        )

    def is_cast(self, name):
        """Whether the pointer ``name`` is cast to a pointer of another type."""
        return any(_is_cast(use[0]) for use in self.uses.get(name, ()))

    def stays(self, name):
        """Whether the pointer ``name`` only reaches its object or is passed on."""
        return name in self.single and all(
            _object_use(use[0], use[3])
            or _is_cast(use[0])
            or self.is_argument(use)
            or (
                isinstance(use[0], A.VariableNode)
                and _is_thread_pointer(use[0].var_type)
            )
            for use in self.uses.get(name, ())
        )


class _ObjectPointers:
    def __init__(self, program):
        self.structs = {struct.name for struct in iter_structs(program)}
        self.functions = program_function_nodes(program)

    def _is_struct(self, declared):
        name = getattr(declared, "name", None)
        return isinstance(declared, A.NamedType) and name in self.structs

    def run(self):
        changed = 0
        for function in self.functions:
            if getattr(function, "body", None) is not None:
                while self._resolve_local(function):
                    changed += 1
        while self._pass_objects():
            changed += 1
        return changed

    # Pointer variables

    def _resolve_local(self, node):
        """Replace the first pointer variable of ``node`` that names one object; returns whether there was one."""
        function = _Function(node)
        for name, declaration in function.locals.items():
            if not _is_thread_pointer(declaration.var_type):
                continue
            value = declaration.initial_value
            if not function.stays(name) or not self._designates(
                function, declaration, value
            ):
                continue
            block = self._block_of(node, declaration)
            if block is None:
                continue
            kept = self._keep_indices(function, name, value)
            for use in function.uses.get(name, ()):
                self._write_object(node, use, value)
            position = next(
                i for i, s in enumerate(block.statements) if s is declaration
            )
            block.statements[position : position + 1] = kept
            return True
        return False

    def _designates(self, function, declaration, value):
        """Whether ``value`` is the address of one local object, or another pointer that stays at one."""
        if isinstance(value, A.IdentifierNode):
            return _is_thread_pointer(
                function.declared_type(value.name)
            ) and function.stays(value.name)
        if not _is_address(value):
            return False
        place = value.operand
        root = _place_root(place)
        if root is None or root.name not in function.single or not is_pure(place):
            return False
        declared = function.declared_type(root.name)
        if isinstance(declared, A.PointerType) and not (
            _is_thread_pointer(declared) and function.stays(root.name)
        ):
            return False
        if self._is_struct(declaration.var_type.pointee_type):
            return True
        # A pointer into an array of numbers may move; the generators write it as an index.
        return isinstance(place, (A.MemberAccessNode, A.PointerAccessNode))

    def _block_of(self, node, declaration):
        for block in function_body_nodes(node):
            if isinstance(block, A.BlockNode) and any(
                statement is declaration for statement in block.statements
            ):
                return block
        return None

    def _keep_indices(self, function, name, value):
        """Declarations that keep the indices in ``value``, which may change after the pointer is declared."""
        kept = []
        place = value.operand if _is_address(value) else None
        while isinstance(
            place, (A.MemberAccessNode, A.PointerAccessNode, A.ArrayAccessNode)
        ):
            if isinstance(place, A.ArrayAccessNode):
                index = place.index_expr
                if not isinstance(index, A.LiteralNode):
                    index_name = f"{name}_index"
                    while index_name in function.names:
                        index_name += "_"
                    function.names.add(index_name)
                    int_type = A.PrimitiveType("int")
                    converted = A.FunctionCallNode(A.IdentifierNode("int"), [index])
                    kept.append(A.VariableNode(index_name, int_type, converted))
                    place.index_expr = place.index = A.IdentifierNode(index_name)
                place = place.array_expr
            elif isinstance(place, A.MemberAccessNode):
                place = place.object_expr
            else:
                place = place.pointer_expr
        return list(reversed(kept))

    def _write_object(self, node, use, value):
        """Write the object of the pointer ``value`` where ``use`` reads it, or the pointer where it is passed."""
        holder, field, key, identifier = use
        if not _is_address(value) or not _object_use(holder, identifier):
            set_child(holder, field, key, clone(value))
            return
        place = clone(value.operand)
        if isinstance(holder, A.PointerAccessNode):
            place = A.MemberAccessNode(place, holder.member)
        self._replace(node, holder, place)

    def _replace(self, node, old, new):
        for parent in [node.body, *function_body_nodes(node)]:
            for field, key in child_slot_list(parent):
                if get_child(parent, field, key) is old:
                    set_child(parent, field, key, new)
                    return

    # Pointer parameters

    def _pass_objects(self):
        """Make one pointer parameter an ``inout`` structure; returns whether there was one."""
        names = Counter(function.name for function in self.functions)
        views = [_Function(function) for function in self.functions]
        calls = {}
        for view in views:
            for node in function_body_nodes(view.node):
                if isinstance(node, A.FunctionCallNode):
                    calls.setdefault(call_name(node), []).append((view, node))
        candidates = {}
        for view in views:
            node = view.node
            if names[node.name] != 1 or not calls.get(node.name):
                continue
            if getattr(node, "body", None) is None:
                continue
            for index, parameter in enumerate(node.parameters or ()):
                if (
                    _is_thread_pointer(parameter.param_type)
                    and (
                        self._is_struct(parameter.param_type.pointee_type)
                        or view.is_cast(parameter.name)
                    )
                    and view.stays(parameter.name)
                ):
                    candidates[(node.name, index)] = (view, parameter)
        while True:
            refused = {
                key
                for key in candidates
                if not self._forwards(candidates, *candidates[key])
                or not all(
                    self._passes_object(
                        candidates,
                        view,
                        call,
                        key[1],
                        candidates[key][1].param_type.pointee_type,
                    )
                    for view, call in calls[key[0]]
                )
            }
            if not refused:
                break
            for key in refused:
                del candidates[key]
        if not candidates:
            return False
        for (name, index), (_view, _parameter) in candidates.items():
            for _caller, call in calls[name]:
                argument = call.arguments[index]
                if _is_address(argument):
                    call.arguments[index] = argument.operand
        for view, parameter in candidates.values():
            self._take_object(view, parameter)
        return True

    def _forwards(self, candidates, view, parameter):
        """Whether each function that ``parameter`` is passed on to takes an object as well."""
        for use in view.uses.get(parameter.name, ()):
            holder, _field, key, _node = use
            if isinstance(holder, A.VariableNode):
                return False
            if (
                view.is_argument(use)
                and (
                    call_name(holder),
                    key,
                )
                not in candidates
            ):
                return False
        return True

    def _passes_object(self, candidates, view, call, index, pointee):
        """Whether ``call`` passes a local object that no other argument can change."""
        if index >= len(call.arguments):
            return False
        argument = call.arguments[index]
        place = argument.operand if _is_address(argument) else argument
        root = _place_root(place)
        if root is None or root.name not in view.single or not is_pure(place):
            return False
        declared = view.declared_type(root.name)
        if place is argument:
            position = (
                [*view.parameters].index(root.name)
                if root.name in view.parameters
                else -1
            )
            if not isinstance(argument, A.IdentifierNode) or (
                (view.node.name, position) not in candidates
            ):
                return False
        elif declared is None or (
            isinstance(declared, A.PointerType) and not _is_thread_pointer(declared)
        ):
            return False
        elif not self._is_struct(pointee) and _indexes(place):
            # The cast pointer may go on to the next element.
            return False
        return not any(
            position != index and self._may_write(call, position, other, root.name)
            for position, other in enumerate(call.arguments)
        )

    def _may_write(self, call, position, argument, name):
        """Whether ``argument`` may be a second way to the variable ``name``."""
        for function in self.functions:
            if function.name != call_name(call):
                continue
            parameters = function.parameters or ()
            if position < len(parameters):
                parameter = parameters[position]
                qualifiers = {str(q).lower() for q in parameter.qualifiers or ()}
                by_value = not isinstance(
                    parameter.param_type,
                    (A.PointerType, A.ReferenceType, A.ArrayType),
                )
                if by_value and not qualifiers & _WRITING_QUALIFIERS:
                    return False
        root = _place_root(argument.operand if _is_address(argument) else argument)
        return root is None or root.name == name

    def _take_object(self, view, parameter):
        """Declare ``parameter`` as the structure and write its accesses as members of it."""
        pointer = parameter.param_type
        qualifiers = [str(q).lower() for q in parameter.qualifiers or ()]
        parameter.param_type = pointer.pointee_type
        reads_only = "const" in qualifiers and not self._is_written(view, parameter)
        parameter.qualifiers = [q for q in qualifiers if q not in (_THREAD, "const")]
        if not reads_only and "inout" not in parameter.qualifiers:
            parameter.qualifiers.append("inout")
        for holder, _field, _key, identifier in view.uses.get(parameter.name, ()):
            if _is_cast(holder):
                holder.expression = A.UnaryOpNode("&", identifier)
            if not _object_use(holder, identifier):
                continue
            place = identifier
            if isinstance(holder, A.PointerAccessNode):
                place = A.MemberAccessNode(identifier, holder.member)
            self._replace(view.node, holder, place)

    def _is_written(self, view, parameter):
        """Whether the function may change the object, by itself or through an address that it passes on."""
        for node in function_body_nodes(view.node):
            places = ()
            if isinstance(node, A.AssignmentNode):
                places = (node.target,)
            elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
                places = (node.operand,)
            elif isinstance(node, A.FunctionCallNode):
                places = tuple(node.arguments)
            for place in places:
                root = _written_root(place)
                if root is not None and root.name == parameter.name:
                    return True
        return False


def _declared_types(program):
    for function in program_function_nodes(program):
        for parameter in function.parameters or ():
            yield parameter.param_type
        for node in function_body_nodes(function):
            if isinstance(node, A.VariableNode):
                yield node.var_type


def _casts_pointer(program):
    """Whether a function of ``program`` casts a pointer variable or parameter in thread memory."""
    for function in program_function_nodes(program):
        if getattr(function, "body", None) is None:
            continue
        casts = {
            node.expression.name
            for node in function_body_nodes(function)
            if _is_cast(node) and isinstance(node.expression, A.IdentifierNode)
        }
        if casts and any(
            _is_thread_pointer(declared) and name in casts
            for name, declared in _Function(function).declarations()
        ):
            return True
    return False


def resolve_cast_pointers(program, target) -> int:
    """:func:`resolve_object_pointers` for each target without pointers, where the program casts such a pointer."""
    if str(target or "").lower() in _NATIVE_POINTERS or not _casts_pointer(program):
        return 0
    return _ObjectPointers(program).run()


def resolve_object_pointers(program, target) -> int:
    """Name the object of each pointer of ``program`` that stays at one; returns how many pointers that were."""
    target = str(target or "").lower()
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    if not any(_is_thread_pointer(declared) for declared in _declared_types(program)):
        return 0
    return _ObjectPointers(program).run()

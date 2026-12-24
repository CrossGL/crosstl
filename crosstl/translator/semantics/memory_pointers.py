"""Pointers in Slang, WGSL and Rust output: indices into the memory they point into.

C kernels pass buffers, workgroup memory and local storage to helper functions as pointers, and move pointers through
them. CrossGL keeps the pointers of an imported kernel (``ptr<T>``, ``device T*``, ``threadgroup T*``). Slang's
structured buffers have no address, a WGSL pointer can be neither stored nor moved, and rust-gpu's logical addressing
has no pointer arithmetic, so those outputs refused such kernels or wrote types their compilers do not know.

:func:`lower_memory_pointers` writes each pointer as the memory it points into and the indices that lead there:

.. code-block:: c

    void put(device float* p, int j) { p[j] = 1.0; }     void put(int p, int j) { data[uint(p + int(j))] = 1.0; }
    put(data + 4, i);                                    put(4, i);

- A pointer into a storage buffer or workgroup memory names that memory in the helper and takes the index as an
  ``int`` parameter, or no parameter when every call passes the start of the memory. A helper called with different
  memory is written once for each. A buffer or workgroup variable an entry point declares becomes a module global.
- A pointer to a local variable is an ``inout`` parameter; one that the helper indexes into a local array is the
  array and an index. ``inout`` copies, so a call that passes overlapping storage twice is not lowered.
- A pointer local (``float* q = p + 1``) is its index.
- A structured buffer or an unsized array that a helper takes as a parameter is named by the helper too, and so is
  memory passed by reference (``inout threadgroup int c``), which atomics need.

A pointer that may point into two memories, or that is returned, stored, reinterpreted or tested for null, has no such
form. The program is then left as it is, for the generators to refuse.
"""

from __future__ import annotations

import copy
from typing import NamedTuple

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from ..codegen.hlsl_entry_arguments import ENTRY_ARGUMENT_ANNOTATION
from ..codegen.stage_utils import STAGE_QUALIFIER_NAMES, function_stage_name
from .compute_entry_values import _global_names, _rename_identifiers, _unique
from .hub_types import call_name
from .memory_places import (
    INDEX,
    MEMBER,
    SWIZZLE,
    Buffer,
    Choice,
    FunctionMemory,
    Place,
    Slot,
    Step,
    TypeTable,
    is_zero_literal,
    literal_int,
    memory_parameter_kind,
    pointee_type,
    storage_buffer,
)
from .memory_pointer_rewrite import InstanceWriter, _PointerFormError

__all__ = ["TARGETS", "lower_memory_pointers"]

TARGETS = frozenset({"rust", "slang", "wgsl"})
# Slang passes structured buffers to functions, so a helper takes the buffer itself.
_PASSES_BUFFERS = frozenset({"slang"})
# WGSL declares a pointer that is only dereferenced as ``let p = &place;``.
_NATIVE_POINTERS = frozenset({"wgsl"})
_MAX_INSTANCES = 512


class _Unlowerable(Exception):
    """A pointer of the program has no form as memory and indices."""


class _Unsettled(_Unlowerable):
    """A pointer expression reads a pointer variable whose memory is not known yet."""


class _NeedsGlobal(Exception):
    """A helper has to name ``name``, which the entry point ``info`` declares."""

    def __init__(self, info, name):
        super().__init__(name)
        self.info, self.name = info, name


class Binding(NamedTuple):
    """What a call passes for a memory parameter.

    ``global`` memory is named by the helper, which takes the indices of the path ``shape`` from ``root``. ``inout``
    is one local object, ``array`` a local array and an index into it, ``buffer`` a storage buffer and an index, and
    ``view`` a whole storage buffer.
    ``shared`` is a pointer into a local variable that another pointer argument points into too: the parameter
    ``root`` holds the variable, and each of them passes its indices.
    """

    kind: str
    root: str = ""
    shape: tuple = ()
    type_key: object = None


class Instance:
    """One lowered copy of a function: the memory each of its memory parameters is bound to."""

    def __init__(self, index, info, bindings, types):
        self.index, self.info = index, info
        self.bindings = bindings  # Parameter name -> Binding.
        self.types = types  # Parameter name -> the type the lowered parameter declares.
        self.places = {}  # Pointer variable or lowered parameter -> Place.
        self.calls = {}  # id(call) -> (Instance, {argument index: Place}).
        self.dropped = set()  # Pointer locals nothing points anywhere.
        self.name = info.function.name

    @property
    def roots(self):
        return {place.root for place in self.places.values() if place.space == "global"}


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)


def _is_entry(program, function):
    return function_stage_name(function) in STAGE_QUALIFIER_NAMES or any(
        getattr(stage, "entry_point", None) is function for stage in _stages(program)
    )


class PointerLowering:
    """The function instances of one program, with the memory of every pointer in them."""

    def __init__(self, program, target, pass_buffers):
        self.program, self.target = program, target
        self.pass_buffers = pass_buffers
        self.types = TypeTable(program)
        self.globals = self._module_storage()
        structured, native = target not in _PASSES_BUFFERS, target in _NATIVE_POINTERS
        self.functions = [
            FunctionMemory(function, _is_entry(program, function), structured, native)
            for function in program_function_nodes(program)
            if isinstance(getattr(function, "body", None), A.BlockNode)
        ]
        self.by_name = {}
        for info in self.functions:
            self.by_name.setdefault(info.function.name, []).append(info)
        self.instances, self._by_key, self._region = [], {}, {}
        self.index_definitions = {}  # Slot -> the terms each definition gives it.
        self.moved = set()  # Slots a step changes.

    def _module_storage(self):
        declarations = list(getattr(self.program, "global_variables", None) or [])
        for stage in _stages(self.program):
            declarations.extend(getattr(stage, "local_variables", None) or [])
        storage = {}
        for declaration in declarations:
            buffer = storage_buffer(declaration, "var_type")
            declared = buffer or getattr(declaration, "var_type", None)
            known = storage.setdefault(declaration.name, declared)
            if known is not declared and not self.types.same(known, declared):
                storage[declaration.name] = None
        return {name: value for name, value in storage.items() if value is not None}

    # The instances ------------------------------------------------------------------------------------------------

    def build(self):
        for info in self.functions:
            if not info.kinds:
                self.instance(info, {}, {})
        # Settling an instance appends the ones it calls.
        for instance in self.instances:
            self.settle(instance)
        for info in self.functions:
            if any(instance.info is info for instance in self.instances):
                continue
            if not {"pointer", "handle"} & set(info.kinds.values()):
                self.settle(self.instance(info, {}, {}))
            elif not any(other.entry for other in self.functions):
                # Nothing says what a library function's pointers point into.
                raise _Unlowerable(info.function.name)
        self._find_zero_slots()

    def instance(self, info, bindings, types):
        key = (id(info), tuple(sorted(bindings.items(), key=lambda item: item[0])))
        found = self._by_key.get(key)
        if found is None:
            if len(self.instances) >= _MAX_INSTANCES:
                raise _Unlowerable(info.function.name)
            found = Instance(len(self.instances), info, bindings, types)
            self._by_key[key] = found
            self.instances.append(found)
        return found

    def settle(self, instance):
        """Find the memory of ``instance``'s pointers, then bind the memory parameters of the calls it makes."""
        info = instance.info
        for name, binding in instance.bindings.items():
            instance.places[name] = self._parameter_place(instance, name, binding)
        self._settle_locals(instance)
        for name in info.stepped:
            place = instance.places.get(name)
            if place is not None:
                if not place.path or place.path[-1][0] != INDEX:
                    raise _Unlowerable(name)
                self.moved.add(place.path[-1][1][0][1])
        for node in info.nodes:
            if isinstance(node, A.FunctionCallNode):
                self._bind_call(instance, node)

    def _parameter_place(self, instance, name, binding):
        value_type = instance.types[name]
        if binding.kind == "inout":
            return Place(name, "local", (), value_type, True)
        if binding.kind == "view":
            return Place(name, "entry", (), value_type)
        if binding.kind in ("global", "shared"):
            space = "global" if binding.kind == "global" else "local"
            if binding.kind == "shared":
                value_type = instance.info.pointers[name]
            place = Place(binding.root, space, binding.shape, value_type, True)
        else:
            space = "entry" if binding.kind == "buffer" else "local"
            element = self.types.element(value_type)
            place = Place(name, space, ((INDEX, None),), element, True)
        return self._with_slots(instance, name, place)

    @staticmethod
    def _with_slots(instance, name, place):
        count = len(place.indices)
        return place.with_indices(
            [(("+", Slot(instance.index, name, k)),) for k in range(count)]
        )

    def _settle_locals(self, instance):
        info = instance.info
        definitions = {
            name: values
            for name, values in info.definitions.items()
            if name in info.pointers
        }
        places, changed = {}, True
        while changed:
            changed = False
            for name, values in definitions.items():
                for value in values:
                    if id(value) in places:
                        continue
                    try:
                        place = self.pointer(instance, value)
                    except _Unsettled:
                        continue
                    self._define(instance, name, place)
                    places[id(value)] = place
                    changed = True
        for name, values in definitions.items():
            for value in values:
                if id(value) not in places:
                    raise _Unlowerable(name)
                self._note_indices(instance.places[name], places[id(value)])
        for name in info.pointers:
            if name not in instance.places:
                if any(
                    isinstance(node, A.IdentifierNode) and node.name == name
                    for node in info.nodes
                ):
                    raise _Unlowerable(name)
                instance.dropped.add(name)

    def _define(self, instance, name, place):
        if place is None or not self.types.same(
            place.type, instance.info.pointers[name]
        ):
            raise _Unlowerable(name)
        known = instance.places.get(name)
        if known is None:
            instance.places[name] = self._with_slots(instance, name, place)
        elif not known.same_memory(place):
            raise _Unlowerable(name)

    def _note_indices(self, variable, place):
        for mine, given in zip(variable.indices, place.indices):
            self.index_definitions.setdefault(mine[0][1], []).append(given)

    def _find_zero_slots(self):
        """Leave out the indices that are zero wherever they are defined."""
        self.nonzero = set(self.moved)
        changed = True
        while changed:
            changed = False
            for slot, definitions in self.index_definitions.items():
                if slot not in self.nonzero and any(
                    not self.is_zero(term) for terms in definitions for _, term in terms
                ):
                    self.nonzero.add(slot)
                    changed = True

    def is_zero(self, term):
        if isinstance(term, Slot):
            return term not in self.nonzero
        return is_zero_literal(term)

    # Calls --------------------------------------------------------------------------------------------------------

    def resolve(self, instance, call):
        """The program's function ``call`` names, or ``None`` when it is not one with memory parameters."""
        name = call_name(call)
        candidates = self.by_name.get(name, [])
        if not any(info.kinds for info in candidates):
            return None
        if len(candidates) > 1:
            count = len(call.arguments)
            candidates = [c for c in candidates if len(c.parameters) == count]
        if len(candidates) > 1:
            candidates = [c for c in candidates if self._accepts(instance, c, call)]
        if len(candidates) != 1 or len(call.arguments) < len(candidates[0].parameters):
            raise _Unlowerable(name)
        return candidates[0] if candidates[0].kinds else None

    def _accepts(self, instance, info, call):
        for index, argument in enumerate(call.arguments):
            place = self.pointer(instance, argument)
            if info.kinds.get(index) == "pointer":
                pointee = info.pointers[info.parameters[index].name]
                if place is None or not self.types.same(place.type, pointee):
                    return False
            elif index not in info.kinds and place is not None and place.derived:
                return False
        return True

    def _bind_call(self, instance, call):
        callee = self.resolve(instance, call)
        if callee is None:
            return
        given = {
            index: self._argument_place(instance, kind, call.arguments[index])
            for index, kind in callee.kinds.items()
        }
        bindings, types, places, holders = {}, {}, {}, {}
        for index, place in given.items():
            name, kind = callee.parameters[index].name, callee.kinds[index]
            if kind == "pointer" and place is not None and place.space == "local":
                roots = [
                    other.root
                    for i, other in given.items()
                    if other is not None and callee.kinds[i] == "pointer"
                ]
                if roots.count(place.root) > 1:
                    bound = self._bind_shared(instance, callee, name, place, holders)
                    bindings[name], types[name], places[index] = bound
                    continue
            bound = self._bind(instance, callee, name, kind, place)
            if bound is not None:
                bindings[name], types[name], places[index] = bound
        target = self.instance(callee, bindings, types)
        instance.calls[id(call)] = (target, places)
        for index, place in places.items():
            name = callee.parameters[index].name
            binding = bindings[name]
            for position, terms in enumerate(self.passed_indices(binding, place)):
                slot = Slot(target.index, name, position)
                self.index_definitions.setdefault(slot, []).append(terms)

    @staticmethod
    def passed_indices(binding, place):
        """The indices of ``place`` that a call passes besides the memory ``binding`` passes."""
        if binding.kind in ("inout", "view"):
            return []
        if binding.kind in ("array", "buffer"):
            return place.indices[-1:]
        return place.indices

    def _argument_place(self, instance, kind, argument):
        try:
            if kind == "pointer":
                return self.pointer(instance, argument)
            place = self.place(instance, argument)
            if kind == "unsized" and not self.types.is_array(
                getattr(place, "type", None)
            ):
                return None
            return place
        except _Unsettled as unsettled:
            raise _Unlowerable(str(unsettled)) from unsettled

    def _bind(self, instance, callee, name, kind, place):
        """``(binding, declared type, place)`` for the memory a call passes to ``name``; ``None`` leaves it as is."""
        if place is None or place.space in ("value", "mixed"):
            if kind in ("pointer", "handle"):
                raise _Unlowerable(name)
            return None
        if kind == "pointer" and not self.types.same(place.type, callee.pointers[name]):
            raise _Unlowerable(name)
        if place.space == "entry":
            buffer = instance.types.get(place.root)
            buffer = buffer or instance.info.storage[place.root][1]
            if self.pass_buffers and isinstance(buffer, Buffer):
                if kind == "pointer" and len(place.path) == 1:
                    key = self.types.key(buffer)
                    return Binding("buffer", type_key=key), buffer, place
                if kind == "unsized" and not place.path:
                    key = self.types.key(buffer)
                    return Binding("view", type_key=key), buffer, place
            raise _NeedsGlobal(instance.info, place.root)
        if place.space == "global":
            if self.pass_buffers and kind == "unsized" and not place.path:
                return None  # :mod:`.unsized_arrays` declares the parameter as the structured buffer.
            binding = Binding("global", place.root, place.shape)
            declared = callee.pointers[name] if kind == "pointer" else place.type
            return binding, declared, place
        if kind != "pointer":
            return None
        if not self.moves(callee, name):
            pointee = callee.pointers[name]
            return Binding("inout", type_key=self.types.key(pointee)), pointee, place
        array = self._local_array(instance, place)
        if array is None:
            raise _Unlowerable(name)
        return Binding("array", type_key=self.types.key(array)), array, place

    def _bind_shared(self, instance, callee, name, place, holders):
        """Bind one of several pointers into one local variable: the first passes the variable, each its indices."""
        value_type = self._typed(instance, place.root, ())
        if (
            value_type is None
            or not self.types.same(place.type, callee.pointers[name])
            or isinstance(value_type, A.ArrayType)
            and not self.has_constant_size(value_type)
        ):
            raise _Unlowerable(name)
        holder = holders.setdefault(place.root, name)
        binding = Binding("shared", holder, place.shape, self.types.key(value_type))
        declared = value_type if holder == name else callee.pointers[name]
        return binding, declared, place

    def _local_array(self, instance, place):
        """The fixed-size array whose elements the local pointer ``place`` moves over, or ``None``."""
        if not place.path or place.path[-1][0] != INDEX:
            return None
        holder = self._typed(instance, place.root, place.path[:-1])
        if not isinstance(holder, A.ArrayType) or not self.has_constant_size(holder):
            return None
        return holder

    def has_constant_size(self, value_type):
        """Whether every function can spell the size of the array type ``value_type``."""
        size = value_type.size
        return literal_int(size) is not None or (
            isinstance(size, A.IdentifierNode)
            and size.name in _global_names(self.program)
        )

    def _typed(self, instance, root, path):
        binding = instance.bindings.get(root)
        if binding is not None:
            value_type = instance.types[root]
        else:
            value_type = instance.info.storage.get(root, (None, None))[1]
        for kind, value in path:
            value_type = self._step_type(value_type, kind, value)
        return value_type

    def _step_type(self, value_type, kind, value):
        if kind == INDEX:
            return self.types.element(value_type)
        return self.types.member(value_type, value) if kind == MEMBER else None

    def moves(self, info, name):
        """Whether ``info`` uses the pointer ``name`` for more than the one object it points at."""
        key = (id(info), name)
        if key in self._region:
            return self._region[key]
        self._region[key] = False  # A recursive call adds no other use.
        self._region[key] = any(
            self._moves_at(info, node)
            for node in info.nodes
            if isinstance(node, A.IdentifierNode) and node.name == name
        )
        return self._region[key]

    def _moves_at(self, info, node):
        parent = info.parents.get(id(node))
        if isinstance(parent, A.UnaryOpNode) and parent.operator == "*":
            return False
        if isinstance(parent, A.PointerAccessNode):
            return False
        if isinstance(parent, A.ArrayAccessNode) and parent.array_expr is node:
            return not is_zero_literal(parent.index_expr)
        if isinstance(parent, A.VariableNode) and parent.name in info.pointers:
            return self.moves(info, parent.name)
        if isinstance(parent, A.FunctionCallNode):
            callees = self.by_name.get(call_name(parent), [])
            if not callees:
                return False
            position = next(
                (i for i, a in enumerate(parent.arguments) if a is node), None
            )
            return any(
                self.moves(c, c.parameters[position].name)
                for c in callees
                if c.kinds.get(position) == "pointer"
            )
        return True

    # Expressions --------------------------------------------------------------------------------------------------

    def place(self, instance, node):
        """The memory the lvalue ``node`` designates, or ``None``."""
        if isinstance(node, A.IdentifierNode):
            return self._variable(instance, node.name)
        if isinstance(node, A.ArrayAccessNode):
            pointer = self.pointer(instance, node.array_expr)
            if pointer is not None:
                return pointer.advanced((("+", node.index_expr),))
            holder = self.place(instance, node.array_expr)
            if holder is None:
                return None
            element = self.types.element(holder.type)
            return holder.extended(INDEX, (("+", node.index_expr),), element)
        if isinstance(node, A.MemberAccessNode):
            holder = self.place(instance, node.object_expr)
        elif isinstance(node, A.PointerAccessNode):
            holder = self.pointer(instance, node.pointer_expr)
        elif isinstance(node, A.SwizzleNode):
            holder = self.place(instance, node.vector_expr)
            return holder and holder.extended(SWIZZLE, node.components, None)
        elif isinstance(node, A.UnaryOpNode) and node.operator == "*":
            return self.pointer(instance, node.operand)
        else:
            return None
        if holder is None:
            return None
        member = self.types.member(holder.type, node.member)
        return holder.extended(MEMBER, node.member, member)

    def _variable(self, instance, name):
        info = instance.info
        if name in instance.places and name not in info.pointers:
            return instance.places[name]
        if name in info.pointers:
            return None
        if name in info.storage:
            space, value_type = info.storage[name]
            return Place(name, space, (), value_type)
        if name in self.globals:
            return Place(name, "global", (), self.globals[name])
        return None

    def pointer(self, instance, node):
        """The memory the pointer expression ``node`` points at, or ``None`` when it is no pointer."""
        if isinstance(node, A.IdentifierNode) and node.name in instance.info.pointers:
            if node.name not in instance.places:
                raise _Unsettled(node.name)
            return instance.places[node.name]
        if isinstance(node, A.UnaryOpNode):
            if node.operator == "&":
                return self.place(instance, node.operand)
            if node.operator in ("++", "--"):
                return self._stepped(instance, node)
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            return self._sum(instance, node)
        if isinstance(node, A.TernaryOpNode):
            return self._choice(instance, node)
        place = self.place(instance, node)
        if place is None or not self.types.is_array(place.type):
            return None
        first = (("+", A.LiteralNode(0, A.PrimitiveType("int"))),)
        return place.extended(INDEX, first, self.types.element(place.type))

    def _stepped(self, instance, node):
        operand = node.operand
        if not (
            isinstance(operand, A.IdentifierNode)
            and operand.name in instance.info.pointers
        ):
            return None
        place = self.pointer(instance, operand)
        if not place.path or place.path[-1][0] != INDEX:
            raise _Unlowerable(operand.name)
        slot = place.path[-1][1][0][1]
        return place.with_indices([*place.indices[:-1], (("+", Step(slot, node)),)])

    def _sum(self, instance, node):
        left, right = (self.pointer(instance, e) for e in (node.left, node.right))
        if left is not None and right is None:
            pointer, step, sign = left, node.right, node.operator
        elif right is not None and left is None and node.operator == "+":
            pointer, step, sign = right, node.left, "+"
        else:
            return None
        return pointer.advanced(((sign, step),))

    def _choice(self, instance, node):
        sides = [self.pointer(instance, e) for e in (node.true_expr, node.false_expr)]
        if None in sides:
            return None
        first, second = sides
        if not first.same_memory(second):
            raise _Unlowerable("a conditional pointer into two memories")
        return first.with_indices(
            [
                (("+", Choice(node.condition, mine, theirs)),)
                for mine, theirs in zip(first.indices, second.indices)
            ]
        )


def _mentions_pointers(program, structured_parameters):
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        if not _is_entry(program, function) and any(
            memory_parameter_kind(parameter, structured_parameters)
            for parameter in function.parameters or []
        ):
            return True
        if any(
            isinstance(node, A.VariableNode) and pointee_type(node, "var_type")
            for node in function_body_nodes(function)
        ):
            return True
    return False


def _write(lowering):
    """Replace the program's functions by the lowering's instances of them."""
    program = lowering.program
    names = _global_names(program)
    written = {}
    grouped = {}
    for instance in lowering.instances:
        grouped.setdefault(id(instance.info.function), []).append(instance)
    taken = names | set(lowering.by_name) | set(lowering.globals)
    for instances in grouped.values():
        name = instances[0].info.function.name
        if len(instances) == 1 and len(lowering.by_name[name]) == 1:
            continue
        for instance in instances:
            if instance.bindings:
                roots = [
                    binding.root if binding.kind == "global" else "local"
                    for binding in instance.bindings.values()
                ]
                instance.name = _unique("_".join((name, *dict.fromkeys(roots))), taken)
    for function, instances in grouped.items():
        written[function] = [
            InstanceWriter(lowering, instance, taken).function()
            for instance in instances
        ]

    def replaced(functions):
        result = []
        for function in functions or []:
            lowered = isinstance(getattr(function, "body", None), A.BlockNode)
            result.extend(written.get(id(function), [] if lowered else [function]))
        return result

    for stage in _stages(program):
        entry = getattr(stage, "entry_point", None)
        if id(entry) in written:
            stage.entry_point = written[id(entry)][0]
        stage.local_functions = replaced(getattr(stage, "local_functions", None))
    program.functions = replaced(program.functions)


def _declare_globally(lowering, info, name):
    """Declare the buffer or workgroup variable ``name`` of the entry point ``info`` as a module global."""
    program, function = lowering.program, info.function
    if not info.entry:
        raise _Unlowerable(name)
    taken = _global_names(program) | set(lowering.globals)
    declarations, renames = [], {}
    if name in info.workgroup_locals:
        local = info.workgroup_locals[name]
        if isinstance(local.var_type, A.ArrayType) and not lowering.has_constant_size(
            local.var_type
        ):
            raise _Unlowerable(name)
        _remove_statement(function.body, local)
        local.qualifiers = [
            "workgroup" if q == "threadgroup" else q for q in local.qualifiers
        ]
        declarations.append(local)
    else:
        resources = [
            parameter
            for parameter in function.parameters
            if info.storage[parameter.name][0] == "entry"
        ]
        if lowering.target in _PASSES_BUFFERS and any(
            parameter not in resources and _is_resource(parameter)
            for parameter in function.parameters
        ):
            # The remaining resource parameters would be numbered after the globals.
            raise _Unlowerable(name)
        for parameter in resources:
            declaration = _global_buffer(parameter)
            if _is_compute_entry(program, function):
                declaration.add_annotation(ENTRY_ARGUMENT_ANNOTATION, function.name)
            declarations.append(declaration)
        function.parameters = [p for p in function.parameters if p not in resources]
    for declaration in declarations:
        if declaration.name in taken:
            renames[declaration.name] = _unique(
                f"{function.name}_{declaration.name}", taken
            )
            declaration.name = renames[declaration.name]
    if renames:
        _rename_identifiers(function.body, renames)
    program.global_variables = [
        *(getattr(program, "global_variables", None) or []),
        *declarations,
    ]


def _is_compute_entry(program, function):
    """Whether ``function`` is a compute entry point, which is a pipeline of its own."""
    return function_stage_name(function) == "compute" or any(
        stage.stage == A.ShaderStage.COMPUTE and stage.entry_point is function
        for stage in _stages(program)
    )


def _is_resource(parameter):
    names = {str(a.name).lower() for a in parameter.attributes or []}
    return bool(names & {"buffer", "texture", "sampler", "binding", "register"})


def _global_buffer(parameter):
    buffer = storage_buffer(parameter, "param_type", True)
    declared = parameter.param_type
    if not isinstance(declared, A.NamedType):
        declared = A.NamedType(buffer.spelling, [buffer.element])
    return A.VariableNode(
        parameter.name, declared, attributes=list(parameter.attributes or [])
    )


def _remove_statement(block, statement):
    for node in (block, *block.walk()):
        statements = getattr(node, "statements", None)
        if isinstance(statements, list) and any(s is statement for s in statements):
            node.statements = [s for s in statements if s is not statement]
            return
    raise _Unlowerable(statement.name)


def lower_memory_pointers(program, target) -> None:
    """Write the pointers of ``program`` as indices for ``target``, or leave a program that has another pointer."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    if not _mentions_pointers(program, target not in _PASSES_BUFFERS):
        return
    work = copy.deepcopy(program)
    pass_buffers = target in _PASSES_BUFFERS
    while True:
        lowering = PointerLowering(work, target, pass_buffers)
        try:
            lowering.build()
            _write(lowering)
            break
        except _NeedsGlobal as needed:
            try:
                if needed.info.entry:
                    _declare_globally(lowering, needed.info, needed.name)
                elif pass_buffers:
                    pass_buffers = False
                else:
                    return
            except _Unlowerable:
                return
        except (_Unlowerable, _PointerFormError):
            return
    vars(program).update(vars(work))

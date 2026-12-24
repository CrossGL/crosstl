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

- A pointer to another element type than the memory's (``(ushort*)words``) is the byte it starts at and an index, and
  its accesses are written on the memory's 32-bit words (:mod:`.memory_views`). SPIR-V output, which writes the other
  pointers itself, takes this form for the programs that have such a pointer. HLSL and GLSL output also write some
  of these pointers themselves, and take this form for the programs they refuse (:mod:`.word_view_fallback`).

A pointer that may point into two memories, or that is returned, stored or tested for null, has no such form. The
program is then left as it is, for the generators to refuse.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import NamedTuple

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from ..codegen.hlsl_entry_arguments import ENTRY_ARGUMENT_ANNOTATION
from ..codegen.pointer_reinterpret import PointerReinterpretationError
from ..codegen.stage_utils import STAGE_QUALIFIER_NAMES, function_stage_name
from .compute_entry_values import _global_names, _rename_identifiers, _unique
from .declaration_scopes import separate_pointer_names
from .hub_types import call_name, element_type_node, iter_structs
from .memory_places import (
    INDEX,
    MEMBER,
    SWIZZLE,
    VIEW,
    Buffer,
    Choice,
    Element,
    FunctionMemory,
    Place,
    Scaled,
    Slot,
    Step,
    TypeTable,
    View,
    _NeedsGlobal,
    is_zero_literal,
    literal_int,
    memory_parameter_kind,
    pointee_type,
    pointer_array,
    storage_buffer,
    writes_to,
)
from .memory_pointer_arrays import index_pointer_arrays
from .memory_pointer_rewrite import InstanceWriter, _PointerFormError
from .memory_view_constants import constant_words
from .memory_views import (
    ViewWords,
    _ViewError,
    _WordsNeeded,
    declare_words,
    layout_rules,
    packs_vectors,
    vector_lanes,
    word_kind,
)
from .rewrite import child_slots, get_child, set_child
from .structured_layouts import _substitute, declared_layout

__all__ = [
    "TARGETS",
    "WORD_VIEWS",
    "has_struct_pointers",
    "index_struct_pointers",
    "lower_memory_pointers",
]

TARGETS = frozenset({"rust", "slang", "wgsl"})
# Slang passes structured buffers to functions, so a helper takes the buffer itself.
_PASSES_BUFFERS = frozenset({"slang"})
# WGSL declares a pointer that is only dereferenced as ``let p = &place;``.
_NATIVE_POINTERS = frozenset({"wgsl"})
# The targets that write their pointers themselves and get this form for programs with reinterpreted ones: always, or
# when the program asks for it or has one that the generator would read at other bytes (:func:`_misread`).
_GLSL_TARGETS = frozenset({"opengl", "glsl", "gles", "essl", "webgl"})
_ON_REQUEST = frozenset({"directx"}) | _GLSL_TARGETS
_VIEWS_ONLY = frozenset({"vulkan", "spirv"}) | _ON_REQUEST
_VIEW_TARGETS = frozenset({"slang", "wgsl"}) | _VIEWS_ONLY
_LANGUAGES = {"directx": "HLSL", "vulkan": "SPIR-V", "spirv": "SPIR-V"}
# The program annotation that asks for it. The pass sets it to ``False`` on a program that could have asked.
WORD_VIEWS = "word_views"
_MAX_INSTANCES = 512
_BUFFER_SPACES = frozenset({"device", "constant", "storage", "global"})
_WORKGROUP_SPACES = frozenset({"threadgroup", "workgroup", "groupshared"})


_ZERO = (("+", A.LiteralNode(0, A.PrimitiveType("int"))),)


class _Unlowerable(Exception):
    """A pointer of the program has no form as memory and indices."""


class _Unsettled(_Unlowerable):
    """A pointer expression reads a pointer variable whose memory is not known yet."""


class _NeedsView(Exception):
    """A pointer to another type reaches the memory ``key``, whose accesses all have to be views."""

    def __init__(self, key):
        super().__init__(key)
        self.key = key


class Binding(NamedTuple):
    """What a call passes for a memory parameter.

    ``global`` memory is named by the helper, which takes the indices of the path ``shape`` from ``root``. ``inout``
    is one local object, ``array`` a local array and an index into it, ``buffer`` a storage buffer and an index, and
    ``view`` a whole storage buffer.
    ``shared`` is a pointer into a local variable that another pointer argument points into too: the parameter
    ``root`` holds the variable, and each of them passes its indices. A pointer into a ``constant`` argument that is
    no buffer takes the object, or its array, by value.
    ``moved`` is a pointer passed by reference that the helper changes, whose indices are ``inout``. Where a call
    passes one pointer to several such parameters, ``indices`` names the one whose indices the others share.
    """

    kind: str
    root: str = ""
    shape: tuple = ()
    type_key: object = None
    constant: bool = False
    moved: bool = False
    indices: str = ""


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

    def __init__(
        self, program, target, pass_buffers, viewed=(), words=(), views=("metal", False)
    ):
        self.program, self.target = program, target
        self.viewed = (
            viewed  # The keys of the memories that views reach, by :meth:`_memory_key`.
        )
        self.as_words = words  # The names of the ones declared as ``uint``.
        self.views = ViewWords(program, *views)
        self.pass_buffers = pass_buffers
        self.types = TypeTable(program)
        self.globals = self._module_storage()
        structured = target not in _PASSES_BUFFERS or bool(viewed)
        native = target in _NATIVE_POINTERS and not viewed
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
        own = "constant" if binding.constant else "local"
        if binding.kind == "inout":
            return Place(name, own, (), value_type, True)
        if binding.kind == "view":
            return Place(name, "entry", (), value_type)
        if binding.kind in ("global", "shared"):
            space = "global" if binding.kind == "global" else "local"
            if binding.kind == "shared":
                value_type = instance.info.pointers[name]
            place = Place(binding.root, space, binding.shape, value_type, True)
        else:
            space = "entry" if binding.kind == "buffer" else own
            element = self.types.element(value_type)
            place = Place(name, space, ((INDEX, None),), element, True)
        return self._with_slots(instance, binding.indices or name, place)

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
        if isinstance(term, Element):
            term = term.slot
        if isinstance(term, Slot):
            return term not in self.nonzero
        if isinstance(term, Scaled):
            return all(self.is_zero(inner) for _, inner in term.terms)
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
        self._bind_references(instance, callee, call, bindings)
        target = self.instance(callee, bindings, types)
        instance.calls[id(call)] = (target, places)
        for index, place in places.items():
            name = callee.parameters[index].name
            binding = bindings[name]
            for position, terms in enumerate(self.passed_indices(binding, place)):
                slot = Slot(target.index, name, position)
                self.index_definitions.setdefault(slot, []).append(terms)
                if binding.moved:
                    # The call leaves the index the helper ends with in the caller's.
                    self.index_definitions.setdefault(terms[0][1], []).append(
                        (("+", slot),)
                    )

    def _bind_references(self, instance, callee, call, bindings):
        """Mark the pointers in ``bindings`` that ``callee`` takes by reference and changes for its caller too."""
        given = {}
        for index in callee.kinds:
            name = callee.parameters[index].name
            if name in callee.references and name in bindings:
                variable = getattr(call.arguments[index], "name", index)
                given.setdefault(variable, []).append(name)
        for variable, names in given.items():
            if not any(self.changes(callee, name) for name in names):
                continue
            if variable not in instance.info.pointers or (
                variable in instance.info.arrays
            ):
                raise _Unlowerable(names[0])
            for name in names:
                shared = names[0] if name != names[0] else ""
                bindings[name] = bindings[name]._replace(moved=True, indices=shared)

    def changes(self, info, name):
        """Whether ``info`` points its parameter ``name``, a pointer passed by reference, elsewhere."""
        key = (id(info), name, "changes")
        if key not in self._region:
            self._region[key] = False  # A recursive call adds no other change.
            self._region[key] = (
                name in info.stepped
                or name in info.definitions
                or any(
                    self._changed_by(node, name)
                    for node in info.nodes
                    if isinstance(node, A.FunctionCallNode)
                )
            )
        return self._region[key]

    def _changed_by(self, call, name):
        return any(
            parameter.name in callee.references and self.changes(callee, parameter.name)
            for callee in self.by_name.get(call_name(call), [])
            for parameter, argument in zip(callee.parameters, call.arguments)
            if isinstance(argument, A.IdentifierNode) and argument.name == name
        )

    @staticmethod
    def passed_indices(binding, place):
        """The indices of ``place`` that a call passes besides the memory ``binding`` passes."""
        if binding.kind in ("inout", "view") or binding.indices:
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
        if place.viewed and place.space != "local":
            if place.space != "global":
                raise _NeedsGlobal(instance.info, place.root)
            declared = callee.pointers[name] if kind == "pointer" else place.type
            if declared is None or isinstance(declared, Buffer):
                raise _Unlowerable(name)
            return Binding("global", place.root, place.shape), declared, place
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
        if place.viewed:
            raise _Unlowerable(name)
        kind, declared = "inout", callee.pointers[name]
        if self.moves(callee, name):
            kind, declared = "array", self._local_array(instance, place)
            if declared is None:
                raise _Unlowerable(name)
        key = self.types.key(declared)
        constant = place.space == "constant"
        return Binding(kind, type_key=key, constant=constant), declared, place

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
        names = _global_names(self.program)

        def constant(size):
            if isinstance(size, A.BinaryOpNode):
                return constant(size.left) and constant(size.right)
            if isinstance(size, A.IdentifierNode):
                return size.name in names
            return literal_int(size) is not None

        return constant(value_type.size)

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
            if self._array_element(instance, node):
                return None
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
        elif name in self.globals:
            space, value_type = "global", self.globals[name]
        else:
            return None
        place = Place(name, space, (), value_type)
        if self._memory_key(instance, place) in self.viewed:
            return self._whole_view(place)
        return place

    # Views --------------------------------------------------------------------------------------------------------

    def word_kind(self, root, memory):
        """The scalar kind of the 32-bit words the viewed memory ``root`` of type ``memory`` is declared with."""
        return "u" if root in self.as_words else word_kind(memory) or "u"

    @staticmethod
    def _memory_key(instance, place):
        owner = None if place.space == "global" else id(instance.info.function)
        return owner, place.root

    def _whole_view(self, place):
        """The place of a whole variable that views reach, as a view of its own element type."""
        element = place.type
        if self.types.is_array(element):
            element = self.types.element(element)
        view = View(self.types.key(element), element)
        path = ((VIEW, view), (INDEX, _ZERO))
        if element is place.type:
            path = (*path, (INDEX, _ZERO))
        return Place(place.root, place.space, path, place.type, True)

    def _reinterpreted(self, instance, node):
        """The memory a pointer cast to another type points at."""
        place = self.pointer(instance, node.expression)
        pointee = getattr(node.target_type, "pointee_type", None)
        if place is None or pointee is None:
            return None
        if place.type is not None and self.types.same(place.type, pointee):
            return place
        if self.target not in _VIEW_TARGETS or place.space not in (
            "global",
            "entry",
            "local",
        ):
            raise _Unlowerable("a reinterpreted pointer")
        if not place.viewed:
            if place.derived and place.space == "local":
                raise _Unlowerable("a view of an inout parameter")
            raise _NeedsView(self._memory_key(instance, place))
        if place.path[-1][0] == INDEX and len(place.path) == 3:
            stride = self.views.stride(self.views.shape(place.path[0][1].type))
            (_, start), (_, index) = place.path[1:]
            terms = (*start, *((("+", Scaled(index, stride)),) if index else ()))
        else:
            leaf = self.views.leaf(place)
            if leaf.swizzle:
                raise _Unlowerable("a pointer to a swizzle")
            terms = tuple(
                ("+", Scaled((("+", term),), factor)) for factor, term in leaf.terms
            )
            offset = A.LiteralNode(leaf.offset, A.PrimitiveType("int"))
            terms = (*terms, ("+", offset))
        view = View(self.types.key(pointee), pointee)
        path = ((VIEW, view), (INDEX, terms), (INDEX, _ZERO))
        return replace(place, path=path, type=pointee, derived=True)

    def pointer(self, instance, node):
        """The memory the pointer expression ``node`` points at, or ``None`` when it is no pointer."""
        if self._array_element(instance, node):
            name = node.array_expr.name
            if name not in instance.places:
                raise _Unsettled(name)
            place = instance.places[name]
            return place.with_indices(
                [
                    (("+", Element(terms[0][1], node.index_expr)),)
                    for terms in place.indices
                ]
            )
        if getattr(node, "name", None) in instance.info.arrays:
            raise _Unlowerable(node.name)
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
        if isinstance(node, A.PointerReinterpretNode):
            return self._reinterpreted(instance, node)
        place = self.place(instance, node)
        if place is None or not self.types.is_array(place.type):
            return None
        return place.extended(INDEX, _ZERO, self.types.element(place.type))

    @staticmethod
    def _array_element(instance, node):
        """Whether ``node`` is an element of an array of pointers."""
        return (
            isinstance(node, A.ArrayAccessNode)
            and isinstance(node.array_expr, A.IdentifierNode)
            and node.array_expr.name in instance.info.arrays
        )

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


def _reads_a_sum(node):
    """Whether ``node`` is ``*(p + n)``."""
    return (
        isinstance(node, A.UnaryOpNode)
        and node.operator == "*"
        and isinstance(node.operand, A.BinaryOpNode)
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
            (
                isinstance(node, A.VariableNode)
                and (pointee_type(node, "var_type") or pointer_array(node))
            )
            or (isinstance(node, A.UnaryOpNode) and node.operator == "*")
            for node in function_body_nodes(function)
        ):
            return True
    return False


def _writes_shared_references(program):
    """Whether a helper writes through a reference to buffer or workgroup memory.

    HLSL and GLSL copy an ``inout`` argument in and out, which also writes back the parts of the object that the
    helper leaves alone, over what other invocations wrote to them in the meantime.
    """
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        references = {
            parameter.name
            for parameter in function.parameters or []
            if memory_parameter_kind(parameter, False) == "reference"
        }
        if references and writes_to(function, references):
            return True
    return False


def _by_reference(program):
    """The helpers of ``program`` that take pointers by reference: name -> [{parameter index: parameter}]."""
    found = {}
    for function in program_function_nodes(program):
        given = {
            index: parameter
            for index, parameter in enumerate(function.parameters or [])
            if pointee_type(parameter, "param_type") is not None
            and {str(q).lower() for q in parameter.qualifiers or []} & {"inout", "out"}
        }
        if given and isinstance(getattr(function, "body", None), A.BlockNode):
            found.setdefault(function.name, []).append(given)
    return found


def _lost_reference(program, target):
    """A pointer parameter whose changes the generator of ``target`` doesn't bring to its caller's pointer, or ``None``.

    The HLSL and GLSL generators pass the index of a pointer into a buffer as an ``inout`` parameter, but no other
    pointer, and an ``inout`` parameter is a copy, which another one of the same pointer doesn't see. They also take
    an index of another buffer for one of the same buffer. SPIR-V output has no form for a changed pointer into other
    memory than a buffer.
    """
    if not _by_reference(program):
        return None
    lowering = PointerLowering(program, target, False)
    for info in lowering.functions:
        for parameter in info.parameters:
            if parameter.name in info.references and (
                parameter.name in info.definitions
                if target in _ON_REQUEST
                else _space(parameter.param_type) not in _BUFFER_SPACES
                and lowering.changes(info, parameter.name)
            ):
                return parameter
    for info in lowering.functions:
        for call in info.nodes:
            if not isinstance(call, A.FunctionCallNode):
                continue
            for callee in lowering.by_name.get(call_name(call), []):
                given = {}
                for parameter, argument in zip(callee.parameters, call.arguments):
                    if parameter.name in callee.references:
                        variable = getattr(argument, "name", id(argument))
                        given.setdefault(variable, []).append(parameter)
                for shared in given.values():
                    if target not in _ON_REQUEST or not any(
                        lowering.changes(callee, p.name) for p in shared
                    ):
                        continue
                    if (
                        len(shared) > 1
                        or _space(shared[0].param_type) not in _BUFFER_SPACES
                    ):
                        return shared[-1]
    return None


def _write(lowering):
    """Replace the program's functions by the lowering's instances of them."""
    program = lowering.program
    names = _global_names(program)
    written = {}
    grouped = {}
    for instance in lowering.instances:
        grouped.setdefault(id(instance.info.function), []).append(instance)
    taken = names | set(lowering.by_name) | set(lowering.globals)
    lowering.views.names = taken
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
            if not lowering.viewed:
                # The remaining resource parameters would be numbered after the globals.
                raise _Unlowerable(name)
            resources = [
                p for p in function.parameters if p in resources or _is_resource(p)
            ]
        for parameter in resources:
            declaration = _global_resource(parameter)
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


def _global_resource(parameter):
    """The module variable that declares the resource an entry point takes as ``parameter``."""
    buffer = storage_buffer(parameter, "param_type", True)
    declared = parameter.param_type
    if buffer is not None and not isinstance(declared, A.NamedType):
        declared = A.NamedType(buffer.spelling, [buffer.element])
    elif isinstance(declared, A.ReferenceType):
        if declared.address_space != "constant":
            raise _Unlowerable(parameter.name)
        declared = A.NamedType("ConstantBuffer", [declared.referenced_type])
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


def _is_view(node):
    return isinstance(node, A.PointerReinterpretNode)


def _point_references(program):
    """Declare the local references to reinterpreted memory (``S& s = *(S*)p``) as pointers to it."""
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        nodes = list(function_body_nodes(function))
        declared = {}
        for node in nodes:
            if isinstance(node, A.VariableNode):
                declared.setdefault(node.name, []).append(node)
        for name, declarations in declared.items():
            node = declarations[0]
            if (
                len(declarations) == 1
                and isinstance(node.var_type, A.ReferenceType)
                and node.initial_value is not None
                and any(map(_is_view, (node.initial_value, *node.initial_value.walk())))
            ):
                node.var_type = A.PointerType(
                    node.var_type.referenced_type,
                    address_space=node.var_type.address_space,
                )
                _substitute(
                    function.body,
                    {name: A.UnaryOpNode("*", A.IdentifierNode(name))},
                )
                node.initial_value = A.UnaryOpNode("&", node.initial_value)


def _declare_words(lowering):
    """Declare the memories whose elements the views read as words as ``uint``, and add the functions they call."""
    program = lowering.program
    owners = [program, *_stages(program)]
    fields = ["global_variables", *["local_variables"] * len(owners[1:])]
    holders = {}
    for owner, field in zip(owners, fields):
        for declaration in getattr(owner, field, None) or []:
            holders[declaration.name] = owner
            if (None, declaration.name) not in lowering.viewed:
                continue
            memory = lowering.globals[declaration.name]
            if lowering.word_kind(declaration.name, memory) == word_kind(memory):
                continue
            element = lowering.types.element(memory)
            if element is None:
                raise _ViewError(declaration.name)
            shape = lowering.views.shape(element)
            value = getattr(declaration, "initial_value", None)
            if value is not None:
                count = literal_int(getattr(declaration.var_type, "size", None))
                if count is None:
                    raise _ViewError(declaration.name)
                uint = A.PrimitiveType("uint")
                words = constant_words(lowering.views, shape, count, value)
                declaration.initial_value = A.ArrayLiteralNode(
                    [A.LiteralNode(word, uint) for word in words]
                )
            declare_words(declaration, lowering.views.stride(shape))
    for root, function in reversed(lowering.views.functions()):
        owner = holders.get(root, program)
        if owner is program:
            program.functions = [function, *(program.functions or [])]
        else:
            owner.local_functions = [function, *(owner.local_functions or [])]


def _moved_buffers(program, function, helpers=None):
    """The buffer parameters of the entry point ``function`` that its body moves, as in ``src += offset;``.

    ``helpers`` are the ones that take pointers by reference (:func:`_by_reference`), which move what they are given.
    """
    if not _is_entry(program, function) or not getattr(function, "body", None):
        return []
    moved = set()
    for node in function_body_nodes(function):
        target = None
        if helpers and isinstance(node, A.FunctionCallNode):
            for given in helpers.get(call_name(node), []):
                passed = [node.arguments[i] for i in given if i < len(node.arguments)]
                moved.update(getattr(argument, "name", None) for argument in passed)
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            target = node.operand
        if isinstance(target, A.IdentifierNode):
            moved.add(target.name)
    return [
        parameter
        for parameter in function.parameters or []
        if parameter.name in moved and storage_buffer(parameter, "param_type", True)
    ]


def _index_buffer_calls(node, name):
    """Write ``buffer_load(name, i)`` and ``buffer_store(name, i, v)`` below ``node`` as subscripts."""
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        _index_buffer_calls(child, name)
        if not (
            isinstance(child, A.FunctionCallNode)
            and call_name(child) in ("buffer_load", "buffer_store")
            and getattr(child.arguments[0], "name", None) == name
        ):
            continue
        element = A.ArrayAccessNode(*child.arguments[:2])
        if call_name(child) == "buffer_store":
            element = A.AssignmentNode(element, child.arguments[2])
        set_child(node, field, key, element)


def _index_pointer_parameters(program):
    """Write ``buffer_load(p, i)`` and ``buffer_store(p, i, v)`` of a pointer parameter ``p`` as subscripts."""
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for parameter in function.parameters or []:
            if isinstance(parameter.param_type, A.PointerType):
                _index_buffer_calls(function.body, parameter.name)


_HOLDERS = {
    A.MemberAccessNode: "object_expr",
    A.ArrayAccessNode: "array_expr",
    A.SwizzleNode: "vector_expr",
}


def _index_addressed_loads(program):
    """Write ``&buffer_load(b, i).member`` as ``&b[i].member``: the address of the element, not of a copy."""
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for node in list(function_body_nodes(function)):
            if not (isinstance(node, A.UnaryOpNode) and node.operator == "&"):
                continue
            holder, field = node, "operand"
            while type(getattr(holder, field)) in _HOLDERS:
                holder = getattr(holder, field)
                field = _HOLDERS[type(holder)]
            load = getattr(holder, field)
            if (
                isinstance(load, A.FunctionCallNode)
                and call_name(load) == "buffer_load"
            ):
                set_child(holder, field, None, A.ArrayAccessNode(*load.arguments[:2]))


def _point_moved_buffers(program):
    """Give every buffer parameter that an entry point moves a pointer local, which is moved instead."""
    helpers = _by_reference(program)
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for parameter in _moved_buffers(program, function, helpers):
            taken = _global_names(program) | {
                getattr(node, "name", None) for node in function_body_nodes(function)
            }
            name = _unique(f"{parameter.name}_moved", taken)
            _rename_identifiers(function.body, {parameter.name: name})
            _index_buffer_calls(function.body, name)
            element = storage_buffer(parameter, "param_type", True).element
            local = A.VariableNode(
                name,
                A.PointerType(element, address_space="device"),
                A.IdentifierNode(parameter.name),
            )
            function.body.statements = [local, *function.body.statements]


def _refuse_views(program, target):
    """Refuse the reinterpreted pointers left in ``program``, which SPIR-V output reads as the buffer's own elements."""
    for function in program_function_nodes(program):
        if isinstance(getattr(function, "body", None), A.BlockNode):
            for node in function_body_nodes(function):
                if _is_view(node):
                    _refuse_view(node, "SPIR-V", target)


def _refuse_reference(parameter, target):
    raise PointerReinterpretationError(
        f"{_LANGUAGES.get(target, 'GLSL')} output cannot bring the changes of the pointer '{parameter.name}', which "
        "is passed by reference, back to its caller",
        target_type=getattr(parameter.param_type.pointee_type, "name", ""),
        target_backend=target,
        reason="untraced-reference",
        source_location=getattr(parameter, "source_location", None),
    )


def _refuse_view(node, language, target):
    pointee = getattr(node.target_type, "pointee_type", None)
    raise PointerReinterpretationError(
        f"{language} output cannot follow this pointer to another element type: it is assigned, passed or "
        "selected where the memory it points into is not known",
        target_type=getattr(pointee, "name", str(pointee)),
        target_backend=target,
        reason="untraced-view",
        source_location=getattr(node, "source_location", None),
    )


def _misread(program, target, source):
    """The first view of a buffer that the HLSL and GLSL generators would read at other bytes than ``source`` does.

    They read each lane of a vector from an element of its own, and an element of 8 or 16 bits as a 32-bit word. The
    lanes of a ``uchar4`` or ``half2`` share the words of a ``uint`` buffer, and a ``float3`` of Metal is 16 bytes
    long. The HLSL generator reads workgroup memory that way too.
    """
    views = ViewWords(program, layout_rules(source))
    spaces = _BUFFER_SPACES | (_WORKGROUP_SPACES if target == "directx" else set())
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for node in function_body_nodes(function):
            if not _is_view(node) or _space(node.target_type) not in spaces:
                continue
            try:
                shape = views.shape(node.target_type.pointee_type)
                lanes = vector_lanes(shape) or 1
                if lanes > 1 and views.stride(shape) != 4 * lanes:
                    own = _entry_element(program, function, node.expression)
                    if own is None or not views.repeats(shape, views.shape(own)):
                        return node
            except _ViewError:
                continue
    return None


def _entry_element(program, function, pointer):
    """The element type of the buffer parameter of an entry point that ``pointer`` points into, or ``None``."""
    while isinstance(pointer, A.BinaryOpNode) and pointer.operator in ("+", "-"):
        pointer = pointer.left
    if isinstance(pointer, A.UnaryOpNode) and pointer.operator == "&":
        pointer = pointer.operand
        while isinstance(pointer, A.ArrayAccessNode):
            pointer = pointer.array_expr
    if not isinstance(pointer, A.IdentifierNode) or not _is_entry(program, function):
        return None
    if any(
        isinstance(node, A.VariableNode) and node.name == pointer.name
        for node in function_body_nodes(function)
    ):
        return None
    for parameter in function.parameters or []:
        if parameter.name == pointer.name:
            return element_type_node(parameter.param_type)
    return None


def _space(pointer):
    return str(getattr(pointer, "address_space", None) or "").lower()


def _refuse_pointer_arrays(program, target):
    """Refuse a local array of pointers, which Slang output would declare as one of ``T*``."""
    for node in program.walk():
        pointee = pointer_array(node)
        if pointee is not None:
            raise PointerReinterpretationError(
                f"Slang output cannot write the array of pointers '{node.name}' as indices: its elements point into "
                "more than one memory, or one is moved or passed on",
                target_type=getattr(pointee, "name", str(pointee)),
                target_backend=target,
                reason="untraced-pointer-array",
                source_location=getattr(node, "source_location", None),
            )


def _lowered(work, target, source):
    """The copy ``work`` of a program with its pointers written as indices, or ``None``."""
    separate_pointer_names(work)
    _point_references(work)
    _index_pointer_parameters(work)
    _index_addressed_loads(work)
    _point_moved_buffers(work)
    index_pointer_arrays(work)
    pass_buffers = target in _PASSES_BUFFERS
    viewed, words = set(), set()
    views = layout_rules(source), packs_vectors(source)
    while True:
        lowering = PointerLowering(work, target, pass_buffers, viewed, words, views)
        try:
            lowering.build()
            _write(lowering)
            _declare_words(lowering)
            return work
        except _NeedsView as needed:
            if needed.key in viewed:
                return None
            viewed.add(needed.key)
        except _WordsNeeded as needed:
            if needed.root in words:
                return None
            words.add(needed.root)
        except _NeedsGlobal as needed:
            try:
                if needed.info.entry:
                    _declare_globally(lowering, needed.info, needed.name)
                elif pass_buffers:
                    pass_buffers = False
                else:
                    return None
            except _Unlowerable:
                return None
        except _Unlowerable:
            if not pass_buffers:
                return None
            pass_buffers = False
        except (_PointerFormError, _ViewError):
            return None


def has_struct_pointers(program, placed=True) -> bool:
    """Whether a function of ``program`` has a pointer to a structure as a parameter or a local.

    Without ``placed``, a parameter whose ``@buffer_layout`` names the layout of its elements does not count: such a
    buffer is passed as words already.
    """
    structs = {struct.name for struct in iter_structs(program)}
    for function in program_function_nodes(program):
        pointees = [
            pointee_type(parameter, "param_type")
            for parameter in function.parameters or []
            if placed or declared_layout(parameter) is None
        ]
        if isinstance(getattr(function, "body", None), A.BlockNode):
            pointees += [
                pointee_type(node, "var_type")
                for node in function_body_nodes(function)
                if isinstance(node, A.VariableNode)
            ]
        if any(getattr(pointee, "name", None) in structs for pointee in pointees):
            return True
    return False


def index_struct_pointers(program, target, source="") -> bool:
    """Write the pointers of ``program`` as indices for a target that keeps the others; whether it was possible."""
    if not isinstance(program, A.ShaderNode) or not _mentions_pointers(program, True):
        return False
    lowered = _lowered(copy.deepcopy(program), target, source)
    if lowered is None:
        return False
    vars(program).update(vars(lowered))
    return True


def lower_memory_pointers(program, target, source="") -> None:
    """Write the pointers of ``program`` as indices for ``target``, or leave a program that has another pointer.

    ``source`` is the language whose rules lay out the types of reinterpreted pointers.
    """
    views_only = target in _VIEWS_ONLY
    if target not in TARGETS | _VIEWS_ONLY or not isinstance(program, A.ShaderNode):
        return
    misread = None
    lost = _lost_reference(program, target) if views_only else None
    asked = program.annotations.get(WORD_VIEWS)
    if not asked and not any(_is_view(node) for node in program.walk()):
        pointers = _mentions_pointers(program, target not in _PASSES_BUFFERS)
        if target in _ON_REQUEST:
            needed = _writes_shared_references(program)
        else:
            needed = (
                any(_moved_buffers(program, f) for f in program_function_nodes(program))
                or any(_reads_a_sum(node) for node in program.walk())
                or any(pointer_array(node) for node in program.walk())
                or (pointers and not views_only)
            )
        if not needed and lost is None:
            if pointers and views_only:
                program.annotations[WORD_VIEWS] = False
            return
    # Buffers that keep the source's bytes can hold the words of the views too.
    elif (
        target in _ON_REQUEST
        and not asked
        and program.annotations.get("narrow_buffer_layout") != "source"
    ):
        misread = _misread(program, target, source)
        if misread is lost is None and not _writes_shared_references(program):
            program.annotations[WORD_VIEWS] = False
            return
    lowered = _lowered(copy.deepcopy(program), target, source)
    if lowered is not None:
        vars(program).update(vars(lowered))
    elif misread is not None:
        _refuse_view(misread, _LANGUAGES.get(target, "GLSL"), target)
    elif lost is not None:
        _refuse_reference(lost, target)
    elif views_only:
        _refuse_views(program, target)
    elif target == "slang":
        _refuse_pointer_arrays(program, target)

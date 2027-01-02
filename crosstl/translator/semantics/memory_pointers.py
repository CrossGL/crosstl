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
  its accesses are written on the memory's 32-bit words (:mod:`.memory_views`). SPIR-V, OpenCL C and Mojo output, which
  write the other pointers themselves, take this form for the programs that have such a pointer. HLSL and GLSL output
  also write some of these pointers themselves, and take this form for the programs they refuse
  (:mod:`.word_view_fallback`).

- A buffer or workgroup pointer that may point into two memories or be null, such as the cursor of a linked list, is
  the number of the memory, 0 for null, the byte it starts at and an index.

A pointer that is stored in memory, or used in a way that has no such form, leaves the program as it is, for the
generators to refuse.
"""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cached_property
from typing import NamedTuple

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from ..codegen.hlsl_entry_arguments import (
    ENTRY_ARGUMENT_ANNOTATION,
    GRAPHICS_ARGUMENT_ANNOTATION,
    GRAPHICS_ENTRIES_ANNOTATION,
    rename_entry_arguments,
)
from ..codegen.pointer_reinterpret import PointerReinterpretationError
from ..codegen.stage_utils import STAGE_QUALIFIER_NAMES, function_stage_name
from ..codegen.union_layout import (
    has_word_storage,
    union_size,
    valid_union_lane_layout,
)
from .argument_conditions import keep_argument_condition
from .byte_pointer_arguments import passes_byte_buffers
from .compute_entry_values import _global_names, _rename_identifiers, _unique
from .constant_branches import drop_constant_branches
from .declaration_scopes import FreeReads, FreshNames, separate_pointer_names
from .descriptor_array_views import untraced_view
from .float_atomics import floats_need_words
from .host_threadgroup_memory import EXTENT_MACROS, declare_macro_sized_memory
from .hub_types import call_name, element_type_node, iter_structs, type_from_node
from .large_buffer_elements import has_large_elements, large_buffers
from .member_array_pointers import moves_through_members
from .memory_places import (
    INDEX,
    MEMBER,
    NULL,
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
    _OneOfSeveral,
    changes_atomically,
    is_null_pointer,
    is_zero_literal,
    literal_int,
    memory_parameter_kind,
    null_place,
    pointee_type,
    pointer_array,
    storage_buffer,
    writes_to,
)
from .memory_pointer_arrays import index_pointer_arrays, is_pointer_array
from .memory_pointer_rewrite import InstanceWriter, _PointerFormError
from .memory_pointer_views import _UnnamedBuffers, local_words
from .memory_view_constants import constant_words
from .memory_view_unions import drop_unused_unions
from .memory_views import (
    ViewWords,
    _NeedsView,
    _ViewError,
    _WordsNeeded,
    declare_block_words,
    declare_wide,
    declare_words,
    lanes_of,
    layout_rules,
    own_elements,
    packs_vectors,
    word_kind,
)
from .pointer_addresses import (
    address_conversion,
    byte_terms,
    integer_conversion,
    leave_addresses,
    refuse_addresses,
)
from .pointer_comparisons import compares_pointers
from .reference_targets import aim_references
from .rewrite import child_slot_list, get_child, is_pure, set_child
from .shared_pointer_offsets import declare_shared_memory_first
from .structured_layouts import _substitute, declared_layout
from .type_aliases import TypeAliasUnsupportedError, resolve_type_aliases
from .unreached_views import drop_unreached_views
from .workgroup_pointer_outputs import pass_workgroup_arrays, record_shared_arrays

__all__ = [
    "TARGETS",
    "WORD_VIEWS",
    "has_struct_pointers",
    "index_struct_pointers",
    "indexed_struct_program",
    "lower_memory_pointers",
]

TARGETS = frozenset({"rust", "slang", "wgsl"})
_PASSES_BUFFERS = frozenset({"slang"})
# WGSL declares a pointer that is only dereferenced as ``let p = &place;``.
_NATIVE_POINTERS = frozenset({"wgsl"})
# The targets that write their pointers themselves and get this form for programs with reinterpreted ones: always, or
# when the program asks for it or has one that the generator would read at other bytes (:func:`_misread`).
_GLSL_TARGETS = frozenset({"opengl", "glsl", "gles", "essl", "webgl"})
_ON_REQUEST = frozenset({"directx"}) | _GLSL_TARGETS
_SPIRV_TARGETS = frozenset({"vulkan", "spirv"})
# Their generators keep a pointer into a local array as an index beside the name of the array.
_ONE_OBJECT_NAMES = _SPIRV_TARGETS | {"directx"}
_OWN_REFUSALS = frozenset({"mojo", "opencl"})
_VIEWS_ONLY = _SPIRV_TARGETS | _OWN_REFUSALS | _ON_REQUEST
_VIEW_TARGETS = frozenset({"rust", "slang", "wgsl"}) | _VIEWS_ONLY
# The targets that declare unions themselves.
_OWN_UNIONS = frozenset({"metal", "opencl"})
_LANGUAGES = {"directx": "HLSL", "vulkan": "SPIR-V", "spirv": "SPIR-V"}
# The program annotation that asks for it. The pass sets it to ``False`` on a program that could have asked.
WORD_VIEWS = "word_views"
# A Slang pointer has no address space, so the generators that write other pointers cannot tell what one points into.
_INDEXED_FROM_SLANG = _GLSL_TARGETS | {"directx", "hlsl", "metal"}
# How many copies of functions a program may need: each entry point calls its helpers with its own buffers.
_MAX_INSTANCES = 512
_MAX_INSTANCES_PER_FUNCTION = 8
_MAX_INSTANCES_PER_ENTRY = 64
_BUFFER_SPACES = frozenset({"device", "constant", "storage", "global"})
_WORKGROUP_SPACES = frozenset({"threadgroup", "workgroup", "groupshared"})


_ZERO = (("+", A.LiteralNode(0, A.PrimitiveType("int"))),)


class _Unlowerable(Exception):
    """A pointer of the program has no form as memory and indices."""


class _Unsettled(_Unlowerable):
    """A pointer expression reads a pointer variable whose memory is not known yet."""


class _NeedsLocal(Exception):
    """A function points its pointer parameter ``name`` into another memory, which a local pointer can do."""

    def __init__(self, function, name):
        super().__init__(name)
        self.function, self.name = function, name


# What an attempt can find that the next one has to do differently.
# Keep the request, but detach its traceback when collecting it. Otherwise
# the failed writer and its partially rewritten functions stay alive with it.
_NEEDS = (_NeedsView, _OneOfSeveral, _NeedsLocal, _WordsNeeded, _NeedsGlobal)


class _Needs(Exception):
    """What several functions need, each found without the others."""

    def __init__(self, needs):
        super().__init__(len(needs))
        self.needs = needs


class Binding(NamedTuple):
    """What a call passes for a memory parameter.

    ``global`` memory is named by the helper, which takes the indices of the path ``shape`` from ``root``. ``inout``
    is one local object, ``array`` a local array and an index into it, ``buffer`` a storage buffer and an index, and
    ``view`` a whole storage buffer. ``null`` passes nothing.
    ``shared`` is a pointer into a local variable that another pointer argument points into too: the parameter
    ``root`` holds the variable, and each of them passes its indices. A pointer into a ``constant`` argument that is
    no buffer takes the object, or its array, by value, and so does a ``fixed`` one into a local constant.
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
    fixed: bool = False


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
        return {
            name
            for place in self.places.values()
            if place.space == "global"
            for name in _members(place)
            if name is not None
        }

    def is_fixed(self, place):
        """Whether ``place`` is a part of a local constant, also of one that a caller passed."""
        binding = self.bindings.get(place.root)
        if binding is not None:
            return binding.fixed
        return self.info.constants.get(place.root, False)


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)


def _entry_ids(program):
    """Index a single pass. A rewrite can replace the next pass's entry points."""
    return {id(getattr(stage, "entry_point", None)) for stage in _stages(program)}


def _is_entry(function, entries):
    return (
        id(function) in entries
        or function_stage_name(function) in STAGE_QUALIFIER_NAMES
    )


class PointerLowering:
    """The function instances of one program, with the memory of every pointer in them."""

    def __init__(
        self,
        program,
        target,
        pass_buffers,
        viewed=(),
        words=(),
        views=("metal", False),
        blocks=(),
        several=None,
        read=None,
        float_words=False,
    ):
        self.program, self.target = program, target
        self.viewed = (
            viewed  # The keys of the memories that views reach, by :meth:`_memory_key`.
        )
        self.as_words = words  # The names of the ones declared as ``uint``.
        self.views = ViewWords(program, *views, blocks, target not in _OWN_UNIONS)
        self.float_words = float_words
        self.pass_buffers = pass_buffers
        self.several = several or {}  # Pointer variable -> the memories it points into.
        self.groups = {}  # The name of several memories -> their names.
        self.numbers = {}  # Memory -> the number that tells it from the others.
        self.types = TypeTable(program)
        self.globals = self._module_storage()
        structured = target not in _PASSES_BUFFERS or bool(viewed)
        native = target in _NATIVE_POINTERS and not viewed
        # ``read`` keeps what earlier attempts found in the functions, which a new attempt does not change.
        read = {} if read is None else read
        self.functions = []
        entries = _entry_ids(program)
        for function in program_function_nodes(program):
            if not isinstance(getattr(function, "body", None), A.BlockNode):
                continue
            key = id(function), structured, native
            if key not in read:
                entry = _is_entry(function, entries)
                read[key] = FunctionMemory(function, entry, structured, native)
            self.functions.append(read[key])
        self.by_name = {}
        for info in self.functions:
            self.by_name.setdefault(info.function.name, []).append(info)
        self.instances, self._by_key, self._region = [], {}, {}
        self._instantiated = set()
        self._entry_count = sum(info.entry for info in self.functions)
        self.most_instances = max(
            _MAX_INSTANCES,
            _MAX_INSTANCES_PER_FUNCTION * len(self.functions),
            _MAX_INSTANCES_PER_ENTRY * self._entry_count,
        )
        self.index_definitions = {}  # Slot -> the terms each definition gives it.
        self.moved = set()  # Slots a step changes.
        self.null_choice = (
            False  # Whether a pointer that may be null is written as if it never were.
        )
        self.wide = (
            {}
        )  # Buffer -> the kind of its 64-bit atomics, where that is not the declared one.
        self.in_words = (
            set()
        )  # The buffers that some access reads or writes as words of 32 bits.

    def _module_storage(self):
        declarations = list(getattr(self.program, "global_variables", None) or [])
        for stage in _stages(self.program):
            declarations.extend(getattr(stage, "local_variables", None) or [])
        storage = {
            block.members[0].name: block.members[0].member_type
            for block in getattr(self.program, "cbuffers", None) or []
            if block.members and block.members[0].name in self.views.blocks
        }
        for block in getattr(self.program, "cbuffers", None) or []:
            for member in block.members or []:
                if isinstance(member.member_type, A.ArrayType):
                    storage.setdefault(member.name, member.member_type)
        for declaration in declarations:
            buffer = storage_buffer(declaration, "var_type")
            declared = buffer or getattr(declaration, "var_type", None)
            if getattr(declared, "name", None) == "ConstantBuffer":
                declared = declared.generic_args[0]  # An argument that became global.
            known = storage.setdefault(declaration.name, declared)
            if known is not declared and not self.types.same(known, declared):
                storage[declaration.name] = None
        return {name: value for name, value in storage.items() if value is not None}

    # The instances ------------------------------------------------------------------------------------------------

    def build(self):
        for info in self.functions:
            if not info.kinds:
                self.instance(info, {}, {})
        # Settling an instance appends the ones it calls. One that needs another attempt does not stop the others,
        # so a program with many kernels takes as many attempts as its slowest one.
        needs, refused = [], None
        for instance in self.instances:
            try:
                self.settle(instance)
            except _NEEDS as needed:
                needs.append(needed.with_traceback(None))
            except (_Unlowerable, _PointerFormError, _ViewError) as refusal:
                refused = refused or refusal
        if needs:
            raise _Needs(needs)
        if refused:
            raise refused
        for info in self.functions:
            if id(info) in self._instantiated:
                continue
            if not {"pointer", "handle"} & set(info.kinds.values()):
                self.settle(self.instance(info, {}, {}))
            elif not self._entry_count:
                # Nothing says what a library function's pointers point into.
                raise _Unlowerable(info.function.name)
        self._find_zero_slots()
        if (
            self.viewed
            and not self.pass_buffers
            and not self.float_words
            and not self.several
        ):
            self._entry_promotions()

    def _entry_promotions(self):
        """Find buffers that entries still need to promote, before rewriting the rest of the module."""
        candidates = []
        for instance in self.instances:
            info = instance.info
            if not info.entry:
                continue
            owned = [
                name for name, (space, _) in info.storage.items() if space == "entry"
            ]
            if not owned:
                continue
            # An entry can name its own memory through a view, or through a conditional
            # pointer even without a view. The latter needs the ordinary write.
            if any((id(info.function), name) in self.viewed for name in owned):
                candidates.append(instance)
            elif any(isinstance(node, A.TernaryOpNode) for node in info.nodes):
                return
        if not candidates or len(candidates) == len(self.instances):
            return
        # Use the writer itself to see which operation the entry reaches first. A view
        # might never be used, or another operation might require a different retry.
        # Its temporary helpers, word choices and memory numbers must not escape.
        probe = copy.copy(self)
        probe.views = ViewWords(
            self.program,
            self.views.rules,
            self.views.packed,
            self.views.blocks,
            self.views.shapes.union_words,
        )
        probe.views.names = self.module_names | set(self.by_name) | set(self.globals)
        probe.in_words, probe.wide = set(), {}
        probe.numbers, probe.groups = self.numbers.copy(), self.groups.copy()
        needs = []
        for instance in candidates:
            try:
                InstanceWriter(probe, instance, probe.views.names).function()
            except _NeedsGlobal as needed:
                needs.append(needed.with_traceback(None))
            except (_Unlowerable, _PointerFormError, _ViewError, *_NEEDS):
                return
            else:
                return
        # All the candidate entries require promotion. Keep their original order.
        raise _Needs(needs)

    def instance(self, info, bindings, types):
        key = (id(info), tuple(sorted(bindings.items(), key=lambda item: item[0])))
        found = self._by_key.get(key)
        if found is None:
            if len(self.instances) >= self.most_instances:
                raise _Unlowerable(info.function.name)
            found = Instance(len(self.instances), info, bindings, types)
            self._by_key[key] = found
            self.instances.append(found)
            # Settling a fallback instance can discover more callees. Record
            # the function as soon as any binding for it is instantiated.
            self._instantiated.add(id(info))
        return found

    def settle(self, instance):
        """Find the memory of ``instance``'s pointers, then bind the memory parameters of the calls it makes."""
        info = instance.info
        for name, binding in instance.bindings.items():
            instance.places[name] = self._parameter_place(instance, name, binding)
        self._settle_locals(instance)
        for name in info.stepped:
            place = instance.places.get(name)
            if place is not None and place.space != NULL:
                if not place.path or place.path[-1][0] != INDEX:
                    raise _Unlowerable(name)
                self.moved.add(place.path[-1][1][0][1])
        for call in info.calls:
            self._bind_call(instance, call)

    def _parameter_place(self, instance, name, binding):
        value_type = instance.types[name]
        own = "constant" if binding.constant else "local"
        if binding.kind == "inout":
            return Place(name, own, (), value_type, True)
        if binding.kind == "view":
            return Place(name, "entry", (), value_type)
        if binding.kind == NULL:
            return null_place(value_type)
        if binding.kind in ("global", "shared"):
            space = "global" if binding.kind == "global" else "local"
            if binding.kind == "shared":
                value_type = instance.info.pointers[name]
            members = self.groups.get(binding.root, ()) if space == "global" else ()
            place = Place(binding.root, space, binding.shape, value_type, True, members)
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
                        place = self.defined(instance, name, value)
                    except _Unsettled:
                        continue
                    self._define(instance, name, place)
                    places[id(value)] = place
                    changed = True
            if not changed:
                changed = self._settle_null(
                    instance, definitions
                ) or self._settle_branch(instance, definitions)
        for name, values in definitions.items():
            for value in values:
                if id(value) not in places:
                    raise _Unlowerable(name)
                if places[id(value)].members != instance.places[name].members:
                    raise _Unlowerable(name)
                self._note_indices(instance.places[name], places[id(value)])
        for name in info.pointers:
            if name not in instance.places:
                if name in info.identifiers:
                    raise _Unlowerable(name)
                instance.dropped.add(name)

    def _settle_null(self, instance, definitions):
        """Point a pointer that is only given null pointers nowhere; whether there was one."""
        for name, values in definitions.items():
            if name not in instance.places and all(
                self._given_null(instance, value) for value in values
            ):
                instance.places[name] = null_place(instance.info.pointers[name])
                return True
        return False

    def _settle_branch(self, instance, definitions):
        """Point a pointer that waits for itself, ``p = p ? p + 1 : nodes``, where the other branch points; whether
        there was one."""
        for name, values in definitions.items():
            if name in instance.places:
                continue
            for value in values:
                if not isinstance(value, A.TernaryOpNode):
                    continue
                for branch in (value.true_expr, value.false_expr):
                    try:
                        place = self.defined(instance, name, branch)
                    except _Unsettled:
                        continue
                    self._define(instance, name, place)
                    return True
        return False

    def _pointer_value(self, instance, value):
        """The place the initializer points at, and whether it is known to be null."""
        if is_null_pointer(value):
            return None, True
        place = self.pointer(instance, value)
        return place, place is not None and place.space == NULL

    def _given_null(self, instance, value):
        """Whether the pointer value is known to be null while settling the other pointers."""
        try:
            _, null = self._pointer_value(instance, value)
        except _Unsettled:
            return False
        return null

    def _define(self, instance, name, place):
        if place is None or not self.types.same(
            place.type, instance.info.pointers[name]
        ):
            raise _Unlowerable(name)
        known = instance.places.get(name)
        if known is None:
            instance.places[name] = self._with_slots(instance, name, place)
        elif not known.same_memory(place):
            if name in instance.bindings:
                if name in instance.info.references:
                    raise _Unlowerable(name)
                raise _NeedsLocal(instance.info.function, name)
            self._point_at_several(instance, name, (known, place))

    def _point_at_several(self, instance, name, places, null=False):
        """Start over with the pointer ``name`` pointing into any memory of ``places``, or nowhere with ``null``."""
        for place in places:
            if place.space == "entry":
                # Kernels may name their buffers alike; a memory has a name of its own once it is a global.
                raise _NeedsGlobal(instance.info, place.root)
        members = [member for place in places for member in _members(place)]
        if null:
            members.append(None)
        key = (id(instance.info.function), name)
        known = self.several.get(key, ())
        if self.target not in _VIEW_TARGETS or set(members) <= set(known):
            raise _Unlowerable(name)
        raise _OneOfSeveral(instance.info.function, name, {*known, *members})

    def defined(self, instance, name, value):
        """The place the value ``value`` of the pointer variable ``name`` points at."""
        known = instance.places.get(name)
        place, null = self._pointer_value(instance, value)
        if null:
            if known is None:
                raise _Unsettled(name)
            if known.space == NULL:
                return known
            if None not in known.members:
                self._point_at_several(instance, name, (known,), null=True)
            return self._null(known)
        info = instance.info
        place = self._untyped(instance, info.pointers[name], place)
        if place is not None and (
            name in info.stepped or place.viewed and self.moves(info, name)
        ):
            place = self.movable(instance, place)
        members = self.several.get((id(info.function), name))
        if members is None or place is None:
            return place
        shared = self._one_of(instance, place, members)
        # The variable's first value, or the pointer that this one takes, can have set fewer of them.
        if not set(_members(place)) <= set(members):
            raise _OneOfSeveral(info.function, name, {*members, *_members(place)})
        return shared

    def _null(self, place):
        """The null pointer among the pointers to ``place``'s memories."""
        return place.with_indices([_ZERO for _ in place.indices])

    def _one_of(self, instance, place, members):
        """``place`` as a pointer that may point into any of ``members``."""
        if place.space in ("local", "constant") or place.type is None:
            raise _Unlowerable("a pointer into a local variable or another memory")
        if place.space == "entry":
            raise _NeedsGlobal(instance.info, place.root)
        if not place.viewed:
            raise self._needs_view(instance, place)
        if len(place.path) != 3:
            place = self._view_from(place, place.type)
        members = tuple(sorted(members, key=lambda name: (name is None, name)))
        root = "_or_".join(name or "null" for name in members)
        self.groups[root] = members
        which = place.which
        if not place.members:
            which = (("+", self.number(place.root)),)
        return replace(place, root=root, members=members, which=which, derived=True)

    def with_equal_members(self, instance, first, second):
        """The pointers ``first`` and ``second`` that are compared; one into a memory that the other may point into, as
        a pointer that may point into the same memories."""
        sides = [first, second]
        for index, other in ((0, second), (1, first)):
            side = sides[index]
            if (
                other.members
                and side.root != other.root
                and set(_members(side)) <= set(other.members)
            ):
                sides[index] = self._one_of(instance, side, other.members)
        return sides

    def number(self, root):
        """The literal that stands for the memory ``root``."""
        value = self.numbers.setdefault(root, len(self.numbers) + 1)
        return A.LiteralNode(value, A.PrimitiveType("int"))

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
        if isinstance(term, Choice):
            sides = (*term.when_true, *term.when_false)
            return is_pure(term.condition) and all(self.is_zero(t) for _, t in sides)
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
        given = {}
        for index, kind in callee.kinds.items():
            place = self._argument_place(instance, kind, call.arguments[index])
            if kind == "pointer":
                pointee = callee.pointers[callee.parameters[index].name]
                place = self._untyped(instance, pointee, place)
            given[index] = place
        bindings, types, places, holders = {}, {}, {}, {}
        for index, place in given.items():
            name, kind = callee.parameters[index].name, callee.kinds[index]
            if kind == "pointer" and place is not None and place.space == "local":
                roots = [
                    other.root
                    for i, other in given.items()
                    if other is not None and callee.kinds[i] == "pointer"
                ]
                if place.viewed or roots.count(place.root) > 1:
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

    def _untyped(self, instance, pointee, place):
        """C and C++ convert data pointers to ``void*`` in assignments as well as calls."""
        if place is None or getattr(pointee, "name", None) != "void":
            return place
        return self._converted_to(instance, place, pointee)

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
                or any(self._changed_by(call, name) for call in info.calls)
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
                if is_null_pointer(argument):
                    return null_place(None)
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
        if place.space == NULL:
            if kind != "pointer":
                raise _Unlowerable(name)
            return Binding(NULL), callee.pointers[name], place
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
            array = self._local_array(instance, place)
            if array is not None:
                kind, declared = "array", array
            elif place.path and place.path[-1][0] == INDEX:
                raise _Unlowerable(name)
        key = self.types.key(declared)
        binding = Binding(
            kind,
            type_key=key,
            constant=place.space == "constant",
            fixed=instance.is_fixed(place),
        )
        return binding, declared, place

    def _bind_shared(self, instance, callee, name, place, holders):
        """Bind a pointer that views a local variable as another type, or one of several into it.

        The first passes the variable, each its indices.
        """
        value_type = self._typed(instance, place.root, ())
        if (
            value_type is None
            or not self.types.same(place.type, callee.pointers[name])
            or isinstance(value_type, A.ArrayType)
            and not self.has_constant_size(value_type)
        ):
            raise _Unlowerable(name)
        if place.viewed and word_kind(value_type) is None:
            value_type = local_words(self, name, value_type)
        holder = holders.setdefault(place.root, name)
        binding = Binding("shared", holder, place.shape, self.types.key(value_type))
        binding = binding._replace(fixed=instance.is_fixed(place))
        declared = value_type if holder == name else callee.pointers[name]
        return binding, declared, place

    def _local_array(self, instance, place):
        """The fixed-size array or the vector that the local pointer ``place`` moves over, or ``None``."""
        if not place.path or place.path[-1][0] != INDEX:
            return None
        holder = self._typed(instance, place.root, place.path[:-1])
        if isinstance(holder, A.VectorType):
            return holder
        if not isinstance(holder, A.ArrayType) or not self.has_constant_size(holder):
            return None
        return holder

    @cached_property
    def module_names(self):
        """The names visible throughout this attempt, extended when buffers become global."""
        return _global_names(self.program)

    def has_constant_size(self, value_type):
        """Whether every function can spell the size of the array type ``value_type``."""
        return self._constant_bound(value_type.size)

    def _constant_bound(self, size):
        # A recursive local function here retains the entire lowering attempt
        # through its own closure until the next cyclic collection.
        if isinstance(size, A.BinaryOpNode):
            return self._constant_bound(size.left) and self._constant_bound(size.right)
        if isinstance(size, A.TernaryOpNode):
            return (
                self._constant_bound(size.condition)
                and self._constant_bound(size.true_expr)
                and self._constant_bound(size.false_expr)
            )
        if isinstance(size, A.IdentifierNode):
            return (
                size.name in self.module_names
                or size.name in self.program.annotations.get(EXTENT_MACROS, ())
            )
        converted, _ = integer_conversion(size)
        if converted is not None:
            return self._constant_bound(converted)
        return literal_int(size) is not None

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
            self._moves_at(info, node) for node in info.identifiers.get(name, ())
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
                if self._only_element(instance, node, pointer):
                    return pointer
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

    @staticmethod
    def _only_element(instance, node, pointer):
        """Whether ``p[i]`` is the one object ``p`` points at. C reads no other through it, whatever ``i`` is.

        A constant index past the object is refused.
        """
        if isinstance(node.index_expr, A.LiteralNode):
            return False
        if pointer.path and pointer.path[-1][0] == INDEX:
            return False
        parent = instance.info.parents.get(id(node))
        addressed = isinstance(parent, A.UnaryOpNode) and parent.operator == "&"
        return not addressed and is_pure(node.index_expr)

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
        """The kind of the words the viewed memory ``root`` is declared with, or the shape of its own elements."""
        if root in self.as_words:
            return "u"
        return word_kind(memory) or own_elements(self.views, memory) or "u"

    @staticmethod
    def _memory_key(instance, place):
        owner = None if place.space == "global" else id(instance.info.function)
        return owner, place.root

    def _needs_view(self, instance, place):
        """What an attempt has to change for ``place`` to be a view of its memory."""
        binding = instance.bindings.get(place.root)
        if binding is not None and binding.kind == "buffer":
            # A buffer that a call passes is typed. A view reads the module's buffer instead.
            return _NeedsGlobal(instance.info, place.root)
        return _NeedsView(self._memory_key(instance, place))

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
        return self._converted_to(instance, place, pointee)

    def _converted_to(self, instance, place, pointee):
        """``place`` as what a pointer to ``pointee`` points at."""
        if place.space == NULL:
            return null_place(pointee)
        if place.type is not None and self.types.same(place.type, pointee):
            return place
        component = self._first_component(place, pointee)
        if component is not None:
            return component
        if self.target not in _VIEW_TARGETS or place.space not in (
            "global",
            "entry",
            "local",
        ):
            raise _Unlowerable("a reinterpreted pointer")
        if not place.viewed:
            if place.derived and place.space == "local":
                raise _Unlowerable("a view of an inout parameter")
            raise self._needs_view(instance, place)
        return self._view_from(place, pointee)

    def _first_component(self, place, pointee):
        """The first component of the local vector ``place``, if ``pointee`` is the type of its components.

        ``(thread float*)&vector`` steps over the components, as over the elements of an array. In an array of vectors
        or in a structure it could step on to what follows, which takes a view of the bytes. OpenCL C and Mojo keep the
        address (:mod:`.component_addresses`).
        """
        if (
            self.target in _OWN_REFUSALS
            or place.space != "local"
            or place.viewed
            or place.path
            or not isinstance(place.type, A.VectorType)
        ):
            return None
        component = self.types.element(place.type)
        if component is None or not self.types.same(component, pointee):
            return None
        return place.extended(INDEX, (), component)

    def movable(self, instance, place):
        """``place`` as an element of the memory around it, so that a pointer to it can move.

        ``&block->scale`` is a pointer to one member. A program that steps it from block to block needs its bytes.
        """
        if (
            not place.path
            or place.path[-1][0] in (INDEX, SWIZZLE)
            or place.type is None
            or self.target not in _VIEW_TARGETS
            or place.space not in ("global", "entry", "local")
        ):
            return place
        if not place.viewed:
            raise self._needs_view(instance, place)
        return self._view_from(place, place.type)

    def byte_terms(self, instance, place):
        """The terms whose sum is the byte of its memory that the pointer ``place`` points at."""
        if place.space != NULL and not place.viewed:
            if self.target not in _VIEW_TARGETS or (
                place.space == "local" and place.derived
            ):
                raise _Unlowerable("an address")
            raise self._needs_view(instance, place)
        if place.space != NULL:
            place = self._view_from(place, place.type)
        return byte_terms(place)

    def _view_from(self, place, pointee):
        """The pointer to ``pointee`` that starts at the viewed ``place``."""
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
        return self.movable(instance, pointer).advanced(((sign, step),))

    def _choice(self, instance, node):
        values = (node.true_expr, node.false_expr)
        sides = [
            None if is_null_pointer(e) else self.pointer(instance, e) for e in values
        ]
        null = [
            is_null_pointer(e) or (side is not None and side.space == NULL)
            for e, side in zip(values, sides)
        ]
        if all(null):
            return next((side for side in sides if side is not None), None)
        if any(null) and any(sides) and self.target in _VIEW_TARGETS:
            index = null.index(False)
            if sides[index].space in ("local", "constant"):
                # Reading through the null pointer is undefined, so only a test of the pointer tells the two apart.
                self.null_choice = True
                return sides[index]
            given = self._one_of(
                instance, sides[index], {*_members(sides[index]), None}
            )
            sides[index], sides[1 - index] = given, self._null(given)
        if None in sides:
            return None
        first, second = sides
        if not first.same_memory(second):
            if self.target not in _VIEW_TARGETS:
                raise _Unlowerable("a conditional pointer into two memories")
            members = {*_members(first), *_members(second)}
            first, second = (self._one_of(instance, s, members) for s in sides)
            if not first.same_memory(second):
                raise _Unlowerable("a conditional pointer into two memories")
        return first.with_indices(
            [
                (("+", Choice(node.condition, mine, theirs)),)
                for mine, theirs in zip(first.indices, second.indices)
            ]
        )


def _members(place):
    """The names of the memories ``place`` may be in, ``None`` for the null pointer."""
    return place.members or (place.root,)


def _may_be_null(node):
    """Whether ``node`` is a null pointer or a conditional that picks one."""
    if isinstance(node, A.TernaryOpNode):
        return _may_be_null(node.true_expr) or _may_be_null(node.false_expr)
    return is_null_pointer(node)


def _passes_null_pointers(program):
    """Whether a call of a program's function gives a null pointer to one of its pointers."""
    pointers = {}  # Function name -> the positions of its pointer parameters.
    for function in program_function_nodes(program):
        pointers.setdefault(function.name, set()).update(
            index
            for index, parameter in enumerate(function.parameters or [])
            if isinstance(parameter.param_type, A.PointerType)
        )
    return any(
        index in pointers.get(call_name(node), ()) and _may_be_null(argument)
        for node in program.walk()
        if isinstance(node, A.FunctionCallNode)
        for index, argument in enumerate(node.arguments or [])
    )


def _reads_a_sum(node):
    """Whether ``node`` is ``*(p + n)``."""
    return (
        isinstance(node, A.UnaryOpNode)
        and node.operator == "*"
        and isinstance(node.operand, A.BinaryOpNode)
    )


def _shared_memories(program):
    """The names of the buffers and arrays that ``program`` declares."""
    return {
        variable.name
        for variable in program.global_variables or []
        if storage_buffer(variable, "var_type")
        or isinstance(variable.var_type, A.ArrayType)
    }


def _memory_parameters(function):
    return {
        parameter.name
        for parameter in function.parameters or []
        if memory_parameter_kind(parameter, True)
    }


def _keeps_a_choice(program):
    """Whether a variable holds a pointer to one of several buffers, which the HLSL and GLSL generators refuse."""
    shared = _shared_memories(program)
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for node in function_body_nodes(function):
            if (
                isinstance(node, A.VariableNode)
                and isinstance(node.initial_value, A.TernaryOpNode)
                and _space(node.var_type) in _BUFFER_SPACES
            ):
                memories = shared | _memory_parameters(function)
                if len(memories & _pointed_names(node.initial_value)) > 1:
                    return True
    return False


def _uses_a_choice(program, target):
    """Whether ``program`` uses one of several pointers to buffers or tables where it chooses it.

    ``(i > 0 ? a : b)[n]`` reads or writes an element of one, and ``sum(i > 0 ? a : b, 4)`` passes one to a function.
    HLSL output itself writes ``(i > 0 ? a : a + 1)[n]``, whose pointers are into one buffer.
    """
    fewest = 2 if target == "directx" else 1
    shared = _shared_memories(program)
    pointed = {}
    for function in program_function_nodes(program):
        pointed.setdefault(function.name, set()).update(
            index
            for index, parameter in enumerate(function.parameters or [])
            if memory_parameter_kind(parameter, True)
        )
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        memories = None
        for node in function_body_nodes(function):
            for chosen in _chosen_pointers(node, pointed):
                if memories is None:
                    memories = shared | _memory_parameters(function)
                if len(memories & _pointed_names(chosen)) >= fewest:
                    return True
    return False


def _chosen_pointers(node, pointed):
    """The conditional expressions that ``node`` indexes, dereferences or passes for a pointer.

    ``pointed`` has the positions of the pointer parameters of each function.
    """
    if isinstance(node, A.ArrayAccessNode):
        used = [node.array_expr]
    elif isinstance(node, A.UnaryOpNode) and node.operator == "*":
        used = [node.operand]
    elif isinstance(node, A.FunctionCallNode):
        positions = pointed.get(call_name(node), ())
        used = [
            argument
            for index, argument in enumerate(node.arguments or [])
            if index in positions
        ]
    else:
        return []
    return [value for value in used if isinstance(value, A.TernaryOpNode)]


def _pointed_names(node):
    """The variables that the pointer ``node``, a choice or a sum, can point into."""
    if isinstance(node, A.TernaryOpNode):
        return _pointed_names(node.true_expr) | _pointed_names(node.false_expr)
    if isinstance(node, A.BinaryOpNode):
        return _pointed_names(node.left) | _pointed_names(node.right)
    return {node.name} if isinstance(node, A.IdentifierNode) else set()


def _mentions_pointers(program, structured_parameters):
    entries = _entry_ids(program)
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        if not _is_entry(function, entries) and any(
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


def _copies_shared_references(program, target, atomically=False):
    """Whether ``target`` would copy the buffer or workgroup memory that a helper takes by reference and changes.

    HLSL and GLSL copy an ``inout`` argument in and out, which also writes back the parts of the object that the
    helper leaves alone, over what other invocations wrote to them in the meantime, and an atomic function takes no
    copy. The GLSL generator names the memory where the helper only reads it. HLSL's copies it back all the same, and
    a barrier in the helper does not reach it. With ``atomically``, only what an atomic function changes counts.
    """
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        references = {
            parameter.name
            for parameter in function.parameters or []
            if memory_parameter_kind(parameter, False) == "reference"
        }
        if references and (
            changes_atomically(function, references)
            or not atomically
            and writes_to(function, references)
        ):
            return True
        if (
            not atomically
            and target == "directx"
            and any(
                parameter.name in references
                and {str(q).lower() for q in parameter.qualifiers or []}
                & _WORKGROUP_SPACES
                for parameter in function.parameters
            )
        ):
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


def _given_members(lowering):
    """The ids of the parameters to which every call passes a member of a structure."""
    given = {}
    for info in lowering.functions:
        for call in info.calls:
            for callee in lowering.by_name.get(call_name(call), []):
                for parameter, argument in zip(callee.parameters, call.arguments):
                    given.setdefault(id(parameter), []).append(argument)
    return {
        parameter
        for parameter, arguments in given.items()
        if all(isinstance(argument, A.MemberAccessNode) for argument in arguments)
    }


def _lost_reference(program, target):
    """A pointer parameter whose changes the generator of ``target`` doesn't bring to its caller's pointer, or ``None``.

    The HLSL and GLSL generators pass the index of a pointer into a buffer as an ``inout`` parameter, but no other
    pointer, and an ``inout`` parameter is a copy, which another one of the same pointer doesn't see. They also take
    an index of another buffer for one of the same buffer. SPIR-V output has no form for a changed pointer into other
    memory than a buffer. A member of a structure of pointers is not such a pointer: HLSL and GLSL output rewrites the
    functions that take one (:mod:`..codegen.resource_aggregates`).
    """
    if not _by_reference(program):
        return None
    lowering = PointerLowering(program, target, False)
    members = _given_members(lowering) if target in _ON_REQUEST else ()
    for info in lowering.functions:
        for parameter in info.parameters:
            if id(parameter) in members:
                continue
            if parameter.name in info.references and (
                parameter.name in info.definitions
                if target in _ON_REQUEST
                else (
                    target != "mojo" or isinstance(parameter.param_type, A.PointerType)
                )
                and _space(parameter.param_type) not in _BUFFER_SPACES
                and lowering.changes(info, parameter.name)
            ):
                return parameter
    for info in lowering.functions:
        for call in info.calls:
            for callee in lowering.by_name.get(call_name(call), []):
                given = {}
                for parameter, argument in zip(callee.parameters, call.arguments):
                    if (
                        parameter.name in callee.references
                        and id(parameter) not in members
                    ):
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
    names = lowering.module_names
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
    needs = []  # As in ``build``: what one instance needs does not stop the others.
    for function, instances in grouped.items():
        written[function] = []
        for instance in instances:
            try:
                writer = InstanceWriter(lowering, instance, taken)
                written[function].append(writer.function())
            except _NEEDS as needed:
                needs.append(needed.with_traceback(None))
    if needs:
        raise _Needs(needs)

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


def declare_entry_resources(program, function, resources):
    """Take the parameters ``resources`` from the entry point ``function``; returns the variables they become."""
    declarations = []
    compute = resources and _is_compute_entry(program, function)
    for parameter in resources:
        declaration = _global_resource(parameter)
        keep_argument_condition(parameter, declaration)
        if compute:
            declaration.add_annotation(ENTRY_ARGUMENT_ANNOTATION, function.name)
        else:
            declaration.add_annotation(GRAPHICS_ARGUMENT_ANNOTATION, True)
            declaration.add_annotation(GRAPHICS_ENTRIES_ANNOTATION, (function.name,))
        declarations.append(declaration)
    function.parameters = [p for p in function.parameters if p not in resources]
    return declarations


def declare_on_module(program, function, declarations, taken):
    """Declare ``declarations`` of ``function`` on the module, under names that are not ``taken``."""
    renames = {}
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


def _is_group_static(needed):
    """Whether a helper function declares ``needed`` in workgroup memory: one object for every call in a group."""
    info = needed.info
    return needed.name in info.workgroup_locals and not getattr(
        info.function, "generic_params", None
    )


def _declare_globally(lowering, info, name):
    """Declare the buffer of the entry point ``info`` or its workgroup variable ``name`` as a module global.

    A helper function's workgroup variable is one too.
    """
    program, function = lowering.program, info.function
    taken = lowering.module_names | set(lowering.globals)
    declarations = []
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
            resources = [
                p for p in function.parameters if p in resources or _is_resource(p)
            ]
        declarations = declare_entry_resources(program, function, resources)
    declare_on_module(program, function, declarations, taken)
    lowering.module_names.update(declaration.name for declaration in declarations)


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
    """Declare local references to reinterpreted memory (``S& s = *(S*)p``) as pointers to it.

    Return the functions that take an address, including addresses this rewrite introduces.
    Indexing pointer parameters can change the operand of ``&`` but cannot add the operator.
    """
    addressed = []
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        declared = {}
        takes_address = False
        for node in function_body_nodes(function):
            if isinstance(node, A.VariableNode):
                declared.setdefault(node.name, []).append(node)
            elif (
                not takes_address
                and isinstance(node, A.UnaryOpNode)
                and node.operator == "&"
            ):
                takes_address = True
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
                takes_address = True
        if takes_address:
            addressed.append(function)
    return addressed


def _opened_unions(program):
    """``[(function, variable, union)]`` of the local unions with members the generators have no storage for.

    Each is used only through its members, so the variable can be the words the members share. A name that another
    variable of the function has too stays as it is.
    """
    unions = {
        struct.name: struct
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode)
        and union_size(struct)
        and all(_fits(m.member_type, union_size(struct)) for m in struct.members)
        and not (
            has_word_storage(struct)
            and all(_is_word_value(m.member_type) for m in struct.members)
        )
        and all(valid_union_lane_layout(struct, m) for m in struct.members)
    }
    if not unions:
        return []
    found = []
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        nodes = list(function_body_nodes(function))
        used = {
            id(node.object_expr)
            for node in nodes
            if isinstance(node, A.MemberAccessNode)
        }
        whole = {
            node.name
            for node in nodes
            if isinstance(node, A.IdentifierNode) and id(node) not in used
        }
        declared = Counter(
            node.name
            for node in (*(function.parameters or []), *nodes)
            if isinstance(node, (A.VariableNode, A.ParameterNode))
        )
        found += [
            (function, node, unions[node.var_type.name])
            for node in nodes
            if isinstance(node, A.VariableNode)
            and getattr(node.var_type, "name", None) in unions
            and node.initial_value is None
            and node.name not in whole
            and declared[node.name] == 1
        ]
    return found


def _fits(value_type, size):
    """Whether a member of numbers has at most ``size`` bytes. The layout of any other member is its source's."""
    count = 1
    while isinstance(value_type, A.ArrayType):
        count *= literal_int(value_type.size) or 0
        value_type = value_type.element_type
    value = type_from_node(value_type)
    return value is None or 0 < value.bits // 8 * value.lanes * count <= size


def _is_word_value(value_type):
    scalar = type_from_node(value_type)
    return scalar is not None and scalar.bits == 32


def _open_unions(program):
    """Declare the local unions of :func:`_opened_unions` as words that views of the unions read and write."""
    for function, variable, union in _opened_unions(program):
        count = A.LiteralNode(-(-union_size(union) // 4), A.PrimitiveType("int"))
        pointer = A.PointerType(variable.var_type, address_space="thread")
        variable.var_type = variable.vtype = A.ArrayType(A.PrimitiveType("uint"), count)
        view = A.PointerReinterpretNode(A.IdentifierNode(variable.name), pointer)
        _substitute(function.body, {variable.name: A.UnaryOpNode("*", view)})


def _declare_words(lowering):
    """Declare the memories whose elements the views read as words as ``uint``, and add the functions they call."""
    program = lowering.program
    owners = [program, *_stages(program)]
    fields = ["global_variables", *["local_variables"] * len(owners[1:])]
    holders = {}
    declared = set()
    # The writer has registered every helper. Parse each once for both its root and its body.
    helpers = lowering.views.functions()
    accessed = lowering.in_words | {root for root, _ in helpers}
    for owner, field in zip(owners, fields):
        for declaration in getattr(owner, field, None) or []:
            holders.setdefault(declaration.name, []).append(owner)
            # Kernels that share group memory hold one declaration of it.
            if (None, declaration.name) not in lowering.viewed or (
                id(declaration) in declared
            ):
                continue
            declared.add(id(declaration))
            if declaration.name in lowering.wide:
                if declaration.name in accessed:
                    raise _ViewError(declaration.name)
                declare_wide(declaration, lowering.wide[declaration.name])
                continue
            memory = lowering.globals[declaration.name]
            if lowering.word_kind(declaration.name, memory) in (
                word_kind(memory),
                own_elements(lowering.views, memory),
            ):
                continue
            element = lowering.types.element(memory)
            value = getattr(declaration, "initial_value", None)
            if element is None and word_kind(memory) is not None and value is None:
                declaration.var_type = A.PrimitiveType("uint")
                continue
            if element is None:
                raise _ViewError(declaration.name)
            shape = lowering.views.shape(element)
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
    for block in getattr(program, "cbuffers", None) or []:
        if block.members and block.members[0].name in lowering.views.blocks:
            declare_block_words(block, lowering.views)
    for root, function in reversed(helpers):
        owner, *others = holders.get(root, [program])
        if owner is program or others:
            program.functions = [function, *(program.functions or [])]
        else:
            owner.local_functions = [function, *(owner.local_functions or [])]


def _move_targets(function, helpers, calls, own=None):
    """Collect calls and declarations in the same traversal as the potential pointer updates."""
    for node in function_body_nodes(function):
        if own is not None and isinstance(node, A.VariableNode):
            own.add(node.name)
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            calls.add(name)
            if helpers:
                for given in helpers.get(name, ()):
                    for index in given:
                        if index < len(node.arguments):
                            yield node.arguments[index]
        elif isinstance(node, A.AssignmentNode) and isinstance(
            node.target, A.IdentifierNode
        ):
            yield node.target
        elif (
            isinstance(node, A.UnaryOpNode)
            and node.operator in ("++", "--")
            and isinstance(node.operand, A.IdentifierNode)
        ):
            yield node.operand


def _captured_moves(function, helpers, calls, candidates, already_moved=()):
    """Buffers moved here, or read here after a possible move in the caller."""
    targets = {
        node
        for node in _move_targets(function, helpers, calls)
        if getattr(node, "name", None) in candidates
    }
    if not targets and not already_moved:
        return set()
    # A local and a real buffer can have the same name in the same function.
    reads = FreeReads(function, candidates).reads
    return {
        name
        for name, uses in reads.items()
        if name in already_moved or not targets.isdisjoint(uses)
    }


def _helper_moves(program, entry, entries, helpers, calls, candidates, shadowed):
    """Find moved buffer positions that reachable helpers need, even under a local shadow."""
    direct = _captured_moves(entry, helpers, calls, shadowed) if shadowed else set()
    functions = program_function_nodes(program)
    by_name = defaultdict(list)
    for f in functions:
        if f is not entry:
            by_name[f.name].append(f)

    moved = set()
    while calls:
        for f in by_name.pop(calls.pop(), ()):
            moved.update(_captured_moves(f, helpers, calls, candidates, direct))
    if moved and any(f is not entry and _is_entry(f, entries) for f in functions):
        return set()  # _pass_moved_captures needs one unambiguous entry.
    return moved


def _moved_buffers(program, function, helpers=None, entries=None):
    """``[(buffer, element type)]`` of the buffers that the entry or its helpers move, as in ``src += offset;``.

    They are its parameters, or the program's buffers that the parameters of a CUDA or OpenCL C kernel became.

    ``helpers`` are the ones that take pointers by reference (:func:`_by_reference`), which move what they are given.
    """
    if entries is None:
        entries = _entry_ids(program)
    if not _is_entry(function, entries) or not getattr(function, "body", None):
        return []
    parameters = {parameter.name for parameter in function.parameters or []}
    own = parameters.copy()
    calls = set()
    moved = {
        getattr(node, "name", None)
        for node in _move_targets(function, helpers, calls, own)
    }
    if not moved and not calls:
        return []
    shared = [*(getattr(program, "global_variables", None) or [])]
    for stage in _stages(program):
        shared.extend(getattr(stage, "local_variables", None) or [])
    captured = set()
    if calls and shared and _is_compute_entry(program, function):
        captures = {
            v.name
            for v in shared
            if v.name not in parameters
            and (v.name not in moved or v.name in own)
            and isinstance(v, A.VariableNode)
            and isinstance(v.var_type, A.PointerType)
            and storage_buffer(v, "var_type", True)
        }
        if captures:
            captured = _helper_moves(
                program,
                function,
                entries,
                helpers,
                calls,
                captures,
                captures & own & moved,
            )
            moved.update(captured)
    if not moved:
        return []
    candidates = [
        *((p, "param_type") for p in function.parameters or []),
        *((v, "var_type") for v in shared if v.name not in own or v.name in captured),
    ]
    found = [
        (buffer, storage_buffer(buffer, field, True))
        for buffer, field in candidates
        if buffer.name in moved
    ]
    return [(buffer, storage.element) for buffer, storage in found if storage]


def _index_buffer_calls(node, names):
    """Write ``buffer_load(name, i)`` and ``buffer_store(name, i, v)`` below ``node`` as subscripts."""
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        _index_buffer_calls(child, names)
        if not (
            isinstance(child, A.FunctionCallNode)
            and call_name(child) in ("buffer_load", "buffer_store")
            and getattr(child.arguments[0], "name", None) in names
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
        names = {
            parameter.name
            for parameter in function.parameters or []
            if isinstance(parameter.param_type, A.PointerType)
        }
        if names:
            _index_buffer_calls(function.body, names)


_HOLDERS = {
    A.MemberAccessNode: "object_expr",
    A.ArrayAccessNode: "array_expr",
    A.SwizzleNode: "vector_expr",
}


def _index_addressed_loads(functions):
    """Write ``&buffer_load(b, i).member`` as ``&b[i].member`` in functions that take addresses."""
    for function in functions:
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


def _pass_moved_captures(program, entry, moved, entries, *, check=False):
    """Give helpers the entry's current pointers to buffers they access by name.

    A moved buffer in the entry becomes a local offset. A helper that still names the
    global would otherwise use offset zero. Pass the pointer before lowering so that
    the ordinary call bindings carry its current offset, including through other helpers.
    """
    buffers = {b.name: element for b, element in moved if isinstance(b, A.VariableNode)}
    if not buffers or not _is_compute_entry(program, entry):
        return False
    functions = list(dict.fromkeys(program_function_nodes(program)))
    if any(f is not entry and _is_entry(f, entries) for f in functions):
        # A shared helper could see different buffer declarations in another entry.
        return False

    reads = {f: FreeReads(f, buffers).reads for f in functions if f is not entry}
    if not any(reads.values()):
        return False
    # Keep the signatures of overloads consistent, even when only one reads a buffer.
    needs = defaultdict(set)
    for f, uses in reads.items():
        needs[f.name].update(uses)
    calls = {}
    callers = defaultdict(set)
    for f in functions:
        calls[f] = [
            node
            for node in function_body_nodes(f)
            if isinstance(node, A.FunctionCallNode)
        ]
        for call in calls[f]:
            callers[call_name(call)].add(f.name)
    pending = [name for name, names in needs.items() if names]
    while pending:
        callee = pending.pop()
        for caller in callers[callee]:
            added = needs[callee] - needs[caller]
            if added:
                needs[caller].update(added)
                pending.append(caller)
    if check or not needs[entry.name]:
        return bool(needs[entry.name])

    fresh = FreshNames(program)
    # A call inside a shadowed scope must still pass the buffer, and renaming
    # its offset later must leave the shadow's reads and writes alone.
    fresh.hide(entry.body, *needs[entry.name])
    for f in functions:
        names = {}
        for buffer in sorted(needs[f.name]):
            if f is entry:
                names[buffer] = buffer
                continue
            name = names[buffer] = fresh.fresh(f"{buffer}_passed")
            pointer = A.PointerType(buffers[buffer], address_space="device")
            # The helper can also move the pointer itself. Ordinary pointer
            # lowering retains an inout index only when the callee changes it.
            f.parameters.append(A.ParameterNode(name, pointer, qualifiers=["inout"]))
            for read in reads[f].get(buffer, ()):
                read.name = name
        if names and f is not entry and f.body is not None:
            _index_buffer_calls(f.body, set(names.values()))
        for call in calls[f]:
            for buffer in sorted(needs.get(call_name(call), ())):
                call.arguments.append(A.IdentifierNode(names[buffer]))
    return True


def _point_moved_buffers(program):
    """Give every buffer parameter that an entry point moves a pointer local, which is moved instead."""
    helpers = _by_reference(program)
    entries = _entry_ids(program)
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        buffers = _moved_buffers(program, function, helpers, entries)
        if not buffers:
            continue
        _pass_moved_captures(program, function, buffers, entries)
        moved = [
            (buffer.name, A.PointerType(element, address_space="device"))
            for buffer, element in buffers
        ]
        # When entries share a spelling, keep the original sequence of
        # rewrites. Only distinct names can be substituted simultaneously.
        distinct = len({name for name, _ in moved}) == len(moved)
        batches = (moved,) if distinct else ((item,) for item in moved)
        for batch in batches:
            names = _move_locals(program, function, batch)
            _index_buffer_calls(function.body, names)


def _move_locals(program, function, parameters):
    """Rename the moved parameters in one walk, leaving the new initializers untouched."""
    taken = _global_names(program) | {
        getattr(node, "name", None) for node in function_body_nodes(function)
    }
    renames, declarations = {}, []
    for parameter, pointer in parameters:
        name = _unique(f"{parameter}_moved", taken)
        renames[parameter] = name
        declarations.append(A.VariableNode(name, pointer, A.IdentifierNode(parameter)))
    _rename_identifiers(function.body, renames)
    # The first parameter used to be prepended first, so it ends up last.
    function.body.statements = [*reversed(declarations), *function.body.statements]
    return set(renames.values())


def _refuse_reference(parameter, target):
    raise PointerReinterpretationError(
        f"{_LANGUAGES.get(target, 'GLSL')} output cannot bring the changes of the pointer '{parameter.name}', which "
        "is passed by reference, back to its caller",
        target_type=getattr(
            getattr(parameter.param_type, "pointee_type", None), "name", ""
        ),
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
    entries = _entry_ids(program)
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for node in function_body_nodes(function):
            if not _is_view(node) or _space(node.target_type) not in spaces:
                continue
            try:
                shape = views.shape(node.target_type.pointee_type)
                lanes = lanes_of(shape) or 1
                if lanes > 1 and views.stride(shape) != 4 * lanes:
                    if not _is_entry(function, entries):
                        return node
                    own = _entry_element(function, node.expression)
                    if own is None or not views.repeats(shape, views.shape(own)):
                        return node
            except _ViewError:
                continue
    return None


def _walks_padded_vectors(program, source):
    """Whether an entry point has a pointer variable into a buffer whose three-component vectors take 16 bytes.

    An HLSL structured buffer holds them in 12. :mod:`.padded_layouts` pads the elements of such a buffer and refuses a
    pointer to them, so the first form of the program would be left after most of the passes ran on it.
    """
    views = ViewWords(program, layout_rules(source))
    entries = _entry_ids(program)
    for function in program_function_nodes(program):
        if not _is_entry(function, entries) or function.body is None:
            continue
        for node in function_body_nodes(function):
            if (
                not isinstance(node, A.VariableNode)
                or _space(node.var_type) not in _BUFFER_SPACES
                or getattr(pointee_type(node, "var_type"), "size", None) != 3
            ):
                continue
            own = _entry_element(function, node.initial_value)
            if not isinstance(own, A.VectorType) or own.size != 3:
                continue
            try:
                if views.stride(views.shape(own)) == 16:
                    return True
            except _ViewError:
                continue
    return False


def _entry_element(function, pointer, known=()):
    """The element type of the buffer parameters of an entry point that ``pointer`` points into, or ``None``.

    A local pointer, or one in a local array, has the type of what the function assigns to it. ``known`` are the local
    pointers on the way here, which add nothing to themselves.
    """
    while isinstance(pointer, A.BinaryOpNode) and pointer.operator in ("+", "-"):
        pointer = pointer.left
    if isinstance(pointer, A.UnaryOpNode) and pointer.operator == "&":
        pointer = pointer.operand
    while isinstance(pointer, A.ArrayAccessNode):
        pointer = pointer.array_expr
    if not isinstance(pointer, A.IdentifierNode):
        return None
    name = pointer.name
    nodes = list(function_body_nodes(function))
    local = [n for n in nodes if isinstance(n, A.VariableNode) and n.name == name]
    given = [p.param_type for p in function.parameters or [] if p.name == name]
    if not local:
        return element_type_node(given[0]) if given else None
    values = [node.initial_value for node in local if node.initial_value is not None]
    values += [
        node.value
        for node in nodes
        if isinstance(node, A.AssignmentNode)
        and node.operator == "="
        and _pointer_root(node.target) == name
    ]
    found = [
        _entry_element(function, value, (*known, name))
        for value in values
        if _pointer_root(value) not in (*known, name)
    ]
    if given or not found or any(str(e) != str(found[0]) for e in found):
        return None
    return found[0]


def _pointer_root(pointer):
    """The name of the variable that ``pointer`` moves on from or is an element of, or ``None``."""
    while isinstance(pointer, (A.BinaryOpNode, A.ArrayAccessNode)):
        moved = isinstance(pointer, A.BinaryOpNode)
        pointer = pointer.left if moved else pointer.array_expr
    return getattr(pointer, "name", None)


def _space(pointer):
    return str(getattr(pointer, "address_space", None) or "").lower()


def _refuse_pointer_arrays(program, target):
    """Refuse a local array of pointers, which Slang output would declare as one of ``T*``."""
    for node in program.walk():
        declared = getattr(node, "var_type", None)
        if is_pointer_array(declared):
            while isinstance(declared, A.ArrayType):
                declared = declared.element_type
            pointee = declared.pointee_type
            raise PointerReinterpretationError(
                f"Slang output cannot write the array of pointers '{node.name}' as indices: its elements point into "
                "more than one memory, or one is moved or passed on",
                target_type=getattr(pointee, "name", str(pointee)),
                target_backend=target,
                reason="untraced-pointer-array",
                source_location=getattr(node, "source_location", None),
            )


class _Attempts:
    """The attempts to lower the program ``work``, each with what the ones before it found missing."""

    def __init__(self, work, target, source, blocks):
        self.work, self.target = work, target
        self.pass_buffers = target in _PASSES_BUFFERS
        self.several = {}
        self.blocks = blocks
        self.viewed, self.words = {(None, name) for name in blocks}, set(blocks)
        self.views = layout_rules(source), packs_vectors(source)
        self.read = {}
        self.float_words = floats_need_words(
            work, target, source, work.annotations.get(WORD_VIEWS)
        )

    def lowering(self):
        return PointerLowering(
            self.work,
            self.target,
            self.pass_buffers,
            self.viewed,
            self.words,
            self.views,
            self.blocks,
            self.several,
            self.read,
            self.float_words,
        )

    def _forget(self, function):
        """Drop what was read of ``function``, whose body changes."""
        for key in [key for key in self.read if key[0] == id(function)]:
            del self.read[key]

    def meet(self, lowering, needs) -> bool:
        """Do what the attempt ``lowering`` found missing; whether another attempt can go further."""
        found = {}
        for needed in needs:
            if isinstance(needed, _NeedsView):
                found["view", needed.key] = needed
            elif isinstance(needed, _OneOfSeveral):
                # Two instances of a function may point one variable into different memories.
                members = self.several.get(needed.key, set())
                self.several[needed.key] = {*members, *needed.members}
            elif isinstance(needed, _NeedsLocal):
                found["local", id(needed.function), needed.name] = needed
            elif isinstance(needed, _WordsNeeded):
                found["words", needed.root] = needed
            elif needed.info.entry:
                # Declaring one resource of an entry point globally declares the others.
                found["global", id(needed.info.function)] = needed
            elif _is_group_static(needed):
                found["global", id(needed.info.function), needed.name] = needed
            else:
                found["global", None] = needed
        return all(self._meet(lowering, needed) for needed in found.values())

    def _meet(self, lowering, needed) -> bool:
        if isinstance(needed, _NeedsView):
            known = needed.key in self.viewed
            self.viewed.add(needed.key)
            return not known
        if isinstance(needed, _WordsNeeded):
            known = needed.root in self.words
            self.words.add(needed.root)
            return not known
        if isinstance(needed, _NeedsLocal):
            function = needed.function
            parameter = next(p for p in function.parameters if p.name == needed.name)
            if not isinstance(parameter.param_type, A.PointerType):
                return False
            pointer = copy.deepcopy(parameter.param_type)
            _move_locals(self.work, function, [(needed.name, pointer)])
            self._forget(function)
            return True
        if needed.info.entry or _is_group_static(needed):
            _declare_globally(lowering, needed.info, needed.name)
            self._forget(needed.info.function)
            return True
        passed, self.pass_buffers = self.pass_buffers, False
        return passed


def lowered_program(work, target, source, blocks=frozenset()):
    """The copy ``work`` of a program with its pointers written as indices, or ``None``.

    The constant blocks that hold the variables ``blocks`` are declared as words.
    """
    try:
        resolve_type_aliases(work, target, keep=False)
    except TypeAliasUnsupportedError:
        return None
    drop_constant_branches(work)
    rename_entry_arguments(
        work
    )  # A pointer names its buffer, so ``src`` of two kernels has to be two names.
    separate_pointer_names(work, passed_arrays=True)
    shared_arrays = None
    if source == "cuda" and target in {"vulkan", "spirv", "opengl", "glsl", "directx"}:
        shared_arrays = pass_workgroup_arrays(work)
    aim_references(work)
    addressed = _point_references(work)
    _index_pointer_parameters(work)
    _index_addressed_loads(addressed)
    _open_unions(work)
    _point_moved_buffers(work)
    index_pointer_arrays(work)
    attempts = _Attempts(work, target, source, blocks)
    while True:
        lowering = attempts.lowering()
        try:
            try:
                large = {*large_buffers(lowering, source)} - attempts.viewed
                if large:
                    raise _Needs([_NeedsView(key) for key in large])
                lowering.build()
                _write(lowering)
                _declare_words(lowering)
                declare_shared_memory_first(work, target)
                drop_unused_unions(work)
                if shared_arrays and target == "directx":
                    record_shared_arrays(work, shared_arrays, lowering.groups)
                return work
            except _Needs as needed:
                needs = needed.needs
            except _NEEDS as needed:
                needs = [needed.with_traceback(None)]
            if not attempts.meet(lowering, needs):
                return None
        except (_Unlowerable, _UnnamedBuffers):
            if not attempts.pass_buffers:
                return None
            attempts.pass_buffers = False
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


def indexed_struct_program(program, target, source=""):
    """A private copy with pointers written as indices, or ``None`` if there is no such rewrite."""
    if not isinstance(program, A.ShaderNode) or not _mentions_pointers(program, True):
        return None
    return lowered_program(copy.deepcopy(program), target, source)


def index_struct_pointers(program, target, source="") -> bool:
    """Write the pointers of ``program`` as indices for a target that keeps the others; whether it was possible."""
    lowered = indexed_struct_program(program, target, source)
    if lowered is None:
        return False
    vars(program).update(vars(lowered))
    return True


def _forms(program, target):
    """The copies of ``program`` to lower for ``target``, of which the first that can be lowered counts.

    The GLSL generator declares the threadgroup memory that a kernel takes as an argument itself. Pointers of another
    type into it can only be followed if the kernel declares it.
    """
    views = target == "opengl" and any(
        _is_view(node)
        and getattr(node.target_type, "address_space", None) in _WORKGROUP_SPACES
        for node in program.walk()
    )
    if not views:
        yield copy.deepcopy(program)
    if target == "opengl":
        work = copy.deepcopy(program)
        if declare_macro_sized_memory(work) or views:
            yield work


def lower_memory_pointers(program, target, source="") -> None:
    """Write the pointers of ``program`` as indices for ``target``, or leave a program that has another pointer.

    ``source`` is the language whose rules lay out the types of reinterpreted pointers.
    """
    if source == "slang" and target in _INDEXED_FROM_SLANG:
        index_struct_pointers(program, target, source)
        return
    views_only = target in _VIEWS_ONLY
    if target not in TARGETS | _VIEWS_ONLY or not isinstance(program, A.ShaderNode):
        return
    drop_unreached_views(program)
    misread = None
    lost = _lost_reference(program, target) if views_only else None
    opened = _opened_unions(program)
    asked = program.annotations.get(WORD_VIEWS)
    walks = not asked and (
        target in _ONE_OBJECT_NAMES
        and moves_through_members(program)
        or target == "directx"
        and _walks_padded_vectors(program, source)
        or target in _ON_REQUEST
        and _keeps_a_choice(program)
    )
    if walks:
        asked = program.annotations[WORD_VIEWS] = True
    if not asked and not any(_is_view(node) for node in program.walk()):
        helpers = _by_reference(program)
        entries = _entry_ids(program)
        moved = False
        for entry in program_function_nodes(program):
            buffers = _moved_buffers(program, entry, helpers, entries)
            if buffers:
                moved = True
                break
        pointers = moved or _mentions_pointers(program, target not in _PASSES_BUFFERS)
        if target in _ON_REQUEST:
            needed = (
                _copies_shared_references(program, target)
                or _uses_a_choice(program, target)
                or moved
                and _pass_moved_captures(program, entry, buffers, entries, check=True)
            )
        else:
            needed = (
                opened
                or moved
                or any(_reads_a_sum(node) for node in program.walk())
                or target in _SPIRV_TARGETS
                and compares_pointers(program)
                or any(
                    is_pointer_array(getattr(node, "var_type", None))
                    for node in program.walk()
                )
                or _passes_null_pointers(program)
                or _uses_a_choice(program, target)
                or target in _SPIRV_TARGETS
                and _copies_shared_references(program, target, atomically=True)
                or (pointers and not views_only)
                or floats_need_words(program, target, source)
            )
        needed = needed or has_large_elements(program, target, source)
        needed = needed or address_conversion(program, target, source) is not None
        if not needed and lost is None:
            if not (pointers or opened) or not views_only:
                return
            program.annotations[WORD_VIEWS] = False
            if target != "directx" or not passes_byte_buffers(program):
                return
    # Buffers that keep the source's bytes can hold the words of the views too.
    elif (
        target in _ON_REQUEST
        and not asked
        and program.annotations.get("narrow_buffer_layout") != "source"
    ):
        misread = _misread(program, target, source)
        if (
            misread is lost is None
            and not _copies_shared_references(program, target)
            # The generators write an address as a conversion of the buffer.
            and address_conversion(program, target, source) is None
        ):
            program.annotations[WORD_VIEWS] = False
            return
    for work in _forms(program, target):
        lowered = lowered_program(work, target, source)
        if lowered is not None:
            break
    if (
        lowered is misread is lost is None
        and not asked
        and target in _ON_REQUEST
        and leave_addresses(program, target, source)
    ):
        # The generator refuses them. The form with word views, which also keeps the pointers of structures in variables
        # of their own, may be able to write them.
        program.annotations[WORD_VIEWS] = False
        return
    refuse_addresses(program if lowered is None else lowered, target, source)
    if lowered is not None:
        vars(program).update(vars(lowered))
    elif walks and target in _ON_REQUEST:
        program.annotations[WORD_VIEWS] = False  # Its generator writes some of them.
    elif program.annotations.get(WORD_VIEWS) is False:
        return  # The generator has its own refusal.
    elif misread is not None:
        _refuse_view(misread, _LANGUAGES.get(target, "GLSL"), target)
    elif lost is not None:
        _refuse_reference(lost, target)
    elif views_only and target not in _OWN_REFUSALS:
        view = untraced_view(program, target)
        if view is not None:
            _refuse_view(view, _LANGUAGES.get(target, "GLSL"), target)
    elif target == "slang":
        _refuse_pointer_arrays(program, target)

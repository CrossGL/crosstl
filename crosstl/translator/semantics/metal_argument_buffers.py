"""Metal argument buffers, flattened into separate resources for targets that cannot keep a resource in a buffer.

An MSL argument buffer is a struct of resources that the host encodes into a buffer (MSL 4.0 section 2.13)::

    struct Args { texture2d<float> tex [[id(0)]]; sampler smp [[id(1)]]; device float* w [[id(2)]]; uint n [[id(3)]]; };
    struct Slot { texture2d<float> tex; };
    kernel void k(constant Args& args [[buffer(0)]], device const Slot* slots [[buffer(1)]], ...)
    { ... args.tex.sample(args.smp, uv) * args.w[i] ... slots[j].tex.read(p) ... }

It reaches CrossGL as an entry parameter ``constant Args& args`` (or ``device Args&``) or, for an array of them, as
``StructuredBuffer<Slot> slots``. No other target can hold a texture, sampler or buffer pointer inside a buffer: GLSL
interface blocks hold only data (GLSL 4.60 section 4.3.9), HLSL constant and structured buffer elements cannot be
resources, SPIR-V ``Uniform`` and ``StorageBuffer`` blocks hold no opaque types, and WGSL structs hold only
host-shareable types. Those generators emitted such a struct inside a uniform block or structured buffer, or refused
the member accesses. For them this pass rewrites each such parameter into separate module-scope resources, the way
SPIRV-Cross maps an argument buffer to a descriptor set:

* each texture or sampler member, or fixed array of them, becomes a resource named ``<parameter>_<member>``, so
  ``args.tex`` becomes ``args_tex``; for an array of structs it gains one unsized dimension, so ``slots[j].tex``
  becomes ``slots_tex[j]`` (a member array of ``n`` resources indexes it with ``j * n + k``);
* a resource of a struct inside the buffer is named after its path and has one flat dimension for the arrays on the
  way, so ``scene.surfaces[j].tex`` becomes ``scene_surfaces_tex[j]``;
* each ``device`` or ``constant`` pointer member of a single struct becomes a structured buffer, so ``args.w[i]``
  becomes ``args_w[i]``, and an array of pointers becomes an array of buffers;
* on Vulkan, an array element's constant pointer to more resource records is a table of starting record
  indices and a flat buffer of children. For example, ``meshes[i].parts[j].tex`` selects the texture at
  ``meshes_parts_offsets[i] + j``. The host supplies one unsigned starting index per mesh in that table;
* the parameter keeps its data members and its binding. Its struct loses the resource members, or, when another
  declaration still names the struct, the parameter takes a copy of it named ``<struct>_data`` with only the data;
  a parameter left with no data is dropped;
* a function that takes a part of an argument buffer reads the same resources. It gets the index of the element as a
  parameter, and a copy of the function for each other buffer that a call passes.

The new resources carry no binding, so each generator numbers them as it numbers any unbound resource. Local names for
parts of a buffer are the subject of :mod:`.argument_buffer_uses`. Forms with no such rewrite are refused with
:class:`ArgumentBufferUnsupportedError`: a write to a resource member or to a whole element (an argument buffer the GPU
encodes), an escaping pointer to an element, and a function that calls itself. Metal keeps its argument buffers,
and CUDA, HIP and Mojo keep resources as handles a buffer can hold.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .argument_buffer_data import ArgumentBufferData
from .argument_buffer_places import ArgumentStructs, Place, extent
from .argument_buffer_uses import FunctionRewriter
from .compute_entry_values import _is_compute_entry
from .constant_extents import fold_constant_extents
from .hub_types import call_name, iter_functions, iter_structs
from .metal_runtime_types import METAL_RUNTIME_TYPES, refuse_metal_runtime_types
from .rewrite import child_slots, clone, get_child
from .unused_pointer_structs import drop_unused_pointer_structs

__all__ = [
    "ArgumentBufferUnsupportedError",
    "TARGETS",
    "legalize_metal_argument_buffers",
    "legalize_metal_resource_types",
]

TARGETS = frozenset(
    {
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "opengl",
        "glsl",
        "gles",
        "essl",
        "webgl",
        "vulkan",
        "spirv",
        "slang",
        "wgsl",
        "rust",
        "opencl",
    }
)
_CARRYING = frozenset({"cgl", "crossgl", ""})
_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})


class ArgumentBufferUnsupportedError(TranslationDiagnostic):
    """A Metal argument buffer is used in a way that separate resources cannot reproduce."""

    def __init__(self, target, detail, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.argument-buffer",)
        super().__init__(
            f"{detail}; {target} cannot keep a texture, sampler or buffer pointer inside a buffer, so a Metal "
            "argument buffer is flattened into separate resources, which the shader can only read",
            target=target,
            code=f"{CODE_PREFIX}{target}-argument-buffer-unsupported",
        )


def is_buffer(type_node):
    """Whether ``type_node`` is a structured buffer of one element type."""
    return (
        isinstance(type_node, A.NamedType)
        and str(type_node.name) in _BUFFERS
        and len(type_node.generic_args or []) == 1
    )


def buffer_type(resource):
    """The structured buffer that a pointer in an argument buffer points into."""
    name = "StructuredBuffer" if resource.is_constant else "RWStructuredBuffer"
    return A.NamedType(name, [resource.base.pointee_type])


def buffer_parameter(name, resource):
    attributes = [clone(attribute) for attribute in resource.layout]
    return A.ParameterNode(name, buffer_type(resource), attributes=attributes)


class _Origin:
    """An entry parameter holding an argument buffer: one struct (``single``) or an array of them."""

    def __init__(self, parameter, struct, single, resources):
        self.parameter, self.name = parameter, parameter.name
        self.struct, self.single = struct, single
        self.depth = 0 if single else 1
        self.offsets = {}
        self.resources = {resource.path: resource for resource in resources}
        self.flat = (
            {}
        )  # The module-scope variable or entry parameter of each resource, by its path.

    def is_parameter(self, resource):
        """Whether ``resource`` is one buffer, which stays a parameter of the entry point."""
        nested = self.depth or resource.outer or resource.sizes
        return resource.is_pointer and not nested

    def is_flat(self, resource):
        """Whether the indices into ``resource`` select from one array of all its dimensions."""
        return bool(self.depth or resource.outer)


class _Helper:
    """A function that takes parts of argument buffers, rewritten for the parts that its callers pass."""

    def __init__(self, function):
        self.function = function
        self.indices = (
            {}
        )  # The number of index parameters that follow each parameter, by its position.
        self.dropped = set()  # The positions of the parameters without any data.
        self.buffers = (
            {}
        )  # (origin, resource path) -> the parameter that takes the buffer.
        self.is_complete = False


class _Flattener:
    def __init__(self, program, target, parents=None):
        self.program, self.target = program, target
        self.structs = ArgumentStructs(program)
        self.taken = None
        self.globals = []
        # A parameter can introduce another array of records for the next pass.
        # Track each path separately: two independent branches can share a type.
        self.parents = parents or {}
        self.children = {}
        self.helpers = {}
        self.originals = {}
        self.typed = (
            []
        )  # The declarations that take the data of a struct, with the field that holds their type.

    def refuse(self, detail, node=None):
        raise ArgumentBufferUnsupportedError(
            self.target, detail, source_location=getattr(node, "source_location", None)
        )

    # Struct analysis -------------------------------------------------------------------------------------------

    def origin_struct(self, parameter):
        """``(struct name, single)`` for a parameter that holds an argument buffer, else ``(None, None)``."""
        param_type = parameter.param_type
        single = isinstance(param_type, A.ReferenceType)
        name = None
        if single or isinstance(param_type, A.PointerType):
            name = self.structs.holds(param_type)
        elif is_buffer(param_type):
            name = self.structs.holds(param_type.generic_args[0])
        return (name, single) if name else (None, None)

    def _declared_names(self):
        names = set(self.structs.structs)
        stack = [self.program]
        while stack:
            node = stack.pop()
            if isinstance(node, (A.VariableNode, A.ParameterNode, A.FunctionNode)):
                names.add(str(node.name))
            stack.extend(get_child(node, f, k) for f, k in child_slots(node))
        return names

    def unique(self, candidate):
        if self.taken is None:
            # Walked only once a parameter is flattened: most programs hold no argument buffer.
            self.taken = self._declared_names()
        while candidate in self.taken:
            candidate += "_"
        self.taken.add(candidate)
        return candidate

    # Driver ----------------------------------------------------------------------------------------------------

    def entries(self):
        stages = getattr(self.program, "stages", None) or {}
        candidates = [
            getattr(stage, "entry_point", None)
            for stage in (stages.values() if isinstance(stages, dict) else stages)
        ] + [
            function
            for function in getattr(self.program, "functions", None) or []
            if isinstance(function, A.FunctionNode) and _is_compute_entry(function)
        ]
        seen = set()
        for entry in candidates:
            if isinstance(entry, A.FunctionNode) and id(entry) not in seen:
                seen.add(id(entry))
                yield entry

    def origins(self):
        """Each entry point that takes argument buffers, with an :class:`_Origin` for each of them."""
        entries = []
        for function in self.entries():
            if function.body is None:
                continue
            origins = []
            for parameter in function.parameters or []:
                struct, single = self.origin_struct(parameter)
                if struct is not None:
                    resources = self.structs.resources(struct)
                    origins.append(_Origin(parameter, struct, single, resources))
            if origins:
                entries.append((function, origins))
        return entries

    def run(self):
        entries = self.origins()
        if not entries:
            return 0
        if fold_constant_extents(self.program, self.target):
            self.structs = ArgumentStructs(self.program)
            entries = self.origins()
        for function, origins in entries:
            for origin in origins:
                self.declare(function, origin)
            names = {o.name: Place(o, pending=(None,) * o.depth) for o in origins}
            FunctionRewriter(self, function, names).run()
            for origin in origins:
                self.typed.append((origin.parameter, "param_type", origin.struct))
        variables = list(getattr(self.program, "global_variables", None) or [])
        self.program.global_variables = [*variables, *self.globals]
        origins = [origin for _function, group in entries for origin in group]
        dropped = {
            id(origin.parameter)
            for origin in origins
            if not self.structs.has_data(origin.struct)
        }
        for function, _origins in entries:
            kept = [p for p in function.parameters if id(p) not in dropped]
            self.set_parameters(function, kept)
        self.remove_uncalled()
        ArgumentBufferData(self.program, self.structs, self.unique).reduce(self.typed)
        return len(origins)

    def _buffers(self, origin, resource, name, child):
        """The buffer for a pointer field, preceded by its record offsets when the parents form an array."""
        if origin.depth:
            if not resource.is_constant or resource.outer or resource.sizes:
                self.refuse(
                    f"member '{resource.name}' of {origin.struct} must be a single read-only pointer to records",
                    origin.parameter,
                )
            offsets = self.unique(name + "_offsets")
            origin.offsets[resource.path] = offsets
            table = A.NamedType("StructuredBuffer", [A.PrimitiveType("uint")])
            yield A.ParameterNode(offsets, table)

        parameter = buffer_parameter(name, resource)
        if child:
            path = (*self.parents.get(id(origin.parameter), ()), origin.struct)
            if child in path:
                self.refuse(
                    f"recursive argument-buffer pointer from {origin.struct} to {child}",
                    origin.parameter,
                )
            self.children[id(parameter)] = path
        yield parameter

    def declare(self, function, origin):
        """One module-scope resource per texture, sampler or array of buffers, one entry parameter per other pointer.

        A buffer stays an entry parameter, as every other Metal buffer argument is, because generators that lower
        structs of buffer pointers bind buffers from the entry's parameters.
        """
        parameters = []
        for resource in origin.resources.values():
            name = self.unique(f"{origin.name}_{resource.name}")
            origin.flat[resource.path] = name
            if resource.is_pointer:
                child = self.structs.holds(resource.base.pointee_type)
                if origin.is_parameter(resource) or (
                    child and self.target == "vulkan" and origin.depth
                ):
                    parameters.extend(self._buffers(origin, resource, name, child))
                    continue
            declared = buffer_type(resource) if resource.is_pointer else resource.base
            sizes = [*resource.outer, *resource.sizes]
            if origin.is_flat(resource):
                length = extent(sizes)
                if length is None:
                    self.refuse(
                        f"member '{'.'.join(resource.path)}' of struct {origin.struct} (argument buffer "
                        f"'{origin.name}') is in an array whose length is not a constant",
                        origin.parameter,
                    )
                sizes = [None if origin.depth else length]
            for size in reversed(sizes):
                declared = A.ArrayType(declared, size)
            attributes = [clone(attribute) for attribute in resource.layout]
            self.globals.append(A.VariableNode(name, declared, attributes=attributes))
        position = next(
            i for i, p in enumerate(function.parameters) if p is origin.parameter
        )
        before = function.parameters[: position + 1]
        after = function.parameters[position + 1 :]
        self.set_parameters(function, [*before, *parameters, *after])

    @staticmethod
    def set_parameters(function, parameters):
        function.parameters = parameters
        if hasattr(function, "params"):
            function.params = parameters

    # Helper functions ------------------------------------------------------------------------------------------

    def callee(self, node, places):
        """The function of the program that the call ``node`` with argument buffers in ``places`` names."""
        found = []
        for function in iter_functions(self.program):
            if function.name != call_name(node) or function.body is None:
                continue
            parameters = self.originals.get(id(function), function).parameters or []
            if len(parameters) == len(node.arguments or []) and all(
                self.takes(parameters[position], *selected)
                for position, selected in places.items()
            ):
                found.append(function)
        if len(found) != 1:
            self.refuse(
                f"no single function '{call_name(node)}' takes the argument buffers that a call passes",
                node,
            )
        return found[0]

    def takes(self, parameter, struct, place):
        declared = parameter.param_type
        is_array = isinstance(declared, A.PointerType)
        if is_buffer(declared):
            declared, is_array = declared.generic_args[0], True
        if self.structs.holds(declared) != struct:
            return False
        return is_array == bool(place.pending) and not (place.pending and place.path)

    def helper(self, node, places):
        """The :class:`_Helper` for the call ``node``.

        ``places`` has the struct and the place of each argument that is a part of an argument buffer.
        """
        function = self.callee(node, places)
        key = (
            id(function),
            *(
                (position, id(place.origin), place.path, len(place.indices))
                for position, (_struct, place) in sorted(places.items())
            ),
        )
        helper = self.helpers.get(key)
        if helper is None:
            helper = self.helpers[key] = _Helper(self.separate(function, places))
            self.specialize(helper, places)
        elif not helper.is_complete:
            self.refuse(f"function '{function.name}' calls itself", node)
        return helper

    def separate(self, function, places):
        """The function to rewrite: ``function`` itself the first time, and a copy of it for other arguments."""
        original = self.originals.get(id(function))
        if original is None:
            self.originals[id(function)] = clone(function)
            return function
        copied = clone(original)
        origin = next(iter(places.values()))[1].origin
        copied.name = self.unique(f"{function.name}_{origin.name}")
        for functions in self.function_lists():
            for position, other in enumerate(functions):
                if other is function:
                    functions.insert(position + 1, copied)
                    return copied
        self.refuse(f"function '{function.name}' cannot be copied", function)

    def function_lists(self):
        stages = getattr(self.program, "stages", None) or {}
        for owner in (self.program, *(stages.values())):
            for field in ("functions", "local_functions"):
                functions = getattr(owner, field, None)
                if isinstance(functions, list):
                    yield functions

    def remove_uncalled(self):
        """Remove the functions that take a part of an argument buffer and that nothing calls.

        Every call was rewritten with its function, so the others have a parameter that the target cannot declare.
        """
        kept = {id(helper.function) for helper in self.helpers.values()}
        kept.update(id(function) for function in self.entries())
        candidates, called = [], []
        for function in iter_functions(self.program):
            takes_part = any(
                self.structs.holds(parameter.param_type)
                or self.origin_struct(parameter)[0]
                for parameter in function.parameters or []
            )
            is_candidate = takes_part and id(function) not in kept
            (candidates if is_candidate else called).append(function)
        while called:
            names = {
                call_name(node)
                for function in called
                if function.body is not None
                for node in function.body.walk()
                if isinstance(node, A.FunctionCallNode)
            }
            called = [f for f in candidates if f.name in names]
            candidates = [f for f in candidates if f.name not in names]
        removed = {id(function) for function in candidates}
        for functions in self.function_lists():
            functions[:] = [f for f in functions if id(f) not in removed]

    def specialize(self, helper, places):
        """Rewrite the body and the parameters of ``helper`` for the parts of argument buffers in ``places``."""
        function, names, parameters = helper.function, {}, []
        for position, parameter in enumerate(function.parameters):
            selected = places.get(position)
            if selected is None:
                parameters.append(parameter)
                continue
            struct, place = selected
            if self.structs.has_data(struct):
                parameters.append(parameter)
                self.typed.append((parameter, "param_type", struct))
            else:
                helper.dropped.add(position)
            taken = [
                self.unique(f"{parameter.name}_index{number or ''}")
                for number in range(len(place.indices))
            ]
            helper.indices[position] = len(taken)
            parameters += [A.ParameterNode(n, A.PrimitiveType("int")) for n in taken]
            names[parameter.name] = place._replace(
                indices=tuple(A.IdentifierNode(name) for name in taken)
            )
        FunctionRewriter(self, function, names, helper).run()
        for (origin, path), name in helper.buffers.items():
            parameters.append(buffer_parameter(name, origin.resources[path]))
        self.set_parameters(function, parameters)
        helper.is_complete = True


def legalize_metal_argument_buffers(program, target) -> int:
    """Flatten argument-buffer entry parameters for every target in :data:`TARGETS`; returns how many."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    count = 0
    if target in TARGETS:
        flattener = _Flattener(program, target)
        count = flattener.run()
        while flattener.children:
            flattener = _Flattener(program, target, flattener.children)
            count += flattener.run()
        drop_unused_pointer_structs(program)
    _drop_member_marks(program, target)
    return count


def _drop_member_marks(program, target):
    """Remove the attributes that only an argument buffer has from the members of the structs that are left.

    ``[[id(n)]]`` places a member in the encoded buffer, which Metal alone has. The layout of what a pointer member
    points to is part of its type in the targets that keep the member.
    """
    marks = {"buffer_layout"} if target == "metal" else {"buffer_layout", "id"}
    for struct in iter_structs(program):
        for member in getattr(struct, "members", None) or []:
            attributes = getattr(member, "attributes", None) or []
            if any(getattr(a, "name", None) in marks for a in attributes):
                member.attributes = [
                    a for a in attributes if getattr(a, "name", None) not in marks
                ]


def legalize_metal_resource_types(program, target, *, words=None) -> int:
    """Refuse Metal-only runtime types for ``target`` (:mod:`.metal_runtime_types`), then flatten its argument
    buffers (:func:`legalize_metal_argument_buffers`); returns how many argument buffers were flattened.
    """
    # Only the names of the Metal objects are optional here. Ordinary argument buffers still need flattening.
    if words is None or words.any_of(METAL_RUNTIME_TYPES):
        refuse_metal_runtime_types(program, target)
    return legalize_metal_argument_buffers(program, target)

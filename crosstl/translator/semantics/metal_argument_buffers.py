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
* each ``device`` or ``constant`` pointer member of a single struct becomes a structured buffer, so ``args.w[i]``
  becomes ``args_w[i]``;
* the parameter keeps its data members and its binding. Its struct loses the resource members, or, when another
  declaration still names the struct, the parameter takes a copy of it named ``<struct>_data`` with only the data;
  a parameter left with no data is dropped.

The new resources carry no binding, so each generator numbers them as it numbers any unbound resource. Forms with no
such rewrite are refused with :class:`ArgumentBufferUnsupportedError`: a write to a resource member (an argument
buffer the GPU encodes), a resource inside a nested struct, an array of pointers, a pointer member of an array of
structs, and any use of the parameter other than selecting a member of it, such as a copy, a reference or a function
argument. Metal keeps its argument buffers, and CUDA, HIP and Mojo keep resources as handles a buffer can hold.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .compute_entry_values import _is_compute_entry
from .hub_types import call_name, iter_structs
from .metal_runtime_types import refuse_metal_runtime_types
from .opaque_structs import _is_opaque, _literal_int, _split, _type_name
from .rewrite import child_slots, get_child, set_child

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
_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})
_TYPE_FIELDS = (
    "var_type",
    "param_type",
    "return_type",
    "const_type",
    "member_type",
    "target_type",
    "constructor_type",
    "binding_type",
)


class ArgumentBufferUnsupportedError(TranslationDiagnostic):
    """A Metal argument buffer is used in a way that separate resources cannot reproduce."""

    def __init__(self, target, detail, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.argument-buffer",)
        super().__init__(
            f"{detail}; {target} cannot keep a texture, sampler or buffer pointer inside a buffer, so a Metal "
            "argument buffer is flattened into separate resources only when the shader reads its members directly",
            target=target,
            code=f"{CODE_PREFIX}{target}-argument-buffer-unsupported",
        )


def _is_identifier(node, name) -> bool:
    return isinstance(node, A.IdentifierNode) and node.name == name


def _int(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _as_int(expr):
    return A.FunctionCallNode(A.IdentifierNode("int"), [expr])


def _index(array, index):
    node = A.ArrayAccessNode(array, index)
    node.array, node.index = node.array_expr, node.index_expr
    return node


def _element_index(array, index):
    """Index a flattened resource array by the argument-buffer element a shader selected.

    MSL lets any thread select any element of an argument-buffer array, so the index need not be dynamically
    uniform; the flattened descriptor array is indexed through ``NonUniformResourceIndex`` unless it is a literal,
    and targets without the qualifier strip it later (:mod:`.non_uniform_indices`).
    """
    if not isinstance(index, A.LiteralNode):
        index = A.FunctionCallNode(A.IdentifierNode("NonUniformResourceIndex"), [index])
    return _index(array, index)


def _type_names(type_node, found):
    """Collect every named type ``type_node`` mentions, through arrays, pointers, references and generics."""
    stack = [type_node]
    while stack:
        node = stack.pop()
        if node is None or isinstance(node, (str, int)):
            continue
        if isinstance(node, A.NamedType):
            found.add(str(node.name))
            stack.extend(node.generic_args or [])
            continue
        for field in ("element_type", "pointee_type", "referenced_type", "base_type"):
            child = getattr(node, field, None)
            if isinstance(child, A.TypeNode):
                stack.append(child)


class _Member:
    """A member of an argument-buffer struct that leaves the buffer: a resource or a buffer pointer."""

    def __init__(self, name, base, sizes, pointer):
        self.name, self.base, self.sizes, self.pointer = name, base, sizes, pointer


class _Origin:
    """An entry parameter holding an argument buffer: one struct (``single``) or an array of them."""

    def __init__(self, function, parameter, struct, single):
        self.function, self.parameter, self.struct, self.single = (
            function,
            parameter,
            struct,
            single,
        )
        self.name = parameter.name
        self.flat = {}


class _Flattener:
    def __init__(self, program, target):
        self.program, self.target = program, target
        self.structs = {
            s.name: s for s in iter_structs(program) if isinstance(s, A.StructNode)
        }
        self._moved = {}
        self.taken = None

    def refuse(self, detail, node=None):
        raise ArgumentBufferUnsupportedError(
            self.target, detail, source_location=getattr(node, "source_location", None)
        )

    # Struct analysis -------------------------------------------------------------------------------------------

    def moved(self, name):
        """The members of struct ``name`` that leave the buffer, or ``None`` when it holds no resource."""
        if name not in self._moved:
            self._moved[name] = None
            struct = self.structs.get(name)
            found = []
            for member in getattr(struct, "members", None) or []:
                if not hasattr(member, "member_type"):
                    continue
                base, sizes = _split(member.member_type)
                if isinstance(base, A.PointerType):
                    found.append(_Member(member.name, base, sizes, True))
                elif _is_opaque(base):
                    found.append(_Member(member.name, base, sizes, False))
                elif _type_name(base) in self.structs and self.moved(_type_name(base)):
                    found.append(_Member(member.name, base, sizes, None))
            self._moved[name] = found or None
        return self._moved[name]

    def resource_path(self, member):
        """The dotted path from ``member`` to the first resource it holds, through nested structs."""
        path = [member.name]
        while member.pointer is None:
            member = self.moved(_type_name(member.base))[0]
            path.append(member.name)
        return ".".join(path)

    def data_members(self, name):
        moved = {m.name for m in self.moved(name) or []}
        return [
            m
            for m in self.structs[name].members
            if hasattr(m, "member_type") and m.name not in moved
        ]

    def origin_struct(self, parameter):
        """``(struct name, single)`` for a parameter that holds an argument buffer, else ``(None, None)``."""
        param_type = parameter.param_type
        if isinstance(param_type, A.ReferenceType):
            name, single = _type_name(param_type.referenced_type), True
        elif isinstance(param_type, A.PointerType):
            name, single = _type_name(param_type.pointee_type), False
        elif (
            isinstance(param_type, A.NamedType)
            and str(param_type.name) in _BUFFERS
            and len(param_type.generic_args or []) == 1
        ):
            name, single = _type_name(param_type.generic_args[0]), False
        else:
            return None, None
        if name in self.structs and self.moved(name):
            return name, single
        return None, None

    def _declared_names(self):
        names = set(self.structs)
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

    def run(self):
        origins = []
        for function in self.entries():
            if function.body is None:
                continue
            for parameter in function.parameters or []:
                struct, single = self.origin_struct(parameter)
                if struct is not None:
                    origins.append(_Origin(function, parameter, struct, single))
        if not origins:
            return 0
        globals_ = list(getattr(self.program, "global_variables", None) or [])
        for origin in origins:
            resources, buffers = self.declare(origin)
            globals_.extend(resources)
            parameters = list(origin.function.parameters)
            position = next(
                i for i, p in enumerate(parameters) if p is origin.parameter
            )
            parameters[position + 1 : position + 1] = buffers
            self.set_parameters(origin.function, parameters)
            self.rewrite(origin)
        self.program.global_variables = globals_
        self.reduce(origins)
        return len(origins)

    def declare(self, origin):
        """One module-scope resource per texture or sampler member, one entry parameter per pointer member.

        A buffer stays an entry parameter, as every other Metal buffer argument is, because generators that lower
        structs of buffer pointers bind buffers from the entry's parameters.
        """
        declarations, buffers = [], []
        for member in self.moved(origin.struct):
            where = f"member '{member.name}' of struct {origin.struct} (argument buffer '{origin.name}')"
            if member.pointer is None:
                nested = (
                    f"member '{self.resource_path(member)}' of struct {origin.struct} "
                    f"(argument buffer '{origin.name}')"
                )
                self.refuse(
                    f"{nested} is a resource inside a nested struct", origin.parameter
                )
            if member.pointer:
                if member.sizes:
                    self.refuse(f"{where} is an array of pointers", origin.parameter)
                if not origin.single:
                    self.refuse(
                        f"{where} is a pointer in an array of argument buffers",
                        origin.parameter,
                    )
                pointee = member.base.pointee_type
                read_only = (
                    str(member.base.address_space or "") == "constant"
                    or not member.base.is_mutable
                )
                buffer = "StructuredBuffer" if read_only else "RWStructuredBuffer"
                name = self.unique(f"{origin.name}_{member.name}")
                origin.flat[member.name] = (name, member)
                buffers.append(A.ParameterNode(name, A.NamedType(buffer, [pointee])))
                continue
            if not origin.single and len(member.sizes) > 1:
                self.refuse(
                    f"{where} is a multidimensional array of resources in an array of argument buffers",
                    origin.parameter,
                )
            if not origin.single and member.sizes:
                if _literal_int(member.sizes[0]) is None:
                    self.refuse(
                        f"{where} is an array of resources whose length is not a constant",
                        origin.parameter,
                    )
            var_type = member.base
            if origin.single:
                for size in reversed(member.sizes):
                    var_type = A.ArrayType(var_type, size)
            else:
                var_type = A.ArrayType(var_type, None)
            name = self.unique(f"{origin.name}_{member.name}")
            origin.flat[member.name] = (name, member)
            declarations.append(A.VariableNode(name, var_type))
        return declarations, buffers

    @staticmethod
    def set_parameters(function, parameters):
        function.parameters = parameters
        if hasattr(function, "params"):
            function.params = parameters

    # Rewriting -------------------------------------------------------------------------------------------------

    def element(self, expr, origin):
        """The index ``expr`` selects from an array origin, or ``None``."""
        if origin.single:
            return None
        if isinstance(expr, A.FunctionCallNode) and call_name(expr) == "buffer_load":
            arguments = expr.arguments or []
            if len(arguments) == 2 and _is_identifier(arguments[0], origin.name):
                return arguments[1]
        if isinstance(expr, A.ArrayAccessNode) and _is_identifier(
            expr.array_expr, origin.name
        ):
            return expr.index_expr
        if (
            isinstance(expr, A.UnaryOpNode)
            and str(expr.operator) == "*"
            and not getattr(expr, "is_postfix", False)
            and _is_identifier(expr.operand, origin.name)
        ):
            return _int(0)
        return None

    def selected(self, expr, origin):
        """``(flattened name, member, element index)`` when ``expr`` selects a member that left the buffer."""
        if isinstance(expr, A.PointerAccessNode):
            if not origin.single and _is_identifier(expr.pointer_expr, origin.name):
                found = origin.flat.get(expr.member)
                return (found[0], found[1], _int(0)) if found else None
            return None
        if not isinstance(expr, A.MemberAccessNode):
            return None
        found = origin.flat.get(expr.member)
        if found is None:
            return None
        if origin.single:
            if _is_identifier(expr.object_expr, origin.name):
                return found[0], found[1], None
            return None
        index = self.element(expr.object_expr, origin)
        return (found[0], found[1], index) if index is not None else None

    def replacement(self, node, origin):
        if isinstance(node, A.ArrayAccessNode) and not origin.single:
            selected = self.selected(node.array_expr, origin)
            if selected is not None and selected[1].sizes:
                name, member, index = selected
                length = _int(_literal_int(member.sizes[0]))
                scaled = A.BinaryOpNode(_as_int(index), "*", length)
                linear = A.BinaryOpNode(scaled, "+", _as_int(node.index_expr))
                return _element_index(A.IdentifierNode(name), linear)
        selected = self.selected(node, origin)
        if selected is None:
            return None
        name, member, index = selected
        if index is None:
            return A.IdentifierNode(name)
        if member.sizes:
            self.refuse(
                f"member '{member.name}' of argument buffer '{origin.name}' is used as a whole array",
                node,
            )
        return _element_index(A.IdentifierNode(name), index)

    def rewrite(self, origin):
        body = origin.function.body
        for node in self.walk(body):
            if isinstance(node, A.VariableNode) and node.name == origin.name:
                self.refuse(
                    f"local '{node.name}' shadows argument buffer '{origin.name}'", node
                )
            if isinstance(node, A.AssignmentNode):
                self.check_write(node.target, origin)
        self.replace(body, origin)
        self.check_uses(body, origin)

    def check_write(self, target, origin):
        """Refuse an assignment to a resource or pointer member; writing through a pointer member is data."""
        node = target
        while True:
            selected = self.selected(node, origin)
            if selected is not None:
                if node is target or not selected[1].pointer:
                    self.refuse(
                        f"the shader writes member '{selected[1].name}' of argument buffer '{origin.name}'",
                        target,
                    )
                return
            if isinstance(node, A.ArrayAccessNode):
                node = node.array_expr
            elif isinstance(node, A.MemberAccessNode):
                node = node.object_expr
            else:
                return

    def replace(self, node, origin):
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            new = self.replacement(child, origin)
            if new is not None:
                set_child(node, field, key, new)
                child = new
            self.replace(child, origin)

    def check_uses(self, body, origin):
        keeps = bool(self.data_members(origin.struct))
        stack = [(body, None, None)]
        while stack:
            node, parent, grandparent = stack.pop()
            if _is_identifier(node, origin.name) and not self.reads_data(
                node, parent, grandparent, origin, keeps
            ):
                self.refuse(
                    f"argument buffer '{origin.name}' of struct {origin.struct} is used other than by selecting "
                    "one of its members (as a copy, a reference or a function argument)",
                    parent if parent is not None else node,
                )
            stack.extend(
                (get_child(node, f, k), node, parent) for f, k in child_slots(node)
            )

    def reads_data(self, node, parent, grandparent, origin, keeps):
        if not keeps:
            return False
        if origin.single:
            return isinstance(parent, A.MemberAccessNode) and parent.object_expr is node
        if isinstance(parent, A.PointerAccessNode):
            return parent.pointer_expr is node
        return (
            parent is not None
            and self.element(parent, origin) is not None
            and isinstance(grandparent, A.MemberAccessNode)
            and grandparent.object_expr is parent
        )

    @staticmethod
    def walk(node):
        stack = [node]
        while stack:
            current = stack.pop()
            yield current
            stack.extend(get_child(current, f, k) for f, k in child_slots(current))

    # Struct reduction ------------------------------------------------------------------------------------------

    def other_uses(self, origins):
        """Struct names that a declaration other than an argument-buffer parameter mentions."""
        parameters = {id(origin.parameter) for origin in origins}
        found = set()
        for node in self.walk(self.program):
            if id(node) in parameters:
                continue
            for field in _TYPE_FIELDS:
                value = getattr(node, field, None)
                if isinstance(value, A.TypeNode):
                    _type_names(value, found)
            if isinstance(node, A.FunctionCallNode):
                found.add(call_name(node))
        return found

    def reduce(self, origins):
        for struct in {origin.struct for origin in origins}:
            for member in self.structs[struct].members:
                # ``[[id(n)]]`` places a member in the encoded argument buffer, which no other target has.
                member.attributes = [
                    a
                    for a in getattr(member, "attributes", None) or []
                    if getattr(a, "name", a) != "id"
                ]
        used = self.other_uses(origins)
        replacements = {}
        for origin in origins:
            struct = origin.struct
            data = self.data_members(struct)
            if not data:
                self.set_parameters(
                    origin.function,
                    [
                        p
                        for p in origin.function.parameters
                        if p is not origin.parameter
                    ],
                )
                continue
            if struct in used:
                if struct not in replacements:
                    replacements[struct] = self.data_struct(struct, data)
                self.retype(origin.parameter, replacements[struct])
        for struct in {origin.struct for origin in origins} - used:
            node = self.structs[struct]
            node.members = [
                m
                for m in node.members
                if not hasattr(m, "member_type")
                or m.name not in {x.name for x in self.moved(struct)}
            ]
        remaining = [
            s
            for s in getattr(self.program, "structs", None) or []
            if not (
                isinstance(s, A.StructNode)
                and s.name in {origin.struct for origin in origins}
                and s.name not in used
                and not s.members
            )
        ]
        if hasattr(self.program, "structs"):
            self.program.structs = remaining

    def data_struct(self, struct, members):
        original = self.structs[struct]
        name = self.unique(f"{struct}_data")
        node = A.StructNode(name, [copy.copy(m) for m in members])
        structs = list(getattr(self.program, "structs", None) or [])
        position = next(
            (i + 1 for i, s in enumerate(structs) if s is original), len(structs)
        )
        structs.insert(position, node)
        self.program.structs = structs
        return name

    @staticmethod
    def retype(parameter, name):
        param_type = copy.copy(parameter.param_type)
        if isinstance(param_type, A.ReferenceType):
            param_type.referenced_type = A.NamedType(name)
        elif isinstance(param_type, A.PointerType):
            param_type.pointee_type = A.NamedType(name)
        else:
            param_type.generic_args = [A.NamedType(name)]
        parameter.param_type = param_type


def legalize_metal_argument_buffers(program, target) -> int:
    """Flatten argument-buffer entry parameters for every target in :data:`TARGETS`; returns how many."""
    target = str(target or "").lower()
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    return _Flattener(program, target).run()


def legalize_metal_resource_types(program, target) -> int:
    """Refuse Metal-only runtime types for ``target`` (:mod:`.metal_runtime_types`), then flatten its argument
    buffers (:func:`legalize_metal_argument_buffers`); returns how many argument buffers were flattened.
    """
    refuse_metal_runtime_types(program, target)
    return legalize_metal_argument_buffers(program, target)

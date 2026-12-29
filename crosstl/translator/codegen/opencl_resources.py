"""The kernel resources of a CrossGL compute program, and walks over its bodies, for the OpenCL C emitter."""

from __future__ import annotations

from .. import ast as A
from .opencl_expressions import Symbol, call_name
from .opencl_memory import ADDRESS_SPACES
from .opencl_names import cl_name
from .opencl_refusals import OpenCLLoweringRefused, refuse
from .opencl_types import CLType, declaration, image_type, spell

# The kind of kernel resource each declaration qualifier makes.
RESOURCE_KINDS = {
    "buffer": "buffer",
    "storage": "buffer",
    "uniform": "uniform",
    "shared": "shared",
    "workgroup": "shared",
    "groupshared": "shared",
    "threadgroup": "shared",
    # Workgroup memory the host sizes: a ``__local`` pointer argument of the kernel.
    "workgroup_argument": "local",
}


class Resource:
    """A kernel resource: its CrossGL name, OpenCL C name, kind, type and kernel declarator."""

    def __init__(self, name, kind, cl_type, parameter, members=None):
        self.name = name
        self.cl = cl_name(name)
        self.kind = kind
        self.type = cl_type
        self.parameter = parameter
        # A constant block's members, each read by its own name: source name -> (OpenCL C member, type).
        self.members = members or {}
        self.names = set(self.members) if kind == "cbuffer" else {name}

    def symbols(self):
        """The names this resource declares and the symbol each one reads."""
        if self.kind == "cbuffer":
            return {
                member: Symbol(f"{self.cl}.{cl}", t, "", "uniform")
                for member, (cl, t) in self.members.items()
            }
        return {self.name: self.symbol()}

    def symbol(self):
        space = {
            "buffer": "__global",
            "shared": "__local",
            "local": "__local",
            "uniform": "__constant",
            "private": "",
            "image": "",
        }[self.kind]
        if self.kind == "uniform" and self.type.kind != "pointer":
            space = ""
        return Symbol(self.cl, self.type, space, self.kind)

    @property
    def by_address(self):
        """Whether a function that reads the resource takes its address."""
        return self.kind in ("shared", "private") and self.type.kind != "array"

    def captured_symbols(self):
        """:meth:`symbols` inside a function that takes the resource as a parameter."""
        if not self.by_address:
            return self.symbols()
        space = "__local" if self.kind == "shared" else ""
        return {self.name: Symbol(f"(*{self.cl})", self.type, space, self.kind)}

    def capture_argument(self, inside):
        """What a call passes for the resource, from a function that took it itself when ``inside``."""
        if self.kind == "image":
            count = self.type.size if self.type.kind == "array" else None
            names = [self.cl]
            if count is not None:
                names = [f"{self.cl}_{k}" for k in range(count)]
            image = self.type if count is None else self.type.element
            if image.combined:
                names = [part for name in names for part in (name, f"{name}_sampler")]
            return ", ".join(names)
        return f"&{self.cl}" if self.by_address and not inside else self.cl

    def capture_declarator(self):
        """The parameter a function that reads this resource takes it through."""
        if self.kind == "buffer":
            # Two arguments of this helper may derive from one restricted
            # kernel argument. Capturing it introduces no new alias promise.
            return declaration(self.type, self.cl)
        if self.kind == "cbuffer":
            return self.parameter
        if self.kind in ("shared", "private"):
            space = "__local " if self.kind == "shared" else ""
            if self.type.kind == "array":
                return f"{space}{declaration(self.type, self.cl)}"
            return f"{space}{spell(self.type)}* {self.cl}"
        return self.parameter


def buffer_resource(node, element, readonly):
    """Qualify accesses through a storage pointer and the original binding separately."""
    names = {a.name for a in getattr(node, "attributes", None) or []}
    for owner in (node, node.var_type):
        for field in ("qualifiers", "resource_qualifiers"):
            names.update(str(q) for q in getattr(owner, field, None) or [])
    pointer = CLType(
        "pointer",
        element=element,
        space="__global",
        const=readonly,
        volatile="volatile" in names,
    )
    argument = cl_name(node.name)
    if "restrict" in names:
        argument = f"restrict {argument}"
    return Resource(node.name, "buffer", pointer, declaration(pointer, argument))


_STRUCTURED_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})


def structured_buffer(type_node):
    """``(wrapper, element type)`` of a ``StructuredBuffer<T>`` or ``RWStructuredBuffer<T>``, or ``None``."""
    if isinstance(type_node, A.NamedType) and type_node.name in _STRUCTURED_BUFFERS:
        arguments = type_node.generic_args or []
        if len(arguments) != 1:
            refuse(f"resource: {type_node.name} takes one element type")
        return type_node.name, arguments[0]
    return None


def constant_buffer(type_node):
    """The structure of a ``ConstantBuffer<T>``, or None."""
    if isinstance(type_node, A.NamedType) and type_node.name == "ConstantBuffer":
        arguments = type_node.generic_args or []
        if len(arguments) != 1:
            refuse("resource: ConstantBuffer takes one structure type")
        return arguments[0]
    return None


def image_kind(type_node):
    """Whether a type is a texture, a storage image, a sampler or an array of them."""
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    name = getattr(type_node, "name", None)
    return isinstance(name, str) and image_type(name) is not None


def resource_kinds(node):
    """The kernel resource kinds a declaration's qualifiers or type make it: a list of zero or more."""
    qualifiers = set(getattr(node, "qualifiers", None) or [])
    kinds = {RESOURCE_KINDS[q] for q in RESOURCE_KINDS if q in qualifiers}
    if structured_buffer(getattr(node, "var_type", None)) is not None:
        kinds.add("buffer")
    if constant_buffer(getattr(node, "var_type", None)) is not None:
        kinds.add("uniform")
    # A uniform texture or sampler is still an opaque image argument, never a by-value uniform.
    if (not kinds or kinds == {"uniform"}) and image_kind(
        getattr(node, "var_type", None)
    ):
        return ["image"]
    return sorted(kinds)


def entry_resource(parameter):
    """The declaration of a resource that a compute entry takes as a parameter, as a stage writes one outside it.

    None for a parameter that is no resource: a structured buffer, a reference or pointer to device memory, and one
    to constant memory, which is a kernel argument passed by value or a ``__constant`` pointer, are.
    """
    t = parameter.param_type
    qualifiers = [
        q
        for q in getattr(parameter, "qualifiers", None) or []
        if q not in ADDRESS_SPACES
    ]
    spaces = {
        ADDRESS_SPACES[q]
        for q in getattr(parameter, "qualifiers", None) or []
        if q in ADDRESS_SPACES
    }
    if "uniform" in qualifiers and isinstance(t, A.PrimitiveType):
        pass  # A kernel argument passed by value.
    elif structured_buffer(t) is None and not image_kind(t):
        if isinstance(t, A.ReferenceType) and spaces == {"__constant"}:
            t = t.referenced_type
        elif not isinstance(t, A.PointerType) or len(spaces) != 1:
            return None
        elif not t.is_mutable:
            qualifiers.append("readonly")
        kind = {
            "__constant": "uniform",
            "__global": "buffer",
            "__local": "workgroup_argument",
        }.get(next(iter(spaces)))
        if kind is None:
            return None
        qualifiers.append(kind)
    return A.VariableNode(
        parameter.name, t, attributes=parameter.attributes, qualifiers=qualifiers
    )


def entry_resources(entry):
    declared = map(entry_resource, getattr(entry, "parameters", None) or [])
    return [node for node in declared if node is not None]


# AST walks ------------------------------------------------------------------------------------------------------------
def _walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, (list, tuple)):
            stack.extend(reversed(current))
            continue
        if not isinstance(current, A.ASTNode):
            continue
        yield current
        for key, child in vars(current).items():
            if key in ("annotations", "parent"):
                continue
            if isinstance(child, (A.ASTNode, list, tuple)):
                stack.append(child)


def identifier_names(node):
    return {n.name for n in _walk(node) if isinstance(n, A.IdentifierNode)}


def declared_names(node):
    return {n.name for n in _walk(node) if isinstance(n, A.VariableNode)}


def called_names(node):
    names = set()
    for n in _walk(node):
        if isinstance(n, A.FunctionCallNode):
            try:
                names.add(call_name(n))
            except OpenCLLoweringRefused:
                continue
    return names


def writes_name(body, name):
    for n in _walk(body):
        target = None
        if isinstance(n, A.AssignmentNode):
            target = n.target
        elif isinstance(n, A.UnaryOpNode) and n.operator in ("++", "--"):
            target = n.operand
        while isinstance(target, (A.ArrayAccessNode, A.MemberAccessNode)):
            target = (
                target.array_expr
                if isinstance(target, A.ArrayAccessNode)
                else target.object_expr
            )
        if isinstance(target, A.IdentifierNode) and target.name == name:
            return True
    return False

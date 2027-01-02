"""GLSL declaration scopes on targets with C++ scoping.

The scope of a GLSL local starts after its initializer (GLSL 4.60 section 4.2.2, "Scoping": it "begins immediately
after the initializer if present"). In ``float scale = scale * 3.0;`` inside a nested block, the initializer
therefore reads the outer ``scale``. CrossGL keeps that rule, and WGSL, Rust and Mojo have it too. In C++, and so in
HLSL, MSL, CUDA, HIP, OpenCL C and Slang, the scope starts at the declarator (C++17 [basic.scope.pdecl]). The same text then reads the new, uninitialized
variable. DXC rejects it in the best case ("Instructions should not read uninitialized value"), and the Metal compiler
accepts it silently.

For those targets, :func:`separate_initializer_scopes` renames each local whose initializer names the variable it
declares to a fresh name, together with every later use of the declaration in its scope. Programs imported from C++
sources never take this path in practice; the pass applies only to the other sources.

HLSL has no pointers: output keeps the offset of a pointer ``k`` in a variable ``k_offset``, and writes ``++k`` as
``k_offset += 1``. :func:`separate_local_names` renames a local that hides a pointer of that name, such as the counter
of ``for (short k = 0; k < 4; ++k)`` in a kernel with a parameter ``device float* k``, whose increments moved the
pointer instead. In WGSL it renames a local that hides an ``inout`` parameter, which is a pointer there.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions

__all__ = [
    "CXX_SCOPED_TARGETS",
    "FreeReads",
    "FreshNames",
    "ScopedRenamer",
    "declared_names",
    "read_names",
    "separate_initializer_scopes",
    "separate_local_names",
    "separate_pointer_names",
]

CXX_SCOPED_TARGETS = frozenset(
    {
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "metal",
        "cuda",
        "hip",
        "opencl",
        "slang",
    }
)
# SPIR-V has no scopes, but its generator declares the variable before it computes the value.
_RENAMED_TARGETS = CXX_SCOPED_TARGETS | {"spirv", "vulkan"}
_HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_WGSL_TARGETS = frozenset({"wgsl", "webgpu"})
# The sources whose locals start after their initializer, as in GLSL.
_GLSL_SCOPED_SOURCES = frozenset(
    {"opengl", "glsl", "cgl", "crossgl", "mojo", "rust", "wgsl", ""}
)
_SKIPPED = frozenset({"parent", "annotations", "source_location", "expression_type"})
_CALLEE_FIELDS = frozenset({"function", "name"})
_CHILD_VALUES = (A.ASTNode, list, A.StageMap)


def _children(node):
    """Snapshot the fields of ``node`` that can hold nodes, each distinct object once.

    A node keeps some children under two field names (``FunctionCallNode.arguments`` and ``args``,
    ``AssignmentNode.target`` and ``left``); including both would make every walk visit them twice, which doubles
    the work with every level of nested calls.
    """
    # Most nodes have at most two distinct children, often under several
    # names. Only larger nodes need an identity set.
    children = []
    first = second = None
    seen = None
    call = isinstance(node, A.FunctionCallNode)
    for field, value in node.__dict__.items():
        if value is None or type(value) is str:
            continue
        if field in _SKIPPED:
            continue
        # A function's name is no variable, but the receiver of ``values.length()`` is one.
        if (
            call
            and field in _CALLEE_FIELDS
            and not isinstance(value, A.MemberAccessNode)
        ):
            continue
        if not isinstance(value, _CHILD_VALUES):
            continue
        if first is None:
            first = value
        elif value is first:
            continue
        elif second is None:
            second = value
        elif value is second:
            continue
        else:
            if seen is None:
                seen = set()
            key = id(value)
            if key in seen:
                continue
            seen.add(key)
        children.append(value)
    return children


def read_names(node):
    """Identifier names read under ``node``."""
    return _names(node, reads=True, declarations=False)


def declared_names(program, *, include_reads=False):
    """Variable and parameter names under ``program``, optionally including identifier reads."""
    return _names(program, reads=include_reads, declarations=True)


def _names(node, *, reads, declarations):
    """Gather names in one walk when both declarations and uses must stay reserved."""
    names = set()
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, A.StageMap):
            stack.extend(item.values())
        elif isinstance(item, A.ASTNode):
            if (
                reads
                and isinstance(item, A.IdentifierNode)
                and isinstance(item.name, str)
            ):
                names.add(item.name)
                # The read stops at the identifier. A declaration attached to it
                # still reserves its own names, but its initializer is not a read here.
                if declarations:
                    for child in _children(item):
                        names.update(declared_names(child))
                continue
            if (
                declarations
                and isinstance(item, (A.VariableNode, A.ParameterNode))
                and isinstance(item.name, str)
            ):
                names.add(item.name)
            stack.extend(_children(item))
    return names


def _hazard(node) -> bool:
    """Whether ``node`` declares a local whose initializer reads the name it declares."""
    value = node.initial_value
    return value is not None and node.name in read_names(value)


def _has_hazard(roots) -> bool:
    """Whether any declaration under ``roots`` is a hazard.

    The walk reaches every declaration :class:`ScopedRenamer` visits, so without a hazard the renamer would change
    nothing, and the pass can skip its walk over the whole program and its recursive walk of every body.
    """
    stack = list(roots)
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, A.ASTNode) and not isinstance(item, A.IdentifierNode):
            if isinstance(item, A.VariableNode) and _hazard(item):
                return True
            stack.extend(
                child
                for child in _children(item)
                if isinstance(child, (list, A.ASTNode))
            )
    return False


class ScopedRenamer:
    """Renames the declarations that ``is_renamed`` picks, with every later use in their scopes, to names not in
    ``taken``."""

    def __init__(self, taken, is_renamed):
        self.taken = taken
        self.is_renamed = is_renamed
        self.count = 0

    def fresh(self, name):
        index = 1
        while f"{name}_{index}" in self.taken:
            index += 1
        fresh = f"{name}_{index}"
        self.taken.add(fresh)
        return fresh

    def statements(self, items, renames):
        """Walk ``items`` in order, in a scope of their own; ``renames`` maps visible names to new names."""
        renames = dict(renames)
        for item in items:
            if isinstance(item, A.VariableNode):
                self.declaration(item, renames)
            else:
                self.visit(item, renames)

    def declaration(self, node, renames):
        """``node`` declares a name in the scope ``renames`` describes, which it updates."""
        renamed = self.is_renamed(node)
        self.visit(node.initial_value, renames)
        self.visit(getattr(node, "var_type", None), renames)
        if renamed:
            renames[node.name] = node.name = self.fresh(node.name)
            self.count += 1
        else:
            renames.pop(node.name, None)

    def binding(self, node, scope):
        """The loop ``node`` declares its binding in ``scope``, which hides an outer variable of that name."""
        scope.pop(node.pattern, None)

    def visit(self, node, renames):
        if isinstance(node, list):
            for item in node:
                self.visit(item, renames)
            return
        if not isinstance(node, A.ASTNode):
            return
        if isinstance(node, A.IdentifierNode):
            if node.name in renames:
                node.name = renames[node.name]
            return
        if isinstance(node, A.BlockNode):
            self.statements(node.statements or [], renames)
            return
        if isinstance(node, A.VariableNode):
            # A declaration in a position of its own (a for-init, a condition) scopes to that statement.
            self.declaration(node, dict(renames))
            return
        if isinstance(node, A.ForNode):
            scope = dict(renames)
            for first in node.init if isinstance(node.init, list) else [node.init]:
                if isinstance(first, A.VariableNode):
                    self.declaration(first, scope)
                else:
                    self.visit(first, scope)
            for field in ("condition", "update", "body"):
                self.visit(getattr(node, field, None), scope)
            return
        if isinstance(node, A.ForInNode):
            self.visit(node.iterable, renames)
            scope = dict(renames)
            self.binding(node, scope)
            self.visit(node.body, scope)
            return
        for child in _children(node):
            if isinstance(child, list):
                if any(isinstance(c, A.VariableNode) for c in child):
                    self.statements(child, renames)
                else:
                    self.visit(child, renames)
            elif isinstance(child, A.ASTNode):
                self.visit(child, renames)


class FreeReads(ScopedRenamer):
    """Find free variable reads, respecting local declarations and keeping called functions intact."""

    def __init__(self, function, aliases):
        super().__init__(set(), lambda _: False)
        self.reads = {}
        names = set(aliases) - {p.name for p in function.parameters or []}
        if names:
            self.visit(function.body, dict.fromkeys(names))

    def visit(self, node, renames):
        if isinstance(node, A.IdentifierNode) and node.name in renames:
            self.reads.setdefault(node.name, []).append(node)
        else:
            super().visit(node, renames)


def separate_local_names(program, source, target) -> None:
    """Rename the locals that ``target`` would confuse with another variable of the same name."""
    separate_initializer_scopes(program, source, target)
    if not isinstance(program, A.ShaderNode):
        return
    if str(target or "").lower() in _HLSL_TARGETS:
        separate_pointer_names(program, _is_pointer_or_buffer, passed_arrays=True)
    if str(target or "").lower() in _WGSL_TARGETS:
        _separate_reference_names(program)


def _separate_reference_names(program) -> None:
    """Rename the locals that hide an ``inout`` parameter, whose uses WGSL writes as ``*name``."""
    names = None
    for function in iter_functions(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        references = {
            parameter.name
            for parameter in function.parameters or []
            if {"inout", "out"} & {str(q).lower() for q in parameter.qualifiers or []}
        }
        if references and references & declared_names(function.body):
            names = names or FreshNames(program)
            names.hide(function.body, *references)


class BindingRenamer(ScopedRenamer):
    """Renames the bindings of ``for ... in`` loops as well as variables."""

    def binding(self, node, scope):
        if self.is_renamed(A.VariableNode(node.pattern, node.binding_type)):
            scope[node.pattern] = node.pattern = self.fresh(node.pattern)
        else:
            scope.pop(node.pattern, None)


class FreshNames:
    """Names that no declaration or read of ``program`` uses."""

    def __init__(self, program):
        self.taken = declared_names(program, include_reads=True)

    def fresh(self, stem):
        name, index = stem, 1
        while name in self.taken:
            name, index = f"{stem}_{index}", index + 1
        self.taken.add(name)
        return name

    def hide(self, block, *names):
        """Rename the declarations of ``names`` under ``block``, so that each read of one there is of the outer."""
        renamer = BindingRenamer(self.taken, lambda node: node.name in names)
        renamer.statements(block.statements, {})


def separate_initializer_scopes(program, source, target) -> int:
    """Rename locals whose initializer reads an outer variable of the same name; returns how many."""
    if str(target or "").lower() not in _RENAMED_TARGETS:
        return 0
    if str(source or "").lower() not in _GLSL_SCOPED_SOURCES:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    bodies = []
    for function in iter_functions(program):
        body = getattr(function, "body", None)
        if isinstance(body, A.BlockNode):
            bodies.append(body.statements or [])
        elif isinstance(body, list):
            bodies.append(body)
    if not _has_hazard(bodies):
        return 0
    renamer = ScopedRenamer(declared_names(program, include_reads=True), _hazard)
    for statements in bodies:
        renamer.statements(statements, {})
    return renamer.count


def _repeats(names, declared):
    """A predicate for declarations of ``names`` other than the first one of each."""
    declared = set(declared)

    def is_repeated(node):
        first = node.name not in declared
        declared.add(node.name)
        return node.name in names and not first

    return is_repeated


def _unlike_arrays(function):
    """The names of arrays that ``function`` passes to calls and declares with several types."""
    types = {}
    for node in function.body.walk():
        if isinstance(node, A.VariableNode) and isinstance(node.var_type, A.ArrayType):
            types.setdefault(node.name, set()).add(repr(node.var_type))
    names = {name for name, found in types.items() if len(found) > 1}
    if not names:
        return names
    return names & {
        argument.name
        for node in function.body.walk()
        if isinstance(node, A.FunctionCallNode)
        for argument in node.arguments or []
        if isinstance(argument, A.IdentifierNode)
    }


def separate_pointer_names(program, is_pointer=None, passed_arrays=False) -> None:
    """Give the locals of a function that share a name with one of its pointers names of their own.

    ``device float* k`` and the ``short k`` of a loop, or the ``p`` of two blocks, then have one type each. So have the
    ``threadgroup`` arrays of two blocks, which are two pieces of memory. ``is_pointer`` tells the types that count as
    pointers. Without it, arrays of two types with one name, whose first elements two calls point at, are named apart too.
    With ``passed_arrays``, so are arrays of several types that calls take.
    """
    arrays = is_pointer is None
    is_pointer = is_pointer or _is_pointer
    taken = None
    for function in iter_functions(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        parameters = [p.name for p in function.parameters or []]
        types = {}
        shared = set()
        for parameter in function.parameters or []:
            types.setdefault(parameter.name, []).append(parameter.param_type)
        for node in function.body.walk():
            if isinstance(node, A.VariableNode):
                types.setdefault(node.name, []).append(node.var_type)
                if _is_shared(node):
                    shared.add(node.name)
        names = {
            name
            for name, found in types.items()
            if len(found) > 1
            and (
                name in shared
                or any(map(is_pointer, found))
                or (arrays and _are_other_arrays(found))
            )
        }
        if passed_arrays:
            names |= _unlike_arrays(function)
        if names:
            if taken is None:
                taken = declared_names(program, include_reads=True)
            renamer = ScopedRenamer(taken, _repeats(names, parameters))
            renamer.statements(function.body.statements or [], {})


def _are_other_arrays(types):
    """Whether one of ``types`` is an array and another one of them a type of its own."""
    return any(isinstance(node, A.ArrayType) for node in types) and (
        len({repr(node) for node in types}) > 1
    )


def _is_pointer(node):
    if isinstance(node, A.ReferenceType):
        node = node.referenced_type
    return isinstance(node, A.PointerType)


def _is_shared(variable):
    return any(
        str(getattr(qualifier, "name", qualifier)).lower()
        in ("threadgroup", "workgroup", "groupshared")
        for qualifier in variable.qualifiers or []
    )


def _is_pointer_or_buffer(node):
    """Whether ``node`` is a pointer, or the buffer that the pointer parameter of a Metal kernel becomes."""
    return _is_pointer(node) or getattr(node, "name", None) in (
        "StructuredBuffer",
        "RWStructuredBuffer",
    )

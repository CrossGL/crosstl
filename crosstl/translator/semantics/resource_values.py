"""Structures of textures and samplers that functions build, pass on and return, written without those members.

Metal and HLSL let a value hold a texture. MaterialX, which writes the Metal shaders of many 3D tools, declares::

    struct MetalTexture { texture2d<float> tex; sampler s; };
    float4 texture(MetalTexture t, float2 uv) { return t.tex.sample(t.s, uv); }
    struct GlobalContext { GlobalContext(MetalTexture i, float k) : i(i), k(k) {} MetalTexture i; float k; ... };
    fragment float4 f(texture2d<float> img [[texture(0)]], sampler s [[sampler(0)]], ...) {
      GlobalContext ctx {MetalTexture{img, s}, 2.0};
      return ctx.run();
    }

GLSL, SPIR-V and WGSL have no such values: a resource is a declaration of the module, or a parameter that stands for
one. :func:`pass_resources_beside_values` therefore follows each such member to the resource it was built from::

    float4 texture(texture2D t_tex, sampler t_s, float2 uv) { return sample(t_tex, t_s, uv); }
    struct GlobalContext { float k; };
    ... GlobalContext ctx = GlobalContext(2.0); return run(ctx, img, s);

* A local structure keeps its other members. One without any disappears, and so does its type.
* A parameter becomes the rest of the structure and one parameter for each resource that the function uses.
* What a function returns is known at its call, because it names the function's parameters and the program's resources.

The member must name the same resource wherever it is read. ``Image i = a; if (lit) { i = b; }`` is refused, because
no target of this pass can choose a texture while the program runs. Structures that a uniform, a buffer or an entry
point has, and those in arrays, are left to :mod:`.opaque_structs`.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from .constant_reference_layouts import stage_entry_ids
from .hub_types import call_name, iter_functions, iter_structs
from .intrinsic_named_functions import RESOURCE_BUILTIN_NAMES
from .opaque_structs import (
    OpaqueStructUnsupportedError,
    _is_opaque,
    _split,
    _type_name,
)
from .rewrite import child_slot_list, child_values, clone, get_child, is_pure, set_child

__all__ = ["TARGETS", "pass_resources_beside_values"]

TARGETS = frozenset(
    {
        "directx",
        "essl",
        "gles",
        "glsl",
        "hlsl",
        "opengl",
        "slang",
        "spirv",
        "vulkan",
        "wgsl",
    }
)
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


class _Unknown(Exception):
    """A resource that this pass cannot follow."""

    function = None  # the name of the function that uses it


class _Value:
    """A variable of a structure with resources: which resource each path of members names."""

    def __init__(self, struct, resources=None):
        self.struct = struct
        self.resources = resources or {}


class _Function:
    """What the callers of a rewritten function need to know."""

    def __init__(self, node, structs):
        self.node = node
        self.structs = structs  # position of a parameter -> the name of its structure
        self.parameters = {}  # position -> {path: the name of the new parameter}
        self.used = {}  # position -> the paths that the function uses
        self.returned = None  # the name of the structure it returns
        self.resources = {}  # path -> the resource that the returned value names
        self.name = node.name
        self.original = [parameter.name for parameter in node.parameters or []]
        self.key = (node.name, len(self.original), tuple(sorted(structs.items())))


def _type_words(type_node):
    return set(_IDENTIFIER.findall(str(type_node)))


class _Splitter:
    def __init__(self, program):
        self.program = program
        self.nodes = {
            struct.name: struct
            for struct in iter_structs(program)
            if isinstance(struct, A.StructNode)
        }
        self.members = {
            name: [m for m in node.members or [] if hasattr(m, "member_type")]
            for name, node in self.nodes.items()
        }
        self.paths = {}
        for name in self.nodes:
            self._find_paths(name, ())
        self.structs = {name for name, paths in self.paths.items() if paths}
        self.functions = []
        if self.structs:
            self.functions = list({id(f): f for f in iter_functions(program)}.values())
            self.structs -= self._shared_structs()

    def _find_paths(self, name, active):
        """``{path: member}`` for the resources in the structure ``name``."""
        if name in self.paths or name in active:
            return self.paths.get(name, {})
        found = {}
        for member in self.members[name]:
            base, sizes = _split(member.member_type)
            if _is_opaque(base):
                found[(member.name,)] = member
            elif not sizes and _type_name(base) in self.nodes:
                nested = self._find_paths(_type_name(base), (*active, name))
                found |= {(member.name, *path): m for path, m in nested.items()}
        self.paths[name] = found
        return found

    def _shared_structs(self):
        """The structures that a declaration outside functions or an entry point has, with those around and in them."""
        outside = set()
        for node in _outer_declarations(self.program):
            outside |= _type_words(node)
        entries = stage_entry_ids(self.program)
        for function in self.functions:
            if id(function) in entries:
                outside |= _type_words(function.return_type)
                for parameter in function.parameters or []:
                    outside |= _type_words(parameter.param_type)
        shared = self.structs & outside
        # Arrays of these, pointers to them and members of other forms have no single resource.
        for name, members in self.members.items():
            for member in members:
                words = _type_words(member.member_type) & self.structs
                if words and _type_name(member.member_type) not in words:
                    shared |= words | ({name} & self.structs)
        while True:
            around = {
                name
                for name in self.structs - shared
                for member in self.members[name]
                if _type_name(member.member_type) in shared
            }
            inside = {
                _type_name(member.member_type)
                for name in shared
                for member in self.members[name]
            }
            more = (around | (inside & self.structs)) - shared
            if not more:
                return shared
            shared |= more

    # What the program declares -----------------------------------------------------------------------------------

    def struct_of(self, type_node):
        """The structure that ``type_node`` names, or ``None`` for a type without resources."""
        name = _type_name(type_node)
        if name in self.structs and not isinstance(
            type_node, (A.ArrayType, A.PointerType, A.ReferenceType)
        ):
            return name
        if _type_words(type_node) & self.structs:
            raise _Unknown
        return None

    def has_data(self, name):
        """Whether the structure ``name`` has members other than resources."""
        return any(self._keeps(member) for member in self.members[name])

    def _keeps(self, member):
        base, _sizes = _split(member.member_type)
        if _is_opaque(base):
            return False
        return _type_name(base) not in self.structs or self.has_data(_type_name(base))

    def member(self, struct, name):
        return next((m for m in self.members[struct] if m.name == name), None)

    def unique(self, name, taken=()):
        """``name``, or one like it that the program does not have. ``taken`` holds more names of one function."""
        while name in self.taken or name in taken:
            name += "_"
        return name

    # The program -------------------------------------------------------------------------------------------------

    def concerns(self):
        """Whether a function handles a value of one of the structures."""
        return bool(self.structs) and any(
            _type_words(function.return_type) & self.structs
            or any(
                _type_words(parameter.param_type) & self.structs
                for parameter in function.parameters or []
            )
            or _mentions(function.body, self.structs)
            for function in self.functions
        )

    def run(self):
        self.taken = _names(self.program)
        self.groups = {}
        for function in self.functions:
            structs = {
                position: struct
                for position, parameter in enumerate(function.parameters or [])
                if (struct := self.struct_of(parameter.param_type)) is not None
            }
            entry = _Function(function, structs)
            entry.returned = self.struct_of(function.return_type)
            self.groups.setdefault(entry.key, []).append(entry)
        self.returning = {}
        for (name, count, _structs), entries in self.groups.items():
            for entry in entries:
                found = self.returning.setdefault((name, count), entry.returned)
                if found != entry.returned:
                    raise _Unknown
        for (name, _count, structs), entries in self.groups.items():
            if structs and name in RESOURCE_BUILTIN_NAMES:
                # `texture(MetalTexture, float2)` would have the parameters of the built-in function.
                name = self.unique(f"{name}_{'_'.join(dict(structs).values())}")
                self.taken.add(name)
                for entry in entries:
                    entry.name = name
        self.done, self.active, self.recursive = set(), set(), set()
        for key in list(self.groups):
            self.rewrite_group(key)
        for name in self.structs:
            node = self.nodes[name]
            node.members = [
                m
                for m in node.members
                if not hasattr(m, "member_type") or self._keeps(m)
            ]
        empty = {name for name in self.structs if not node_members(self.nodes[name])}
        _drop_structs(self.program, empty)

    def rewrite_group(self, key):
        """Rewrite the functions of one name, number of arguments and structures, after those that they call."""
        if key in self.done:
            return
        entries = self.groups[key]
        if key in self.active:
            # One overload calls another, or itself: all of them take every resource.
            if entries[0].returned is not None:
                raise _Unknown
            self.recursive.add(key)
            for entry in entries:
                entry.used = {at: self.paths[struct] for at, struct in key[2]}
            return
        self.active.add(key)
        for entry in entries:
            try:
                _FunctionSplitter(self, entry).run()
            except _Unknown as unknown:
                unknown.function = unknown.function or entry.node.name
                raise
        if key[2]:
            for position, struct in key[2]:
                used = self.paths[struct]
                if key not in self.recursive:
                    used = set().union(*(e.used.get(position, ()) for e in entries))
                for entry in entries:
                    entry.used[position] = [
                        path for path in self.paths[struct] if path in used
                    ]
            for entry in entries:
                entry.node.name = entry.name
                self.write_parameters(entry)
        for entry in entries:
            if entry.returned is not None and not self.has_data(entry.returned):
                entry.node.return_type = A.PrimitiveType("void")
        self.active.discard(key)
        self.done.add(key)

    def write_parameters(self, entry):
        parameters = []
        for position, parameter in enumerate(entry.node.parameters):
            struct = entry.structs.get(position)
            if struct is None or self.has_data(struct):
                parameters.append(parameter)
            if struct is None:
                continue
            for path in entry.used[position]:
                member = self.paths[struct][path]
                resource = A.ParameterNode(
                    entry.parameters[position][path],
                    clone(member.member_type),
                    attributes=[
                        a
                        for a in member.attributes or []
                        if str(a.name).lower() not in _BINDINGS
                    ],
                )
                parameters.append(resource)
        entry.node.parameters = parameters
        if hasattr(entry.node, "params"):
            entry.node.params = parameters


# Where a member is bound says nothing about the parameter that stands for it.
_BINDINGS = frozenset({"binding", "id", "register", "sampler", "set", "texture"})


def node_members(node):
    return [m for m in node.members or [] if hasattr(m, "member_type")]


def _outer_declarations(program):
    """The types of what ``program`` declares outside its functions."""
    stages = getattr(program, "stages", None) or {}
    stages = list(stages.values()) if isinstance(stages, dict) else list(stages)
    for variable in getattr(program, "global_variables", None) or []:
        yield getattr(variable, "var_type", None)
    for stage in stages:
        for variable in getattr(stage, "local_variables", None) or []:
            yield getattr(variable, "var_type", None)
    blocks = list(getattr(program, "cbuffers", None) or [])
    for stage in stages:
        blocks += getattr(stage, "local_cbuffers", None) or []
    for block in blocks:
        for member in block.members or []:
            yield getattr(member, "member_type", getattr(member, "var_type", None))


def _mentions(node, structs):
    """Whether ``node`` declares or builds a value of one of ``structs``."""
    if node is None:
        return False
    stack = list(node) if isinstance(node, list) else [node]
    while stack:
        node = stack.pop()
        if isinstance(node, A.VariableNode) and _type_words(node.var_type) & structs:
            return True
        if isinstance(node, A.FunctionCallNode) and call_name(node) in structs:
            return True
        if (
            isinstance(node, A.ConstructorNode)
            and _type_name(node.constructor_type) in structs
        ):
            return True
        stack.extend(child_values(node))
    return False


def _names(program):
    names = {struct.name for struct in iter_structs(program)}
    stack = [program]
    while stack:
        node = stack.pop()
        name = getattr(node, "name", None)
        if isinstance(name, str):
            names.add(name)
        stack.extend(child_values(node))
    return names


def _drop_structs(program, names):
    if not names:
        return
    program.structs = [s for s in program.structs or [] if s.name not in names]
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        if getattr(stage, "local_structs", None):
            stage.local_structs = [
                s for s in stage.local_structs if s.name not in names
            ]


def _is_resource_name(expr):
    """Whether ``expr`` names one resource wherever it is written: a name, its members and literal elements."""
    while True:
        if isinstance(expr, A.IdentifierNode):
            return True
        if isinstance(expr, A.MemberAccessNode):
            expr = expr.object_expr
        elif isinstance(expr, A.ArrayAccessNode) and isinstance(
            expr.index_expr, A.LiteralNode
        ):
            expr = expr.array_expr
        else:
            return False


def _root(expr):
    while not isinstance(expr, A.IdentifierNode):
        expr = (
            expr.object_expr
            if isinstance(expr, A.MemberAccessNode)
            else expr.array_expr
        )
    return expr


def _with_root(expr, root):
    """``expr`` with ``root`` in place of the name that it starts with."""
    if isinstance(expr, A.IdentifierNode):
        return clone(root)
    field = "object_expr" if isinstance(expr, A.MemberAccessNode) else "array_expr"
    set_child(expr, field, None, _with_root(getattr(expr, field), root))
    return expr


def _same(left, right):
    return repr(_steps(left)) == repr(_steps(right))


def _steps(expr):
    steps = []
    while not isinstance(expr, A.IdentifierNode):
        if isinstance(expr, A.MemberAccessNode):
            steps.append(expr.member)
            expr = expr.object_expr
        else:
            steps.append(str(expr.index_expr.value))
            expr = expr.array_expr
    return [*steps, expr.name]


class _FunctionSplitter:
    """Rewrites one function."""

    def __init__(self, splitter, entry):
        self.splitter = splitter
        self.entry = entry
        self.function = entry.node
        self.resource_parameters = {}  # new name -> (position, path)
        self.locals = {}  # names declared in the body -> how often
        self.written = set()  # names that an assignment in the body writes

    def run(self):
        entry, function = self.entry, self.function
        scope = {}
        for position, parameter in enumerate(function.parameters or []):
            struct = entry.structs.get(position)
            if struct is None:
                scope[parameter.name] = None
                continue
            names = {}
            for path in self.splitter.paths[struct]:
                name = f"{parameter.name}_{'_'.join(path)}"
                names[path] = self.splitter.unique(name, self.resource_parameters)
                self.resource_parameters[names[path]] = (position, path)
            entry.parameters[position] = names
            entry.used.setdefault(position, set())
            scope[parameter.name] = _Value(
                struct, {path: A.IdentifierNode(name) for path, name in names.items()}
            )
        self.own = set(scope)
        body = function.body
        if isinstance(body, A.BlockNode):
            self.count_locals(body)
            body.statements = self.statements(body.statements or [], scope)
        elif isinstance(body, list):
            for statement in body:
                self.count_locals(statement)
            function.body = self.statements(body, scope)

    def count_locals(self, node):
        stack = [node]
        while stack:
            node = stack.pop()
            if isinstance(node, A.VariableNode):
                self.locals[node.name] = self.locals.get(node.name, 0) + 1
            elif isinstance(node, A.AssignmentNode):
                if isinstance(node.target, A.IdentifierNode):
                    self.written.add(node.target.name)
            stack.extend(child_values(node))

    # Resources -----------------------------------------------------------------------------------------------------

    def resource(self, expr, scope):
        """The resource that ``expr``, the value of a resource member, names wherever the function reads it."""
        kind, value = self.classify(expr, scope)
        if kind == "resource":
            return value
        if kind is not None or not _is_resource_name(expr):
            raise _Unknown
        name = _root(expr).name
        is_local = name in scope and name not in self.own
        # Another local of this name could hide it where the member is read.
        if name in self.written or self.locals.get(name, 0) > is_local:
            raise _Unknown
        return expr

    def bind(self, value, path, resource):
        known = value.resources.get(path)
        if known is not None and not _same(known, resource):
            raise _Unknown
        value.resources[path] = resource

    def bind_all(self, value, prefix, resources):
        for path, resource in resources.items():
            self.bind(value, (*prefix, *path), resource)

    def emit(self, resource, scope):
        """``resource`` where it is read."""
        name = _root(resource).name
        if name in self.locals and name not in scope:
            raise _Unknown  # the block that declares it has ended
        place = self.resource_parameters.get(name)
        if place is not None:
            position, path = place
            used = self.entry.used[position]
            if isinstance(used, set):
                used.add(path)
        return clone(resource)

    # Expressions with resources ------------------------------------------------------------------------------------

    def copied(self, expr, scope):
        """What the copy ``Image(image)`` copies, or ``expr`` itself."""
        while isinstance(expr, A.FunctionCallNode) and len(expr.arguments or []) == 1:
            struct, argument = call_name(expr), expr.arguments[0]
            if struct not in self.splitter.structs:
                break
            kind, found = self.classify(argument, scope)
            if (found[2] if kind == "value" else found) != struct:
                break
            expr = argument
        return expr

    def classify(self, expr, scope):
        """What ``expr`` is: ``("value", (variable, path, structure))`` for a variable or a member of one that holds
        resources, ``("resource", name)`` for a resource member, ``("build", structure)`` and ``("call", structure)``
        for expressions that make such a value, and ``(None, None)`` for all others."""
        splitter = self.splitter
        expr = self.copied(expr, scope)
        if isinstance(expr, A.IdentifierNode):
            value = scope.get(expr.name)
            return (
                ("value", (value, (), value.struct))
                if isinstance(value, _Value)
                else (None, None)
            )
        if isinstance(expr, A.MemberAccessNode):
            kind, found = self.classify(expr.object_expr, scope)
            if kind is None or kind == "resource":
                return None, None
            struct = found[2] if kind == "value" else found
            member = splitter.member(struct, expr.member)
            if member is None:
                raise _Unknown
            base, sizes = _split(member.member_type)
            opaque = _is_opaque(base)
            if not opaque and (sizes or _type_name(base) not in splitter.structs):
                return None, None
            if kind != "value":
                resources = self.resources(expr.object_expr, scope)
                if opaque and is_pure(expr.object_expr):
                    return "resource", self.known(resources, (expr.member,))
                raise _Unknown
            value, path, _struct = found
            path = (*path, expr.member)
            if opaque:
                return "resource", self.known(value.resources, path)
            return "value", (value, path, _type_name(base))
        if isinstance(expr, A.ConstructorNode):
            name = _type_name(expr.constructor_type)
            return ("build", name) if name in splitter.structs else (None, None)
        if isinstance(expr, A.FunctionCallNode):
            name = call_name(expr)
            if name in splitter.structs:
                return "build", name
            struct = splitter.returning.get((name, len(expr.arguments or [])))
            return ("call", struct) if struct else (None, None)
        return None, None

    @staticmethod
    def known(resources, path):
        if path not in resources:
            raise _Unknown  # never written, or written after it is read
        return resources[path]

    def resources(self, expr, scope):
        """``{path: resource}`` of an expression whose value holds resources."""
        expr = self.copied(expr, scope)
        kind, found = self.classify(expr, scope)
        if kind == "value":
            value, prefix, _struct = found
            length = len(prefix)
            return {
                path[length:]: resource
                for path, resource in value.resources.items()
                if path[:length] == prefix
            }
        if kind == "build":
            resources = {}
            if getattr(expr, "named_arguments", None):
                raise _Unknown
            for member, argument in zip(
                self.splitter.members[found], expr.arguments or []
            ):
                self.add_member(resources, member, argument, scope)
            return resources
        if kind == "call":
            entry = self.callee(expr, scope)
            self.splitter.rewrite_group(entry.key)
            given = {}
            for position, argument in enumerate(expr.arguments or []):
                if position not in entry.structs:
                    given[entry.original[position]] = (argument, scope)
                    continue
                held = self.resources(argument, scope)
                for path, name in entry.parameters[position].items():
                    given[name] = (held.get(path), None)
            return {
                path: self.at_call(resource, given)
                for path, resource in entry.resources.items()
            }
        raise _Unknown

    def add_member(self, resources, member, argument, scope):
        base, sizes = _split(member.member_type)
        if _is_opaque(base):
            resources[(member.name,)] = self.resource(argument, scope)
        elif not sizes and _type_name(base) in self.splitter.structs:
            argument = _as_built(argument, _type_name(base))
            for path, resource in self.resources(argument, scope).items():
                resources[(member.name, *path)] = resource

    def at_call(self, resource, given):
        """A resource that a function returns, in the names of its caller."""
        root = _root(resource)
        if root.name not in given:
            return resource
        named, scope = given[root.name]
        if named is None:
            raise _Unknown
        if scope is not None:
            named = self.resource(named, scope)
        return _with_root(clone(resource), named)

    def callee(self, call, scope):
        """The function of the program that ``call`` calls, or ``None`` where no argument holds resources."""
        arguments = list(call.arguments or [])
        structs = {}
        for position, argument in enumerate(arguments):
            kind, found = self.classify(argument, scope)
            if kind == "value":
                structs[position] = found[2]
            elif kind in ("build", "call"):
                structs[position] = found
        name = call_name(call)
        key = (name, len(arguments), tuple(sorted(structs.items())))
        entries = [
            e for e in self.splitter.groups.get(key, ()) if e.node.body is not None
        ]
        if not entries:
            if structs:
                raise _Unknown
            return None
        if len(entries) > 1 and entries[0].returned:
            raise _Unknown  # which one was called decides what the value holds
        return entries[0]

    # Statements ----------------------------------------------------------------------------------------------------

    def statements(self, statements, scope):
        result = []
        for statement in statements:
            result.extend(self.statement(statement, scope))
        return result

    def statement(self, node, scope):
        """The statements that take the place of ``node``."""
        splitter = self.splitter
        if isinstance(node, A.VariableNode):
            struct = splitter.struct_of(node.var_type)
            if struct is None:
                if node.initial_value is not None:
                    node.initial_value = self.expression(node.initial_value, scope)
                scope[node.name] = None
                return [node]
            value = _Value(struct)
            initial = node.initial_value
            if initial is None:
                scope[node.name] = value
                return [node] if splitter.has_data(struct) else []
            initial = _as_built(initial, struct)
            self.bind_all(value, (), self.resources(initial, scope))
            data = self.data(initial, scope)
            scope[node.name] = value
            if splitter.has_data(struct):
                node.initial_value = data
                return [node]
            return [] if data is None else [A.ExpressionStatementNode(data)]
        assignment = node
        if isinstance(node, A.ExpressionStatementNode):
            assignment = node.expression
        if isinstance(assignment, A.AssignmentNode):
            kept = self.assignment(assignment, scope)
            if kept is True:
                return [node]
            return [] if kept is None else [A.ExpressionStatementNode(kept)]
        if isinstance(node, A.BlockNode):
            node.statements = self.statements(node.statements or [], dict(scope))
            return [node]
        if isinstance(node, A.ReturnNode) and self.entry.returned is not None:
            return self.returned(node, scope)
        if isinstance(node, A.ExpressionNode):
            return [self.expression(node, scope)]
        inner = dict(scope)
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ExpressionNode):
                set_child(node, field, key, self.expression(child, inner))
                continue
            written = self.statement(child, inner)
            if len(written) == 1:
                set_child(node, field, key, written[0])
            else:
                set_child(node, field, key, A.BlockNode(written))
        return [node]

    def assignment(self, node, scope):
        """Rewrite an assignment. ``True`` keeps it, ``None`` drops it, and an expression takes its place."""
        place = self.place(node.target, scope)
        if place is None:
            for field in ("target", "value"):
                child = getattr(node, field)
                set_child(node, field, None, self.expression(child, scope))
            return True
        if str(getattr(node, "operator", "=")) != "=":
            raise _Unknown
        value, path, struct = place
        if any(value is scope.get(name) for name in self.own):
            raise _Unknown  # the caller's value would change
        if struct is None:
            self.bind(value, path, self.resource(node.value, scope))
            return None
        given = _as_built(node.value, struct)
        self.bind_all(value, path, self.resources(given, scope))
        data = self.data(given, scope)
        if not self.splitter.has_data(struct):
            return data
        set_child(node, "value", None, data)
        return True

    def place(self, target, scope):
        """``(variable, path, structure)`` that an assignment writes, without the structure for a resource."""
        if isinstance(target, A.MemberAccessNode):
            kind, found = self.classify(target.object_expr, scope)
            if kind == "value":
                value, path, struct = found
                member = self.splitter.member(struct, target.member)
                if member is None:
                    raise _Unknown
                if _is_opaque(member.member_type):
                    return value, (*path, target.member), None
        kind, found = self.classify(target, scope)
        return found if kind == "value" else None

    def returned(self, node, scope):
        entry = self.entry
        if node.value is None:
            return [node]
        value = _as_built(node.value, entry.returned)
        resources = self.resources(value, scope)
        for path, resource in resources.items():
            name = _root(resource).name
            if name in self.locals:
                raise _Unknown  # a sampler that the function declares
            if path in entry.resources and not _same(entry.resources[path], resource):
                raise _Unknown
            entry.resources[path] = resource
        node.value = self.data(value, scope)
        if self.splitter.has_data(entry.returned):
            return [node]
        before = [] if node.value is None else [A.ExpressionStatementNode(node.value)]
        node.value = None
        return [*before, node]

    # Expressions ---------------------------------------------------------------------------------------------------

    def data(self, expr, scope):
        """What is left of an expression that holds resources: ``None`` when nothing is, or a call to make first."""
        expr = self.copied(expr, scope)
        kind, found = self.classify(expr, scope)
        if kind == "value":
            return expr if self.splitter.has_data(found[2]) else None
        if kind == "call":
            return self.call(expr, scope)
        if kind != "build":
            raise _Unknown
        arguments = []
        for member, argument in zip(self.splitter.members[found], expr.arguments or []):
            base, sizes = _split(member.member_type)
            if _is_opaque(base):
                continue
            nested = _type_name(base)
            if sizes or nested not in self.splitter.structs:
                arguments.append(self.expression(argument, scope))
                continue
            left = self.data(_as_built(argument, nested), scope)
            if self.splitter.has_data(nested):
                arguments.append(left)
            elif left is not None:
                raise _Unknown  # a call that has to stay
        expr.arguments = arguments
        if hasattr(expr, "args"):
            expr.args = arguments
        return expr if self.splitter.has_data(found) else None

    def expression(self, expr, scope):
        """``expr``, whose own value holds no resources."""
        kind, found = self.classify(expr, scope)
        if kind == "resource":
            return self.emit(found, scope)
        if kind is not None:
            raise _Unknown
        if isinstance(expr, A.FunctionCallNode):
            return self.call(expr, scope)
        if isinstance(expr, A.MemberAccessNode):
            held = self.classify(expr.object_expr, scope)[0]
            if held is not None and held != "resource":
                set_child(expr, "object_expr", None, self.data(expr.object_expr, scope))
                return expr
        if isinstance(expr, A.LambdaNode):
            raise _Unknown
        for field, key in child_slot_list(expr):
            child = get_child(expr, field, key)
            set_child(expr, field, key, self.expression(child, scope))
        return expr

    def call(self, expr, scope):
        entry = self.callee(expr, scope)
        if entry is None or not entry.structs:
            for field, key in child_slot_list(expr):
                child = get_child(expr, field, key)
                set_child(expr, field, key, self.expression(child, scope))
            return expr
        self.splitter.rewrite_group(entry.key)
        arguments = []
        for position, argument in enumerate(expr.arguments):
            struct = entry.structs.get(position)
            if struct is None:
                arguments.append(self.expression(argument, scope))
                continue
            resources = {}
            if entry.used[position]:
                resources = self.resources(argument, scope)
            data = self.data(argument, scope)
            if self.splitter.has_data(struct):
                arguments.append(data)
            elif data is not None:
                raise _Unknown  # a call that has to stay
            for path in entry.used[position]:
                arguments.append(self.emit(self.known(resources, path), scope))
        expr.arguments = arguments
        if hasattr(expr, "args"):
            expr.args = arguments
        expr.function = A.IdentifierNode(entry.name)
        if hasattr(expr, "name"):
            expr.name = entry.name
        return expr


def _as_built(expr, struct):
    """``{a, b}`` as the structure that it initializes."""
    if isinstance(expr, A.ArrayLiteralNode):
        return A.FunctionCallNode(A.IdentifierNode(struct), list(expr.elements))
    return expr


def pass_resources_beside_values(program, target) -> None:
    """Take textures, samplers and other resources out of the structures that the functions of ``program`` handle."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    if not _Splitter(program).concerns():
        return
    changed = copy.deepcopy(program)
    try:
        _Splitter(changed).run()
    except _Unknown as unknown:
        raise OpaqueStructUnsupportedError(
            target,
            f"function '{unknown.function}' uses a struct whose textures or samplers are not the same ones each time",
        ) from None
    vars(program).update(vars(changed))

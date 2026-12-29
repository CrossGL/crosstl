"""Structures through which a Metal program hands its resources to its functions.

Metal has no global buffers or textures. A compiler that writes Metal from a language that has them, as slangc does,
puts them in a structure and gives each function a pointer to it::

    struct KernelContext { float device* values; texture2d<float> image; int count; };
    float read(uint i, KernelContext thread* context) { return context->values[i]; }

    thread KernelContext context;
    (&context)->values = values;
    out[i] = read(i, &context);

No target but Metal stores a buffer or a texture in a structure. HLSL and GLSL output spelled each such pointer as a
number that every access looked up, even where nothing read it, and textures were refused.
:func:`pass_context_resources` runs once over the parsed unit. It gives each function the resources that it uses as
parameters of their own, and takes them out of the structure::

    float read(uint i, KernelContext thread* context, float device* context_values) { return context_values[i]; }

    out[i] = read(i, &context, values);

A structure that held nothing else disappears. The values that are left, such as the program's global variables, stay.

That is the same program when a member is set once, by the function that declares the structure and before anything
else uses it. A structure that is used in another way than these, or a member that changes, is left as it is.
"""

from __future__ import annotations

import copy
import re
from collections import Counter

from .array_pointers import _nodes as nodes_of
from .MetalAst import (
    AssignmentNode,
    FunctionCallNode,
    MemberAccessNode,
    PostfixOpNode,
    StructNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = [
    "is_unary",
    "is_variable",
    "nodes_of",
    "pass_context_resources",
    "replace_nodes",
]

_SHARED_SPACES = frozenset({"device", "constant", "threadgroup"})
_RESOURCE = re.compile(
    r"(?:array<\s*)?(?:metal::)?(?:raytracing::)?"
    r"(?:texture\w*|depth\w*|sampler|\w*acceleration_structure|accelerationStructureEXT"
    r"|intersection_function_table)\b"
)
_WORD = re.compile(r"[A-Za-z_]\w*")


def is_variable(node, name=None):
    """Whether ``node`` reads a variable, the one called ``name`` if that is given."""
    return (
        isinstance(node, VariableNode)
        and not str(node.vtype or "").strip()
        and (name is None or node.name == name)
    )


def is_unary(node, operator):
    return isinstance(node, UnaryOpNode) and node.op == operator


def _is_resource(member):
    """Whether a structure's ``member`` is a pointer to memory that invocations share, a texture or a sampler."""
    declared = str(member.vtype or "").strip()
    if any(
        getattr(attribute, "name", None) != "raster_order_group"
        for attribute in getattr(member, "attributes", None) or []
    ):
        return False  # The host fills the member of an argument buffer.
    if declared.endswith("*"):
        return not declared[:-1].rstrip().endswith("*") and bool(
            _SHARED_SPACES & {str(q) for q in member.qualifiers or []}
        )
    return _RESOURCE.match(declared) is not None


class _Context:
    """A structure that may hold the program's resources, and where the functions have one."""

    def __init__(self, struct):
        self.struct = struct
        self.resources = {m.name: m for m in struct.members if _is_resource(m)}
        self.values = {}  # id(function) -> {variable: {member: the value it is set to}}
        self.parameters = {}  # id(function) -> the names of the parameters that are one
        self.needs = (
            {}
        )  # (id(function), parameter) -> members that it reads or passes on


class _Function:
    """The uses of the variables of one function."""

    def __init__(self, function):
        self.function = function
        self.nodes = list(nodes_of([function.params, function.body]))
        self.declared = Counter(
            node.name
            for node in self.nodes
            if isinstance(node, VariableNode) and str(node.vtype or "").strip()
        )
        self.changed = set()
        for node in self.nodes:
            target = None
            if isinstance(node, AssignmentNode):
                target = node.left
            elif isinstance(node, (UnaryOpNode, PostfixOpNode)) and node.op in {
                "++",
                "--",
                "&",
            }:
                target = node.operand
            if is_variable(target):
                self.changed.add(target.name)

    def keeps(self, value):
        """Whether ``value`` names the same resource in the whole function: a parameter, or the address of a variable."""
        if is_unary(value, "&"):
            return is_variable(value.operand) and self.declared[value.operand.name] == 1
        return (
            is_variable(value)
            and self.declared[value.name] == 1
            and value.name not in self.changed
            and any(p.name == value.name for p in self.function.params)
        )


def _named_structure(declared, names):
    """``(structure, suffix)`` of a type that is a structure, a pointer or a reference to one, else ``None``."""
    declared = str(declared or "").strip()
    suffix = declared[-1:] if declared[-1:] in {"*", "&"} else ""
    name = declared[: len(declared) - len(suffix)].strip().removeprefix("struct ")
    return (name, suffix) if name in names else None


class _Contexts:
    def __init__(self, ast):
        self.ast = ast
        self.functions = list(ast.functions or [])
        names = Counter(struct.name for struct in ast.structs or [])
        self.found = {
            struct.name: _Context(struct)
            for struct in ast.structs or []
            if isinstance(struct, StructNode)
            and names[struct.name] == 1
            and all(isinstance(member, VariableNode) for member in struct.members or [])
            and any(_is_resource(member) for member in struct.members or [])
        }
        self.by_name = {}
        for function in self.functions:
            self.by_name.setdefault(function.name, []).append(function)

    def run(self):
        if not self.found:
            return
        self.uses = {id(f): _Function(f) for f in self.functions}
        self.drop_other_mentions()
        for function in self.functions:
            self.find_declarations(function)
        for context in list(self.found.values()):
            if not context.values:
                self.drop(context.struct.name)  # Its callers are in another file.
        for function in self.functions:
            self.check_uses(function)
        for context in list(self.found.values()):
            self.keep_settled_members(context)
        self.found = {n: c for n, c in self.found.items() if c.resources}
        for context in self.found.values():
            self.rewrite(context)

    def drop(self, name):
        self.found.pop(name, None)

    # What each structure is used for ------------------------------------------------------------------------------

    def drop_other_mentions(self):
        """Drop the structures that anything but a variable or a parameter of a function has in its type."""
        places = {
            id(node)
            for function in self.functions
            for node in self.uses[id(function)].nodes
            if isinstance(node, VariableNode)
            and not getattr(node, "array_sizes", None)
            and _named_structure(node.vtype, self.found)
        }
        for node in nodes_of(vars(self.ast)):
            for field, value in vars(node).items():
                if isinstance(node, StructNode) and field in {"name", "qualified_name"}:
                    continue
                if id(node) in places and field == "vtype":
                    continue
                for text in value if isinstance(value, (list, tuple)) else (value,):
                    if isinstance(text, str):
                        for word in _WORD.findall(text):
                            self.drop(word)

    def find_declarations(self, function):
        uses = self.uses[id(function)]
        parameters = {id(parameter) for parameter in function.params}
        for node in uses.nodes:
            named = isinstance(node, VariableNode) and _named_structure(
                node.vtype, self.found
            )
            if not named:
                continue
            context = self.found[named[0]]
            if uses.declared[node.name] != 1 or node.attributes:
                self.drop(named[0])
            elif id(node) in parameters:
                context.parameters.setdefault(id(function), set()).add(node.name)
            elif named[1] or getattr(node, "value", None) is not None:
                self.drop(named[0])
            else:
                context.values.setdefault(id(function), {})[node.name] = {}

    def owner(self, function, name):
        """The context that the variable ``name`` of ``function`` is or points to."""
        for context in self.found.values():
            if name in context.parameters.get(id(function), ()) or (
                name in context.values.get(id(function), ())
            ):
                return context
        return None

    def named_context(self, function, node):
        """The name of the variable that ``node`` is, points to or is the address of, and its context."""
        if is_unary(node, "&") or is_unary(node, "*"):
            node = node.operand
        if not is_variable(node):
            return None, None
        return node.name, self.owner(function, node.name)

    def callee(self, call):
        found = self.by_name.get(call.name, [])
        if len(found) != 1 or len(call.args) != len(found[0].params):
            return None
        return found[0]

    def check_uses(self, function):
        """Note the members each parameter reads and what each variable is set to; drop what is used otherwise."""
        uses = self.uses[id(function)]
        accepted = set()
        for node in uses.nodes:
            if isinstance(node, MemberAccessNode):
                name, context = self.named_context(function, node.object)
                if context is not None:
                    accepted.add(id(self.variable(node.object)))
                    if name in context.parameters.get(id(function), ()):
                        if node.member in context.resources:
                            context.needs.setdefault((id(function), name), set()).add(
                                node.member
                            )
            elif isinstance(node, FunctionCallNode):
                for position, argument in enumerate(node.args):
                    _name, context = self.named_context(function, argument)
                    callee = context and self.callee(node)
                    if callee and callee.params[
                        position
                    ].name in context.parameters.get(id(callee), ()):
                        accepted.add(id(self.variable(argument)))
        for node in uses.nodes:
            if is_variable(node) and id(node) not in accepted:
                context = self.owner(function, node.name)
                if context is not None:
                    self.drop(context.struct.name)
        self.find_values(function, uses)

    @staticmethod
    def variable(node):
        return node.operand if isinstance(node, UnaryOpNode) else node

    def find_values(self, function, uses):
        """Note what the members of the function's own variables are set to, and drop the members that change."""
        body = {id(node): index for index, node in enumerate(function.body or [])}
        for node in uses.nodes:
            target = None
            if isinstance(node, AssignmentNode):
                target = node.left
            elif isinstance(node, (UnaryOpNode, PostfixOpNode)) and node.op in {
                "++",
                "--",
                "&",
            }:
                target = node.operand
            if not isinstance(target, MemberAccessNode):
                continue
            name, context = self.named_context(function, target.object)
            if context is None or target.member not in context.resources:
                continue
            values = context.values.get(id(function), {}).get(name)
            if (
                values is None
                or target.member in values
                or id(node) not in body
                or not isinstance(node, AssignmentNode)
                or node.operator != "="
                or not uses.keeps(node.right)
            ):
                del context.resources[target.member]
            else:
                values[target.member] = node

    def keep_settled_members(self, context):
        """Keep the members that every variable of the structure sets, before anything reads them."""
        for function in self.functions:
            for name, values in context.values.get(id(function), {}).items():
                first = self.first_use(function, name)
                for member in list(context.resources):
                    if member not in values or not any(
                        node is values[member] for node in function.body[:first]
                    ):
                        del context.resources[member]

    def first_use(self, function, name):
        """The position of the first statement that does anything but set a member of the variable ``name``."""
        for index, statement in enumerate(function.body):
            nodes = [statement]
            if isinstance(statement, AssignmentNode) and isinstance(
                statement.left, MemberAccessNode
            ):
                nodes = [statement.right]
            if any(is_variable(node, name) for node in nodes_of(nodes)):
                return index
        return len(function.body)

    # The new parameters -------------------------------------------------------------------------------------------

    def rewrite(self, context):
        self.pass_needs_on(context)
        emptied = all(m.name in context.resources for m in context.struct.members)
        renamed = {
            id(function): self.replacements(context, function)
            for function in self.functions
        }
        for function in self.functions:
            replacements = renamed[id(function)]
            if replacements:
                self.rewrite_function(context, function, replacements, emptied)
        for function in self.functions:
            self.change_parameters(context, function, renamed[id(function)], emptied)
        context.struct.members = [
            m for m in context.struct.members if m.name not in context.resources
        ]
        if emptied:
            self.ast.structs.remove(context.struct)

    def pass_needs_on(self, context):
        """Add the members that the called functions need to those of their callers."""
        pending = True
        while pending:
            pending = False
            for function in self.functions:
                parameters = context.parameters.get(id(function), ())
                if not parameters:
                    continue
                for name, callee, position in self.passed(context, function):
                    if name not in parameters:
                        continue
                    needed = self.needed(context, callee, position)
                    own = context.needs.setdefault((id(function), name), set())
                    if not needed <= own:
                        own |= needed
                        pending = True

    def passed(self, context, function):
        """``(variable, called function, position)`` of each argument that is a context."""
        for node in self.uses[id(function)].nodes:
            if isinstance(node, FunctionCallNode):
                for position, argument in enumerate(node.args):
                    name, owner = self.named_context(function, argument)
                    if owner is context:
                        yield name, self.callee(node), position

    @staticmethod
    def needed(context, function, position):
        return context.needs.get((id(function), function.params[position].name), set())

    def replacements(self, context, function):
        """``{variable: {member: the expression that stands for it}}`` for the contexts of ``function``."""
        found = {
            name: {
                member: node.right
                for member, node in values.items()
                if member in context.resources
            }
            for name, values in context.values.get(id(function), {}).items()
        }
        taken = self.uses[id(function)].declared
        for name in sorted(context.parameters.get(id(function), ())):
            needed = context.needs.get((id(function), name), set())
            found[name] = {}
            for member in context.struct.members:
                if member.name in needed and member.name in context.resources:
                    candidate = f"{name}_{member.name}"
                    while candidate in taken or candidate in self.by_name:
                        candidate += "_"
                    taken[candidate] += 1
                    found[name][member.name] = VariableNode("", candidate)
        return found

    def rewrite_function(self, context, function, replacements, emptied):
        settings = {
            id(node)
            for values in context.values.get(id(function), {}).values()
            for member, node in values.items()
            if member in context.resources
        }
        own = context.values.get(id(function), {})
        function.body = [
            statement
            for statement in function.body
            if id(statement) not in settings
            and not (
                emptied
                and isinstance(statement, VariableNode)
                and statement.name in own
                and _named_structure(statement.vtype, {context.struct.name})
            )
        ]
        calls = [
            node
            for node in nodes_of(function.body)
            if isinstance(node, FunctionCallNode)
        ]
        for call in calls:
            self.change_arguments(context, function, call, replacements, emptied)

        def replaced(node):
            if (
                is_unary(node, "*")
                and (value := replaced(node.operand)) is not None
                and is_unary(value, "&")
            ):
                return value.operand
            if not isinstance(node, MemberAccessNode):
                return None
            name, _owner = self.named_context(function, node.object)
            value = replacements.get(name, {}).get(node.member)
            return None if value is None else copy.deepcopy(value)

        replace_nodes(function.body, replaced)

    def change_arguments(self, context, function, call, replacements, emptied):
        arguments = []
        for position, argument in enumerate(call.args):
            name, owner = self.named_context(function, argument)
            if owner is not context:
                arguments.append(argument)
                continue
            if not emptied:
                arguments.append(argument)
            needed = self.needed(context, self.callee(call), position)
            arguments += [
                copy.deepcopy(replacements[name][member.name])
                for member in context.struct.members
                if member.name in needed and member.name in context.resources
            ]
        call.args = arguments

    def change_parameters(self, context, function, replacements, emptied):
        parameters = context.parameters.get(id(function), ())
        if not parameters:
            return
        changed = []
        for parameter in function.params:
            if parameter.name not in parameters:
                changed.append(parameter)
                continue
            if not emptied:
                changed.append(parameter)
            for member in context.struct.members:
                named = replacements[parameter.name].get(member.name)
                if named is not None:
                    added = copy.deepcopy(member)
                    added.name = named.name
                    changed.append(added)
        function.params = changed


def replace_nodes(root, replaced):
    """Put ``replaced(node)`` in the place of each node below ``root`` that it is not ``None`` for."""
    seen = set()
    stack = [root]
    while stack:
        holder = stack.pop()
        if id(holder) in seen:
            continue
        seen.add(id(holder))
        items = (
            list(enumerate(holder))
            if isinstance(holder, list)
            else list(vars(holder).items())
        )
        for key, value in items:
            if key in {"parent", "source_location", "declaration_source_location"}:
                continue
            if not isinstance(value, (list, tuple)) and not hasattr(value, "__dict__"):
                continue
            if isinstance(value, tuple):
                if not any(
                    isinstance(item, (list, tuple)) or hasattr(item, "__dict__")
                    for item in value
                ):
                    continue  # words, such as those of an ``alignas``
                value = list(value)
            new = None if isinstance(value, list) else replaced(value)
            value = value if new is None else new
            if isinstance(holder, list):
                holder[key] = value
            else:
                setattr(holder, key, value)
            if not isinstance(value, str):
                stack.append(value)


def pass_context_resources(ast):
    """Give the functions of ``ast`` the buffers and textures that a structure holds as parameters of their own."""
    _Contexts(ast).run()

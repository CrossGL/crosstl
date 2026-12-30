"""Color textures that a function reads as depth textures.

Metal compares samples of the ``depth`` texture types only. HLSL's ``SampleCmp`` takes any texture, so slangc hands
out the same texture under the other type:

    auto ordinary = shadows;
    depth2d<float> view = *(depth2d<float> thread*)(&ordinary);
    float lit = view.sample_compare(compare, at, depth, level(0));

The other languages have no such cast. :func:`read_depth_views` declares ``shadows`` as the depth texture that it is,
in every function that it is passed to, and uses it in place of the variables. Where the program also samples it as a
color texture, the sample is one number then, the ``x`` of the vector it was; a use of the other components is refused.
"""

from __future__ import annotations

import re
from collections import Counter

from crosstl.translator.refusals import MetalSourceRefusal

from .gather_components import gather_component
from .MetalAst import (
    AssignmentNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    TextureSampleNode,
    VariableNode,
)
from .program_contexts import is_unary, is_variable, nodes_of, replace_nodes

__all__ = ["MetalDepthViewError", "read_depth_views"]

_COLOR = re.compile(
    r"(?:metal::)?texture(?=(?:2d|cube)(?:_array)?\b|2d_ms(?:_array)?\b)"
)
_DEPTH = re.compile(r"(?:metal::)?depth(?=(?:2d|cube)(?:_array)?\b|2d_ms(?:_array)?\b)")


class MetalDepthViewError(MetalSourceRefusal):
    """A texture that is read as a color and as a depth texture in a way that no one type gives."""


def _viewed(node):
    """The variable that ``*(depth2d<float> thread*)(&variable)`` reads, and the type it is read as."""
    if (
        is_unary(node, "*")
        and isinstance(node.operand, CastNode)
        and is_unary(node.operand.expression, "&")
        and is_variable(node.operand.expression.operand)
    ):
        target = str(node.operand.target_type).strip()
        if target.endswith("*") and _DEPTH.match(target):
            return node.operand.expression.operand.name, target[:-1].strip()
    return None


def _sampled(node):
    """The variable whose texels ``node`` reads as colors, or None."""
    if isinstance(node, TextureSampleNode) and is_variable(node.texture):
        return node.texture.name
    if (
        isinstance(node, MethodCallNode)
        and node.method in {"sample", "read", "gather"}
        and is_variable(node.object)
    ):
        return node.object.name
    return None


def _gathers(node):
    return isinstance(node, MethodCallNode) and node.method == "gather"


class _Reader:
    """One function: the variables that stand for a texture, and the textures that are depth textures."""

    def __init__(self, function):
        self.function = function
        self.nodes = list(nodes_of([function.params, function.body]))
        self.parameters = {parameter.name: parameter for parameter in function.params}
        self.depth = {}  # parameter -> depth texture type
        writes = Counter()
        self.values = {}
        declared = Counter()
        for node in self.nodes:
            if isinstance(node, VariableNode) and str(node.vtype or "").strip():
                declared[node.name] += 1
            if isinstance(node, AssignmentNode) and isinstance(node.left, VariableNode):
                writes[node.left.name] += 1
                self.values[node.left.name] = node
        self.values = {
            name: node
            for name, node in self.values.items()
            if writes[name] == 1 and declared[name] == 1
        }
        self.declared = declared
        self.viewed = (
            {}
        )  # variable that is the texture under another type or name -> parameter
        for node in self.nodes:
            view = _viewed(node)
            if view:
                self.view(*view)
        for name, node in self.values.items():
            view = _viewed(node.right)
            if view and self.root(view[0]):
                self.viewed[name] = self.root(view[0])

    def root(self, name):
        """The parameter that variable ``name`` always is, or None."""
        for _ in range(len(self.values) + 1):
            if name in self.parameters:
                return name if self.declared[name] == 1 else None
            node = self.values.get(name)
            if node is None or not is_variable(node.right):
                return None
            name = node.right.name
        return None

    def view(self, name, depth):
        root = self.root(name)
        if root and _COLOR.match(str(self.parameters[root].vtype or "").strip()):
            self.depth.setdefault(root, depth)
            while name != root:
                self.viewed[name] = root
                name = self.values[name].right.name

    def named(self, node):
        """The parameter that ``node`` names, or None."""
        if not is_variable(node):
            return None
        return self.viewed.get(node.name) or self.root(node.name)


def _pass_types_on(readers):
    """A texture is a depth texture in the functions that it is passed to and from too."""
    by_name = {}
    for reader in readers:
        by_name.setdefault(reader.function.name, []).append(reader)
    calls = [
        (reader, by_name[node.name][0], node)
        for reader in readers
        for node in reader.nodes
        if isinstance(node, FunctionCallNode)
        and len(by_name.get(node.name, ())) == 1
        and len(node.args) <= len(by_name[node.name][0].function.params)
    ]
    pending = True
    while pending:
        pending = False
        for caller, called, node in calls:
            for argument, parameter in zip(node.args, called.function.params):
                name = caller.named(argument)
                if name is None or not _COLOR.match(str(parameter.vtype or "").strip()):
                    continue
                depth = caller.depth.get(name) or called.depth.get(parameter.name)
                for reader, texture in ((caller, name), (called, parameter.name)):
                    if depth and texture not in reader.depth:
                        reader.depth[texture] = depth
                        pending = True


def _rewrite(reader):
    function = reader.function
    for name in reader.values:
        if (root := reader.root(name)) in reader.depth and name != root:
            reader.viewed[name] = root
    removed = {
        id(node)
        for node in reader.nodes
        if (isinstance(node, VariableNode) and str(node.vtype or "").strip())
        and node.name in reader.viewed
        or isinstance(node, AssignmentNode)
        and isinstance(node.left, VariableNode)
        and node.left.name in reader.viewed
    }
    _remove(function, removed)

    def texture(node):
        view = _viewed(node)
        name = view[0] if view else node.name if is_variable(node) else None
        name = reader.viewed.get(name) or (reader.root(name) if view else None)
        return VariableNode("", name) if name else None

    replace_nodes(function.body, texture)
    colors = {
        id(node): node
        for node in nodes_of(function.body)
        if _sampled(node) in reader.depth
    }
    taken = {
        id(node.object)
        for node in nodes_of(function.body)
        if isinstance(node, MemberAccessNode)
        and node.member in {"x", "r"}
        and id(node.object) in colors
    }
    for key, node in colors.items():
        first = key in taken
        if _gathers(node):
            component = gather_component(node.args[-1])
            first = component in {None, "x"}
            if component == "x":
                node.args = node.args[:-1]
        if not first:
            raise MetalDepthViewError(
                f"function '{function.name}' reads texture '{_sampled(node)}' as a depth texture and uses more "
                "than the first component of its color samples, which a depth texture does not have"
            )
    replace_nodes(
        function.body,
        lambda node: (
            node.object
            if isinstance(node, MemberAccessNode)
            and id(node.object) in taken
            and not _gathers(node.object)
            else None
        ),
    )
    for name, depth in reader.depth.items():
        reader.parameters[name].vtype = depth


def _remove(root, removed):
    """Take the statements with the ids ``removed`` out of every list below ``root``."""
    stack, seen = [root], set()
    while stack:
        holder = stack.pop()
        if id(holder) in seen:
            continue
        seen.add(id(holder))
        if isinstance(holder, list):
            holder[:] = [item for item in holder if id(item) not in removed]
            stack += holder
        elif hasattr(holder, "__dict__"):
            stack += [
                value
                for key, value in vars(holder).items()
                if key not in {"parent", "source_location"}
                and (isinstance(value, list) or hasattr(value, "__dict__"))
            ]


def read_depth_views(ast):
    """Declare the textures of ``ast`` that are read through a pointer to a depth texture as depth textures."""
    readers = [_Reader(function) for function in ast.functions or []]
    if not any(reader.depth for reader in readers):
        return
    _pass_types_on(readers)
    for reader in readers:
        if reader.depth:
            _rewrite(reader)

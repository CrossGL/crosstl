"""The names that enum constants have in CUDA and HIP output.

Both outputs write ``Mode::Low`` as the C++ constant ``Mode_Low``, in the namespace of the variables, functions and
types of the program. :func:`prepare_enum_constants` runs on the program before either generator and

* writes ``Mode::Low`` where the program says ``Low`` and means the constant, which is where no variable, parameter or
  function of that name is in scope,
* gives a constant another name when the program already uses ``Mode_Low``, so that each generator finds the same free
  name at the declaration and at every use.
"""

from collections import Counter

from .. import ast as A
from .enum_utils import enum_constant_name, enum_variant_has_payload

__all__ = ["prepare_enum_constants"]

_DECLARATIONS = (
    A.VariableNode,
    A.ParameterNode,
    A.ConstantNode,
    A.FunctionNode,
    A.StructMemberNode,
    A.IdentifierPatternNode,
    A.GenericParameterNode,
)
# What these declare ends with them; a declaration in another node is in scope behind it too.
_SCOPES = (
    A.FunctionNode,
    A.StageNode,
    A.StructNode,
    A.EnumNode,
    A.BlockNode,
    A.IfNode,
    A.ForNode,
    A.ForInNode,
    A.WhileNode,
    A.DoWhileNode,
    A.LoopNode,
    A.MatchArmNode,
    A.SwitchNode,
    A.LambdaNode,
)
_SKIPPED_FIELDS = frozenset({"parent", "annotations", "source_location"})


def prepare_enum_constants(program):
    """Qualify and rename the enum constants of ``program`` in place, and return it."""
    nodes, enums = [], []
    _collect(program, nodes, enums)
    enums = [
        enum
        for enum in enums
        if not any(map(enum_variant_has_payload, enum.variants or []))
    ]
    if not enums:
        return program
    paths = {
        (enum.name, variant.name): f"{enum.name}::{variant.name}"
        for enum in enums
        for variant in enum.variants or []
    }
    counts = Counter(variant for _enum, variant in paths)
    bare = {
        variant: path
        for (_enum, variant), path in paths.items()
        if counts[variant] == 1
    }
    _Qualifier(bare, {id(enum) for enum in enums}).visit_program(program)
    _rename_taken(nodes, enums, paths)
    return program


def _children(node):
    """``(field, child)`` of the nodes directly below ``node``."""
    for field, value in vars(node).items():
        if field in _SKIPPED_FIELDS:
            continue
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, A.ASTNode):
                yield field, item
            elif isinstance(item, (list, tuple)):
                pending.extend(reversed(item))
            elif isinstance(item, dict):
                pending.extend(reversed(list(item.values())))


def _collect(program, nodes, enums):
    pending, seen = [program], set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        nodes.append(node)
        if isinstance(node, A.EnumNode):
            enums.append(node)
        pending.extend(reversed([child for _field, child in _children(node)]))


class _Qualifier:
    """Writes ``Mode::Low`` for each ``Low`` that no declaration in scope hides."""

    def __init__(self, bare, plain_enums):
        self.bare, self.plain_enums, self.seen = bare, plain_enums, set()

    def visit_program(self, program):
        hidden = set()
        self._declare_all(program, hidden)
        self._visit_children(program, hidden)

    def _declare_all(self, owner, hidden):
        """Hide what ``owner``, a program or a stage, declares, wherever its functions come."""
        for field, child in _children(owner):
            if isinstance(child, (A.VariableNode, A.ConstantNode, A.FunctionNode)):
                hidden.add(child.name)
            elif isinstance(child, A.StructNode) and "cbuffer" in field:
                hidden.update(member.name for member in child.members or [])

    def _visit_children(self, node, hidden):
        for _field, child in _children(node):
            self.visit(child, hidden)

    def visit(self, node, hidden):
        if id(node) in self.seen:
            return
        self.seen.add(id(node))
        if isinstance(node, A.IdentifierNode):
            if node.name in self.bare and node.name not in hidden:
                node.name = node.identifier = self.bare[node.name]
            return
        if isinstance(node, A.FunctionCallNode) and isinstance(
            node.function, A.IdentifierNode
        ):
            self.seen.add(id(node.function))
        if isinstance(node, A.EnumNode):
            self._visit_enum(node, hidden)
            return
        inner = set(hidden) if isinstance(node, _SCOPES) else hidden
        if isinstance(node, A.StageNode):
            self._declare_all(node, inner)
        self._visit_children(node, inner)
        if isinstance(node, _DECLARATIONS) and node.name in self.bare:
            hidden.add(node.name)

    def _visit_enum(self, enum, hidden):
        """The values of an enum see its own constants first."""
        outside = self.bare
        if id(enum) in self.plain_enums:
            own = {variant.name for variant in enum.variants or []}
            self.bare = {**outside, **{name: f"{enum.name}::{name}" for name in own}}
            hidden = hidden - own
        self._visit_children(enum, set(hidden))
        self.bare = outside


def _rename_taken(nodes, enums, paths):
    """Append ``_`` to the constants whose C++ name something else in the program has."""
    taken = {
        getattr(node, "name", None)
        for node in nodes
        if not isinstance(node, (A.IdentifierNode, A.EnumVariantNode))
    }
    taken.update(
        node.function.name
        for node in nodes
        if isinstance(node, A.FunctionCallNode)
        and isinstance(node.function, A.IdentifierNode)
    )
    plain = set(map(id, enums))
    taken.update(
        enum_constant_name(node.name, variant.name)
        for node in nodes
        if isinstance(node, A.EnumNode) and id(node) not in plain
        for variant in node.variants or []
    )
    renamed = {}
    for enum, variant in paths:
        name = variant
        while enum_constant_name(enum, name) in taken:
            name += "_"
        taken.add(enum_constant_name(enum, name))
        if name != variant:
            renamed[f"{enum}::{variant}"] = name
    if not renamed:
        return
    for enum in enums:
        for variant in enum.variants or []:
            variant.name = renamed.get(f"{enum.name}::{variant.name}", variant.name)
    for node in nodes:
        if isinstance(node, (A.IdentifierNode, A.IdentifierPatternNode)):
            if node.name in renamed:
                node.name = f"{node.name.partition('::')[0]}::{renamed[node.name]}"
                if hasattr(node, "identifier"):
                    node.identifier = node.name
        elif isinstance(node, A.MemberAccessNode):
            owner = getattr(node.object_expr, "name", None)
            node.member = renamed.get(f"{owner}::{node.member}", node.member)

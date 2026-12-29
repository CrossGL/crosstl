"""Which resources each entry point of an HLSL program uses, for registers that several entry points share.

Direct3D binds a register per pipeline: DXC compiles one entry point at a time and checks for overlaps among the
resources that entry point uses ("resource ... overlaps with resource ..."). Two kernels, or a vertex and a pixel shader
with separate root parameters, may therefore each have a constant buffer at ``b0``. The generator emits all entry
points into one file and refused such a program.

:class:`HlslEntryResources` follows every entry point through the functions it calls. Two declarations may share a
register when some entry point uses each of them and none uses both. A declaration no entry point uses keeps the
refusal, since nothing shows which pipeline it belongs to, unless it was a parameter of an entry point. The ray tracing entry points form one library that DXC
compiles as a whole, so they count as one.
"""

from __future__ import annotations

from ..ast import (
    ASTNode,
    BlockNode,
    DoWhileNode,
    ForInNode,
    ForNode,
    FunctionNode,
    IdentifierNode,
    IfNode,
    LoopNode,
    MatchArmNode,
    SwitchNode,
    VariableNode,
    WhileNode,
)
from .entry_selection import EntryReach
from .hlsl_entry_arguments import entry_argument_owner
from .stage_utils import collect_stage_entry_records

__all__ = ["HlslEntryResources"]


# The nodes whose declarations end with them. The cases of a switch share one scope.
_SCOPES = (
    BlockNode,
    DoWhileNode,
    ForInNode,
    ForNode,
    IfNode,
    LoopNode,
    MatchArmNode,
    SwitchNode,
    WhileNode,
)


def _read_names(node, hidden, names):
    """Add to ``names`` what ``node`` refers to outside itself; ``hidden`` gathers the variables of its scope."""
    if not isinstance(node, ASTNode):
        return
    if isinstance(node, IdentifierNode):
        if node.name not in hidden:
            names.add(node.name)
        return
    if isinstance(node, _SCOPES):
        hidden = set(hidden)
    for child in node.child_nodes():
        _read_names(child, hidden, names)
    if isinstance(node, VariableNode):
        hidden.add(node.name)


class HlslEntryResources:
    """The module-scope names that each function of ``ast`` reaches, for one HLSL generator."""

    def __init__(self, codegen, ast, functions):
        self.codegen = codegen
        self.ast = ast
        records = collect_stage_entry_records(ast, None, codegen.stage_entry_types())
        self.entries = [entry for _, _, entry in records]
        self._own_entries = set(self.entries)
        self.stages = [stage for _, stage, _ in records]
        self.functions = [f for f in functions if isinstance(f, FunctionNode)]
        self.sharing = set()
        self._named_functions = {}
        for function in self.functions:
            self._named_functions.setdefault(function.name, []).append(function)
        self._reach = EntryReach(
            ast, codegen.function_call_name, codegen.entry_code_nodes
        )
        self._initial = None
        self._read_by = {}
        self._uses = {}
        self._names = None
        self._groups_using = None
        self._used_by = {}
        self._owners = {
            declaration.name: owner
            for field in ("global_variables", "cbuffers")
            for declaration in getattr(ast, field, None) or []
            if (owner := entry_argument_owner(declaration)) is not None
        }

    def uses(self, entry):
        """The names that ``entry``, the functions it calls and its patch-constant function refer to."""
        if entry not in self._uses:
            patch = self.codegen.hlsl_stage_attribute_argument(
                entry, "patchconstantfunc"
            )
            patch = str(patch or "").strip().strip('"')
            roots = [entry, *(self._named_functions.get(patch, ()) if patch else ())]
            if self._initial is None:
                self._initial = self._initializer_references()
            names = set(self._initial)
            for root in roots:
                names |= self._references(root)
                for name in self._reach.names([root]):
                    for function in self._named_functions.get(name, ()):
                        names |= self._references(function)
            self._uses[entry] = names
        return self._uses[entry]

    def _identifiers(self, root):
        return {
            node.name
            for node in self.codegen.walk_ast(root)
            if isinstance(node, IdentifierNode)
        }

    def _references(self, function):
        """The names in the body of ``function`` that no local variable hides there.

        A resource can be a parameter of an entry point, which the generator may declare under another name because an
        entry point before it has a different resource of that name. A parameter of any other function hides the
        resource.
        """
        if function not in self._read_by:
            names = set()
            _read_names(getattr(function, "body", None), set(), names)
            self._read_by[function] = names - {
                parameter.name for parameter in function.parameters or []
            }
        names = self._read_by[function]
        if function in self._own_entries:
            # A value the host passes, ``constant uint4& sizes``, is a member of a constant buffer of its own.
            declared = {
                **self.codegen.hlsl_promoted_entry_constant_members,
                **self.codegen.hlsl_promoted_entry_resource_parameter_names,
            }
            return names | {
                declared.get(id(parameter), parameter.name)
                for parameter in function.parameters or []
            }
        return names

    def _initializer_references(self):
        """The names that module-scope initializers read, which every entry point may use."""
        names = set()
        for owner in (self.ast, *(getattr(self.ast, "stages", None) or {}).values()):
            for field in ("global_variables", "constants", "local_variables"):
                for node in getattr(owner, field, None) or []:
                    value = getattr(node, "initial_value", getattr(node, "value", None))
                    names |= self._identifiers(value)
        return names

    def _declared_names(self, name):
        """What a function calls the declaration ``name``: itself, or the members of a constant buffer."""
        if self._names is None:
            self._names = {}
            for owner in (
                self.ast,
                *(getattr(self.ast, "stages", None) or {}).values(),
            ):
                for field in ("cbuffers", "local_cbuffers"):
                    for block in getattr(owner, field, None) or []:
                        members = getattr(block, "members", None) or []
                        self._names.setdefault(block.name, {block.name}).update(
                            member.name
                            for member in members
                            if getattr(member, "name", None)
                        )
        return self._names.get(name, {name})

    def _separately_bound(self):
        """The entry points in groups that DXC compiles together: a ray tracing library is one compilation."""
        library = []
        groups = [library]
        for stage, entry in zip(self.stages, self.entries):
            if stage.startswith("ray_"):
                library.append(entry)
            else:
                groups.append([entry])
        return groups

    def loads_block(self, function, block):
        """Whether ``function`` copies the constant buffer ``block``, whose register another entry point may use."""
        return block not in self.sharing or self.reads(function, block)

    def reads(self, function, resource):
        """Whether ``function`` or something it calls refers to ``resource``."""
        return bool(self._declared_names(resource) & self.uses(function))

    def _users(self, resource):
        """The positions in :meth:`_separately_bound` of the compilations that use ``resource``."""
        if self._groups_using is None:
            # A library has hundreds of kernels and thousands of resources: look at each kernel once.
            self._groups_using, self._groups_of = {}, {}
            for position, group in enumerate(self._separately_bound()):
                for entry in group:
                    self._groups_of.setdefault(entry.name, set()).add(position)
                    for name in self.uses(entry):
                        self._groups_using.setdefault(name, set()).add(position)
        if resource not in self._used_by:
            using = [
                self._groups_using.get(name, ())
                for name in self._declared_names(resource)
            ]
            using.append(self._groups_of.get(self._owners.get(resource), ()))
            self._used_by[resource] = frozenset().union(*using)
        return self._used_by[resource]

    def may_share_register(self, first, second):
        """Whether each of two declarations is used by some entry point, and no compilation uses both."""
        users = self._users(first), self._users(second)
        shared = all(users) and users[0].isdisjoint(users[1])
        if shared:
            self.sharing.update((first, second))
        return shared

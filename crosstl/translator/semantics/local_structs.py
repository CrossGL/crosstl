"""Structures and enumerations declared in a block become module-scope ones.

GLSL, HLSL, MSL, CUDA, HIP, Slang and OpenCL C accept a structure declared in a function body, visible from its
declaration to the end of its block; WGSL and Mojo declare structures only at module scope. The CrossGL parser
reads such a declaration as a statement (a :class:`~crosstl.translator.ast.StructNode` in the block). A type has
no run-time state, so moving its declaration out of the function changes nothing the program computes:
:func:`hoist_local_structs` moves each one to the structures of its stage, or of the program for a module-scope
function, under a fresh name ``<function>_<Struct>``, and renames the references to it from the declaration to the
end of its block (variable and member types, constructor calls, casts and patterns). A nested block that declares
the same name again hides it there, as a variable of that name does. Every generator then reads an ordinary
structure.

An enumeration declared in a block moves the same way, to the enumerations of the program, and its enumerators are
renamed with it: ``Mode::Low`` becomes ``<function>_Mode::Low``.

A structure whose members name something declared in the function (a parameter, a local constant used as an
array size, a local type alias, or a generic parameter) cannot leave the function, because those names are not in
scope at module scope; it is refused with :class:`LocalStructUnsupportedError`.
"""

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .rewrite import child_slots, get_child

__all__ = ["LocalStructUnsupportedError", "hoist_local_structs"]

_SKIPPED_FIELDS = frozenset({"parent", "annotations", "source_location"})

# String-valued fields that hold a type's name rather than a declared name.
_TYPE_NAME_FIELDS = frozenset(
    {
        "var_type",
        "param_type",
        "return_type",
        "constructor_type",
        "type_name",
        "target_type",
        "element_type",
        "vtype",
        "member_type",
    }
)


class LocalStructUnsupportedError(TranslationDiagnostic):
    """A structure declared in a block that cannot move to module scope."""

    def __init__(self, message, target):
        super().__init__(
            message,
            target=target,
            code=f"{CODE_PREFIX}local-struct-unsupported",
        )


def hoist_local_structs(program, target) -> int:
    """Move structures and enumerations declared in function bodies to module scope; returns how many moved."""
    if not isinstance(program, A.ShaderNode):
        return 0
    target = str(target or "")
    taken = None
    moved = 0
    for function, destination in _functions_with_destinations(program):
        body = getattr(function, "body", None)
        if body is None:
            continue
        found = _local_structs(body)
        if not found:
            continue
        if taken is None:
            taken = _declared_names(program)
        function_name = str(getattr(function, "name", "") or "function")
        local_names = _function_scope_names(function)
        for container, struct in found:
            source_name = struct.name
            enumeration = isinstance(struct, A.EnumNode)
            _check_movable(struct, local_names, function_name, target)
            new_name = _fresh_name(
                f"{function_name}_{source_name}", taken, _enumerators(struct)
            )
            _TypeRenamer(struct, source_name, new_name).walk(body)
            container.remove(struct)
            struct.name = new_name
            struct.local_declaration_name = source_name
            (program.structs if enumeration else destination).append(struct)
            moved += 1
    return moved


def _functions_with_destinations(program):
    """``(function, structure list)`` pairs: a stage's functions hoist into that stage's structures."""
    program.structs = list(getattr(program, "structs", None) or [])
    for function in getattr(program, "functions", None) or []:
        yield function, program.structs
    stages = getattr(program, "stages", None) or {}
    for stage in list(stages.values()) if isinstance(stages, dict) else list(stages):
        functions = list(getattr(stage, "local_functions", None) or [])
        if getattr(stage, "entry_point", None) is not None:
            functions.append(stage.entry_point)
        if not functions:
            continue
        stage.local_structs = list(getattr(stage, "local_structs", None) or [])
        for function in functions:
            yield function, stage.local_structs


def _local_structs(body):
    """``(statement list, structure)`` for each structure declared in ``body``, in source order."""
    found = []

    def visit(node):
        for field, key in child_slots(node):
            child = get_child(node, field, key)
            if isinstance(child, (A.StructNode, A.EnumNode)):
                if isinstance(key, int):
                    found.append((getattr(node, field), child))
                    # A structure declared inside a nested one's members is not a statement.
                continue
            visit(child)

    if isinstance(body, list):
        holder = A.BlockNode(body)
        visit(holder)
        return [
            (body if container is holder.statements else container, node)
            for container, node in found
        ]
    visit(body)
    return found


def _function_scope_names(function):
    """Names declared by ``function`` (parameters, generic parameters and locals) that a structure may not use."""
    names = set()
    for parameter in getattr(function, "parameters", None) or []:
        name = getattr(parameter, "name", None)
        if isinstance(name, str):
            names.add(name)
    for generic in getattr(function, "generic_params", None) or []:
        name = getattr(generic, "name", generic)
        if isinstance(name, str):
            names.add(name)

    def visit(node):
        if isinstance(node, (A.StructNode, A.EnumNode)):
            return
        if isinstance(node, A.VariableNode) and isinstance(node.name, str):
            names.add(node.name)
        for field, key in child_slots(node):
            visit(get_child(node, field, key))

    body = getattr(function, "body", None)
    for item in body if isinstance(body, list) else [body]:
        if isinstance(item, A.ASTNode):
            visit(item)
    return names


def _check_movable(struct, local_names, function_name, target):
    own = {
        getattr(generic, "name", generic)
        for generic in getattr(struct, "generic_params", None) or []
    }
    blocked = local_names - own
    kind = "enumeration" if isinstance(struct, A.EnumNode) else "structure"
    for name in sorted(_outer_names(struct) & blocked):
        raise LocalStructUnsupportedError(
            f"The {kind} '{struct.name}' declared in '{function_name}' uses '{name}', which "
            f"'{function_name}' declares, so it cannot be declared at module scope",
            target,
        )


def _outer_names(struct):
    """The names that ``struct`` uses, without the enumerators that an enumeration declares before their use."""
    if not isinstance(struct, A.EnumNode):
        return _referenced_names(struct)
    names, declared = set(), set()
    if isinstance(getattr(struct, "underlying_type", None), A.ASTNode):
        names |= _referenced_names(struct.underlying_type)
    for variant in struct.variants or []:
        names |= _referenced_names(variant) - declared
        declared.add(variant.name)
    return names


def _referenced_names(node):
    names = set()

    def visit(current):
        if isinstance(current, (A.IdentifierNode, A.NamedType)):
            name = getattr(current, "name", None)
            if isinstance(name, str):
                names.add(name)
        for field, value in vars(current).items():
            if field in _TYPE_NAME_FIELDS and isinstance(value, str):
                names.add(value)
        for _field, children in _fields(current):
            for child in children if isinstance(children, list) else [children]:
                visit(child)

    visit(node)
    return names


def _fields(node):
    """``(field, child or list of children)`` for each child of ``node``, type nodes included, each once.

    :func:`~.rewrite.child_slots` leaves out the fields that hold types, which are what refers to a structure.
    """
    seen = set()
    for field, value in vars(node).items():
        if field in _SKIPPED_FIELDS or id(value) in seen:
            continue
        if isinstance(value, A.ASTNode):
            seen.add(id(value))
            yield field, value
        elif isinstance(value, (list, tuple)):
            seen.add(id(value))
            items = [item for item in value if isinstance(item, A.ASTNode)]
            if items:
                yield field, items
        elif isinstance(value, dict) and not isinstance(value, A.StageMap):
            seen.add(id(value))
            for item in value.values():
                if isinstance(item, A.ASTNode):
                    yield field, item


def _enumerators(node):
    """The names of the enumerators of ``node``, none for a structure."""
    variants = node.variants if isinstance(node, A.EnumNode) else None
    return frozenset(variant.name for variant in variants or [])


class _TypeRenamer:
    """Renames the references to one local structure or enumeration, from its declaration to the end of its block.

    A later structure or variable of the same name in a nested block, or in a ``for`` header, hides it there. A
    variable does not hide ``Mode::Low``, where only types count, and another ``enum Mode`` hides the enumerators that
    it declares itself. The scope of a node is the pair of whether the name stands for the declaration, and the
    enumerators that ``Mode::`` still finds in it.
    """

    def __init__(self, declaration, old, new):
        self.declaration = declaration
        self.old = old
        self.new = new

    def walk(self, body):
        outside = False, frozenset()
        if isinstance(body, list):
            self._sequence(body, outside)
        else:
            self._node(body, outside)

    def _sequence(self, items, scope):
        """Visit siblings in order; returns the scope after them."""
        for item in items:
            if item is self.declaration and not isinstance(item, A.EnumNode):
                # Its own members may refer to it (``struct Node { Node* next; }``).
                scope = True, frozenset()
                self._node(item, scope)
                continue
            if isinstance(item, A.EnumNode) and item.name == self.old:
                scope = self._enumeration(item, scope)
                continue
            if not isinstance(item, A.ASTNode):
                continue
            behind = self._behind(item, scope)
            # The initial value of a variable may name the type that the variable hides.
            self._node(item, scope if isinstance(item, A.VariableNode) else behind)
            scope = behind
        return scope

    def _enumeration(self, node, scope):
        """Visit an enumeration with the renamed name; returns the scope after it.

        An initial value sees the enumerators before it, and an outer ``Mode::Low`` until ``Low`` is declared here.
        """
        own = node is self.declaration
        found = frozenset() if own else scope[1]
        if own:
            self._rename_fields(node)
        for variant in node.variants or []:
            self._node(variant, (own, found))
            found = found | {variant.name} if own else found - {variant.name}
        return own, found

    def _behind(self, node, scope):
        """The scope behind the statement ``node``."""
        if (
            not isinstance(node, (A.StructNode, A.VariableNode))
            or getattr(node, "name", None) != self.old
        ):
            return scope
        return False, scope[1]

    def _rename_fields(self, node):
        if isinstance(node, (A.IdentifierNode, A.NamedType)) and node.name == self.old:
            node.name = self.new
            if isinstance(node, A.IdentifierNode):
                node.identifier = self.new
        if isinstance(node, A.FunctionCallNode):
            if node.function == self.old:
                node.function = self.new
            if node.name == self.old:
                node.name = self.new
        for field in _TYPE_NAME_FIELDS:
            if getattr(node, field, None) == self.old and isinstance(
                getattr(node, field), str
            ):
                setattr(node, field, self.new)

    def _rename_enumerator(self, node, enumerators):
        """``Mode::Low`` in an expression or a pattern."""
        if not isinstance(node, (A.IdentifierNode, A.IdentifierPatternNode)):
            return
        enumeration, separator, name = str(node.name).partition("::")
        if separator and enumeration == self.old and name in enumerators:
            node.name = f"{self.new}::{name}"
            if isinstance(node, A.IdentifierNode):
                node.identifier = node.name

    def _node(self, node, scope):
        if scope[0]:
            self._rename_fields(node)
        self._rename_enumerator(node, scope[1])
        for field, children in _fields(node):
            if isinstance(children, list):
                # A statement list or a for header's declarations: later items see earlier declarations.
                behind = self._sequence(children, scope)
            else:
                self._node(children, scope)
                behind = self._behind(children, scope)
            if isinstance(node, A.ForNode) and field == "init":
                scope = behind


def _declared_names(program):
    names = set()

    def visit(node):
        for field in ("name", "identifier"):
            value = getattr(node, field, None)
            if isinstance(value, str):
                names.add(value)
        names.update(f"{node.name}_{name}" for name in _enumerators(node))
        for field, key in child_slots(node):
            visit(get_child(node, field, key))

    visit(program)
    return names


def _fresh_name(base, taken, enumerators=()):
    """A name for a type like ``base``. The targets write its enumerators as ``<name>_<enumerator>``."""
    base = re.sub(r"\W", "_", base)
    name = base
    suffix = 1
    while name in taken or any(f"{name}_{item}" in taken for item in enumerators):
        name = f"{base}_{suffix}"
        suffix += 1
    taken.add(name)
    taken.update(f"{name}_{item}" for item in enumerators)
    return name

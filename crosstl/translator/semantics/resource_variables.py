"""Local variables that name textures, samplers and images.

A Metal texture is a handle (MSL 4 section 2.9): a function can keep one in a variable, choose it and store another::

    texture2d<float> source = first ? a : b;
    for (int i = 0; i < 4; i++) { ... source.read(p) ...; source = other; }

GLSL (4.60 section 4.1.7), HLSL, WGSL, Slang for Vulkan and SPIR-V (VUID-StandaloneSpirv-OpTypeImage-06924) have no
such variables. :func:`name_resource_variables` writes the resource itself wherever a variable names it. A variable
that keeps its first value is a reference to it (:mod:`.local_references`). For one that changes, an integer keeps the
choice, and every use is the conditional between the resources that it was given::

    int source_choice = first ? 0 : 1;      ... (source_choice == 0 ? a : source_choice == 1 ? b : other) ...

:mod:`.conditional_places` then makes the choice outside the call that reads the texture.
"""

from __future__ import annotations

from .. import ast as A
from .array_element_loops import index_resource_array_loops
from .declaration_scopes import declared_names, separate_pointer_names
from .descriptor_heaps import DESCRIPTOR_HEAPS
from .hub_types import call_name, iter_functions
from .local_references import replace_references
from .opaque_structs import _is_opaque
from .resource_array_variables import (
    is_resource_array,
    split_array_parameters,
    split_resource_arrays,
)
from .returned_pointers import inline_resource_functions
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import program_stages
from .statement_split import StatementSplitter, expression_statement

__all__ = ["name_resource_variables"]

# These languages have handles of their own, or keep what the source says.
_KEEPING = frozenset({"", "cgl", "crossgl", "metal", "cuda", "hip", "mojo"})
# WGSL binds every texture on its own, so no parameter can be an array of them.
_WITHOUT_ARRAYS = frozenset({"wgsl", "webgpu"})
_NON_UNIFORM = "NonUniformResourceIndex"


def name_resource_variables(program, target) -> int:
    """Replace the local resource variables of ``program`` in place; returns how many there were."""
    target = str(target or "").lower()
    if target in _KEEPING or not isinstance(program, A.ShaderNode):
        return 0
    index_resource_array_loops(program, target)
    inline_resource_functions(program)
    if target in _WITHOUT_ARRAYS:
        split_array_parameters(
            program,
            {
                (function.name, position)
                for function in _called_functions(program)
                for position, parameter in enumerate(function.parameters or [])
                if is_resource_array(parameter.param_type)
            },
            declared_names(program, include_reads=True),
        )
    functions = [
        function
        for function in iter_functions(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
        and _resource_variables(function)
    ]
    if not functions:
        return 0
    separate_pointer_names(program, _names_resources)
    taken = declared_names(program, include_reads=True)
    split_resource_arrays(program, functions, taken)
    found = 0
    for function in functions:
        variables = _resource_variables(function)
        found += len(variables)
        changing = _changing_names(function, variables)
        kept = [node for node in variables if node.name not in changing]
        for node in kept:
            node.var_type = A.ReferenceType(node.var_type)
        if kept:
            replace_references(program, target, function, kept)
        if changing:
            choices = _Choices(function, changing, taken)
            if choices.are_known():
                _Assignments(program, choices).run()
                choices.replace_uses(function.body)
    return found


def _called_functions(program):
    """The functions of ``program`` that are not the entry point of a stage."""
    entries = {
        id(getattr(stage, "entry_point", None)) for stage in program_stages(program)
    }
    return [node for node in iter_functions(program) if id(node) not in entries]


def _resource_variables(function):
    found = [
        node
        for node in iter_subtree_nodes(function.body)
        if isinstance(node, A.VariableNode) and _names_resources(node.var_type)
    ]
    # :mod:`.descriptor_heaps` finds the type of a heap's element in the variable that it is given to.
    heaps = {node.name for node in _followers(function, found, set(DESCRIPTOR_HEAPS))}
    return [node for node in found if node.name not in heaps]


def _names_resources(declared):
    return _is_opaque(declared) or is_resource_array(declared)


def _assignments(function, names):
    """The assignments in ``function`` to the variables called ``names``."""
    return [
        node
        for node in iter_subtree_nodes(function.body)
        if isinstance(node, A.AssignmentNode)
        and isinstance(node.target, A.IdentifierNode)
        and node.target.name in names
    ]


def _followers(function, variables, names):
    """Those of ``variables`` that are given something which ``names``, or another of them, takes part in."""
    names = set(names)
    values = [(node.name, node.initial_value) for node in variables] + [
        (node.target.name, node.value)
        for node in _assignments(function, {node.name for node in variables})
    ]
    found = set()
    while True:
        more = {name for name, value in values if _names_in(value) & names} - found
        if not more:
            return [node for node in variables if node.name in found]
        found |= more
        names |= more


def _changing_names(function, variables):
    """The names of ``variables`` that are given another resource later, or start as one that is."""
    changing = {node.name for node in variables if node.initial_value is None}
    names = {node.name for node in variables}
    changing.update(node.target.name for node in _assignments(function, names))
    return changing | {node.name for node in _followers(function, variables, changing)}


def _names_in(value):
    return {
        part.name
        for part in iter_subtree_nodes(value)
        if isinstance(part, A.IdentifierNode)
    }


def _number(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


class _Resource:
    """A resource that a variable may name: ``place`` with the ``index`` that varies left out."""

    def __init__(self, place, slot):
        self.place = place
        self.slot = slot  # Where ``place`` holds its index, or ``None``.
        self.is_marked = False  # Whether the index can differ between invocations.

    def named(self, index):
        """An expression that names the resource, with ``index`` where it has one."""
        if self.slot is None:
            return clone(self.place)
        node, field, key = self.slot
        if self.is_marked:
            index = call(_NON_UNIFORM, [index])
        set_child(node, field, key, index)
        return clone(self.place)


class _Choices:
    """What the changing resource variables of a function can name, and the integers that say which it is now."""

    def __init__(self, function, names, taken):
        self.function = function
        self.names = names
        self.integers = {}  # (variable, role) -> the name of its integer.
        for name in sorted(names):
            for role in ("choice", "index"):
                own = f"{name}_{role}"
                while own in taken:
                    own += "_"
                taken.add(own)
                self.integers[name, role] = own
        self.resources = []
        self.numbers = {}  # The text of a resource -> its position in ``resources``.
        self.given = {name: set() for name in names}  # The numbers that each can hold.
        self.sources = {
            name: set() for name in names
        }  # The variables it is copied from.
        self.statements = (
            {}
        )  # id of a declaration or an assignment -> (variable, value)

    def are_known(self):
        """Read every value that a variable is given; whether all of them can be numbered."""
        body = self.function.body
        assignments = set()
        for node in iter_subtree_nodes(body):
            if isinstance(node, A.VariableNode) and node.name in self.names:
                if node.initial_value is not None and not self._read(
                    node.name, node.initial_value
                ):
                    return False
                self.statements[id(node)] = (node.name, node.initial_value)
            elif isinstance(node, A.AssignmentNode) and self._target(node) is not None:
                assignments.add(id(node))
        for statement in _statements(body):
            node = getattr(statement, "expression", statement)
            if id(node) in assignments:
                assignments.discard(id(node))
                name = self._target(node)
                if node.operator != "=" or not self._read(name, node.value):
                    return False
                self.statements[id(node)] = (name, node.value)
        if assignments:
            return False
        self._spread()
        return all(self.given.values())

    def _target(self, node):
        target = node.target
        if isinstance(target, A.IdentifierNode) and target.name in self.names:
            return target.name
        return None

    def _spread(self):
        """A variable that is a copy of another can hold what the other can."""
        changed = True
        while changed:
            changed = False
            for name, sources in self.sources.items():
                size = len(self.given[name])
                self.given[name].update(*(self.given[source] for source in sources))
                changed = changed or len(self.given[name]) != size

    def _read(self, name, value):
        """Number the resources that ``value`` can be; whether that is possible."""
        if isinstance(value, A.TernaryOpNode):
            return is_pure(value.condition) and all(
                self._read(name, arm) for arm in (value.true_expr, value.false_expr)
            )
        if isinstance(value, A.IdentifierNode) and value.name in self.names:
            self.sources[name].add(value.name)
            return True
        found = _resource(value)
        if found is None:
            return False
        text, resource, index = found
        if text not in self.numbers:
            self.numbers[text] = len(self.resources)
            self.resources.append(resource)
        elif index is not None:
            # Which of the two indices it is can depend on the invocation.
            self.resources[self.numbers[text]].is_marked = True
        if call_name(index) == _NON_UNIFORM:
            self.resources[self.numbers[text]].is_marked = True
        self.given[name].add(self.numbers[text])
        return True

    def has_index(self, name):
        return any(self.resources[number].slot for number in self.given[name])

    def choice(self, value):
        """The number of the resource that ``value`` is."""
        if isinstance(value, A.TernaryOpNode):
            return A.TernaryOpNode(
                clone(value.condition),
                self.choice(value.true_expr),
                self.choice(value.false_expr),
            )
        if isinstance(value, A.IdentifierNode) and value.name in self.names:
            return self.integer(value.name, "choice")
        return _number(self.numbers[_resource(value)[0]])

    def index(self, value):
        """The index of the resource that ``value`` is, or ``None`` when none of them has one."""
        if isinstance(value, A.TernaryOpNode):
            arms = [self.index(value.true_expr), self.index(value.false_expr)]
            if arms == [None, None]:
                return None
            arms = [_number(0) if arm is None else arm for arm in arms]
            return A.TernaryOpNode(clone(value.condition), *arms)
        if isinstance(value, A.IdentifierNode) and value.name in self.names:
            if not self.has_index(value.name):
                return None
            return self.integer(value.name, "index")
        index = _resource(value)[2]
        if call_name(index) == _NON_UNIFORM:
            (index,) = index.arguments
        return None if index is None else call("int", [clone(index)])

    def integer(self, name, role):
        return A.IdentifierNode(self.integers[name, role])

    def replace_uses(self, node):
        """Write the resource that each variable names now in the place of the variable."""
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.IdentifierNode) and child.name in self.names:
                set_child(node, field, key, self._named(child.name))
            else:
                self.replace_uses(child)

    def _named(self, name):
        *others, last = sorted(self.given[name])
        named = self.resources[last].named(self.integer(name, "index"))
        for number in reversed(others):
            named = A.TernaryOpNode(
                A.BinaryOpNode(self.integer(name, "choice"), "==", _number(number)),
                self.resources[number].named(self.integer(name, "index")),
                named,
            )
        return named


def _statements(body):
    """The statements that stand in a list of statements under ``body``."""
    for node in iter_subtree_nodes(body):
        for field in (
            "statements",
            "default_case",
            "then_branch",
            "else_branch",
            "body",
        ):
            held = getattr(node, field, None)
            yield from held if isinstance(held, list) else [held]


def _resource(value):
    """``(text, resource, index)`` of a parameter, a global or an element of one, or ``None``."""
    place = clone(value)
    slot = index = None
    node, parent = place, None
    text = ""
    while not isinstance(node, A.IdentifierNode):
        if isinstance(node, A.MemberAccessNode):
            text = f".{node.member}{text}"
            parent, node = node, node.object_expr
        elif isinstance(node, A.ArrayAccessNode):
            position = node.index_expr
            if isinstance(position, A.LiteralNode):
                text = f"[{position.value}]{text}"
            elif slot is None and is_pure(position):
                text = f"[]{text}"
                index = position
                slot = next(
                    (node, field, key)
                    for field, key in child_slot_list(node)
                    if get_child(node, field, key) is position
                )
            else:
                return None
            parent, node = node, node.array_expr
        else:
            return None
    return node.name + text, _Resource(place, slot), index


class _Assignments(StatementSplitter):
    """Writes the declarations and assignments of resource variables as those of their integers."""

    def __init__(self, program, choices):
        super().__init__(program)
        self.choices = choices

    def parts(self, statement):
        choices = self.choices
        node = getattr(statement, "expression", statement)
        if id(node) not in choices.statements:
            return None
        name, value = choices.statements[id(node)]
        written = []
        for role, needed, given in (
            ("choice", len(choices.given[name]) > 1, choices.choice),
            ("index", choices.has_index(name), choices.index),
        ):
            if not needed:
                continue
            own = choices.integers[name, role]
            number = None if value is None else given(value)
            if isinstance(node, A.VariableNode):
                written.append(
                    A.VariableNode(own, A.PrimitiveType("int"), number or _number(0))
                )
            elif number is not None:
                written.append(
                    expression_statement(
                        A.AssignmentNode(A.IdentifierNode(own), number)
                    )
                )
        return written

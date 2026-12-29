"""CUDA's and HIP's shared memory of the launch, as the threadgroup memory argument other targets take.

``extern __shared__ T name[];`` designates the memory whose size the host gives when it launches a kernel. Every such
array of a kernel, and of the functions it calls, starts at the same address (CUDA C++ Programming Guide,
"__shared__"). Metal and OpenCL C kernels take such memory as an argument, so a kernel

.. code-block:: c

    workgroup uint keys[];

becomes one with the parameter ``threadgroup uint* keys @threadgroup(0)``, which :mod:`.host_threadgroup_memory` sizes
where a target fixes the size in the shader. A function that names the memory takes the pointer as its last argument.
Further arrays of a function are pointers to the same address. CUDA and HIP output keeps the arrays, in the functions
that name them.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import child_slots, clone, get_child
from .unsized_arrays import is_launch_sized
from .warp import _entries
from .written_stage_inputs import _declared_names, _global_names

__all__ = ["pass_launch_sized_memory"]

_KEEPS = frozenset({"cuda", "hip"})
_NAME = "launch_sized_memory"


def _nodes(node):
    """``node`` and every node below it."""
    pending = [node]
    while pending:
        node = pending.pop()
        yield node
        pending += [get_child(node, *slot) for slot in child_slots(node)]


def _element(variable):
    declared = variable.var_type
    return declared.element_type if isinstance(declared, A.ArrayType) else None


def _pointer(element):
    return A.PointerType(clone(element), address_space="threadgroup")


class _Function:
    """The launch-sized arrays that a function declares or names, and what it calls."""

    def __init__(self, function, shared):
        self.node = function
        self.generics = {getattr(g, "name", g) for g in function.generic_params or []}
        self.arrays, self.calls = [], []
        names = set()
        for node in _nodes(function.body):
            if isinstance(node, A.VariableNode) and is_launch_sized(node):
                self.arrays.append(node)
            elif isinstance(node, A.IdentifierNode):
                names.add(node.name)
            elif isinstance(node, A.FunctionCallNode):
                self.calls.append(node)
        own = _declared_names(function) if shared else ()
        self.shared = [
            variable
            for name, variable in shared.items()
            if name in names and name not in own
        ]
        self.name = self.element = None

    def elements(self):
        """The element types of the arrays, but those that name a type parameter."""
        found = [_element(v) for v in (*self.arrays, *self.shared)]
        return [t for t in found if t is not None and str(t) not in self.generics]


def pass_launch_sized_memory(program, target) -> None:
    """Give the kernels of ``program`` whose shared memory the launch sizes an argument that is this memory."""
    if not isinstance(program, A.ShaderNode):
        return
    shared = {
        variable.name: variable
        for variable in program.global_variables or []
        if isinstance(variable, A.VariableNode) and is_launch_sized(variable)
    }
    functions = [
        _Function(function, shared)
        for function in iter_functions(program)
        if isinstance(function.body, A.BlockNode)
    ]
    if target in _KEEPS:
        for function in functions:
            _declare_in_function(function)
        _drop_globals(program, shared)
        return
    # A call names every function of its name, so they take the memory together.
    users = {f.node.name for f in functions if f.arrays or f.shared}
    if not users:
        return
    while True:
        callers = {
            f.node.name
            for f in functions
            if any(call_name(call) in users for call in f.calls)
        }
        if callers <= users:
            break
        users |= callers
    entries = {id(entry) for entry in _entries(program)}
    using = [f for f in functions if f.node.name in users]
    known = [t for f in using if id(f.node) in entries for t in f.elements()]
    known += [t for f in using for t in f.elements()]
    if not known or not any(id(f.node) in entries for f in using):
        return
    taken = _global_names(program) - set(shared)
    for function in using:
        _add_parameter(function, known[0], taken, id(function.node) in entries)
    elements = {function.node.name: function.element for function in using}
    for function in using:
        _pass_on(function, elements)
    _drop_globals(program, shared)


def _drop_globals(program, shared):
    if shared:
        program.global_variables = [
            v for v in program.global_variables or [] if shared.get(v.name) is not v
        ]


def _declare_in_function(function):
    """Declare the arrays of the program that ``function`` names in its body, which designates the same memory."""
    body = function.node.body
    body.statements = [*map(clone, function.shared), *body.statements]


def _add_parameter(function, common, taken, is_entry):
    """Declare the parameter of ``function`` and its arrays as pointers to the same address."""
    node = function.node
    own = function.elements()
    function.element = own[0] if own and not function.generics else common
    declared = [v.name for v in (*function.arrays, *function.shared)]
    named = [
        v
        for v in (*function.arrays, *function.shared)
        if str(_element(v)) == str(function.element)
        and declared.count(v.name) == 1
        and [
            n.name
            for n in (*node.parameters, *_nodes(node.body))
            if isinstance(n, (A.ParameterNode, A.VariableNode))
        ].count(v.name)
        <= 1
    ]
    held = named[0] if named else None
    if held is not None and held.name not in taken:
        function.name = held.name
    else:
        held, function.name = None, _NAME
        while function.name in taken | _declared_names(node):
            function.name += "_"
    attributes = (
        [A.AttributeNode("threadgroup", [A.LiteralNode(0, A.PrimitiveType("int"))])]
        if is_entry
        else []
    )
    parameter = A.ParameterNode(
        function.name,
        _pointer(function.element),
        attributes=attributes,
        qualifiers=["threadgroup"],
    )
    node.parameters = [*(node.parameters or []), parameter]
    for variable in function.arrays:
        if variable is held:
            _drop(node.body, variable)
        else:
            _point(function, variable)
    aliases = []
    for variable in function.shared:
        if variable is not held:
            alias = A.VariableNode(variable.name, clone(variable.var_type))
            _point(function, alias)
            aliases.append(alias)
    node.body.statements = [*aliases, *node.body.statements]


def _memory(function, element):
    """The memory of ``function`` as a pointer to ``element``."""
    memory = A.IdentifierNode(function.name)
    if str(element) == str(function.element):
        return memory
    return A.PointerReinterpretNode(memory, _pointer(element))


def _point(function, variable):
    element = _element(variable)
    variable.var_type = _pointer(element)
    variable.qualifiers = []
    variable.initial_value = _memory(function, element)


def _drop(block, variable):
    for node in _nodes(block):
        if isinstance(node, A.BlockNode):
            node.statements = [s for s in node.statements if s is not variable]


def _pass_on(function, elements):
    for call in function.calls:
        element = elements.get(call_name(call))
        if element is not None:
            call.arguments.append(_memory(function, element))

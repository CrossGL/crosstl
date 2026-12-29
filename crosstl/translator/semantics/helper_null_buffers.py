"""Helper functions that ask whether a buffer is null, for :mod:`.buffer_identity`.

PyTorch's optimizers hand an optional buffer to the function that updates one element::

    void adam_math(device float& grad, ..., device const float* grad_scale) {
      if (grad_scale) { grad /= *grad_scale; }

The kernel knows from a constant whether the host passed the buffer. :func:`answer_helpers` hands the answer on:

.. code-block:: c

    void adam_math(device float& grad, ..., device const float* grad_scale, bool grad_scale_is_null) {
      if (!grad_scale_is_null) { grad /= *grad_scale; }

A texture that ``is_null_texture`` asks about is handed on the same way.

The address of an element is never null. A parameter that some call gives another pointer keeps its question.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name

__all__ = ["answer_helpers", "unmoved"]


def unmoved(function, names):
    """``names`` without the pointers that ``function`` moves, takes the address of or hides by a variable."""
    kept = set(names)
    if not kept:
        return kept
    for node in function.body.walk():
        if isinstance(node, A.VariableNode):
            kept.discard(node.name)
        elif isinstance(node, A.AssignmentNode):
            kept.discard(getattr(node.target, "name", None))
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            kept.discard(getattr(node.operand, "name", None))
    return kept


def _is_pointer(declared):
    # The import of CUDA, HIP and OpenCL writes ``ptr<f32>``.
    return isinstance(declared, A.PointerType) or getattr(declared, "name", "") == "ptr"


def _is_element_address(argument):
    return (
        isinstance(argument, A.UnaryOpNode)
        and argument.operator == "&"
        or isinstance(argument, A.BinaryOpNode)
        and argument.operator in ("+", "-")
    )


class _Helpers:
    """The pointer parameters of helpers, by function and position, whose callers know whether they are null."""

    def __init__(self, functions, kernels, asks, is_texture):
        self.kernels = kernels
        self.functions = {}
        for function in functions:
            self.functions.setdefault(function.name, []).append(function)
        self.pointers = {
            id(function): unmoved(
                function,
                (
                    parameter.name
                    for parameter in function.parameters or []
                    if _is_pointer(parameter.param_type)
                    or (is_texture is not None and is_texture(parameter.param_type))
                ),
            )
            for function in functions
            if function.body is not None and id(function) not in kernels
        }
        self.calls = {}
        self.asked = {}
        waiting = [
            (function, position)
            for function in functions
            for position, parameter in enumerate(function.parameters or [])
            if parameter.name in self.pointers.get(id(function), ())
            and asks(function, parameter.name)
        ]
        if not waiting:
            return
        for function in functions:
            for node in function.body.walk() if function.body is not None else ():
                if isinstance(node, A.FunctionCallNode):
                    self.calls.setdefault(call_name(node), []).append((function, node))
        while waiting:
            function, position = waiting.pop()
            if (id(function), position) in self.asked:
                continue
            self.asked[id(function), position] = function
            for caller, call in self.calls.get(function.name, ()):
                passed = self._parameter(caller, self._argument(call, position))
                if passed is not None:
                    waiting.append((caller, passed))
        self._drop_unanswered()

    @staticmethod
    def _argument(call, position):
        arguments = call.arguments or []
        return arguments[position] if position < len(arguments) else None

    def _parameter(self, caller, argument):
        """The position of the parameter of the helper ``caller`` that ``argument`` is, or ``None``."""
        name = argument.name if isinstance(argument, A.IdentifierNode) else None
        if name not in self.pointers.get(id(caller), ()):
            return None
        return [p.name for p in caller.parameters].index(name)

    def _is_answered(self, function, position):
        if len(self.functions[function.name]) != 1:
            return False
        calls = self.calls.get(function.name, ())
        if all(_is_element_address(self._argument(c, position)) for _, c in calls):
            return False  # It never is null, which the targets assume of every pointer.
        for caller, call in calls:
            argument = self._argument(call, position)
            if len(call.arguments or []) != len(function.parameters):
                return False
            if _is_element_address(argument):
                continue
            if id(caller) in self.kernels:
                buffers, _ = self.kernels[id(caller)]
                if getattr(argument, "name", None) not in buffers:
                    return False
            elif (id(caller), self._parameter(caller, argument)) not in self.asked:
                return False
        return True

    def _drop_unanswered(self):
        dropped = True
        while dropped:
            dropped = [
                key
                for key, function in self.asked.items()
                if not self._is_answered(function, key[1])
            ]
            for key in dropped:
                del self.asked[key]


def answer_helpers(functions, kernels, asks, rewrite, is_texture=None) -> int:
    """Give the helpers in ``functions`` that ask whether a parameter is null the answer; returns how many asked.

    ``kernels`` has the buffers and the constants of each kernel by its id, ``asks(function, name)`` tells whether a
    function asks, and ``rewrite(function, name, answer)`` puts the answer in place of its questions.
    ``is_texture(type)`` tells the parameters that are textures, on targets where those need an answer.
    """
    helpers = _Helpers(functions, kernels, asks, is_texture)
    names, rewrites = {}, 0
    for (key, position), function in helpers.asked.items():
        taken = {parameter.name for parameter in function.parameters}
        taken |= {n.name for n in function.body.walk() if hasattr(n, "name")}
        name = f"{function.parameters[position].name}_is_null"
        while name in taken:
            name += "_"
        names[key, position] = name
    for (key, position), function in helpers.asked.items():
        name = names[key, position]
        rewrites += rewrite(function, function.parameters[position].name, name)
        for caller, call in helpers.calls.get(function.name, ()):
            argument = call.arguments[position]
            if _is_element_address(argument):
                answer = A.LiteralNode(False, A.PrimitiveType("bool"))
            elif id(caller) in kernels:
                answer = kernels[id(caller)][1].read(argument.name, "null")
            else:
                passed = [p.name for p in caller.parameters].index(argument.name)
                answer = A.IdentifierNode(names[id(caller), passed])
            call.arguments = call.args = [*call.arguments, answer]
        function.parameters = [
            *function.parameters,
            A.ParameterNode(name, A.PrimitiveType("bool")),
        ]
    return rewrites

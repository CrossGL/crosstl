"""Buffer blocks passed to functions, for GLSL output.

CrossGL lets a function take a buffer block, ``int read(Block b @glsl_buffer_block(std430))``, and be called with a
module block, ``read(settings)``. A GLSL block is not a type, so no parameter can have it (GLSL 4.60 section 4.3.9).
:func:`specialize_block_parameters` copies such a function for each block it is called with, without the parameter:
the copy names the block itself, ``read_settings()``. An argument that is not a module block, such as an element of
an array of blocks, is refused.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declaration_scopes import ScopedRenamer, declared_names, read_names
from .hub_types import call_name, iter_functions
from .rewrite import clone
from .scoped_walk import program_stages

__all__ = ["BlockParameterUnsupportedError", "specialize_block_parameters"]

_TARGETS = frozenset({"opengl", "glsl", "gles", "essl", "webgl"})


class BlockParameterUnsupportedError(TranslationDiagnostic):
    """A call that passes a function something else than a module block where it takes a buffer block."""

    def __init__(self, function, parameter, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = ("opengl.glsl-buffer-block.parameter",)
        super().__init__(
            f"'{function}' takes the buffer block '{parameter}', and a call does not name a module block for it; "
            "GLSL has no parameter of a block type (GLSL 4.60 section 4.3.9)",
            target="opengl",
            code=f"{CODE_PREFIX}opengl-buffer-block-parameter-unsupported",
        )


def _is_block(node):
    return any(
        str(getattr(attribute, "name", "")).lower() == "glsl_buffer_block"
        for attribute in getattr(node, "attributes", None) or []
    )


def specialize_block_parameters(program, target) -> None:
    """Replace the functions of ``program`` that take buffer blocks with copies that name the blocks."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    entries = {
        id(getattr(stage, "entry_point", None)) for stage in program_stages(program)
    }
    taking = {}
    for function in iter_functions(program):
        if id(function) not in entries and any(
            _is_block(parameter) for parameter in function.parameters or []
        ):
            taking.setdefault(function.name, []).append(function)
    if taking:
        _Specializer(program, taking).run()


class _Specializer:
    def __init__(self, program, taking):
        self.program = program
        self.taking = taking
        self.copies = {}
        self.blocks = {
            variable.name
            for variable in getattr(program, "global_variables", None) or []
            if _is_block(variable)
        }
        self.taken = declared_names(program) | read_names(program)
        self.taken |= {str(function.name) for function in iter_functions(program)}

    def run(self):
        for function in list(iter_functions(self.program)):
            if not self.is_taking(function):
                self.rewrite_calls(function)
        containers = [(self.program, "functions")]
        containers += [
            (stage, "local_functions") for stage in program_stages(self.program)
        ]
        for owner, field in containers:
            functions = []
            for function in getattr(owner, field, None) or []:
                if self.is_taking(function):
                    functions += self.copies.get(id(function), {}).values()
                else:
                    functions.append(function)
            if getattr(owner, field, None):
                setattr(owner, field, functions)

    def is_taking(self, function):
        return any(function is known for known in self.taking.get(function.name, ()))

    def rewrite_calls(self, function):
        for node in list(getattr(function.body, "walk", tuple)()):
            if isinstance(node, A.FunctionCallNode) and call_name(node) in self.taking:
                self.rewrite_call(node)

    def rewrite_call(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        found = [
            function
            for function in self.taking[name]
            if len(function.parameters) == len(arguments)
        ]
        if len(found) != 1:
            return
        (function,) = found
        blocks, values = {}, []
        for parameter, argument in zip(function.parameters, arguments):
            if not _is_block(parameter):
                values.append(argument)
            elif (
                isinstance(argument, A.IdentifierNode) and argument.name in self.blocks
            ):
                blocks[parameter.name] = argument.name
            else:
                raise BlockParameterUnsupportedError(
                    name,
                    parameter.name,
                    source_location=getattr(node, "source_location", None),
                )
        node.function = A.IdentifierNode(self.copy(function, blocks).name)
        node.name = node.function
        node.arguments = node.args = values

    def copy(self, function, blocks):
        """The copy of ``function`` whose block parameters are the module blocks ``blocks`` maps them to."""
        copies = self.copies.setdefault(id(function), {})
        key = tuple(sorted(blocks.items()))
        if key in copies:
            return copies[key]
        copied = copies[key] = clone(function)
        renamer = ScopedRenamer(self.taken, lambda node: node.name in blocks.values())
        copied.name = "_".join([function.name, *blocks.values()])
        if copied.name in self.taken:
            copied.name = renamer.fresh(copied.name)
        self.taken.add(copied.name)
        copied.parameters = [
            parameter for parameter in copied.parameters if not _is_block(parameter)
        ]
        renames = dict(blocks)
        for parameter in copied.parameters:
            if parameter.name in blocks.values():
                renames[parameter.name] = parameter.name = renamer.fresh(parameter.name)
        if isinstance(copied.body, A.BlockNode):
            renamer.statements(copied.body.statements or [], renames)
            # The blocks it passes on are now module blocks.
            self.rewrite_calls(copied)
        return copied

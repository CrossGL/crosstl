"""Storage image parameters take the texel format of the images passed to them, for CUDA and HIP.

A storage image's declaration names the format of its texels (``layout(r32f) uniform image2D c``, GLSL 4.60 section
4.4.6.2, or ``RWTexture2D<float2>``), and a function parameter usually does not. Direct3D, Vulkan and Metal convert
texels in hardware, by the format of the bound view, so the function reads the same values either way. A CUDA or HIP
surface, and the linear memory of a texel buffer, hold untyped elements: the generated code converts them, and a
function that did not know the format read each texel as four components.

:func:`format_image_parameters` gives every such parameter the format attributes (``@r32f``, ``@format``, ``@texel``)
of the images passed to it, following calls from the entry points down. A function called with images of different
formats is written once for each combination. A parameter that names a format keeps it.
"""

from __future__ import annotations

import re
from copy import deepcopy

from .. import ast as A
from ..refusals import CudaRefusal, HipRefusal
from ..validation import IMAGE_FORMAT_METADATA_NAMES
from ..wide_image_types import STORAGE_IMAGE_PREFIXES
from .hub_types import call_name, type_from_node
from .rewrite import child_slots, get_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["format_image_parameters", "infer_surface_assignments"]

TARGETS = frozenset({"cuda", "hip"})
_IMAGE_PREFIXES = STORAGE_IMAGE_PREFIXES
_SURFACE = re.compile(r"(i|u)?image(?:1D|2D|3D|1DArray|2DArray|Cube|CubeArray)")
_COMPONENTS = {"f": ("float", "vec"), "i": ("int", "ivec"), "u": ("uint", "uvec")}


def infer_surface_assignments(program, target):
    """Use consistent whole-load destinations to type otherwise unformatted CrossGL surfaces.

    CUDA and HIP need one element size for every read and write of a surface. Record it on the declaration
    before propagating formats to helpers. An enclosing expression such as a swizzle or dot product gives
    no evidence about the element size. Explicit formats and view types always win.
    """
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    candidates = {}
    for holder in [program, *program_stages(program)]:
        field = "global_variables" if holder is program else "local_variables"
        for variable in getattr(holder, field, None) or []:
            if not isinstance(variable, A.VariableNode):
                continue
            image = _SURFACE.fullmatch(_image_type(variable.var_type) or "")
            if image and not _format_attributes(variable):
                candidates[(variable.name, id(variable.var_type))] = (
                    variable,
                    image.group(1) or "f",
                )
    if candidates:
        walker = _SurfaceAssignments(program, candidates, target)
        walker.run_program()
        for variable, spelling in walker.inferred.items():
            variable.attributes = [
                *(variable.attributes or []),
                A.AttributeNode("texel", [A.IdentifierNode(spelling)]),
            ]


class _SurfaceAssignments(ScopedWalker):
    """Match a use to its declaration by the name and type node in scope, accounting for shadowing."""

    def __init__(self, program, candidates, target):
        super().__init__(program)
        self.candidates = candidates
        self.refusal = CudaRefusal if target == "cuda" else HipRefusal
        self.inferred = {}

    def visit_declaration(self, node):
        self._load(node.initial_value, node.var_type)

    def visit(self, node):
        if (
            isinstance(node, A.AssignmentNode)
            and node.operator == "="
            and isinstance(node.value, A.FunctionCallNode)
        ):
            self._load(node.value, self.scope.node_type(node.target))

    def _load(self, call, destination):
        if (
            not isinstance(call, A.FunctionCallNode)
            or call_name(call) != "imageLoad"
            or len(call.arguments or ()) != 2
            or "imageLoad" in self.scope.functions
        ):
            return
        name = _root_name(call.arguments[0])
        candidate = self.candidates.get((name, id(self.scope.lookup(name))))
        if candidate is None:
            return
        variable, kind = candidate
        value = type_from_node(destination)
        if value is None:
            return
        if value.kind != kind or value.bits != 32 or value.lanes not in (1, 2, 4):
            raise self.refusal(
                f"Cannot determine the surface element of '{name}' from this imageLoad destination. "
                "Declare its format or @texel type."
            )
        scalar, vector = _COMPONENTS[kind]
        spelling = scalar if value.lanes == 1 else f"{vector}{value.lanes}"
        previous = self.inferred.setdefault(variable, spelling)
        if previous != spelling:
            raise self.refusal(
                f"Conflicting imageLoad destinations for '{name}' ({previous} and {spelling}). "
                "Declare its format or @texel type."
            )


def format_image_parameters(program, target) -> int:
    """Write the formats of storage image arguments on the parameters; returns how many functions were copied."""
    if (
        not isinstance(program, A.ShaderNode)
        or str(target or "").lower() not in TARGETS
        or not any(
            _takes_unformatted_image(function)
            for _owner, function in _functions(program)
        )
    ):
        return 0
    return _FormatPropagation(program).run()


def _functions(program):
    """``(owning list, function)`` for every function that a call can name."""
    owners = [getattr(program, "functions", None)]
    owners += [
        getattr(stage, "local_functions", None) for stage in program_stages(program)
    ]
    for owner in owners:
        for function in list(owner or []):
            if isinstance(function, A.FunctionNode):
                yield owner, function


def _image_type(declared):
    """The storage image type ``declared`` names, arrays of images included, or ``None``."""
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    name = getattr(declared, "name", None)
    name = name if isinstance(name, str) else str(declared or "")
    return name if name.startswith(_IMAGE_PREFIXES) else None


def _format_attributes(declaration):
    """The attributes of ``declaration`` that name its texel format."""
    found = []
    for attribute in getattr(declaration, "attributes", None) or []:
        name = str(getattr(attribute, "name", "") or "").lower()
        if name in IMAGE_FORMAT_METADATA_NAMES or name in {"format", "texel"}:
            found.append(attribute)
    return found


def _spelled(attributes):
    """A key equal for equal lists of format attributes."""
    return tuple(
        (
            str(attribute.name).lower(),
            tuple(
                str(getattr(argument, "name", getattr(argument, "value", argument)))
                for argument in attribute.arguments
            ),
        )
        for attribute in attributes
    )


def _parameters(function):
    return getattr(function, "parameters", None) or []


def _unformatted_positions(function):
    return [
        index
        for index, parameter in enumerate(_parameters(function))
        if _image_type(parameter_type(parameter)) and not _format_attributes(parameter)
    ]


def _takes_unformatted_image(function):
    return bool(_unformatted_positions(function))


def _nodes(root):
    stack, seen = [root], set()
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, A.ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(get_child(node, field, key) for field, key in child_slots(node))


class _FormatPropagation:
    """Follows the calls of a program from its entry points, one function and set of argument formats at a time."""

    def __init__(self, program):
        self.program = program
        self.owners = {}
        self.overloads = {}
        for owner, function in _functions(program):
            self.owners[id(function)] = owner
            self.overloads.setdefault(function.name, []).append(function)
        self.names = {
            node.name
            for node in _nodes(program)
            if isinstance(getattr(node, "name", None), str)
        }
        self.program_images = self._images(
            getattr(program, "global_variables", None) or []
        )
        # ``(ids of the overloads, spelled formats)`` to the name of the functions written for them.
        self.written = {}
        self.originals = {}
        self.copies = 0
        # A copy shares everything above the function: its parent links must not drag the program along.
        self.shared = {id(program): program}
        self.shared.update((id(stage), stage) for stage in program_stages(program))
        self.pending = []

    def run(self):
        for stage in program_stages(self.program):
            entry = getattr(stage, "entry_point", None)
            if isinstance(entry, A.FunctionNode):
                images = dict(self.program_images)
                images.update(
                    self._images(getattr(stage, "local_variables", None) or [])
                )
                self.pending.append((entry, images))
        while self.pending:
            self._follow_calls(*self.pending.pop())
        return self.copies

    @staticmethod
    def _images(declarations):
        """Declared name to format attributes for every storage image among ``declarations``."""
        images = {}
        for declaration in declarations:
            name = getattr(declaration, "name", None)
            if isinstance(name, str) and _image_type(parameter_type(declaration)):
                images[name] = _format_attributes(declaration)
        return images

    def _follow_calls(self, function, images):
        scope = dict(images)
        for parameter in _parameters(function):
            scope.pop(parameter.name, None)
        scope.update(self._images(_parameters(function)))
        for node in list(_nodes(getattr(function, "body", None))):
            if isinstance(node, A.FunctionCallNode):
                self._bind_call(node, scope, images)

    def _bind_call(self, call, scope, images):
        arguments = list(getattr(call, "arguments", None) or [])
        name = call_name(call)
        overloads = [
            function
            for function in self.overloads.get(name, ())
            if self._accepts(function, arguments, scope)
        ]
        if not overloads:
            return
        # Overloads that differ in other parameters are written together, and the call still chooses among them.
        positions = _unformatted_positions(self._original(overloads[0]))
        formats = [
            self._argument_format(arguments, index, scope) for index in positions
        ]
        overload_ids = tuple(id(function) for function in overloads)
        key = (overload_ids, tuple(_spelled(attributes) for attributes in formats))
        written = self.written.get(key)
        if written is None:
            first = not any(ids == overload_ids for ids, _formats in self.written)
            written = name if first else self._fresh_name(name)
            self.written[key] = written
            for function in overloads:
                self._write(function, written, first, positions, formats, images)
        if written != name:
            call.function = (
                A.IdentifierNode(written)
                if isinstance(call.function, A.IdentifierNode)
                else written
            )

    @staticmethod
    def _accepts(function, arguments, scope):
        """Whether a call can name ``function``: storage images stand exactly where it takes them."""
        parameters = _parameters(function)
        if len(arguments) > len(parameters):
            return False
        return all(
            bool(_image_type(parameter_type(parameter)))
            == (_root_name(argument) in scope)
            for parameter, argument in zip(parameters, arguments)
        )

    @staticmethod
    def _argument_format(arguments, index, scope):
        if index >= len(arguments):
            return []
        return scope.get(_root_name(arguments[index]), [])

    def _original(self, function):
        """``function`` as the program wrote it, before any format was written on it."""
        if id(function) not in self.originals:
            self.originals[id(function)] = (
                deepcopy(function, dict(self.shared))
                if _takes_unformatted_image(function)
                else function
            )
        return self.originals[id(function)]

    def _write(self, function, name, in_place, positions, formats, images):
        original = self._original(function)
        if not in_place:
            owner = self.owners[id(function)]
            place = next(i for i, item in enumerate(owner) if item is function)
            function = deepcopy(original, dict(self.shared))
            function.name = name
            owner.insert(place, function)
            self.copies += 1
        for index, attributes in zip(positions, formats):
            parameter = _parameters(function)[index]
            parameter.attributes = [*(parameter.attributes or []), *attributes]
        self.pending.append((function, images))

    def _fresh_name(self, name):
        number = 2
        while f"{name}_texels{number}" in self.names:
            number += 1
        self.names.add(f"{name}_texels{number}")
        return f"{name}_texels{number}"


def _root_name(expression):
    """The variable an image argument names, through array subscripts."""
    while isinstance(expression, A.ArrayAccessNode):
        expression = expression.array_expr
    return expression.name if isinstance(expression, A.IdentifierNode) else None

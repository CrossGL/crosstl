"""Fragment inputs that a target does not have but whose values follow from what it does have.

* Metal, WebGPU and WebGL shade every pixel of a render target on its own, or every sample of it. They have no shading
  rate for a draw or a primitive, and Metal's rasterization rate map makes the render target itself smaller. So the
  rate of a fragment, ``gl_ShadingRateEXT`` and ``SV_ShadingRate``, is 1x1, which both write as 0, ``gl_FragSizeEXT``
  is ``(1, 1)``, and ``gl_FragInvocationCountEXT`` is 1 or the number of samples.
* MSL takes one ``[[barycentric_coord]]`` input with one interpolation in each fragment function (MSL 3.2 section
  5.2.3.3), and naga one ``@builtin(barycentric)``. A stage that reads ``gl_BaryCoordEXT`` and
  ``gl_BaryCoordNoPerspEXT`` takes the first and computes the second.

The linear weights ``l`` follow from the perspective-correct weights ``b`` and ``W``, the ``1/w`` that the fragment's
position holds. With the ``w`` of the three vertices, ``b[i] = (l[i] / w[i]) / W``, so ``q = b * W`` is ``l[i] / w[i]``,
which is linear on the screen. The weights ``l`` have the sum 1 everywhere, so the vector ``w`` is at right angles to
both derivatives of ``q``. It is a multiple of their cross product ``c``, and ``l = q * c / dot(q, c)``.

An input that the entry point declares itself, as a parameter or as a member of its structure, becomes a local variable.
A variable of the stage that holds such an input, as SPIR-V has them, is removed, and its reads are the value.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_input_reads import _builtin_of, _declared, _fresh, _program_names
from .hub_types import iter_functions
from .nested_stage_interfaces import interface_type_names
from .received_inputs import receive_apart, release_structure
from .rewrite import child_slot_list, clone, get_child, set_child
from .stage_varyings import int_literal
from .written_stage_inputs import _entries, _walk

__all__ = ["ABSENT_INPUT_WORDS", "compute_absent_fragment_inputs"]

# Parts of the names, in lower case, that this pass looks for.
ABSENT_INPUT_WORDS = (
    "shadingrate",
    "fragsize",
    "fraginvocationcount",
    "barycoord",
    "barycentric",
)

# Targets that shade each pixel on its own.
_FIXED_RATE_TARGETS = frozenset({"metal", "wgsl", "webgpu", "webgl"})
_ONE_BARYCENTRIC_TARGETS = frozenset({"metal", "wgsl", "webgpu"})
_RATE, _SIZE = "gl_ShadingRateEXT", "gl_FragSizeEXT"
_COUNT = "gl_FragInvocationCountEXT"
_FIXED = frozenset({_RATE, _SIZE, _COUNT})
_LINEAR = frozenset({"gl_BaryCoordNoPerspEXT", "gl_BaryCoordNoPerspNV"})
_PERSPECTIVE = frozenset({"gl_BaryCoordEXT", "gl_BaryCoordNV"})
_PER_SAMPLE = frozenset({"gl_SampleID", "gl_SamplePosition"})
_FRAGMENT = frozenset({"fragment"})
_HELPER = "crossgl_linear_barycentrics"


def _call(name, *arguments):
    return A.FunctionCallNode(A.IdentifierNode(name), list(arguments))


def _vec3():
    return A.VectorType(A.PrimitiveType("float"), 3)


def _binary(left, operator, right):
    return A.BinaryOpNode(left, operator, right)


def _input_of(declaration):
    """The GLSL name of the built-in input that ``declaration`` receives, or ``None``."""
    for attribute in getattr(declaration, "attributes", None) or []:
        # HLSL has one name for the rate of a fragment and the one that a vertex or mesh shader asks for.
        if str(attribute.name).lower().rstrip("0123456789") == "sv_shadingrate":
            return _RATE
    return _builtin_of(declaration)


def _is_input(variable):
    """Whether ``variable`` is an input of its stage."""
    words = [
        *(getattr(variable, "attributes", None) or []),
        *(getattr(variable, "qualifiers", None) or []),
    ]
    return any(
        str(getattr(word, "name", word)).lower() in {"in", "input"} for word in words
    )


class _Inputs:
    """The fragment entry point ``entry`` and what it and the functions it may call read."""

    def __init__(self, program, entry, functions, structs):
        self.program, self.entry, self.structs = program, entry, structs
        self.functions = [entry, *(f for f in functions if f is not entry)]
        self.variables = {
            variable.name: variable
            for holder in self.holders()
            for variable in holder
            if _is_input(variable) and _input_of(variable)
        }
        self.hidden = _program_names(program) - self.variables.keys()
        self.carried = [
            (parameter, None)
            for parameter in entry.parameters or []
            if _input_of(parameter)
        ]
        for parameter in entry.parameters or []:
            struct = structs.get(getattr(parameter.param_type, "name", None))
            for member in getattr(struct, "members", None) or []:
                if _input_of(member):
                    self.carried.append((parameter, member))

    def holders(self):
        """The lists that hold the variables which the entry point sees."""
        yield self.program.global_variables or []
        for stage in (getattr(self.program, "stages", None) or {}).values():
            if getattr(stage, "entry_point", None) is self.entry:
                yield stage.local_variables or []

    def reads(self, names):
        """The names of the built-ins ``names`` that the stage reads or its entry point receives."""
        found = {
            name
            for parameter, member in self.carried
            for name in [_input_of(member or parameter)]
            if name in names
        }
        found |= names & {_input_of(v) for v in self.variables.values()}
        for function in self.functions:
            hidden = None
            for node in _walk(function.body) if function.body is not None else ():
                if isinstance(node, A.IdentifierNode) and node.name in names:
                    if hidden is None:
                        hidden = self.hidden | _declared(function)
                    if node.name not in hidden:
                        found.add(node.name)
        return found

    def per_sample(self):
        """Whether the function runs once for each sample, as it does when it takes a sample's number."""
        declarations = [member or parameter for parameter, member in self.carried]
        declarations += self.entry.parameters or []
        for parameter in self.entry.parameters or []:
            struct = self.structs.get(getattr(parameter.param_type, "name", None))
            declarations += getattr(struct, "members", None) or []
        words = {
            str(getattr(word, "name", word)).lower()
            for declaration in declarations
            for word in [
                *(getattr(declaration, "attributes", None) or []),
                *(getattr(declaration, "qualifiers", None) or []),
            ]
        }
        return "sample" in words or bool(self.reads(_PER_SAMPLE))

    def replace(self, names, value):
        """Write ``value(name, type)`` for each read of the built-ins ``names``; ``type`` is ``None`` without a variable."""
        held = {
            name: variable
            for name, variable in self.variables.items()
            if _input_of(variable) in names
        }

        def written(name):
            if name not in held:
                return value(name, None)
            return value(_input_of(held[name]), held[name].var_type)

        for function in self.functions:
            if function.body is None:
                continue
            wanted = (names | held.keys()) - self.hidden - _declared(function)
            if wanted:
                _replace(function.body, wanted, written)
        for holder in self.holders():
            holder[:] = [v for v in holder if held.get(v.name) is not v]

    def declare(self, names, value):
        """Make the inputs ``names`` that the entry point declares local variables of ``value(name, type)``."""

        def received(declaration):
            if _input_of(declaration) in names:
                return None
            return clone(declaration)

        def held(declaration, place):
            if place is not None:
                return place
            kind = getattr(declaration, "member_type", None) or declaration.param_type
            return value(_input_of(declaration), kind)

        for parameter in dict.fromkeys(
            parameter
            for parameter, member in self.carried
            if _input_of(member or parameter) in names
        ):
            struct = self.structs.get(getattr(parameter.param_type, "name", None))
            if struct is not None and struct.name in interface_type_names(
                self.program, without=_FRAGMENT
            ):
                # Another stage writes the structure, and its shading rate is the one that it asks for.
                continue
            receive_apart(
                self.program, self.structs, self.entry, parameter, received, held
            )
            if struct is not None:
                release_structure(self.program, struct)


def _replace(node, names, value):
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode) and child.name in names:
            set_child(node, field, key, value(child.name))
        elif isinstance(child, A.ASTNode):
            _replace(child, names, value)


def _fix_rates(inputs):
    names = inputs.reads(_FIXED)
    if not names:
        return
    count = "gl_NumSamples" if _COUNT in names and inputs.per_sample() else None

    def value(name, declared):
        if name == _SIZE:
            element = getattr(getattr(declared, "element_type", None), "name", "int")
            size = {"int": "ivec2", "uint": "uvec2"}.get(element, "vec2")
            return _call(size, int_literal(1), int_literal(1))
        if name == _COUNT:
            return A.IdentifierNode(count) if count else int_literal(1)
        if getattr(declared, "name", None) == "uint":
            return _call("uint", int_literal(0))
        return int_literal(0)

    inputs.declare(names, value)
    inputs.replace(names, value)


def _linear_weights():
    """``vec3 crossgl_linear_barycentrics(vec3 weights, float inverse_w)``."""

    def name(text):
        return A.IdentifierNode(text)

    body = [
        A.VariableNode(
            "scaled", _vec3(), _binary(name("weights"), "*", name("inverse_w"))
        ),
        A.VariableNode(
            "depths",
            _vec3(),
            _call(
                "cross", _call("dFdx", name("scaled")), _call("dFdy", name("scaled"))
            ),
        ),
        A.ReturnNode(
            _binary(
                _binary(name("scaled"), "*", name("depths")),
                "/",
                _call("dot", name("scaled"), name("depths")),
            )
        ),
    ]
    return A.FunctionNode(
        _HELPER,
        _vec3(),
        [
            A.ParameterNode("weights", _vec3()),
            A.ParameterNode("inverse_w", A.PrimitiveType("float")),
        ],
        A.BlockNode(body),
    )


def _derive_linear_weights(inputs):
    linear = inputs.reads(_LINEAR)
    if not linear or not inputs.reads(_PERSPECTIVE):
        return False
    weights = _call(
        _HELPER,
        A.IdentifierNode("gl_BaryCoordEXT"),
        A.MemberAccessNode(A.IdentifierNode("gl_FragCoord"), "w"),
    )
    taken = inputs.hidden | {
        name for function in inputs.functions for name in _declared(function)
    }
    helpers = any(
        function is not inputs.entry
        and _reads(function, linear | inputs.variables.keys())
        for function in inputs.functions
    )
    if helpers:
        # Derivatives of the same inputs give the same result in every function.
        inputs.declare(linear, lambda name, declared: clone(weights))
        inputs.replace(linear, lambda name, declared: clone(weights))
        return True
    local = _fresh("linear_barycentrics", taken)
    inputs.declare(linear, lambda name, declared: A.IdentifierNode(local))
    inputs.replace(linear, lambda name, declared: A.IdentifierNode(local))
    inputs.entry.body.statements.insert(0, A.VariableNode(local, _vec3(), weights))
    return True


def _reads(function, names):
    return function.body is not None and any(
        isinstance(node, A.IdentifierNode) and node.name in names
        for node in _walk(function.body)
    )


def compute_absent_fragment_inputs(program, target) -> None:
    """Compute the fragment inputs of ``program`` that ``target`` does not have."""
    target = str(target or "").lower()
    if target not in _FIXED_RATE_TARGETS or not isinstance(program, A.ShaderNode):
        return
    derived = False
    for entry, functions, structs in _entries(program, _FRAGMENT):
        if not isinstance(entry.body, A.BlockNode):
            continue
        inputs = _Inputs(program, entry, functions, structs)
        _fix_rates(inputs)
        if target in _ONE_BARYCENTRIC_TARGETS:
            derived |= _derive_linear_weights(inputs)
    if derived and all(f.name != _HELPER for f in iter_functions(program)):
        program.functions.insert(0, _linear_weights())

"""Fragment inputs that read the value at each vertex of the triangle.

``layout(location = 0) in pervertexEXT vec3 colour[];`` (GL_EXT_fragment_shader_barycentric, SPIR-V's
``PerVertexKHR``) is an array with the value that each of the three vertices wrote, before interpolation. HLSL declares
the input as one ``nointerpolation`` value and reads it with ``GetAttributeAtVertex(colour, vertex)`` (Shader Model
6.1), and so does Slang. Direct3D and Vulkan give the vertices the same order, the one of the barycentric weights.

DXC takes only a literal vertex index ("VertexID must be constant"). HLSL output therefore selects among the three
reads when the index is a variable, for CrossGL's arrays and for a ``GetAttributeAtVertex`` that the source itself
writes, such as a Slang one.

GLSL, SPIR-V and WGSL output needs the opposite: :func:`_raise` declares an input that ``GetAttributeAtVertex`` reads as
an array of three, and a plain read of it is the value of the first vertex, the one Direct3D passes a
``nointerpolation`` input from. WGSL has such arrays in naga's extension ``wgpu_per_vertex``, declared
``@interpolate(per_vertex)``.

An array that the program uses as a whole, or an index with side effects, has no such form. The declaration then stays
as it is and :func:`.stage_io_arrays.refuse_per_vertex_inputs` refuses it.
"""

from __future__ import annotations

from .. import ast as A
from ..stage_utils import normalize_stage_name
from .atomic_forms import HLSL_TARGETS
from .hub_types import call_name, iter_functions, iter_structs
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .stage_io_arrays import (
    PER_VERTEX_QUALIFIERS,
    declaration_names,
    refuse_per_vertex_inputs,
)

__all__ = ["settle_per_vertex_inputs"]

_READ = "GetAttributeAtVertex"
_VERTICES = 3
WGSL_TARGETS = frozenset({"wgsl", "webgpu"})
# The targets that declare a per-vertex input as an array.
_ARRAY_TARGETS = WGSL_TARGETS | {"opengl", "glsl", "vulkan", "spirv"}
_FLAT = frozenset({"flat", "nointerpolation"})


def settle_per_vertex_inputs(program, target) -> None:
    """Lower the per-vertex fragment inputs of ``program`` for ``target`` in place, or refuse them."""
    target = str(target or "").lower()
    if isinstance(program, A.ShaderNode) and _has_fragment_entry(program):
        if target in HLSL_TARGETS or target == "slang":
            _lower(program)
        elif target in _ARRAY_TARGETS:
            _raise(program)
        if target in WGSL_TARGETS:
            _mark_wgsl_arrays(program)
    refuse_per_vertex_inputs(program, target)


def _has_fragment_entry(program) -> bool:
    names = list((program.stages or {}).keys())
    names += [
        qualifier
        for function in program.functions or []
        for qualifier in getattr(function, "qualifiers", None) or []
    ]
    return any(normalize_stage_name(name) == "fragment" for name in names)


def _stage_inputs(program):
    """The input declarations of the fragment entries: ``(function, parameter, member or None)``."""
    structs = {struct.name: struct for struct in iter_structs(program)}
    entries = [
        stage.entry_point
        for name, stage in (program.stages or {}).items()
        if normalize_stage_name(name) == "fragment" and stage.entry_point is not None
    ]
    entries += [
        function
        for function in program.functions or []
        if any(
            normalize_stage_name(name) == "fragment"
            for name in getattr(function, "qualifiers", None) or []
        )
    ]
    for function in entries:
        for parameter in function.parameters or []:
            struct = structs.get(getattr(parameter.param_type, "name", None))
            if struct is None:
                yield function, parameter, None
            else:
                for member in struct.members or []:
                    yield function, parameter, member


def _names_input(node, parameter, member):
    """Whether ``node`` reads the input."""
    if member is not None:
        if not isinstance(node, A.MemberAccessNode) or node.member != member.name:
            return False
        node = node.object_expr
    return isinstance(node, A.IdentifierNode) and node.name == parameter.name


def _raise(program) -> None:
    """Declare the inputs that ``GetAttributeAtVertex`` reads as arrays of the values at the three vertices."""
    for function, parameter, member in list(_stage_inputs(program)):
        declaration = parameter if member is None else member
        if any(
            isinstance(node, A.VariableNode) and node.name == parameter.name
            for node in function.body.walk()
        ):
            continue
        reads, plain = [], []

        def visit(node, wanted=(parameter, member), reads=reads, plain=plain):
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                if isinstance(child, A.FunctionCallNode) and call_name(child) == _READ:
                    arguments = child.arguments or []
                    if len(arguments) == 2 and _names_input(arguments[0], *wanted):
                        reads.append((node, field, key))
                        visit(arguments[1])
                        continue
                if _names_input(child, *wanted):
                    plain.append((node, field, key))
                    continue
                visit(child)

        visit(function.body)
        if not reads:
            continue
        # An inner read is found after the one whose index holds it, so it is replaced first.
        for node, field, key in reversed(reads):
            value, index = get_child(node, field, key).arguments
            set_child(node, field, key, A.ArrayAccessNode(value, index))
        for node, field, key in plain:
            value = get_child(node, field, key)
            set_child(node, field, key, A.ArrayAccessNode(value, _vertex(0)))
        _declare_array(declaration)


def _declare_array(declaration) -> None:
    for field in ("member_type", "param_type"):
        declared_type = getattr(declaration, field, None)
        if declared_type is not None:
            array = A.ArrayType(declared_type, _vertex(_VERTICES))
            for name, value in list(vars(declaration).items()):
                if value is declared_type:
                    setattr(declaration, name, array)
    _drop_names(declaration, _FLAT)
    declaration.qualifiers.append("pervertex")


def _mark_wgsl_arrays(program) -> None:
    """Declare the per-vertex arrays of the fragment inputs ``@interpolate(per_vertex)``."""
    for _function, parameter, member in _stage_inputs(program):
        declaration = parameter if member is None else member
        field = "param_type" if member is None else "member_type"
        declared_type = getattr(declaration, field)
        if not _is_per_vertex(declaration, declared_type):
            continue
        declared_type.per_vertex = True
        _drop_names(declaration, PER_VERTEX_QUALIFIERS)
        declaration.attributes.append(
            A.AttributeNode("interpolate", [A.IdentifierNode("per_vertex")])
        )


def _is_per_vertex(declaration, declared_type) -> bool:
    return (
        bool(declaration_names(declaration) & PER_VERTEX_QUALIFIERS)
        and isinstance(declared_type, A.ArrayType)
        and not isinstance(declared_type.element_type, A.ArrayType)
    )


def _lower(program) -> None:
    members = {
        (struct.name, member.name): member
        for struct in iter_structs(program)
        for member in getattr(struct, "members", None) or []
        if _is_per_vertex(member, getattr(member, "member_type", None))
    }
    functions = [
        function
        for function in iter_functions(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
    ]
    reads = {key: [] for key in members}
    parameters = {}
    whole = set()
    indexed = set()
    calls = []
    for function in functions:
        types = {}
        for parameter in function.parameters or []:
            types[parameter.name] = getattr(parameter.param_type, "name", None)
            if _is_per_vertex(parameter, parameter.param_type):
                key = (id(function), parameter.name)
                parameters[key] = parameter
                reads[key] = []
        for node in function.body.walk():
            if isinstance(node, A.VariableNode) and node.name in types:
                # A local hides the parameter in part of the body: keep the arrays that the name can read.
                hidden = types.pop(node.name)
                whole.add((id(function), node.name))
                whole.update(key for key in members if key[0] == hidden)

        def array(node, function=function, types=types):
            """The key of the per-vertex array that ``node`` names, or ``None``."""
            if isinstance(node, A.IdentifierNode):
                key = (id(function), node.name)
                return key if key in parameters else None
            if not isinstance(node, A.MemberAccessNode):
                return None
            owner = node.object_expr
            if isinstance(owner, A.IdentifierNode) and owner.name in types:
                key = (types[owner.name], node.member)
                return key if key in members else None
            # The owner's type is not known here: keep every member of that name.
            whole.update(key for key in members if key[1] == node.member)
            return None

        def visit(node):
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                if isinstance(child, A.ArrayAccessNode):
                    name = array(child.array_expr)
                    if name is not None:
                        reads[name].append((node, field, key))
                        indexed.add(id(child.array_expr))
                        if not _selectable(child.index_expr):
                            whole.add(name)
                elif isinstance(child, A.FunctionCallNode):
                    arguments = child.arguments or []
                    if (
                        call_name(child) == _READ
                        and len(arguments) == 2
                        and _selectable(arguments[1])
                    ):
                        calls.append((node, field, key))
                name = array(child)
                if name is not None and id(child) not in indexed:
                    whole.add(name)
                visit(child)

        visit(function.body)
    for key, declaration in (*members.items(), *parameters.items()):
        if key in whole:
            continue
        _declare_one(declaration)
        calls.extend(reads[key])
    # A read inside the index of another one comes after it in the walk, so it is replaced first.
    for node, field, key in reversed(calls):
        read = get_child(node, field, key)
        if isinstance(read, A.ArrayAccessNode):
            value, index = read.array_expr, read.index_expr
        else:
            value, index = read.arguments
        set_child(node, field, key, _read(value, index))


def _literal_vertex(index):
    if isinstance(index, A.LiteralNode) and not isinstance(index.value, bool):
        text = str(index.value).rstrip("uU")
        return int(text) if text.isdigit() else None
    return None


def _selectable(index) -> bool:
    vertex = _literal_vertex(index)
    return is_pure(index) if vertex is None else vertex < _VERTICES


def _vertex(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _read(value, index):
    if _literal_vertex(index) is not None:
        return call(_READ, [value, index])
    selected = call(_READ, [clone(value), _vertex(_VERTICES - 1)])
    for vertex in reversed(range(_VERTICES - 1)):
        selected = A.TernaryOpNode(
            A.BinaryOpNode(clone(index), "==", _vertex(vertex)),
            call(_READ, [clone(value), _vertex(vertex)]),
            selected,
        )
    return selected


def _declare_one(declaration) -> None:
    """Make the per-vertex array ``declaration`` one value that the rasterizer does not interpolate."""
    for field in ("member_type", "param_type"):
        declared_type = getattr(declaration, field, None)
        if isinstance(declared_type, A.ArrayType):
            for name, value in list(vars(declaration).items()):
                if value is declared_type:
                    setattr(declaration, name, declared_type.element_type)
    _drop_names(declaration, PER_VERTEX_QUALIFIERS)
    if not declaration_names(declaration) & _FLAT:
        declaration.attributes.append(A.AttributeNode("flat"))


def _drop_names(declaration, names) -> None:
    """Remove the qualifiers and attributes called ``names``."""
    declaration.qualifiers = [
        qualifier
        for qualifier in getattr(declaration, "qualifiers", None) or []
        if str(qualifier).lower() not in names
    ]
    declaration.attributes = [
        attribute
        for attribute in getattr(declaration, "attributes", None) or []
        if str(getattr(attribute, "name", "")).lower() not in names
    ]

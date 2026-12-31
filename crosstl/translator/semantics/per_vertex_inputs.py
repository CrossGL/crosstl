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
from .received_inputs import receive_apart, release_structure, structure_users
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .stage_io_arrays import (
    PER_VERTEX_QUALIFIERS,
    declaration_names,
    refuse_per_vertex_inputs,
)

__all__ = ["receive_metal_vertex_values", "settle_per_vertex_inputs"]

_READ = "GetAttributeAtVertex"
_VERTICES = 3
WGSL_TARGETS = frozenset({"wgsl", "webgpu"})
# The targets that declare a per-vertex input as an array.
_ARRAY_TARGETS = WGSL_TARGETS | {"opengl", "glsl", "vulkan", "spirv"}
_FLAT = frozenset({"flat", "nointerpolation"})
_INTERPOLATION = _FLAT | {"smooth", "linear", "noperspective", "centroid", "sample"}
# The enumerators of MSL's ``vertex_index``.
_METAL_VERTICES = ("first", "second", "third")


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


def receive_metal_vertex_values(program, target) -> None:
    """Let Metal's fragment functions receive per-vertex inputs as ``vertex_value<T>`` (MSL 4 section 2.19).

    MSL reads one with ``get(vertex_index::first)`` only, so the array of the source becomes a local one.
    """
    if str(target or "").lower() != "metal" or not isinstance(program, A.ShaderNode):
        return
    if not _has_fragment_entry(program):
        return
    _raise(program)
    _receive_values(
        program,
        _inputs(program),
        lambda kind: A.NamedType("vertex_value", [kind]),
        lambda place, vertex: A.FunctionCallNode(
            A.MemberAccessNode(place, "get"),
            [A.IdentifierNode(f"vertex_index::{_METAL_VERTICES[vertex]}")],
        ),
    )


def _receive_values(program, inputs, form, read, attributes=()) -> None:
    """Receive the per-vertex arrays among ``inputs`` in another form, and fill the declared ones with their values.

    ``form(type)`` is the type of the input whose element type is ``type``, and ``read(place, vertex)`` its value at
    a vertex. The rest of the program then has ordinary arrays, which it can index and pass on as it likes.
    """

    def received(declaration):
        taken = clone(declaration)
        field, kind = _declared_type(declaration)
        if _is_per_vertex(declaration, kind):
            _set_type(taken, field, form(kind.element_type))
            _drop_names(taken, PER_VERTEX_QUALIFIERS | _INTERPOLATION)
            taken.attributes += [A.AttributeNode(name) for name in attributes]
        return taken

    def held(declaration, place):
        if not _is_per_vertex(declaration, _declared_type(declaration)[1]):
            return place
        return [read(place, vertex) for vertex in range(_VERTICES)]

    for function, parameter, members in inputs:
        declarations = [parameter if member is None else member for member in members]
        arrays = [d for d in declarations if _is_per_vertex(d, _declared_type(d)[1])]
        if not arrays:
            continue
        for declaration in arrays:
            field, kind = _declared_type(declaration)
            # GLSL leaves the size out.
            sized = A.ArrayType(kind.element_type, _vertex(_VERTICES))
            _set_type(declaration, field, sized)
        structs = {struct.name: struct for struct in iter_structs(program)}
        struct = structs.get(getattr(parameter.param_type, "name", None))
        receive_apart(program, structs, function, parameter, received, held)
        if struct is not None:
            release_structure(program, struct)


def _set_type(declaration, field, kind) -> None:
    """Give ``declaration`` the type ``kind``, under every name that it has for its type."""
    declared = getattr(declaration, field)
    for name, value in list(vars(declaration).items()):
        if value is declared:
            setattr(declaration, name, kind)


def _declared_type(declaration):
    """The attribute of the parameter or member ``declaration`` that holds its type, and the type."""
    field = "member_type" if hasattr(declaration, "member_type") else "param_type"
    return field, getattr(declaration, field)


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


def _inputs(program):
    """``(function, parameter, members)`` for each input of the fragment entries; ``[None]`` without a structure."""
    inputs = {}
    for function, parameter, member in _stage_inputs(program):
        inputs.setdefault(id(parameter), (function, parameter, []))[2].append(member)
    return list(inputs.values())


def _names_input(node, parameter, member):
    """Whether ``node`` reads the input."""
    if member is not None:
        if not isinstance(node, A.MemberAccessNode) or node.member != member.name:
            return False
        node = node.object_expr
    return isinstance(node, A.IdentifierNode) and node.name == parameter.name


def _raise(program) -> None:
    """Declare the inputs that ``GetAttributeAtVertex`` reads as arrays of the values at the three vertices."""
    for function, parameter, members in _inputs(program):
        if any(
            isinstance(node, A.VariableNode) and node.name == parameter.name
            for node in function.body.walk()
        ):
            continue
        read = [m for m in members if _uses(function, parameter, m)[0]]
        if not read:
            continue
        if read != [None] and _is_shared(program, function, parameter):
            _raise_apart(program, function, parameter, read)
            continue
        for member in read:
            reads, plain = _uses(function, parameter, member)
            _index_reads(reads)
            for node, field, key in plain:
                value = get_child(node, field, key)
                set_child(node, field, key, A.ArrayAccessNode(value, _vertex(0)))
            _declare_array(parameter if member is None else member)


def _is_shared(program, function, parameter) -> bool:
    """Whether another function than the entry point ``function`` uses the structure of ``parameter`` too."""
    users = structure_users(program, parameter.param_type.name)
    return any(user is not function for user in users)


def _raise_apart(program, function, parameter, read) -> None:
    """Let ``function`` receive the members ``read`` as arrays in a structure of its own.

    The declared structure stays as another stage writes it. Its members hold what a plain read of them gives.
    """
    names = {member.name for member in read}

    def received(member):
        taken = clone(member)
        if member.name in names:
            _declare_array(taken)
        return taken

    def held(member, place):
        return A.ArrayAccessNode(place, _vertex(0)) if member.name in names else place

    structs = {struct.name: struct for struct in iter_structs(program)}
    fresh = receive_apart(program, structs, function, parameter, received, held)
    for member in read:
        reads, _plain = _uses(function, parameter, member)
        _index_reads(reads, lambda value: _renamed(value, fresh))


def _renamed(value, name):
    """The member access ``value`` on the variable ``name``."""
    return A.MemberAccessNode(A.IdentifierNode(name), value.member)


def _uses(function, parameter, member):
    """Where the body reads the input at a vertex, and where it reads it otherwise."""
    reads, plain = [], []

    def visit(node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.FunctionCallNode) and call_name(child) == _READ:
                arguments = child.arguments or []
                if len(arguments) == 2 and _names_input(
                    arguments[0], parameter, member
                ):
                    reads.append((node, field, key))
                    visit(arguments[1])
                    continue
            if _names_input(child, parameter, member):
                plain.append((node, field, key))
                continue
            visit(child)

    visit(function.body)
    return reads, plain


def _index_reads(reads, place=lambda value: value) -> None:
    # An inner read is found after the one whose index holds it, so it is replaced first.
    for node, field, key in reversed(reads):
        value, index = get_child(node, field, key).arguments
        set_child(node, field, key, A.ArrayAccessNode(place(value), index))


def _declare_array(declaration) -> None:
    field, kind = _declared_type(declaration)
    _set_type(declaration, field, A.ArrayType(kind, _vertex(_VERTICES)))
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
    """Read each per-vertex array as HLSL does, one value at a time."""
    whole = _lower_reads(program)
    if not whole:
        return

    def used_whole(parameter, member):
        if member is None:
            return any(name == parameter.name for _function, name in whole)
        return (parameter.param_type.name, member.name) in whole

    _receive_values(
        program,
        [
            (function, parameter, members)
            for function, parameter, members in _inputs(program)
            if any(used_whole(parameter, member) for member in members)
        ],
        lambda kind: kind,
        lambda place, vertex: call(_READ, [place, _vertex(vertex)]),
        attributes=("flat",),
    )


def _lower_reads(program):
    """Lower the arrays that are only indexed, and return the keys of the others."""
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
    # GetAttributeAtVertex reads a stage input itself, and a structure with one such array is received as a copy.
    copied = {structure for structure, _name in whole}
    whole.update(key for key in members if key[0] in copied)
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
    return whole & (members.keys() | parameters.keys())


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
    field, kind = _declared_type(declaration)
    _set_type(declaration, field, kind.element_type)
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

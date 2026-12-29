"""Ray queries for WGSL, which has them in naga's extension ``wgpu_ray_query``.

``RayQuery<FLAGS>`` becomes a local ``ray_query``. ``rayQueryInitialize`` starts it, and the hit is read as a
``RayIntersection`` (:mod:`...codegen.wgsl_ray_queries` writes these calls). naga reports less than DXR does, so
:func:`lower_ray_queries` keeps the ray and its flags in variables next to the query:

.. code-block:: wgsl

    var q: ray_query;
    var q_ray: cgl_ray;
    var q_flags: u32;

``WorldRayOrigin``, ``WorldRayDirection``, ``RayTMin`` and ``RayFlags`` read those, and the object-space ray is the
kept ray transformed by the hit's ``WorldToObject``. ``RayDesc`` is a structure of the program, ``cgl_ray``, because
the extension declares another structure by that name.

naga takes a query only as a local variable, so one that is passed to a function is refused, as are the values it does
not report: the corners of the triangle, cluster numbers and whether a bounding box is opaque.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import TranslationDiagnostic
from ..ray_query_vocabulary import (
    ray_flag_value,
    ray_query_constant,
    ray_query_type_flags,
)
from .hub_types import iter_functions
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .wgsl_resource_arrays import declare_entry_parameters

__all__ = ["WGSLRayQueryUnsupportedError", "lower_ray_queries"]

_RAY = "cgl_ray"
_SCENE_TYPES = frozenset(
    {
        "accelerationStructureEXT",
        "accelerationStructure",
        "RaytracingAccelerationStructure",
    }
)
_KEPT = {
    "WorldRayOrigin": "Origin",
    "WorldRayDirection": "Direction",
    "RayTMin": "TMin",
    "CandidateObjectRayTMin": "TMin",
}
_OBJECT_RAY = {
    f"{hit}ObjectRay{part}": (hit, part, w)
    for hit in ("Candidate", "Committed")
    for part, w in (("Origin", 1.0), ("Direction", 0.0))
}
_REPORTED = frozenset(
    {
        "Proceed",
        "Abort",
        "CandidateType",
        "CommittedStatus",
        "CommitNonOpaqueTriangleHit",
        "CommitProceduralPrimitiveHit",
        "CandidateTriangleRayT",
        "CommittedRayT",
        *(
            f"{hit}{name}"
            for hit in ("Candidate", "Committed")
            for name in (
                "InstanceID",
                "InstanceIndex",
                "PrimitiveIndex",
                "GeometryIndex",
                "InstanceContributionToHitGroupIndex",
                "TriangleBarycentrics",
                "TriangleFrontFace",
                "ObjectToWorld",
                "ObjectToWorld3x4",
                "WorldToObject",
                "WorldToObject3x4",
            )
        ),
    }
)


class WGSLRayQueryUnsupportedError(TranslationDiagnostic):
    """A use of a ray query that naga's WGSL extension cannot express."""


def _refuse(reason):
    raise WGSLRayQueryUnsupportedError(
        f"cannot write the ray query in WGSL: {reason}", target="wgsl"
    )


def _type_text(node):
    name = str(getattr(node, "name", "") or "")
    arguments = getattr(node, "generic_args", None) or []
    if not arguments or "<" in name:
        return name
    return f"{name}<{'|'.join(_flag_text(item) for item in arguments)}>"


def _flag_text(node):
    if isinstance(node, A.BinaryOpNode):
        return f"{_flag_text(node.left)}|{_flag_text(node.right)}"
    return str(getattr(node, "name", None) or getattr(node, "value", node))


def _type_flags(node):
    """The ray flags of a query's type as a number, or ``None`` for any other type."""
    text = _type_text(node)
    if text.split("<")[0] not in ("RayQuery", "rayQuery", "rayQueryEXT"):
        return None
    operands = ray_query_type_flags(text)
    if operands is None:
        _refuse(f"the flags of {text} are not constants")
    return ray_flag_value(operands)


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _assign(name, value):
    return A.ExpressionStatementNode(A.AssignmentNode(name, value))


class _Function:
    """Rewrites the ray queries of one function."""

    def __init__(self, function):
        self.function = function
        self.taken = {
            str(node.name)
            for node in function.walk()
            if isinstance(getattr(node, "name", None), str)
        }
        self.flags = {}
        self.names = {}

    def run(self):
        for parameter in self.function.parameters or []:
            if _type_flags(parameter.param_type) is not None:
                _refuse(
                    f"{parameter.name} is a parameter of {self.function.name}, and naga takes a query only as a "
                    "local variable"
                )
        if self.function.body is not None:
            self.declarations(self.function.body)
            if self.flags:
                self.walk(self.function.body)

    def kept(self, query, what):
        """The variable that keeps the ``ray`` or the ``flags`` of ``query``."""
        key = (query, what)
        if key not in self.names:
            self.names[key] = self.fresh(f"{query}_{what}")
        return A.IdentifierNode(self.names[key])

    def fresh(self, name):
        while name in self.taken:
            name += "_"
        self.taken.add(name)
        return name

    def declarations(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.ASTNode):
                self.declarations(child)
        if not isinstance(node, A.BlockNode):
            return
        statements = []
        for statement in node.statements:
            statements.append(statement)
            if not isinstance(statement, A.VariableNode):
                continue
            flags = _type_flags(statement.var_type)
            if flags is None:
                continue
            name = statement.name
            if self.flags.setdefault(name, flags) != flags:
                _refuse(f"two queries named {name} have different flags")
            statement.initial_value = None
            statements += [
                A.VariableNode(self.kept(name, "ray").name, A.NamedType(_RAY)),
                A.VariableNode(self.kept(name, "flags").name, A.PrimitiveType("uint")),
            ]
        node.statements = statements

    def walk(self, node):
        if isinstance(node, A.BlockNode):
            statements = []
            for statement in node.statements:
                started = self.started(statement) or self.committed(statement)
                statements += [statement] if started is None else started
            node.statements = statements
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            replacement = self.read(child)
            if replacement is not child:
                set_child(node, field, key, replacement)
            self.walk(replacement)

    def query_call(self, node):
        """``(query, operation, arguments)`` for an operation on a ray query, or ``None``."""
        if isinstance(node, A.RayQueryOpNode):
            query, operation, arguments = (
                node.query_expr,
                node.operation,
                node.arguments,
            )
        elif isinstance(node, A.FunctionCallNode) and isinstance(
            node.function, A.MemberAccessNode
        ):
            query, operation = node.function.object_expr, node.function.member
            arguments = node.arguments
        else:
            return None
        name = getattr(query, "name", None)
        if name in self.flags:
            return name, str(operation), list(arguments or [])
        if isinstance(node, A.RayQueryOpNode):
            _refuse("naga takes a query only as a local variable")
        return None

    def started(self, statement):
        """The statements that keep the ray and start the query, for ``q.TraceRayInline(...)``."""
        expression = getattr(statement, "expression", statement)
        found = self.query_call(expression)
        if found is None or found[1] not in ("TraceRayInline", "Initialize"):
            return None
        query, _operation, arguments = found
        if len(arguments) == 4:
            scene, flags, mask, ray = arguments
        elif len(arguments) == 7:
            scene, flags, mask, origin, minimum, direction, maximum = arguments
            ray = call(_RAY, [origin, minimum, direction, maximum])
        else:
            _refuse(f"it is started with {len(arguments)} operands")
        flags = call("uint", [flags])
        if self.flags[query]:
            flags = A.BinaryOpNode(flags, "|", _uint(self.flags[query]))
        kept, kept_flags = self.kept(query, "ray"), self.kept(query, "flags")
        operands = [
            scene,
            clone(kept_flags),
            call("uint", [mask]),
            *(
                A.MemberAccessNode(clone(kept), member)
                for member in ("TMin", "TMax", "Origin", "Direction")
            ),
        ]
        return [
            _assign(kept, ray),
            _assign(kept_flags, flags),
            A.ExpressionStatementNode(
                A.RayQueryOpNode("Start", A.IdentifierNode(query), operands)
            ),
        ]

    def committed(self, statement):
        """The statements that commit a hit in a bounding box, whose distance naga takes only from a ``let``."""
        found = self.query_call(getattr(statement, "expression", statement))
        if found is None or found[1] != "CommitProceduralPrimitiveHit":
            return None
        query, operation, arguments = found
        if len(arguments) != 1 or isinstance(arguments[0], A.LiteralNode):
            return None
        name = self.fresh(f"{query}_hit")
        return [
            A.VariableNode(
                name, A.PrimitiveType("float"), arguments[0], is_mutable=False
            ),
            A.ExpressionStatementNode(
                A.RayQueryOpNode(
                    operation, A.IdentifierNode(query), [A.IdentifierNode(name)]
                )
            ),
        ]

    def read(self, node):
        found = self.query_call(node)
        if found is None:
            return node
        query, operation, arguments = found
        if operation == "Start":
            return node
        if operation in ("TraceRayInline", "Initialize"):
            _refuse("it is started inside another expression")
        if operation == "RayFlags":
            return self.kept(query, "flags")
        if operation in _KEPT:
            return A.MemberAccessNode(self.kept(query, "ray"), _KEPT[operation])
        if operation in _OBJECT_RAY:
            hit, part, w = _OBJECT_RAY[operation]
            place = A.MemberAccessNode(self.kept(query, "ray"), part)
            weight = A.LiteralNode(w, A.PrimitiveType("float"))
            transform = A.RayQueryOpNode(
                f"{hit}WorldToObject3x4", A.IdentifierNode(query), []
            )
            return A.BinaryOpNode(transform, "*", call("vec4", [place, weight]))
        if operation.endswith("4x3"):
            # HLSL's transposed form of the same transform.
            matrix = f"{operation[:-len('4x3')]}3x4"
            return call(
                "transpose",
                [A.RayQueryOpNode(matrix, A.IdentifierNode(query), arguments)],
            )
        if operation not in _REPORTED:
            _refuse(f"naga does not report {operation}")
        return A.RayQueryOpNode(operation, A.IdentifierNode(query), arguments)


def _ray_structure():
    vec3, real = A.VectorType(A.PrimitiveType("float"), 3), A.PrimitiveType("float")
    return A.StructNode(
        _RAY,
        [
            A.StructMemberNode("Origin", clone(vec3)),
            A.StructMemberNode("TMin", clone(real)),
            A.StructMemberNode("Direction", clone(vec3)),
            A.StructMemberNode("TMax", clone(real)),
        ],
    )


def _rename(node, declared):
    """Give ``RayDesc`` its new name, and the constants of ray queries their values, under ``node``."""
    for value in vars(node).values():
        while isinstance(value, A.ArrayType):
            value = value.element_type
        if isinstance(value, A.NamedType) and value.name == "RayDesc":
            value.name = _RAY
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode) and (child.name == "RayDesc"):
            child.name = _RAY
        elif isinstance(child, A.IdentifierNode) and child.name not in declared:
            constant = ray_query_constant(child.name)
            if constant is not None:
                set_child(node, field, key, _uint(constant.value))
        if isinstance(child, A.ASTNode):
            _rename(child, declared)


def _scenes(entry):
    """The acceleration structures that an entry point takes as parameters, as in Metal."""
    return [
        parameter
        for parameter in entry.parameters or []
        if str(getattr(parameter.param_type, "name", "")) in _SCENE_TYPES
    ]


def lower_ray_queries(program, target) -> None:
    """Rewrite the ray queries of ``program`` in place for WGSL."""
    if str(target or "").lower() != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    functions = list(iter_functions(program))
    if not any(
        isinstance(node, A.VariableNode) and _type_flags(node.var_type) is not None
        for function in functions
        for node in [*function.walk(), *(function.parameters or [])]
        if isinstance(node, A.VariableNode)
    ) and not any(
        _type_flags(parameter.param_type) is not None
        for function in functions
        for parameter in function.parameters or []
    ):
        return
    declared = {struct.name for struct in program.structs or []}
    declared |= {constant.name for constant in program.constants or []}
    if "RayDesc" not in declared:
        _rename(program, declared)
    declare_entry_parameters(program, _scenes)
    program.structs.insert(0, _ray_structure())
    for function in functions:
        _Function(function).run()

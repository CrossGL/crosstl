"""Ray queries as each target takes them: the parameter that receives one, its type name and the transform reads.

- A ray query is an object that ``Proceed`` changes. GLSL passes ``rayQueryEXT`` by reference and allows no ``inout``
  on it (GLSL_EXT_ray_query), HLSL's ``RayQuery`` is a handle that ``inout`` may qualify, and Slang calls the methods
  of an ``inout`` parameter only.
- GLSL's ``rayQueryEXT`` has no type flags, which is HLSL's and Slang's ``RayQuery<RAY_FLAG_NONE>``.
- HLSL and Slang name the transforms ``CommittedObjectToWorld3x4()`` and ``CommittedObjectToWorld4x3()``, its
  transpose. GLSL's ``rayQueryGetIntersectionObjectToWorldEXT`` reaches CrossGL without the suffix and is the former;
  SPIR-V and GLSL have no transposed read.
- Slang takes the ray as a ``RayDesc`` and the names of HLSL's constants.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..ray_query_vocabulary import hlsl_ray_query_constant
from .hub_types import iter_functions
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import program_stages

__all__ = ["RayQueryUnsupportedError", "adapt_ray_queries"]

HLSL_TARGETS = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
SLANG_TARGETS = frozenset({"slang"})
GLSL_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})
SPIRV_TARGETS = frozenset({"vulkan", "spirv"})

_QUERY_TYPE = re.compile(r"(?:rayQueryEXT|rayQuery|RayQuery)(?:<.*>)?")
_UNFLAGGED = frozenset({"rayQueryEXT", "rayQuery"})
_TRANSFORM = re.compile(
    r"((?:Candidate|Committed)(?:ObjectToWorld|WorldToObject))(4x3)?"
)
# The reads of the hit triangle's corners, and Slang's names for them.
_VERTEX_POSITIONS = {
    "CandidateTriangleVertexPositions": (
        "CandidateGetIntersectionTriangleVertexPositions"
    ),
    "CommittedTriangleVertexPositions": (
        "CommittedGetIntersectionTriangleVertexPositions"
    ),
}


class RayQueryUnsupportedError(TranslationDiagnostic):
    """A ray query read the target language does not have."""

    def __init__(self, target, method):
        self.source_location = None
        self.missing_capabilities = ()
        super().__init__(
            f"cannot lower RayQuery.{method}: HLSL returns the corners of the hit triangle one by one, not as an array",
            target=target,
            code=f"{CODE_PREFIX}{target}-ray-query-unsupported",
        )


def adapt_ray_queries(program, target) -> None:
    """Rewrite the ray queries of ``program`` in place for ``target``."""
    _declare_queries_locally(program)
    if target not in HLSL_TARGETS | SLANG_TARGETS | GLSL_TARGETS | SPIRV_TARGETS:
        return
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            if _is_query(parameter.param_type):
                _pass_query(parameter, target)
        body = function.body
        for root in body if isinstance(body, list) else [body]:
            if root is not None:
                _rewrite(root, target)


def _declare_queries_locally(program):
    """Declare a private query that one entry point alone uses, as SPIR-V has it, in that entry point.

    Every invocation runs its entry point once, so the query is as private there. Slang and WGSL have local queries only.
    """
    variables = getattr(program, "global_variables", None)
    queries = [
        variable
        for variable in variables or []
        if _is_query(getattr(variable, "var_type", None))
    ]
    if not queries:
        return
    entries = {
        id(getattr(stage, "entry_point", None)) for stage in program_stages(program)
    }
    functions = [
        (function, {node.name for node in nodes if isinstance(node, A.IdentifierNode)})
        for function in iter_functions(program)
        if isinstance(function.body, A.BlockNode)
        for nodes in [list(function.body.walk())]
    ]
    for variable in queries:
        users = [function for function, names in functions if variable.name in names]
        if len(users) == 1 and id(users[0]) in entries:
            variable.qualifiers = []
            variables.remove(variable)
            users[0].body.statements.insert(0, variable)


def _is_query(declared) -> bool:
    return _QUERY_TYPE.fullmatch(str(getattr(declared, "name", ""))) is not None


def _pass_query(parameter, target):
    if target in SLANG_TARGETS | HLSL_TARGETS:
        parameter.param_type = _flagged(parameter.param_type)
    if target in SLANG_TARGETS | GLSL_TARGETS:
        qualifiers = [
            qualifier
            for qualifier in parameter.qualifiers or []
            if str(qualifier).lower() not in ("in", "out", "inout", "const")
        ]
        if target in SLANG_TARGETS:
            qualifiers.insert(0, "inout")
        parameter.qualifiers = qualifiers


def _flagged(declared):
    if getattr(declared, "name", None) in _UNFLAGGED:
        return A.NamedType("RayQuery", ["RAY_FLAG_NONE"])
    return declared


def _query_call(node):
    """``(query, method, arguments)`` of a method call that may be on a ray query, or ``None``."""
    if isinstance(node, A.RayQueryOpNode):
        return node.query_expr, node.operation, node.arguments
    if isinstance(node, A.FunctionCallNode) and isinstance(
        node.function, A.MemberAccessNode
    ):
        return node.function.object_expr, node.function.member, node.arguments
    return None


def _vertex_positions(node, query, method, arguments, target):
    """GLSL's read of the hit triangle's corners into an array, ``q.CommittedTriangleVertexPositions(p)``."""
    if target in GLSL_TARGETS:
        return node
    if target in HLSL_TARGETS:
        raise RayQueryUnsupportedError(target, method)
    name = _VERTEX_POSITIONS[method] if target in SLANG_TARGETS else method
    read = A.RayQueryOpNode(name, query, [])
    if target in SLANG_TARGETS:
        read = A.FunctionCallNode(A.MemberAccessNode(query, name), [])
    return A.AssignmentNode(arguments[0], read) if len(arguments) == 1 else read


def _rewrite(node, target):
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.ASTNode):
            replacement = _rewrite(child, target)
            if replacement is not child:
                set_child(node, field, key, replacement)
    named_methods = target in HLSL_TARGETS | SLANG_TARGETS
    if named_methods and isinstance(node, A.VariableNode):
        node.var_type = node.vtype = _flagged(node.var_type)
    if target in SLANG_TARGETS and isinstance(node, A.IdentifierNode):
        if node.name.startswith("gl_Ray"):
            node.name = hlsl_ray_query_constant(node.name) or node.name
    call = _query_call(node)
    if call is None:
        return node
    query, method, arguments = call
    transform = _TRANSFORM.fullmatch(method)
    if transform and not arguments:
        name, transposed = transform.groups()
        if not named_methods and transposed:
            read = A.RayQueryOpNode(f"{name}3x4", query, [])
            return A.FunctionCallNode(A.IdentifierNode("transpose"), [read])
        if named_methods and not transposed:
            return A.RayQueryOpNode(f"{name}3x4", query, [])
    if method in _VERTEX_POSITIONS:
        return _vertex_positions(node, query, method, arguments, target)
    if method == "TraceRayInline" and len(arguments) == 7 and target in SLANG_TARGETS:
        # GLSL's rayQueryInitializeEXT passes the ray in four operands: origin, tMin, direction and tMax.
        ray = A.FunctionCallNode(A.IdentifierNode("RayDesc"), list(arguments[3:]))
        return A.RayQueryOpNode(method, query, [*arguments[:3], ray])
    return node

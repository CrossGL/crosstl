"""Read or refuse a CrossGL ``gl_`` built-in that reaches a Slang expression without a binding.

The Slang generator binds a stage's built-in inputs where the entry point reads them: as a parameter carrying a
system value (``uint gl_VertexID : SV_VertexID``, slang_stage_parameters), or through an intrinsic alias
(``gl_LaunchIDEXT`` -> ``DispatchRaysIndex()``). A built-in with neither fell through to the plain identifier and was
written verbatim, an undefined identifier slangc rejects (E30015). It is loaded through inline SPIR-V where SPIR-V has
it (:mod:`.slang_spirv_builtins`), and refused here otherwise, naming the built-in. A name the program declares itself, as a variable, parameter or member, is no
built-in read.
"""

from __future__ import annotations

from ..ast import FunctionCallNode, IdentifierNode
from ..semantics.builtin_names import CROSSGL_GL_BUILTIN_NAMES
from .ast_walk import walk_ast_values
from .slang_spirv_builtins import slang_spirv_builtin


def declared_builtin_names(ast):
    """The ``gl_`` built-in names ``ast`` declares itself (variables, parameters, members), sorted."""
    names = set()
    for value in walk_ast_values(ast):
        if isinstance(value, (IdentifierNode, FunctionCallNode)):
            continue
        name = getattr(value, "name", None)
        if isinstance(name, str) and name in CROSSGL_GL_BUILTIN_NAMES:
            names.add(name)
    return frozenset(names)


def _bound_by_entry(codegen, name):
    shader_type = getattr(codegen, "current_shader_type", None)
    if not shader_type:
        return False
    for role in (None, "patch_constant"):
        if name in codegen.slang_implicit_stage_parameter_candidates(shader_type, role):
            return True
    return False


def slang_unbound_builtin(codegen, name):
    """The read of a built-in that Slang output would leave undefined: a call, or the placeholder of a refusal.

    Returns ``None`` when ``name`` is no CrossGL built-in, or the program or the entry point binds it.
    """
    if name not in CROSSGL_GL_BUILTIN_NAMES:
        return None
    if name in (getattr(codegen, "slang_declared_builtin_names", None) or ()):
        return None
    if name in codegen.variable_types or name in codegen.local_variable_types:
        return None
    if _bound_by_entry(codegen, name):
        return None
    read = slang_spirv_builtin(codegen, name)
    if read is not None:
        return read
    where = (
        f"a {codegen.current_shader_type} entry point"
        if getattr(codegen, "current_shader_type", None)
        else "a helper function"
    )
    return codegen.refuse_lowering(
        f"Slang output cannot read the built-in {name} in {where}: Slang has no system value or intrinsic "
        "for it, and writing the name would leave an undefined identifier",
        "0",
    )

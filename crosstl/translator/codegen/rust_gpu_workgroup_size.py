"""The workgroup size of rust-gpu entry points, including one the host chooses.

rust-gpu takes the workgroup size as integer literals, ``#[spirv(compute(threads(8, 8, 1)))]``, and has neither
specialization constants for it nor a ``WorkgroupSize`` built-in input. A kernel whose source leaves its size to the
host (:mod:`crosstl.translator.host_workgroup_size`) therefore can't be an ordinary function. It becomes the body of
a macro that takes the three dimensions::

    macro_rules! probe {
        ($x:tt, $y:tt, $z:tt) => {
            #[spirv(compute(threads($x, $y, $z)))]
            pub fn probe(...) { ... }
        };
    }
    crossgl_workgroup_size!(probe);

The host defines ``crossgl_workgroup_size!`` above it, for example
``macro_rules! crossgl_workgroup_size { ($entry:ident) => { $entry!(8, 8, 1); }; }``. The macro receives the entry's
name, so it can size each entry of a crate differently. A crate without it does not compile, as GLSL and HLSL output
stops at an ``#error`` without the size macros (:mod:`.host_workgroup_size_ids`).

``gl_WorkGroupSize`` is a local of the entry point with the same three values, and helpers receive it as a trailing
parameter, like a built-in input (:mod:`.rust_gpu_interface`).
"""

from __future__ import annotations

import textwrap

from ..ast import IdentifierNode, PrimitiveType, VariableNode, VectorType
from ..host_workgroup_size import function_entry_execution_config
from .ast_walk import walk_ast_values
from .host_workgroup_size_ids import is_host_sized_workgroup
from .specialized_workgroup_size import require_fixed_workgroup_size
from .stage_utils import compute_local_size
from .workgroup_size_extents import WORKGROUP_SIZE_BUILTIN

__all__ = [
    "HOST_WORKGROUP_SIZE_MACRO",
    "WORKGROUP_SIZE_KIND",
    "RustWorkgroupSizeMixin",
    "workgroup_size_infos",
]

HOST_WORKGROUP_SIZE_MACRO = "crossgl_workgroup_size"
WORKGROUP_SIZE_KIND = "workgroup_size"
_MACRO_DIMENSIONS = ("$x", "$y", "$z")


def workgroup_size_infos(ast) -> dict:
    """The resource record of ``gl_WorkGroupSize``, keyed by its name, when ``ast`` reads it; else an empty dict."""
    if not any(
        isinstance(value, IdentifierNode) and value.name == WORKGROUP_SIZE_BUILTIN
        for value in walk_ast_values(ast)
    ):
        return {}
    return {
        WORKGROUP_SIZE_BUILTIN: {
            "node": VariableNode(
                WORKGROUP_SIZE_BUILTIN, VectorType(PrimitiveType("uint"), 3)
            ),
            "type_name": "uvec3",
            "kind": WORKGROUP_SIZE_KIND,
        }
    }


class RustWorkgroupSizeMixin:
    """Workgroup-size members of ``RustCodeGen``."""

    def rust_entry_execution_config(self, func, stage_node=None):
        if stage_node is None:
            # A top-level ``@ compute fn``: the parser records its @workgroup_size or host sizing.
            return function_entry_execution_config(func) or None
        return getattr(stage_node, "execution_config", None)

    def is_rust_host_sized_entry(self, func, stage_node, shader_type) -> bool:
        """Whether the entry's workgroup size is the host's choice, so that the entry is written as a macro."""
        if shader_type == "compute":
            named = self.rust_compute_stage_numthreads(func)
        else:
            named = self.rust_mesh_stage_numthreads(func, shader_type)
        return named is None and is_host_sized_workgroup(
            self.rust_entry_execution_config(func, stage_node)
        )

    def rust_entry_workgroup_size(self, func, stage_node, shader_type):
        """The three dimensions of a workgroup entry as Rust text, or ``None`` for an entry without any."""
        if self.is_rust_host_sized_entry(func, stage_node, shader_type):
            return _MACRO_DIMENSIONS
        if shader_type != "compute":
            return self.rust_mesh_stage_numthreads(func, shader_type) or (
                self.rust_mesh_stage_layout_local_size(stage_node, shader_type)
            )
        named = self.rust_compute_stage_numthreads(func)
        if named is not None:
            return named
        config = self.rust_entry_execution_config(func, stage_node)
        require_fixed_workgroup_size(
            config, "Rust", "rust-gpu takes the workgroup size as literals"
        )
        return tuple(str(value) for value in compute_local_size(config))

    def rust_workgroup_size_local(self, name, func, stage_node, shader_type):
        """The entry-point local that holds ``gl_WorkGroupSize``."""
        size = self.rust_entry_workgroup_size(func, stage_node, shader_type)
        if size is None:
            self.refuse_lowering(
                f"built-in: '{WORKGROUP_SIZE_BUILTIN}' is read in an entry point without a workgroup size"
            )
            return None
        return f"let {name}: UVec3 = UVec3::new({', '.join(size)});"

    def rust_host_sized_entry(self, func, stage_node, shader_type, name, code):
        """``code``, the entry's attribute and function, as the macro the host's size expands; others unchanged."""
        if not self.is_rust_host_sized_entry(func, stage_node, shader_type):
            return code
        parameters = ", ".join(f"{dimension}:tt" for dimension in _MACRO_DIMENSIONS)
        entry = textwrap.indent(code.strip(), " " * 8)
        # clang-format, which formats Rust output as C, would split the macro's `=>`.
        return (
            "// clang-format off\n"
            f"// The host chooses this workgroup size: define {HOST_WORKGROUP_SIZE_MACRO}! above, for example\n"
            f"// macro_rules! {HOST_WORKGROUP_SIZE_MACRO} {{ ($entry:ident) => {{ $entry!(8, 8, 1); }}; }}\n"
            f"macro_rules! {name} {{\n"
            f"    ({parameters}) => {{\n{entry}\n    }};\n"
            "}\n"
            f"{HOST_WORKGROUP_SIZE_MACRO}!({name});\n"
            "// clang-format on\n\n"
        )

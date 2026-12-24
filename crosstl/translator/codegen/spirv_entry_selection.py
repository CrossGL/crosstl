"""One entry point of a CrossGL program as its own SPIR-V module.

``crosstl.translate(path, "vulkan", entry_point="name")`` and the project pipeline's entry-scoped artifacts ask for a
module that holds only the named entry. :meth:`SpirvEntrySelectionMixin.entry_scoped_ast` returns a copy of the
program with that entry's stage alone, without the other stage-qualified functions and without the declarations
that belong to another kernel (the ``entry_argument`` annotation that CUDA and OpenCL C input give the kernel
parameters they hoist). The generator then writes the copy as it writes any program, so the module has one
``OpEntryPoint`` and keeps the bindings the source gave its resources.
"""

from __future__ import annotations

from .entry_selection import EntryPointSelectionError, scope_to_entry

__all__ = ["SpirvEntrySelectionMixin", "VulkanEntryPointSelectionError"]


class VulkanEntryPointSelectionError(EntryPointSelectionError):
    """Raised when a requested standalone SPIR-V entry cannot be selected."""

    project_diagnostic_code = "project.translate.vulkan-entry-point-unavailable"


class SpirvEntrySelectionMixin:
    """``entry_scoped_ast`` and ``generate_entry`` for the SPIR-V generator."""

    def generate_entry(self, ast, entry_point):
        """Generate a SPIR-V module whose only entry point is ``entry_point``."""
        return self.generate(self.entry_scoped_ast(ast, entry_point))

    def entry_scoped_ast(self, ast, entry_point):
        """A copy of ``ast`` that keeps the entry named ``entry_point`` and drops the program's other entries."""
        return scope_to_entry(
            ast, entry_point, VulkanEntryPointSelectionError, "SPIR-V"
        )

HIP Backend
===========

The HIP backend covers CrossGL-to-HIP generation and HIP source import for
AMD-oriented compute workflows. It is selected through the ``hip`` target and
source aliases.

Pipeline
--------

CrossGL output generation is implemented by
``crosstl.translator.codegen.hip_codegen.HipCodeGen``. The generator walks the
shared translator AST, emits HIP runtime includes, lowers CrossGL compute
builtins to HIP/CUDA-compatible grid and thread identifiers, maps CrossGL
scalar/vector/resource types to HIP types, and adds helper functions for
resource access and vector arithmetic when needed.

Reverse translation uses ``crosstl.backend.HIP.HipLexer.HipLexer`` and
``crosstl.backend.HIP.HipParser.HipParser`` to parse HIP source into the HIP
backend AST. ``crosstl.backend.HIP.HipCrossGLCodeGen`` then serializes that AST
back into CrossGL syntax.

Supported Surface
-----------------

The backend focuses on HIP compute code:

* HIP kernels declared with ``__global__`` plus device and host functions
* kernel launch expressions using ``<<<grid, block, ...>>>``
* HIP and CUDA-compatible builtins such as ``threadIdx``, ``blockIdx``,
  ``hipThreadIdx_x``, ``hipBlockIdx_x``, and synchronization functions
* shared, constant, and managed memory qualifiers
* HIP vector types, atomics, texture/surface handles, pointers, arrays, and
  initializer lists
* storage buffers marked ``@buffer_layout(metal)`` or
  ``@buffer_layout(hlsl_structured)`` whose element C++ lays out differently,
  such as a Metal ``float3`` followed by a ``float``, declared as 32-bit words
  and read and written at the marked offsets; an element the words cannot
  carry (an HLSL-layout matrix, a 16- or 64-bit value) is refused with
  ``project.translate.structured-layout-unsupported``

Host code during import
-----------------------

When a file contains a kernel and a host function that launches it,
``crosstl.translate`` emits a ``HostRuntimeWarning`` naming the launch and
any runtime calls kept on the host. For example, ``hipMalloc`` and
``hipFree`` still belong in your application. The warning's
``diagnostic.code`` is ``project.translate.hip-host-code``. The target
shader contains the kernel. CrossGL text can also show the host function
as ``@host_function`` with comments describing the calls.

An import with runtime calls and no kernel raises ``HipImportRefused``.
The same applies if the importer cannot separate a runtime call from
the shader. Device functions cannot call the host runtime.

Implementation Notes
--------------------

HIP mirrors much of the CUDA backend but keeps its own lexer/parser and runtime
call handling. Prefer shared translator utilities for backend-neutral resource
queries, diagnostics, and vector arithmetic, but keep HIP runtime naming and
surface-object behavior local to ``HipCodeGen`` or ``HipToCrossGLConverter``.

When extending this backend, add focused tests under the HIP backend and
translator codegen test folders. If behavior intentionally diverges from CUDA,
document that difference here.

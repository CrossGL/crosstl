Slang Backend
=============

The Slang backend covers CrossGL-to-Slang generation and Slang source import.
It is selected through the ``slang`` target and source aliases.

Pipeline
--------

CrossGL output generation is implemented by
``crosstl.translator.codegen.slang_codegen.SlangCodeGen``. The generator emits
Slang syntax from the shared translator AST, maps CrossGL types to Slang/HLSL
style types, preserves stage entry points, emits constant buffers and resources,
and generates helper functions for selected image and texture operations.

Reverse translation uses ``crosstl.backend.slang.SlangLexer.SlangLexer`` and
``crosstl.backend.slang.SlangParser.SlangParser`` to parse Slang source into the
Slang backend AST. ``crosstl.backend.slang.SlangCrossGLCodeGen`` then
serializes that AST back into CrossGL syntax.

Supported Surface
-----------------

The backend focuses on Slang shader authoring:

* imports, exports, typedefs, structs, constant buffers, globals, and functions
* vertex, fragment, and compute-style entry points represented in the AST
* Slang/HLSL scalar, vector, matrix, sampler, texture, image, and buffer types
* image load/store/atomic helpers and texture sampling/query helpers
* semantics and resource attributes that align with DirectX-style shader code
* storage buffers marked ``@buffer_layout(metal)`` whose element the HLSL
  structured-buffer rules lay out differently, such as a Metal ``float3``
  followed by a ``float``, declared as ``uint`` words and read and written at the
  marked offsets; an element the words cannot carry is refused with
  ``project.translate.structured-layout-unsupported``
* storage buffers of 8- and 16-bit values that the HLSL rules place elsewhere, such as
  ``packed_half3``, held as ``uint`` words at the source's byte offsets (see :doc:`glsl`)

Fixed samplers
--------------

A sampler whose state the shader fixes, such as Metal's ``constexpr sampler``,
is bound by the host, because Slang declares no sampler with a state of its own.
The ``// crosstl-fixed-samplers:`` header lists the name, the binding and the
state of each one.

Implementation Notes
--------------------

Slang overlaps with the DirectX backend, but it has its own syntax surface and
helper generation. Keep Slang-specific resource helper names and type mappings
inside ``SlangCodeGen``. Promote a helper to shared code only when DirectX,
GLSL, or another backend needs exactly the same behavior.

A CrossGL storage buffer, ``buffer T* name``, is declared at the interface as
``RWStructuredBuffer<T> name`` (``StructuredBuffer<T>`` when it is declared
``readonly``), with the binding and register the other backends give it, and
``*name`` reads ``name[0]``. Slang has no pointer to bound memory: a global
pointer becomes an implicit shader parameter holding one buffer-device address,
which a host cannot bind as a storage buffer on any ``slangc`` target. An
interface block instance, ``buffer BlockName name``, keeps its block lowering.

Cooperative Vectors
-------------------

``CoopVec<T, N>`` and the ``coopVec*`` functions are read from Slang, GLSL
(``GL_NV_cooperative_vector``) and SPIR-V (``SPV_NV_cooperative_vector``) and
become ordinary code: a structure that holds the elements, and helper functions
that loop over them. The translated program needs no extension, in Slang and
SPIR-V output too, and runs on every device, without the hardware's speed. The
values follow the extension: inputs are converted with rounding and saturation,
sums of ``half`` elements are computed in ``float`` and rounded once, and each
addition of the training functions is atomic.

A matrix in the ``InferencingOptimal`` or ``TrainingOptimal`` layout is refused
with ``project.translate.cooperative-vector-unsupported``, because only the
driver knows the order of its elements. Convert it to ``RowMajor`` on the host
first. The 8-bit floating-point component types are refused as well.

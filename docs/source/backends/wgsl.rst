WGSL Backend
============

The WGSL backend emits WebGPU shader source from CrossGL. It is selected
through the ``wgsl`` or ``webgpu`` target aliases.

Pipeline
--------

CrossGL output generation is implemented by
``crosstl.translator.codegen.wgsl_codegen.WGSLCodeGen``. The generator maps the
shared CrossGL AST to WGSL syntax, including ``fn`` signatures, WGSL scalar and
vector types, entry point attributes, struct member attributes, and compute
``@workgroup_size`` metadata.

WGSL is also a source language. The frontend in ``crosstl/backend/WGSL`` reads
a ``.wgsl`` module and imports it to CrossGL, so a WGSL shader translates to
every other target, and the WGSL input row of the coverage report measures it.
WESL sources (``.wesl``) and WGSL JSON artifacts (``.wgsl.json``) are refused
with a diagnostic that asks for the WGSL module itself.

Supported Surface
-----------------

The initial WGSL target surface covers common portable shader output:

* vertex, fragment, and compute entry point generation
* scalar, vector, matrix, array, struct, function, and local variable syntax
* brace initializers of structures, such as ``Pair p = {x, 2.0};``, written as
  the structure's value constructor ``Pair(x, 2.0)``, with each value converted
  to its member's type and omitted members set to zero; an initializer with
  more values than members, or one for a structure WGSL cannot construct, is
  refused with ``project.translate.wgsl-struct-initializer-unsupported``
* brace initializers of vectors and matrices, such as ``vec3 v = {x, 1.0, 2.0};``
  or ``mat2 m = {{1.0, 0.0}, {0.0, x}};``, written as the type's value
  constructor ``vec3<f32>(x, 1.0, 2.0)``, with one vector per matrix column or
  one scalar per component, each value converted to the component or column
  type and omitted vector components set to zero; any other list is refused
  with ``project.translate.wgsl-vector-initializer-unsupported``
* generic functions, monomorphized into one concrete WGSL function per
  instantiation the module calls; calls whose type arguments cannot be
  deduced, ambiguous generic overloads and generic resource parameters are
  refused
* stage input/output semantics mapped to ``@location`` and ``@builtin``
  attributes; unbound vertex and fragment entry parameters take the lowest
  free ``@location``, integer user IO is marked ``@interpolate(flat)``, and a
  ``gl_*``/``SV_*`` system semantic without a WGSL built-in value (for example
  ``SV_PrimitiveID`` or ``SV_ClipDistance0``) is refused with
  ``project.translate.wgsl-stage-io-unsupported`` instead of becoming a user
  location
* explicit WGSL ``@location``, ``@builtin``, ``@interpolate``, and
  ``@invariant`` attributes preserved from CrossGL declarations
* compute workgroup size metadata from CrossGL layout qualifiers
* direct compute builtin references such as ``gl_GlobalInvocationID`` injected
  as WGSL entry point parameters
* compute ``barrier()`` calls lowered to ``workgroupBarrier()``
* storage buffers marked ``@buffer_layout(metal)`` or
  ``@buffer_layout(hlsl_structured)`` whose element WGSL lays out differently,
  such as a Metal ``float3`` followed by a ``float`` (16-byte offset, 48-byte
  stride) or an HLSL ``{ float a; float3 b; }`` (``b`` at byte 4, 16-byte
  stride), declared as ``array<u32>`` and read and written through ``bitcast``
  words at the marked offsets, as the GLSL and SPIR-V outputs do; an element or
  access the words cannot carry (an HLSL-layout matrix, a Metal ``bool``, a
  16- or 64-bit value) is refused with ``project.translate.structured-layout-unsupported``. Uniform
  buffers, unmarked buffers and marked buffers whose layout WGSL already gives
  are declared as before
* deterministic diagnostics for non-WebGPU stages and pointer types that do not
  have a safe WGSL lowering yet
* deterministic diagnostics for CrossGL combined texture/sampler resources,
  and texture sampling calls that need explicit WebGPU binding lowering before
  they can emit valid WGSL
* typed diagnostics (``project.translate.wgsl-numeric-type-unsupported``) for
  64-bit floating-point and bfloat16 types and vectors of 64-bit integers, which
  WGSL cannot represent; they are never narrowed to ``f32`` or ``i32``
* 64-bit integers written as ``vec2<u32>``, the low word in ``x`` and the high
  word in ``y``, with generated functions for arithmetic, shifts, comparisons and
  conversions; buffers keep their layout. A 64-bit atomic and a use whose type is
  not known are refused with ``project.translate.wgsl-wide-integer-unsupported``
* ``texture(sampler, coords, bias)`` lowered to ``textureSampleBias`` with the
  texture's split sampler, and ``texture(texture, sampler, coords, bias)``,
  the form HLSL ``SampleBias`` and Metal ``bias()`` import as, with its
  explicit sampler; a bias on a 1D or depth texture, which have no
  ``textureSampleBias`` overload, through a comparison sampler, or on an
  element of a sampled texture array selected at run time is refused with
  ``project.translate.wgsl-texture-bias-unsupported``, and a bias in a compute
  stage with ``project.translate.wgsl-implicit-lod-stage-unsupported``
* typed diagnostics (``project.translate.wgsl-integer-texture-sample-unsupported``)
  for ``texture``, ``textureLod``, ``textureGrad``, ``textureOffset`` and their
  offset forms on ``isampler*`` and ``usampler*`` textures, which WGSL cannot
  sample; ``texelFetch`` and ``textureSize`` on them become ``textureLoad`` and
  ``textureDimensions``
* typed diagnostics (``project.translate.wgsl-cube-texture-offset-unsupported``)
  for ``textureOffset``, ``textureLodOffset``, ``textureGradOffset``,
  ``textureCompareOffset`` and ``textureCompareLodOffset`` on cube array
  textures, for which WGSL has no offset lookup
* typed diagnostics (``project.translate.wgsl-cube-texel-fetch-unsupported``)
  for ``texelFetch`` and ``texelFetchOffset`` on cube and cube array textures,
  for which WGSL has no ``textureLoad``
* storage buffers whose 8- and 16-bit values take 32 bits, or keep the source's bytes
  with ``narrow_buffer_layout="source"`` (see :doc:`glsl`)

Extensions of wgpu
------------------

The WGSL specification has no ray queries, barycentric weights, per-vertex fragment
inputs, draw index, or mesh, task and ray tracing stages. For a program that uses them
the output names the extension of wgpu (naga) that has them, such as ``enable wgpu_ray_query;``,
``enable wgpu_per_vertex;``, ``enable draw_index;`` or ``enable wgpu_mesh_shader;``.
naga traces rays with hit group offset, stride and miss shader 0 only, and has no
intersection or callable shaders; other uses are refused. Such a module needs the matching wgpu feature and does not run in a browser.

Extensions of wgpu
------------------

The WGSL specification has no ray queries, barycentric weights, per-vertex fragment
inputs, draw index, or mesh, task and ray tracing stages. For a program that uses them
the output names the extension of wgpu (naga) that has them, such as ``enable wgpu_ray_query;``,
``enable wgpu_per_vertex;``, ``enable draw_index;`` or ``enable wgpu_mesh_shader;``.
naga traces rays with hit group offset, stride and miss shader 0 only, and has no
intersection or callable shaders; other uses are refused. Such a module needs the matching wgpu feature and does not run in a browser.

Fixed samplers
--------------

A sampler whose state the shader fixes, such as Metal's ``constexpr sampler``,
is bound by the host, because WGSL declares no sampler with a state of its own.
The ``// crosstl-fixed-samplers:`` header lists the name, the binding and the
state of each one. WebGPU has no border addressing: reads of mipmap level 0
with ``clamp_to_zero`` or ``clamp_to_border`` become texel fetches.

Implementation Notes
--------------------

WGSL differs from the C-like shader targets because stage interfaces are part
of entry point signatures and struct field attributes, not global ``in`` and
``out`` declarations. Keep WGSL-specific type, semantic, and binding decisions
inside ``WGSLCodeGen`` until another backend needs the exact same behavior.

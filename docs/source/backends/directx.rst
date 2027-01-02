DirectX and HLSL Backend
========================

The DirectX backend covers both CrossGL-to-HLSL generation and HLSL-to-CrossGL
import. It is selected through the ``directx``, ``hlsl``, or ``dx`` target and
source aliases, depending on whether the caller is emitting a target shader or
loading existing HLSL.

For project planning and target selection, ``dx11``, ``dx12``, ``d3d11``, and
``d3d12`` are accepted as target aliases for the same HLSL emitter. They
represent Direct3D deployment profiles, not separate DXBC or DXIL binary
artifact generators. Use the generated ``.hlsl`` output with the appropriate
Direct3D compiler/toolchain for the final runtime profile.

Pipeline
--------

CrossGL output generation starts from the shared translator AST and is handled
by ``crosstl.translator.codegen.directx_codegen.HLSLCodeGen``. The generator
normalizes stage names, validates resource declarations, maps CrossGL scalar,
vector, matrix, sampler, texture, image, and buffer types to HLSL, and emits
stage entry points such as ``VSMain``, ``PSMain``, and ``CSMain``.

Reverse translation uses ``crosstl.backend.DirectX.DirectxLexer.HLSLLexer`` and
``crosstl.backend.DirectX.DirectxParser.HLSLParser`` to parse HLSL into the
DirectX backend AST. ``crosstl.backend.DirectX.DirectxCrossGLCodeGen`` then
serializes that AST back into CrossGL syntax.

Supported Surface
-----------------

The backend is the primary path for DirectX shader integration:

* shader stages including vertex, fragment/pixel, compute, geometry,
  tessellation, mesh, amplification, and ray tracing stages
* Direct3D 11 and Direct3D 12 target profile aliases that resolve to portable
  HLSL output
* HLSL semantics such as ``SV_POSITION``, ``SV_Target``, ``SV_VertexID``, and
  resource-related system values
* constant buffers, global resources, samplers, comparison samplers, texture
  operations, image atomics, and resource arrays
* preprocessor directives and include handling through the HLSL preprocessor
* HLSL-specific resource validation for duplicate constant-buffer names and
  resource/member shadowing

Typed Storage Views
-------------------

A typed UAV such as ``RWTexture2D<uint> counts`` can use several view
formats. To carry a known host binding through translation, pass
``source_options={"storage_image_formats": {"counts": "r32ui"}}`` to
``crosstl.translate``. For a project, set ``storage_image_formats`` under
``[project.source_options.directx]``. Each key names a storage resource in
the source and each value is a CrossGL image format. CrossTL checks the
texel's numeric kind, component count, any normalization modifier and
any explicit ``[[vk::image_format(...)]]`` against the view. Omit the
mapping to keep the existing behavior for runtime-selected views.

Reading Colour Attachments
--------------------------

A Metal fragment function may read the pixel it draws over: an input
``[[color(n)]]`` holds what the attachment has there (programmable blending).
Direct3D cannot bind one resource as a render target and a shader resource, so
HLSL output declares a resource for each attachment that is read:

* ``Texture2D cgl_color_input_<n>`` for an attachment that the shader only
  reads. Bind it as a shader resource, not as a render target.
* ``RasterizerOrderedTexture2D<float4> cgl_color_attachment_<n>`` (``int4`` or
  ``uint4`` for integers) for one that the shader also writes. Bind it as an
  unordered access view, not as a render target. The shader stores the colour
  there instead of returning it, without the blend state, and overlapping
  triangles do so in primitive order. This needs rasterizer-ordered views, typed
  loads of the format, and one sample per pixel.

Direct3D keeps such a store even where a later test drops the fragment.
Therefore ``[earlydepthstencil]`` runs the depth and stencil tests before the
shader, and a shader that discards fragments, or writes the depth, the coverage
or a second colour for blending, is refused when it also reads and writes one
attachment.

Vertex IDs and the Base Vertex
------------------------------

``SV_VertexID`` excludes the draw's base vertex: a non-indexed draw numbers its
vertices from zero whatever its ``StartVertexLocation``, and an indexed draw
delivers the index buffer value without ``BaseVertexLocation``. The vertex
index of OpenGL (``gl_VertexID``), Vulkan (``VertexIndex``) and Metal
(``[[vertex_id]]``) includes it. HLSL and Slang input therefore imports
``SV_VertexID`` as CrossGL's ``gl_RelativeVertexID``. Direct3D and Slang output
writes it as ``SV_VertexID``; OpenGL, Vulkan and Metal output subtract the base
vertex (``gl_BaseVertex``, ``BuiltIn BaseVertex``, ``[[base_vertex]]``) from
their vertex index, as DXC's ``-fvk-support-nonzero-base-vertex`` does. Vulkan
and Metal report the first vertex of a non-indexed draw as its base vertex, so
their output matches Direct3D for every draw. OpenGL's ``gl_BaseVertex`` is zero
for ``glDrawArrays``, so OpenGL output matches it for indexed draws and for
non-indexed draws that start at vertex 0. The same holds for WebGL output, which
reads ``gl_VertexID`` alone because WebGL 2 draws take no base vertex. OpenGL ES
and WGSL draws can have one that their shaders cannot read, so output for them
refuses it.

Texture lookups through a sampler that return integers (Metal's
``texture2d<uint>.sample``, GLSL's ``usampler2D``) need Shader Model 6.7, so
compile such a shader with ``ps_6_7`` or later. Reading texels by their
coordinates has no such limit.

A shader whose draws all have a zero base vertex can declare so with
``source_options={"zero_base_vertex": True}``. ``SV_VertexID`` then imports as
``gl_VertexID``, which every target, OpenGL ES and WGSL included, can express.

In the other direction, ``gl_VertexID``, ``gl_VertexIndex``,
``gl_InstanceIndex`` and Metal's ``[[vertex_id]]`` and ``[[instance_id]]``
include the draw's base. Direct3D offers the bases
(``SV_StartVertexLocation``, ``SV_StartInstanceLocation``) from Shader Model 6.8
on. A shader that reads ``gl_BaseVertex`` or ``gl_BaseInstance`` needs that
shader model already, so its output adds the base to ``SV_VertexID`` and
``SV_InstanceID`` and matches the source for every draw. For other shaders the default
DirectX target assumes a zero base vertex and a zero base instance.

For draws with nonzero bases, select ``directx-12-draw-bases`` as the backend
or as a project target. A shader that reads only ``gl_VertexIndex`` then takes
both ``SV_VertexID`` and ``SV_StartVertexLocation`` and adds them. The same
rule applies independently to the instance index. OpenGL's ``gl_InstanceID``
and Direct3D's own relative IDs stay relative. A shader that needs neither
base keeps its ordinary shader model.

.. code-block:: python

   hlsl = crosstl.translate("mesh.vert", backend="directx-12-draw-bases")

Compile vertex entries that read either base with ``vs_6_8`` or later. Project
reports record the requested profile in ``provenance.targetProfile``, and the
runtime loader selects the compiler profile for each entry. A project's
DirectX targets share one output directory, so select one DirectX profile
per translation.

When compiling the generated HLSL to SPIR-V with DXC, use
``-fvk-support-nonzero-base-vertex`` and ``-fvk-support-nonzero-base-instance``
to preserve the relative Direct3D IDs. For shaders that also read an explicit
base, use ``-fspv-target-env=vulkan1.3`` on compatible devices. DXC 1.9 can
emit duplicate base inputs for these shaders with the Vulkan 1.1 target.

Vulkan combined image samplers in HLSL
----------------------------------------

The ``hlsl-vulkan`` profile keeps a GLSL combined image sampler at its original
descriptor set and binding. Bind one ``VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER``
descriptor or descriptor array there. The generated HLSL reads its image and
sampler through two declarations with the same ``vk::binding`` attribute.
This also applies when the shader passes the array or one element to a helper.

A descriptor array occupies one Vulkan binding, even when its length is
determined at runtime. The translated shader uses the same index for the
image and its sampler, including nonuniform indices. Evaluate an index with
side effects in a local variable before sampling. CrossTL diagnoses such
indices when duplicating them would evaluate them twice.

Combined descriptor arrays in HLSL input
-----------------------------------------

HLSL written for DXC's SPIR-V target can place an array of three images at
``t4``, its three samplers at ``s4`` and a structured buffer at ``t5``. Vulkan
uses one binding for the array. Direct3D reserves ``t4`` through ``t6``.

For shaders with a Vulkan specialization constant, CrossTL recognizes this
layout when the arrays share a register number and space, have the same
length and are sampled together at the same index. SPIR-V keeps both arrays
at binding 4. GLSL combines the image and sampler and keeps the buffer at
binding 5. For Direct3D, bind the buffer to the register on its generated
declaration. CrossTL skips occupied registers and records the original
Vulkan slot alongside the new one, for example ``register(t7) /* Vulkan set
0 binding 5 */``. Ordinary overlapping Direct3D registers remain an error.

Point sprites in HLSL for Vulkan
---------------------------------

Select ``hlsl-vulkan`` when DXC will compile the generated HLSL to SPIR-V.
This profile reads the rasterizer's two-component point coordinate in a
fragment shader and writes a point size from a vertex output structure.
A GLSL fragment shader that uses ``gl_PointCoord`` can be translated directly.

.. code-block:: python

   from pathlib import Path
   import crosstl

   code = crosstl.translate("sprite.frag", backend="hlsl-vulkan")
   Path("sprite.hlsl").write_text(code, encoding="utf-8")

.. code-block:: console

   $ dxc -spirv -fspv-target-env=vulkan1.1 -T ps_6_6 -E PSMain sprite.hlsl -Fo sprite.spv
   $ spirv-val --target-env vulkan1.1 sprite.spv

In CrossGL, put ``@gl_PointCoord`` on a ``vec2`` fragment input or a member of
its input structure. Put ``@gl_PointSize`` on one ``float`` member of the vertex
output structure. SPIR-V input can also supply these built-ins as stage
variables. Leave both without a location. The generated shader reads the
rasterizer's point coordinate through a static input with SPIR-V built-in
number 16. This keeps the other inputs at their declared Vulkan locations,
including inputs listed out of order.

Compute shaders read the dispatch dimensions directly through Vulkan's
``NumWorkgroups`` built-in. They need no extra dispatch-count constant buffer.

Project reports record ``hlsl-vulkan`` in ``provenance.targetProfile``. The
generated source requires DXC's ``-spirv`` option. The DirectX loader reports
a ``compile-vulkan-hlsl`` action and leaves the artifact unavailable for DXIL
execution. Standard DirectX targets use a geometry shader instead (see below).

Point sprites in Direct3D
-------------------------

Direct3D 10 and later draw a point as one pixel. They have no counterpart for
``gl_PointSize`` and ``gl_PointCoord``. For a fragment shader that reads
``gl_PointCoord``, the ``directx`` output therefore has a third stage, a geometry
shader that turns each point into two triangles of ``gl_PointSize`` pixels:

.. code-block:: console

   $ dxc -T vs_6_0 -E VSMain sprite.hlsl -Fo sprite.vs.dxil
   $ dxc -T gs_6_0 -E GSMain sprite.hlsl -Fo sprite.gs.dxil
   $ dxc -T ps_6_0 -E PSMain sprite.hlsl -Fo sprite.ps.dxil

The first lines of the output have a ``// crosstl-point-sprites:`` record. It
names each geometry shader with its pixel shader, and the register of the
constant buffer ``PointSpriteViewport``. The host does three things:

* It adds the geometry shader to the pipeline that draws the points, with
  ``D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT``.
* It stores the width and the height of the viewport, in pixels, as two floats
  in ``PointSpriteViewport``.
* It keeps ``FrontCounterClockwise`` at ``FALSE``, or turns culling off: the
  triangles are clockwise.

A size under one pixel becomes one pixel, as in Vulkan. Clip distances,
``gl_PrimitiveID`` and the layer reach the pixel shader through the new stage.
When the vertex shader is in a file of its own, as in GLSL, it has to write
``gl_PointSize``. A program with a geometry, tessellation or mesh stage of its
own is still refused when it reads ``gl_PointCoord``.

A program that writes ``gl_PointSize`` and never reads ``gl_PointCoord`` gets no
such stage. Its size is a ``PSIZE`` output, which Direct3D ignores.

Vulkan device addresses in HLSL
---------------------------------

Use the same ``hlsl-vulkan`` profile for GLSL buffer references and SPIR-V
physical storage buffer pointers. Enable Vulkan buffer device addresses and
64-bit integer support on the device. Supply the original 64-bit addresses
in the shader's address table or push constants. The host must keep the
referenced buffers alive, in bounds and aligned as declared by the source.

The generated HLSL uses DXC's ``vk::RawBufferLoad`` and ``vk::RawBufferStore``
with a byte address and the alignment guaranteed at that offset. Compile
with ``-spirv -fspv-target-env=vulkan1.2``. Aggregate accesses follow the
declared member offsets and array and matrix strides.

For signed or unsigned 32-bit and 64-bit integer atomics, the generated
HLSL calls ``Interlocked`` operations on ``vk::BufferPointer``. Add,
minimum, maximum, bitwise AND, OR and XOR, exchange and compare-exchange
return the previous value. Use DXC with ``vk::BufferPointer`` support
and a Shader Model 6.6 profile. Provide naturally aligned addresses and
enable ``shaderBufferInt64Atomics`` for 64-bit operations.

GLSL atomics must use relaxed memory semantics. CrossTL rejects stronger
ordering, coherent or volatile accesses through a reference, and 8-bit
or 16-bit elements. Standard DirectX output continues to reject Vulkan
buffer references.

Domain Shaders without Their Hull Shader
----------------------------------------

HLSL states the spacing and winding of a tessellated patch on the hull shader
(``[partitioning]``, ``[outputtopology]``), GLSL on the evaluation shader.
OpenGL output takes them from the hull shader in the same file. A domain shader
in a file of its own is refused until it states them, either with the same two
attributes on the domain entry point or with source options that name the hull's
values:

.. code-block:: python

   crosstl.translate(
       "terrain.tese.hlsl",
       backend="opengl",
       source_options={
           "domain_partitioning": "fractional_odd",
           "domain_output_topology": "triangle_cw",
       },
   )

Files that hold a hull shader ignore the options.

Unsigned Binary32 Conversions
-----------------------------

Scalar and vector conversions from 32-bit unsigned integers to ``float`` use
integer significand rounding followed by bit reinterpretation. Rounding is
to nearest, ties to even, including zero and the carry from ``UINT32_MAX`` to
``2^32``. This avoids an intermediate rounding step on native implementations
that split the input into a high bit and a signed-range remainder.

Explicit constructors and casts, typed initializers, assignments, helper
arguments and returns retain this conversion. Mixed unsigned-integer/float
arithmetic and comparisons round the integer operand before the operation.
Vector arguments with side effects are evaluated once. Signed conversions,
double precision and bit reinterpretation are separate operations.
Required native tests compare original Metal with the
generated backends and retain a standalone HLSL control for runtime diagnosis;
successful compilation alone does not establish numerical parity.

16-bit Type Semantics
---------------------

Exact source ``half``, ``short``, and ``ushort`` types map to the native HLSL
types ``float16_t``, ``int16_t``, and ``uint16_t``, respectively. Generated
target metadata restricts artifacts that use these types to DirectX 12 and
shader model 6.2, and enables native 16-bit types with
``-enable-16bit-types``.

Explicit DirectX 11 materialization of an exact 16-bit type fails with an
actionable diagnostic instead of silently substituting a minimum-precision
type. Explicit ``min16float``, ``min16int``, and ``min16uint`` types retain
their HLSL minimum-precision semantics.

Scalar and vector binary32-to-binary16 conversions use explicit round-to-nearest,
ties-to-even arithmetic on the representation bits. This preserves source
rounding at casts, initializers, stores, helper arguments and returns, including
compound assignments computed in binary32. The final bit reinterpretation keeps
native 16-bit storage; an ordinary HLSL narrowing cast would truncate instead.
Integer operands are converted through binary32, which exactly represents every
integer within the finite binary16 range. Binary16-to-binary32 widening decodes
the payload explicitly to retain subnormal values. Minimum-precision types and
explicit bit reinterpretations remain separate contracts.

The conversion preserves signed zeros, gradual underflow, overflow to infinity
and NaN classification, but does not promise NaN payload preservation for numeric
casts. Vector arguments are evaluated once. Double-to-half conversions fail
with a structured diagnostic rather than introducing double rounding. Native
half matrix arithmetic is outside this scalar/vector conversion contract.
Required Windows execution checks the same 258,052-value corpus as original and
generated Metal, with midpoint neighbors, both signs and boundary values, plus
conversion sites and side-effect counts. Compiler checks alone do not establish
numerical correctness.

8-bit Values in Storage Buffers
-------------------------------

HLSL has 16-bit types and no 8-bit one, so by default each ``uchar`` of a structured
buffer takes 32 bits, and a ``bool`` beside 16-bit members is refused. With
``narrow_buffer_layout="source"`` a buffer that holds 8-bit numbers, or one-byte flags
beside narrow numbers, becomes a buffer of ``uint`` words that is read and written at
the source's byte offsets:

.. code-block:: python

    crosstl.translate("blend.metal", backend="directx", narrow_buffer_layout="source")

A write to part of a word uses ``InterlockedAnd`` and ``InterlockedOr``, so invocations
can write neighbouring bytes. A buffer whose narrow values all have 16 bits keeps its
``float16_t``, ``int16_t`` and ``uint16_t`` members. The command line and project
options are those of :doc:`glsl`, which also names the buffers that keep the source's
bytes without the option.

Writable Byte Arguments
-----------------------

Source byte values use explicit signed extension or unsigned masking when
passed by value. Writable ``out`` and ``inout`` arguments instead retain their
storage location; applying a value conversion would create a temporary and
lose writeback. Parameter direction follows the selected source overload,
including overloads renamed after their types map to the same HLSL signature.

Indexed byte arguments capture their indices once at the call's evaluation
site, including calls inside conditional arms and loops. Callee assignments
and updates still apply source-width conversion. Required native controls
cover signed and unsigned overflow, nested calls, aliases, scalar/vector locals,
arrays, index effects and output guards. Field arguments have separate DirectX
and OpenGL checks; Metal narrow-field reference binding remains a documented
round-trip limitation.

Byte-reference arguments sharing a storage owner are rejected when either can
write. HLSL parameter copies cannot preserve arbitrary source aliasing, even
when the resulting shader compiles. This guard is conservative for fields and
array elements; it does not prove their disjointness or provide alias-aware
lowering. Wider source-reference aliasing remains outside this byte contract.

Read-Only Pointer Parameters
----------------------------

Resource-handle lowering keeps pointee access separate from the helper's local
pointer value. A helper can advance or rebase a pointer to read-only device or
constant storage without changing the caller's pointer. The backing resource
remains read-only; writes through the advanced pointer are rejected. Required
native controls cover nested helpers, signed offsets, rebasing and returned
aggregates, including caller-pointer preservation and output guards.

Shared References in Aggregates
-------------------------------

Private aggregates can carry references to fixed groupshared arrays of 32-bit
integer or floating-point elements. Each allocation keeps a distinct identity,
including shadowed source names. Aggregate copies, helper calls, pointer rebasing
and writes retain the original shared storage. Device and workgroup references
cannot select each other's backings. Unsupported layouts, initialized shared
allocations and dynamic entry-point workgroup bindings remain diagnostic.
Required native controls compare guarded, four-lane workloads across Windows,
OpenGL and original/generated Metal. These references do not yet support typed
pointer reinterpretation inside an aggregate.

Storage-to-Workgroup Record Copies
----------------------------------

Immediate assignments between aligned byte-record pointer views can copy from
typed storage buffers into groupshared arrays. The record must contain one fixed
8-bit array, with no padding, spanning whole words of matching 32-bit integer or
floating-point backings. Copy addresses are captured before the first write;
the byte record is not represented as an expanded HLSL integer array.

The entire destination span is checked against its concrete backing, including
forwarded helper offsets, pointer rebasing and bounded loop iterations. Unknown
ranges, incompatible layouts, excessive alignment, read-only destinations and
side-effecting addresses remain diagnostic. Native controls check exact output
words and untouched guards on Windows, with original/generated Metal and OpenGL
controls. The same whole-word copy can use pointers held in private aggregates
when a project ``workgroup_access_assertions`` contract covers every destination
element, including the expanded record tail. Its ``parameter`` selector is the
source member path, such as ``cursor.destination``; ``function`` and ``entry_point``
select the source use. The asserted span must fit every compatible shared backing.
These are caller-supplied preconditions, not inferred bounds or runtime guards.
General pointer reinterpretation through aggregate members remains unsupported.

Software Subgroup Reductions
----------------------------

The explicit ``software_subgroup_width=32`` target option lowers scalar
``WaveActiveSum``, ``WaveActiveMin``, ``WaveActiveMax``, ``WaveActiveAllTrue`` and
``WaveActiveAnyTrue`` through groupshared storage. It also supports ``WaveShuffleDown`` with
``relative_wave_shuffle_out_of_range="self"``. Each logical group contains 32
consecutive local invocations, independently of the device's physical wave
width. Multiple logical groups share an allocation but never read each other's
values. Every invocation participates in both barriers around a collective;
unproven divergent control flow remains a structured translation error.

Execution-only ``subgroupExecutionBarrier()`` calls use
``GroupMemoryBarrierWithGroupSync()`` only under the same checked software
subgroup contract. The convergence proof includes barrier-only entries and
transitive helpers, even when no reduction or shuffle is present. Unproven
partial-workgroup branches, early exits, loops and recursive calls are rejected.
Native-wave lowering writes the barriers as memory fences without a wait,
``GroupMemoryBarrier()`` for ``subgroupExecutionBarrier()`` and
``AllMemoryBarrier()`` for ``subgroupBarrier()``: Direct3D executes the lanes of a
wave simultaneously and needs no explicit barrier for it. Declared source functions with the same name retain their own semantics.
Local variables and functions named after the emitted HLSL intrinsic are renamed;
a colliding global declaration produces ``target-intrinsic-shadowed``.

Absolute ``WaveReadLaneAt`` operations share the checked software lowering
used by ``WaveShuffleDown``. They allow a different source lane per invocation;
uniform indices also implement broadcasts. Generated scratch accesses are
bounded to active lanes in the logical subgroup. Source reads from inactive or
out-of-range lanes remain undefined and are not a portable numerical contract.
Both arguments are evaluated once, including side effects in vector constructors.

Software ``WaveShuffleAndFillUp`` supports three- and four-argument forms with
32-bit integer and floating-point scalars, Boolean values and ``uint2`` payloads.
The optional modulo partitions each logical subgroup into segments of 2, 4, 8,
16 or 32 lanes. Lanes below delta read the corresponding upper fill lanes,
not the calling lane's fill value. Value and fill phases reuse bounded scratch
with unconditional barriers between reads and writes. Invalid segment widths,
deltas outside the segment and inactive source lanes have no portable result;
internal bounds handling is only a memory-safety measure. Source operands are
evaluated once, and existing workgroup-convergence requirements still apply.

Fixed-stride collective loops can use preceding local integer constants in
entries and helpers. The proof retains declaration scope and representable
intermediate arithmetic, rejects mutable or escaped values, and checks the
terminating increment. Runtime bounds without a checked range remain diagnostic.

Software shuffles preserve signed and unsigned 16-bit and 64-bit integer
payloads in typed groupshared storage, as well as 32-bit integers and floats.
Two-word ``uint2`` payloads preserve both halves of source 64-bit wrappers.
The wider shuffle support does not enable wider arithmetic reductions.
Partial logical groups use only active invocations; offset checks precede
lane addition, and repeated calls synchronize before reusing scratch storage.

The entry captures ``SV_GroupIndex`` in private per-invocation storage before
executing source statements. All dependent helpers use that captured identity,
including helpers with invocation-like parameter annotations. If the source
does not expose a complete local index, a collision-safe internal parameter is
added. Source-visible scalar or vector IDs retain their original values and
ordinary assignment semantics; modifying them cannot change subgroup partners
or shared-memory offsets.

Convergence analysis follows immutable integer and Boolean locals in lexical
scope, including nested counted-loop bounds derived from constant parameters.
Primitive constructors and unshadowed ``min``, ``max`` and ``clamp`` calls preserve
uniformity only when their operands are workgroup-uniform. Writes, reference
aliases, address escapes and possibly mutating calls invalidate these facts.
Lane-dependent bounds and unproven early exits remain translation errors.

Resolved, nonrecursive collective helpers can receive workgroup-uniform scalar
arguments through overloaded source functions. The analysis uses each call's
lexically visible types and selected source signature, including shadowed locals
and forward declarations. Uniformity facts remain separate for each overload;
ambiguous calls and recursive collective graphs remain diagnostic.

The same proof propagates through multiple call levels. A parameter is uniform only
when every call supplies a proven-uniform expression. Different workgroups and
different call sites may supply different values. Mutation, reference or output
parameters, shadowing and lane-dependent arguments invalidate the proof;
``const`` or invocation annotations on a helper parameter do not establish it.
Windows numerical controls compare repeated helper calls and workgroup-dependent
branches with original and generated Metal controls. OpenGL helper-argument
propagation remains a separate limitation.

Invocation-vector components are proven separately. A global or local ID
component is workgroup-uniform when its corresponding declared workgroup
dimension is one. For example, global ``y`` can select an entire ``(32, 1, 1)``
workgroup, but not a ``(32, 4, 1)`` workgroup. This fact does not make the whole
vector uniform and is not inferred from helper-parameter annotations. Mutation,
aliasing and lexical shadowing invalidate the component proof. Windows tests
exercise whole-workgroup early returns and row-dependent loops across multiple
three-dimensional dispatch shapes while checking inactive outputs and guards.

Votes require scalar ``bool`` operands and return the same Boolean result to
every invocation in the logical subgroup. Operands are evaluated once; shared
scratch is synchronized before reuse, including consecutive all/any calls.
Boolean payloads do not enable numeric reductions or shuffles on Boolean values.

Equality or inequality of a private binary16/binary32 scalar/vector variable with itself
uses integer-payload NaN classification. This preserves ``value == value`` and
``value != value`` under optimized DXC compilation, which can otherwise fold
these predicates even for ``precise`` locals. Repeated calls, memory accesses,
reference views and other operand types are not collapsed by this lowering.
Native controls cover every binary16 payload, including both NaN signs and
payloads, signed zeros, subnormals and infinities. Optimized compiler checks
require an input-dependent integer predicate for each vector lane.
This does not define general subnormal comparison or arithmetic profiles.

Arithmetic payloads are limited to 32-bit ``float``, ``int`` and ``uint`` scalars. Floating
sums use a precise, increasing-lane-order fold; different native reduction
orders can round differently. Integer sums retain 32-bit wraparound. Floating
minimum and maximum ignore NaNs when a numeric lane exists and return NaN when
all lanes are NaN. Minimum chooses negative zero and maximum chooses positive
zero when both signs occur. NaN payloads are not a portable guarantee, and
floating arithmetic retains the selected DirectX toolchain's denormal behavior.

The Windows execution gate tests mixed reductions and shuffles, scratch reuse,
three workgroups with four logical subgroups each, integer overflow,
cancellation, NaNs, infinities and signed zeros. It retains compiler output,
shader and module hashes, input words and full output readbacks. This explicit
software path does not replace native-wave generation when the option is absent.
The word-level execution receipts also retain the selected device and loaded
Direct3D runtime library paths and hashes, including after dispatch failures.
The cooperative-matrix gate includes a scalar ``precise`` multiply/add control
under ordinary and ``-Gis`` compilation. Its cancellation case distinguishes
separate rounding from contraction without subnormal operands or outputs.
Compiler success alone does not establish this runtime arithmetic contract;
the scalar controls supplement, rather than replace, the complete matrix
numerical comparison.

Scalar products also support float32, int32 and uint32 in software mode. They
combine adjacent lane pairs with strides 1, 2, 4, 8 and 16, rather than using
the sum's increasing-lane fold. Floating products retain each multiplication's
rounding boundary; integer products wrap modulo 2^32. A separate required native
gate compares this order with original Metal, including a finite rounding case
and an overflow/underflow case where other orders produce different results.
NaN payloads are not a portable guarantee. Narrow, vector and wider products
remain diagnostic in software mode; widening a carrier does not preserve
source-precision rounding by itself.

Pure reduction helpers may return early on a subgroup-wide Boolean vote.
Software lowering evaluates the vote and reduction before selecting the return
value, so different logical subgroups can retain different results without
skipping workgroup barriers. This requires a direct all/any vote (or an immutable
local holding it), a scalar reduction and safe by-value operands. Memory loads,
effectful calls, mutation, division and unknown control flow are not speculated.
Native mode keeps the original branch. Required native checks retain NaNs in
different subgroups, both return paths, repeated calls and buffer guards.

Scalar declarations initialized by pure subgroup wrappers can also
be lifted out of a proven subgroup-ID condition. Input loads and argument
effects remain conditional; all workgroup invocations execute the wrapper,
using zero inputs for inactive subgroups, and stores keep their original guard.
The proof admits private scalar assignments, pure comparison helpers and
checked finite loops, including positive multiplication and left-shift induction.
Every visited induction value and the terminating update must fit the source
type. Integer overflow, unchecked shifts, floating-to-integer conversions and
runtime loop bounds are not speculated. Immutable, unescaped subgroup-ID
predicates are required. Else branches, resource-reading wrappers, scalar reference
effects, ambiguous overloads and unproven participation remain diagnostic.
Native controls include partial groups, inactive subgroups and repeated calls,
including side effects in unused arguments. This is not general if-conversion.
Flat by-value structs of supported scalar fields are also admitted. Constructor
helpers must initialize every field before the complete value is read; member
reads and writes stay private. Inactive structs receive typed zero fields,
including Boolean ``false``. Nested calls require a unique compatible overload.
Reference or storage-qualified parameters, aggregate resource access, partially
initialized returns and unsupported layouts remain diagnostic.

A separate required Windows gate translates eight pinned MLX gated-delta
backward configurations with software subgroups and dispatches the generated
DXIL using the upstream ``(32, 4, 1)`` workgroup shape. All six gradients are
checked against the same independent reference and tolerances used by the
Metal gate. Evidence includes all output words, guard regions, compiler output,
resource bindings and module identities. Read-only input bindings are uploaded
but not read back by the DirectX driver. These are direct kernel tests, not a
claim of complete MLX host integration or upstream-suite coverage.

Groupshared Boolean Storage
---------------------------

DXC loads a ``groupshared bool`` word with ``!range [0, 2)``. A program that
reads a word before writing it, as MLX's ``contiguous_scan`` reads all 32
``simdgroup_sums`` slots after writing one per SIMD-group, therefore has an
undefined load in DXIL rather than an unspecified value. The DirectX-only
``project.source_options.<backend>.target_options.directx.groupshared_bool_storage``
option selects the word type: ``"bool"`` (the default) keeps the declaration,
and ``"uint"`` declares groupshared bool scalars and arrays of any rank as
``uint`` words. Accesses keep their source form and use HLSL's implicit
conversions, so a store writes 0 or 1 and a Boolean read tests ``word != 0``;
the loads carry no range metadata. Other element types and groupshared
records with Boolean members are unchanged.

Implementation Notes
--------------------

The generator keeps per-function resource context while rendering a function so
that texture, sampler, and implicit sampler arguments can be emitted in the
shape expected by HLSL. Stage helpers live in ``stage_utils`` and resource array
size inference lives in ``resource_arrays``; keep backend-specific behavior in
the DirectX generator unless the rule is shared by multiple targets.

When extending this backend, add focused tests under the DirectX translator and
backend test folders. Prefer documenting new public behavior on this page and
API details in the relevant class or function docstrings.

Keep profile-specific API packaging, root signature generation, bytecode
container output, and shader compiler invocation outside ``HLSLCodeGen`` until
the project has an explicit target-profile pipeline for those artifacts.

Vulkan SPIR-V Backend
=====================

The Vulkan SPIR-V backend covers CrossGL-to-SPIR-V text generation and Vulkan
SPIR-V-style source import. It is selected through the canonical ``vulkan``
target/source name or the ``spirv`` and ``spv`` aliases.

Choosing the Vulkan environment
-------------------------------

When assembling for Vulkan 1.2 or 1.3, select the matching output profile.
For example, these commands translate, assemble and validate a compute shader
for Vulkan 1.2.

.. code-block:: console

   $ crosstl translate kernel.cgl --backend vulkan1.2 -o kernel.spvasm
   $ spirv-as --target-env vulkan1.2 kernel.spvasm -o kernel.spv
   $ spirv-val --target-env vulkan1.2 kernel.spv

Use ``vulkan1.3`` in all three commands for Vulkan 1.3. The same names work
as the ``backend`` argument to ``crosstl.translate``. The assembler selects
SPIR-V 1.5 for Vulkan 1.2 and SPIR-V 1.6 for Vulkan 1.3. Both profiles use
``StorageBuffer`` with ``Block`` for storage buffers and list the global variables
used by each entry point in its interface. The existing ``vulkan``, ``spirv``
and ``spv`` targets keep their default output.

Pipeline
--------

CrossGL output generation is implemented by
``crosstl.translator.codegen.SPIRV_codegen.VulkanSPIRVCodeGen``. The generator
builds a SPIR-V module from the shared translator AST, assigns result ids,
registers types, constants, variables, functions, entry points, capabilities,
decorations, and ordered instruction sections.

Reverse translation uses ``crosstl.backend.SPIRV.VulkanLexer.VulkanLexer`` and
``crosstl.backend.SPIRV.VulkanParser.VulkanParser`` to parse Vulkan/SPIR-V style
source into the Vulkan backend AST. ``crosstl.backend.SPIRV.VulkanCrossGLCodeGen``
then serializes that AST back into CrossGL syntax.

Supported Surface
-----------------

The backend focuses on Vulkan shader module structure:

* shader stages and execution models for vertex, fragment, compute, and related
  entry-point forms
* SPIR-V type, pointer, array, image, sampler, sampled-image, and function type
  registration
* descriptor sets, bindings, push constants, layouts, input/output variables,
  and storage classes
* arithmetic, logical, selection, loop, function-call, texture, image, and
  resource-query instructions
* deterministic module ordering for capabilities, extensions, imports,
  decorations, types, constants, globals, functions, and entry points
* storage buffers whose 8- and 16-bit values take 32 bits, or keep the source's bytes
  with ``narrow_buffer_layout="source"`` (see :doc:`glsl`)

Binding the Functions of a Metal File
-------------------------------------

Metal gives each function its own numbers for buffers, textures and samplers,
and a Vulkan pipeline has one number for each resource, whatever stage reads it.
An argument keeps its Metal number where that is free. Otherwise it takes the
next free binding, in the order buffers, textures, samplers:

* A vertex and a fragment function that both use ``[[buffer(0)]]`` get two
  bindings, since one pipeline has both. When the two declare the same name and
  type at the same number, they share one binding.
* Two vertex functions keep their numbers, and so do two kernels.

Read the numbers from the names in the module, or from the project report.

Binding Nested Metal Argument Buffers
-------------------------------------

A read-only pointer in one element of a Metal argument-buffer array can
select a second array of records that contain resources. For example, a
kernel might read ``meshes[i].parts[j].image`` where each mesh has a different
number of parts. To bind this kernel in Vulkan, concatenate the parts and
use the bindings of the generated SPIR-V module.

* Put one 32-bit unsigned starting index per mesh in the storage buffer
  ``meshes_parts_offsets``. Count records from the start of the parts array.
  For meshes with two, three and one parts, the offsets are ``[0, 2, 5]``.
* Bind each part's data fields in ``meshes_parts`` if the record has data.
  Bind its image at the same index in the descriptor array
  ``meshes_parts_image``. For example, part 1 of mesh 1 uses index 3 for both.
* Repeat this layout for each nested pointer. Keep every resulting record
  index in range and representable as a 32-bit unsigned integer. Use the
  actual binding numbers and names from the module, since a name can gain a
  suffix to avoid a collision. Device support for nonuniform indexing is
  required when threads select different descriptors.

Other uses of such pointers have no table of starting indices: a chain that
leads back to its own type, a pointer that a helper function follows, a
writable one, and a null test. The module then reads the pointers themselves.
Every member of the argument buffer keeps the place it has in Metal, and the
host stores:

* the ``VkDeviceAddress`` of a buffer where Metal's host stores its
  ``gpuAddress``;
* the 64-bit index of a texture or sampler in the descriptor heap where
  Metal's host stores its ``gpuResourceID``.

The module declares ``PhysicalStorageBufferAddresses`` when it follows an
address. An array of pointers inside a record remains unsupported.

Reading Colour Attachments
--------------------------

An input ``[[color(n)]]`` of a Metal fragment function holds what colour
attachment ``n`` has at the pixel (programmable blending). SPIR-V output reads it
as a subpass input, ``cgl_color_input_<n>``, whose ``InputAttachmentIndex`` is
``n``. Dynamic rendering numbers the attachments so with
``VK_KHR_dynamic_rendering_local_read``; a render pass lists attachment ``n`` as
input attachment ``n`` of the subpass. Triangles that overlap in one draw read
each other's colours only with ``VK_EXT_rasterization_order_attachment_access``.
Slang output declares ``SubpassInput`` in the same way.

Preserving Cooperative Matrices
-------------------------------

Use the ``vulkan-cooperative-matrix`` backend to round-trip native subgroup
matrix types through CrossGL. For example, given a compute module in SPIR-V
assembly and a device that supports its matrix shapes and element types, the
following calls preserve its KHR or NV instructions for supported transfers
and multiply-adds.

.. code-block:: python

   from pathlib import Path
   import crosstl

   source = crosstl.translate("tile.spvasm", backend="cgl")
   Path("tile.cgl").write_text(source, encoding="utf-8")
   assembly = crosstl.translate("tile.cgl", backend="vulkan-cooperative-matrix")

A KHR declaration such as
``spirv_khr::CooperativeMatrix<float,8,16,subgroup,matrix_a>`` records its
role as ``matrix_a``, ``matrix_b`` or ``accumulator``. The corresponding NV
type is ``spirv_nv::CooperativeMatrix<float,8,16,subgroup>``. It has no role
operand. The KHR-only profile ``vulkan-khr-cooperative-matrix`` rejects NV
types. The ordinary ``vulkan`` backend keeps its portable lowering.

The importer requires constant dimensions and subgroup scope. Native transfers
require a supported buffer or workgroup pointer with a provably uniform, aligned
offset. Assembly validation alone cannot determine whether a device supports
the requested matrix shape.

Implementation Notes
--------------------

SPIR-V generation is stateful: ids, type caches, decorations, and control-flow
blocks are all part of one module build. Keep module-level state transitions in
``VulkanSPIRVCodeGen`` and avoid sharing mutable SPIR-V state with text
backends. Tests should assert both generated instructions and stable ordering
when changing this backend.

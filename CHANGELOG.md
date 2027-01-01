# Changelog

Notable changes to CrossTL for people who install and use it, newest first. Internal refactors, test and CI changes are left out; the commit history has them. Entries for newer changes wait in `changelog.d/` until the next release is prepared.

## [Unreleased]

---

## [4.0.0] - 2027-01-01

Happy New Year, everyone! Thank you for sharing shaders, reporting bugs and contributing fixes throughout 2026.

### Added

- Metal argument buffers with nested pointers such as `scene.meshes[id].submeshes[part].indices[i]` translate to SPIR-V, Slang and Vulkan GLSL. Store each buffer’s 64-bit `VkDeviceAddress` at the Metal `gpuAddress` offset and use 64-bit descriptor indices for textures and samplers behind those pointers.
- Metal's null tests for acceleration structures are false in SPIR-V, Slang, GLSL and WGSL, where a host always binds one.
- A member read through a moved pointer, such as `nodes[i].next->v` in Metal and Slang, translates to SPIR-V, Slang and Vulkan GLSL.
- `crosstl.check(source, backend="opencl")` accepts OpenCL built-ins such as `get_fence` without generating code. The optional backend name or alias selects the same declarations as translation (#2272).
- OpenGL ES and Vulkan geometry comparisons now check both invocations for every input point, including their order and perspective.
- Check all 64 invocations of a GLSL ES workgroup barrier and its OpenCL C translation on llvmpipe and PoCL, including the value shared by lane 32.
- Compare complete storage-buffer records in both directions between OpenCL C on PoCL and GLSL ES on llvmpipe, including nested structs, indexed arrays, integer edge cases and every vector lane.
- Compare the compute stage, invocation ID helpers, captured buffers and repeated buffer-element updates on OpenCL C and GLSL ES devices in both directions.
- Check the returned values and final shared word for signed atomic addition, exchange, compare-exchange and min/max pairs between OpenGL ES and OpenCL C.
- Measure cross products on PoCL and Mesa ES in both directions, checking all defined components and guarded buffer strides.
- Check all storage-image texels alongside the scalar result in both directions between OpenCL C and GLSL ES on PoCL and Mesa.
- Compare fused multiply-add, fractional parts, powers, binary logarithms and smoothstep on PoCL and OpenGL ES. Check every defined result and leave native reference failures unmeasured.
- Read exact square roots and reciprocal roots from scalar OpenCL and vector GLSL ES programs on both devices.
- Compare sampled textures, image arguments, helper calls and texel buffers in both directions between OpenCL C on PoCL and GLSL ES on llvmpipe.
- Check shared-memory exchanges between OpenGL ES and OpenCL C in both directions. Each pair needs its original program and a two-invocation workgroup that reads the other lane after a barrier.
- Require both the original OpenCL C and OpenGL ES swizzle programs and a second translation with distinct per-lane component values for device coverage.
- Measure three-component vector records between GLSL ES and OpenCL C using the source language's array stride, scalar offset and explicitly stored fields.
- Compare OpenCL C by-value arguments with ES uniform blocks in both directions on PoCL and llvmpipe, including Boolean flags, vectors, nested arrays and layout padding.
- Compare both the updated unsigned word and the encoded original value of GLSL ES atomic operations translated to OpenCL C.
- Compare workgroup and invocation builtins between OpenGL ES and OpenCL C with both the original kernel and a two-dimensional launch.
- Check HLSL geometry invocations on Vulkan when DXC emits a separate integer conversion for the point scale.
- Verify the order and positions of both geometry invocations in GLSL, HLSL, Rust, Slang and SPIR-V coverage on Vulkan.
- Compare OpenGL and OpenGL ES atomic counter translations in both directions. Check each returned word, the updated counter and guard words in separate Mesa contexts.
- Check all defined vector components when comparing GLSL ES bit transfers, rounding, step and distance with OpenCL C on Mesa and PoCL.
- Compare GLSL ES scalar compute probes on llvmpipe with their OpenCL C translations on PoCL, preserving signed zero and untouched lanes.
- Check both storage writes and implicit texture sampling when translating between GLSL and GLSL ES. Separate guarded draws verify mip selection, projection and signed offsets on Mesa.
- Check GLSL ES fragment colors, discard, facing, interpolation, draw buffers and derivatives against native OpenGL ES pixels on Mesa.
- Verify storage image loads, dimensions and all four channels of a store in GLSL ES coverage against native OpenGL ES readbacks.
- Compare original desktop GLSL 4.60 scalar shaders on llvmpipe with their OpenCL C translations on PoCL when explicitly requested. Keep unsupported OpenGL contexts unmeasured.
- Verify desktop GLSL scalar operations, control flow and type conversions on lavapipe against the generated OpenCL C programs on PoCL.
- Check HLSL, Slang and WGSL scalar probes on lavapipe against their OpenCL C translations on PoCL, including unwritten lanes, input preservation and output guards.
- OpenCL C to GLSL ES coverage checks the returned word and the updated buffer independently for twelve signed atomic operations on PoCL and llvmpipe.
- Check the results of both hinted OpenCL C loops and the following branch decisions against the GLSL ES translation on PoCL and llvmpipe.
- Compare OpenCL C bitcasts, rounding, step and scalar distance against GLSL ES on PoCL and llvmpipe, including signed zero, NaN payloads and output guard words.
- OpenCL C to GLSL ES coverage compares complete kernels that use helpers, structures and constants. Storage buffers must keep the bindings reserved by the OpenCL declarations.
- Compare OpenCL C scalar kernels on PoCL with their GLSL ES translations on llvmpipe, including signed zeros, untouched lanes and buffer guards.
- Check signed and unsigned 8- and 16-bit squares and integer promotion from OpenCL C to GLSL ES on PoCL and Mesa.
- The coverage matrix can run SPIR-V scalar probes on Vulkan and their OpenCL C translations on PoCL. It checks kernel arguments against the module's storage declarations and verifies all defined results and buffer guards.
- Read all four unsigned wraparound result words per invocation when comparing OpenCL C translations with GLSL, HLSL, Slang, WGSL and Rust. Validate the fixed offsets and keep all 64 lanes and output guards intact.
- Compare Rust scalar storage slices on lavapipe with their OpenCL C translations on PoCL, including the exact input qualifiers, output words, untouched lanes and buffer guards.
- Vulkan coverage compares depth, point coordinates, individual samples, masks and interpolation, and checks that layer and viewport outputs reach the correct destination.
- Check HLSL descriptor-set translations on Direct3D 12 WARP with two constant-buffer payloads at register b3 in space 1.
- Check HLSL push constants and explicit member offsets on Direct3D 12 WARP using two uploads and verified DXIL register bindings.
- Compare WebGL 2 point coordinates, fragment depth and multiple render targets on desktop GL and OpenGL ES, including untouched pixels and active output locations.
- Compare WebGL 2 fragment derivatives with desktop GLSL and GLSL ES on both uniform inputs and independently checked gradients.
- Compare WebGL 2 vertex positions, vertex and instance indices, and point sizes with desktop GL and OpenGL ES through transform feedback.
- Check WebGL 2 fragment coordinates, face orientation, flat interpolation, discard and the fragment stage by comparing original browser pixels with desktop GL and OpenGL ES.
- WebGL math comparisons now check the original shader on both Chromium and the target GL driver. Translated desktop and embedded GLSL must exactly match the same driver’s result, and an inaccurate native reference earns no execution credit.
- Require WebGL 2 texture offset comparisons on desktop GL and OpenGL ES to match both the original zero-offset shader and a separate nonzero-offset draw at the same coordinates.
- Compare WebGL 2 operator, type and control-flow probes against their desktop GLSL and GLSL ES translations using Chromium and Mesa, including branch side effects, uniform layouts and all four color channels.
- Compare WebGL 2 texture samples on desktop GL and OpenGL ES, checking projected coordinates, gradients, mip levels and array and cube layers with real sampler bindings on both targets.
- Check WebGL 2 uniform blocks against translated desktop GLSL and GLSL ES on Mesa, including matrix order, array strides, field offsets, padding and draw results.
- Verify WebGL 2 vector, matrix, packing and bit-conversion results against desktop GLSL and GLSL ES translations, including every output lane, signed zero and the integer part returned through the extra argument to `modf`.
- `BlockScan` and `BlockReduce` of CUB and hipCUB are translated for every backend, with sums, maxima and minima.
- Translate scalar 32-bit integer sums from CUDA CUB BlockScan across the entire thread block. Inclusive and exclusive prefixes can cross warp boundaries, and a separately selected kernel can use its own block size.
- CUDA and HIP input read the functions that round a `double` to nearest (`__dadd_rn`, `__ddiv_rn`, `__fma_rn`), the conversions to nearest (`__int2double_rn`, `__double2float_rn`, `__uint2float_rn`), and `__double2hiint`, `__double2loint` and `__hiloint2double`, which take the words of a `double` apart and join them. Before, output in every language was refused.
- CUDA and HIP projects can select gradual underflow or signed flush-to-zero for scalar binary32 products, including `__fmul_rn`, with `binary32_multiplication_profile`. Native multiplication remains the default.
- CUDA programs that use the elements of `nvcuda::wmma` fragments (`fragment.x[i]`, `num_elements`), and products of 8-bit integers, are now translated for every backend.
- CUDA input now translates a single inline PTX `cvt.rn.f16.f32` to unsigned 16-bit storage, preserving the rounded half encoding in a scalar or an indexed record member.
- Common single PTX instructions in CUDA's inline assembly, such as `cvt.rn.f16.f32`, `bfe`, `bfi`, `lop3`, `prmt`, `shf` and `mad.hi`, are now translated for every backend.
- CUDA's and HIP's `umin` to `ullmax`, `labs` and `llabs`, and HIP's `__bitinsert_*`, `__bitextract_u64`, `__fns32`, `__fns64`, `__mbcnt_*`, `__lanemask_*`, `__ballot64` and `__hip_ds_permute` translate to every target that has their types.
- `lgamma`, `tgamma`, `remainder`, `remquo`, `sincospi`, `j0`, `j1`, `y0` and `y1` of `double` translate to SPIR-V, GLSL, HLSL, Slang and Rust, and so do CUDA's `jn`, `yn`, `erfinv`, `erfcinv`, `erfcx`, `normcdfinv`, `cyl_bessel_i0` and `cyl_bessel_i1`.
- Double-precision `j1`, `cyl_bessel_i1` and `tgamma` keep the sign of zero at the domain boundaries and on underflow.
- The double-precision Bessel functions keep their small finite results even for arguments above `1e300`.
- CUDA programs that multiply matrices with the tensor core instructions `mma.sync` and `ldmatrix.sync` in inline assembly now translate to every target, with 8-bit integers, `half` and `bfloat16`. The quantized matrix products of candle do.
- Whole CUDA warp matrix fragments with 32 lanes now distribute 16×16, 8×32 and 32×8 products across consecutive local invocations, storing only the rows and column each lane needs.
- CUDA input imports whole WMMA fragments for half and bfloat16 matrix products with float accumulation, retaining the tile shape, row and column orders, and the host's launch size.
- Check six GLSL ES memory fences on llvmpipe with both the original program and a separate synchronized two-lane exchange.
- Geometry shaders may read the view index: HLSL and Slang output take `gl_ViewIndex` as an `SV_ViewID` parameter, and GLSL and SPIR-V output read HLSL's `SV_ViewID` parameter as `gl_ViewIndex`.
- Check HLSL and Slang hull shaders against their OpenGL ES translations. Compare all clockwise control points, tessellation levels and shared patch values with independently checked Vulkan and ES readbacks.
- Compare tessellation control and per-patch outputs between OpenGL ES and Vulkan in both directions for GLSL and SPIR-V. Check all three control points, tessellation levels and guard regions on four independently supplied patches.
- Compare quad and isoline evaluation on four patches across OpenGL ES and Vulkan. A single-line patch distinguishes reversed line coordinates while three more patches exercise both lines.
- Compare tessellation evaluation, level reads, clockwise winding and point mode between native OpenGL ES and Vulkan. Both devices must return the expected positions for four guarded triangle patches.
- Compare geometry input positions and adjacency on OpenGL ES and Vulkan, checking all four emitted points, their depth and reciprocal W, and the untouched guard words and pixels.
- Verify input patch counts across OpenGL ES and Vulkan. Each comparison checks the original and translated control shaders with both three and 32 input vertices while keeping the output count at three.
- Compare vertex positions, point sizes and clip and cull distances between real OpenGL ES transform feedback and Vulkan vertex captures in both translation directions.
- Dense `GL_ARM_tensors` reads, writes and dimension queries use one buffer per tensor, with the host supplying dimensions before the element data. Set `source_options={"tensor_buffers": False}` to require the original opaque resource.
- Check desktop GLSL texture samples, projections and signed offsets against known mip levels on llvmpipe.
- The `hlsl-vulkan` profile now translates 32-bit and 64-bit integer atomics through GLSL buffer references and SPIR-V physical storage pointers. Each operation returns the previous value at the addressed word.
- HLSL uses `[GroupSharedLimit(n)]` for compute and amplification shaders above 32 KiB of shared memory and mesh shaders above 28 KiB, requiring Shader Model 6.10 and a device with enough memory. CrossTL imports the attribute from HLSL and leaves it out on targets with their own limits.
- Writes to single samples of multisample images translate to and from HLSL, as `image.sample[index][texel]` of Shader Model 6.7.
- `ByteAddressBuffer` and `RWByteAddressBuffer` loads and stores of `float16_t`, `int16_t` and `uint16_t`, their vectors, arrays and structures with such members translate to every target. Invocations that store the two halves of one word do not overwrite each other.
- HLSL output of fragment shaders that read ``gl_PointCoord`` (Metal's ``[[point_coord]]``): a geometry shader turns each point into two triangles of ``gl_PointSize`` pixels, and the ``crosstl-point-sprites`` record names it and the constant buffer for the size of the viewport.
- Accept host storage image formats for Metal and HLSL inputs so translated shaders can use the pixel layout of the bound view.
- WGSL supports image atomic `add`, `min`, `max`, `and`, `or` and `xor` when the old value is discarded, using Naga’s `atomic` access and wgpu’s `TEXTURE_ATOMIC` feature. Exchange and compare-exchange still require a storage buffer.
- Subgroup operations on `bool` values (`subgroupAnd`, `subgroupOr`, `subgroupXor` in GLSL, and their forms in SPIR-V, OpenCL C and Rust) translate to Slang.
- Metal shaders for SwiftUI and Core Image are read: `SwiftUI::Layer`, which samples at a place in its view instead of its texture, Core Image's `sampler`, `sample_t`, `destination` and colour functions, and functions in `extern "C"`.
- Metal output writes `[[stitchable]]` functions and `SwiftUI::Layer` parameters.
- Vulkan output can follow read-only pointers from an array of Metal argument buffers to records that contain resources. A table of starting record indices lets each parent have a different number of children.
- Metal import preserves the storage layout of bit-fields in structures, class templates and local structures, including boolean, enum and unnamed zero-width fields. Operands narrower than 32 bits promote to `int`.
- CrossGL: `@bit_unit(8)` packs a `bool` bit-field into a byte instead of a 32-bit word.
- Metal ports can set `binary32_boolean_conversion_profile` for the `float` to `bool` conversion forms whose subnormal behavior they have measured. Other conversions, comparisons and input data keep their existing behavior.
- `Pair p(1.5f, 2.0f);` of a Metal class template gets its template arguments from the constructors and deduction guides.
- Metal functions and variables declared `auto` get the type of the value that they return or hold, so member functions of such an object translate. `decltype` of a variable can be a template argument, also inside a lambda, as in MLX's gated delta kernels.
- WGSL output takes Metal's `atomic_thread_fence` and the atomic functions that order memory, such as `atomic_fetch_add(&total, 1)`. A fence becomes `storageBarrier()`, `workgroupBarrier()` or `textureBarrier()` for the memory that the program has.
- Metal output writes geometry shaders from HLSL, GLSL, SPIR-V and CrossGL as mesh functions. One mesh threadgroup runs the shader for one input primitive, which it reads from the buffer `<entry>_input_points`, and writes the points or strips that the shader appends, with their layers, viewports and primitive numbers.
- Metal output keeps every hull shader of an HLSL library. It wrote the last one only.
- Metal translates GLSL-style tessellation control stages from GLSL and SPIR-V into kernels with one threadgroup per patch and one thread per invocation, preserving barriers and cross-point reads. Set the input patch size through the `<entry>_PatchVertices` function constant.
- Metal output writes tessellation evaluation shaders whose functions use the stage's variables, that take structures, arrays, matrices or interface blocks per point or per patch, or that read `gl_TessLevelOuter`, `gl_TessLevelInner`, HLSL's tessellation factors or `gl_PatchVerticesIn` without a control shader.
- Metal output for hit objects and shader execution reordering: `dx::HitObject` of HLSL Shader Model 6.9 and `hitObjectEXT` of `GL_EXT_shader_invocation_reorder`, in the ray tracing pipelines that CrossTL writes for Metal. A hit object, even without an explicit initializer, is a structure with the ray, the hit and its shader record. `MaybeReorderThread` and `reorderThreadEXT` only ask for a faster order of the threads, so Metal output omits these hints while preserving operand side effects.
- Metal output reads the corners of the hit triangle, `gl_HitTriangleVertexPositionsEXT` in GLSL and `TriangleObjectPositions()` in HLSL, from the primitive data of the geometry, in hit shaders and in ray queries. HLSL output takes the whole array as an argument too.
- Metal mesh functions translate in every usual form: the primitive count may be set at the end, by one thread, in a loop, more than once or behind a `return`, `set_indices` and single `set_index` calls may be mixed, and functions and templates may take the mesh object. HLSL, GLSL, SPIR-V, Slang and WGSL output sets the count first and writes whole index vectors; memory shared by the group is only used where a function leaves it no other way.
- Metal mesh and object functions can read `threads_per_threadgroup`, `threadgroups_per_grid` and `threads_per_grid` in HLSL, Slang, GLSL and WGSL output.
- HLSL output: `sum += next(seed)` with a 64-bit `sum` and a function that changes its own variables or another argument was refused.
- Metal input: `v[i] *= s` and `v[i] *= u` with operands of two types in one program, `v[i] /= c ? s : u`, and `(a < b) < c >> (d)`, which was read as the call of a template.
- Ray tracing pipelines from HLSL, GLSL, SPIR-V and Slang translate to Metal: closest-hit, miss and callable shaders become visible functions, any-hit and intersection shaders intersection functions, and record arrays replace the shader binding table.
- Shader records (`shaderRecordEXT`, `[[vk::shader_record_ext]]`) translate to Metal.
- Vulkan, GLSL and Slang can follow device pointers in Metal records read at byte offsets in an untyped buffer.
- Metal output now handles CUDA helpers that return addresses of fixed shared arrays through pointer arguments. Calls in a threadgroup share the same arrays, and assigning two outputs to the same pointer keeps the last assignment.
- Statement expressions in Metal macros (`({ uint x = a; x + 1; })`, a Clang extension) translate to every target.
- Metal structured bindings support structures, arrays, `metal::array` and vectors by value or reference, including in loops and conditions. Indexed references retain the element selected at declaration, and CrossTL diagnoses calls whose returned references would otherwise be copied.
- Metal: atomic operations on textures (`atomic_fetch_add`, `atomic_exchange`, `atomic_compare_exchange_weak`, `atomic_load`, `atomic_store` and their kin, Metal 3.1) and `texture.fence()` translate to SPIR-V, HLSL, GLSL, Slang and Metal, also in functions and on arrays of textures.
- Metal: `texturecube` and `depthcube` textures and arrays of them that a program reads or writes by face, and never samples, translate as two-dimensional array textures with six layers per cube.
- Metal output receives `pervertexEXT` inputs and those that `GetAttributeAtVertex` reads as Metal 4's `vertex_value<T>`, and Metal input reads `vertex_value<T>` for every target.
- Translate calls through Metal visible function tables with local definitions and host-supplied function indices.
- Metal output has storage images of 64-bit unsigned integers, as Nanite's visibility buffer is one: `RWTexture2D<uint64_t>` becomes `texture2d<ulong, access::read_write>`, and `InterlockedMax` and `InterlockedMin` without a result become `atomic_max` and `atomic_min` (Metal 3.1). Metal input reads such textures, and WGSL output accepts them as parameters of functions.
- WGSL and OpenGL ES output read multisampled storage images (`readonly image2DMS`, `RWTexture2DMS`) as multisampled textures when the program does not write to them. The host binds such an image for sampling.
- Use the `directx-12-draw-bases` target for draws with nonzero vertex or instance bases. It adds the required Shader Model 6.8 inputs for base-inclusive indices and keeps relative IDs unchanged.
- OpenCL C coverage now checks seven image dimension and format queries on PoCL for both round trips and generated kernels.
- OpenCL C output translates Metal functions that take a `threadgroup` array, `threadgroup float mem[8]`, as pointers to local memory.
- Accept host storage image formats for OpenCL C kernel arguments so a translation can preserve normalized and single-channel image writes.
- OpenCL C coverage now checks the returned values and every image channel for six typed image read and write operations on PoCL.
- OpenGL output takes compound assignments, `++` and `--` of vectors and of several components in HLSL structured buffers, such as `particles[i].position += velocity * step`, writes to several components, and their values in expressions.
- Partitioned wave and quad operations on 8- and 16-bit integers are translated.
- Functions that hand pointers back through their arguments (`T**`, `T*&`, and Metal's `device T* thread&` and `device T* thread*`) now translate from CUDA, HIP, OpenCL C and Metal to every target. Most targets refused them.
- Every target without pointers takes loops over a row of an array of arrays, `for (p = a[1]; p != a[1] + 3; ++p)`, and the difference of two pointers into one.
- CUDA and HIP kernels may pass a local array to a function as another type, as ggml's `Q4_K`, `Q5_K` and `Q6_K` kernels pass the scales of a block as bytes. A copy is made only when the view and its backing storage remain read-only, including through previously saved pointers.
- Metal kernels that number their quads of threads (`quadgroup_index_in_threadgroup`, `thread_index_in_quadgroup`) or add their values (`quad_sum`), such as MLX's `qmv_quad` kernels, translate to HLSL, SPIR-V, WGSL, Slang, Rust, CUDA, HIP, OpenCL C and Mojo. GLSL output numbers the threads of a quad like its `subgroupClusteredAdd` does.
- A Metal 4 function with `[[required_threads_per_threadgroup(x, y, z)]]`, which `slangc` also writes, has that threadgroup size in every target. HLSL, OpenGL, SPIR-V and Slang output refused it, WGSL, OpenCL C and Rust left the size to the host, and Metal output dropped the attribute.
- HLSL output of a mesh function with an explicit `workgroup_size` no longer writes a `[workgroup_size(...)]` attribute beside `[numthreads(...)]`.
- Search functions that return a pointer from a loop, such as `if (a[j] == v) return a + j;`, translate to HLSL, SPIR-V, GLSL, WGSL and Slang. These targets represent the returned pointer as an offset from the parameter.
- Metal’s `get_sample_position(i)` and HLSL’s `GetRenderTargetSamplePosition(i)` translate into each other with the correct offset between the pixel corner and center. The current sample maps to `gl_SamplePosition` in SPIR-V, OpenGL and OpenGL ES.
- Slang's generic functions over the size of a vector or matrix, such as `vector<T, N>` with `let N : int`, are translated. They were refused.
- The Slang coverage report now compares four descriptor lookup functions on Vulkan using two separately bound storage buffers.
- Slang sources can declare enumerations without a name, in the module or in a structure.
- Metal, WGSL and OpenGL ES can represent `double` values as 64 bits, preserving buffer bytes and implementing arithmetic, comparisons, conversions and math functions with integer operations. Software double precision is substantially slower than `float` and does not support double atomics.
- OpenGL and DirectX software matrix multiplication now accepts Metal half and bfloat16 thread fragments as inputs to a float32 multiply-accumulate. The translator widens values after their original narrow conversion and preserves the accumulator and lane mapping.
- HLSL's `Process*TessFactors*` functions, which round tessellation factors as the tessellator will, are defined in GLSL, SPIR-V and every other output but HLSL and Slang.
- WGSL maps HLSL, GLSL and Metal texel buffers to storage buffers. Explicit `r32f` and `rg32f` elements have strides of 4 and 8 bytes, ordinary unformatted `Buffer<float>` and `RWBuffer<int>` use 16 bytes, and atomic `RWBuffer<uint>` uses 4 bytes.
- Metal's atomic operations on a `texture_buffer` reach WGSL output.
- Buffers and local variables of CUDA, HIP and OpenCL unions that are longer than their alignment, such as `union { float f[4]; half h[8]; }`, translate to every target. They were refused unless a vector had the size of the union.
- Unions without a name in CUDA, HIP and OpenCL structures, such as the scales of llama.cpp's quantized blocks, are read as unions, also in member functions and with structures inside them. They were refused, or their members were unknown in the output.
- A program may read what `printf` returns. OpenCL C's gives 0 and CUDA's the number of its arguments, on every target that prints: `int r = printf("%d", x);` becomes `int r = (printf("%d", x), 0);`.
- The Vulkan conformance runner can dispatch one ray-generation invocation with a callable stage. Two guarded buffers record the caller result, the call count and the data passed in both directions.
- Vulkan coverage now checks the control points and patch constants produced by GLSL and SPIR-V hull shader helpers, including their synchronization and output winding.
- Measure GLSL and SPIR-V control shaders translated to Rust with 32 input points when both modules declare that exact layout, while keeping the three output vertices and guard pixels.
- Compare Vulkan tessellation-control positions, patch constants and unrounded triangle levels for GLSL, SPIR-V and Rust probes after verifying input bounds and a single writer for each output.
- The optimized Rust hull shader check now requires a matched three-point patch and verifies each invocation reaches the barrier after writing its control point.
- Vulkan coverage now verifies counterclockwise tessellation on HLSL, Slang, Rust and SPIR-V control shaders by reading back the ordered corners of each patch.
- Check fragment derivative translations between GLSL, HLSL, Rust, Slang, SPIR-V and WGSL on Vulkan, including the source overload's component count and the exact target derivative mode.
- Measure GLSL ES derivative pairs on Vulkan with a separate fragment draw. The draw checks the changing slopes and every pixel while the original storage-buffer probes remain available for compiler validation.
- Compare fragment viewport indices between OpenGL ES and Vulkan in both translation directions. Each driver draws two indexed rectangles, and the comparison checks every color word against the expected viewport and UV coordinates.
- Compare GLSL ES fragment interpolation across matching Vulkan shader pairs. Keep the original compiler probes and read all four sample planes, leaving alternate legal centroid positions unmeasured.
- Verify quad, isoline and point-mode tessellation on Vulkan by reading positions before clipping and checking untouched pixels. A different legal primitive order remains unmeasured.
- Vulkan checks GLSL, HLSL, Slang, SPIR-V and Rust triangle-domain tessellation evaluation against four patches, including levels, corner order and untouched pixels. Both sides use the same validated rust-gpu profile for Rust.
- Check explicit centroid, sample and offset interpolation on Vulkan for GLSL, Slang and SPIR-V. Compare each covered sample separately and verify that uncovered samples keep their clear values.
- Check fragment derivatives on Vulkan for GLSL, HLSL, Rust, Slang, SPIR-V and WGSL using four independently sloped quads and exact per-pixel readbacks.
- Vulkan coverage now checks the point positions emitted by geometry shaders on point, line, triangle and adjacency inputs. Each native shader must match the expected pixels before its translation can pass.
- Capture geometry shader outputs before perspective division on Vulkan devices that support transform feedback.
- The lavapipe harness can read geometry shader point positions for four independent primitives, including line and triangle adjacency inputs.
- Read two overlapping Vulkan geometry invocations in one draw, including the order of their emitted points.
- Keep each combined image and sampler at the same Vulkan descriptor binding and array index in `hlsl-vulkan`, including nonuniform resource selection and helper calls.
- Read and write Vulkan buffer device addresses in the `hlsl-vulkan` target. Preserve the source block layout and access alignment when compiling GLSL or SPIR-V through DXC.
- Use the `hlsl-vulkan` target to translate point sprites to HLSL for DXC's SPIR-V output. It preserves fragment point coordinates and vertex point sizes on Vulkan (#5747).
- The Vulkan coverage checks now read all four coordinates of invariant vertex positions and verify that the shader marks the position output itself as invariant.
- Let a Vulkan reference declare a fixed two-dimensional local size. Check both axes against the shader and dispatch only complete workgroups.
- Vulkan mesh coverage now verifies the bounded workgroup coordinate conversion emitted by DXC before submitting the original shader for comparison.
- Vulkan coverage now checks mesh primitive culling against both the original culled triangle and a separately translated visible triangle, including geometry, winding and untouched pixels.
- Coverage now verifies the rendered triangle, per-primitive color and primitive ID of single-invocation mesh shaders on Vulkan. It checks the original shader independently before comparing each translation.
- The Vulkan conformance runner can read back a triangle from one mesh shader workgroup, including winding, per-primitive color and primitive ID. Unsupported devices report the missing mesh capability.
- Check Vulkan mesh local invocation indexing with three distinct lane writes and a second, visible projection of the original collinear vertices. Leave unproven addresses and lane guards unmeasured.
- Vulkan mesh coverage now reads back a point or a horizontal line, checks all clear pixels and compares translations only after the original shader matches.
- Vulkan coverage now checks that a mesh primitive reaches the requested framebuffer layer or viewport and leaves the neighboring destination untouched.
- Vulkan coverage now checks that a mesh stage receives the expected task payload. The native Rust probe keeps the one-field record layout required by the task stage.
- Vulkan mesh coverage now checks WorkgroupId using one workgroup on the left and two on the right. Both halves must match a predicted image before a translation can be compared.
- Vulkan coverage now checks HLSL and Slang hull shaders in both directions, including control points, patch constants and tessellation levels, against the native program and an independent image.
- The Vulkan test worker now reads triangle tessellation evaluation positions before clipping, including winding and the unrounded patch levels.
- The Vulkan test harness can now repeat a shader with different texels in combined image samplers and uniform texel buffers while keeping its descriptor bindings and writable images unchanged.
- Check both elements of a task payload array through a separate Vulkan mesh reader. Reject incomplete writes and compare each translated value against a native frame and the host.
- Compare scalar task payloads and task workgroup IDs on Vulkan using a separately compiled mesh reader. Require a verified single launch and compare every pixel against the native and expected image.
- Check two-lane task payloads on Vulkan only when each invocation writes its own element and all invocations reach the same mesh launch.
- The Vulkan conformance worker can now read a task shader's payload through a fixed mesh and fragment pipeline. Separate dispatches distinguish group IDs from a constant, with untouched pixels checked around every row.
- Validate Rust task shader records and mesh launches with a dedicated Vulkan 1.2 profile on both sides of each scalar comparison.
- Vulkan coverage now checks all four samples for WGSL mask inputs and outputs through Naga's HLSL writer and DXC, with both compilers recorded.
- WGSL fragment shaders can compare with a depth texture at a chosen mip level, with a gradient or with a bias: HLSL's `SampleCmpLevel`, `SampleCmpGrad` and `SampleCmpBias`, Metal's `sample_compare` with `level`, `gradient2d` or `bias`, and GLSL's `textureLod` and `textureGrad` on shadow samplers. A bias also works on 1D textures.
- WGSL output translates a function whose local variable hides a reference parameter in an inner block.
- HLSL, GLSL, Slang and SPIR-V support 64-bit integer images with loads, stores and atomic operations. WGSL supports unsigned `r64uint` through Naga for loads, stores and atomic minimum and maximum when their return value is unused.
- Assignments, `++` and `--` can be used as values on buffers whose elements the target lays out differently, such as `o[s[0].count++] = x` with `packed_float3` members in Metal, in SPIR-V, HLSL, OpenGL and WGSL output.

### Improved

- Defer collecting shader names until a mutable static local is found. Skip aggregate call analysis when no operands can be repeated and array constructor analysis when no calls can build arrays.
- Collect shared declarations once when preserving array copies and aggregate comparisons across many shader entry points.
- Skip the search for type aliases when the initial scan found no alias declarations.
- Translation skips pointer analysis for array flattening and shared array merging when there are no candidate arrays.
- The translator reuses uniformity checks when workgroup barriers stay in their original branches. Kernels whose early returns need no rewrite also skip the search for a free flag name (#5922).
- Workgroup barrier analysis checks nested writes without reclassifying each enclosing expression as a possible assignment.
- SPIR-V, WGSL and Rust output copies whole `bool` arrays of up to 256 elements in and out of buffers and constant buffers, and passes them and their elements to `out` and `inout` parameters.
- Collect declarations and writes together when checking whether all lanes can reach the same barrier.
- Shaders that use pointer arithmetic now look up local declarations and address uses without rescanning the function for every operand.
- Large shaders with storage buffers translate faster by sharing layout work across helpers and avoiding a redundant program copy when WebGL rewrites pointer accesses as texture reads.
- Build the list of functions for call analysis in linear time, preserving the first scope of helpers shared by multiple shader stages and keeping overloads distinct.
- Reduce temporary allocations when reading repeated operands in shader rewrites.
- Skip unset fields earlier when scanning shader definitions for code generation, reducing CPU time on large CUDA kernels without changing traversal order.
- Spend less time finding and renaming shared argument names in files with many compute kernels.
- Classify module helpers once when collecting stage entries. Metal checks shared helper reads once for a compute library whose kernels use only their own built-in inputs.
- Check every output lane of paired math calls and verify both the original and updated storage words of atomic operations on supported runtimes.
- CUDA and HIP avoid a redundant float cast around scalar half and bfloat16 conversions passed to single-precision functions.
- Reduce the cost of explicitly rounded CUDA and HIP binary32 products by `0.5f` or `-0.5f`. These scalings preserve signed zeros and round half-way results to even without a full significand multiplier.
- CUDA and HIP imports reuse record dependencies during template placement, skip method rewriting in functions without member calls and avoid looking up operand types for unrelated library calls.
- CUDA and HIP importers spend less time scanning template-heavy kernels for record operations, reserved names, memory copies, deduced types and resource calls.
- CUDA and HIP template imports visit nested operands iteratively, scan a declaration for type traits once and reuse repeated text substitutions within each specialization.
- CUDA and HIP kernels that always stop the device are refused before the other passes run, in about half the time.
- CUDA warp shuffles of one variable in a row now share one exchange through workgroup memory, which saves two barriers for each shuffle after the first. Loops with an inner `break`, `continue` or `switch` and conditions read from read-only buffers no longer count as non-uniform.
- Reduce the cost of reserving shader names by checking common child aliases without allocating a set for every expression.
- Identify the CUDA or HIP kernel that always calls `__trap()` when a target cannot stop the device, before lowering its diagnostic arguments.
- CUDA and HIP library diagnostics for unconditional device traps now show how to select a different kernel when one has a unique name and no proven unconditional trap.
- DirectX passes widened byte buffers directly to helpers with matching element types, avoiding a second translation of CUDA modules such as Candle's convolution kernels.
- Translating a shader whose helpers take writable references now avoids copying their bodies for alias handling when no call passes the same location twice.
- `exp10` of a double is exact for whole powers of ten in every target. It was off by up to several hundred units in the last place, so `exp10(15.0)` gave `999999999999998.6`.
- Whole CUDA and HIP libraries can report an unconditional device trap as soon as the template arguments are known. Selecting a separate usable kernel still works.
- Check the statements before a CUDA warp helper’s first possible return once and keep them ahead of any rewritten branches.
- Binary64 erfc now shares one tail calculation between positive and negative arguments, reducing code size on targets that inline math functions.
- CrossTL now finds the variables an expression reads and writes in one pass and looks up only the functions it calls. This speeds up evaluation order checks in shaders with many helpers or kernel specializations.
- Skip checks for unrelated expression builtins when the shader contains no matching calls or generated reductions. Keep reserved-name diagnostics for integer powers.
- Shaders without generic functions skip searches for their type arguments and unresolved calls when generating CUDA, HIP, Mojo, Slang and SPIR-V.
- Generic structure and enum specialization now finds parameter declarations and possible uses in a single walk, skipping ordinary names and literals when checking for instances.
- GLSL generation spends less time checking integer array indices in large shader functions. It visits nested reads and writes directly and skips the search for shadowed names when all declarations have distinct names.
- GLSL translation spends less time checking array indices in compute kernels by collecting reads and possible writes together when tracking related integer values (#5922).
- Reuse resolved operand types within each GLSL arithmetic conversion, reducing repeated type queries when translating large compute shaders.
- OpenGL: check overloads once per call when tracking writes to arguments, and skip aggregate update analysis for calls without a candidate owner.
- GLSL and GLSL ES now skip argument range analysis for calls that need no resource specialization. This reduces translation time for nested arithmetic helpers.
- GLSL index checks reuse bounds from nested arithmetic and skip redundant cast lookups while still checking the source range of each intermediate operation.
- GLSL and GLSL ES reuse the source types of subexpressions while rendering array subscripts and converting a result to its expected type.
- GLSL output scans a selected compute entry and its dependencies fewer times, including in files with many CUDA kernels.
- GLSL translation now reuses the list of possible writes in nested loops when checking array bounds. Each loop still checks which declaration a write reaches.
- GLSL, GLSL ES and WebGL translation skip alias traversal and generic substitution for built-in numeric types when no declaration in scope overrides them.
- GLSL generation reuses immutable arithmetic metadata and maps each numeric operand’s type once per query, while still resolving aliases and generic substitutions in the current program (#5922).
- GLSL generation skips task payload searches in functions without shared locals and avoids checking absent types for Option support.
- GLSL generation now checks which fields a helper writes once per overload during each range analysis, even when a loop calls the helper repeatedly.
- GLSL reuses control-flow bounds for private pointer helpers whose input ranges stay the same during a proof.
- Skip a second GLSL version scan when the shader text and enabled extensions have not changed.
- Avoid copying helper bodies when emitting GLSL function prototypes.
- Index helpers once for GLSL batches of compute functions, including kernels imported from CUDA. Keep declaration order and independent copies for each emitted shader.
- Collect GLSL ray query, acceleration structure and position fetch requirements together for each selected stage.
- OpenGL: index the shared helpers of a module once when generating multiple compute shaders, retaining each kernel's overloads and declarations in source order.
- GLSL generation avoids building lexical maps for unused scalar address views and skips storage pointer mutation analysis when a function cannot move a buffer offset.
- GLSL translation with multiple workers shares the word-backed retry of kernels that reinterpret pointers, without regenerating the successful entries or repeating the original refusal.
- Reduce translation time for SPIR-V and WGSL by checking only populated declaration types and detecting half-buffer bit reads in the same walk.
- DirectX translation skips helper buffer analysis for shaders with only entry bindings and stores fewer intermediate records when checking calls to buffer helpers.
- DirectX generation checks mapped scalar names and vector widths directly and avoids redundant integer operand queries in mixed arithmetic.
- DirectX batches of compute kernels now share a helper index so each entry copies only its reachable functions before HLSL generation.
- The HLSL generator skips qualifier and vector pattern matching for ordinary type names when checking for bfloat16 operands.
- HLSL and Slang output no longer transposes a matrix twice where it reads a matrix that it made of columns.
- Use the same compact binary32 halving operation for explicitly profiled scalar HLSL, CUDA and HIP products by `0.5` or `-0.5`. Native multiplication and vector products are unchanged.
- DirectX translation skips the call graph for unused stage inputs and fragment builtins and follows only affected callers when forwarding those values.
- HLSL generation resolves an array element type once when checking whether a parameter is a resource. This reduces repeated type lookups in kernels with many parameters.
- HLSL reuses GLSL limits from analysis and skips sampler inference when the program has no sampling, gather or texture LOD queries. HLSL and Slang skip image argument tracing when no storage image parameter can receive a global image.
- Avoid sparse texture requirements for HLSL Load and SampleLevel calls whose status output is an unread local.
- Reuse module declarations while checking host workgroup sizes across many Metal kernels, keeping each entry's local declarations and dependency diagnostics separate.
- Resource validation avoids copying ordinary containers and skips image access propagation when no helper uses an image parameter.
- Translating shaders with many kernels now avoids rebuilding tables of names for each pointer specialization, pure helper function and compute stage without local helpers.
- Report unsupported compute stages in CUDA and HIP files before expanding their kernels for WebGL 2.
- Binary64 sine, cosine and tangent now use integer arithmetic to find the starting digit of 2/π for large inputs, avoiding a double-precision division.
- Avoid rewriting a kernel library when local pointers start at null but need no special handling. Find the helpers for each pointer and array shape without searching the whole library for every function.
- A Metal file with hundreds of kernels translates in a time that grows with their number, not with its square. 800 small kernels to OpenGL take 69 seconds instead of 184, and WGSL output finishes at all. Each kernel's OpenGL file declares only the structures it uses.
- Reuse the scan for local Metal `using` and `typedef` declarations when specializing templates, while resolving each declaration in its own scope.
- Avoid repeated namespace and owner scans for unrelated templates in large Metal projects.
- Resolve Metal type aliases and overloaded calls faster by reusing the spelling of pointer and reference declarations and looking through imported namespaces only when needed.
- Metal preprocessing skips unrelated declarations when rewriting calls inside arguments.
- Metal files with many kernels that pass arrays by reference to templates, such as PyTorch's `Sort.metal`, are read faster. Each call looked for the array's declaration from the start of the file.
- Avoid scanning and copying the whole Metal source for every class template whose arguments can be deduced.
- The Metal importer skips closed local scopes when resolving integral constants, and avoids restarting name lookup for literal initializers or absent names.
- Metal imports count uses of generated scalar conversion helpers together when removing unused overloads from the shader.
- Metal now translates CUDA nearest-neighbor sampling kernels that multiply unsigned 64-bit coordinates by double scale factors. The generated integer code preserves both rounding steps before truncation.
- The Metal importer resolves the buffer type of a declaration once when writing its type, array dimensions and address-space qualifiers.
- Metal files with many kernels translate faster: a variable `auto size = short2(...)` is no longer looked up among the functions of the program, and the types of local variables are only read in functions with a type to deduce. MLX's attention kernels take a quarter less time.
- Metal preprocessing reuses delimiter search patterns across template declarations and nested expressions.
- Metal can store a correctly rounded binary64 sum or difference of two named CUDA or HIP scalar values without narrowing either to float.
- Metal can now pad CUDA and HIP double buffers with an explicit cast of zero, including negative floating-point zero. This enables Candle's one- and two-dimensional im2col kernels.
- CUDA and HIP kernels that compare binary64 buffers can now target Metal. Ordered comparisons, equality and inequality preserve signed zero, subnormal and NaN behavior without narrowing to float.
- CUDA and HIP kernels that copy or select doubles on Metal preserve all eight bytes.
- Metal can now select the minimum and maximum of CUDA and HIP double-precision buffer values with fmin and fmax while preserving signed zeros and subnormals (#5921).
- Metal converts individual CUDA and HIP buffer loads between integers and double precision with integer operations. Widening preserves all integer bits through 32 bits and rounds 64-bit inputs to nearest with ties to even, while the reverse conversion truncates toward zero.
- CUDA and HIP kernels can now compare double-precision buffer elements in Metal after copying them into local variables. Adjacent values stay distinct, signed zeros compare equal and NaNs remain unordered.
- Metal supports CUDA and HIP pooling loops that accumulate binary64 minima or maxima from a buffer. The first sample and subsequent comparisons keep their original precision (#5921).
- Reduce large binary64 angles in Metal shaders with exact integer products. Sine and cosine share one copy of the range reduction and its digit tables.
- Reuse the private program copy made for Metal entry argument tables when renaming local declarations that shadow storage.
- CUDA and HIP kernels targeting Metal can convert `float` and `double` buffers on load and store, including strided copies, with narrowing rounded to nearest and ties to even. Unsupported double arithmetic still produces a diagnostic.
- Metal now preserves the intermediate float rounding in CUDA kernels that convert between E4M3 and double precision. CUDA and HIP kernels can also explicitly cast a double buffer load to float before passing it to a helper.
- Metal output explains how to provide a fragment shading rate from the host for shaders that read `gl_ShadingRateEXT`, `SV_ShadingRate` or SPIR-V `ShadingRateKHR`. An explicit location or user key cannot turn this input into an interpolated varying (#5745).
- Metal reduces large binary64 angles for sine, cosine and tangent with four grouped reads of 2/π, selecting the correct 24-bit digits at each alignment. Software binary64 Bessel functions share one phase reduction between sine and cosine.
- Metal translates direct CUDA and HIP buffer assignments between half and double precision, as well as CUDA bfloat16 conversions in both directions. These conversions round once, including at subnormal boundaries.
- Metal files with many template kernels are read faster. The names in a preprocessed text are now found once instead of once for every question about it, which takes 30 % off writing out the templates of PyTorch's attention kernels.
- Metal output finds program identifiers and image stores that need texture fences in one traversal.
- Metal constant initializers now look up only the local types named by `decltype`, avoiding repeated copies of all visible declarations in large kernels.
- Large Metal files with many type aliases and kernels translate faster. Writing out the aliases of PyTorch's `UnaryKernel.metal` took 84 seconds and now takes 2, because each name looks only at the aliases of the blocks around it.
- HLSL output of a file whose structures hold pointers for several kernels is written once. It was generated twice, the first time only to be refused.
- Whether a kernel's results depend on the workgroup size is found once for each function that the kernels of a file share. A parameter such as `[[threads_per_threadgroup]]` that a kernel does not read no longer counts because another function has a variable of the same name.
- Metal imports spend less time collecting repeated parameter declarations and checking which member calls changed a parameter's use in large kernel libraries.
- GLSL and HLSL generation for batches of Metal kernels can reuse the early translation passes when a private pointer needs a second layout.
- Metal generation checks member and parameter names in one traversal when the intervening renames leave the program unchanged.
- Share Metal declaration analysis across independent functions with generic lambdas. Generated helpers keep distinct names when several functions use the same local lambda name.
- Skip ordinary calls when finding Metal declarations captured by a lambda. The scope scan now recognizes control statements from the preceding keyword without copying and searching the entire function prefix at each parenthesis.
- Writing Metal record views from other source languages now checks their layout without loading the Metal source parser.
- Metal lambda deduction shares declaration analysis across callers in an unchanged source file. Overload resolution avoids searching the entire file for function aliases named by fundamental types and looks up only the requested receiver.
- Metal import skips library overload ranking when no source declaration can accept the arguments.
- Metal: resolve local type aliases only when a type mentions them and count primary template definitions once per source, reducing repeated scans in shaders with many specializations.
- The Metal reader keeps the text without its comments and literals for each source instead of making it again for each question, which saves a tenth of the time that large libraries spend on their templates.
- Metal expression typing recognizes plain type strings directly and checks complete matrix shapes without reparsing dimensions on each use.
- The Metal importer indexes owner namespaces and lowered member names so that repeated calls in large kernel libraries reuse the same lookups.
- Metal output of a Metal mesh function keeps its `set_index` calls as they are, without a barrier or shared memory.
- Scan the types and scopes of Metal method receivers faster in large generated shaders, including MLX's fused matrix kernels.
- Metal output now collects structure references while reserving names, saving a pass over large shader libraries that use names from the Metal standard library.
- Metal output computes 8- and 16-bit integers in Metal's own types (`char`, `uchar`, `short`, `ushort` and their vectors) instead of 32-bit variables that are converted after each operation, and passes narrow structure members to reference parameters directly.
- Metal output declares compute inputs, function constants and vertex numbers with 16-bit types where the program does, converts texture offsets, coordinates and levels to 32 bits, and gives 8-bit colour outputs 16-bit components.
- Metal programs with many functions translate faster, because the free operators are no longer searched for each comparison.
- Evaluate Metal partial struct specializations once per use when resolving concrete types and qualified aliases.
- Check uses of generated Metal struct names in one pass instead of copying and searching the source for each definition.
- Spend less time validating Metal pointer views by visiting syntax fields directly, keeping the same checks for read-only and writable memory.
- The Metal generator reuses a private pointer-resolution copy for argument tables and local renaming when a single render still owns the entire program.
- Programs with a pointer variable into a buffer of three-component vectors (HLSL output), or to one of several buffers (HLSL and GLSL output), are no longer translated twice. PyTorch's reductions to HLSL take a fifth less time.
- Metal identifier and resource scans share one traversal and skip pushing scalar fields onto the work stack.
- Metal output reuses a single structural walk of the rewritten shader to identify memory contracts, atomic fences, debug logging, cooperative matrices and source notices.
- Metal project translation now scans for qualified member types once across all instantiated structures, avoiding repeated passes over large kernel files.
- Metal reachability analysis now builds the integral constant table for deduced local types only when resolving a conditional type alias.
- The Metal reader finds the functions that a text's entry points reach once for each text. Several steps in a row asked for them, which took about a tenth of the time of MLX's largest kernel files.
- Metal translation scans for reachable functions and structure names faster in large kernel libraries.
- Skip unrelated template declarations when checking whether Metal's unqualified `remove_cv_t` alias is visible.
- Metal template deduction now shares a snapshot of known function return types across call sites, avoiding repeated sorting and storage of the full table for each generated kernel.
- Metal skips local declaration scans when a rewritten call still uses every parameter.
- Metal scalar conversion lookup now reuses the operator name index across calls and checks overloads in declaration order.
- Metal now translates selected CUDA and HIP kernels that call one scalar helper overload even when an unused overload needs double precision. This covers Candle's non-double minimum, maximum and max-pooling kernels.
- Metal generation now shares the search for program-scope threadgroup variables between kernels and their helpers.
- Metal class scope lookup skips closed declarations when finding enclosing structs and nested initializers.
- Metal template specialization skips local alias and constant scans when a pass has no remaining struct template references.
- Metal entry selection looks up structure names together in each distinct type spelling, including names in nested members and base classes.
- Metal translation reuses parsed template parameter lists and skips ordinary text when matching template brackets in large shader libraries.
- Metal template imports reuse function lookups across specializations of the same source and scan each block once when resolving constants in generated names.
- Metal translation spends less time finding the shared arrays each kernel needs in programs with many kernels and device functions.
- Metal generation reuses simple type names with fewer lookups while checking current declarations, including aliases and types referenced by other mappings.
- Metal output now finds unused local declarations together in one scan of each statement block.
- Metal input evaluates a structure's static constants once across calls to its accessors and skips evaluation for methods that cannot use them.
- Metal output skips texture validation for ordinary calls that name no resource operation and have no texture or image as their first argument.
- The portable MLX host now translates only the operation headers used by each fused DirectX kernel. The original tape and all pinned header hashes remain part of the cache checks.
- Pointer lowering rewrites accesses to multiple buffers in a single function walk, reducing translation time for kernels that move many buffers.
- Libraries with many kernels spend less time looking up entry stages during interface lowering and reading individual stage blocks during syntax tree rewrites.
- Skip missing declaration types and unnecessary vector name checks when widening narrow integers for SPIR-V and WGSL.
- OpenGL and DirectX prepare native buffer uploads by byte range. Large buffers no longer need a separate ownership entry for every byte.
- CrossTL avoids repeated work when translating nested bit casts, `clamp`, `select`, conditionals, conversions, member accesses, matrix products, methods and template calls. This helps deeply nested integer expressions in Metal generated by Naga.
- Resolve nested CUDA and HIP operand types once per query while preserving record overloads and pointer arithmetic.
- GLSL and HLSL translation skips an extra pass for CUDA and HIP modules where every kernel reads records from an untyped buffer, including kernels that apply a byte offset before the record cast (#5922).
- OpenCL C emission now collects referenced buffers once per helper call edge, reducing the cost of deep call chains while keeping kernel argument order unchanged.
- Calls that pass overlapping parts of an object now share one scan of the program’s names across specialized helpers.
- Scan each unchanged function body once to find calls used as assignment targets, references or addresses during pointer lowering.
- Speed up pointer checks in libraries with many shader entry points by looking up each function by identity.
- Pointer lowering now resolves each initializer once when checking for null and finding the buffer it points into.
- Translation skips searches for Metal runtime objects and predefined numeric constants when the program contains none of their names.
- Speed up local pointer casts in large kernels by sharing use checks and restoring only the edits that need a retry.
- Project translation scans the original shader once for specialization statements, reducing lookup time when an included file supplies the constants.
- Skip call scans for shaders without a unique resource getter and remove unused getters in one cleanup pass.
- Repeated shader rewrites now bound the number of cached field layouts, so programs with distinct extension fields can release older names.
- Project scans spend less time searching host files for runtime API calls and build references, especially when few lines contain a match.
- Avoid repeatedly generating nested Rust method receivers when no implementation in the source can match the method name.
- Rust shaders can keep calls to helpers that read a small array through a bounded bit mask. This avoids a bounds check that forced rust-gpu to inline every call and could exhaust the compiler on nested Metal methods.
- Reuse each expression's child positions when rewriting comparisons, selections, vector logic, swizzles and structure copies.
- `crosstl.translate(..., entry_point=...)` translates a kernel of a CUDA, HIP or OpenCL file without the other kernels of the file. A kernel is no longer refused because of another one, and large files take less time.
- Translating some kernels of a large Metal file reads only these kernels: eight of candle's 144 matrix-vector kernels take 5 seconds to GLSL and 6 to HLSL, instead of 30 and 35. This includes kernels that a macro writes, so one of candle's 90 reductions takes 6 seconds instead of several minutes.
- Translation reuses the call graph for stage helpers and the module's buffer declarations across kernels. It skips caller scans when no helper needs a null check.
- Check pointer-to-integer casts in large shader libraries without copying all global buffer and value names into every function.
- Large Metal files translate faster to every target: a header's functions that call no constrained template no longer take part in reading the types of a program. PyTorch's `GroupNorm.metal` to HLSL takes a fifth less time.
- HLSL, SPIR-V, WGSL and Slang output declares a threadgroup array that several kernels of a file declare alike only once, and the helpers that take it are written once instead of once for each kernel. The HLSL of PyTorch's `GroupNorm.metal` is a third smaller.
- A helper that reinterprets pointers but is called by no kernel no longer changes how the kernels of its file are translated.
- Programs that pass the address of a number or an atomic in threadgroup memory to a function, `count(&total)`, are translated once instead of twice for HLSL, GLSL and SPIR-V. PyTorch's `Sort.metal` takes about half the time for HLSL.
- Translation skips whole-program scans for absent text literals, launch-sized shared memory, static locals, match values and Metal math functions.
- Shader translation skips scans for render target sample queries, switch scopes, cooperative vectors and descriptor heaps when the program contains none of the corresponding names or nodes.
- Reduce repeated analysis of scalar kernels when lowering discarded values, aggregate comparisons and built-in calls.
- Skip the whole-program name scan for shaders without vertex or fragment interface variables, including large Metal compute libraries.
- SPIR-V input now recognizes complete runs of scalar array copies into local storage, reducing translation work and generated shader size.
- SPIR-V output reuses the Boolean result of paired negations, including the specialization flags used by nullable CUDA and HIP buffers.
- SPIR-V generation reuses the program scan for fragment interlock calls and shares repeated scans of the original function list during storage buffer analysis.
- Skip a scan of the entire program when SPIR-V output has no generic structures to specialize.
- Emit one SPIR-V zero initializer for fixed 32-bit and 64-bit integer lookup tables instead of spelling out every zero element. Specialized elements retain their operands.
- SPIR-V resource and stage analysis now shares a bounded walk of each program and its functions while collecting metadata.
- Skip the resource-aggregate walk for graphics shaders and compute libraries without a single selected kernel. SPIR-V emission now avoids building a dependency graph when a function has no precise values to track.
- SPIR-V generation skips vector, matrix and texture parsing for known scalar type names, preserving each alias and its width.
- SPIR-V output calls functions whose reference parameters are only read, such as Metal methods, instead of writing them into each caller. MaterialX's `UsdPreviewSurface` shader went from 450,000 to 32,000 lines and translates four times as fast.
- Avoid walking SPIR-V shader bodies again for per-vertex blocks and geometry streams when the declarations and reads are absent.
- Reuse each expression's children when checking call argument order and repeated subscripts. The two checks still visit calls without arguments and read every occurrence of a shared expression.
- Avoid scanning unrelated shader bodies for storage block lengths, shadowed buffer declarations and parent expressions when lowering storage buffers.
- Shaders without hidden structured buffer counters spend less time checking for them before code generation.
- DirectX and OpenGL now translate early returns and loop bounds derived from a buffer element shared by a subgroup when the project’s `immutable_storage` contract covers that buffer (#2207).
- Avoid a second walk of CUDA and HIP template bodies when converting a value parameter in a declaration, array index, case or return.
- Importing the translator and selecting a target now load fewer modules. CrossTL defers unused code generators and frontend packages while keeping capability checks and plugin discovery available.
- Skip unused name searches and constant copies when importing CUDA and HIP programs with brace initializers.
- Metal, CUDA and other inputs: HLSL and OpenGL output updates members of a union in place (`word.halves[i] += x`) without translating the program a second time. PyTorch headers that emulate atomic additions of `half` made it do so.
- Skip rewriting kernel bodies when a header declares structures with pointers that no function uses.
- CUDA and HIP: a union that no kernel uses no longer refuses the program.
- Translation of CUDA kernels with warp operations skips parts of loops that cannot contain a jump when checking which threads reach a barrier.
- Keep structural walks linear when a CrossGL syntax node has many child fields and aliases.
- Kernels that store `float` or 32-bit integers in a `device char*` buffer, as llama.cpp's and candle's do, are translated once to HLSL and GLSL. The first form was thrown away after most of the work.
- SPIR-V generation checks fixed and specialized array sizes in the same program traversal. Programs that need new size constants also reserve all existing names in a single pass over the copy.
- Reuse workgroup barrier analysis for early returns when no branch changed, and rescan after moving a barrier.
- Avoid scanning all function bodies for names when workgroup declarations stay in their original scope. Collect declarations and free identifiers together when a workgroup variable needs a unique name.
- DirectX and OpenGL translation avoid building rewrite locations for every node when a shader has no shared memory views. OpenGL still packs oversized shared tiles.

### Fixed

- A Metal function that reads the last bits of a buffer's address and also reads the buffer as another type, as PyTorch's `atomic_add_helper` does, now translates to valid HLSL. Some forms left `uint64_t(data)` of a buffer in the output.
- Preserve device buffer identities and offsets when updating a single-word record through a floating-point atomic view in DirectX and OpenGL, including complex MLX scatter sums.
- A CrossGL call that names a type alias as its type argument, `keep(Real, 2.0)` with `typedef float Real;`, calls the overload with the other arguments. The alias became a value, which no target compiles.
- CUDA and HIP now fold size, alignment and offset queries for plain records with anonymous unions when no overlapping object needs to be emitted.
- GLSL and HLSL output preserve a Metal kernel argument’s binding name when it matches a function in the same file. The function gets a distinct name, including when no kernel calls it.
- A global constant can be computed from `.length()` of a constant array in every target.
- Metal function templates that take an array by reference and deduce its length, such as `template <typename T, int N> T total(thread const T (&x)[N])`, are translated for every target. They were refused before unless the output was Metal.
- HLSL output passes an array to a function's pointer parameter also where an array of another type or length in an outer block has the same name.
- Metal functions can assign a whole array through a reference and name an array with `using Key = array<uint, 4>`. Template deduction recognizes array sizes, element types and matrix dimensions.
- HLSL output of a function that takes a reference to a table of constants or to an array in a constant buffer compiles. It declared the parameter as a `StructuredBuffer`.
- A CrossGL or Metal assignment or prefix increment that is itself written, referenced or passed by reference, such as `(x += 2) *= 3`, `grow(x = 4)` and `++++x`, changes the object once for each step and writes to the object itself.
- Slang output keeps the effect of an index: `a[1 + i++]` was written `a[1 + ++i]` and read the next element.
- SPIR-V output evaluates the subscripts of one access from left to right: `a[n++][n]` used `n` before its step.
- GLSL, CUDA, HIP and OpenCL input keep the parentheses of an assignment whose member or element is read: `(v = w).x` was imported as `v = w.x`, which stores another value in `v`. OpenCL selections such as `(v = w).s2` and `(v = w).lo` are now written with letters too (#6339, #6429).
- Structural syntax tree walks release temporary field names when a program is discarded. Repeated translations with custom node fields no longer grow a global table of field layouts (#5922).
- The binary32 `atan2pi` helper preserves direction when a coordinate or the angle is subnormal, including devices that flush tiny arithmetic to zero.
- Helpers with a parameter such as `device atomic_uint&` or `threadgroup atomic_uint&` change the number itself in HLSL, OpenGL and SPIR-V output. HLSL and SPIR-V refused them, and OpenGL changed a copy.
- The value that an atomic reads converts to the type of its place, as in Metal: a `float`, a vector, a `bool`, a 64-bit integer, a condition or an operand of `!`, `&&` and `||`. HLSL and Slang output refused many of these, and OpenGL output of `float3 seen = atomic_load_explicit(&count, order)` did not compile.
- Atomic operations through a pointer that points into one of several buffers, `atomic_load_explicit(&slot[i], ...)` with `slot = done ? inclusive : aggregates` as in PyTorch's `ScanKernel.metal`, are written for HLSL, GLSL, SPIR-V, WGSL, Slang and Rust. They were refused.
- A signed minimum, maximum or compare-exchange on an unsigned buffer (`(device atomic_int*)words`) is written there too.
- Atomic operations on one component of an integer vector, such as `atomicAdd(b.v.x, 1u)` or `InterlockedAdd(b[i].v[k], 1u)`, are translated in GLSL storage blocks for HLSL, Slang, Metal and WGSL, in structured buffers for WGSL, and in group memory for GLSL and Slang. Metal output no longer takes the address of a component chosen by an index.
- A `switch` in a branch that only some warps take may now hold a warp exchange or a barrier if every thread takes the same case. A `break` in a `switch` no longer counts as leaving the loop around it.
- CUDA and HIP `lgamma(1.0)` now returns positive zero in double precision.
- CUDA and HIP `y1` keep finite results for subnormal double arguments whose reciprocal overflows.
- A whole array of a GLSL buffer block can be an `out` or `inout` argument, the target of a function's array result, a function's result or a branch of `?:` in HLSL and Metal output. HLSL output was invalid and Metal output refused it.
- Storing one component of a `bvec2` in a GLSL buffer block no longer gives invalid HLSL, Slang and Metal.
- Constants that a Metal module computes from booleans and numbers (`constant bool BLENDS = MODE != OTHER || MODE;`, `1 + BLENDS`) are converted in WGSL, SPIR-V and Slang output, also those of function constants.
- CrossTL diagnoses CUDA, HIP and Metal kernels that convert an entire buffer or array address to an integer for targets that cannot represent it. Low-bit alignment checks such as `(size_t)p & 15` work in kernels and helpers, including when a nested block shadows the buffer name.
- `old = buffer[i].count++`, `x = (buffer[i].n = 7)` and other changes of a buffer inside an expression are translated for buffers that a target stores as words or bytes, also in conditions of loops. When a function in the same expression reads or changes the value, HLSL, Slang, Metal and WGSL output keeps the source's order; WGSL does so for every global variable.
- Global initializers can read built-in inputs such as `gl_FrontFacing` in Metal, Slang and Rust output and in multistage programs. Fragment stages that read `gl_FragCoord` and receive a vertex stage’s `gl_Position` produce valid WGSL and Metal.
- GLSL's `uaddCarry`, `usubBorrow`, `umulExtended`, `imulExtended`, `modf` and `frexp` can write their second result into a block member in HLSL, Slang and Metal output, which was invalid before.
- HLSL output of `b.count--` and `b.count -= x` on an 8-bit member of a GLSL storage block is valid.
- CUDA and HIP sources read more of C++: `typename Traits<T>::type(x)`, templates that name a type or a value of their parameter (`T::value_type`, `T::N`), functions that return a reference to the object a condition chooses, references to the result of chained calls, and `constexpr` functions in constants and tables. A lambda keeps the copy it captured when another lambda changes the variable later.
- The CUDA importer reads `f(*p);` as a call. It was taken for the declaration of a pointer `p`, so the program was refused, and `f<int>(*p);` lost the call without a warning.
- A call that writes an element of a GLSL storage block through an `inout` parameter is translated inside expressions and conditions in HLSL, Slang, Metal and WGSL, for example `x = grow(b.count) + 1`. Slang output of such a call with one component of a vector is valid.
- Constants of a function serve as `switch` labels and array lengths in every target. SPIR-V output also takes the constants of a Metal file as labels, Slang output takes labels computed from constants of a function, and Rust output converts a label of another integer type.
- HLSL constant buffers whose member lies behind the last column of a matrix translate to SPIR-V when the matrix is in a structure or an array of matrices, WGSL output copies arrays of numbers out of a constant buffer, and `row_major float1x4` no longer gives invalid HLSL.
- CrossGL now reports mismatched vector widths in component-wise math calls before code generation, including a vector exponent that HLSL could silently truncate in `ldexp`.
- CrossGL checks and translation now report invalid argument counts and incompatible shapes in `determinant`, `inverse`, `transpose`, `matrixCompMult` and `outerProduct` before generating target code.
- CrossGL now rejects mismatched vector widths in arithmetic and compound assignments before a backend can silently drop components. Scalars still broadcast to vectors.
- A threadgroup pointer that chooses between an array and the address of a single vector, structure or 16-bit number, `c ? &best : list`, is translated for every target without pointers.
- Metal textures, samplers and images kept in local variables or arrays, chosen with `?:`, returned by a function or assigned again (`texture2d<float> t = near ? a : b;`) translate to HLSL, SPIR-V, GLSL, WGSL and Slang, where they were refused or written as code that no compiler accepts. In a fragment shader both textures are sampled when the choice can differ between pixels, so the mip level stays the right one.
- Slang output accepts a conditional between depth comparisons where a vector is expected.
- Keep bindings of struct patterns, stage entries and empty call arguments independent when rewriting a copy of a shader.
- Vulkan output compares and subtracts pointers in loops such as `for (p = &a[0]; p != &a[0] + 4; ++p)`, and in functions that take a first and a last pointer into a local or shared array, from Metal, CUDA and OpenCL. It took the values they point at, so such a loop ended at once or never.
- HLSL, Slang and CrossGL distinguish comparisons like `f(a < b, c > (d))` from template arguments. The parser recognizes `a` as a variable, parameter or member in this context.
- A structure member called `length` gets another name in OpenGL output, because GLSL compilers read `p.length` as the method of an array.
- `a < b && c > (d)` in GLSL, HLSL and Slang was read as a call of a template `a`. It is a pair of comparisons again, so the names in it are resolved and `a < b ? c > (d) : e` parses.
- `total += next()`, where `next()` changes `total`, keeps that change in WGSL and SPIR-V output, as CrossGL, GLSL, HLSL and C++ define it. From WGSL, where the old value of `total` counts, other targets now compute the same result.
- Compute shaders whose thread group forms quads keep their derivatives and implicit samples. `t.Sample(s, uv)` in a Shader Model 6.6 kernel read mip level 0 in every target, and `ddx` was refused in HLSL. Metal, WGSL and Rust output exchanges the values of a quad, because these languages have derivatives only in fragment functions.
- Compute stages and their helpers now read named invocation and workgroup inputs from the dispatch in HLSL, Slang, WGSL, Metal, CUDA and HIP output.
- OpenGL output of a vertex or fragment shader with `const float3 n = normalize(normal);` compiles. GLSL before 4.20 accepts `const` on constant expressions only, so the output leaves it out there, also in loops over an array.
- SPIR-V output computes a module constant that SPIR-V has no constant instruction for where a function reads it, such as `inverse(M)` or a product of floating-point specialization constants. It was refused.
- CUDA and HIP select the const member overload through a conditional pointer, a reference to a pointer, or a pointer into a constexpr array. Pointers to mutable elements still select the writable overload.
- Metal, CUDA and HIP assignments through a conditional such as `(c ? a : b).x += 1` update the selected variable in HLSL, GLSL, WGSL, Slang, SPIR-V, OpenCL C, Rust and Mojo output. References, function arguments and method calls can also use that variable.
- Metal output keeps the parentheses of such a target: `c ? p : q = 4` assigned to `q` alone.
- A Metal lambda that writes to a captured variable through a reference or a conditional changes the variable, not a copy.
- HLSL output reads a member or an element of a chosen structure or array in both branches, where it was refused.
- CUDA and HIP programs whose structures have two versions of a member function, `T& at(int)` and `T at(int) const`, call the second one for constant objects, also through a `const` reference or pointer. They called the first one for every object.
- CUDA and HIP lambdas now preserve a captured pointer when a helper advances it through a reference to a pointer to constant data.
- HLSL output translates functions that take an array in constant memory by reference and are called with both a table of the program and a buffer. A `float3` table and a `float3` buffer have different layouts, so the function is written once for each.
- HLSL output no longer reads a local array of `float3` as if it were the buffer of the same name, which gave invalid code.
- WGSL output writes the values of arrays whose length is a named constant, such as `int c[COUNT] = {9}`.
- Rust output no longer refuses a program because a local variable has the name of a buffer that the kernel does not use.
- Module-scope constants that a function of the program computes, such as `const vec2 AXIS = turned(1.0, 2.0);`, translate from CrossGL, Rust, CUDA, HLSL, Slang and Metal to every target. Vectors, matrices and structures gave invalid code or were refused, and SPIR-V output took the arguments of a function that returns a matrix for the elements of the matrix.
- Constants made by `inverse`, `determinant`, `bitCount`, `packUnorm4x8`, `reflect` and other functions that glslang, DXC, slangc or naga refuse in constant expressions translate too.
- CUDA and HIP recognize the same cooperative tile width across decimal, hexadecimal, binary and octal integer literals and C++ suffixes.
- Metal, CUDA and HIP output copy an array out of a function's result, `a = f(x).cells`, and through an index with effects, `rows[i++].cells = a`. OpenCL C output evaluated such an index once for each element.
- Metal output accepts a texture bias or level read through a pointer, `bias(*(p + 2))`.
- Declare a vertex or fragment output structure in GLSL output when the entry point copies it, as in `V q = o; return q;`, or fills one inside a block. HLSL input indexes a matrix of an `out` structure by row, as it does any other matrix.
- The corpus checker counts an HLSL entry once when its shader attributes and function name identify the same entry.
- GLSL and GLSL ES array coverage now preserves negative zero when the selected element scales a negative input by zero. The native reference can check the translated kernel even on devices that fold the product to positive zero.
- Keep the vertex output of a standalone CrossGL shader or saved Metal shader free of extra clip distance varyings. Separate HLSL and GLSL stages retain their link through saved CrossGL.
- GLSL ES tessellation coverage now links the requested stage of a multi-stage program and rejects missing or invalid entry points before the Vulkan comparison.
- GLSL ES probes that declare a Vulkan target now use the same runtime selection and idle checks across compute and graphics stages.
- HLSL and Slang coverage now checks memory fences before a shader stores its result. A translation that drops a required fence could previously pass by writing the same zero.
- Check the contents of every storage image after read-write and image array probes on Vulkan and OpenGL, including untouched texels.
- HLSL, Slang and WGSL array probes now preserve the input sign when a product is zero. This lets the native programs verify their OpenCL C translations on devices that fold the product to positive zero.
- Check WebGL 2 discard against two backgrounds so writing the clear color cannot pass as a discarded fragment.
- Merged coverage reports now retain a missing memory barrier detected on one device alongside a passing comparison on another. A translation withheld before dispatch earns no execution credit.
- CrossGL checks the number of arguments to declared functions and common math built-ins before generating code. The diagnostic lists the counts accepted by overloads and trailing defaults.
- CrossGL now reports the first unused argument of a vector constructor before generating target code.
- CrossGL reports mismatched vector widths in geometric built-ins before code generation, including dot products that HLSL could silently truncate. It also diagnoses a vector used as the refraction ratio.
- CrossGL checking and translation reject mismatched matrix arguments to user functions, including mismatches that only appear when combining overloaded parameters.
- CrossGL now reports incompatible matrix operands and compound assignments before generating target code. The diagnostic includes both operand types and the operator.
- The dot product of integer vectors in CrossGL is computed in integers in every output, with 32 bits for vectors of 8- and 16-bit integers as in OpenCL C. GLSL's `dot` of integer vectors is computed in `float` in OpenGL output too, so large products no longer overflow.
- CrossGL sources can use `#if` blocks, macros with parameters and macros built from other macros without any host define. Before, both branches of an `#if` were kept, and SPIR-V output used the first one.
- Slang output gives a helper's `buffer T* name` parameter the structured buffer it receives. It was a device pointer, which slangc refuses for a bound buffer.
- Slang output renames an entry point that shares its name with a function of Slang's core module, such as `step`, which `slangc -entry` cannot find, to `step_entry`.
- WGSL output stores the `bool` values of loose uniforms, and of the structures in them, as `u32`, which WGSL can share with the host.
- Slang output renames variables, functions, members and types that are named like a Slang keyword, such as `new` or `defer`.
- Recognize short CrossGL type names for 8-bit and 16-bit union arrays across HLSL, GLSL, SPIR-V, WGSL and Slang. Preserve invalid member layouts for the existing target diagnostics.
- CrossGL checks now reject out-of-range and mixed vector selectors, swizzles longer than four components, and repeated components in a write before generating target code.
- CUDA structures with an anonymous union of array views retain shared storage for indexed and pointer writes. The importer redirects accesses through a named union and applies the target’s layout checks.
- Keep the CUDA SDK type visible to `sizeof` before and after a nested block reuses the name `nv_bfloat16` or `nv_bfloat162` for a local variable or type.
- Measure CUDA's `nv_bfloat16` and `nv_bfloat162` aliases correctly in `sizeof` and `alignof`, including template instances that use the sizes to place shared tiles.
- The CUDA importer reads a namespace whose name is in capitals, such as `namespace NS { ... }`. It took the name for a macro and skipped the whole block, so kernels in it were missing, and `NS::K` could become another `K`.
- Keep the lower tail of CUDA and HIP `normcdff` accurate on targets that can split a fused multiply-add into two rounded operations.
- CUDA and HIP now translate `if constexpr` in member functions of class templates and constants with the same name in separate blocks. HIP also handles `static_assert` with `constexpr` functions.
- CUDA and HIP kernels can call a function template instance selected by a local constexpr function pointer, including one initialized from a static class template member.
- CUDA and HIP conditions that declare a variable, such as `if (int n = f())`, test that variable in `if`, `while`, `for` and `switch`. The variable remains visible to a `for` step, and a declaration in an `if` initializer ends with that statement.
- CUDA and HIP calls with an exact record-reference overload can translate even when an unused overload reinterprets its arguments.
- A CUDA or HIP call now takes a function rather than a template of the same name that fits no better, as C++ does. Such a call could run the template and give wrong values.
- CUDA and HIP keep an exact global fminf or fmaxf overload when the call uses an explicit :: qualifier.
- CUDA and HIP device functions now preserve writes through explicit and inferred pointers to array members of reference parameters. Such writes used to update a temporary copy and leave the caller's data unchanged.
- CUDA and HIP output knows the type of an assignment used as a value: `max(3, (x = y))` on integers calls the integer `max` instead of `fmaxf`, and `(x = 4) + w` is no longer refused. A swizzle assignment such as `(v.yx = e).x`, also in a `for` clause, is written as one expression that compiles, and a HIP call that copies an `inout` swizzle evaluates its index once (#6332).
- CUDA and HIP respect the scope of constants, type aliases and variables in branches and loops, so shadowed enumerators regain their original values in later array sizes. An `enum class` can refer to its earlier enumerators in initializers.
- CUDA and HIP output evaluate the target of a vector compound assignment once: `a[i++] += v` moved `i` twice (#6409).
- Keep globals used in CUDA and HIP default arguments distinct from same-named parameters and local variables at the call site.
- CUDA and HIP output know the type of a value read through a pointer: `max(*n, 3)` on integers used `fmaxf`, which rounds large values, and `*p + *q` and `p->yx` on vectors were written with operators and swizzles that neither language has. A swizzle that is written through a pointer gets the parentheses it needs, and `(*p++).yx = v` moves the pointer once (#6366).
- CUDA and HIP sources may declare a variable right after its `enum` (`enum Mode { Off, On } mode = On;`) and name the type `enum Mode` anywhere. CUDA lost such variables, and HIP refused both.
- Enum constants in CUDA output are named after their enum, `Mode_Low` for `Mode::Low`, and HIP output no longer declares them a second time under their own names. Two enums with equal constants did not compile, and `Mode::Low` read a variable named `Low`.
- CUDA and HIP imports now resolve `__func__` and `__FUNCTION__` to the source function name in device diagnostics. This keeps the original name when CrossTL specializes a template or extracts a lambda (#5482).
- CUDA and HIP output write a method's changes back through a pointer declared with `auto` or `auto*` without emitting a cast that requires C++23.
- Local CUDA and HIP structures keep their methods, constructors, bases and member initializers. In `V v{}`, an initializer such as `int y = x + 1;` reads the member `x` even when the function declares another `x`.
- CUDA and HIP imports resolve members of C++17 nested namespace definitions such as `namespace a::b { ... }`, including when a global declaration has the same name as the member.
- CUDA and HIP output no longer hide a variable or function called `cgl_out_N` or `cgl_value` behind the locals of a call that copies its `out` and `inout` arguments. The call read the local instead (#6344).
- CUDA and HIP use C++ conversions and promotions for local `static_assert`, array sizes and `sizeof`, including narrow constants, signed and unsigned comparisons, conditional expressions and template parameters. Assertions reject reads of `volatile` variables, and HIP handles calls to parameterized `constexpr` functions without raising `AttributeError`.
- CUDA and HIP kernels can read static constants through objects of different template specializations that declare the same member names. The importer used to leave references to fields that the generated structures did not contain.
- CUDA and HIP evaluate vector and swizzle assignment targets such as `b[i++].yx = v` once, preserving the source evaluation order when the right side changes the index or old value. Floating `%=` and `precise` `*=` accept targets with side effects (#6333).
- CUDA and HIP programs with concrete kernels can now include unused static kernel templates whose function tables refer to unsupported device helpers. The importer still checks helpers reached by launched or explicitly instantiated kernels.
- CUDA and HIP update vector components, swizzles and indexed matrix columns in place for `++` and `--`. HLSL imports likewise update the original matrix for `m[1]++` and multi-element writes, with a diagnostic when a postfix operation must also return the old value.
- CUDA and HIP output copies a compute built-in parameter that the kernel writes to, such as `id.x += 1` for `uint3 id : SV_DispatchThreadID`, into a local variable. The output assigned to `(blockIdx.x * blockDim.x + threadIdx.x)`, which is not valid C++, and later reads ignored the write.
- `++*p` and `--*p` in CUDA sources are accepted, as they already were in HIP.
- CUDA loads into the words of a matrix fragment can translate after the load has been expanded into its caller. A leftover copy of the operation no longer blocks a compute entry point from using warp shuffles.
- Skip unreachable early diagnostics for supported CUDA and HIP kernel template shapes so an unused device string no longer prevents shader generation.
- CUDA and HIP structures with default member values now get them when a kernel declares them under a local type name (`typedef Tile<4> Local;`) and in arrays with several dimensions or a constant as their size.
- CUDA matrix instructions now reject an explicit block size that would leave a partial 32-thread warp. Kernels without a specified launch size still take their block size from the host.
- CUDA and HIP input can now inline overloaded device helpers that store a converted scalar into an array element. The exact element and value types select the overload, preserving stores through shared memory and buffer pointers.
- CUDA and HIP output keeps the parentheses around the pointer of a `->` access, so `(++s)->v` no longer increments the member.
- CUDA and HIP preserve the float conversions in fminf and fmaxf when their values come from qualified buffers or type aliases.
- Resolve static member reads and calls through block-local CUDA and HIP type aliases, including array bounds that depend on a template instance.
- Complete partial defaults for scalar array members of CUDA and HIP structures, including when a local variable hides the declared extent.
- CUDA and HIP function template calls now distinguish fixed dimensions, repeated parameters and default layout arguments of record types, including through local aliases.
- CUDA and HIP code that reads a local array of structures as an array of wider structures of the same elements, as in `((Wide*) tiles)[i]`, now translates.
- CUDA and HIP now convert aliased arguments to float before calling `roundf`, `floorf`, `ceilf` and `fabsf`, and honor exact user overloads of these functions in globally qualified calls.
- `decltype(Block::size)` in CUDA and HIP sources now has the type of the member instead of the initializer's, and `sizeof(Block::size)` is its size.
- Translate CUDA helpers that return fixed shared tiles through pointer arguments to desktop GLSL while preserving allocation identity across calls and lanes.
- Translate CUDA helpers that return fixed shared arrays through pointer output parameters to HLSL. Repeated calls share the same allocation within each workgroup.
- Keep writes through CUDA array parameters when an expanded type has spaces between its dimensions.
- CUDA and HIP convert aliased arguments to float before `sqrtf` and `__fsqrt_rn` and honor exact global `sqrtf` overloads, including those made visible through a using-declaration.
- CUDA and HIP kernel imports skip unused static methods defined inside records. A helper used only by one of those methods no longer makes an unrelated kernel fail to translate.
- CUDA and HIP imports now omit unused variants of identically named static methods after resolving calls to their records. An unsupported operation in another tile shape no longer prevents importing an otherwise valid kernel.
- CUDA and HIP now resolve a static member called through an object by its declared type. Calls through array elements and returned objects preserve index updates and other receiver effects before evaluating the arguments.
- Keep CUDA and HIP user functions named like CrossGL types distinct from numeric casts, including explicitly rounded calls and template arguments.
- CUDA and HIP templates that no kernel uses no longer stop a file from being translated.
- CUDA and HIP declarations with `decltype(expression)` now get the type of the expression. `decltype((short)1) x = n;` declared an `int`, and `decltype(a[0]) x = a[1];` a copy of the element instead of a reference to it, so writes to `x` were lost. `decltype` in aliases, casts, `sizeof`, template arguments and structure members translates too, and an expression whose type cannot be told is refused. Type traits such as `std::is_same<decltype((x)), short&>::value` see references, qualifiers and local type names, also outside of templates.
- A function that samples both shadow maps and colour textures translates to Metal and WGSL: the calls with a depth texture use a copy of it.
- Project compilation selects Shader Model 6.8 for HLSL vertex shaders and libraries with base vertex or base instance inputs. Their metadata now requires Direct3D 12.
- Keep binary16 payloads intact in DirectX output when a kernel copies values through compatible workgroup arrays in separate branches, including MLX sort and argsort kernels.
- DirectX output evaluates the index of a vector swizzle once for compound assignments, increments and decrements. When DXC compiled these updates to SPIR-V, an expression such as `w[k++].yx += v` could read one vector and write the next.
- DirectX project checks and host reflection now include every generated vertex and fragment entry when a shader has multiple entries of one stage. A helper that already uses the default entry name keeps its original role.
- DirectX shaders keep binary32 products in precise functions and functions with precise declarations separate from later additions on drivers that combine adjacent arithmetic instructions.
- Metal `precise::tan` now keeps its accuracy near odd multiples of π/2 in DirectX output. This corrects complex hyperbolic tangent gradients on WARP.
- Compile DirectX kernels that read software subgroup inputs without a collective. A workgroup size such as `@numthreads(48, 1, 1)` could be mistaken for an invalid input semantic, blocking MLX strided custom kernels.
- DirectX translation no longer intermittently mistakes an arithmetic update for a binary16 array copy after discarding a temporary conversion.
- `T()`, `float()` and `unsigned int(x)` in CUDA and HIP sources now give valid code in every backend. HLSL and GLSL output held constructors without arguments, which their compilers reject.
- HLSL, WGSL and GLSL output accept entry points that take or return a structure without members, such as `Inputs _in [[stage_in]]` with `struct Inputs {};` in Skia's Metal shaders. The output had a member without a semantic or location, or the shader was refused.
- HLSL input finds the vertex and pixel entry points of Unity (`#pragma vertex vert`) and Unreal Engine (`MainVS`, `MainPS`): a function that no other one calls, whose inputs and outputs all have semantics. Semantics on ray payloads and hit attributes are ignored, as DXC does.
- When several kernels share a parameter name, CrossTL now selects sine and cosine helpers from each kernel’s own scalar, vector or buffer element type. This fixes incorrect lane counts and spurious integer errors in CUDA and OpenCL C programs.
- Entry points whose names CrossGL reserves, such as `compute`, `buffer` or `sampler`, keep their names in the output, and `entry_point` finds them by the name in the source. The entry points of WGSL programs keep their names too.
- CrossGL enumerations can carry arrays, vectors, structures and other enumerations in HLSL, Metal and OpenGL output, and structure constructors with named members take array lists in HLSL.
- Binary64 erfc now returns positive zero at the first input whose exact result rounds to zero.
- GLSL ES output keeps user-defined functions distinct from the half bit casts and packing functions of GL_EXT_shader_explicit_arithmetic_types.
- HLSL and Mojo now accept biased depth comparisons and comparison gathers with a selected channel on the first translation in a fresh Python process.
- CrossGL uses the declared integer width for `sizeof` of a fixed-base enum, its values and arrays, including CUDA and HIP input. CUDA and HIP keep the unsigned 64-bit type of `sizeof` in arithmetic, comparisons and conditional expressions.
- Shaders that read `gl_ShadingRateEXT` or `SV_ShadingRate`, `gl_FragSizeEXT` or `gl_FragInvocationCountEXT` translate to Metal, WGSL and WebGL: those targets shade every pixel, so the values are those of a 1x1 rate.
- Fragment shaders that read `gl_BaryCoordEXT` and `gl_BaryCoordNoPerspEXT` translate to Metal and WGSL, which have one of the two inputs. The second is computed.
- Skip zero-trip helper loops when every direct caller passes a frozen zero count, so inactive FFT passes do not require larger private arrays.
- A SPIR-V module without an entry point declares the `Linkage` capability and exports its functions, as SPIR-V requires. Such modules were invalid.
- HLSL and Slang output no longer print Metal's `[[visible]]` and `[[stitchable]]` as semantics.
- OpenGL output translates functions that sample through a `constexpr` sampler in a program without an entry point, and its header says which functions need that sampler state.
- A CrossGL function named like a vector type of another language, such as `half2`, is called instead of the type's constructor.
- HLSL and Slang functions of whole matrices, such as `max(m, 0.0)`, `abs(m)`, `lerp`, `mad` and `isnan`, compile and give the right values in OpenGL, Metal, SPIR-V, WGSL and Slang output, and HLSL output no longer reads a transposed element of their results.
- Metal files that naga writes (wgpu, Firefox) translate: library functions and fragment functions with their namespace, such as `metal::select` and `metal::discard_fragment`, `threadgroup` arguments and buffers without an index, arrays of atomics given by reference, `{}` for a matrix, and `as_type<packed_char4>(word)`. OpenGL output read a `threadgroup` structure without an index from a uniform block.
- Metal structures that hold an atomic number and a vector, such as `{ atomic_uint n; float3 p; }`, are read at the right bytes in HLSL, OpenGL, SPIR-V and Slang output. Every member after the vector was 8 bytes off. `sizeof` and `alignof` of such structures are evaluated.
- OpenGL output accepts vectors of comparisons that are combined with `&`, `|` or `^` as the condition of `select`.
- WGSL output of a function that hands its own parameter to `atomicCompareExchangeWeak` compiles.
- HLSL output compiles when the result of an atomic function on a signed number in a structure is not used.
- Slang output stores the number of mip levels or samples of a texture in an unsigned variable. It was refused.
- Preserve the memory space and read-only access of an array reached through a local pointer to a structure, including packed CUDA and HIP buffers translated to Metal.
- Several generic functions of one name in CrossGL are told apart as in C++: a call reaches the one whose parameters fit its arguments best, then the most specialized one. A call with a `vec2` took `T foo(T)` although `vec<T, N> foo(vec<T, N>)` stood beside it, without a word in GLSL, Metal, WGSL, Slang and CUDA output; HLSL and SPIR-V output refused it.
- Generic functions with parameters such as `vec<T, N>` are translated for every target, also for 8- and 16-bit elements.
- A SPIR-V call that spells the type arguments of a generic function, such as `push<int>(stack, 5)`, keeps what the function writes to its `inout` and `out` parameters. The writes were lost.
- Generic functions can accept and return generic structures in HLSL, Metal, OpenGL, SPIR-V, WGSL and Slang. Numeric trait methods such as `a.mul(b)` and `T::one()` also lower inside these functions.
- In HLSL and CrossGL, a call such as `h<2>` or `h<N - 1>` reaches the specialization for its value, also when the value is a named constant or has another spelling. Before, it ran the general function, and recursive templates never finished translating.
- Rust and SPIR-V geometry shaders now declare the default invocation count of one, so Vulkan pipelines can use them without an explicit invocation layout. Rust rejects invalid explicit counts.
- GLSL's explicit 16-bit types keep GLSL's conversions in every target. `min`, `max` and `clamp` of a 16-bit and a 32-bit integer meet at the wider type, a vector such as `i16vec2(w) + 40000` is widened, and `7us` keeps its 16 bits as an operand. Comparisons of 16-bit operations are no longer refused.
- Keep GLSL subscript proofs local to the indexed buffer and release their function references after each rendering attempt, including refusals.
- Arrays and structures that a function or a constructor returns can be compared, chosen with `?:` and stored in a structure in every target. The call still runs once, in its place.
- Compound assignments to GLSL storage buffer elements such as `e.p[i++] += v` evaluate the index once. A nested assignment used as a value keeps its parentheses in `e.p[0] += (i = 4)` (#6558).
- GLSL output now preserves a local argument's value, `inout` copy-in or `out` array index when a later argument directly overwrites it on drivers that defer the earlier load.
- `imageCube` and `imageCubeArray` translate to HLSL, Metal, OpenCL, HIP and Mojo as arrays of layers, six for each cube, and `imageSize` still counts cubes. The layered cube surfaces of HIP number their faces the same way outside HIP; WGSL output ignored the layer.
- GLSL shaders with varying locations keep device memory declarations visible to every stage, including compute kernels reading pointers from Metal argument buffers.
- Emit valid GLSL and GLSL ES declarations and initializers for generic structures with no instance fields, including types with only static constants.
- GLSL ES and WebGL 2 now translate HLSL GetDimensions calls that use the texture dimensions and discard the mip count. Queries with an observable mip count still report an unsupported operation.
- GLSL ES 3.10 and 3.20 preserve separate texture and sampler descriptors when compiled for Vulkan, including one sampler shared by multiple textures.
- GLSL output for Metal `frexp` on half scalars and vectors now preserves infinities and NaNs while computing finite significands and exponents lane by lane.
- GLSL output: a function of a stage that changes the texels of an image it is given (`imageAtomicMax(q, p, 7u)` on a parameter `q`) translates, as do functions whose names start with underscores and image parameters that share a name with another image of the program.
- Elements of constant arrays work as texture offsets, `dotAccSatEXT` saturates sums of 32-bit components as SPIR-V does, SPIR-V output finds the size of an element of an array of separate textures, and HLSL output tells apart images whose sizes it asks for.
- GLSL output declares an interface structure that a stage function uses for a variable inside a branch or a loop with a branch. The structure was missing and the shader did not compile.
- GLSL literals of 64 bits keep their type, so `~0ul` has all 64 bits set. HLSL literals above 9223372036854775807 are translated too.
- GLSL output now preserves the sign of the fractional part of negative integers in scalar and vector `modf` calls, including negative zero.
- Keep exact GLSL half casts and integer packing calls distinct from user overloads when target registers widen the arguments.
- GLSL and CrossGL calls that find an overload by converting an argument, such as `f(ivec2(1, 2))` with a function of `vec2`, call that overload in every target. WGSL output called another one, and HLSL and OpenGL output refused the call.
- Members of a GLSL buffer block with `offset` or `align` keep their place in every target: padding members or byte offsets stand for the qualifiers. HLSL output reads and writes 8-bit members, and Slang output every member type of `scalar` blocks.
- Preserve the magnitude of Metal's precise hyperbolic functions in OpenGL shaders that also evaluate trigonometry, fixing complex cosh and tanh gradients in MLX on llvmpipe.
- WebGL, OpenGL ES and older desktop GLSL accept rounded local half values and expressions that use them. Desktop bfloat conversions also work, and literal constants retain their qualifiers.
- OpenGL GLSL output now refuses combined sampler and sampler-array bindings whose texture unit range reaches or exceeds `gl_MaxCombinedTextureImageUnits` (80 in desktop GLSL and GLSL ES 3.20, 48 in GLSL ES 3.10), while relocating non-zero descriptor set samplers below the limit when free units remain. Previously, oversized Vulkan sampler arrays such as `layout(binding = 1) uniform sampler2D textures[225]` were emitted verbatim and rejected by glslang (#6662).
- GLSL stage inputs and outputs that share a location through `component` translate to HLSL, WGSL and Slang, which have no such qualifier. The elements of an array of fragment outputs keep their attachment numbers in HLSL, Metal and Slang.
- OpenGL now packs wide half and bfloat16 workgroup arrays into 32-bit words when widened declarations exceed 32 KiB. Adjacent writers preserve each other's lanes, including through Metal threadgroup accessors.
- Use the requested software width and lane index for GLSL compute shaders on OpenGL, including rotations, shuffles and reductions.
- OpenGL software subgroups now report the configured width for `WaveGetLaneCount()`, including in helpers and in the last partially occupied subgroup.
- GLSL output keeps the width of narrow integer operands after a prefix or postfix increment or decrement. For example, adding two HLSL `int16_t` values with `x++ + y` now wraps at 16 bits before a wider store.
- Preserve both possible storage buffers in OpenGL when a conditional assignment updates a resource field named like a vector component, such as `view.p` or `view.r`.
- GLSL now keeps the declared workgroup dimensions of amplification and object shaders so every task invocation can populate its payload element.
- OpenGL: leave out functions that no entry point reaches when they call a member function that is left out, too. The GLSL called an undeclared function.
- GLSL avoids rounding values unpacked from binary16 words a second time, preserving signed canonical NaNs and reducing work in CUDA quantized matrix-vector kernels (#5488).
- Use explicit 64-bit literal arguments on both sides of signed GLSL remainder operations so desktop OpenGL can resolve the generated helper.
- `goto` in a CUDA, HIP or OpenCL C kernel is refused. It was left out, so the statements it skips ran.
- WGSL and SPIR-V round `half` values in brace initializers for structures and nested arrays. They also translate half matrix initializers such as `f16mat2x2 m = {{x, 0.1}, {1.0, x}};`.
- HLSL output of CUDA and HIP functions that write an element, member or component of a buffer of halves through a reference compiles, as in candle's `moe_wmma.cu`.
- Evaluate arguments to CUDA and HIP half-pair conversions once. An atomic update or increment now runs once even when both result lanes use the same value or only one input lane is retained.
- Copy binary16 union lanes through their stored bits on word-based targets. Direct assignments now preserve NaN payloads and signaling bits without converting the values through a wider floating-point type.
- CUDA device functions can pass a pointer to a structure of their own in shared memory to other functions in HLSL, GLSL, SPIR-V, WGSL and Slang output.
- HLSL and Slang pass the original vertex or fragment input through helper calls even when an argument, local or loop binding hides it. Overloads keep the input when only one of them reads it.
- A helper function reads the program's constant in HLSL, Slang and Metal output when the entry point has a local variable of the same name. Before, it received the value of that variable.
- OpenGL output no longer drops a loop whose counter has the name of a constant of the program.
- HIP now knows the bfloat16 conversions of its header, such as `__float2bfloat16`, and both CUDA and HIP the ones between the bits and the value, `__ushort_as_bfloat16` and `__bfloat16_as_ushort`.
- Keep HIP type aliases local to their block so a type declared inside one branch cannot change declarations in another branch or after a loop.
- Generated HIP kernels now use the math and device builtins exposed by the HIP-CPU runtime without requiring ROCm-only headers. GPU builds retain both device headers.
- HIP now loads and stores the requested cube array layer and face on both AMD and NVIDIA GPUs. Layered stores also compile with ROCm 5.7.
- HIP input reads `uint* p = &x;` and `const uint* p = &x;` as declarations. They were read as a product, or refused.
- HIP reads the constants of an unscoped `enum` inside a structure in its member functions, initial values and array sizes. In CUDA and HIP these constants have the values and types of C++, also when one is above `INT_MAX` or comes from an unsigned expression such as `~0u >> 28`.
- HIP cooperative tiles now wrap source ranks, preserve XOR reads from earlier segments and evaluate shuffle offsets with side effects once.
- HLSL's 16-bit arithmetic keeps its 16 bits: in `h * 0.1`, `u + 1`, `~u / v` and `max(i, u)` a literal takes the type of a 16-bit operand, and mixed operands convert as DXC converts them. Before, such expressions were computed in 32 bits in every target.
- HLSL's `and()` and `or()` evaluate both operands on OpenGL and Metal, and translate to CUDA, HIP, OpenCL, Rust and Mojo.
- HLSL texels of writable textures translate inside expressions, such as `x = t[p] = v` and `t[p]++`, and as arguments of `inout` and `out` parameters. `InterlockedCompareStore` on a texture and `Load` with a status of narrow texels translate as well, and `t[i++] += v` evaluates its coordinate once.
- Keep `bitCount`, `findLSB` and `findMSB` signed in HLSL expressions. Both scalar and vector results now retain their sign in right shifts and comparisons.
- Two cases of an HLSL `switch` that declare variables of the same name in braces keep them apart. Before, the second case could read the value of the first.
- HLSL conditional expressions keep assignments inside the intended branch or condition. A nested conditional used as the test now retains its grouping through CrossGL.
- HLSL output declares the position of a pixel shader with conservative depth as `linear centroid`, as Direct3D asks for.
- HLSL `ConstantBuffer<T>` preserves `cbuffer` packing in Metal, OpenGL, GLSL ES, SPIR-V, WGSL and Slang, including members after a `float3` or an array. When layouts differ, `scene_block` wraps `scene`, and Metal output preserves explicit `[[vk::offset(N)]]` values.
- HLSL now marks discarded identifier reads explicitly so Metal kernels such as MLX quantized matrix multiplication compile with DXC warnings treated as errors.
- Keep the two products of HLSL `dot2add` in binary16 for native half vectors when translating to Rust, SPIR-V, GLSL, GLSL ES and WGSL. Both additions remain in binary32, matching DXC's SPIR-V output.
- Round binary16 `fma` once in HLSL output, including vector calls. This avoids double rounding when a Direct3D driver computes `mad` through binary32.
- HLSL's `1.5h` is a 32-bit float unless the program is read with 16-bit types, as in DXC.
- HLSL import follows DXC for implicit vector truncation, overload selection by width, floating-point indices, scalar initialization of global vectors and conversions in `~flag`, `mul`, `isnan` and `ldexp`. Indexing `mul(scalar, matrix)` reads the correct row and column.
- HLSL recognizes Vulkan built-ins and clocks exposed through `[[vk::ext_builtin_input(N)]]`, `[[vk::ext_builtin_output(N)]]`, `[[vk::builtin("...")]]` and `vk::ReadClock`. Functions declaring Vulkan extensions or capabilities translate to HLSL, GLSL and Metal, and unsupported execution modes receive a diagnostic.
- HLSL calls preserve a writable argument when an equally wide overload takes a value of another type.
- HLSL output that samples textures of integers (`texture2d<uint>.sample`, `usampler2D`) is compiled with Shader Model 6.7, the first that has it, and is offered for Direct3D 12 only.
- HLSL orders pixel, geometry, hull and domain inputs to match the preceding stage’s output registers, retaining intervening inputs even if unused. System values follow the linked inputs, and output interpolation matches the consumer so DXC packs both stages consistently.
- HLSL output gives a literal argument the type it has in the source where a function has overloads for several scalar types. DXC called `f(1.0)` ambiguous.
- Keep HLSL matrix operations and scalar products distinct when functions reuse parameter names or a local declaration shadows a global.
- HLSL output reads a parameter or local variable that has the name of a buffer as itself. Its members were read from the buffer's first element before.
- HLSL input: `float32_t4x4`, `int32_t2x2`, `dword2`, `unsigned int64_t`, `int unsigned`, `matrix<int, 2, 2>` and the other names of number types are read as the types they are. Most targets refused them. `c[0]` of a `float1` is its value, where the output was invalid.
- HLSL vertex shaders omit unused point-size built-ins from imported SPIR-V blocks. A shader that writes the size through a helper still exports it.
- HLSL's `GatherRaw` and Shader Model 6.8's `Barrier` translate to every target. A `Load` with unsigned coordinates and an offset is valid GLSL and WGSL, and `frexp` with a floating-point exponent translates to WGSL, Rust and OpenCL.
- HLSL `static const` variables that depend on a constant buffer, such as `static const float2 texel = 1.0 / size;`, initialize at entry on each target. Rust also initializes read-only statics from the bound buffers.
- Identify CUDA kernels whose shared array outputs exceed DirectX's 32 KiB workgroup limit. Selecting a kernel that fits no longer depends on the storage of other entries.
- HLSL variables declared in a condition, `if (int hit = trace())`, and constant buffers without members are translated to every target.
- HLSL templates can call methods and operators of their type parameters, as in `f.eval(x)` or `a + b`, and give value parameters defaults. Metal output passes groupshared variables to generic functions, and generic functions with `inout` parameters are valid Metal and WGSL.
- HLSL's `sizeof` works in templates and for structures, matrices and bit-fields, with the values of DXC, and is unsigned as there. Typed loads and stores of byte-address buffers work in templates, and structured buffers can hold template structures.
- HLSL input keeps every component of `texture.mips[level][texel]`, reads `unorm` and `snorm` element types and clears structures that hold arrays of arrays with `(S)0`. HLSL output treats texels of integer textures as integers and reports tile residency for images of fewer than four components.
- HLSL's `TextureBuffer<T>` is a constant buffer with HLSL's packing in the output for every other language, as a `tbuffer` block already was. The output declared a `TextureBuffer<T>`, which only HLSL has.
- A function that takes a `ConstantBuffer<T>` or a `TextureBuffer<T>` gets the value of the buffer outside HLSL output. Metal output named a type that Metal doesn't have, and SPIR-V and WGSL refused the program.
- A `tbuffer` in OpenGL output no longer gets the binding of a constant buffer that is declared as an object.
- HLSL output refuses 64-bit values between stages, which no HLSL compiler accepts, instead of writing invalid code.
- Preserve host workgroup sizes on compute functions inside named CrossGL shaders and include helpers declared outside the shader when checking whether an entry depends on the group size.
- Preserve a single rounding of explicit double-precision fused multiply-adds from CUDA, HIP, OpenCL and CrossGL with IEEE rules on GLSL, SPIR-V, HLSL, Slang and Rust targets, including cancellation, subnormal results and input NaN signs and payloads.
- OpenGL output takes an image atomic inside a larger expression, such as `(imageAtomicAdd(img, p, 1u) - 3) / 2`. It was refused because its type was not known.
- Storage image helpers can now forward images to another overload in a different order without mixing up which argument the shader reads or writes.
- Diagnose implicit matrix conversions with incompatible shapes in CrossGL assignments and returns, and reject matrix values in scalar initializers before code generation.
- Metal, HLSL, Slang, CUDA, HIP, OpenCL and GLSL input refuse headers that include each other without end, and name the file and line. The limit is 200 levels with the main file, and they used to end in a `RecursionError` (#6346).
- CUDA, HIP, OpenCL and Metal input follow `#include_next`, which the first three dropped without an error and Metal refused. HLSL, Slang and GLSL have no such directive and refuse it with the file and line (#6348).
- Metal argument buffers that point to an array of records now keep each record’s data and resource bindings separate, including packed index reads in SPIR-V.
- A local that starts from an outer variable of the same name, as in `int v = v + 1;`, reads the outer one in SPIR-V and OpenCL C output, and in HLSL, Metal, CUDA, HIP and Slang output from WGSL.
- Metal output accepts `pointer += count * width` with a function constant `width` again, as llama.cpp's attention kernels have it.
- Metal input gives `char2 * char2` the type `char2`, so that overloaded functions and `min` see the right type.
- 8- and 16-bit sums whose operand has a side effect, such as `a++ + b`, wrap at their width in Metal, HLSL, CUDA and HIP output.
- HLSL input reads `pairs[2].y * n` as the product of two numbers when `pairs` is an array of 16-bit vectors.
- `mix` with a boolean vector accepts 8- and 16-bit integer vectors in Metal and HLSL output.
- `fma` with integer arguments is translated from GLSL and CrossGL to every target.
- Metal and OpenGL represent HLSL and Slang integer and boolean matrices as arrays of columns, matching WGSL and SPIR-V. Matrix products, comparisons, `select`, shifts, swizzles and conversions retain their shape and values, including `(uint2x3)m >> 1u` in Direct3D.
- HLSL output keeps the integer type of texels in expressions such as `-t[p]`, and writes the exchange of a floating-point texel as `InterlockedExchange`. SPIR-V output finds texels of cube map arrays with three coordinates.
- Slang and WGSL output divide the size and the counts of a texture as integers where the source does, also when a float takes the result. Slang output converts integer texels, atomics and byte reads to the floats that take them.
- HLSL and Slang output stored the bits of an integer in a float member of a GLSL buffer block, as in `o[0] = i;`. The number is converted now.
- HLSL and Slang mark `invariant` stage outputs as `precise` to preserve positions computed with the same expressions. Metal keeps `[[invariant]]` on position outputs passed as entry point parameters.
- Isolated runtimes retry transient Windows file locks during cleanup and preserve failure details when replacing a worker. Failure reports read at most 64 KiB each from the start of the worker's stack and the end of the current operation's log, keeping the timeout marker even for long traces.
- CUDA kernels in a single file can now use the same buffer name for read-only and writable pointer views in Metal. The last kernel's access mode used to override the others, even for unrelated arguments.
- CUDA, HIP and Metal files whose kernels give different arguments the same name now translate to Metal as whole files. Metal output took one kernel's argument for the other's and refused them.
- A Metal kernel is no longer refused because of another kernel in the same file or the same `translate_entries` call. A local structure can be passed to a function as bytes, words or long integers whatever its members are, as MLX's quantized vector products do, in HLSL, GLSL, SPIR-V, WGSL, Slang and Rust.
- HLSL libraries with more than a thousand binary16 buffers can record up to 1 MiB of storage metadata. Other artifact headers keep their 64 KiB limit.
- A file with several vertex or fragment shaders, such as an HLSL file with a second vertex shader for shadows, is translated even when not every vertex shader writes what every fragment shader reads. It was refused with "Missing cross-stage interface output", for every target.
- HLSL and Slang emit matrix literals in row order, avoiding a runtime transpose that prevented some unoptimized Slang products from running on lavapipe. Constructors containing calls preserve argument order.
- HLSL output rounded the literal of `c ? h : 0.1` and `0.7 + abs(h)` to a `half` where the source computes in `float`.
- Literals such as `1e40`, which are infinite as `float`, no longer give invalid SPIR-V, WGSL or Rust, and GLSL output converts integer literals of more than 32 bits where a `float` or `int` is wanted.
- A write to a kernel's local array is no longer refused in HLSL, SPIR-V and Slang output when another kernel of the file has a read-only buffer of the same name that is read through a pointer to another type.
- Constants that a function or structure declares can be template arguments in HLSL, Slang and CrossGL, as in `static const uint K = 4; scaled<K + 1>(a)`. `vector<uint, K>` with such a constant became a vector of four floats.
- An `enum` declared inside a function is translated, in CrossGL, CUDA, HIP and OpenCL C sources. It was a syntax error.
- A local array that hides a buffer parameter (`uint values[2]` in a function that takes `buffer uint values[]`) keeps its own `length()` in every target. Slang and WGSL output measured the buffer, and other targets refused such functions.
- CUDA and HIP writes through a local reference such as `int& n = s.count; n += 1;` update the caller’s object. This also works for member functions, reference-based range loops, lambda captures by reference and direct initialization of references.
- CUDA and HIP resolve local type aliases in their declaration scope, including inside specialized templates and functions generated from lambdas. Array parameters have pointer size even when a template deduces their type.
- HLSL's loose uniforms lie at the byte offsets that DXC gives them: unused ones count, `register(cN)` places one, and `row_major` stays. Constants and static variables computed from a constant buffer, such as `static const float4 B = a * 2;`, and Unreal Engine's `cbuffer View` beside a constant `View` translate to every target.
- Metal output writes `M_PI` and the other constants of C's `<math.h>` as `float` literals. `x * M_PI` gave an undeclared name there, and `sin(x * M_PI)` was refused.
- Comparing two matrices works in every target. `m == n` gives one `bool`, as in GLSL; inside `all`, `any` and `select`, and where a matrix of `bool` is declared, all relational operators compare each element, as in HLSL.
- Matrices built from integers, booleans or vectors that do not fill whole columns, such as `mat3(v, i, 1, w)`, are valid in WGSL, Slang, Metal, CUDA and HIP.
- HLSL's product of a matrix element and a matrix, `m._22 * m`, scales the matrix. `transpose(a) * transpose(b)` of matrices that aren't square becomes `transpose(b * a)`, because Mesa's Vulkan drivers crash on the first form.
- Functions of HLSL and Slang that change a row or an element of a matrix, such as `normalizeRow(m[i])`, `swap(m[0], m[2])` or `modf(v, m[1])`, translate to every target. They were refused, or the output was invalid. `sincos` with rows as its results and `modf` with a column in Slang output had the same fault.
- Clip and cull distances that HLSL spreads over several members (`SV_ClipDistance0`, `SV_ClipDistance1`) work in mesh shaders for SPIR-V, GLSL and Slang, and in vertex shaders for Slang.
- SPIR-V and GLSL output write one element of an array member of a mesh shader's output, such as `verts[i].clip[1] = d`.
- GLSL mesh shaders that declare `gl_MeshPerVertexEXT` again, with `gl_ClipDistance`, `gl_CullDistance` or `gl_PointSize`, are translated.
- Mesh and task stages whose size comes from the `threadgroup_size` option are no longer taken for stages of one thread when a mesh dispatch or the workgroup size is lowered.
- Mesh outputs containing structures, arrays or matrices split into separate members on targets that require them. Local variables preserve values read back by the same shader on Vulkan and Direct3D, where mesh output variables are write-only.
- GLSL mesh shaders: `layout(location = 8) perprimitiveEXT out Block {...}` is read as an output of primitives, and a block may hold structures.
- Fragment shaders that take the vertex and the primitive structure of a mesh shader get locations that don't collide in GLSL and SPIR-V output.
- HLSL output for mesh and amplification shaders accepts thread positions of one, two or three components and of 16 bits.
- Slang's `OutputVertices<V, N>`, `OutputIndices<uint3, N>` and `OutputPrimitives<P, N>` are read as the output arrays of a mesh shader.
- GLSL output of a mesh shader that writes one component of an output, such as `v[i].uv.x = 1`, was invalid, and an output that is an array was declared with its dimensions in the wrong order. SPIR-V output refused outputs written by subscript, such as `v[i].m[1][0] = 1`.
- Metal calls such as `scale(p.radius)` and `scale(a + b)` with `typedef ushort T; T a, b;` deduce their template arguments from the types of members and typedefs. They were refused or got the type before promotion.
- Metal `array<T, N>` accepts nested initializer braces such as `array<int, 3> a = {{1, 2, 3}}`. Direct3D and Metal also handle functions that choose between two array return values.
- Metal input: a reference to an array in a buffer, `constant float3 (&p)[4]` or `constant array<float3, 4>& p`, reads its elements where the pointer `constant float3* p` does. `float3` stepped 12 bytes in HLSL, `packed_float3` 16 bytes in GLSL, SPIR-V and WGSL, and `uchar` and `short` became `int` in Metal output. `sizeof(p)`, `p.size()`, loops over `p`, copies, local references and functions that take the reference work on every target.
- Metal input: a buffer of arrays, `constant array<float3, 2>* rows`, is one buffer. It was declared as an array of buffers, which most targets refused.
- HLSL for Vulkan with a resource array whose registers reach over the next resources is translated to Metal, since DXC gives such an array one binding.
- An assignment to a Metal structure runs the `operator=` that the structure defines. It was written as a plain assignment, which copied the members or did not compile. `operator+=` and its kin may take a `const` reference, also to the object itself (`a += a`), and a defaulted `operator=` no longer stops conversions through a constructor.
- Metal input: a structure that inherits data members (`struct Lamp : Light { float range; };`) is refused with `declare a member instead`. Metal has no derived classes, and the members of the base were left out without a message, so buffers of such structures were read at the wrong bytes.
- Metal buffers of bfloat matrices such as `device bfloat4x4* m` support whole-matrix stores, copies through references and pointers, and conversions to `half4x4` and `float4x4`. The generated code accounts for buffer wrappers and converts each element by value.
- Metal reads `as_type<unsigned int>(x)` and `as_type<T>(x)` with a typedef of a 16-bit vector. The type was written as `unsignedint`, or as a name that no target knows.
- Metal output compiles when a local variable is called like the parameter of a constant buffer, such as `float4 color` beside `cbuffer Color`.
- Metal kernels now keep the byte and halfword strides of bound arrays, including HIP buffers passed to device functions. A buffer of unsigned bytes no longer advances four bytes per index.
- Metal: read variables with braces or parentheses in statement headers, `for (int i{0}; ...)` and `if (Mask m{x}; m.ok())`, and lambdas that a declaration calls at once.
- Metal templates that share a name and differ in whether their first parameter is a number or a type (`toFloat<8, uchar>(x)` and `toFloat<uchar>(x)`) are told apart by the arguments that a call writes.
- Metal's `assert` disappears where `NDEBUG` is defined when its header is included, as in C and CUDA.
- Names of a nested namespace are found through `using namespace` (`FormatID::R8` after `using namespace rx::sh;`).
- Metal, CrossGL: pointers such as `args.grads[t] + 8 - g`, counted down from a buffer of an array, are translated to GLSL, SPIR-V and Slang, and to an index of 32 bits in HLSL.
- Metal output of an array of structured buffers with three-component elements stored only the first component: `points[i][k] = v` became `v.x`.
- Metal output keeps the declared layout (`std430`, `scalar` or HLSL's) of the buffers in an array whose length the host decides. It wrote GLSL storage blocks with Metal's own layout and refused structured buffers of vectors and structures.
- Metal now converts an integer scale to the matrix element type. Multiplying a matrix loaded from a structured buffer by an integer no longer produces an invalid Metal expression.
- Metal can now bind an unsized buffer array when a local or helper parameter shares its name. Reads and writes outside the local scope keep using the array.
- Metal parameters named `read`, `write` or `read_write`, such as `device float* write [[buffer(1)]]`, translate. They were refused where an attribute followed the name.
- Metal function objects can be called where they are made: `Scale{k}(x)`, `make(k)(x)`, `scale.more()(x)` and `make(k).operator()(x)`. They were refused.
- Metal calls select the correct overload for empty structure arguments, including `Yes{}` and types chosen by a template condition. OpenCL output also accepts unnamed parameters in these functions.
- Metal input reads a member whose type is a structure nested in another one, `auto twice(T v) -> T`, and an array whose length is the structure's own constant, `static constexpr constant int N = 6; float d[N];`.
- Metal input reads chains of methods that return their object, `c.add(1).mul(2).get()`, and references to it, `thread Chain& r = c.add(1);`.
- Writes through a returned reference such as `big(a, b) += 1.5` update the selected variable, including when a local reference or reference parameter holds the result. CrossTL diagnoses functions whose earlier side effects prevent safe expansion.
- Static constants of a structure, `static constant constexpr int N = 2;`, take no place in a value any more. CUDA, HIP and Mojo output declared a field for each, which moved the other members in a buffer, HLSL output read constant buffers at the wrong bytes, and SPIR-V and OpenCL C output refused such a structure in a constant buffer.
- Metal accepts explicit structure specializations with their own members and types written with a keyword such as `const device struct Ray*`. Redundant built-in typedefs such as `typedef unsigned int uint;` are omitted, allowing Random123 Metal kernels to translate.
- A parameter or local that is `volatile` through a scalar alias, `volatile const u32 x`, is read, and Metal output keeps the qualifier.
- A Metal source that stops with `#error` unless the host defines a macro is translated with the macros it is given, and `__METAL_MACOS__` is defined unless the host defines `__METAL_IOS__`.
- GLSL and Metal output rename a variable with the name of a structure that is used after it.
- Metal functions with a `float` or integer parameter take a complex number, which gives its real part, as the C++ conversion does. MLX's `steel_gemm_fused` kernels for `complex64` gave GLSL and SPIR-V that compilers reject.
- Metal: `constexpr` functions are evaluated where a constant is needed: array sizes (`float t[blocks<8, 3>()]`), template arguments, loop bounds, `case` labels, `if constexpr` and static members. HLSL and GLSL output stopped on such array sizes, and WGSL and Slang output did not compile.
- Functions that call themselves on constants, such as `log2i(16)`, become their value in every target, also from other languages. They were refused as recursion.
- Enumerators whose values take a conversion, a constant or a function to compute (`Total = int(Kind::Count) * kLanes + 1`) have their numbers in every target, also when they follow one another. OpenGL output counted on from 0 behind such an enumerator, and HLSL and OpenGL output could use an enumerator of an `unsigned int` enumeration ahead of its declaration.
- Calls of `constexpr` functions, static member functions included, are computed where Metal uses them as a template argument or in the value of a `constexpr` variable.
- Metal: `if constexpr` accepts the program's named constants and enumerators, as in `if constexpr (kLanes > 2 && kFast)` and `if constexpr (kKind == second)`. It was refused unless a template argument or a local constant gave the value.
- Metal templates that call themselves behind `if constexpr`, such as `loop<start + 1, stop>()`, are instantiated until the condition ends them. They were refused for asking for too many instances.
- CUDA to Metal: two kernels can give the same name to a buffer that one writes and the other only reads. Before, the write was refused as one into read-only memory.
- HIP to Metal: functions that hand out `__shared__` arrays through `int**` parameters translate, as CUDA's do.
- Metal output takes the address of a vector's component through the vector, `(device float*)&v + 2`, since Metal has no `&v.z`.
- Metal output gives `min(a + b, c)` of a signed and an unsigned operand one type. Metal refused the call as ambiguous.
- Metal functions that take a value as a type, `template <typename T, bool flip = false> void f(T a, bool_constant<flip>)`, get the value that the call passes with `metal::true_type{}`, `metal::is_same<T, float>{}` or an alias such as `Int<4>{}`. Some calls got the default of the parameter instead, without an error.
- Objects of `metal::integral_constant` are read as their value in expressions, such as a stride `i * step`.
- `as_type<char>(byte)` that is an operand itself, without a variable for the result, has the sign of its type in SPIR-V, HLSL and OpenGL output, and so has `as_type<short>` in SPIR-V output. The value kept the sign of the operand.
- `as_type<ushort>` of a `ushort` and other casts of a value to its own type are translated to WGSL, CUDA, HIP, Rust and Mojo. They gave invalid WGSL and were refused elsewhere.
- Keep a Metal SIMD reduction within one logical row on DirectX when the workgroup width matches the fixed wave size. In multi-row attention kernels, a physical wave can otherwise combine scores from different heads.
- Metal: `matrix(row, column) = x` with an `operator()` that returns a reference writes the element, also through `(*this)(row, column)`, and a constant object calls the `const` twin of such a method. Helper functions that no kernel calls no longer keep a call of such a method, which made the HLSL and GLSL invalid.
- Selecting one Metal compute entry now keeps enum constants referenced by its helpers, including the declarations used by their initializers (#5482).
- A Metal function with a parameter named `mesh`, `vertex` or `object` is no longer listed as an entry point.
- Metal now uses each kernel's own argument types when several entries share a parameter name. A sibling kernel could cause floating-point `sign` to truncate fractions or integer `%` to use floating-point remainder.
- Metal input: a structure with an enumeration keeps Metal's layout in HLSL, GLSL, SPIR-V, WGSL, Slang and Rust output. The members behind a `float3` were read at other bytes, and an enumeration with an underlying type such as `uchar` took four bytes. `sizeof` of such a type is known too.
- All inputs: enumerations of `unsigned int`, or with enumerators above `INT_MAX`, compare, divide and convert as unsigned numbers in every target. They were signed, and invalid constants in GLSL and WGSL.
- Metal aliases of enumerations (`using Mode = Shared::Mode;`, `Mode::Add`) translate, also in namespaces, structures and blocks.
- A Metal constant with the name of an enumeration of a namespace (`constant Shared::Mode Mode = ...;`) keeps the type and the values apart.
- Metal calls such as `perform_fft<T>(...)` now keep a single specialization when the remaining template flags take their defaults. This restores the MLX FFT project on DirectX and OpenGL.
- Metal output: an array of samplers whose states the program fixes stays a constant with these states. It had become an argument that the host has to fill.
- Metal output now keeps 8- and 16-bit scalar and vector widths for fixed-width integer functions, including saturating arithmetic, high products and rotations.
- Select the precise binary32 `fmod` overload in Metal output so a zero remainder keeps the dividend's sign. Preserve explicit `fast::fmod` and `precise::fmod` calls through saved CrossGL.
- WGSL output of a Metal file whose functions read one buffer index as a vector and as structures of different layouts gives each function its own buffer.
- Slang output keeps the type of a texture when a number elsewhere in the program has its name.
- HLSL output names its entry point `PSMain_2` when the program has a structure or a constant called `PSMain`, and does the same for the other stages.
- Metal input: function constants of vector types work in SPIR-V, HLSL, GLSL, WGSL and Slang, one constant for each lane: `constant float2 v [[function_constant(4)]];` becomes `v_x` with the id 4 and `v_y` with the first free id. WGSL has 64-bit integers as `n_low` and `n_high`.
- Metal import recognizes `is_function_constant_defined(c)` wherever the expression is used. Other targets expose the result as a Boolean constant named `c_is_defined`.
- SPIR-V output: a specialization constant can have a negative default, or one that is computed (`-N`, `1 << 4`).
- SPIR-V evaluates floating-point expressions and integer-to-float or float-to-integer conversions that depend on specialization constants at the point of use. The same approach handles half constants in GLSL and vectors referenced by other constants in WGSL.
- GLSL output: a float constant that follows a function constant without a default compiles to SPIR-V.
- SPIR-V, HLSL and GLSL output: an array sized by a specialization constant that is a float (`float a[int(scale)]`) is refused with that reason. HLSL and GLSL output were invalid.
- HLSL and GLSL output: a buffer with the name of a specialization constant, and in GLSL of any constant, has another name.
- Metal output: 8-bit and 16-bit function constants keep their types, which Metal compares with the host's, and a default that names another constant no longer precedes it.
- A local variable or parameter with the name of a constant no longer changes what other constants give that follow it (CUDA, HIP, OpenCL, Mojo and Rust output).
- Metal functions keep their meaning when a function template of another namespace has the same name, and when they are named like a CrossGL type, such as a ported `vec3(...)`. Such calls silently reached the other function, or made a plain vector.
- `extract_bits` and `insert_bits` of 8-, 16- and 64-bit integers translate to every target; of `uchar` and `ushort` they gave sign-extended values in SPIR-V and WGSL. `clz` and `ctz` of 64-bit integers translate too.
- A type alias at the top of a file (`using T = ulong;`, `typedef`) no longer hides the type of an operand from HLSL and OpenGL output, nor from library functions in any output. Many functions of such operands were refused, and `reverse_bits(uchar)` and `clz(ulong)` gave wrong values.
- `nextafter`, `signbit`, `modf`, `frexp` and `isnormal` take `half` operands in every target, and `isnormal` an operand with side effects.
- Slang output: `!` of a vector of numbers and `abs` of an unsigned integer gave wrong values.
- WGSL output: `!` of a vector comparison converts to numbers component by component.
- `abs` of unsigned integers translates to OpenGL, SPIR-V, Rust, CUDA and HIP.
- `clz`, `ctz` and `median3` take references to values.
- HLSL output: a list of vectors can hold the results of functions on `half` vectors, such as `half2 r[2] = {cos(a), sin(a)};`, and those of `abs` on integers and of `fma`.
- Two values of one 8- or 16-bit type keep it in `c ? a : b`, as in C++: `extract_bits` and `rotate` of such a choice worked on 32 bits.
- `simd_shuffle_and_fill_up`, `simd_shuffle_and_fill_down`, `simd_shuffle_rotate_up`, `simd_shuffle_rotate_down` and the other lane reads take 8-, 16- and 64-bit integers in every target with subgroups. OpenGL output for 64-bit ones was invalid; it moves their two 32-bit words now.
- OpenGL output: sums and products over a subgroup or a quad of 8- and 16-bit integers wrap at the size of the type. They gave wrong values before.
- HLSL output: reductions over a cluster (`quad_min`, `quad_and`) take 16- and 64-bit integers.
- A Metal function for one type of a structure template, such as `Pair<float> f(Pair<float>)`, is called instead of the template `Pair<U> f(Pair<U>)`, and a function beside a template also from an instance of a kernel template. Both calls silently reached the template.
- A Metal program whose only call goes to the function beside a template is translated instead of asking for template arguments that nothing needs.
- A template that shares its name with a SIMD-group function, such as `simd_shuffle_down(T, int)`, no longer takes the calls that the library function fits better. A call that Metal calls ambiguous is refused for every target.
- A `static_assert` anywhere in a Metal file no longer hides the static method templates of its structures.
- A Metal `intersection_function_table` with tags is no longer refused as an undeclared type.
- Metal can select a float, half or bfloat16 overload through CUDA and HIP templates even when the source also defines a double overload.
- Metal output now requests safe arithmetic within functions that explicitly narrow floats to half precision and then widen them, preserving binary16 rounding under fast math.
- Metal function templates can pass a lambda that they are given on to other templates.
- Resolve explicit template arguments of overloaded Metal helpers in the caller’s scope. A type alias retains the type it captured even when a nested block shadows the local variable.
- Metal, SPIR-V and GLSL helpers can read fields of a fragment input block or nested input structure without referring to an entry point’s local variables. They can forward the input even when a parameter, local variable or loop binding hides its name.
- `HIT_KIND_TRIANGLE_FRONT_FACE`, `HIT_KIND_TRIANGLE_BACK_FACE` and their GLSL names reached Metal output as names that Metal does not have. They are printed as their values, 254 and 255.
- Metal casts such as `bool(mask[i])` now select the conversion operator for the pointed-to object's address space and qualifiers, including a read-only device mask in a masked matrix multiplication kernel.
- Metal input: integer arithmetic keeps C's values where it lost them without an error. `(c ? 1 : v) / 3` stored in a `uchar`, `c ? s : 100000` and bitwise compound assignments of a `bool` (HLSL, Slang), `uint z = (c ? 300 : 500) / v` and `u < -5l` (Vulkan), `x /= n` of a `ushort` (HLSL), `~200` beside a `uint` (WGSL).
- Slang output: `switch` cases that run on into the next one carry a copy of its statements, and constant 64-bit unsigned numbers are compared with their sign bits flipped. slangc 2026.20 writes wrong code for both.
- WGSL output: a call with an argument that converts, such as an `int` index, chooses the overload that its other arguments name.
- Rust converts both branches of an integer conditional to their common type before widening the result, and compound shifts on bytes and halfwords use the promoted width. Signed constant expressions and wrapping arithmetic on fixed array elements compile with rust-gpu.
- Metal preserves the double-precision reciprocal in CUDA and HIP expressions that divide an unsuffixed 1.0 by an unsigned 64-bit value or product before storing into float.
- Metal output: integers that a vertex shader hands to a fragment shader are `[[flat]]` also when the HLSL or CrossGL source leaves `nointerpolation` or `flat` out.
- Keep what a shader writes to single columns and elements of an interface structure's matrices and arrays in Metal output, also in GLSL interface blocks: such writes were lost or refused.
- Return an entry point's `out` structure in SPIR-V, Metal and WGSL output, which took it as an input, and gather matrices and arrays that an entry point has as parameters into a structure in Metal and WGSL output, which cannot link them whole.
- Metal: writes through a pointer that a constructor or a returned structure keeps to a part of a reference argument (`Frag(thread Result& r) : color(&r.color) {}`) reach the caller in HLSL, GLSL, SPIR-V, WGSL and Slang output. They went to a copy.
- CrossGL and Metal output instantiate overloaded Metal templates, static members such as `IsWide<T>::value`, functors, recursive calls and dependent default types. This preserves the selected overload and resolves names in each specialization.
- MLX and PyTorch Metal kernels can populate pointer arrays from their own elements or previously advanced pointers and pass individual pointers or values to array parameters. CrossTL also supports passing a local value’s bytes to a function, updating a reinterpreted array through a saved pointer and reading an atomic through a pointer that selects among buffers.
- HLSL and GLSL output passes a member of a union to a function that changes it, and OpenCL C and Mojo output passes components of a vector or structure as pointers.
- A Metal structure with the name of a kernel no longer clashes with it in Slang output.
- The Metal reader understands `using raytracing::instance_acceleration_structure;` and other single names of the ray tracing library.
- Use the original declared type of a Metal local in a lambda's `decltype` template arguments, including lambdas marked `always_inline`.
- Resolve `decltype` template arguments for each Metal local declared in a comma-separated list. A declaration such as `Tile<float, 1, 2> a, b` could hide the type of `a` and include its name in the type of `b`.
- Metal output no longer declares names that Metal defines as macros (`FLT_MAX`, `INFINITY`, `INT_MAX`, `M_PI_F`), or constants and structures named like Metal functions (`all`, `step`), which its compiler rejects.
- A loop over the elements of an array parameter uses an index in Metal output, since the parameter is a pointer there.
- Metal structures that hold textures and samplers, as in the shaders that MaterialX writes, translate to HLSL, GLSL, SPIR-V, WGSL and Slang: functions take the resources beside the rest of the structure. A texture that is chosen while the program runs is refused with a clear message.
- Metal structures declared in a structure that has functions, constructors that copy array parameters into array members, and template methods that are given members of their own structure translate.
- Metal's `determinant`, `transpose`, `dfdx`, `dfdy` and `fwidth` have result types, so their results can be arguments of overloaded functions.
- A local variable named like a function that the output calls, such as `ddx`, `frac` or `countbits`, gets another name in HLSL, Slang and WGSL output.
- Slang output no longer fails with a `RecursionError` for a built-in function given a `constant float3x3&` argument.
- A sampler that a Slang function only compares with is a `SamplerComparisonState` in its callers too.
- SPIR-V output tells overloads with reference parameters apart by the types of all arguments, and accepts derivatives in functions that no entry point calls.
- More MLX gated delta kernels translate to HLSL, GLSL and SPIR-V, including those with attributed or nested generic Metal lambdas and unmodified captured pointers. The importer distinguishes structure multiplication from declarations and permits dynamic indexing of 16-lane vector components through pointers.
- Resolve Metal constant aliases in the defining namespace of a specialized member and preserve runtime parameters that use an unrelated alias with the same name.
- Calls of Metal member functions with several overloads choose by argument conversions, as for `float at(float)` and `Pair at(Pair)` with an `int`. They were refused as ambiguous.
- Metal member templates now infer scalar arguments from wide vector subscripts and recognize a single pointer cast with an explicit address space when taking the address of a lane.
- Metal template member calls now recognize local vectors sized by a visible integral constant and vector references sized by a static member of the tile, including calls on brace-initialized vectors.
- Metal mesh output preserves vertex and primitive members written by different loops, branches or invocations, including vector components, matrix columns and array elements. GLSL mesh inputs can also read back earlier output assignments during translation.
- Metal operators that are templates over any structure, such as `template <typename T> T operator-(const thread T& a)`, are found for the structures of a program, and members and constants of a structure are found through a `typedef` of it. A pointer that a lambda captured by reference can be an argument of a template, and vectors with more than four lanes have `-v`, `~v` and `+v`. `max(b, 1e-6)` with a `bfloat` compares as `float` in every target; SPIR-V and HLSL refused it.
- Metal calls with unsigned byte and short arguments select the promoted integer overload when translated to Rust or OpenCL C.
- Metal: read names of nested types such as `Grid::Cell`, `Grid::Alias` and `Box<float>::Item` in functions, parameters and calls.
- Metal library calls that mix a number with vectors, such as `fma(s, v, v)`, `atan2(v, 1.0)` and `mulhi(v, 3)`, make a vector of the number in every target. Most of these calls were refused or gave code that its compiler rejects.
- Results of function objects and member functions decide the template arguments of a Metal call: `f(op(a), op)`, `f(s.get(), 2)`. Metal and CrossGL output no longer keeps the member call `op.get()` when the object is made in the call's arguments, as in `f(a, Scale{x})`.
- Metal function templates are found when a call leaves out arguments that have default values, as `f(v)` does for `template <typename T> T f(T a, int n = 3)`. Default template arguments that only a forward declaration states count too.
- Metal stage outputs that a function constant turns on (`float depth [[depth(any), function_constant(HAS_DEPTH)]]`) keep the condition in Metal output, and get a value that changes nothing in the other targets when the constant is false.
- Metal arguments that share an index under function constants of their own (`[[texture(1), function_constant(IS_COLOR)]]` beside `[[texture(1), function_constant(IS_DEPTH)]]`) translate to every target. Vulkan and WebGPU give the second one a free binding.
- GLSL buffer blocks called `Output` in Metal output of fragment, vertex and ray tracing stages: a helper function that wrote the block got a second parameter called `output`.
- Metal now passes a buffer named `output` only once to ray intersection helpers. GLSL and CrossGL shaders using that name could produce a duplicate parameter and fail to compile.
- For equally good matches, Metal overload resolution prefers a non-template function over a template and a specialized `vec<T, N> f(vec<T, N>)` over `T f(T)`. Method calls on temporaries such as `make(2).at(1.5f)` also find template overloads.
- Metal forwards the SIMD lane index, lane count and other implicit arguments to each declared arity of an overloaded helper. A call can no longer select the wrong overload by passing a user argument as the lane index.
- Vulkan output gives the vertex and the fragment function of a Metal file different bindings for their own `[[buffer(0)]]`, `[[texture(0)]]` and so on, as the other targets do. They had one binding for two resources, which no pipeline can bind.
- Metal files with several vertex or fragment functions that read a buffer at the same index through a cast pointer translate to Vulkan and WebGPU. They were refused for two resources at one binding.
- Metal buffers that share an index under function constants of their own translate to HLSL, Vulkan and WebGPU also when one of them is read through a cast pointer.
- Metal output takes an HLSL structure that both a constant buffer and a structured buffer hold; the structured buffer becomes words that are read and written at HLSL's offsets.
- Metal output gives each value of `Light l = {...}` to its member where the structure has padding or arrays of registers, in functions, constants and GLSL's storage blocks. It gave them to the padding.
- Metal output takes HLSL constant buffers whose arrays of structures, matrices or 64-bit integers, or whose nested structures, share their last register with the next member, and stores to elements of such arrays.
- A debug print whose last value has more components than its conversion prints, such as `printf("%v3f", position)` with four components, is translated to Metal.
- Metal programs that keep a rasterization rate map behind a function constant now translate to SPIR-V as the program with that constant off.
- Metal passes each helper the intersection tables selected by its ray calls, even when a nested block hides an acceleration structure alias. Ordinary functions skip this lookup.
- Read fields through Metal pointers to individual argument buffer records, keeping the index selected at the pointer declaration.
- Metal: read casts to a reference, `reinterpret_cast<thread uint&>(x)` and `(thread uint&)x`, and write back a local variable that a function changes through a pointer or reference of another type.
- Metal copies a buffer element back when an overload takes a writable reference, even if another overload takes a value.
- Metal now uses the selected overload’s parameter type for a reference temporary, including half and bfloat16 buffer elements.
- A Metal call such as `f(2)` or `f(s)` with a `short` calls `f(float)` rather than `f(thread int&)`, which needs an `int` variable. SPIR-V output called the second one, GLSL output was invalid and WGSL output was refused.
- A Metal function that has the name of a library function (`mix`, `step`) and takes a reference gets the element of a buffer again, not a copy of its value.
- Metal now translates immediate lambdas directly after `return` and distinguishes spaced array initializers from lambda captures.
- Rust output preserves Metal enumerators that share a value or are used as numbers. The selected branch of an `if constexpr` can return a value without requiring an unreachable fallback.
- Metal index buffers can use the same pointer name for packed and full-width reads in separate branches when translated to SPIR-V (#5727).
- Metal alias templates that select a structure, such as `template <bool B> using Frag = conditional_t<B, Wide, Small>;`, are resolved where a member type of the selected structure decides a call, as in PyTorch's `MppAttention.h`. The call was refused with "did not bind consistently".
- Metal now distinguishes helper parameters from shared and per-thread variables of the same name, including storage forwarded to another overload.
- Metal output now accepts a list with fewer values than the array it is assigned to: the other elements become zero.
- Project translation preserves Metal’s column layout for `constant float3x2&` and other matrices with narrow columns. CUDA and HIP output also account for the layout of `constant float3x3&`.
- CrossGL's `constant mat2& m` without a layout becomes an HLSL constant buffer, and OpenGL output accepts `m[0][1]` of it. Both were refused.
- Task and mesh shaders in Metal output read the SIMD-group lane number and size (`gl_SubgroupInvocationID`, `WaveGetLaneIndex()`), also in helper functions and in counts of ballots.
- Metal kernels that reuse a local type alias now read their own static constants after structure methods are moved. One kernel could take a different kernel’s value or lose a threadgroup array bound.
- Preserve the integer type of Metal static constants in wave operations, including the minimum signed value used to fill a maximum scan.
- Vulkan: arrays and buffers of structures with vectors of 64-bit numbers (`struct S { float a; long4 b; }`) have the step of the source, a multiple of 32 bytes. Elements after the first were read at wrong bytes.
- Vulkan and WGSL preserve Metal storage for `constant` structures whose only 16-bit members are half matrices. With `narrow_buffer_layout="source"`, OpenGL follows Metal offsets for 8- and 16-bit members, and HLSL does so for 8-bit members.
- HLSL: an `alignas` structure inside a `constant` structure starts at a multiple of its alignment.
- OpenGL: a `device` reference to a structure with an enumeration is a buffer. Its name was undeclared in the output.
- Vulkan, OpenGL and Slang read the matrix of `constant float3x2& m`, whose columns are 8 bytes apart in Metal, at wrong bytes, and HLSL refused it. All of them read `constant` matrices with narrow columns now, of `half` too.
- Slang: the member behind a structure of 64-bit and 32-bit numbers (`struct Part { double a; float b; };`) is read at its byte, for Metal and HLSL input. Slang starts it in the padding of the structure.
- Metal input: arrays of arrays of packed vectors (`packed_float3 p[2][2]`), structures with packed vectors inside other structures, and structures with `half` matrices or 64-bit integers that a target places elsewhere are translated. They were refused.
- Metal input: `constant half3& v`, `constant ushort3& v` and other vectors of three 8- or 16-bit numbers are read at Metal's bytes in Vulkan and WGSL output, and in OpenGL with `narrow_buffer_layout="source"`. A block with such values that these targets cannot read as the host wrote them is refused.
- Metal input: `constant bool2& v`, `bool3` and `bool4` have one byte for each flag. The second and later ones were read at the wrong bytes.
- WGSL: a Metal `constant` structure with an array of one small vector or structure, such as `float2 a[1]`, is read from registers. The output was invalid, since a uniform's elements must be 16 bytes apart.
- WGSL: a structure behind a `float3` in a Metal `constant` structure, as in `struct S { float3 v; Part part; }`, is read at Metal's byte 16. The output was invalid, since WGSL placed it at byte 12.
- Metal input: a structure converts to a number with the conversion operator for its address space, also as the argument of an overloaded method. The structure itself was passed, which the Metal compiler refuses.
- Metal input: `static_assert(sizeof(S) == 32)` and `alignof(S)` are checked for a structure with enumerations, bit-fields or array sizes from constants (`uint a[N]`), instead of being refused for targets other than Metal.
- HLSL input: a bit-field may have an enumeration as its type (`Kind kind : 5;`), which was refused.
- Metal: call the `operator++` and `operator--` of structures, before and after the operand, and their unary `operator*`.
- Metal output now computes binary32 `ilogb` from the input bits so a device that flushes subnormals can still return the correct exponent.
- Metal now runs the memory fence for a CUDA warp exchange outside a branch taken by only part of the threadgroup. Reads and writes stay on their original side of the barrier (#5482).
- Metal overloads that state their condition as `typename = enable_if_t<...>`, `typename enable_if<...>::type = 0` or `typename enable_if<..., T>::type` as the result are told apart as those with `enable_if_t<..., bool> = true` are.
- HLSL, GLSL and the other targets without templates now get the constants that an instantiated Metal template reads from its type, such as `numeric_limits<T>::digits` and `is_wide_v<T>`. They were refused as undeclared names.
- Metal input instantiates the templates that a member of a structure reaches through another template, and calls of templates by `::name`. PyTorch's `BinaryKernel.metal`, whose `igamma` calls `::erfc`, was refused.
- Metal output: tessellation evaluation shaders whose helper functions read or write stage variables, whose control points or patch constants hold structures, arrays or matrices, or that read `gl_PatchVerticesIn` without a control stage.
- Metal: `sample` and `gather` of integer `texturecube_array` textures take the cube they name; `sample` read it as a bias of the level of detail.
- Metal: sparse reads of depth textures (`depth2d<float>::sparse_sample` and `sparse_read`) translate, as those of colour textures do.
- Metal output: a depth texture keeps `min_lod_clamp`, and a read of a `depthcube_array` with a bias no longer compares with the bias.
- Slang output: level of detail queries on array textures, offsets when sampling integer textures, and comparisons with a gradient and an offset translate.
- Keep 8-bit and 16-bit elements at their declared width when passing shared arrays to Metal functions, including constructors that store a pointer into the array.
- Metal input: `is_wide<T>::value` of a type trait that derives from `metal::true_type`, `metal::false_type`, `metal::bool_constant` or `metal::integral_constant` is read wherever a value may stand. It was refused outside template constraints.
- Metal: templates given `unsigned int`, `signed char` or another type of two words translate where they convert to it, as in `T(1)` and `T{}`. They stopped with a syntax error.
- An empty list `T{}` of an 8-, 16- or 64-bit integer, `half` or `bfloat` is zero in every target. GLSL and SPIR-V output refused it, and Metal output held `ushort({})`. `ushort3{a, b, c}` works in WGSL output.
- Metal: enumerations declared in a structure or class template (`Light::Mode`, `enum class Kind : uchar`, unnamed enumerations of constants) and structures nested in others are declared in the output, with the right values and layouts.
- Metal: enumerators named through a namespace (`ops::Max`, `ops::Mode::Max`), enumerations of the same name in two namespaces, and `static constant constexpr` members with an enumerator's value keep their values.
- Metal functions with an unnamed reference to an array, such as `template <typename T, int N> constexpr int count(const constant T (&)[N])`, are now read. The parser stopped at the declarator.
- Metal input: a constructor may initialize the members of an unnamed structure or union (`Item(uint x) : a(x) {}`), which was refused as a base initializer.
- GLSL output: a brace list for a structure whose name GLSL reserves, such as one with two underscores, is written as its constructor instead of being refused.
- Metal methods that change their object can be called on an object without a name (`Sum(1).add(2)`), and chains of methods can start with one (`Sum(1).more(2).get()`).
- Metal matrices from nested braces (`float2x2 m = {{1, 2}, {3, 4}};`) have their columns in every target.
- Metal kernels that call a helper template with arguments of a type of their own, such as the integer positions of PyTorch's binary operators, no longer get an instance of it for every type of the kernel. An instance that nothing calls could stop the translation.
- Metal: read variable templates with any declared type, default arguments, partial and explicit specializations, and values that name other variable templates, such as `rank<T>` and `factorial<N>`. They were refused, or left as undeclared names.
- Metal: read `Rank<float3>::value` where a partial specialization `Rank<vec<T, N>>` gives the value.
- Evaluate casts of numbers in constant conditions, such as `if constexpr (int(2) > 1)`.
- Metal varyings link by name or `[[user(KEY)]]` even when a fragment input reorders, omits or nests fields, with keys such as `user(locn2_1)` retaining their location and component. CrossGL structures also link by name across targets.
- Slang output keeps the locations of an entry point's second input or output structure, a mesh shader's primitives included. slangc added them to those of the first. `[[user(KEY)]]` becomes the semantic `KEY`, where every such member had the semantic `user`.
- SPIR-V output numbers a mesh shader's outputs in the order of their declaration, with all columns of a matrix and the locations and components that the source states. It numbered them in the order of the first writes.
- Metal output groups the lanes of vector fields in HLSL initializer lists. Nested arrays, structure returns and mixed vector constructors now preserve their component boundaries.
- Metal now writes same-type CUDA and HIP references to native vector components directly, retaining address-space and mutability checks.
- Metal functions that take `packed_float3*` or another pointer to three-component vectors now translate when a call passes a cast of other memory, such as `load((device packed_float3*)(floats + 4), i)`. Every target but Metal refused the call.
- A Metal buffer of three-component vectors that the kernel or one of its functions also reads as scalars, with `(device float*)vertices`, now translates to HLSL, GLSL, SPIR-V, WGSL and Slang, which declare the buffer as scalars.
- Metal output of a Metal program keeps `volatile` on numbers that a function takes by value and on local ones, as in `safe_mod(volatile T x, U y)` of PyTorch. It was left out, although programs use it against wrong optimizations of Apple's compiler.
- Metal input: `packed_long2` to `packed_long4`, `packed_ulong2` to `packed_ulong4` and `packed_bfloat2` to `packed_bfloat4` are read as the packed vectors they are. Only the packed vectors of up to 32 bits and of `half` and `float` were known.
- Upload MLX arange starts and steps as reflected OpenGL uniform blocks for 8-bit and 16-bit integers and half precision. Preserve signed low bits and half encodings, and verify the padding in integer dispatch traces.
- Run fused MLX kernels with many outputs on OpenGL devices limited to 16 compute storage blocks. Each result retains its own bounds guard and logical readback.
- Keep the last update when MLX put_along_axis replaces one destination with different values on a native device.
- Keep adjacent halfwords in order when the portable MLX host views reversed, broadcast or strided singleton axes as a narrower dtype. Reject dtype views that extend beyond the backing allocation before dispatch.
- Allow wide MLX compiled kernels to run on OpenGL devices with 16 compute storage blocks by packing compatible read-only inputs and checking their uploaded values and offsets.
- Mojo now selects the scalar bit reinterpretation overload for numeric literals even when the shader also reinterprets vectors. This lets HLSL and WGSL mix signed scalar subtraction with integer vector negation.
- WGSL and Rust output write integer constants that leave their type as their value also at module scope, through named constants and in shifts, such as `const uint MASK = ~0u << 4;`. The compilers refused them as an overflow.
- Metal sources read an enumerator again behind the loop or the block that hides it with a local of the same name.
- Slang input reads `(x) - y` as a subtraction where `x` is a variable, a member or an enumerator, and HLSL input does so for `(E::A) - 1` and `(S::N) + 1`. Both were read as conversions and refused.
- SPIR-V output used the wrong variable after a `for (int v = 0; ...)`, or a `switch` whose case declares `v` without braces, when an outer variable or parameter has the same name: later reads and writes of the outer `v` went to the inner one.
- WGSL output of a function with a local variable that hides a parameter passed by reference was refused.
- `shadow.sample_compare(s, uv, reference, level(0), int2(1, 1))` in Metal was refused in HLSL, OpenGL, SPIR-V, WGSL and Slang output, which took the level for an offset.
- CrossGL sources may name vectors and matrices as other languages do: `int32_t2`, `float16_t3`, `uchar4`, `long3`, `vector<float, 3>` and `half2x2` work on every target. Slang's `c[0]` of a `float1` is its value, and a generic function with a `vector<T, N>` parameter takes a `float1`.
- OpenGL preserves source offsets for 8- and 16-bit constant buffer members and the members that follow them. HLSL avoids invalid `packoffset` declarations for vectors of 16-bit elements.
- OpenGL: constants of 8- and 16-bit integers are written without `bitfieldExtract`, which glslang refuses in a constant (`constant uchar L = uchar(300)`), and hold the value of their type (`constant uchar K = 300` is 44).
- The enumerators of 8- and 16-bit enumerations keep their names as constants, and conversions of literals to 8 and 16 bits are plain numbers: `t[Habitat_Snow]` instead of `t[(uint(uint(3)) & 255u)]`.
- OpenGL output rounds arithmetic on the result of `min`, `max`, `clamp`, `dot` and `ldexp` of half numbers to half precision, and SPIR-V and WGSL output accept `inversesqrt` of a half beside other halves.
- CrossGL and OpenCL input: the values of a brace list are converted to the 8- and 16-bit integers that they initialize (`int8 a[2] = {200, x};`) in HLSL, OpenGL and Metal output, which kept 200. CUDA and HIP output, whose compilers refuse such a list, has the conversion too.
- CUDA and HIP functions that differ only in a narrow integer, such as `f(unsigned char)` and `f(unsigned)`, keep their own names in Metal output, which wrote two functions with one signature. A call with an `unsigned char` or `unsigned short` takes the overload for `int`, as in C++, also in Metal and Slang output, which took the one for `unsigned`.
- Preserve binary16 bit patterns, including the sign and payload of a NaN, when emitting half bit casts for OpenGL, DirectX, Slang and Metal. Explicit numeric conversions still round before their bits are read.
- The conformance runner now discovers the native OpenGL or Direct3D constant-buffer binding in generated shaders that also declare a Vulkan push-constant block.
- HLSL fragment shaders using `GetAttributeAtVertex` keep the original vector and varying semantic when the vertex shader writes the same structure inside its output. A nested `SV_ShadingRate` written by the vertex shader is no longer silently replaced by a fixed rate.
- GLSL output enables the fragment barycentric extension for `pervertexEXT` inputs even when the shader only reads attributes at vertices and never requests barycentric weights.
- Visit nested CrossGL syntax containers beyond the Python recursion limit while preserving the order of shared siblings.
- Metal functions written for several types can use the constants of `numeric_limits<T>`, such as `digits`, in every target, also as template arguments and in `static_assert`. HLSL, OpenGL, SPIR-V, WGSL and Slang output refused them, and with them PyTorch's `UnaryKernel.metal`.
- OpenCL C output keeps volatile storage accesses through helpers and pointer aliases and emits `restrict` only on the original buffer bindings. Unsupported calls that would drop volatile accesses now report a diagnostic.
- OpenCL C preserves the const qualifier of array values passed through helpers, including those that write a private copy.
- OpenCL C to GLSL ES preserves single rounding for explicit binary32 `fma` calls on scalar and vector operands, including near cancellation and subnormal results.
- Keep global and local addresses through nested OpenCL C output arguments when all callers agree, including on devices without generic pointers.
- Translate double-precision CUDA and HIP sin, cos and sincos to OpenCL C with full-range reduction and separate rounding. Ordinary OpenCL C built-ins retain their native overloads.
- OpenCL integer image reads in helper functions now give the calling kernels matching signed or unsigned textures, including across multiple calls. Incompatible reads of one image are diagnosed.
- OpenCL C output accepts a pointer to read-only memory that is declared first and assigned later.
- OpenCL C output passes the address of a pointer to a function that may move it, such as `device float* thread& p` or the pointer member of a Metal structure. It passed the pointer itself, so the function used wrong memory.
- OpenCL C output keeps separate rounding in precise kernels and helpers, including explicit CUDA round-to-nearest products, while preserving fused multiply-add calls.
- Preserve the sign of zero and the NaN result of infinity times zero when GLSL or GLSL ES folds a binary32 product with an integer scale or zero literal from a source requiring IEEE arithmetic.
- OpenCL C output now names the global or local address space of scalar and vector output references when every call supplies the same kind of storage. These calls compile without the optional generic address space feature.
- Translate signed quotient outputs of remquo and HLSL vector reciprocal square roots to the matching OpenCL C overloads.
- OpenCL C output keeps overlapping union members at the same address and preserves the offsets and array stride of structures containing them.
- OpenGL output reads and writes a color attachment with fewer than four components (`float d [[color(1)]]`) in the same fragment function.
- OpenGL helper functions can read the images of a compute shader.
- OpenGL ES output converts numbers to `bfloat16`, as desktop OpenGL output does. It refused such programs.
- OpenGL output keeps a `break`, `continue` or `return` in a loop whose variable is declared before the loop, as in `for (k = 0; k < 4; k++) { if (k > 1) break; }`. It was left out, so the loop ran too long or never ended.
- Keep OpenGL tail calls in a loop when specializing overloaded helpers for storage buffers, including the MLX row and column reductions.
- Resolve overloaded OpenGL helpers that take a structured buffer as a pointer, even when one overload passes the pointer on to another.
- GLSL omits unreachable functions whose calls refer to omitted member functions, avoiding undeclared calls in the generated shader. Other overloads keep their own bodies.
- An assignment inside an expression or in the header of a loop, such as `x = (a[i] = next(i))`, keeps the source's order of index and value, and so do subscripts that depend on each other, such as `n[i][i++] = 5` from HLSL. A signed `a[i] += next(i)` no longer reads the element before the call that changes `i`.
- An assignment whose index and value depend on each other, such as `a[i++] = i`, keeps the order of the source language in every target: the index first in GLSL, Slang and WGSL, and the value first in the others.
- Arguments and indices that change one another keep the order of the source. `put(list[i], i++)` wrote the wrong element in WGSL, `grid[i][i++]` read the wrong one in SPIR-V, and HLSL, OpenGL and Slang lost some changes of `put(n, n++)`. CUDA and HIP references see what a later argument changes.
- Metal calls that pass two elements of one array by reference work for arrays of several lengths in one program, as in MLX's NAX attention. HLSL and GLSL output called a function made for another length before.
- Calls such as `grow(s, s.a)` and `rng.next(rng.state)` retain writes through overlapping Metal arguments in HLSL, GLSL, SPIR-V, WGSL, Slang, Rust and Mojo. This includes `const` references, pointers and references to the same object, and possibly equal array indices.
- WGSL output accepts a local variable with the name of an `inout` parameter.
- A local Metal reference such as `thread float& r = a[i]` keeps its element when `i` is changed later through another local reference. The element of the new `i` was read and written.
- Overloads that differ by an enumeration, such as `f(Mode)` and `f(int)`, stay separate functions in targets that write enumerations as numbers. GLSL output called `f(int)` for an enumerator, SPIR-V and WGSL output called one function for all of them, and Metal and HIP output declared a function twice.
- An overloaded function that calls the overload of one of its structure's members, such as `put(A v)` calling `put(v.position)`, is no longer refused as recursive. OpenGL output no longer writes an endless loop where a function ends with a call of another overload, as in `void put(int v) { put(float(v)); }`.
- A call that chooses between overloads finds the right one when it also passes structures by reference, as `scatter(color, frame, camera)` with `constant Frame& frame` does. SPIR-V output called the overload of another width, or was refused.
- Overloaded functions may have default values in CUDA, HIP, Metal, HLSL and Slang sources: `g(1.5f)` beside `g(int x)` and `g(float x, int n = 2)` calls the second function, where every target called the first one before. Overloads may also differ in a pointer parameter or only in the length of an array (`f(float m[2])` beside `f(float m[3])`, where WGSL output called the wrong one), or take a reference in CUDA and HIP sources for SPIR-V, and a function that ends with a call of another function of its name is no loop in GLSL output any more.
- CUDA, HIP and OpenCL sources read `(N) - 1` as a subtraction when `N` is a variable, a constant or an enumerator, and `(T)*p` and `(T)-x` as conversions when `T` is a type parameter of the template.
- Allow separate SPIR-V entry points of the same stage to reuse input and output locations declared inside each stage. Conflicts within one entry point still produce a diagnostic.
- A `static` local variable of a CUDA or HIP device function keeps its value between calls and is shared by every thread, as `static __device__` ones are. It was a new variable in each call.
- `f(*p, a)` with `thread S* p = &a;` gives both parameters one variable in every output. Vulkan, WGSL and Slang output worked on two copies, and Vulkan and WGSL refused `f(*p)` for a number.
- A block that declares another `a` no longer takes over what a pointer to the outer `a` stores. All outputs without pointers wrote `*p = 5` as `a = 5` there, for Metal, CUDA, HIP and OpenCL C input.
- A helper may read the bytes of two structures that have one name in nested blocks. Every output without pointers refused such a kernel.
- A function that returns one of several pointers, as in `if (i == 0) return a; return b;`, or a pointer to a constant table now translates to HLSL, GLSL, SPIR-V, WGSL, Slang and Rust. It was refused.
- `(i == 0 ? a : b)[1] = 2.0;` and `sum(i == 0 ? a : b, 4)` on two buffers now write and read the chosen one. HLSL, GLSL and WGSL output was invalid.
- A function of a header that returns a pointer and that the program never calls no longer makes HLSL output refuse the program.
- Metal functions of one name whose parameters differ only in the memory of a pointer or a reference, or in its `const`, such as `at(device const float*)` and `at(constant float*)`. Vulkan, WGSL and Slang output refused them, and HLSL and CUDA output defined one function twice.
- A number passed to one of several functions in HLSL output, as in `f(-1)` beside `f(int)` and `f(uint)`, was ambiguous for DXC, and so was a `bool`. Slang output passed 8-bit numbers to `f(uint)` where Metal calls `f(int)`.
- A constant local array passed to a pointer parameter was declared with `let` in WGSL output, which has no address.
- Keep a pointer to the caller's variable, field or array element when a CUDA, HIP or Metal helper assigns a reference's address to an output pointer.
- CUDA and HIP programs can ask for the size of a pointer to a template parameter, `sizeof(T*)`, and of a reference. HIP programs can use `sizeof` in the size of an array, `char rest[16 - sizeof(int)];`, and templates of both can use `sizeof(T)` there.
- Metal output now uses precise binary32 `sinpi` and `cospi` for portable calls and restores zero signs from integer bits. Explicit Metal math namespaces and native half calls retain their own implementations.
- GLSL, SPIR-V, Metal, Slang and Rust retain post-depth sample coverage requests, with diagnostics on HLSL and WGSL targets that cannot supply that mask. WGSL uses wgpu’s `@early_depth_test(force)` for early tests with storage writes, discards or depth outputs.
- HLSL output no longer rounds the product of a `double` and a `float` to 32 bits in precise functions. `sqrt`, `exp` and the other functions of doubles had only 7 correct digits.
- A parameter, local or structure field named like a numeric limit no longer hides the predefined value in unrelated functions or outside the local's block.
- Keep writes through a pointer to local bytes on the right variable when another block or loop declares a pointer with the same name.
- CUDA and HIP projects now report the initial value and binding of `__constant__` scalars with 32-bit literal defaults on Metal, DirectX, WGSL, OpenGL and Vulkan. Runtime fixtures can replace a value for one dispatch without affecting later runs.
- Fixed wrong values from Metal kernels that are templates and call a function template by its qualified name, such as `c10::metal::ceil_div(n, 4)` in PyTorch's attention kernels. In every target but Metal, the helper used the kernel's type for `T` instead of the type of its arguments, so an integer division became a division of `float`, `half` or `bfloat` values.
- GLSL's `textureQueryLod` on arrays of textures and on shadow samplers translates to HLSL, OpenGL, Metal and Slang, and so do offsets, projections and gradients on one-dimensional shadow samplers and integer textures. WGSL output takes gather offsets from a constant array, and refuses offsets on one-dimensional textures, which WGSL has not.
- Generating HLSL or Slang directly from a parsed CrossGL tree keeps a shader input distinct from an argument that hides its name, without adding parameters to the caller's tree.
- Metal ray shaders now select the leading components when converting a launch index or launch size to a scalar or a shorter vector. This also handles arithmetic on launch coordinates before conversion.
- HLSL and Slang files that hold several ray tracing shaders, as DXR libraries do, translate to one SPIR-V module, and `translate_entries` writes each shader as a GLSL file. HLSL output keeps the names of a library's shaders, by which a state object finds them, and WGSL output gives each hit and miss shader its own payload.
- Arithmetic on stage indices and ray values has the sign of the source language: GLSL's vertex, instance, view, sample, draw and hit indices are signed, most of HLSL's, Slang's, Metal's and WGSL's unsigned, where a translation used the target's sign. `float2 a = WorldRayOrigin();` no longer gives invalid code.
- CUDA and HIP helpers that forward a const reference to an address accessor preserve the original object, even across several calls.
- CUDA and HIP keep a caller's address when a helper returns `&s` for its `const T& s` parameter. Reading through the returned pointer now sees later changes to the object.
- Metal calls that change a variable they also pass by reference give the right values in every target: `mix(seed, next(seed))`, `const` references and `const` methods such as `rng.peek(rng.next())`, and pointers to variables. The argument that writes is evaluated before the call.
- WGSL output evaluates the operands before a comma expression first, and takes a `? :` whose branches have side effects as the value of a buffer element.
- Rust output preserves writes when a Metal function receives two references to the same variable. A comparison that uses a floating-point assignment also keeps the assigned type.
- CUDA and HIP use the converted scalar value in arithmetic, conditions, casts and returns that immediately read a reference accessor.
- CUDA and HIP callers can bind a returned reference address to an inferred pointer on targets that require a concrete storage type.
- Immediate CUDA and HIP reads of scalar reference addresses now use the converted value while its temporary is still alive.
- Metal output numbers the buffers, textures and samplers of each HLSL register space apart, in the order b, t, u, s of one space after the other, and `space0` no longer changes the numbers. OpenGL output gives `register(t0, space1)` and `register(u0, space1)` bindings of their own instead of refusing them.
- HLSL hull entry points preserve their own patch constants, barriers, SPIR-V winding and spacing even when they share a patch function. Incompatible domain shader input locations produce a diagnostic.
- Stores to an array element, a nested member's element or a vector component through a pointer that a structure holds (`view.items[k].level[1] |= 3`), and `++` and `--` of a member there, write the buffer in HLSL, OpenGL and Vulkan output. They assigned to the result of a function call.
- HLSL output records the binary16 storage of up to about 10,000 buffers in one file. MLX's `quantized_nax.metal` has 1,152 and was refused.
- Entry points in a single HLSL, Slang, WGSL or SPIR-V module can each bind a different resource to the same slot in Metal, SPIR-V, Slang and WGSL output. SPIR-V imports also distinguish buffers with the same name in different kernels.
- Integer `dot` products of vectors that a generic function returns are exact in WGSL and OpenGL, and translate to Vulkan and Rust. They were computed in 32-bit floats before.
- Metal, CUDA and HIP functions that search a buffer and return `&nodes[i]` or `nullptr` translate to HLSL, GLSL, SPIR-V, WGSL and Slang, also when a loop condition, `&&`, `||` or `?:` calls them. They were refused.
- A buffer pointer that walks a linked list until it is null (`p = next[p - nodes] < 0 ? nullptr : nodes + next[p - nodes]`), that starts as null and is set in a loop, or that a `for` header moves, translates to the same targets.
- `p = n++ < 2 ? a : b` with two buffers evaluates `n++` once in HLSL, GLSL, SPIR-V, WGSL and Slang. It ran once for each part of the pointer, so the program read the wrong element.
- A pointer that is set from a condition on itself (`p = p ? p + 1 : nodes`) reads its old value for all of its parts.
- Let runtime fixtures supply dispatch geometry when a generated artifact reports no reflected workgroups.
- Rust coverage calls CrossGL's positive difference function `fdim` for `Float::abs_sub`, keeping the original Rust method as the reference.
- Rust output broadcasts a scalar Boolean when a bitwise AND, OR or XOR combines it with a Boolean vector. Each operand is evaluated once.
- Rust output keeps the type of a variable after a loop or branch that declares another one with the same name.
- Rust compute probes no longer request unused ray tracing, atomic float and other optional Vulkan extensions when checking results on a device.
- Rust output keeps module constants distinct from parameters and local bindings, including names that collide after capitalization.
- Rust output converts enumerators where a program uses them as integers, as in `int k = Mode::FAST;`, and increments several components at once (`m[k].xy++`).
- The direct Rust code generator preserves the sign and precision of binary32 `expm1` and `log1p` near zero, including mixed vector lanes. Large positive `expm1` arguments retain precision up to the overflow boundary.
- Rust output converts the value saved by a prefix or postfix increment or decrement to the declared type while updating the original variable in its own type.
- Rust mesh shaders now write each line index pair as a single vector, including adjacent literal assignments to both components of the same line. This preserves lines on Vulkan drivers that lose separate component writes.
- Rust mesh shaders reuse the typed value previously written to a fixed output slot in straight-line code, avoiding invalid reads from write-only Vulkan outputs. A read without a known value produces a diagnostic.
- Rust now converts module-scope initializers to the declared type after integer promotion. Metal byte and short constants that wrap or use an earlier constant compile with their intended values.
- Rust output preserves negative zero when CUDA or HIP `hrint`, `rint` or `nearbyint` rounds a half or double between −0.5 and zero, including the halfway value.
- Rust storage image arrays now retain their texel format and binding. A read and a write through an array of `r32f` images use one declaration in GLSL ES (#5406).
- Keep a two-lane Rust task launch after both payload writes reconverge when Slang or HLSL declares the lane as an explicit group index.
- Two-lane task shaders can now write a literal to the matching element of a two-element payload array and launch after both lanes reconverge. This avoids blank Vulkan frames when the Rust bounds check would otherwise enclose the launch.
- Rust output now forwards a task shader's active `taskPayloadSharedEXT` record to mesh shaders when GLSL or SPIR-V supplies the payload implicitly. Standalone expression generation and tasks without a live payload still emit payload-free launches.
- Rust tessellation shaders now read the declared number of control points from HLSL input and output patches, including linked stages whose input and output counts differ.
- Rust output can map a typed scalar arithmetic expression over a numeric vector, including reads of surrounding scalar values. The Rust coverage probe now checks every component of glam's `Vec3::map`.
- A number shifted by a vector (`1 << uint2(a, b)`) fills every lane. SPIR-V and WGSL output was invalid, and OpenGL output was refused.
- GLSL, SPIR-V, WGSL, Slang and Metal link HLSL, Slang and CrossGL varyings by semantic, accounting for the locations occupied by matrices and arrays. This covers hull, domain and geometry shaders, `out` parameters and individual arguments.
- Exchange an array or a matrix in parts in OpenGL and WebGL output where the other stage reads single elements of it, since GLSL links variables of one type only.
- DirectX builds select Shader Model 6.7 for explicit comparison levels and 6.8 for comparison gradients or bias. Plain comparisons and level-zero sampling still work on older profiles.
- Translating chosen kernels of a Metal file to SPIR-V no longer fails with a duplicate resource binding when other kernels share an argument structure in the same buffer. WGSL, Slang and Rust output leave the block of the other kernels out.
- HLSL output of several Metal kernels that share a threadgroup array gives the array all of its memory when they read it through a pointer of another type, and declares the functions that do so for each kernel. The array had half of its size or less before.
- `__shared__` variables declared in CUDA's and HIP's device functions now translate to Metal, OpenCL C, WGSL and Mojo, where only a kernel or the module can declare them. The Metal output declared them in the function, which Metal does not allow, and the other three refused the program.
- Direct3D helpers operate on shared Metal `threadgroup` arrays and structures by reference, preventing one thread’s copy from overwriting other threads’ results in reductions. GLSL also accepts separate blocks declaring `threadgroup` arrays with the same name.
- CUDA and HIP sources may declare one name in several namespaces, name global members as `::name`, and use inline namespaces (HIP). `n::K` in a function with a local `K` names the member of the namespace, where the local was read before. Lambdas may call other lambdas, and a call passes the variables that the lambda captured. `for (auto& v : t) v += 1` writes to the elements of `t` when another block has an array `t` of another length, and a structure may derive from an alias of another one.
- A vertex shader that writes the structure whose members the pixel shader reads with `GetAttributeAtVertex` gives valid GLSL, SPIR-V and WGSL. Its outputs became arrays of three.
- HLSL and Slang output takes per-vertex arrays that the shader copies, passes to a function or indexes with a side effect.
- HLSL hull stages that share a tessellation factor helper now translate without a second attempt to lower the same call.
- GLSL `shared` variables with the null initializer `{ }` start as zeros in every target. Metal output made them constants, and the others refused them.
- `sign` of a floating-point number returns an integer in HLSL and Slang, so `sign(x) / 2` divided integers. The result is converted where its type matters.
- The result of `bitCount`, `findLSB` and `findMSB` is a signed integer in SPIR-V and Metal output, as in GLSL, so `findMSB(u) < 0` is true for zero. Metal's `popcount` of an unsigned number is read as unsigned.
- A signed `n[f(i)] += v` or `n[f(i)]++` that is a statement evaluates `f(i)` once in Metal, HLSL, Slang, Mojo, OpenCL and SPIR-V output. It ran twice when the program's function had the name of a built-in one, such as `select`, and was refused otherwise (#6551).
- HLSL's and Slang's `sincos(x, x, c)` and `sincos(next(), s, c)` read their operand once. Slang's `asuint(d, low, high)` of a double is translated.
- Preserve the unsigned results of Slang `countbits`, `firstbithigh` and `firstbitlow` inside expressions. Right shifts now fill with zeros even before the result reaches an unsigned variable.
- Preserve half-precision atomic results and device addresses when importing Slang. Keep the requested memory scope on native cooperative vector loads.
- Slang output takes GLSL's `interpolateAtOffset`.
- `beginInvocationInterlockNV` and `endInvocationInterlockNV` of OpenGL ES (GL_NV_fragment_shader_interlock) are read like their ARB forms.
- Keep the declared render target for each Slang fragment output parameter, including a single nonzero target and multiple color attachments.
- Slang output keeps the type of a local that hides a kernel's constant: beside `constant uint& scale`, the values of a `float scale` in a block were converted to integers, without an error.
- Slang input: a number that a matrix takes (`float2x3 m = 0;`, `m = x;`, `f(4)` for a matrix parameter, `return x;`, default members and arguments) fills all components, and a matrix of another element type is converted. SPIR-V, GLSL and WGSL output was invalid or refused.
- Preserve native `msad4` results in Slang and CrossGL programs targeting Slang while retaining Direct3D byte masks and windows for HLSL input.
- Slang import supports explicit sample counts such as `RWTexture2DMS<float4, 4>`, accesses like `image[location, sample]` and `Texture2DMS` indexing. It preserves the image’s `[format]` annotation.
- Slang output writes `!v` of an integer or floating-point vector as `!bool2(v)`, because slangc computes `~v` for the short form.
- An element of `mul(scalar, matrix)` in Slang sources no longer reads the transposed matrix, and `3.0h` keeps its 16 bits.
- Keep `continue` from running the rest of a single-pass loop when Slang compiles it to SPIR-V.
- Slang's `sizeof` and `alignof` of structures, truth values and type parameters have slangc's values, as signed integers.
- Slang fragment outputs convert signed stencil references to the unsigned word required by DXIL after signed calculations, including on early returns. Vulkan keeps its signed stencil built-in.
- Slang output keeps `k--` and `k++` inside an index as they are, where `t[k-- - 1]` was written as `t[--k - 1]` and read another element. It also writes a matrix column whose index is computed from integers.
- Preserve explicit storage image formats on Slang entry parameters so packed CUDA and HIP surface stores keep their texel size.
- Slang initializer lists, `S(a)` and `(S)a` give members the values that slangc gives them. `A v = {1, 2}` with a `float2` and an `int` member fills the vector with 1, members that the list leaves out keep their defaults, and lists for matrices and structures with matrices are translated.
- Preserve the first vertex in OpenGL, OpenGL ES and Vulkan vertex indices when Slang generates SPIR-V or GLSL. Direct3D vertex IDs still count from zero.
- Metal files that slangc writes translate: a structure that carries the program's buffers, textures and workgroup variables, whose members the functions now get as arguments of their own, `matrix<float,int(2),int(2)>`, address spaces and `const` behind a type, pointers to `array` objects and mesh payloads, `(atomic_int threadgroup*)(&cell)`, and barriers that also name `mem_threadgroup_imageblock`. HLSL and OpenGL output looked up such a buffer at run time for each access.
- OpenGL and HLSL output of an atomic function on `(atomic_int threadgroup*)(&cell)` compiles.
- `*(depth2d<float> thread*)(&t)`, with which slangc compares samples of an ordinary texture, declares `t` as a depth texture, and `gather` accepts `component(1)` for `component::y`.
- Metal ray queries, their parameters and intersectors may be used through a pointer, `(&query)->next()`, and passed as one. HLSL, WGSL and Slang output kept Metal's method names. `get_intersection_params()` and its getters are read, and `reset` takes the parameters that a function returns.
- `gather_compare` and `sample_compare` on a color texture, which Metal does not have, are refused with that reason. WGSL output was invalid.
- A call `f(c)` with an unsigned 8- or 16-bit `c` calls `f(int)` beside `f(uint)` again for Metal, CUDA, HIP and OpenCL input, as C++ says. For Slang input, `g(uint)` calls `g(int)` rather than `g(float)`, as slangc does.
- Results of 8- and 16-bit integers (`min(a, b) - 9`, `simd_max(a) << 2`, `s.v * s.v`) take part in Metal, CUDA, HIP and OpenCL arithmetic as `int`, and choose the overload that takes `int`. Some targets computed them in the small type or as unsigned numbers.
- Keep a single rounding for a scalar double multiply and add or subtract in CUDA and HIP expressions on Metal, WGSL and OpenGL ES. Explicitly rounded products stay separate.
- Keep distinct overloads and user-defined buffer and local names when computing double-precision values as integers on Metal, WGSL and OpenGL ES.
- Preserve binary64 NaN payloads and signed zeros in integer arithmetic on Metal, WGSL and OpenGL ES. Quiet signalling NaNs when rounding to an integer and preserve CUDA and HIP's distinct NaN sign behavior for absolute values.
- Report the combined workgroup storage of narrow tiles and software matrix scratch before shader compilation when a verified layout still exceeds 32 KiB after packing.
- Keep oversized software matrix products within 32 KiB by sharing scratch with synchronized float shuffles and packing verified narrow right-hand fragments.
- `narrow_buffer_layout="source"` preserves GLSL storage blocks containing 8- and 16-bit members in OpenGL, SPIR-V and WGSL. Swizzles of 16- and 32-bit vectors in the same structure read their own bytes.
- SPIR-V output evaluates the default of a specialization constant, such as `-3`, `int(3)` or `N * 2`. It accepted plain literals only.
- SPIR-V output takes buffer blocks whose arrays a specialization constant sizes, or a constant computed from one, in front of other members. The layout follows the default size, as GLSL defines it.
- WGSL output takes storage blocks that end in such an array.
- SPIR-V output tells a function of an array or of an output parameter apart from one of a value with the same name.
- SPIR-V now carries the exact bits of bfloat16 values through `WaveShuffleAndFillUp`, including the fill values in Metal prefix scans.
- SPIR-V modules that compare with a depth texture and give a bias, such as `OpImageSampleDrefImplicitLod` with `Bias`, are no longer refused.
- SPIR-V input: the members of an interface block that are flat, not perspective, centroid, sample or patch members keep their locations, also when only the block states one, and 64-bit vectors of three and four parts take two.
- SPIR-V output takes a vertex output member named `clip_position` or `clipPosition` for the clip position when no member states one, as the other targets do. It was a plain varying, and nothing was drawn.
- SPIR-V output compares signed numbers as signed when the result is stored in an unsigned variable, as in `uint v = (min(i, j) & -1) < k ? 1 : 0`.
- SPIR-V output takes a function's array result as the argument of a `constant` array parameter. A Metal kernel that passes an array of its constant structure to such a function was refused where the structure is read as words, as in PyTorch's `UpSample.metal`.
- A constant block of one kernel gets a name of its own in SPIR-V output when a buffer of another kernel in the file has its name. MLX's `conv.metal` was refused because a kernel read the other one's buffer.
- Read packed scalar indices from a buffer selected through a Metal argument buffer in SPIR-V output. Keep refusing views whose backing buffer or uses cannot be traced.
- Declare the matching SPIR-V capability when a non-uniform index selects a storage buffer, sampled image, storage image, input attachment or texel buffer. Indexing elements inside one buffer keeps the original descriptor requirements.
- SPIR-V output computes constants from enumerators: `enum { K = 7 }; constexpr int L = K - 8;` and arrays of such values were 0. A module-scope value that is no constant expression is refused instead of left out.
- Use the declared geometry input primitive or tessellation control output patch size when a module-level CrossGL helper reads per-vertex positions in SPIR-V.
- SPIR-V output converts the result of a function with a buffer or texture parameter to the type that the function returns. `uint scaled(device const float* p) { return p[0] * 2.5; }` gave `7.5` instead of `6` in `scaled(p) * 2`.
- Match control-point members by semantic in linked SPIR-V hull and domain shaders when the domain returns a single value. Reordered members now read the same per-vertex arrays written by the hull shader.
- Check subgroup participation through loops and helper calls in native Vulkan cooperative matrix profiles. Project translation retains the selected profile and identifies the controlling expression when participation cannot be verified.
- Preserve KHR and NV cooperative matrix types and their distinct operands through SPIR-V import and CrossGL serialization. Use `vulkan-cooperative-matrix` for native regeneration.
- Keep named GLSL mesh blocks intact on SPIR-V fragment inputs so nested fields match the structures the mesh stage writes. Preserve per-primitive frequency on fields with their own interpolation rules.
- SPIR-V output gives a constant whose value names another constant, as in `constant Pair TABLE[2] = {FIRST, {...}}`, that value. It was zero.
- SPIR-V ray tracing shaders can pass an `accelerationStructureEXT` scene to a helper that takes a `RaytracingAccelerationStructure`. Both spellings share one type, and the entry point lists the scene variable instead of a temporary handle.
- Preserve flat interpolation on SPIR-V fragment sample mask inputs. Output masks remain undecorated by interpolation qualifiers.
- SPIR-V output compared signed numbers as unsigned in `uint(i > (c ? j : 3) ? a : b)`, where the outer conversion decided the type of the literal.
- SPIR-V imports preserve specialization constants on stage input and output arrays. Structures built from those arrays now use matching types even when two constants share a default value.
- SPIR-V structure constructors now use the declared element type for array fields, including nested arrays of unsigned integers initialized with unsuffixed literals.
- A vector member or swizzle and a subscript of an assignment result now evaluate their indices only once in SPIR-V. Reading the result of a write selects the same element that was written.
- Metal and WGSL output split a stage input or output that is an array of arrays or an array of matrices into vectors, with the locations and semantics that GLSL and HLSL give the parts. The outputs did not compile.
- Metal output gives a structure of an HLSL structured or constant buffer that also passes between the stages a second declaration with the stage's attributes. The one of the buffer has packed members, and the stages had no position.
- HLSL semantics such as `ID`, `OUT`, `SHARED` and `CENTER` stay semantics. CrossGL read them as attributes, so Metal and GLSL output was refused or wrong.
- Metal output takes every form of HLSL's and GLSL's clip distances: vectors, several semantic indices, and fragment shaders that read them, which get user varyings. It refused them or gave a fragment function an input that Metal does not have.
- OpenGL output writes and reads HLSL's clip and cull distances that are parameters of the entry point, vectors and later semantic indices included. It wrote `gl_ClipDistance = clip`, which is no GLSL.
- Slang sources with `SV_VulkanVertexID` and `SV_VulkanInstanceID` are read, and Slang output names Vulkan's vertex and instance index so.
- WGSL output commits a ray query's hit at a distance that comes from a buffer.
- HLSL output returns arrays of arrays in a structure, and passes a function's array result to a structure's constructor.
- Slang output evaluates `noperspective` inputs at the centroid or sample with `EvaluateAttributeAtCentroid` and `EvaluateAttributeAtSample`, since slangc takes only one of the two qualifiers.
- GLSL output computes HLSL's `dot` of 64-bit integer vectors in integers.
- Mesh stages pass clip and cull distances in GLSL and SPIR-V output, and several mesh stages may share their output structures in WGSL output.
- Locals named `mul` in HLSL and Slang output, and `atan2` in Slang output, get another name where the output calls those functions.
- HLSL and Slang output give a fragment stage that takes and returns the same structure a copy of it for its inputs, with a type and parameter name distinct from the shader’s declarations.
- HLSL output interpolates `SV_Position` as `noperspective centroid` beside a conservative depth output, which dxc's validator requires.
- SPIR-V output gives a uniform structure that arrays also hold a block type of its own.
- Variables and functions named `match` or `let` translate from Metal and other languages. `match += 1.0f;` and `let(x, 2);` were read as CrossGL statements and refused.
- HLSL and Slang fragment shaders that export a stencil reference now request the required SPIR-V stencil replacement mode when targeting Vulkan.
- A Metal or CrossGL store used as a value, `x = (o[1] = 2.0) * 3.0`, stores what it should: HLSL and OpenGL output stored the product, and SPIR-V and WGSL output refused it. A condition that stores a constant, `if (n[0] = 8)`, keeps the store in HLSL, OpenGL and SPIR-V output, and the value of a stored byte drops its other bits in HLSL.
- Keep shader expressions and pattern fields in structural walks even when their Python value is false or cannot be used as a condition.
- Structure assertions now check earlier static integer constants in their own scope. A same-named global can no longer make a false assertion pass.
- Geometry shaders whose vertices hold structures, arrays or matrices are translated to GLSL, SPIR-V and Rust, which refused them, and Metal output gives each innermost member a varying of its own. Hull and domain shaders may have structures in their control points and patch constants too.
- A hull shader names its patch-constant function correctly when that function gets another name, for example because a patch constant has the same one. HLSL, GLSL and SPIR-V output refused such a program.
- Rust output declares a per-vertex input that is an array as `[[Vec4; 2]; 3]`, with the vertices outside. It had the sizes the other way round.
- Structures named like a type of the target apart from the case, such as `Vec`, `Int`, `Char` or `Texture2d`, keep their members in WGSL, SPIR-V, HLSL and GLSL.
- `grid[i][i++]` from HLSL reads and writes the element that DXC selects, which evaluates the last index of an array first, and `m[i][i++]` of an HLSL or Slang matrix evaluates the row first. Steps of such places are translated for CUDA, HIP and Slang.
- HLSL and Slang output ran the subscript of a GLSL buffer element once for each member it stored, so `list[atomicAdd(count, 1u)] = item` counted several times and scattered the item. A subscript with side effects now runs once in every target, for structures, matrices, compound assignments, steps, whole arrays and `inout` arguments, on buffers, group memory and locals.
- Functions that take local tables of different lengths as pointers, or tables declared without a length (`constexpr float table[] = {...}`), translate to HLSL, GLSL, WGSL, Slang, Rust and SPIR-V. A pointer into a constant local array no longer gives HLSL, GLSL and WGSL output that compilers reject.
- Templates that take a buffer of their type, as `T first(RWStructuredBuffer<T> b)`, are translated to every target. Slang's `Load<T>`, `Store<T>`, `__intCast<T>` and `__realCast<T>` work in generic functions.
- A GLSL tessellation control shader with three output points that sets all six levels becomes a triangle hull in HLSL and Slang output when it is translated without its evaluation shader. It became a quad hull.
- Metal output passes `data[uint(i)]` to an `inout` parameter. It refused an index that calls a conversion or a math function.
- Metal output writes a triangle hull shader whose `SV_TessFactor` and `SV_InsideTessFactor` arrays have a quad's sizes, as Vulkan allows.
- Give invocation zero sole responsibility for the shared levels and patch values in tessellation control probes. Every invocation still writes its own control point.
- `get_width()` of a Metal `texture_buffer` no longer asks for a mip level, which GLSL, HLSL and Metal output refused.
- Check declarations and follow calls in custom CrossGL syntax trees even when a type, a block or a callee has a false or undefined Python truth value.
- A Metal file that calls a macro nothing defines at namespace scope, `make_kernels(add, float)`, is refused with the name and place of the macro. What the macro declares was left out without a word before, or `instantiate_kernel(...)` was read as MLX defines it.
- Kernels such as Candle's stream-K fixup keep their early returns when a whole workgroup exits before a barrier on another path. This avoids unnecessary masks and restores strided writes on lavapipe.
- A structure that a kernel has both as a `constant` reference and in a buffer is valid GLSL: the uniform block has a name of its own, and a conditional that chooses the block builds the structure from its members.
- Lists of structures that are read from `constant` references, such as `F t[2] = { f, f }`, keep one structure for each element in HLSL, GLSL and WGSL output, which took each for a first member.
- Slang output copies a `constant` structure that is only read as a whole, where the translation ended in a `RecursionError`.
- Keep writes to neighboring byte and halfword lanes of a buffer union from overwriting one another. Direct copies between half lanes retain their stored bits.
- Threads that write different components of a `uchar4` in a union, or different parts of a union in threadgroup memory, no longer lose each other's writes in the targets that store unions as words. Several components can be written at once (`u.bytes.xy = v`).
- HLSL, GLSL, SPIR-V, WGSL, Slang, Rust and Mojo handle unions with 64-bit members, explicit initializers and alignments smaller than the union size, including copies across function calls. GLSL also passes unions by reference.
- Metal, HLSL, Slang, CUDA, HIP and OpenCL input refuse a quoted `#include` whose header cannot be found and name the header, the file and the line. They used to drop the directive and report success. `#include CONFIG_HEADER`, where a macro names the header, now reads that header, which was dropped as well (#4340).
- Results of library functions keep the sign of the source language in later arithmetic: Metal's texture sizes and OpenCL's `abs` are unsigned, Slang's `sign` is an integer, and HLSL's `1 << count` is unsigned when `count` is.
- `abs` and `sign` of unsigned integers, which HLSL accepts, are written for the targets that have neither. SPIR-V output returned -1 for the `sign` of numbers above 2147483647.
- CUDA and HIP read a value in parentheses before an operator as a value: `(N) - 1`, `(Config::Size) * n`, `(items[1]) - x`. When `N` is a constant with a capital letter or a qualified name, these were casts, and the import failed or gave a call of `N`. `(T) -x` with a template parameter `T` is a cast in CUDA.
- A pointer to the components of a local Metal vector (`(thread float*)&vector`) can be passed on and stepped in HLSL, GLSL, WGSL and Rust output, and kernels that open the `mpp::tensor_ops` namespace no longer leave Apple's header in the output. MLX's NAX kernels for attention, matrix products, quantized products and gated delta updates translate to HLSL, GLSL and SPIR-V.
- Initialize private vectors such as `f16vec2` and the globals that depend on them in declaration order when their values call shader functions. This keeps generated HLSL from calling a helper before its declaration.
- HLSL and Slang `mul(a, b)` on two vectors computes a dot product. This includes HLSL operands obtained from texture samples, swizzles of computed values and rows of computed matrices.
- CUDA and HIP union fields keep their volatile access qualifier in CUDA, HIP and Metal output. Targets that cannot preserve these shared accesses report a diagnostic.
- OpenGL output accepts `volatile` on a parameter that is passed by value, as in the `safe_mod(volatile T x, U y)` of PyTorch's kernels.
- GLSL and OpenCL C output accepts functions that take a `volatile` number by value, as PyTorch's `safe_mod` does, and OpenCL C output accepts `volatile` locals. Both were refused.
- Vulkan compute readbacks now enable the supported derivative group modes for both quad reads and derivatives on devices advertising VK_KHR_compute_shader_derivatives.
- Require fresh Vulkan draw results on replay while preserving separate graphics link checks.
- Detect reversed isoline coordinates on Vulkan with a second draw that emits one line on the first patch. Keep the original two-line comparison and require every pixel and guard on both draws.
- Allow CUDA warp shuffles in HLSL loops controlled by a workgroup ID while keeping lane-dependent bounds and shadowed inputs subject to convergence checks.
- Warp shuffles and synchronization no longer use workgroup barriers when a helper can change a loop bound or its buffer index differently in each warp.
- HLSL output of `if (simd_sum(x))`, `!quad_broadcast(x, 1)`, `bool any = WaveActiveMax(x)` and other uses of a wave operation's number as a condition compares it with zero. Such programs were refused.
- WGSL output of a vote on a comparison of vectors, `simd_all(all(a == b))`, was refused.
- WGSL output of `q.commit_bounding_box_intersection(distances[i])` compiles. naga does not evaluate an operand there that reads a buffer.
- WebGL 2 now selects structures without using a forbidden structure-valued ternary. Nested selections evaluate the condition once and run only the selected branch.
- WebGL 2 can now translate vertex shaders that share an unused acceleration structure binding with a ray-query shader. Shaders that read the handle still receive the ray-query diagnostic.
- Variables named `storage`, `workgroup`, `uniform`, `private` or `function` get another name in WGSL, where they hid the address space of the same name.
- WGSL output converts the result of `isnan`, `isinf`, `isfinite`, `signbit`, `any` and `all` where a Metal shader keeps it in a number. The output did not compile.
- WGSL output converts a literal such as `1u` in a vector of floats, `vec2(n, 1u)`, which was invalid.
- WGSL fragment outputs now read the final word of a one-element sample mask array. This preserves Rust sample mask writes and signed inout masks on early returns.
- WGSL output accepts constants that are infinite or no number, such as `const float FAR = 1.0 / 0.0;` or Metal's `constant float FAR = INFINITY;`. WGSL compilers refused the shader.
- WGSL preserves infinities and NaNs from constant divisions when the shader declares its own `INFINITY`, `NAN`, bit-cast functions or names used by the runtime helper.
- WGSL output is valid for a kernel that reads the lane number itself and in a helper function, as `simd_is_first()` does.
- WGSL mesh shaders now provide a single local invocation index for both workgroup initialization and mesh export. This avoids duplicate Vulkan built-in inputs when Naga compiles a mesh stage that only reads the thread ID.
- WGSL reads two-row matrices inside uniform structures at the declared column offsets when targeting SPIR-V, including columns selected at runtime.
- WGSL output reads a variable before a later operand or argument changes it, as in `--k * 10 + k--` and `f(k, k++)`.
- WGSL retains source evaluation order in expressions like `v + bump(s.x)` when `bump` modifies a value read by an earlier operand. Calls with side effects also work in `?:`, `&&`, `||` and `for` updates.
- WGSL output passes two elements of one array to `inout` parameters, as in `swap(t[i], t[j])`, through copies. It also evaluates the condition of `next() > 5 ? 1 : count` before it reads `count`.
- WGSL output reads and assigns whole arrays of a stage structure, `o.uv = v.uv` with `float2 uv[2] : TEXCOORD0`, passes them to functions, and builds such a structure, also one with a matrix, `O o = (O)0`. It named members that its structure does not have.
- WGSL output accepts a member or an element as the second argument of `modf` and `frexp`, `modf(x, parts.whole)`.
- WGSL lane queries, first-lane votes and dynamic quad reads now use the entry parameter shared with helper functions. This fixes undefined subgroup identifiers in shaders that also rotate values between lanes.
- WGSL keeps invocations participating in loop barriers after their own work finishes, including when iteration counts differ or individual invocations use `continue` or `break`. This supports llama.cpp attention, `ssm`, `solve_tri` and `rwkv_wkv` kernels and MLX quantized products.
- A branch that only some invocations take may hold a barrier in more than one of its arms, call a function with one, or compute the length of a loop with one. CUDA's warp shuffles in two branches use this in every target.
- A branch that reaches a barrier and then returns no longer keeps the barrier away from the other invocations of the workgroup, which was an error in WGSL and undefined elsewhere.
- WGSL output preserves operand order and conditional updates inside subgroup operations while keeping the subgroup call outside the branches.
- Arrays of arrays, of half numbers and of row-major matrices in buffers and constant buffers can be read, written, copied and passed to functions as one value. HLSL output no longer swaps the rows and columns of a row-major matrix that stands beside half numbers in a structure.
- SPIR-V output no longer cuts the texels of `RWTexture2D<uint64_t>` to 32 bits.
- `OpAtomicUMax` and its relatives on 64-bit memory are read from SPIR-V instead of being refused.
- Sums, products, minima, maxima and scans of 64-bit integers over a subgroup work in Metal, WGSL and OpenGL output, whose own functions take 32-bit integers. Metal and OpenGL output called a function that does not exist, and WGSL output refused the program.
- Preserve half-precision NaN signs and payloads when CUDA, HIP or GLSL kernels reinterpret 16-bit values in SPIR-V and WGSL output.
- OpenGL and DirectX preserve aligned float32 reads and writes through aggregate pointers to half and bfloat16 workgroup tiles. Both views share the original storage, including when the narrower lanes carry NaN payloads.
- The values of a structure literal are evaluated in the order in which they are written: `Pair { b: step(&mut v), a: v }` reads `v` after the step. Every target but Rust read it before, and HLSL refused some of these literals.

---

## [3.11.0] - 2026-12-28

The [full 3.11.0 notes](https://github.com/CrossGL/crosstl/blob/d184c60a879f6d98d342c1708d036e9ac60d95bb/CHANGELOG.md#3110---2026-12-28) describe each of the release's 503 changes.

### Breaking Changes

- Host code that fills the `__constant__` memory of CUDA and HIP kernels may need a change. Its arrays and structures are now read at C's offsets: copy the C data unchanged instead of padding it. In HLSL, GLSL, SPIR-V, Slang, Metal, OpenCL C and Rust output, the elements of `__constant__ float weights[4]` were 16 bytes apart and are 4 bytes apart now. Arrays of `float3` step 12 bytes instead of 16, in WGSL output too. SPIR-V output that reads doubles from this memory may need Vulkan's `scalarBlockLayout` feature.
- Some resources bind differently. Metal's `constant array<T, N>&` and `constant T (&)[N]` arguments are read-only storage buffers in SPIR-V, WGSL, GLSL and Slang output, with the source's stride, where they were uniform buffers. A uniform of a Rust shader that holds one value, such as `view_proj: &Mat4`, is a uniform block with the source's binding, where GLSL and HLSL output had a loose uniform. Vulkan GLSL from Rust declares images and samplers separately, as the source does.
- WGSL output reads a `bfloat` constant of a Metal kernel from the 2 bytes that Metal's host writes. It read a 32-bit float.
- A Mojo structure with a three-lane SIMD field that is passed by value has other offsets in every output but CUDA, HIP and Mojo. After `a: Float32`, the field `dir: SIMD[DType.float32, 3]` is at byte 4 instead of 16, and `scale: Float32` and `n: Int32` follow at bytes 16 and 20. A structure like this that is also the element of a buffer is refused.
- OpenCL C output needs OpenCL C 2.0 or later for 32-bit atomics on global buffers. `gles` output of desktop GLSL with samplers or uniforms is `#version 310 es` and has bindings; `webgl` output stays at `#version 300 es`.
- CrossGL source that assigns or passes a vector to a type with fewer components is refused. Name the components, as in `v.xy`.

### Added

- CUDA and HIP kernels may take structures that hold pointers; each pointer becomes a buffer bound after the others. Template template parameters, `<type_traits>`, member template packs, `typeof`, statement expressions and loops over brace lists are read. Warp shuffles, votes and reductions with the mask `0xffffffff` translate when the host chooses the block size.
- Metal input reads pointers held in buffer arrays, helpers that set their caller's pointers through a reference, `is_null_texture`, and functions passed as template arguments. More of PyTorch's Metal kernel files translate to valid WGSL and Slang. The source option `linked_sources` names the other files of a Metal library.
- Kernels that ask whether a buffer is null translate to HLSL, GLSL, SPIR-V, WGSL, Slang and Rust. The host answers with a boolean constant named after the kernel and the buffer, such as `fill_info_is_null`.
- Cooperative vectors of Slang, GLSL and SPIR-V and long vectors of HLSL, GLSL and SPIR-V are read. Every output writes them as arrays with loops. The hit objects of shader execution reordering are read, and written in HLSL, GLSL, SPIR-V and Slang.
- Rust input reads iterators with closures, local closures, `const fn`, structures with constant and type parameters, trait defaults, structure updates and about 60 more integer methods.
- OpenCL C output writes device queues, pipes, `printf`, program-scope variables and 64-bit atomics. From Metal and OpenCL C it calls the native functions for saturating sums and high products, and for bit reversal, insertion and extraction of up to 32 bits where the device has them.
- Mojo input reads structures and functions with compile-time parameters. Mojo output writes HLSL's append buffers and structured buffers with counters.
- GLSL ES output writes 64-bit integers as pairs of words, as WGSL and WebGL output do.
- `erf`, `cbrt`, `hypot`, `log10` and similar functions of `double` operands translate from CUDA to HLSL, GLSL, SPIR-V, Slang and Rust. Atomic additions to doubles translate to the same targets.
- `crosstl.check(source)` checks CrossGL text without generating a shader.

### Improved

- HLSL and Slang output unrolls the loops that a Metal or CUDA program marks only while the copies stay small. 3.10.0 unrolled all of them, which made some of MLX's matrix product kernels twice as large in DXIL and slower to compile.
- Metal files with many kernels translate faster. `translate_entries` and `translate_artifacts` take `max_workers` to generate GLSL in several processes.

### Fixed

- 353 fixes across all languages. Many correct results that were wrong without an error: `inverse` of small matrices in HLSL and Metal output, which gave the identity, buffer pointers that a loop moves in SPIR-V output, the offset of a pointer that a Metal function returns, `double` constants and functions that were computed in 32 bits, comparisons after `&`, `^` and `|` in Rust and Mojo input, and the changes that a Mojo function makes to a `mut` parameter.
- Some output needs more from the host. GLSL output takes the length of a Metal array of buffers that has none in the source from a macro such as `CROSSGL_BUFFERS_TABLES_DATA`, and it needs 64-bit integer atomics for atomics on doubles. Metal output binds arrays of more than 16 samplers or 128 textures through an argument buffer.
- More programs that used to translate to wrong or invalid code are refused with an error, such as calls to undeclared functions whose names start with `__`, and shaders from SPIR-V that read `gl_DeviceIndex` for WGSL, Metal, CUDA and HIP.

---

## [3.10.0] - 2026-12-25

The [full 3.10.0 notes](https://github.com/CrossGL/crosstl/blob/582ee26765ddace6fd0ffa537411637053623174/CHANGELOG.md#3100---2026-12-25) describe each of the release's 639 changes.

### Breaking Changes

- Host code that fills structures by byte offset may need a change. CUDA and HIP kernel arguments that are structures, `float3` or `bool` are now read at C's offsets in SPIR-V, DirectX, Metal, OpenGL, WGSL, Slang and Rust output: copy the C structure unchanged instead of padding it. For `(float scale, Params p, float3 tint, int n)` with `struct Params { float3 origin; float3 step; int wrap; }`, the SPIR-V offsets were 0, 16, 64 and 80 and are 0, 4, 32 and 44. Kernels that take only `int`, `uint` and `float` values do not change. In DirectX output of HIP, a `bool` passed on its own still takes four bytes.
- Structures in Rust storage buffers, uniforms and push constants are read at rust-gpu's offsets, without std430 or std140 padding. `#[repr(C)] struct P { a: f32, v: Vec3, b: f32 }` took 32 bytes and takes 20.
- Other layouts now match the source compiler: HLSL's minimum-precision types take 32 bits in buffers, GLSL's `layout(scalar)` arrays of `vec3` step 12 bytes, 8- and 16-bit members of uniform blocks are read at their own offsets in SPIR-V, WGSL and Slang output, and arrays of structured buffers follow std430 in HLSL output.
- Some resources bind differently. In SPIR-V and WGSL output, loose HLSL constants are in a constant buffer `Globals` and loose Slang uniforms in a block `GlobalParams`; they always read zero before. HLSL output reads a Metal `constant T&` argument over 64 KB from a `t` register. Constant buffers and other resources of a Slang module take the bindings `slangc` gives them.

### Added

- Metal input translates lambdas, structures with operators of their own, and pointers that are null, choose between buffers or are swapped. Fragment functions that read colour attachments translate to HLSL, GLSL, GLSL ES, SPIR-V and Slang. MLX's matrix product, convolution and attention kernels translate to HLSL and GLSL without project options; they need subgroups of 32 lanes.
- CUDA and HIP input reads class templates, parameter packs, lambdas, structured bindings, bit-fields, nested and derived structures, kernel templates, `std::array`, the half-precision library and the complex numbers of `cuComplex.h`.
- Rust input reads tuples, `Option`, `Result` and enumerations with data, unions, operators, glam's affine transforms, ray queries, and mesh, geometry, tessellation and ray tracing stages. Rust output writes the same stages, 8-, 16- and 64-bit vectors, and matrices with different numbers of rows and columns.
- Slang input reads interface values, functions passed as arguments, variadic generics, error handling, classes, parameter blocks, device pointers and automatic differentiation.
- SPIR-V input accepts binary modules (`.spv`, `.spirv`). GLSL and SPIR-V input read cooperative matrices, and GLSL input reads subroutines, atomic counters and rectangle textures.
- Buffer references and other pointers into device memory translate from GLSL, HLSL, SPIR-V and Slang to SPIR-V, Slang, Vulkan GLSL, Metal, CUDA, HIP and OpenCL C.
- `bfloat16` values translate to WGSL, Slang, CUDA, HIP, OpenCL C, Rust and Mojo, which used to refuse them. Shader Model 6.6 descriptor heaps are read from HLSL and Slang.
- WGSL output writes 64-bit integers as pairs of words. With wgpu's extensions it writes ray queries, mesh and task stages, and ray generation, miss, and hit shaders that do not read hit attributes. WebGL output writes storage buffers that a shader only reads, texture gathers and 64-bit integers.
- OpenCL C input reads vectors of 8 and 16 components. OpenCL C output writes textures, images and samplers, and takes kernels whose entry takes buffers as parameters, as Metal and rust-gpu kernels do. Cube textures and comparison samplers are still refused.
- Mojo output samples and stores textures with filtering, address modes and mip levels. Mojo input reads `LayoutTensor`.
- `cbrt`, `expm1`, `log1p`, `erf`, `lgamma`, `tgamma`, `hypot`, `remainder` and similar functions translate to every target, with a definition where a language lacks them.

### Improved

- Large Metal, CUDA and GLSL programs, such as files with a hundred kernels, translate faster.
- GLSL output that limits the level of detail of a sample no longer needs `GL_ARB_sparse_texture_clamp`, except for samples with an offset and most depth comparisons.

### Fixed

- 430 fixes across all languages. Many correct results that were wrong without an error: 8- and 16-bit unsigned arithmetic, which C computes in `int`, byte addresses in SPIR-V output, views of buffers as vectors of 8- and 16-bit elements in HLSL and GLSL output, writes through `device T&` parameters, and Metal kernels in one file that name their constants alike.
- Some output needs a value from the host. Metal output reads the length of a storage block's runtime array from a buffer named in its `crosstl-buffer-sizes` header, OpenCL C output reads a buffer's length from an argument `<buffer>_length`, and GLSL output takes the size of a Metal threadgroup argument from a macro.
- More programs that used to translate to wrong or invalid code are refused with an error, such as CUDA buffers of packed structures that no layout reproduces.

---

## [3.9.2] - 2026-12-24

The [full 3.9.2 notes](https://github.com/CrossGL/crosstl/blob/5ccbd8a1322a4bae58c3460ff478a07bcc3eb0d2/CHANGELOG.md#392---2026-12-24) describe each of the release's 329 changes.

### Added

- Metal input translates `intersector` and `intersection_query` to inline ray queries, and Metal output writes inline ray queries of the other languages. `simdgroup_matrix` types and functions translate to every target but OpenCL C.
- Metal unions in device and constant buffers translate to HLSL and GLSL with the bytes Metal gives them. Argument buffers may hold nested structures and arrays of buffer pointers. `threadgroup` pointer arguments whose size the host sets translate to HLSL, SPIR-V, WGSL and Slang. Tile functions with imageblocks translate back to Metal; other targets refuse them.
- The fixed-width integer functions of Metal and OpenCL C, such as `addsat`, `mulhi` and `rotate`, and HLSL's `lit`, `dot2add`, `msad4` and `D3DCOLORtoUBYTE4` translate to the other languages. Many built-ins that a target lacks are now defined in its output instead of refused.
- HLSL input instantiates more HLSL 2021 templates: alias templates, vector and matrix sizes, static members, partial specializations and member function templates. HLSL output accepts per-vertex fragment inputs and workgroup sizes set by a specialization constant.
- GLSL output accepts pointers to another element type into buffers, functions that sample a texture through several samplers, and texture arrays without a length. WebGL output accepts `half` values and the bit, packing and exponent functions that GLSL ES 3.00 lacks. GLSL input reads the bit casts and packing functions of 16- and 64-bit values.
- WGSL input reads modules with several entry points of one stage, pointers to storage and workgroup memory, and storage buffers that hold a structure. WGSL output accepts `match` and enumerations whose variants carry data.
- Slang output writes GLSL and SPIR-V tessellation stages, and `exp`, `log`, `pow` and the trigonometric functions of `double` values. HLSL's `dx::MaybeReorderThread(hint, bits)` translates to GLSL, SPIR-V and Slang.
- Rust output takes kernels whose host chooses the workgroup size, plain kernel values, textures and samplers passed as parameters, and buffers whose layout rust-gpu does not reproduce. Rust input reads glam's quaternions, about 340 more of its functions, and many functions of `spirv_std::arch`.
- OpenCL C output takes compute entries with built-in inputs, so HLSL, Slang and WGSL kernels translate to it, and writes vectors of booleans. It still refuses kernels whose entry takes buffers as parameters, as Metal and rust-gpu kernels do. OpenCL C input imports `vloadn`, `vstoren` and many more integer and conversion functions.
- Mojo input imports the functions of `std.bit`, `std.math` and `std.atomic` and the methods of `SIMD` values. Mojo output binds buffers that Mojo would lay out differently.
- WGSL artifacts run in runtime tests with the optional `wgpu` package (`pip install "crosstl[webgpu-runtime]"`), and native compute runs have a deadline of 120 seconds for each operation, set with `--native-runtime-timeout`.
- HIP and OpenCL import errors name the file, line and column, and `crosstl translate --diagnostics-format json` prints parse errors for tools. `--narrow-buffer-layout source` keeps 8- and 16-bit buffer values at the source's byte offsets in GLSL output.

### Improved

- HLSL output keeps typed structured buffers, with declared padding, for Metal and std430 elements that HLSL would lay out differently. It used to write `uint` words.
- `crosstl.translate` writes 64-bit subscripts in OpenGL output when it cannot prove their range; pass `index_ranges="proved"` to refuse them as before.
- GLSL, HLSL and Metal output write Slang pointers as indices, also in helper functions, and GLSL ES and WebGL output declare one-dimensional textures as two-dimensional ones of height one.

### Fixed

- 246 fixes, mainly to WGSL, GLSL, Slang, SPIR-V, HLSL, Rust and Mojo output and to Metal and HLSL input. Many correct results that were wrong without an error: the offsets of constant and storage buffer members, compound assignments between integers and floats, array parameters that a CUDA, HIP or OpenCL C function writes, one component of a shared vector written by several threads, half-precision matrices, and gathers with four offsets.
- Some resource bindings change, so check host code that sets them by number. WGSL output no longer declares an extra sampler for a texture read with its own sampler, and the bindings after it move down. Slang output keeps the binding numbers of a Metal entry point. HLSL output declares a uniform with a binding as a constant buffer with that register.
- More programs that used to translate to invalid code are refused with a typed error, such as built-in values that WGSL, Slang or Mojo cannot provide, and GLSL buffer references in every target but GLSL.

---

## [3.9.1] - 2026-12-22

The [full 3.9.1 notes](https://github.com/CrossGL/crosstl/blob/e4b234eac5b53d30571dfdcfe039af4c1d933996/CHANGELOG.md#391---2026-12-22) describe each of the release's 142 changes.

### Added

- CrossTL writes OpenCL C 3.0 compute kernels (`--backend opencl`, or a `.cl` output file), from CUDA, HIP, OpenCL C and CrossGL sources. This first version refuses graphics stages, textures, matrices and kernels imported from Metal, HLSL and WGSL. OpenCL C input imports many more integer, relational, sub-group and work-group built-ins, and helper functions that take pointers.
- GLSL, SPIR-V and HLSL output compute `sin`, `cos`, `tan`, their inverses, the hyperbolic functions and `round` of `double` values in binary64, as CUDA, HIP and OpenCL C programs call them.
- `sinpi`, `cospi`, `fdim`, `nextafter`, `ilogb` and `copysign` translate to every target but OpenCL C, and to Slang except for `sinpi` and `cospi`.
- HLSL output writes GLSL and SPIR-V tessellation stages as hull and domain shaders, and Metal output writes HLSL-form hull stages as compute kernels.
- Rust output writes geometry, mesh, task, tessellation and ray-tracing stages for rust-gpu, as well as byte-address buffers, 64-bit integers and `debug_printf!`. Rust input imports the resources of rust-gpu entry points and glam's matrix and vector API, and Mojo input imports GPU kernels that take `UnsafePointer` buffers.
- Metal input lowers MetalPerformancePrimitives `matmul2d`. `translate-project` translates Metal kernels whose threadgroup size the host picks at dispatch, and Metal output compares `float` atomics bit for bit.
- CUDA and HIP input accept cooperative-group block and tile parameters of device functions. CUDA and HIP output store to images whose view decides the texel format.
- SPIR-V output writes one chosen entry point (`entry_point=`), and SPIR-V and Slang output lower atomic thread fences.

### Improved

- GLSL output declares the lowest `#version` that expresses the program, from 3.30 core up, instead of starting at 4.50. A source's own `#version` is still kept.
- Long and deeply nested expressions translate much faster: a sum of 120 terms takes 0.6 s in GLSL output instead of 4.9 s, with unchanged output. CUDA and HIP sources tokenize about nine times faster.
- HLSL output's software subgroups accept strided loops that start from a uniform value plus the subgroup index.
- The README and the PyPI page link to the current documentation.

### Fixed

- 111 fixes, mainly to HLSL, GLSL, GLSL ES, WGSL, Slang, Metal, CUDA and HIP output and to Metal, CUDA, HIP and Slang input. They concern resource bindings and registers, atomics and fences, built-in values read in helper functions, generic calls with explicit type arguments, arrays returned from functions, 16-bit float arithmetic, files with several kernels, and compound literals.
- Some programs that used to translate to invalid or wrong code are now refused with a typed error, such as `gl_` names that neither GLSL nor CrossGL defines, and storage-buffer members whose `@offset` or `@align` the target cannot honour.

---

## [3.9.0] - 2026-11-26

The [full 3.9.0 notes](https://github.com/CrossGL/crosstl/blob/39867cf764895cdd115d4680982d636b049b6ad1/CHANGELOG.md#390---2026-11-26) describe each of the release's 297 changes.

### Breaking Changes

- Without `--backend`, the single-file command refuses an output file whose extension names no language CrossTL writes, such as `shader.spv` or `kernel.cl`, where it used to write CrossGL into it; pass `--backend cgl` for that.
- The target chooses the GLSL profile: `opengl` writes desktop GLSL, also from a GLSL ES source, and the new `gles` target writes GLSL ES 3.x. Each refuses an `#extension` its profile has no form of.
- Rust output writes `#![no_std]` rust-gpu kernels instead of host Rust, and refuses what it cannot lower yet.

### Added

- CrossTL reads WGSL, and reads GLSL ES 3.00 (WebGL 2) under the source names `webgl`, `webgl2`, `essl` and `glsl-es`.
- CrossGL has a `node` stage for D3D12 work-graph node shaders, which HLSL input and output translate; workgroup collectives and `workgroupUniformLoad`; partitioned wave reductions and scans (`WaveMulti*`); subgroup rotations; `gcd`, `lcm`, `factorial`, `comb` and `perm`; `powi` and `powif`; and biased depth comparisons, depth-compare gathers of one component and multisample positions.
- GLSL, SPIR-V and HLSL output compute `exp`, `exp2`, `log`, `log2` and `pow` of `double` values in binary64, within one ulp.
- CUDA and HIP input translate the `__syncthreads_count`, `__syncthreads_and` and `__syncthreads_or` votes, the directed-rounding intrinsics with their exact IEEE 754 results, and function templates. CUDA and HIP output read texel buffers with `tex1Dfetch`.
- HLSL output writes debug prints as `printf`, and HLSL input and output carry the Shader Model 6.10 preview `DebugBreak()` and `TriangleObjectPositions()`, `SampleCmpBias`, the one-component `GatherCmp*` forms, `GetSamplePosition`, and residency `Status` reads with `CheckAccessFullyMapped`.
- Metal output translates fragment shader interlock to raster order groups, tessellation evaluation shaders to post-tessellation vertex functions, and ray intersection stages to bounding-box intersection functions. Metal input imports intersection functions, the quad-group functions and the anonymous union and struct members of ggml's quantized blocks.
- Rust output lowers constant blocks, textures, samplers, storage images, atomics, inline ray queries and wave operations to rust-gpu. Mojo output lowers wave and subgroup operations and writes more of `std.math`, `std.bit` and `std.atomic`.
- Slang output writes more of the built-ins, system values, wave functions and clock reads of Slang's core module, and Slang input imports `InterlockedCompare*FloatBitwise` and rasterizer-ordered views.
- SPIR-V output lowers KHR cooperative matrices, `interpolateAt*` and `QuadReadLaneAt` lanes chosen at run time. WGSL output writes clip distances, pointer locals, subgroup and quad built-ins, texture gathers and queries, and multisampled textures. GLSL output writes `QuadAll` and `QuadAny`.
- The coverage report has a GLSL ES row and validates WGSL output with Tint as well as naga, and the documentation and the `coverage` branch have a page per language.

### Improved

- `crosstl shader.metal -o shader.hlsl` takes the target from the output file's extension, and `crosstl.translate_artifacts` imports a source once for all the artifacts its target needs.
- Translation takes less time, with byte-identical output, Metal input most: on 154 corpus units the import takes 22 % less CPU time.
- OpenGL output's software subgroups accept more loop shapes, such as a strided loop that starts from a workgroup-uniform value plus the subgroup index.
- Coverage runs more compute probes on a GPU and on Direct3D 12 WARP, and compares the host interface of each Metal translation with the native probe's.

### Fixed

- 229 fixes, mainly to Metal, GLSL, CUDA, HIP, HLSL, Slang and WGSL output and to Metal, CUDA, HIP and OpenCL C input. Many keep the shared storage of C unions, the width of 8- and 16-bit integer arithmetic and the order of rasterizer-ordered resources; others concern bindings and argument tables, module-scope variables and constants, array constructors, atomics and atomic counters, wave and quad operations, deeply nested calls, and tessellation, mesh and ray tracing stages.

---

## [3.8.0] - 2026-11-20

The [full 3.8.0 notes](https://github.com/CrossGL/crosstl/blob/0beb48b8bde7d3b6c50dbd2926c968c87bc19cc4/CHANGELOG.md#380---2026-11-20) describe each of the release's 69 changes.

### Breaking Changes

- Every refusal has its own diagnostic class, and the last places that wrote an unsupported construct through, or put a comment, a zero or an empty block in its place, refuse it instead. Name lookups in every generator and importer are exact, so an unknown stage, semantic, built-in, operator or type is refused.
- CUDA and HIP input refuse directed-rounding intrinsics such as `__fadd_rd`, which used to round to nearest, and device-side runtime calls such as `cudaMalloc` and kernel launches, which used to become comments.
- CUDA and HIP output refuse vertex, fragment, geometry, tessellation, mesh, task and ray-tracing entries, since a kernel is their only entry point.
- GLSL output refuses a program with two entries of one stage. Translate each entry with `entry_point=` or `crosstl.translate_entries` instead.
- WGSL, Rust and Mojo output refuse a `@precise` function, since they cannot forbid fused multiply-adds, and Mojo output refuses wave operations.
- Metal input expands `STEEL_CONST`, `C10_METAL_CONSTEXPR`, `mittens_DEFAULT_ALIGN` and `c10::metal::array` from the project headers that define them instead of recognizing the names, so without those headers they are a syntax error.

### Added

- `crosstl.translate_entries` translates several entry points of one source, each to its own artifact, and project translation splits a GLSL unit with two entries of one stage into one artifact per entry.

### Improved

- Translating large programs, Metal ones most, takes less CPU time, with byte-identical output.
- The Metal importer reads more template-heavy MSL, including static member calls through member aliases, reference aliases bound through local receivers and integral-constant arithmetic over block-scope constants.
- GLSL output's software subgroups accept a loop or helper that leaves on a subgroup reduction of a value every lane computes alike.

### Fixed

- 58 fixes, mainly to WGSL, SPIR-V, Metal, CUDA and HIP output and to CUDA, HIP, OpenCL C, Metal and HLSL input. Many keep the floating-point semantics of CUDA, HIP and OpenCL C programs, such as IEEE arithmetic, no contraction, the rounding of halfway cases and the accuracy of `sin`, `cos` and `pow`; others concern integer and float conversions in WGSL output, warp and subgroup operations, workgroup sizes, storage buffers and pointers, shadow textures and the shader clock built-ins.

---

## [3.7.0] - 2026-11-13

The [full 3.7.0 notes](https://github.com/CrossGL/crosstl/blob/8283636516c5a1b66c43bcf6c384c7ee5e0610fd/CHANGELOG.md#370---2026-11-13) describe each of the release's 117 changes.

### Breaking Changes

- Every target refuses a function body that reads or writes a name it never declares, with `UndeclaredIdentifierError`, and a call to a function that neither the program nor any language CrossTL reads declares, with `UndeclaredFunctionError`. Both used to be copied into the output.
- GLSL, HLSL and Metal output refuse what they have no spelling for instead of writing it unchanged, such as built-in types and functions of other languages and, in GLSL output, members, semantics and functions nothing declares. GLSL, SPIR-V, HLSL and Metal output refuse an HLSL system value they do not know.
- A storage image format CrossGL does not know is refused with `UnsupportedImageFormatError`.
- Metal and Slang output refuse a constant-buffer member that `@offset` or `@align` places where their declaration would not, with `MemberPlacementError`, and HLSL and GLSL output refuse such placements in the structure of a `ConstantBuffer<T>` that declares no layout. HLSL input refuses a `[[vk::push_constant]]` struct whose DXC layout CrossGL cannot record.
- A helper's `buffer T name[]` parameter takes the form of the buffer its caller passes, and one whose elements have no common stride across std430, HLSL structured buffers and MSL is refused with `StorageBufferParameterUnsupportedError`. HLSL, GLSL, SPIR-V and Slang output used to write an unsized array parameter that their compilers reject.
- The CrossGL output of a Metal, GLSL, HLSL or SPIR-V import starts with `#pragma cgl_rules(...)`, which names the semantic rules of the source language, so the saved CrossGL translates the same as the source.

### Added

- HLSL input translates function and struct templates, including template value parameters, to CrossGL generics, and resolves namespaces by C++ lookup rules.
- CrossGL generic functions take value parameters, as in `generic<T, N>` called as `scale<float, 3>(x)`, and generic structures such as `Box<float>` translate to SPIR-V as well as the other targets.
- Storage images take the packed formats `rgb10_a2`, `rgb10_a2ui` and `r11f_g11f_b10f`.
- Metal input keeps a declaration-only function template that explicit specializations complete.

### Improved

- The Metal importer reads more template-heavy MSL, including member templates selected by a library tag, default template arguments of deduced calls and body-local aliases of dependent types.
- More MLX kernels translate to DirectX and OpenGL. OpenGL output proves index bounds from the comparisons that guard a read, and DirectX and OpenGL output write through 32-bit storage word views.
- Translating large programs to HLSL is faster, with unchanged output.

### Fixed

- 97 fixes, mainly to Metal, Slang, HLSL, SPIR-V and GLSL output and to Metal and HLSL input. Many concern the layout of constant buffers, push-constant blocks and storage buffers, arrays and `inout` arguments passed to functions, matrix order, memory qualifiers, and tessellation and workgroup sizes.

---

## [3.6.0] - 2026-11-08

The [full 3.6.0 notes](https://github.com/CrossGL/crosstl/blob/v3.6.0/CHANGELOG.md#360---2026-11-08) describe each of the release's 238 changes.

### Breaking Changes

- Output refuses a specialization constant it cannot keep specializable, where it used to freeze the constant at its default value.
- The CrossGL parser refuses a token it cannot place, and a malformed `generic<...>` declaration, with a `SyntaxError` that names the construct. It used to skip them.
- The Metal, HLSL and Vulkan GLSL importers refuse a statement or expression they cannot import (`MetalImportRefused`, `DirectXImportRefused`, `SpirvStatementUnsupportedError`) instead of writing a comment in its place.
- `static_assert` is checked for every target: a false condition is refused with `StaticAssertionFailedError`, and one the translator cannot evaluate with `StaticAssertionUnresolvedError`.
- HLSL and Slang input import `SV_VertexID` as `gl_RelativeVertexID`, which leaves out the base vertex as Direct3D does. GLSL, SPIR-V and Metal output read it as `gl_VertexIndex - gl_BaseVertex`.
- HLSL output refuses `volatile` and system-coherent resources, and a call that passes two private pointer views of one local array when either is writable. SPIR-V output refuses `coherent(system)` and `coherent(host)`.

### Added

- A compute, mesh or task entry whose threadgroup size the host chooses at dispatch time, such as a Metal kernel that reads `threads_per_threadgroup`, translates to SPIR-V, GLSL, WGSL, HLSL and Slang. The size comes from specialization constants or WGSL overrides, or from `CROSSGL_WORKGROUP_SIZE_X`, `_Y` and `_Z` macros that the host defines when it compiles the shader.
- HLSL output reads a specialization constant without a default from a `CROSSGL_SPECIALIZE_<name>` macro.
- `@explicit_specialization(primary, types)` replaces the body of a generic function for the given type arguments.
- GLSL and Metal output lower HLSL `ByteAddressBuffer` and `RWByteAddressBuffer`, including signed `InterlockedMin` and `InterlockedMax`.
- SPIR-V output lowers `atomicLoad` and `atomicStore`, and the GLSL importer reads `GL_KHR_memory_scope_semantics` atomics.
- Geometry stages that write several vertex streams translate between GLSL, HLSL and SPIR-V.
- `local_size_x_id`, `local_size_y_id` and `local_size_z_id` make a workgroup dimension a specialization constant on SPIR-V, GLSL, Slang and WGSL output.
- Cooperative matrices gain `cooperative_matrix_diagonal(value)` and independent component types for a multiply-accumulate, and Metal `simdgroup_matrix` kernels that do not use `thread_elements()` lower to GLSL and HLSL.
- The HLSL, Metal, CUDA, HIP, OpenCL and Slang preprocessors define `__COUNTER__`, `__INCLUDE_LEVEL__`, `__BASE_FILE__` and, except for HLSL, `__FILE_NAME__`.

### Improved

- The Metal importer reads more of the template-heavy MSL in MLX, PyTorch and ggml kernels, including constrained templates, `enable_if` overload selection, `decltype` return types and type traits in constraints.
- Importing and translating large Metal sources is faster.
- WGSL output passes array elements, structure members, vector components and module-scope variables to `inout` and `out` parameters through temporaries.
- Slang output lowers the wave shuffle functions that Metal's `simd_shuffle_*` functions import as.
- Refusals that depend only on a program's entry stages or workgroup sizes are reported earlier.

### Fixed

- 184 fixes, mainly to Metal input and to WGSL, Metal, GLSL and HLSL output.

---

## [3.5.0] - 2026-10-30

The [full 3.5.0 notes](https://github.com/CrossGL/crosstl/blob/v3.5.0/CHANGELOG.md#350---2026-10-30) describe each of the release's 291 changes.

### Breaking Changes

- Vertex inputs and varyings take their location from one rule on GLSL, SPIR-V, WGSL and Metal: an explicit location, then the classic semantic table (`POSITION` 0, `TEXCOORD0` 5, `COLOR0` 13 and so on), then the first free location. Host vertex layouts written for the old numbers need updating.
- A storage buffer without `@buffer_layout` holds its elements at std430 offsets on Metal and HLSL, as on the other targets. `buffer T name[]` declares one storage buffer of `T` for every `T`, structures included.
- Metal output samples a combined sampler, such as GLSL `sampler2D`, through a `sampler <texture>Sampler [[sampler(n)]]` argument that the host must bind. It used to sample through a fixed inline sampler.
- CrossGL refuses non-square `floatNxM` and `doubleNxM` spellings (`AmbiguousMatrixSpellingError`), undeclared type names, and `gl_` attributes that name no built-in or are used where GLSL does not declare them. `(a, b)` is the C comma operator. `sizeof` folds to a constant on Metal, HLSL and GLSL and is refused for operands it cannot size.
- CUDA and HIP output refuse a construct they cannot lower with `CudaLoweringRefused` or `HipLoweringRefused`. They used to write a comment and a placeholder value in its place.
- Target limits are refused with typed errors: derivatives in compute, mesh, task and ray generation stages on Metal, 64-bit integers, doubles and bfloat16 on WGSL, constant buffers over 64 KiB on HLSL, and `WaveSize`, mesh, amplification and ray-tracing stages on the `dx10` and `dx11` profiles.
- Importers refuse constructs they cannot translate faithfully: Metal `sinpi` and its family, ray-tracing functions, indirect command buffers and rasterization rate maps, GLSL `tensorARM` uniforms, sampler feedback textures and OpenCL C device-side enqueue events.
- Mojo output declares constants with `comptime` instead of `alias`, and refuses a vector where a scalar is expected.

### Added

- `crosstl doctor` lists, for each backend, the validation tools CrossTL looks for and which of them are on `PATH`.
- GLSL mesh and task shaders (`GL_EXT_mesh_shader`) translate to HLSL and Metal, and Metal `[[mesh]]` and `[[object]]` functions import as mesh and task stages.
- CrossGL structures may declare member functions, and CrossGL, GLSL, HLSL, Slang and CUDA input accept a structure declared in a function body.
- Sparse texture residency queries translate to GLSL, Metal, HLSL and SPIR-V, and the GLSL importer reads `GL_ARB_sparse_texture2` and `GL_ARB_sparse_texture_clamp`.
- `gl_InstanceIndex` translates to OpenGL, OpenGL ES, HLSL and SPIR-V. Metal `constexpr sampler` state translates to OpenGL through host sampler objects.
- `metal_sizeof(x)` measures a type with Metal's layout rules. The SPIR-V importer reads subpass inputs.
- GLSL output reads a specialization constant without a default from a `CROSSGL_SPECIALIZE_<name>` macro.
- Project translation for DirectX and OpenGL flattens a compute workgroup whose shape the target cannot declare but whose thread count it can, and a project can declare read-only entry storage immutable with `immutable_storage`.

### Improved

- The Metal importer reads more of the MSL in real headers and MLX kernels: template argument deduction, partial specializations, `decltype`, `conditional_t` and the `<simd/simd.h>` aliases.
- WGSL output monomorphizes generic functions and passes `inout` and `out` parameters as pointers.
- Inline ray queries have one CrossGL spelling, the DXR method names, and translate between HLSL, GLSL and SPIR-V.
- Metal argument table indices become SPIR-V bindings, and fixed sampler state becomes host samplers on Direct3D and Vulkan.
- SPIR-V output folds module-scope constant expressions exactly in binary32, HLSL and GLSL output write the float limits such as `FLT_MAX` exactly, and Metal `half` matrices keep binary16 values on SPIR-V and WGSL.
- Arrays of HLSL structured buffers keep their tight element layout on GLSL, SPIR-V and Metal.
- Translating large sources is faster.

### Fixed

- 226 fixes, mainly to CUDA, HIP, WGSL, Metal, HLSL and Slang output.

---

## [3.4.0] - 2026-10-23

### Breaking Changes

- CrossTL requires Python 3.11 or later. Python 3.8, 3.9 and 3.10 have reached end of life and are no longer supported.
- CrossGL syntax can change between releases until CrossGL expresses everything its targets can. In this release, debug prints are `printf(format, values...)` instead of `debugPrintfEXT`, comparison samplers have their own `comparison_sampler` type, and HLSL and Metal textures import as separate textures and samplers.
- A Metal, CUDA, HIP or OpenCL kernel whose results depend on a threadgroup size that the host picks at dispatch is refused for HLSL, GLSL, SPIR-V and WGSL output, which used to fix the size at 1, 1, 1. Pass the dispatch size as `source_options={"threadgroup_size": (x, y, z)}` or in a project workgroup-size rule.
- A CrossGL function body that does not parse is refused; it used to become an empty block. An untyped `var` whose type cannot be inferred from its initializer, or that has no initializer, is refused instead of being declared `float`.
- CrossGL `matCxR` has GLSL's column-by-row meaning on every target, and HLSL `floatRxC` imports as `matCxR`. Comparison operators and `!` are componentwise on vectors, as in HLSL, MSL, WGSL and SPIR-V. Ray payload access qualifiers are `@ray_payload_read(...)` and `@ray_payload_write(...)`.
- The Metal, OpenGL, WebGL, DirectX, SPIR-V, Slang and Rust generators, and the HLSL and Metal importers, refuse a construct they cannot translate with a typed error that lists every such construct, such as `MetalLoweringRefused` or `SpirvLoweringRefused`. They used to write an `/* unsupported */` or `; WARNING` comment next to a neutral value and return a program that ran differently.
- SPIR-V output from HLSL takes descriptor sets and bindings from `register(Xn, spaceM)` and `[[vk::binding]]` instead of numbering resources in declaration order, and refuses two resources on one register. OpenGL output gives each descriptor set or register space small per-class binding points instead of `set * 1024`.

### Added

- A coverage report. CI translates a probe for every feature in each language's pinned upstream feature list, checks the result with that language's reference compiler or validator, and publishes the scores and every gap to [COVERAGE.md](https://github.com/CrossGL/crosstl/blob/coverage/COVERAGE.md).
- Texel buffers (`Buffer<T>`, `RWBuffer<T>`, `samplerBuffer`, `imageBuffer`) translate between HLSL, GLSL, Metal and SPIR-V.
- DXR ray-tracing stages lower to Vulkan SPIR-V and GLSL, with hit attributes, ray payloads and callable data. HLSL output marks ray payloads with `[raypayload]` and their access qualifiers.
- Shader debug prints translate to SPIR-V and Metal.
- GLSL geometry stages translate to HLSL's stream form.
- Non-uniform resource indices translate to GLSL, Metal and GLSL ES.
- HLSL structured-buffer counters (`IncrementCounter` and `DecrementCounter`) work on Metal, GLSL, CUDA and HIP through an explicit counter buffer.
- Built-in values can be written in their GLSL, HLSL or WGSL spelling in CrossGL and translate to every target.
- Untyped `var name = expr;` declarations, including in `for` loop initializers and at shader scope, take their type from the initializer.
- HLSL geometry, hull and domain stages translate to GLSL and SPIR-V. Metal, which has no geometry or tessellation stages, refuses them with a typed error.
- GLSL subgroup built-ins, including the prefix, clustered and ballot forms, translate to SPIR-V, HLSL and Metal.
- Source arithmetic profiles for binary32 addition, subtraction, multiplication, division, remainder, precise arctangent and logarithms. DirectX, OpenGL and Metal output get native controls for rounding, subnormals, signed zeros and non-finite values.
- Thread-grid dispatch regions, fixed partial workgroups, Boolean subgroup votes and software subgroup products. Unsupported collective control flow is reported as an error.
- Native runtime support for Boolean, binary16, bfloat16, byte and 64-bit integer storage, shared allocation views and immutable DirectX constants.
- Checked integer metadata preconditions carried through project artifacts, reflection and runtime packages.
- MLX integration demos for array creation, copies, casts, reductions, indexing, scatter and random generation through translated runtime packages.
- Package metadata lives in `pyproject.toml` with a pinned Flit build backend. Releases install the wheel and the source distribution in isolation and verify the published PyPI archives before the GitHub release is created.

### Improved

- Every supported Python version, 3.11 through 3.15, is tested.
- Unsized HLSL resource arrays get their size on Metal and OpenGL from bounded dynamic indexes as well as constant ones, so translated shaders no longer read past the array.
- HLSL texture samples return the texture's element type, and storage-image loads and stores use four-component texels as GLSL defines them.
- CUDA and HIP buffer elements such as `float3` and structs with vector members keep their host layout on every target.
- SPIR-V modules for mesh, task and ray-tracing stages, which need SPIR-V 1.4, declare storage buffers in the `StorageBuffer` storage class and pass `spirv-val`.
- GLSL stage inputs and outputs are named so the stages link, and never redeclare a global.
- Metal import and graphics code generation are faster on large kernels.
- Buffer layouts carry across targets: HLSL structured, append and consume buffers, Metal packed and natural layouts, and GLSL std140, std430 and scalar blocks keep their offsets. HLSL `row_major`, `packoffset` and `pack_matrix` are honoured, and `GetDimensions` reports the element stride on GLSL, SPIR-V, CUDA and HIP.
- Texture sampling keeps its meaning across targets, including LOD clamps, implicit LOD outside fragment stages, projected depth comparisons, Metal array layers and explicit sampler pairs.
- OpenGL output declares the lowest GLSL or GLSL ES `#version` that provides every construct the program uses.
- Stage interfaces translate more faithfully: GLSL interface blocks keep their member locations, struct-typed varyings are flattened for SPIR-V and split for Metal, a GLSL fragment shader's several outputs become one HLSL or MSL structure, and each SPIR-V entry point has its own interface locations.
- `SV_ClipDistanceN` and `SV_CullDistanceN` keep their index, and GLSL and SPIR-V pack them into one distance array in DXC's order.
- Arrays of uniform blocks bind one buffer per element, Metal `constant` matrix parameters bind as HLSL constant buffers, and SPIR-V bindings of Metal resource parameters follow MSL's separate buffer, texture and sampler indices.
- The SPIR-V importer rebuilds structured control flow, keeps integer signedness, extended arithmetic and `NoContraction`, and imports arrays of storage blocks.
- The Metal importer handles more real-world sources: `__METAL_VERSION__` and `__METAL__` are predefined, shared headers that use `<simd/simd.h>` types translate without Apple's SDK headers, and kernels with 16-bit thread-index attributes, `unsigned int` template arguments, `::metal::`-qualified SFINAE constraints or type traits in explicit instantiations translate.
- A function whose recursive calls are all tail calls is translated as a loop instead of being refused.
- Native Metal dispatches reuse a long-lived worker process instead of starting one per dispatch.
- Precise Metal square root, logarithm, power and `atan2` keep signed zeros, special values and underflow behaviour under explicit operand profiles.
- HLSL, GLSL and Metal output keep integer promotions, vector initialization, byte narrowing, binary16 selection, bfloat rounding, atomic destinations and argument evaluation order.
- Source maps no longer guess line locations. Only artifacts that preserve lines carry line mappings.
- MLX project files moved to `demos/integrations/mlx`.

### Fixed

- The parser no longer hangs on an unterminated shader declaration, and parses `if`, `else` and loop bodies without braces.
- HLSL output renames GLSL and Metal identifiers that HLSL reads as keywords, such as `line`, `point`, `vector` and `Buffer`.
- Metal SIMD-group and quad-group functions declared behind `METAL_MAYBE_UNDEF` are recognized.
- SPIR-V output keeps the source semantics of signed remainder, `fmod`, signed right shifts, mixed-sign arithmetic and NaN tests, copies locals initialised from buffer elements, and passes loose uniforms in a `CrossGLDefaultUniforms` block instead of private variables the host cannot set.
- HLSL output stores the written components of a GLSL buffer-block vector; it used to assign to a load, which DXC rejects.
- HLSL output declares vertex, instance, primitive and sample indices as `uint`, as DXIL requires.
- GLSL output rebuilds a flattened stage-input structure used as a whole value, and guarded multi-stage GLSL declares one `main` per stage.
- Functions that share a name with a module-scope value are renamed in HLSL, GLSL and MSL output, and constants that read struct constants are declared after the structs.
- HLSL `SubpassInput` keeps its type through CrossGL, and `gl_PointCoord` reaches Metal as `[[point_coord]]`. OpenGL refuses input attachments and HLSL refuses `gl_PointCoord`.
- Metal sparse texture reads, colour-attachment inputs on targets without framebuffer reads and array literals passed to Metal array parameters are refused with a typed error instead of producing code that does not compile. WebGL refusals are typed as well.
- Metal colour-attachment outputs can be any scalar or vector of up to four components, and casts after `return` import correctly.
- GLSL mesh built-in arrays and named `case` labels translate to SPIR-V.
- Project metadata requirements apply only to the source entry that declares them.
- Unreferenced out-of-line Metal call operators no longer block kernel translation.
- DirectX compilation resolves relative includes through long Windows paths.
- Software subgroup lane reads, shuffle-and-fill and guarded inputs keep their semantics in HLSL and GLSL output. Metal output uses shuffles for dynamic lane indices.
- HLSL scalar-to-vector construction evaluates increment and decrement operands once.

---

## [3.3.0] - 2026-10-01

### Added

- Binary32 fused multiply-add with explicit rounding and subnormal profiles.
- Native Metal execution through runtime packages and loader descriptors, and dispatch-limit checks in the DirectX, OpenGL and Vulkan drivers.
- Translation of every kernel in the pinned MLX unary, copy, binary and reduce families to DirectX and OpenGL, and Metal round trips of the copy, binary, reduce and quantized families. Selected kernels, among them LayerNorm, RMSNorm, Softmax, SDPA, FFT, GEMV, argmin, argmax and MXFP4, are checked numerically on Direct3D 12 WARP and Mesa.
- Explicit 32-lane software subgroups for DirectX and OpenGL compute. Generated GLSL states the subgroup width it requires.
- Exact runtime layouts for struct storage buffers in DirectX and OpenGL, and 64-bit integer buffers in native reflection.
- Project options for workgroup access assertions (`[[project.workgroup_access_assertions]]`) and per-entry workgroup size rules (`[project.entry_workgroup_size_rules.<pattern>]`).
- An OpenGL `private_pointer_out_of_bounds_read` policy, `error` by default.

### Improved

- Entry-scoped Metal artifacts drop unreachable helpers, declarations and structs, and target capability checks look only at the code reachable from the selected entries.
- Metal round trips handle typedef chains, bfloat values, constrained templates, unions and `constant` resources.
- HLSL reflection keeps CBV, SRV, UAV and sampler registers apart, and GLSL reflection records `std140` and `std430` layouts.

### Fixed

- Float atomic addition and exchange on Metal buffer elements and fields.
- DirectX lowering of Metal `fabs`, `fmin`, `fmax` and the argument order of `select`. OpenGL lowering of Metal floating-point math and Boolean selection.
- DirectX 16-bit `as_type` reinterpretation, and `gl_SubgroupID` in workgroups with more than one wave.
- OpenGL bitcasts of widened binary16 values.

---

## [3.2.0] - 2026-08-14

### Added

- Native Direct3D and OpenGL loader adapters with artifact verification and SPIR-V specialization.
- Runtime variant dispatch packages with C++17 execution wrappers.
- Deferred native compilation with a versioned request format and an output cache.
- Resumable project translation in isolated worker processes, with checkpoints.
- Several entry artifacts per source, and Metal entry-point discovery.

### Improved

- Metal analysis is faster: scope lookups are indexed and repeated tree walks are gone.
- HLSL compute stages are inferred from `numthreads`.

### Fixed

- OpenGL index narrowing, scalar conversions, Boolean compound assignment and private arrays in specialized callers.
- DirectX aggregate initialization. Metal helper calls keep resource pointer offsets in DirectX and OpenGL output.
- Direct3D shutdown with live pipelines fails instead of continuing.

---

## [3.1.0] - 2026-07-19

### Added

- Runtime execution graphs, variant registries and native loader packages for C11 and C++17 hosts.
- Native compute drivers for Direct3D, headless OpenGL and Vulkan.
- Cooperative-matrix types in CrossGL, lowered to Vulkan KHR cooperative-matrix SPIR-V.
- Pinned MLX project translation to DirectX, OpenGL and Vulkan.

### Improved

- Metal project translation handles templates, overloads, references, pointer inference, constant expressions and wide vectors. DirectX and OpenGL lowering handles fixed arrays, 16-bit arithmetic, storage aliases and specialization constants.

### Fixed

- Arithmetic conversion order, explicit constructors, Boolean compound assignment and conditional expressions.
- Metal alias templates and overload resolution, DirectX entry-point validation and array initialization, OpenGL block-name collisions, and SPIR-V helper returns.

---

## [3.0.0] - 2026-06-23

### Added

- WebGL (GLSL ES) and WebGPU (WGSL) output. Both are output-only.
- DirectX profile aliases `dx11`, `dx12`, `d3d11` and `d3d12`, all producing HLSL.
- Project-scale porting with reports, runtime readiness checks and runtime loader manifests.
- Metal struct template materialization, and lowering of Metal subgroup and atomic operations.
- Runtime parity checks for translated artifacts, naga validation of WGSL output, and SPIR-V assembly and validation.

### Improved

- HLSL compute, GLSL subgroups and specialization constants, SPIR-V storage buffers, and the WGSL, Rust, Mojo and Slang generators cover more of the language.

### Fixed

- Over 100 backend fixes across CUDA, HIP, Metal, GLSL, HLSL, SPIR-V, WGSL, OpenCL, Rust, Mojo and Slang.

---

## [2.0.0] - 2026-06-01

### Breaking Changes

- CrossGL gained generics, traits, enums with data, pattern matching, do-while loops and double-precision types. `.cgl` files written for 2.0 may not parse with 1.x.
- `ShaderNode.stages` is a `StageMap` instead of a `dict`, and AST nodes have `child_nodes()`, `walk()` and `bind_parent_links()`. Code generators expect the new AST.
- Code generators are no longer imported directly. Use `crosstl.translate()` or `crosstl.translator.codegen.registry`.

### Added

- Validation of texture intrinsics, stages and resources.
- Backends register through `BackendSpec` and `SourceSpec`, so third-party backends can plug in.
- Compute, geometry, tessellation, mesh, task and ray-tracing stages on the backends that have them.
- Sphinx documentation with a per-backend API reference.

### Fixed

- Fragment output names in GLSL, vector constructors in the CUDA and HIP parsers, `switch` default ordering, and texture comparison functions.

### Removed

- pytest is no longer a runtime dependency.

---

## [1.1.0] - 2025-12-15

### Added

- Slang, Mojo and Rust backends.
- Backend and source registries.

---

## [1.0.0] - 2025-10-01

### Added

- The CrossGL language, with translation to and from Metal, HLSL, GLSL, SPIR-V, CUDA and HIP for vertex, fragment and compute stages.

# Changelog

Notable changes to CrossTL for people who install and use it, newest first. Internal refactors, test and CI changes are left out; the commit history has them. Entries for newer changes wait in `changelog.d/` until the next release is prepared.

## [Unreleased]

---

## [3.10.0] - 2026-12-25

### Breaking Changes

- CUDA and HIP kernels read the plain values passed to them (structures, `float3`, `bool`) at the byte offsets that a C host writes them to, in SPIR-V, DirectX, Metal, OpenGL, WGSL, Slang and Rust output. Before, some targets padded them by std140's rules. Hosts that wrote the padded form must write the C structure instead, and an argument whose declared alignment no constant block has is refused.

### Added

- WGSL output accepts a call that gives two C++ references parts of one variable, such as `swap(v[j], v[j + 1])`: the variable is passed once with an index for each.
- CUDA and HIP functions that take an array by reference, `template <typename T, int N> T total(const T (&values)[N])`, are instantiated for the size of their argument, so they translate to Rust, OpenCL C and GLSL. The array may have no name.
- Math functions of bfloat16 values that HLSL, GLSL, SPIR-V, WGSL or Slang lack, such as `clamp`, `mix`, `rint` or `copysign`, are computed in `float` and rounded. With them MLX's `gemv` for bfloat16 translates to HLSL and `dot` to SPIR-V.
- WGSL and Slang output compute `bfloat16` values in `float`, rounded once per operation. Slang keeps the 16-bit layout of buffers; WGSL stores an element in a 32-bit word, as it does for `half`. Both were refused before.
- The Metal importer reads `bfloat` literals such as `1.5bf` anywhere, not only where a declaration gives their type.
- bfloat16 values translate to CUDA, HIP, OpenCL C, Rust and Mojo, which have no such type every compiler of theirs takes. The output keeps each value in 16 bits, computes in 32-bit floats and rounds every result once.
- A shadow lookup with a level-of-detail bias, `texture(sampler2DShadow, P, bias)`, translates to SPIR-V and Slang.
- Binary SPIR-V modules (`.spv`, `.spirv`) translate like their assembly, without spirv-dis.
- Metal kernels that ask whether two arguments are one buffer, as llama.cpp's softmax does, translate to HLSL, GLSL, SPIR-V, WGSL, Slang and Rust. The host gives the answer in a specialization constant.
- OpenCL C and Mojo output translate functions that take a structured buffer: the function takes a pointer, and the length of the buffer where it reads it.
- Buffer references (GL_EXT_buffer_reference), SPIR-V and Slang pointers to device memory and `vk::RawBufferLoad` are translated to Metal, CUDA, HIP and OpenCL C, which read the memory through a pointer made from the 64-bit address.
- The 64-bit atomics of HLSL's `RWByteAddressBuffer` (`InterlockedMax64` and the others) in GLSL, SPIR-V, CUDA and HIP output, and its 32-bit atomics in CUDA and HIP output.
- Pointers to local variables that are null at first, choose between variables, swap arrays, sit in an array or are passed by reference now translate to HLSL, GLSL, SPIR-V, WGSL, Slang and Rust. They were refused.
- Metal fragment functions that read colour attachments (programmable blending) now translate to HLSL, SPIR-V and Slang. SPIR-V and Slang output read input attachments. HLSL output reads textures, and rasterizer-ordered views where the shader also writes the attachment.
- The functions of `cuComplex.h` and `hip_complex.h`, such as `cuCmulf`, `cuCdivf` and `cuCabsf`, translate to every target.
- SPIR-V, WGSL and Slang output accept `bool`, `short`, `uchar` and `half` members in a Metal `constant` struct, which they refused. The block is declared as the 32-bit words of the same bytes, and each member is read from its own.
- GLSL input reads cooperative matrices (`GL_KHR_cooperative_matrix`, `GL_NV_cooperative_matrix`), and SPIR-V input their instructions: loads, stores, products, elementwise operators, conversions and single elements. Every target gets them, Metal as its own matrices where it has the size.
- C's `assert` in CUDA and HIP kernels follows `NDEBUG`, is written to CUDA, HIP, Rust and Mojo output, and is refused by name for targets without assertions.
- CUDA input reads structures with base structures. Their members were dropped before.
- CUDA and HIP input reads bit-fields. A field keeps its width, wraps as in C++ and stays in the bits of the word where the host's compiler puts it; CUDA input used to ignore the widths, which gave wrong values.
- CUDA and HIP input instantiates class templates, `template <typename T, int N> struct Vec`, with their member functions, operators, default arguments and specializations, and alias templates and member function templates. It also reads types and enumerators declared in structures, `S::value_type`, static member functions, `S::f(x)`, member functions defined outside their class, and in HIP the member and conversion functions that a structure inherits.
- CUDA and HIP input calls the conversion functions of a structure, `operator float() const`, where a value is needed: in conditions, arithmetic, arguments, indices and casts.
- `packDouble2x32`, `unpackDouble2x32` and the 64-bit bit casts of GLSL translate to CUDA and HIP.
- CUDA and HIP programs that use the 8-bit floating-point types `__nv_fp8_e4m3` and `__nv_fp8_e5m2` translate to every target. The values become bytes, and conversions round and saturate as the vendor headers do.
- CUDA and HIP input reads friend functions that a structure or class template defines in its body, such as `friend V operator+(const V& a, const V& b)`.
- CUDA and HIP input translate the whole half-precision library: saturation, comparisons and masks of pairs, and conversions with a rounding direction, for both `half` and `bfloat16`.
- HLSL `ConstantBuffer<T>` objects and push constants translate to CUDA, HIP, Mojo, Rust and OpenCL C. The length of a GLSL runtime-sized array is a member of the CUDA and HIP block that the host fills in.
- CUDA and HIP compute artifacts run on a device in runtime test manifests, with `CudaRuntimeParityAdapter` and `HipRuntimeParityAdapter`. Uniform and storage blocks keep the layout of the source language, and the runtime converts it to the one of the generated C++.
- CUDA and HIP output accept writable texel buffers (`imageBuffer`, `RWBuffer<T>` and Metal's writable `texture_buffer`) with loads, stores, sizes and atomic operations. Functions that take storage images read and write each image in its own texel format.
- CUDA and HIP kernel templates are read: each version that the program launches or instantiates becomes an entry point, such as `scale_float`. Function templates with explicit specializations, with a function as an argument or with a default value are read the same way.
- CUDA and HIP input reads lambdas in device code, with captures by value and by reference, generic lambdas and lambdas given to function templates, and it reads `auto` results and `decltype(x)`. A `decltype(x) sum = 0;` used to take the type of the initializer, which gave wrong values.
- CUDA and HIP output keep shared memory that the host sizes at the launch, `extern __shared__ T name[]`. CUDA and HIP input fold array sizes that `constexpr` functions compute, take template arguments that name a local constant or another template, and infer a template's type from a buffer passed as a pointer.
- CUDA and HIP input reads `norm3df`, `norm4df`, `rhypotf`, `erfinvf`, `erfcinvf`, `normcdff`, `normcdfinvf`, `erfcxf`, `rcbrtf`, `scalbnf`, `lrintf`, `lroundf`, `jnf`, `ynf`, `cyl_bessel_i0f`, `cyl_bessel_i1f`, `__fns`, `__mul64hi` and `__umul64hi`, and writes them out for every target. OpenCL C output accepts constants such as `INFINITY`, `FLT_MAX` and `M_PI_F`.
- CUDA and HIP input reads `memset` and `memcpy` of whole elements in device code, also `memcpy(&u, &f, sizeof(u))` for the bits of a value, and `sizeof x` without parentheses.
- CUDA and HIP input reads structures declared inside other structures, `Tree::Node`, with their member functions and in class templates, and computes `sizeof`, `alignof` and `offsetof` of structures as the CUDA and HIP compilers do.
- CUDA and HIP input take `std::numeric_limits` and `cuda::std::numeric_limits` as values, also for a template parameter.
- CUDA and HIP input take the SIMD intrinsics on packed bytes and halfwords, such as `__vsubss4` and `__vavgu2`, and every target gets a definition of the ones that a program calls.
- CUDA and HIP input reads function templates with parameter packs, `sizeof...` and fold expressions, for the numbers of arguments that the program calls them with.
- CUDA and HIP input reads structured bindings (`auto [q, r] = f(x);`), and a template takes the C++ type of an operand such as `a * b`, `1u` or `sqrtf(x)`.
- Slang's `DescriptorHandle<T>`, also spelled `Texture2D.Handle`, is read as a `uint2` that indexes the descriptor heaps. SPIR-V output of a Slang program binds the heaps where slangc does.
- Shader Model 6.6 descriptor heaps, `ResourceDescriptorHeap[i]` and `SamplerDescriptorHeap[i]`, are read from HLSL and Slang. HLSL and Slang output keeps them, and SPIR-V declares one unsized array per resource type at a binding they share, as DXC does. A local `ConstantBuffer<T>` that names an element of an array works in every target with such arrays, and Slang output declares a function that returns a separate texture with `Texture2D<T>`.
- GLSL's buffer references (`GL_EXT_buffer_reference`) translate to SPIR-V and Slang, with the byte layout and alignment the block declares. `gl_ObjectToWorldEXT`, `gl_WorldToObjectEXT` and their 3x4 forms translate to HLSL and Slang, and a Slang hit or miss shader may trace a ray with another payload than its own. SPIR-V pointers into device memory (`PhysicalStorageBuffer`), which glslang, DXC and Slang write for buffer references, `vk::RawBufferLoad` and pointers, are read as buffer references. Vulkan GLSL output keeps a referenced block's explicit member offsets. A SPIR-V structure stored by rows keeps that order when the program also has the structure as a plain value, as DXC writes it.
- An assignment through a buffer reference can be used as a value, and memory behind one can be passed to `out` and `inout` parameters, in SPIR-V and Slang output.
- HLSL output stores `bfloat` vectors, and structures and arrays that hold `bfloat` values, in 16-bit buffer elements, and keeps them in threadgroup memory. It refused them before, and read a constant `bfloat3` as 32-bit lanes.
- Metal, WGSL and WebGL output compute with double constants such as HLSL's 0.5L in float where the result is the same, and refuse the operations whose result needs double.
- A level-0 read through a sampler whose state the source fixes, such as an OpenCL C sampler with pixel coordinates, is now written as exact texel fetches on targets that cannot declare that sampler.
- Atomics on floats (`GL_EXT_shader_atomic_float`, `GL_EXT_shader_atomic_float2` and MSL's `atomic_float`) translate to SPIR-V and Slang, and to WGSL as compare-exchange loops on the bits. The second colour of dual-source blending keeps its index in Slang and WGSL, input and output. `[[vk::location(N)]]` on Slang's struct members and parameters is read; it was dropped. A matrix multiplies a swizzle in place (`v.xy *= m`) in SPIR-V.
- CUDA, HIP, OpenCL C and Mojo output write atomic minimum, maximum and subtraction of `float` values. OpenCL C and Mojo output also write their atomic addition, and loads and compare-exchanges, which OpenCL C 1.2 has for integers only.
- Atomic operations on floats, from Metal, CUDA and other sources, now translate to SPIR-V, WGSL and Slang, which have atomics on integers only. The buffer is declared as `uint` and its words are exchanged. Atomics through a pointer that views `uint` memory as `float` translate to every target too.
- GLSL ES and WebGL output write fine and coarse derivatives as the plain ones, and `gles` output enables `GL_EXT_clip_cull_distance` for a program with clip or cull distances. All were refused.
- GLSL ES and WebGL output now translate samples with a lowest level of detail, such as `min_lod_clamp` in Metal and the clamp of `Sample` in HLSL. A generated function works out the level and limits it.
- GLSL input reads the functions and variables of GL_ARB_shader_ballot. GLSL output keeps the format of an `image2DRect` and has the gather, offset, compare and fetch calls of rectangle textures.
- OpenGL, OpenGL ES, WebGL and Metal output write depth comparisons with a level-of-detail bias (HLSL's `SampleCmpBias`), and the bias of Metal's `sample_compare` is read.
- GLSL atomic counters translate to the other targets as `RWStructuredBuffer<uint>` buffers named `atomicCounters<binding>`, and rectangle textures (`sampler2DRect`, `image2DRect`) as two-dimensional textures with the coordinates divided by their size.
- OpenGL ES and WebGL output compute the unlimited level of detail that `CalculateLevelOfDetailUnclamped` and `calculate_unclamped_lod` return, and Metal's level queries are read.
- GLSL ES and WebGL output declares stage inputs and outputs that are arrays of arrays with one length, writes the second colour of blending through `GL_EXT_blend_func_extended`, and WebGL output leaves out early fragment tests that change nothing.
- Metal fragment functions that read colour attachments (programmable blending) now translate to OpenGL and GLSL ES. Output uses `GL_EXT_shader_framebuffer_fetch`; desktop drivers without it read the attachment as a texture the host binds.
- GLSL hit objects (`GL_EXT_shader_invocation_reorder`) now translate to HLSL's Shader Model 6.9 `dx::HitObject`: tracing, recording a miss, reordering, invoking and every query of the ray and the hit.
- GLSL, GLSL ES and WebGL output computes `fmod` of half and bfloat values, whose remainder is exact in 32 bits.
- GLSL subroutines translate to every target: a subroutine uniform becomes a `uint` in the constant buffer `SubroutineUniforms`, holding the `index` of the function to call.
- GLSL output now translates Metal kernels that read a threadgroup memory argument as another type, such as llama.cpp's attention kernels. The host still defines the argument's element count with the macro that the generated source names.
- Metal, SPIR-V, WGSL and Slang output now translate two functions that call each other when a guard ends the recursion after a known number of calls, as in a `gamma` and `log_gamma` pair: the inner calls run a specialized copy. Recursion without such a bound is still refused.
- SPIR-V and WGSL output translate half matrices in buffers, structures and workgroup memory, such as `device half4x4*`, holding each element as a 32-bit float like other half values. They refused them. Structures with half matrices also translate to HLSL, GLSL and Slang.
- Translate helper functions that take a texel offset as a parameter to HLSL, GLSL, SPIR-V and WGSL when their calls pass constants: each constant gets a copy of the helper, and project reports list the copies as `helperSpecializations`. `texelFetchOffset` takes an offset that varies in every target.
- HIP structures with `char`, `short` or `bool` members in buffers translate as those of CUDA do. They were refused before.
- HLSL output translates fma of bfloat16 numbers, rounded once.
- HLSL's `vk::RawBufferLoad`, `vk::RawBufferStore` and `vk::BufferPointer` are read and become buffer references in SPIR-V, Slang and Vulkan GLSL output.
- HLSL domain shaders in a file without their hull shader now translate to OpenGL with the source options `domain_partitioning` and `domain_output_topology`, which name the hull's `[partitioning]` and `[outputtopology]`.
- HLSL and GLSL output translates pointers into one of several buffers, null pointers passed for unused arguments, pointers to structures whose members are declared with a `typedef`, and writes to part of a union member such as `value.f += 1.0` or `value.bytes.xy = v`. HLSL output also passes a union member to an `inout` parameter, which DXC rejected.
- `narrow_buffer_layout="source"` also works for DirectX output: a buffer with 8-bit values becomes one of 32-bit words that is read and written at the source program's byte offsets.
- HLSL `Load<S>` and `Store<S>` of a structure in a byte-address buffer translate, as word accesses of its members. The texture subscripts `texture.mips[level][position]` and `texture.sample[index][position]` translate as texel fetches.
- Translate GLSL storage buffers with the scalar layout (GL_EXT_scalar_block_layout) to HLSL, with the offsets glslang gives their members.
- HLSL output accepts 16- and 64-bit integer, `half` and `double` specialization constants, such as Metal's `constant short op [[function_constant(0)]]`, and the generated Direct3D loader takes their values.
- Work-group reductions, scans and votes work in kernels whose work-group size the host chooses, on every target but Rust.
- The integer dot products of GLSL (`dotEXT`, `dotPacked4x8EXT` and the saturating forms) and SPIR-V (`OpSDot` and the others) in every target.
- HLSL and Slang `int`, `uint` and `bool` matrices translate to SPIR-V, WGSL, Slang, CUDA, HIP, Rust and Mojo as arrays of their columns, with the operators, casts and buffer layouts of the source. Most programs that used one were refused.
- `extern __shared__ T name[]` of CUDA and HIP kernels translates to every target: as a threadgroup memory argument in Metal, OpenCL C and Mojo, and as shared memory with a constant or macro for its size in the others.
- CUDA and HIP input reads local variables that point or refer to an array, `int (*row)[3] = m;` and `float (&r)[2] = s.m[1];`.
- CrossGL loops take the hints `@unroll`, `@unroll(4)` and `@loop` (do not unroll). They are read from Metal, HLSL, Slang, GLSL, SPIR-V, CUDA and HIP source, where they were dropped before, and written to every target that has a spelling for them.
- Metal kernels that keep the two elements a lane holds of a SIMD-group matrix in a vector (`reinterpret_cast<thread vec<T, 2>&>(m.thread_elements())`) translate to HLSL and GLSL without project options. MLX's matrix product, convolution and attention kernels do, and they need subgroups of 32 lanes.
- An index that is not constant now reaches the elements of a local array of vectors, or of an array in a local structure, through a scalar pointer in HLSL, GLSL, SPIR-V, WGSL and Slang.
- Metal kernels that read the elements of a `simdgroup_matrix` lane by lane through `thread_elements()` translate to every target. llama.cpp's `mul_mv_mma` kernels, which use it, translate to HLSL, SPIR-V, WGSL and Slang.
- Metal input evaluates `alignof`, and `sizeof` and `alignof` of atomic types.
- `metal::array`'s `data()` translates as the pointer to the first element, and `int index[3]` parameters of Metal functions can be compared with `nullptr` and receive it. PyTorch's pooling kernels need both.
- Metal output answers `length()` of a storage block's runtime array from a buffer that holds the block's size, `constant uint* <block>Size`. A `crosstl-buffer-sizes` record at the top of the file and the project's reflection name these buffers, and the `<buffer>Length` buffers of `GetDimensions`, for the host that fills them. (#5736)
- Metal input translates lambda expressions in function bodies: `[&]`, `[=]` and named captures, `auto` parameters, stated and deduced result types, lambdas called where they stand, and lambdas passed to a function template. A lambda with a use, a capture or a result that this does not cover is still refused.
- Metal's `quad_prefix_*`, `quad_broadcast_first`, `quad_is_first`, `quad_shuffle_and_fill_*` and `simd_shuffle_and_fill_down` translate to every language that can read another lane's value, `simd_shuffle_and_fill_up` also to WGSL, CUDA, HIP and Rust, and `quad_sum` to Slang and Rust. A WGSL entry point that names the subgroup size declares it once. SPIR-V's `WaveShuffleAndFillUp` takes the filling value from the upper lanes, as Metal does, and not from the calling lane.
- Metal input accepts a loop condition that declares a variable, `while (int k = next(n))` and `for (int j = 0; int k = 4 - j; j++)`, which was a parser error. The `half` forms of the normalized packing functions, such as `unpack_unorm4x8_to_half` and `pack_half_to_snorm2x16`, translate to every target that has the `float` forms.
- Metal `[[patch]]` vertex functions now translate to OpenGL and Vulkan with their buffers, textures and samplers. The source options `domain_partitioning` and `domain_output_topology` name the spacing and winding that Metal sets on the render pipeline.
- Mojo input supports `LayoutTensor`: tensors over a kernel's buffers and shared `stack_allocation` tensors, their elements, sizes and pointers. Helper functions that take a buffer pointer reach SPIR-V.
- Mojo output writes a storage block with members before a runtime array, as two pointer arguments that both take the address of the buffer.
- Mojo output declares the workgroup-shared variables of a GLSL or HLSL module in the kernel, scalars, vectors and structures included, and passes them to the functions that use them. Entry point parameters may be any built-in that Mojo can compute, such as the local index, the subgroup size or the workgroup size.
- Mojo output samples, gathers, compares, fetches, loads, stores and queries textures and storage images with real filtering, address modes, mip levels, cube faces and image formats, instead of placeholder types whose reads gave zero. Textures, samplers and structures that hold them are kernel arguments.
- Mojo input reads `frexp` and `modf`, and `materialize` of a named constant.
- Mojo input now reads arrays built by `Array[T, N](...)`, compile-time sizes, constants and names of types, the methods and operators of structures, tuple declarations and swaps, local pointers, and the functions that combine a whole block's values. An array of arrays keeps its outer size first.
- CUDA, HIP and OpenCL C input: kernels may move their own pointer arguments (`*out++ = x`), and functions that take `T*&` move the pointer of their caller, on every target.
- Vertex shaders that read the multiview view index (`SV_ViewID`, `gl_ViewIndex`) now translate to OpenGL and WebGL. The number of views comes from the macro `CROSSGL_NUM_VIEWS`, 2 unless the host defines it.
- Buffers of packed 8- and 16-bit vectors, such as Metal's `packed_half3` or CUDA's `uchar3`, and structures with them translate to GLSL, SPIR-V, WGSL, Slang and HLSL. They keep the source program's bytes, and a project's report says so. `narrow_buffer_layout="source"` also works for SPIR-V, WGSL and Slang output.
- A function that calls itself with the sign of its argument turned, `if (x < 0) { return -f(-x); }`, is translated for every target: the inner call runs a copy without that branch. HLSL and GLSL output now unroll recursion that a guard ends as the other targets do, and a constrained Metal function template may call itself.
- Native runtime parity requests accept canonical JSON-safe `nan`, `+infinity`, and `-infinity` tokens for `float32` expected outputs. Output comparison matches infinities by sign and NaNs by classification without applying finite tolerances, and serializes non-finite mismatch values as those tokens in JSON reports (#1979).
- OpenCL C output places the members of uniform, constant and structured buffers at the byte offsets of the source's layout rules, with padding, packed vectors and 16-byte array elements.
- OpenCL C input reads `image1d_buffer_t` arguments with `read_imagef`: a read-only buffer image is a texel buffer in every output that has them.
- OpenCL C output writes texture gathers of 2D images and 2D image arrays, takes 16-bit numbers as kernel arguments, and reads the length of a buffer `b` from a kernel argument `uint b_length` that follows the program's own arguments and that the host sets.
- OpenCL C output accepts generic functions and structures. Each becomes one copy for every set of types it is used with.
- OpenCL C output writes textures, storage images and samplers, with samplers fixed in the source as `sampler_t` constants. Cube textures, comparison samplers and gathers are refused.
- OpenCL C `upsample`, `shuffle`, `shuffle2`, `vec_step`, integer `dot`, packed and saturating dot products, casts between vectors of different lane counts, `read_imagei`, `read_imageui`, `read_imageh`, image buffers, depth images, image size queries, `atomic_load`, `atomic_store`, `atomic_init` and `atomic_flag` are now translated.
- OpenCL C's `async_work_group_copy`, `async_work_group_strided_copy`, `wait_group_events`, `lgamma_r`, `get_fence`, `to_global`, `to_local` and bitwise sub-group reductions now translate, and `remquo` and CUDA's `remquof` and `sincospif` have definitions on the targets without them.
- OpenCL C input supports multisample images, their queries and `as_size_t`, `as_ptrdiff_t`, `as_uintptr_t` and `as_intptr_t`.
- OpenCL C input takes `sizeof` and `offsetof` of a structure as the numbers of its C layout, where a vector is aligned to its size.
- OpenCL C output writes arrays that are copied, returned or changed by a function, enumerations, vector components passed to `out` and `inout` parameters, matrices, HLSL's and Metal's forms of the atomic functions, and the resources that Metal and OpenCL C kernels take as parameters.
- OpenCL C input reads vectors of 8 and 16 components, such as `float8` and `uchar16`: component selections, operators, conversions, bit casts, `vload8`, `vstore16` and the componentwise built-in functions translate to every target.
- Metal's `constexpr sampler` with `coord::pixel` works with depth textures, `gather`, `sample_compare`, `gather_compare` and offsets in every target that reads textures.
- SPIR-V, WGSL and Slang output accept a pointer that may point into one of several buffers or be null, as in `p = flag ? src0 : src1 + n` and `mask = flag ? src : nullptr`. The pointer becomes the number of the buffer and an index, and each access chooses the buffer by its number. They refused such kernels. A pointer to a structure with a union reads the members of the union from their own bytes. A local union with members smaller than a word is written as words, and a pointer reaches the bytes of a local variable.
- A pointer to one member of a structure or one component of a vector, such as `&blocks[0].scale` or `&color.y`, may be moved or indexed past it in SPIR-V, WGSL, Slang, HLSL and GLSL output, also when the member belongs to a union.
- SPIR-V, WGSL, Slang, HLSL and GLSL output reads and writes a local variable of any scalar or vector type through a pointer to another type, for example `(thread uchar*)scales` where `scales` is `ushort[4]`. Only variables of 32-bit elements were accepted.
- WGSL output writes ray queries with `enable wgpu_ray_query;`, the extension of naga and wgpu.
- The host interface of an artifact with several kernels names the entry points that use each buffer, texture and specialization constant. A runtime plan asks the host only for what the selected kernel uses, instead of reporting the constants of all kernels as ambiguous.
- HLSL's `GetRenderTargetSampleCount` and Metal's `get_num_samples` translate to each other and to `gl_NumSamples` in GLSL.
- Rust input translates glam's affine transforms: `Affine2`, `Affine3`, `Affine3A` and their `f64` forms.
- Rust input reads `ByteAddressableBuffer::from_slice` and `from_mut_slice` as the words of their slice, and Rust output writes a column of a ray query's object-to-world matrix.
- Rust input reads the constants of `core` (`f32::MAX`, `core::f32::consts::PI`, `u32::BITS`), imported or not, glam's `Vec3::MAX` and `with_xy`, and knows the type of swizzles such as `id.xy()`.
- Rust shaders can use `cbrt`, `exp_m1`, `ln_1p`, `log10`, `powi`, `hypot`, `abs_sub`, `classify`, `is_normal` and `is_subnormal` of an `f32`, `spirv_std::float`'s packing functions, and `wrapping_neg`. The `wrapping_` methods also apply to the result of another expression.
- Rust input supports `map` on vectors, `index_unchecked`, textures in a `RuntimeArray`, `vector_insert_dynamic`, checked integer vector arithmetic, `to_cols_array_2d`, `Quat::from_affine3`, `Vec4::from` an array, subpass reads and `demote_to_helper_invocation`.
- Rust output compares and exchanges `float` buffer elements by their bits, and writes constructors of nested arrays.
- Rust output accepts 64-bit integers in constant blocks, such as `long long` arguments of CUDA kernels.
- Rust mesh and task entry points are read with their primitives, output arrays, per-primitive values and task payload, so they translate to OpenGL, HLSL, Slang, Metal and SPIR-V. Rust output also takes a mesh stage in GLSL's form, and a task and a mesh stage in one program can each have a payload variable of their own.
- Rust output reads 8-bit, 16-bit and one-byte `bool` members of constant blocks, and blocks in C's layout that rust-gpu's uniform rules do not allow, from 32-bit words.
- Rust output translates vectors of 8-, 16- and 64-bit integers and of half values, which spirv-std's glam does not have, with a definition of each type that the program names, and the built-in functions on them and on single 16-bit values.
- Rust and OpenCL C output give overloaded functions names of their own and call the overload that the argument types select.
- Rust input calls the operators that a program implements for its own types (`impl Mul for Complex`), and resolves `Self { .. }`, `Self::Output` and associated constants of type `Self`.
- Rust geometry and tessellation entry points are read with their primitives, vertex counts, spacing and winding, and their inputs and outputs, so they translate to OpenGL, HLSL, Slang and SPIR-V. Rust output writes `gl_in[i].gl_Position` and `gl_out[i].gl_Position` as rust-gpu's per-vertex arrays.
- Ray queries of `spirv_std::ray_tracing` are read from Rust: the `ray_query!` declaration, `initialize`, `proceed` and every getter, with the intersection kinds and the ray flags' methods. Rust output passes a ray query to a function by reference instead of refusing it.
- Rust ray tracing entry points are read with their payloads, hit attributes, callable data, shader record, `trace_ray` calls and ray flags, so they translate to OpenGL, HLSL, Slang and SPIR-V. Rust output reads `PrimitiveIndex()`, `InstanceIndex()`, `InstanceID()` and `GeometryIndex()` in ray stages, and a single component of a triangle hit's barycentrics.
- Rust output writes matrices with different numbers of columns and rows, such as `mat3x4`, in locals, storage buffers and constant blocks, the comma operator inside expressions, and `equal` and `notEqual` of Boolean vectors.
- Rust output passes module-scope variables that a function writes by reference, accepts swizzles as `out` and `inout` arguments, and accepts calls in which another argument reads the variable that the call writes.
- Rust output translates mesh, task, geometry, tessellation and ray tracing stages in the form each source language writes them: HLSL and Slang geometry streams, task payloads in shared memory, Metal mesh vertices and thread-group sizes, SPIR-V's declared built-in values, and the ray payloads, hit attributes and callable data that GLSL and SPIR-V declare as variables. It also translates helper invocations, `fwidthFine`, `fwidthCoarse`, 16-bit float numbers and the geometric functions of numbers.
- Rust tuples translate: a tuple type becomes a structure, and tuple expressions, fields and patterns, nested ones included, use its members. The `f32`, glam vector, quaternion and matrix methods that return tuples work too, such as `sin_cos`, `to_axis_angle`, `to_euler` and `to_scale_rotation_translation`.
- Rust `union` types translate: a field that is read after another was written returns the stored bytes.
- Rust `Option`, `Result` and enumerations with data translate: each type becomes a structure with a tag, and patterns, `?`, `let ... else`, comparisons and the usual methods, such as `map`, `and_then`, `unwrap_or` and `ok_or`, use its members. The checked integer methods, such as `checked_add`, and `try_normalize` return them.
- Workgroup memory that a rust-gpu entry point passes to helper functions stays the memory the whole workgroup shares: each helper is written once for every variable its calls pass. The length of a fixed-size Rust array is written as its size.
- Storage blocks with scalar or std140 layout are read from SPIR-V, as DXC writes `RWStructuredBuffer<float3>`, and written in WGSL. Metal output takes scalar blocks. A block std430 does not describe was refused before.
- The Slang reader accepts `loadAligned`, `storeAligned`, `asDynamicUniform`, `dynamic_uniform`, and `T is IInteger` for Slang's own interfaces.
- Slang's automatic differentiation: `fwd_diff` and `bwd_diff`, their derivatives of each other, `DifferentialPair`, `no_diff` and derivatives a program writes itself are read.
- Slang classes with one reference to each object, `spirv_asm` blocks that compute a value, options of unscoped enumerations, and raw, joined and printed string literals are read.
- Slang's `ConstantBuffer<T, Std430DataLayout>` and `ConstantBuffer<T, ScalarDataLayout>` keep the layout they name.
- Slang's `__isInt<T>`, `__type_equals`, `alignof`, `sizeof` with a data layout, `__naturalStrideOf`, `countof` and `getStringHash` are replaced by their values.
- Slang's `__stage_switch`, memory orders of `Atomic<T>`, `...WithWaveSync` barriers, `unorm` elements, `float1` and `float2x2 m = {}` translate.
- Slang structures that inherit from a structure, generic constructors and subscripts, enumerations as generic values, optional constraints with `T is I`, `$for`, `extern static const` with a value and `export struct A = B` translate to every target.
- Slang pointers to device memory (`Node*`, `Ptr<T>`, `nullptr`, `p->x`, `p[i]`, `&p[i].x` and pointer steps) are translated to SPIR-V, Slang and Vulkan GLSL.
- Slang's error handling, `throws`, `throw`, `try` and `do { } catch`, translates to every target.
- Slang functions with parameters `IFunc<R, A>` or `functype (A) -> R` translate to every target, for functions, objects with `operator()` and function expressions with a block body.
- Slang values of a generic interface (`IValue<float> v = a;`), and generic structures held by an interface value, are translated.
- Slang input reads values of an interface type (`IShape s = circle;`, parameters, results, arrays and members of them, `is`, `as` and `if (let b = s as Box)`), which become a structure with a type number. A resource that holds such a value is refused.
- Slang input reads `ParameterBlock<S>` and other structures that hold textures, samplers and buffers next to numbers. Each resource is declared by itself, with the descriptor set and binding slangc gives it, and functions and methods that take the structure get a copy per block. They were refused, or written as a structure no target accepts. `[[vk::binding]]` on a `uniform` parameter of an entry point is kept, and a constant buffer without members takes no binding, as in slangc.
- Slang output has sparse texture reads (`sparseTextureARB`, HLSL's `Status` operand) and samples with a minimum level of detail. A texel offset on a multisampled texture (`Texture2DMS.Load(P, sample, offset)`) is added to the coordinate in every language but HLSL; it was refused.
- Slang generics over any number of types or values (`each T`, `expand`, `countof`) translate to every target.
- `cbrt`, `expm1`, `log1p`, `erf`, `erfc`, `lgamma`, `tgamma`, `hypot`, `remainder`, `tanpi`, `asinpi`, `acospi`, `atanpi` and `atan2pi` translate to every target. Where a language has no such function, the output defines it in single precision within the error OpenCL C allows; `remainder` is exact.
- SPIR-V input takes the shader clock, the helper state, SPV_KHR_shader_ballot, partitioned subgroup operations, OpFmaKHR and SPV_KHR_expect_assume, and GLSL input takes GL_EXT_expect_assume.
- SPIR-V modules from slangc and glslang come out with plain loops and `if`/`else`: a `switch` that has nothing but a `default`, which these compilers wrap around bodies with early exits, is written as the statements in it. `OpQuantizeToF16` and `OpBitcast` between four 32-bit and two 64-bit components are read.
- SPIR-V input takes the composites of SPV_EXT_replicated_composites.
- Sparse texture reads in SPIR-V input (`OpImageSparse*`) are read as CrossGL's residency queries, so they reach GLSL, HLSL, Metal, Slang and SPIR-V output. Every target refused them before.
- A constant chosen by a specialization constant (`const int n = FLAG ? 1 : 2;`) is written in SPIR-V output, which refused it.
- Arrays of uniform blocks in SPIR-V input are read as `ConstantBuffer<T> blocks[N]` with the layout of the module; they were refused.
- CUDA and HIP programs may use the member functions of `std::array` (`size`, `front`, `back`, `at`, `data`, `fill`, `begin`, `end`), pass such arrays to templates, and hold them and named array types (`typedef float Row[3]`) in structures.
- Structures that hold pointers, such as a CUDA view or an OpenCL cursor, now translate to HLSL, GLSL, WGSL, SPIR-V, Slang and Rust. Each pointer becomes an index beside the structure, also where structures are nested, copied, passed to functions or returned from them.
- An array inside a structured buffer element, such as `int3 a[2]`, can be read and written whole.
- Slang and WGSL output write subgroup barriers and subgroup memory fences. WGSL has none, so it waits for the whole workgroup.
- Vulkan's subpass inputs are read from Slang (`SubpassInput<T>`) and written to Slang, and WGSL output reads them as textures at the fragment's pixel, as GLSL, HLSL and Metal output do.
- HLSL's `TriangleObjectPositions()` translates to SPIR-V, Slang and GLSL, and the same reads of a `RayQuery` to SPIR-V and Slang. GLSL's `gl_HitTriangleVertexPositionsEXT` translates to SPIR-V.
- CUDA device functions with warp intrinsics may return early: `if (row >= rows) return;` before a warp reduction is translated instead of refused.
- Metal's `atomic_compare_exchange_weak_explicit` and WGSL's `atomicCompareExchangeWeak` translate to SPIR-V, Slang and Mojo, in loop conditions too.
- WebGL output reads storage buffers from integer textures when a shader only reads them, so Metal vertex functions that take their vertices from a buffer translate. A `// crosstl-buffer-textures:` header tells the host which textures to bind.
- WebGL output now writes texture gathers from cube maps, with and without a depth comparison, as single samples. A texel beyond an edge of a face is read from the neighbouring face.
- WebGL output writes clip and cull distances, sample variables, `interpolateAt` functions, `sample` inputs and `noperspective` through the WebGL extensions that provide them, and enables those extensions in the shader, instead of refusing the program.
- WebGL output binds samplers with a fixed state, such as Metal's `constexpr sampler`, and lists their state in its `// crosstl-fixed-samplers:` header.
- WebGL output writes texture gathers, with offsets and depth comparisons too, as single samples of the same texels, and arrays of arrays as arrays of structures. WebGL 2 has neither, so such programs were refused.
- WebGL output declares the members of an input or output interface block, and of a structure with a location, as variables of their own, because WebGL 2 has blocks for uniforms only. A vertex and a fragment shader translated apart still link.
- Texture arrays without a length are translated to WebGL and GLSL ES. An array gets the length that its indices prove, or else the texture units that the other textures leave.
- WebGL output holds 64-bit integers in two 32-bit words, as WGSL output does.
- One-dimensional texture arrays, image arrays and depth textures are written to WGSL as two-dimensional ones of height one, and Slang output has `Sampler1DShadow` and `Sampler1DArrayShadow`.
- WGSL output takes barycentric weights, per-vertex fragment inputs and the draw index, with wgpu's extensions `wgpu_per_vertex` and `draw_index`.
- `GetAttributeAtVertex` translates to GLSL, SPIR-V and WGSL.
- WGSL input reads `textureGather`, `textureGatherCompare`, `textureSampleCompare` and `textureSampleCompareLevel` with an offset.
- WGSL output takes mesh and task stages, with their payload and per-primitive values, through wgpu's extension `wgpu_mesh_shader`.
- WGSL output takes ray generation, closest-hit, any-hit and miss shaders through wgpu's extension `wgpu_ray_tracing_pipeline`.
- WGSL output takes arrays of textures, storage images, samplers, storage buffers and constant buffers that are indexed at run time, also as arguments of a Metal entry point. Each element is a variable with a binding of its own.
- WGSL output computes the level of detail of a texture query, `textureQueryLod` or `CalculateLevelOfDetail`, from the derivatives of the coordinate. The limits set in the sampler are not known to a shader and do not count.
- Slang and WGSL output bind the samplers that a shader fixes itself, such as Metal's `constexpr sampler`, and list their state in the `crosstl-fixed-samplers` header. They were refused.
- WGSL helpers that read a texture through another sampler, or only fetch texels, no longer take a sampler that the host would have to bind for nothing.
- WGSL output reads the view index of multiview rendering as `@builtin(view_index)`, which naga takes and Tint does not.
- WGSL output writes 64-bit integers (`long`, `uint64_t`, `size_t`) as pairs of 32-bit words, with functions for the arithmetic, shifts, comparisons and conversions. WGSL has no 64-bit integer type, so every shader that used one was refused. Buffers keep their layout.
- `bitCount`, `findLSB`, `findMSB` and `bitfieldReverse` of 64-bit integers, and the functions of every source language that they stand for, translate to Metal, OpenGL, SPIR-V, Rust, Mojo and OpenCL C, which have 32-bit forms only.
- SPIR-V, HLSL and Slang output take every atomic operation on 64-bit integers in structured buffers and groupshared memory.
- HLSL's `Load<T>` and `Store<T>` of byte-address buffers take 64-bit integers, doubles, their vectors, and structures that hold them.
- `atomicInc` and `atomicDec` of CUDA and HIP translate to every target.
- Native Direct3D runtime runs read textures that have several mip levels.

### Improved

- Large programs, such as CUDA files with a hundred kernels, translate with about a fifth less work.
- GLSL output of compute shaders takes less time, because the generator no longer writes each program a second time to raise its `#version` line.
- GLSL output of large compute shaders takes about 40% less time. The ranges of variables that the generator notes on each expression no longer slow down every walk over the program, and the names of the built-in functions that a program calls are reserved before it is written.
- GLSL output is written once where it was written again for every rise of its `#version` line, unless the higher version changes a form in it. llama.cpp's `norm.metal` translates in 41 seconds instead of 59.
- Pointers that swap or choose between threadgroup arrays, as Stockham FFT kernels do, become indices into one array in HLSL, GLSL, SPIR-V, WGSL and Slang output. Every access used to ask which array it is in, and arrays of three-component vectors were refused.
- HLSL output of large programs that pass byte buffers to functions is about twice as fast: such a program was translated twice.
- CUDA files with many template kernels translate up to three times faster, and HLSL output finds the layouts of all helper pointers to 8-bit and 16-bit data in one pass.
- Metal files with many kernels translate faster to HLSL. In llama.cpp's `mul_mv.metal`, which has 123 kernels, two repeated searches took about a fifth of the time. Shader files with many function-like macros, common in CUDA and HLSL code, are read faster.
- Metal files with thousands of kernels, such as `reduce.metal` of MLX, translate faster: the type of a receiver, the name of a call and the place of a possible refusal are no longer searched in the whole file for each call.
- GLSL output that limits the level of detail of a sample no longer needs `GL_ARB_sparse_texture_clamp`, which Mesa and Apple drivers lack. Where a driver does not have it, the output defines the functions itself, unless the sample has an offset or compares with other than a 2D texture.
- Rust input declares a local with the scalar, vector or matrix type of its value instead of CrossGL's untyped `let`, so targets no longer refuse a value whose type they cannot tell, such as an unpacked vector or a wrapping subtraction.
- Translation does about a fifth less work on large programs: the names a program uses are read once, and the passes for wave operations, textures, atomics, warps, work graphs and other constructs it never names no longer search it. A CUDA, HIP or OpenCL C file with several kernels is refused for GLSL before its passes run, and so are CUDA warp intrinsics without a workgroup size.

### Fixed

- A compound assignment through an address read from HLSL, such as `pointer.Get() += 2` on a `float`, is translated to GLSL again instead of refused.
- Storage buffers that a GLSL or SPIR-V source binds at one descriptor set and binding, as llama.cpp's Vulkan shaders do to read packed data, are translated as views of one memory. HLSL output gave each a register of its own, so a write through one was not seen through the other, and the other targets refused them.
- HLSL output of a CrossGL program keeps a read-only and a written buffer at one binding number as its `t` and `u` registers.
- A structured buffer whose element has a member declared through a `typedef` translates to GLSL. It was refused with "the element type has no word layout".
- A Metal constant block whose small members (`bool`, `half`, `short`) start where std140 puts them is read byte for byte in SPIR-V, WGSL and Slang output. The bytes behind such a member were read as part of it.
- Metal's `texture.read(p, level)` and `get_width(level)` on an `access::read` texture keep their level. They read level 0. A write to a level other than 0 is refused.
- `[[threads_per_grid]]`, `[[threads_per_threadgroup]]`, `[[dispatch_threads_per_threadgroup]]`, `[[thread_execution_width]]` and Metal's other dispatch inputs are written with each target's own values. SPIR-V, Slang, HLSL, CUDA, HIP and Mojo output turned some of them into parameters that nothing sets. The region of a stage-in dispatch and the tile memory of a fragment function are refused.
- 8- and 16-bit members of unions, three-component vectors and structures in them work in SPIR-V, WGSL and Slang output.
- `u.half2_member[i] = x` writes the union in GLSL, HLSL and SPIR-V output, which passed a temporary value to a helper.
- WGSL output accepts functions with storage image parameters, `saturate(x) * n` with an unsigned `n`, and `switch` cases whose enumerators have another integer type than the selector.
- WGSL helpers that take two buffers under each other's names no longer mix them up, and a local with the name of a passed buffer is renamed instead of refused.
- Slang output accepts 16-bit vertex, instance and primitive indices, `half` comparison references, and levels of detail of any integer type.
- The translation of a program in which a function passes a texture to itself ends.
- HLSL and Slang output reads `.Load(i)` of a structured buffer of arrays, such as `StructuredBuffer<float[2]>`, through the structure that wraps the array. Both compilers used to reject the call.
- CUDA, HIP and OpenCL C input reads parameters that point to arrays, `float (*rows)[3]`. They were read as arrays of pointers.
- Slang, CUDA and HIP output write atomic loads and stores of a structure member read through a pointer.
- WGSL output accepts a Metal `constant` reference to an 8- or 16-bit integer, held in one word as elsewhere.
- Slang output leaves out Metal's thread limits, which it wrote as an unknown semantic.
- A 64-bit operand of a 32-bit atomic function, which HLSL's `InterlockedAdd(b[0], -2147483648)` has, is converted to the buffer's type instead of making invalid GLSL and HLSL.
- Kernels in which some invocations return before a workgroup barrier keep every invocation in step with it in HLSL, GLSL, SPIR-V, WGSL, Slang, OpenCL C and Rust output. Such barriers were undefined there, and Chromium's WGSL compiler refused them. WGSL and SPIR-V output accept a barrier in a helper function that nothing calls, as an included header leaves them.
- WGSL and Slang output did not round the results of a generic function called with bfloat16 values.
- Buffers of `bool` translate to Rust and OpenCL C, which store them as bytes, and structures with `bool` members in buffers of CUDA, HIP and Metal programs keep the layout of the host in every target.
- `select` with a boolean condition translates to CUDA, HIP, OpenCL C and Mojo.
- A WGSL or Rust uniform that is a number, vector, matrix or array keeps its set and binding in SPIR-V and Slang, and the buffers of a Metal kernel keep their numbers in SPIR-V next to an array of textures.
- A brace list passed to a function, such as `init({seed, id, 1, 1})` in Metal, becomes the constructor call of the parameter's type. Most outputs wrote the list as it was.
- HLSL output reads and writes an array of structured buffers without a declared layout by std430 rules, as it does a single buffer and as every other target does. `StructuredBuffer<vec3> b[2]` used to take HLSL's 12-byte stride. An array of buffers, or one buffer of it, can also be passed to a function when the buffer is stored as words. GLSL output writes a function that takes a whole array of buffers once per array. It used to declare the parameter as unsized arrays, which no compiler accepts.
- `++` and `--` of members of GLSL buffer blocks translate to Metal and Slang, and to HLSL also where their value is used, as in `items[count++] = v`. Metal and Slang output stepped a value that was only read, which their compilers reject, and HLSL output refused it. Metal output adds and subtracts a number and a matrix in a buffer block (`b.m += 1.0`), steps a matrix (`m++`), and runs a loop whose update writes a vector or matrix of a block. Slang output no longer ends such an update with a semicolon. The results did not compile.
- SPIR-V output reads and writes the members of a structure in a buffer through a local pointer (`P* s = &ps[1]; s->pos.xyz`), and functions of CUDA and HIP programs take pointers to structures with three-component vectors in SPIR-V and GLSL output.
- An array behind a buffer reference can be copied whole in SPIR-V and Slang output.
- SPIR-V output writes the members of byte structures through pointers (`q->r = 7`).
- CUDA and HIP programs that call `erff`, `erfcf`, `cbrtf`, `expm1f`, `log1pf`, `hypotf`, `lgammaf`, `tgammaf`, `remainderf`, `logbf`, `nanf` or the Bessel functions `j0f`, `j1f`, `y0f` and `y1f` translate to every target. `expm1` and `log1p` of double-precision values work in GLSL, HLSL, SPIR-V, Slang and Rust.
- CUDA and HIP programs may call a class `vec3`, `mat2` or another name of CrossGL's own types, and may reuse a local's name for a value of another type in an inner scope or give a local or a parameter the name of a member. The members or the operators of the wrong type were used before, or the program was refused.
- An optional Metal buffer argument without a number of its own (`[[function_constant(has_mask)]]` alone) gets the next buffer index, as in Metal. GLSL output of candle's attention kernels did not declare such arguments, and WGSL output gave them no binding.
- Metal `threadgroup` arrays with the initializer `{0}` are plain shared memory in every target. GLSL and Slang compilers rejected the output, and CUDA and HIP output gave each thread its own array.
- Another initial value of a `threadgroup` or `workgroup` variable is refused with `project.translate.workgroup-initializer-unsupported`. HLSL, GLSL and SPIR-V output left the value out, and CUDA, HIP and Rust output made the variable private. The ignored initializer of an HLSL `groupshared` variable is left out for every target.
- Writes of 8- and 16-bit parts through a pointer now also work for 64-bit local variables, such as `((thread uchar*)&wide)[5] = 3`.
- Loops that declare several variables no longer stop the translation of kernels with pointers in structures or CUDA warp functions.
- HLSL output of a kernel whose own shared arrays take all 32,768 bytes that Direct3D allows can use `simdgroup_index_in_threadgroup`.
- HLSL, GLSL, SPIR-V and Slang output translate compound assignments and increments whose index has an effect inside an expression, such as `sum = (x[i++] *= 1.5f)` or `old = bytes[i++]++`. They were refused where the target computes in another type.
- `x *= f(x)`, where `f` changes `x`, reads the changed value in SPIR-V, WGSL and Slang output as it does in Metal, CUDA and OpenCL C.
- x *= f(x), where f changes x and returns a float, reads the changed x in SPIR-V, WGSL, Slang, Rust and Mojo output, as C++17 and HLSL define it.
- CUDA and HIP output initializes a table of computed vectors, as `__constant float2 d[2] = {(float2)(1, 0) * s, ...}` is in OpenCL C, with constant expressions. `M_PI_F` and `FLT_MAX` are written as values in CUDA and HIP, `M_PI` and its relatives in OpenCL C, Rust, Mojo, WGSL and Slang, which do not declare them.
- Enumerators that are computed from others, such as `Large = Small << 2`, have their values in every target. SPIR-V output gave them the number behind the previous one, and GLSL output counted on from 0 behind them.
- CUDA, HIP and Rust output read the members of a Metal kernel's `constant T&` at the bytes Metal gives them. A `float` after a `float3` was read 4 bytes too early.
- WGSL output takes 64-bit constants whose value is computed from other constants or from `sizeof(a) / sizeof(a[0])`.
- CUDA and HIP output copies an array parameter that a function changes without returning it, so the caller's array keeps its values as it does in GLSL, HLSL and WGSL.
- CUDA and HIP output keep static brace-initialized `__constant__` vectors that read file-scope constants, and unpack non-static brace initializers into vector constructors instead of passing a brace list to `make_floatN` (#5782).
- Conditions such as `a < n && x[a] > x[b]` in CUDA, HIP and OpenCL C are read as comparisons, not as a declaration with a template type.
- Pointers into `__constant__` tables of CUDA and HIP programs, as in `unsigned int* d = &c[row][0]`, translate to HLSL, GLSL, SPIR-V, Slang, Rust and OpenCL C. Rust output holds two-dimensional tables of a constant block.
- CUDA and HIP output write a member of a dereferenced pointer as `(*p).x`, and declare half vectors in shared memory.
- A CUDA or HIP kernel that adds to or exchanges a `float` in a buffer (`atomicAdd(&sums[i], x)`) translates to OpenGL.
- CUDA, HIP and OpenCL C output finds the type of a generic function's pointer parameter from the buffer passed to it, and `(uintptr_t)pointer` becomes the pointer's address. CUDA input reads `uintptr_t`, `intptr_t`, `nv_bfloat16` and HIP's bfloat16 names.
- CUDA output: a kernel input for the size of its group or the number of groups reads `blockDim` or `gridDim`; it was left as an argument of the kernel, which no host passes.
- CUDA and HIP output compiles arithmetic between a half-precision vector and a scalar, the built-in functions of half-precision vectors and conversions between them and other vectors. HIP output writes `f16vec2` as a structure of its own, because the vector type of ROCm has no public lanes or operators.
- CUDA and HIP output rename resources and constants that have the name of a C library function, such as `time`, and convert both operands of `min` and `max` to `double` when one is a `double`.
- CUDA and HIP output copies `out` and `inout` arguments that a reference cannot bind to, such as matrix columns, swizzles and overlapping variables, into temporaries and back. Functions may return arrays, and `m *= n` and `v *= m` compile.
- CUDA and HIP output now know the type of a structure constructor. After `var p = P(vec2(1.0, 2.0), 3.0);`, vector arithmetic and swizzles of `p.a` were written as C++ that `float2` does not support, and CUDA refused `p` as an `inout` argument.
- CUDA and HIP functions that launch kernels are marked `@host_function` in CrossGL and left out of every shader. Their host types no longer make a target refuse the kernels.
- CUDA and HIP input runs the constructors of the elements of a member array and of a local array when the program gives them no value. The members kept undefined values before, or the array was refused.
- CUDA and HIP output pass a pointer that a function changes, `thread float*& p` in Metal, by reference. The caller kept its old pointer before.
- CUDA and HIP `for (auto& x : a)` writes the elements of `a`; the writes were lost. It also goes over structures with `begin()` and `end()`, and a member function may return a pointer into its structure.
- CUDA and HIP functions that return a brace list, such as `return {x, 2};`, now return its values. Before, every target silently returned zero.
- CUDA and HIP calls that pass elements of shared memory by reference, such as `swap(row[i], row[j])`, are written as the body of the function, so both elements keep their writes. `__dp4a` and comparisons of a buffer with `nullptr` are read too.
- CUDA and HIP output has 64-bit signed atomic add, exchange, compare-exchange, and, or and xor.
- CUDA and HIP input: a `static __device__` variable inside a function is one buffer that every invocation shares, and a `static __constant__` variable with an initializer is a constant of its function and takes no binding.
- CUDA and HIP input declares the constant static members of a structure, `static constexpr int N = 4;`, as constants of the program, and reads `S::N`. They were members of every object before, which gave the other members wrong values in brace lists. CUDA, HIP and OpenCL C output writes the size of a member array that a constant names as a number.
- CUDA input keeps structures declared with `__attribute__((packed))`, and refuses a buffer of structures whose packing, member alignment, bit-fields or virtual functions no CrossGL layout reproduces, instead of reading their members at the wrong offsets.
- CUDA and HIP input calls the constructors, operators and default member values that a structure defines, and writes through the references its member functions return. A constructor with a body, a default member value and an `operator==` were ignored before in CUDA, which gave wrong values. A brace list that leaves out members, `P{.b = 1.0f}`, gives them their default values, or zero.
- CUDA and HIP templates that are called with pointers now translate to SPIR-V, WGSL and HLSL for every element type. SPIR-V and WGSL output refused all of them, and HLSL output those with 8- and 16-bit elements.
- Wave and quad operations on vectors in CUDA and HIP output work on each component. They passed the vector to shuffles that take scalars only, which did not compile.
- CUDA, HIP, Mojo and Rust output writes enumerations with data as structures, and declares the ones that only a specialized generic function returns. OpenCL C output knows the type of a variable that such a function initializes.
- A program that casts a pointer to a local and also declares a function without a body, such as a template before its specialisations, translates again. It stopped with an internal error on every target.
- CUDA and HIP templates whose types come from a structure's specialization (`typename vec4<T>::Type* positions`) are instantiated, and a program may declare `typedef unsigned int uint;`.
- Metal depth textures read through a sampler with pixel coordinates (`coord::pixel`) now translate to every target, as texel fetches.
- HLSL and Slang output of a shader that reads the base vertex or base instance adds the base to vertex and instance indices that include it (`gl_VertexID`, `gl_VertexIndex`, `gl_InstanceIndex`, MSL `[[vertex_id]]`, `[[instance_id]]`). `gl_VertexIndex - gl_BaseVertex` used to subtract the base from Direct3D's `SV_VertexID`, which excludes it already.
- The two fragment outputs of dual-source blending translate to HLSL as SV_Target0 and SV_Target1 instead of being refused, keep their index in Metal output, and are imported from HLSL's vk::index.
- OpenCL C and Mojo output writes structures without members. OpenCL C refused them, and the Mojo compiler rejected them.
- CUDA and HIP buffers of structures with an enumeration keep the offsets that the host uses. A `float3` after an enumeration was read from std430's offset, and HLSL output left enumerations in kernel arguments unread.
- CUDA and HIP output assigns a whole array, as WGSL programs do with `tile = array<f32, 16>()`, with a loop or element by element instead of refusing it.
- Two functions of one program can now name their fixed samplers alike when only one of them becomes texel fetches; the other sampler used to be refused.
- SPIR-V, WGSL and OpenGL output convert sums and products of `float` matrices to half matrices, such as `half2x4(a * scale)`. They refused them as operands of an unknown type.
- Project runs accept function constants and specialization constants whose number is an expression of literals and macros, such as `[[function_constant(FC_BASE + 0)]]` in llama.cpp; they refused every such program. A Metal function constant with a default keeps the default when its number is an expression.
- A generic function called with a mixed expression takes its type from the usual arithmetic conversions: `f(int_value * uint_value)` picks the `uint` version. GLSL, HLSL, Metal, Slang, CUDA, HIP and Mojo output picked the `int` one, which divides and compares large values wrongly. Calls given `-x`, `~x`, `x++` or a function such as `sin(x)`, which some targets refused, are accepted too.
- A generic function can size an array by an expression of its value parameters, conditions included, in CUDA, HIP, OpenCL C, Rust and SPIR-V output, and in programs read from CUDA and HIP. OpenCL C output takes every generic function, and CUDA, HIP and Mojo output deduce type arguments from buffer elements and built-in calls.
- Generic functions deduce the element type of an array parameter, as in `T offset(T position[16])`, in every output that instantiates them.
- Casts of CUDA and HIP pointers, as in `*(float*)&bits[i]`, translate to Metal, and pointers to shared memory convert to Mojo's generic pointers where a variable or function takes one.
- SPIR-V, WGSL and Slang output refused generic functions that take a pointer into a buffer, and SPIR-V output refused CUDA functions that take a pointer to vectors.
- CUDA, HIP, OpenCL C and Rust output declare every structure that a generic function, a buffer or another generic structure makes from a generic one, such as `Box<float>`. CUDA and HIP output used the structure without declaring it, and OpenCL C and Rust output refused it.
- GLSL ES output reads arrays of byte address buffers with constant indices, as the language asks.
- GLSL output keeps the bits of `asuint`, `asint` and `asfloat` of a call: `asuint(findMSB(x))` was written as `floatBitsToUint(findMSB(x))`, which converts the integer to a float first. A constant given to `OpBitFieldUExtract` is read as unsigned. The variables Slang output adds for the results of atomic operations no longer take the name of a variable that the function declares later.
- OpenGL ES output that indexes an array of uniform or storage blocks with a variable declares `#version 320 es`, the first version that allows it, and WebGL output refuses it. glslang rejected both.
- GLSL output translates atomic operations on float members of storage blocks, such as `atomicAdd(st.total, x)`, which it refused.
- A GLSL storage block without an instance name, such as `buffer B`, next to a uniform block with a member `b` was refused.
- HLSL and Slang output read and write double scalars, vectors and matrices in GLSL buffer blocks. Storing a matrix that is computed from its own old value, as in m = transpose(m), no longer reads columns it has already written.
- GLSL output with several stages in one source compiles with glslang and glslc without a macro from the host for its tessellation and ray generation stages too, and declares ray payloads, hit attributes and task payloads only for the stages that use them.
- GLSL input keeps `0.1lf` a `double` in arithmetic of literals, such as `float(0.1lf * 3.3lf)`, which other targets computed in single precision.
- GLSL ES and WebGL output selects a run-time element of a uniform or storage block array with comparisons, since those languages index such arrays with constants only. The output used to be rejected by the compiler.
- GLSL's explicit types `uint32_t`, `u32vec2`, `float32_t` and the others of 32 and 64 bits, which every target refused.
- SPIR-V's `OpBitcast` between a number and a vector of smaller components, as in `unpack8` and `pack32`, which every target refused, and `OpBitFieldSExtract` of an unsigned word, which did not extend the sign.
- OpenCL C and Mojo output of 16-bit floating-point values read through a pointer to another type.
- GLSL output now backs a Metal kernel threadgroup memory argument with a shared array whose element count the host defines with a macro after `#version`, named in the generated source. It used to refuse the kernel because the source gives no concrete extent (#5495).
- HLSL hull, domain and geometry shaders whose varyings have semantics without a fixed location, such as `WORLDPOS`, now translate to GLSL: they link to the vertex and fragment stages by name, or by location where a geometry shader receives and emits the same name.
- An 8-bit member of a GLSL or SPIR-V storage block reads and writes its own byte in Slang output, which used to refuse the block, and a write to one component of a 16-bit vector from SPIR-V compiles in HLSL and Slang.
- GLSL arithmetic and comparisons of two different 8- or 16-bit integer types convert the operands as GLSL does. They used to be refused, or compared without the conversion.
- GLSL output knows the type of a vertex output that is read back when another structure has a member of the same name.
- GLSL output accepts entry points that use their output structure as a value, as in `o = make(p)`, `fill(o)` or `Output o = {a, b}`, and vertex inputs that hold other structures.
- `layout(scalar) buffer B { vec3 v[]; }` in GLSL keeps its 12-byte elements: SPIR-V, WGSL, OpenGL and HLSL output read one every 16 bytes.
- `length()` of a GLSL block that holds only a runtime array is an `int` in every target. It was unsigned, so `data.length() - 5` of a shorter array became a large number.
- One GLSL source with tessellation stages and a fragment shader links again when the varyings have semantics without a fixed location, such as `WORLDPOS`, or none, as in Metal: both sides now declare the same locations. Hull, domain and pixel shaders of one HLSL file used to be refused.
- A `cbuffer` without a register no longer gets the OpenGL binding of a `ConstantBuffer<T>` variable in GLSL output, and `(float[2][3])0` gives a valid GLSL constructor.
- A Metal `constexpr sampler` in a function that no entry point calls no longer stops the translation to GLSL.
- HLSL output keeps a program-scope or aggregate-referenced threadgroup array of `bfloat` in 16 bits per element (`groupshared uint16_t`). Each element used to take a 32-bit word, so arrays above 16 KiB exceeded Direct3D's 32 KiB limit.
- The bits of a half read straight from a buffer (`as_type<ushort>(a[i])`) were those of a float in SPIR-V output, and invalid in WGSL output.
- A `half` multiplied by `M_SQRT1_2_F` or another `M_..._F` constant is a `float` product in GLSL output, which rounded it to `half`. SPIR-V, WGSL and Slang output refused it.
- SPIR-V and WGSL output give functions that differ in `half` and `float` parameters names of their own. A call of one was refused.
- `mix(0.04h, color.rgb, t)` of a scalar and a vector is translated to every target. SPIR-V, CUDA and HIP output refused it, and HLSL output rounded one component for all three.
- SPIR-V output accepts a scalar assigned to several components of a vector (`color.gb = 0`).
- WGSL and SPIR-V output now compute a `half` constant outside functions, such as `const half H = 1.0 / 3.0;` or `const half H = K;`, at translation time. WGSL output used to call a rounding function there, which naga rejected, and SPIR-V output refused the program.
- Metal output of a Metal program calls `unpack_unorm2x16_to_half` and `unpack_snorm2x16_to_half` again, because Apple's GPUs return other values than the conversion from `float` for the smallest components. A call of a packing function now has a type, so it can initialize an `auto` variable or decide a template argument.
- HLSL and Slang output now translates uniform blocks and push constants with 16-bit members (`float16_t`, `int16_t`, `uint16_t` and their vectors), which were refused. Each value is read from the bytes the source language gives it.
- HLSL's `HIT_KIND_TRIANGLE_FRONT_FACE` and `HIT_KIND_TRIANGLE_BACK_FACE` are no longer refused as undeclared.
- HLSL semantics named like a CrossGL attribute, such as `OFFSET`, `FORMAT` or `FLAT`, stay semantics. They were dropped or refused.
- HLSL casts between vectors, matrices, arrays and structures, such as `(float[4])v`, `(float4)a` and `(float2)s`, convert every component as DXC does. A cast to an instance of a struct template fills every member. A cast whose operand has a side effect, and one with too few components, is refused.
- An `inout` parameter of a vertex or fragment entry point starts with the stage input in GLSL, SPIR-V and Metal output, which read an undefined value. An `out` structure that an HLSL entry point fills or copies as a whole translates. `out` coverage, stencil, layer and viewport values keep their unsigned type in GLSL and SPIR-V output, and Metal and WGSL output takes `out` parameters next to a returned structure.
- HLSL output carries out atomicAdd, atomicMin, atomicMax, atomicExchange and atomicCompSwap on float values in GLSL buffer blocks, structured buffers and threadgroup memory.
- HLSL floating literals keep all their digits: 1e-12 was imported as 0. A literal with the suffix L is a double, 0.1f in a double context is the float value nearest 0.1, and 1.#INF is infinity.
- HLSL and GLSL output translates pointers cast to another element type that it refused, such as writes through `(device ushort*)words`, views as structures, matrices or `half` vectors, and views passed to helper functions. Views of buffers as `uchar4`, `short2`, `half4` and other vectors of 8- and 16-bit elements read the wrong bytes in HLSL and GLSL without an error, and so did compound writes to some components of a view (`((device ushort4*)words)[i].zw += v`) in SPIR-V, WGSL and Slang; both are fixed. SPIR-V output refuses the remaining pointers it cannot follow instead of reading the buffer's own elements.
- HLSL output of Metal buffers whose structures hold `packed_half3`, `ushort3` or `half2x2` members no longer fails, a column of a half matrix beside other half members is stored as halves instead of their bit patterns, and `p[i].m[0][1] = v` works in a buffer whose padding is declared.
- HLSL ray tracing output now compiles as a library that exports its functions: functions that take a texture, sampler or buffer are declared `static`, since DXC refuses to export them.
- HLSL output of Metal compute kernels compiles with a `ushort` thread index beside a SIMD-group index, a `const` variable that holds the result of an atomic, constant blocks of one name in two kernels, and a resource named `dx`, all of which DXC rejected. It also accepts `simdgroup_barrier`, which becomes a memory fence because Direct3D runs the lanes of a wave simultaneously, and a compound assignment to a 64-bit value whose right side calls a function that writes nothing. Metal programs with a structure such as `block_q5_K` no longer fail because a template of theirs has a parameter `K`.
- HLSL's `min16float`, `min16int` and the other minimum-precision types take 32 bits in constant, structured and byte-address buffers, as DXC lays them out. Translations took the members after them from wrong offsets.
- HLSL output accepts a 16-bit vector and a wider one in one operation, as HLSL, Slang and GLSL sources write it.
- HLSL constant buffers place `float1x3`, whose columns take a register each, as DXC does. The members after one were read from the wrong bytes in every target. Metal output places loose constants behind an array where HLSL has them.
- HLSL stage structures whose semantics overlap, such as `float3 c[2] : TEXCOORD2` before a member at `TEXCOORD3`, translate. Shaders written for Vulkan have them, where the stages link by location: the members keep their `[[vk::location]]`, or are counted in order as DXC does.
- A vertex shader that takes and returns one structure with a position, such as `V main(V input)` with `SV_Position`, translates to SPIR-V, WGSL and Slang. An array of structures in a vertex input takes consecutive semantics on every target, as in DXC. Both were refused.
- HLSL output no longer refuses two kernels that use one register for different buffers when a local variable of one kernel has the name of the other kernel's buffer.
- HLSL texture methods accept a texel offset given as one number, as in `t.SampleLevel(s, uv, 0, 0, status)`, and `Texture2DMS.Load` accepts an offset for every target. A sampler declared with a `t` register, whose class DXC ignores, translates to GLSL.
- HLSL output passes the subgroup number and the number of subgroups to the helper functions that read them.
- An HLSL `SubpassInput<float>` read returned four components, which gave invalid SPIR-V.
- HLSL output reads a member of a zero structure as `((S)0).member`; without the parentheses DXC refused it.
- Slang and WGSL output translate Metal helpers that read and write `x[i]` where the call passes the address of one local value, as in `tsum(&mean, buffer, lid)`. They were refused.
- An array of offsets written in the call, `textureGatherOffsets(s, p, ivec2[4](...))`, translates to every target with fragment shaders. Metal, HLSL, GLSL and WGSL output refused it.
- HLSL and Slang output now translates GLSL geometry and tessellation shaders that group their inputs and outputs in interface blocks, that hide one with a parameter or local of the same name, or that use them in overloaded functions. All three were refused or written as invalid code.
- Interpolation modifiers of Slang inputs reach SPIR-V, WGSL and Rust, `min` and `max` of HLSL, Metal and Slang skip a NaN operand in SPIR-V, and a gather with four offsets reads the right texel for each.
- Bit casts between vectors of different lane widths, such as Metal's `as_type<uchar4>(word)`, WGSL's `bitcast<vec2<f16>>(word)` and Slang's `bit_cast<half2>(word)`, now translate to every target; most targets refused them, and Mojo and Slang output kept casts that do not compile. A cast between types of different sizes is refused.
- HLSL output accepts buffer elements over 2,048 bytes and Metal `constant T&` arguments over 64 KB, which Direct3D cannot declare as they are. The elements are read as 32-bit words, and the arguments from a structured buffer, so the host binds them to a `t` register instead of a `b` register.
- Slang's and Metal's `min3`, `max3`, `median3`, their `fmin3` forms and `divide`, HLSL's `dst` and `AddUint64`, and the 16-bit bit casts and byte unpacking functions, and Metal's `signbit`, `distance_squared`, `length_squared` and packed colour functions (except the 565 format) translate to every target that lacks them; `clip` translates to WGSL and Rust. HLSL's exchange and bitwise compare-exchange of floats translate to WGSL, SPIR-V, GLSL, Metal, Rust and Slang, on structured and byte-address buffers. Slang output writes the atomics of byte-address buffers and group-shared variables, `WaveActiveAllEqual` of vectors, `EvaluateAttributeSnapped` and the size of append and consume buffers, and a signed `InterlockedMin` or `InterlockedMax` on a byte-address buffer no longer compares unsigned words. `GetDimensions` of writable multisampled HLSL textures translates to SPIR-V and Slang.
- Kernels in one Metal file whose `constant T& p` arguments share a name but not a buffer number each keep their own number. SPIR-V output gave them the number of the first kernel, so the later ones read the wrong buffer, and WGSL and Rust output refused the file.
- Mojo output gives constants of floating-point type and calls of mathematical functions on literals, `sqrt(2.0)`, their own type; Mojo took them for `Float64` and refused to mix them with `Float32`. OpenCL C output writes `powr`.
- Programs with many compute kernels translate in time proportional to their size again. The pass that flattens nested stage structures read every function once per entry point, which doubled the time of MLX's `binary.metal`.
- HLSL and SPIR-V output follow a pointer that moves through an array member of a local structure. SPIR-V compared and subtracted such pointers wrongly, and HLSL output was invalid.
- Local arrays of pointers into a buffer may be filled with stepped casts and results of helpers, such as `rows[k] = (device const float2*)(row(src, k) + 2)`, and passed to helpers, in HLSL, GLSL, SPIR-V, WGSL, Slang and Rust output.
- OpenGL and Vulkan output of a mesh shader wrote its position to an ordinary output when the fragment shader's input structure contains the vertex structure, as Metal programs nest it, so nothing was drawn. Fragment inputs that a mesh shader writes per primitive now have `perprimitiveEXT`, and GLSL mesh outputs no longer clash with locals, constants or each other.
- Helpers that write the outputs or the payload of a GLSL or SPIR-V mesh or task stage are written out in the entry point for HLSL, Metal, Slang, WGSL, SPIR-V and Rust output, which refused them.
- Metal output keeps 16-bit members and elements of HLSL buffers at their width and offsets, and converts what it stores to 16- and 8-bit vectors, which Metal does not do by itself.
- Metal argument buffers with members that refer to other buffers (`constant Uniforms& uniforms`, `device float& total`) translate as if the members were pointers. CUDA, HIP and Mojo output no longer copies such data into the structure, and the other targets bind the buffer that the host encoded.
- Metal output accepts writes and atomic operations through the `device` pointers and references of a structure in `constant` memory, and keeps `alignof` of a structure that holds pointers.
- Metal output keeps a cast of an array to an aligned byte record when the array decays to a pointer, as in `(threadgroup Bytes*)(tile + 2)`. It was refused with `source-alignment-unproven`, while `&tile[2]` was accepted (#2171).
- CUDA and HIP functions that receive an array member of a structure (`fill(state->data, 8)`) translate to Metal, with the address space of the structure.
- Metal input translates pointers to arrays, such as `device float (*rows)[4]`, as pointers to their elements: `rows[i][j]` reads element `i * 4 + j`, and `rows + 1` moves by four. Such a parameter used to become four separate pointers, or the program was refused. The same holds for `device float m[][4] [[buffer(0)]]`, references to a row and casts to such a pointer. A pointer to a named array type, `device Weights*` after `typedef float Weights[4]`, translates the same way, and an unused `using Grid = int[2][3];` is no longer a parser error.
- Metal input and output support references to arrays declared in a function (`thread T (&row)[N] = m[i];`): a function template can take one, and Metal output writes the declarator that Apple's compiler accepts.
- Metal input reads arrays of structures declared `struct alignas(4) Name`, and no longer confuses a call of a library function or `numeric_limits<T>::min()` with a function template of the same name in another namespace. PyTorch's `Copy` and `LinearAlgebra` kernels translate.
- Metal input translates a function template that deduces the pointer of an atomic operation, such as `template <typename C> void append(C counter)` called with `device` and `threadgroup` counters. Each call gets a function over the pointer it passes; Metal output refused the operation before.
- Host reflection of Metal output finds entry points with attributes before the stage keyword and stages written as attributes, such as `[[max_total_threads_per_threadgroup(64)]] kernel void f` and `[[mesh]] void f`. Projects refused to translate a kernel with a thread limit from Metal to Metal when they set a workgroup size.
- Metal input defines `__HAVE_BFLOAT__` for Metal 3.1 and later, as the Metal compiler does. Without it, kernels such as candle's attention fell back to a software `bfloat` structure.
- Metal input reads MLX's quantized matrix products (`affine_qmm_t`, `affine_gather_qmm_rhs` and their `fp_` versions). Member calls of objects passed beside written template arguments, `loop<true, false>(rows, loader, block, 4)`, are resolved, where some stayed unlowered in Metal output, and a member function finds the function templates of its class's namespace.
- Metal output keeps the memory of a pointer that a function template takes by an open type (`template <typename W> void decode(..., W out)`). `threadgroup` was lost, so Apple's compiler rejected the call.
- A `static_assert` that depends on the parameters of a function template nothing calls is no longer refused.
- Metal input keeps the methods that follow a constructor with brace member initializers, such as `Box(float a, float b) : x{a, b}, y{b, a} {}`.
- 8-bit members of a Metal `constant` structure, such as `char pad` or `uchar4 color`, are read from their own bytes in HLSL constant blocks.
- `[[sample_mask]]` outputs of Metal compile in GLSL, whose `gl_SampleMask` is signed.
- Metal's statement attributes, such as `[[fallthrough]]`, `[[likely]]` and `[[clang::loop(unroll)]]`, are read.
- Metal output places the 8-bit members of GLSL, SPIR-V and Slang buffers at the source's bytes, and accepts arrays of three-component 8- and 16-bit vectors.
- Metal input resolves alias templates that name the result of calling a function object, such as `result_of<F, T, T>` in PyTorch's unary and binary kernels, to the type the selected call operator returns.
- Metal classes that convert to scalars work in every place that needs a scalar. A class used as a condition, a function argument, a subscript or a value stored in a buffer was written as the structure itself, which no target compiles, and a conversion operator template (`template <typename T> operator T() const`) was refused.
- Metal input instantiates the function templates that constructors, member initializers and default member initializers call. Such a call used to name a function nothing declares, or ran the first overload whatever its argument types were.
- Metal template functions called with a texture whose access is only spelled on one side, or with a number that converts to a parameter named by a `typedef`, are now specialized, as are templates that arrive through `#import`.
- Metal input instantiates function templates that define a local union or structure over their parameters, that size a vector by one, or that name a member type of a specialized trait structure through an alias template, instead of refusing them. A struct template used with its default arguments no longer clashes with its own primary template.
- Metal input treats a template argument such as `N + 1` as its value once `N` is known, so `Looped<2 + 1, int>` and `Looped<3, int>` are one structure. A recursive structure template with such arguments could be written out again and again under ever longer names without ending.
- A Metal file whose entry points use one name for different resources translates to one valid HLSL file. Post-tessellation functions that read no control points translate to HLSL and Slang, and `ushort` view and sample indices to types that DXC accepts.
- Metal output writes `atomicMin` and `atomicMax` of a `float` (GLSL's `GL_EXT_shader_atomic_float2`), which it refused. Atomic addition and exchange of a `float` in threadgroup memory no longer need Metal 4.1.
- Metal input translates functions passed to function pointer and function reference parameters by copying the called function for each function passed, and refuses a pointer that does not name one function. It also expands function templates with a parameter pack, folds and `sizeof...`, and reads `__func__`, `device auto*` locals and the result types of atomic functions.
- Metal kernels that use a template of function objects directly, `Op<float> op; op(a, b)`, translate to targets without templates; they were refused when the file has no function template. `this->operator()(...)` in such a template and a local object named like a function template, as in candle's reductions, translate too.
- Metal output binds the sampler of a GLSL `sampler2D` that is only read with `textureGather`. It used a sampler it did not declare.
- Metal output keeps the address space of a pointer argument when it specializes a generic helper from that argument. A helper called with `constant` buffers now declares `constant` pointer parameters instead of bare pointers that the Metal compiler rejects (#5490).
- Values that a Metal shader reads from a half texture are half values in arithmetic, as Metal defines them. HLSL output refused such programs, and other targets computed with values that were never rounded to half.
- Metal input reads conditions such as `i < n && j > (k)` and `a.x < b.x && a.y > -1.0f` as two comparisons, not as a template argument list.
- WGSL output accepts more Metal kernels: `fabs`, a `simd_max` of a `select`, threadgroup memory sized by a `const` local, a local variable named like another kernel's buffer, and several kernels whose constant structs share a binding. Slang output converts a `constant uint& n` argument in `t += n`, which slangc rejected. A number as the condition of `select`, as in Metal's `select(1, -1, bits & 4)`, is converted to `bool`, and Slang output writes a matrix cell at a dynamic column index.
- Metal input resolves more of the calls in template libraries such as PyTorch's: arguments that are elements of `array<T, N>`, bitwise, comparison and logical arguments, calls that spell or deduce their result type (`load<float>(p)`, `to_vec(p.strides)`), nested calls of a library's own `min` and `max`, functor overloads selected by a variable template, overloads told apart by their argument count, C-style vector casts and conditional arguments with one vector arm. Constrained templates that only unused code names no longer stop a translation, and `::metal::numeric_limits<T>::max()` keeps its value.
- Metal input: more templates of large kernel libraries are instantiated as Metal instantiates them. A functor passed to a helper keeps its static members and call operators; overloads for a value and for a struct such as `Pair<T>`, and overloads that differ in a pointer's address space, are told apart, also when they share the name of a SIMD-group function; a boolean variable template, a default argument named through an alias template and an array parameter without an address space resolve; a template that calls a `precise` function is written once per type; and a comparison through a conversion operator compares the converted scalars. Templates that nothing instantiates no longer refuse a program for a member, a trait or a constant of their parameters.
- Metal output gives `simd_shuffle_and_fill_down` and the quad-group shifts and prefix functions their result type, so that a bit cast of one translates again, as in PyTorch's `ReduceOps.metal`.
- Metal input reads more of what large headers contain: `metal::ldexp`, `metal::mulhi` and other library functions called with their namespace, `const float table[]` parameters, function names qualified from an enclosing namespace, one name in two namespaces called from a member function, enablers over the source's own variable templates, and prototypes of templates defined elsewhere. Recursive functions and generic definitions that nothing an entry point reaches uses no longer stop a translation.
- Metal input deduces template arguments from casts through trait aliases, array parameters, `metal::array` elements, braced arguments, references to member arrays and results of nested functor calls, and instantiates struct templates with a dependent `alignas`. A local reference to a structure member is replaced by the member it names.
- Metal input keeps `__attribute__((aligned(16)))` on a structure. It was dropped, so a buffer of such structures was read with the stride of the unaligned one. `alignas` and `aligned` on a member translate when they move no member, and are refused with a diagnostic when they do; both were parser errors.
- Operators that a Metal structure defines itself, as in `V operator+(V o) const`, `friend V operator*(V, float)` and `device V& operator+=(V o) device`, translate as calls of their bodies. They were left out, so that HLSL added the members instead. Bitwise, shift, `!` and `~` operators work as members and as free functions, and an operator that has no function is refused.
- A Metal structure template can name itself without its arguments: `Vec add(Vec o) const` in `template <typename T, int N> struct Vec`.
- Members and subscripts of `auto` variables and of computed structures translate: `auto y = a + b; y.norm()`, `(a + b)[1]`.
- `*this` as a value translates, references that members return may name elements of `metal::array` and columns of matrices, and a function that returns a value may return what such a member refers to.
- A parameter of one Metal function no longer hides a buffer of the same name in the functions after it.
- Members of type `metal::array` accept an element count that names a constant of a namespace, such as `lib::limits::rank`.
- Metal output takes storage blocks with 8- and 16-bit members from SPIR-V input.
- HLSL output accepts 16-bit texel coordinates, as in Metal's `texture.read(ushort2(p))`, instead of refusing them.
- SPIR-V output accepts a vertex output structure with `[[point_size]]` (or `gl_PointSize`) that the fragment stage takes too, when only the vertex stage writes the member.
- Metal output accepts 8- and 16-bit integers in SIMD-group and quad-group functions, such as `simd_sum` of a `ushort` and `simd_shuffle_down` of a `char4`, which it refused.
- Metal input calls the function object that is a member of another one when a pending template call keeps its structure, as in candle's `reduce.metal`. Metal output kept `src[indexer(i)]` for a structure `indexer`, which Apple's compiler rejects.
- Metal output sets a pointer to `nullptr` instead of to `&nullptr`, which Apple's compiler rejects, and Metal input reads `NULL` as `nullptr`.
- Metal input: the constants of `numeric_limits`, such as `digits` and `is_signed`, are folded, the limits of a vector type apply to every component, and `infinity`, `quiet_NaN` and `epsilon` of an integer type are zero.
- Pointers to three-component vectors keep their stride. In Metal output a local pointer into a `packed_float3` buffer was declared `float3*`, which steps 16 bytes instead of 12. A pointer that a cast makes from other memory, `(device float3*)data` or `(device packed_float3*)data`, now steps 16 or 12 bytes on every target; HLSL and GLSL output stepped 12 for both or refused it.
- A pointer to a structure can be a condition in Metal input, as in `if (hit)`. It was refused as a conversion of the structure.
- `Sampler<float, lib::Source>` and `Sampler<float, Source>` are one type in Metal input where both name the structure `lib::Source`, and a type that an alias names inside a nested namespace (`detail::Math<T>::type`) is found where the alias is used outside it.
- Metal input reads more of the C++ in reduction and normalization kernels: `this->operator()(a, b)`, `(*this)(a, b)` and `op.operator()(a)`, functors called through a pointer, functor objects with members that a `return` or an initializer builds and calls, structures whose constructors are all `= default`, program-scope constants as template arguments, `threadgroup T &name` parameters of member functions, calls whose result type is an alias of a structure, and specializations of `_numeric_limits_impl`.
- The default limit on Metal template specializations grows with the template calls that the source writes out, so a kernel that switches over many block sizes translates without a setting.
- `S(value)`, `(S)value` and `S{value}` of a structure value `S` copy it in every target. They wrote `value` into the first member and zero into the others.
- Metal output keeps the address space of `inout threadgroup` parameters, so they can be passed on by reference.
- A generic structure that holds an instance of itself, which has no finite size, is refused where a program uses it and left out where nothing does. Such a program made a translation run forever.
- Functions that only a member function of a structure calls can build and call functors, also after an earlier step has moved that member function out. The calls stayed as `next(i)` and were refused.
- A generic function that passes a member of type `T` on to an overload of its own name is no longer refused as recursive, and an unused function template no longer counts as used because a local variable has its name.
- A Metal function template called with all its template arguments written is chosen by the number of arguments among overloads, also when the type of an argument is not known.
- Metal input reads `operator[]` of a program's own structures, functions that return `::metal::array` or another type named from the global scope, overloads whose conditions compare enumerators or join a size with a trait (`sizeof(T) < 4 && is_integral_v<T>`), and arguments whose type is an alias from a structure.
- A `static_assert` or constant with `<` or `<=` no longer hides the functions after it from Metal input's call resolution.
- An unused constrained Metal template with the name of a concrete function is left out. It reached CrossGL as text that does not parse.
- Metal output passes an array member of a `constant` parameter on to another function (`put(params.strides)`).
- A Metal function template that takes a function as its template argument is chosen by the type of that function, as llama.cpp's `mmv_fn<kernel_mul_mv_t_t_disp<...>>` needs.
- A Metal function template can call another one that has a value parameter, `scale<T, 2>(x)`, also when it is itself called without template arguments. It was refused with "remains dependent on T".
- Metal template arguments are deduced from structures that only a typedef names, `typedef struct { ... } Args;`.
- `conditional_t<MODE == LOAD_NONZERO, uint, T>` with an enumerator in its condition names its type wherever Metal overloads depend on it.
- Metal output keeps `(device T*)((device char*)buffer + offset)` over a read-only buffer when the program only reads through it, and accepts a local `const` view of a writable buffer that is cast back to a writable pointer.
- Metal templates can take templates as arguments, `template <template <typename> class Op, typename T> struct Reduce`.
- Among overloaded Metal function templates, one that takes an argument unconverted is chosen over one that would convert it, such as `uint` over `uint3` for `tid.z`.
- A static member function that only a deduced call of a Metal function template needs, `using Op = OpFn<T>; Op::reduce(x)`, is translated with it.
- Static constant arrays of Metal structures, `static constant constexpr const float table[8][8] = {...}`, become constants of the program in every target. Reading one was refused.
- A member template that calls a functor given as its template argument keeps finding the functor's functions when it is only instantiated late.
- A Metal parameter whose type is a constant, `Int<4> stride` with `Int` an alias of an integral constant class, is read as its value by operators, subscripts and casts. Pointer offsets by one were refused, and other uses printed arithmetic on a structure.
- A Metal functor whose operands have an alias template's type, `using acc_t = opmath_t<T>;`, calls the function templates of that type from its members. The calls were refused, or could take the instance of another type.
- A constant of a member type of a local alias, `using tile_t = decltype(tile); ... tile_t::Frag::cols`, is read. It was refused as an undeclared name.
- The argument of a Metal function attribute can be a converted constant, `[[max_total_threads_per_threadgroup(static_cast<uint32_t>(1024))]]`.
- Large Metal programs translate faster: the importer no longer walks every function again for each method call on a computed object, or copies the source for each bracket it may read as a lambda, and Metal output no longer searches the rest of a block for the name of every local variable.
- Metal's `min(c, n)` with a `half3 c` and a `float n` converts `n` to `half` before it compares. The translation compared with the unrounded `n`. The same holds for the other library functions that take a scalar beside a vector, such as `max`, `clamp`, `mix`, `fmod`, `step` and `smoothstep`, and for integer vectors.
- Metal shaders translate when they pass a member of an argument buffer to a template function, declare argument buffers they never use, take sizeof of an array whose size comes from its initializer, call length_squared and distance_squared, or give a sampler's lod_clamp the largest float by name.
- Metal function templates with a parameter of a type of several words, `unsigned int` or `unsigned short`, translate to every target; only Metal output accepted them. `long int` and `short int` are read as `long` and `short`.
- Metal output accepts structures of buffer pointers that a kernel reads through a cast of an untyped buffer, `*(device Triangles*)((device char*)resources + stride * i)`, as in Apple's intersection query sample.
- `sizeof` of a structure translates from Metal to Metal.
- Metal input accepts a program-scope constant or an enumerator of a scoped enum as an explicit template argument, reads `make_signed_t` and `make_unsigned_t`, deduces template arguments of calls that also pass program-scope constants, and selects `template <> struct S<float2>` for `S<vec<float, 2>>`.
- Metal templates whose members have a type of another template (`typename Fragment<T, 8>::vector parts[N];`) no longer fail with an undeclared type, and such types, `vec<float, 2>` beside `float2` and members of members choose the right overload.
- GLSL output keeps a value parameter apart from a buffer of the same name.
- Accept calls of Metal functions that share a name and take different texture types when the output is Metal.
- Metal output keeps `[[max_total_threads_per_threadgroup(N)]]` of a kernel, which it dropped. A limit written with named constants, enumerators or template arguments becomes its number.
- Metal input reads an attribute between a function's name and its parameters: `kernel void k [[max_total_threads_per_threadgroup(64)]] (...)`.
- Metal input reads `struct alignas(16) S { ... };` and `union alignas(16) U { ... };` declared in a function, and `sizeof` and `alignof` of such structures.
- Metal output gives a push constant or an unbound block a buffer index that no entry parameter names.
- Metal output declares a local without a written type as `int64_t` or `uint64_t` when a 64-bit literal initializes it. `let big = 5000000000;` became an `int`, which lost the upper bits. A `double` literal there is now refused, like other `double` values.
- CUDA and HIP output converts a `half` beside a `float` or an integer, which their compilers find ambiguous, and Mojo output converts between `Float16` and other scalar types.
- Mojo output passes an array to a function that takes a pointer, and takes the address of an array element.
- Mojo output converts a byte component to the type of the variable it is assigned to, and the count of a vector shift to the vector's component type.
- Mojo's `//`, `%`, `//=` and `%=` in GPU kernels now round the quotient down as Mojo does, for negative integers and for floating-point operands. They were imported as CrossGL's truncating integer operators, and as an unrounded floating-point division.
- Mojo input wraps the results of 8- and 16-bit integer arithmetic at the operands' width, as Mojo does.
- Mojo output translates null pointers: assignments, comparisons, arguments and conditions such as `if (p)`. Mojo has no null pointer and rejected them.
- Mojo output passes swizzles, shared variables and one variable twice to `out` and `inout` parameters, uses shared arrays as whole values, and compiles vector functions of `double` and `half` values, literals passed to overloaded functions, and `i++` as a value.
- Mojo output declares pointer members of structures and argument buffers with an origin that Mojo accepts, and brace lists initialize structures with pointer members on every target.
- Mojo output computes the remainder of negative integers and floats as C, HLSL and MSL do. `-7 % 2` and `fmod(-7.0, 2.0)` had the sign of the divisor, because Mojo's `%` floors the quotient. A remainder of two `float3` buffer elements is no longer taken for an unsigned one in Mojo and OpenCL C output.
- Mojo output runs the side effects inside `&&`, `||` and `?:` operands only when the operator evaluates that operand, and supports the comma operator.
- Mojo output passes a shared array to a pointer parameter by address, not as a copy of its elements.
- Mojo output declares a shared scalar of a kernel function in shared memory, reads the work-item indices of SPIR-V programs, and rounds, adds and calls math functions on `double` values without converting them to `Float32`.
- Elements of an array of pointers can be moved with `+=`, `-=`, `++` and `--`, and pointed at another buffer, in SPIR-V, WGSL and Slang output. A function can point its pointer parameters into another buffer.
- Loops whose condition is a single name, such as `while (more) { put(a, b); }`, now translate, and `while (p) ++q;` no longer increments `p`.
- The values of a structure built with named members, such as Rust's `Pair { a: x, b: k }`, are converted to the types of the members, and OpenCL C output now writes such structures.
- A Metal kernel that moves a `half` or `uchar` buffer argument and then reads it as vectors, such as MLX's `gemv_wide`, keeps the buffer's elements in HLSL, GLSL, SPIR-V, WGSL, Slang and Rust output. The buffer became 32-bit words, or the kernel was refused.
- OpenGL output with `narrow_buffer_layout="source"` reads the members of a Metal `constant` structure from the bytes the source gives them.
- 8- and 16-bit numbers behind a buffer reference keep their size and offsets in SPIR-V and Vulkan GLSL output, which read and wrote 32 bits.
- An 8- or 16-bit element that a function updates through a pointer (`p[i] += x`, `p[i]++`) now wraps at its width in GLSL output, and in SPIR-V output of CUDA and HIP programs. The buffer kept the unwrapped value before. GLSL output also accepts `p[i]++` and `x++` used as a value for 16-bit integers.
- Uniform blocks with 8- and 16-bit members read the host's bytes in SPIR-V, WGSL and Slang output. Such a member was declared with 32 bits, so every member after it came from the wrong offset; the block is now words, and each member is taken from them at the offset its layout gives. Slang's `half` matrices have their rows and columns the right way round.
- SPIR-V and WGSL output translate arrays of 8- and 16-bit integer vectors that are written in braces, such as `const ushort4 masks[2] = {{1, 2, 4, 8}, {16, 32, 64, 128}}`. SPIR-V refused them, and WGSL output did not compile.
- Members and methods named in the arguments of a method that is called without an object, such as `get(get(x))`, are found in every target.
- Metal pointers that start as `nullptr`, or that a condition picks from two, now translate to HLSL and SPIR-V. HLSL output wrote them as C pointers, which DXC rejects, and SPIR-V refused them.
- WGSL, Slang and SPIR-V output lowers functions that get `nullptr` for a pointer a template does not use, and branches that a compile-time condition decides no longer keep a pointer from being lowered.
- `NULL` in CUDA, HIP and OpenCL C sources translates to every target, and OpenCL C and Metal output take null pointers from those sources.
- Casts between `double` and 64-bit integers and between half-precision values and 16-bit integers now work on every target that has those types. A Rust literal with an `i64` or `u64` suffix keeps its 64 bits; `1u64 << 40` used to become a 32-bit shift.
- WGSL and Slang output reads one-byte `bool` members of constant blocks in Metal's layout, which it refused before.
- OpenCL C output takes brace lists for vectors and structures, in declarations and assignments.
- OpenCL C output accepts a pointer that a condition chooses, a `const device` pointer local that points into a read-only buffer, and local structures that hold pointers.
- OpenCL C output copies program constants of array type into local arrays and builds array values that are passed to a function. Mojo output translates `atomicSub`.
- An OpenCL C image argument that comes before a buffer argument no longer gets the buffer's binding number.
- An OpenCL C constant structure whose members need padding before a vector, such as `struct { float a, b; uint3 n; uint c; }`, is laid out instead of refused.
- OpenCL C output passes read-only buffers and the addresses of their elements to functions that take a pointer.
- OpenCL C output names the address space of the pointers that helper functions take, so CUDA and HIP helpers with atomics on shared or global memory translate, and devices without the generic address space can run the kernels.
- OpenCL C input: `select` of single values with the result of a relational function translates to CUDA and HIP.
- A CUDA or HIP surface, and any other storage image with a texel format that is a kernel argument, translates to OpenCL C.
- OpenCL C output no longer unpacks a `float3` member that it declared unpacked when a kernel takes the structure by value.
- OpenCL C output compares the components of vectors one by one, as CrossGL does, keeps `groupshared` memory shared, returns the old value from `atomicCompareExchange` and computes `i *= 1.5` in `float`.
- GLSL output with non-uniform resource indices compiles in OpenGL again: `GL_EXT_nonuniform_qualifier` is asked for under Vulkan alone. A texture or image that such an index selects is now the one of each invocation in OpenGL, where drivers read one element for a whole group.
- In OpenGL output, an element of an array of storage or uniform buffers whose index is marked with `NonUniformResourceIndex` or `nonuniformEXT` is chosen with a loop, since OpenGL allows a dynamically uniform index only. Vulkan still reads it directly.
- Kernel arguments with `[[function_constant(...)]]` translate from Metal to every target, which declares them in every pipeline. HLSL and GLSL output of one kernel also keeps the buffers that the kernel does not read.
- `f16tof32(f32tof16(x))` rounds on Vulkan drivers that remove the pair of conversions, and a `dot4add_i8packed` result stored in an unsigned variable is converted in WGSL.
- CUDA and HIP comparisons in parentheses, `((v) < (lo)) ? (lo) : (((v) > (hi)) ? (hi) : (v))`, are no longer read as template arguments, and a `__device__ const` table with an initializer is a constant in every target.
- A write that covers the first bytes of a local variable, or a part of a 16-bit value, through a pointer to a smaller type (`((thread ushort*)&word)[0] = x;`) no longer becomes a call on the left of an assignment, and `++` and `--` work on such a part, in every target without pointers.
- An element of a pointer kept in a local array, such as `rows[k][i]`, is valid WGSL and Slang. Both subscripted a sum before.
- CUDA and HIP input: `(T*)p`, `reinterpret_cast<T*>(p)` and `reinterpret_cast<T&>(x)` import as CrossGL pointer casts instead of a call to an undeclared `ptr` function. Every target now reads and writes local variables as another type (`*(int*)&f`, `((float*)&v)[1]`, `*(Pair*)&words`), and CUDA, HIP, OpenCL C, Rust and Mojo output support buffers viewed as another type.
- Large programs with many pointer kernels translate several times faster to WGSL, Slang and SPIR-V, and one with more than 512 uses of its pointer functions is no longer refused.
- Slang and Rust output now refuse a structure that keeps a pointer into a buffer, and GLSL output an atomic operation on a read-only buffer. They wrote code that does not compile.
- A pointer that a function takes by reference and moves (`device T*& p`) keeps its new place for the caller in Slang and WGSL output, which lost the change, and in HLSL, GLSL and SPIR-V output for pointers into workgroup and local memory. A call may pass one pointer to two such parameters.
- A pointer that takes a buffer through two others, as in `a = rest; b = a + n; c = b + m;`, no longer reads the wrong buffer. This gave wrong values in llama.cpp's attention kernels whenever the cache length is not a multiple of 32 and there is a mask. HLSL and GLSL output now also translate a kernel that assigns one buffer argument to another inside a loop or condition.
- A kernel that returns early before a workgroup barrier may point into its threadgroup memory after that return. HLSL, GLSL and SPIR-V output formed such a pointer before the index it uses was declared, as in MLX's Fourier transforms.
- CUDA and HIP kernels that take a pointer to arrays, `float (*x)[3]` or `float x[][3]`, read a buffer of arrays, and functions that take such a pointer work with buffers and with local arrays on every target, also from OpenCL C. Rust, OpenCL C and WGSL output write buffers whose elements are arrays, HIP functions that take a pointer to a structure translate to SPIR-V, and OpenCL C output accepts `array + n`. A member or a row of an array passes as a pointer in GLSL, SPIR-V and Metal output too.
- Metal pointers to the rows of a local or shared array, `thread float (*rows)[3]`, reach every row in HLSL, GLSL, SPIR-V, WGSL, Slang and Rust output. Helpers that took one wrote only the first row, or were refused. A later row (`rows + 1`, `&m[i]`) and a member of a structure can be passed too.
- SPIR-V output dropped `precise` on stage outputs, structure members and `gl_Position`, and Slang output dropped it on parameters.
- Loose constants reach the shader in SPIR-V and WGSL output. A module variable such as `float4x4 mvp;` in HLSL or Slang is set by the host, but both targets declared a private variable that nothing wrote, so it always read zero. HLSL's are now the constant buffer `Globals` with HLSL's layout, and Slang's are the block `GlobalParams` that `slangc` binds first; `uniform` parameters of a Slang entry point become a push constant block.
- CUDA and HIP loops over arrays (`for (auto& row : m)`) write through references to rows, convert elements to a declared type, and work over shared arrays on every target.
- SPIR-V input reads ray queries as methods of `RayQuery`. The calls used to keep their GLSL names, which every target refused, and `OpRayQueryConfirmIntersectionKHR` and `OpRayQueryGenerateIntersectionKHR` were not read.
- GLSL output leaves out `GL_EXT_ray_tracing` in a program without a ray tracing stage, where glslang rejects it.
- HLSL and Slang output of GLSL and SPIR-V ray tracing shaders now translates the object-to-world and world-to-object matrices (`gl_ObjectToWorldEXT`, `gl_WorldToObjectEXT` and their 3x4 forms), which were refused.
- HLSL resources with a template spelling for their element, such as `RWStructuredBuffer<vector<uint64_t, 4> >`, `RWBuffer<vector<float, 4> >` and `RWTexture2D<vector<uint, 4> >`, translate like the ones with a plain name. They were refused, lost their integer type or gave HLSL that does not compile.
- OpenCL C's `convert_int_rte` and the other conversions that round to even translate to Rust.
- Writes to a column of a row-major matrix in a buffer or structure translate to every target: `b.m[i] = v`, `b.m[1].zw = v`, compound assignments, `++` and `--`, and a matrix or a column passed to an `out` or `inout` parameter. They were refused before, also from GLSL to GLSL.
- `row_major` integer matrices in structures and constant buffers are read row by row in GLSL output, which read them column by column.
- Rust `for` loops over arrays, slices and their iterators visit the elements: `iter`, `iter_mut`, `into_iter`, `copied`, `rev`, `skip`, `take`, `step_by`, `enumerate` and `zip` are read in any combination, and a write through `iter_mut` reaches the array. The loops were written as `for (int x = 0; x < values; x++)`. A loop variable that hides another local of its name no longer reads that local.
- Structures in Rust storage buffers, uniforms and push constants are read at rust-gpu's byte offsets on every target. Members after a `Vec3` were read at the offsets of std430 or std140 before. A storage buffer that holds one structure and buffers of arrays (`&[[Vec2; 2]]`) translate too.
- Workgroup memory that CUDA, HIP and OpenCL kernels declare in their body is shared in Rust output. Before, each invocation had its own copy.
- Rust output reads a uniform structure whose std140 layout differs from Rust's, such as one with a `vec3` after a `float` or a `mat3`, instead of refusing it.
- The Rust importer translates the constants (`ZERO`, `ONE`, `X`, …), `splat`, `from`, `extend`, `truncate`, `length_squared`, `distance`, `max_element`, `normalize_or_zero` and `reflect` of glam's `DVec2`, `DVec3` and `DVec4`. They were left as Rust text, although the same names worked for `Vec3`.
- Rust output refuses a block whose members have explicit offsets that the Rust structure does not have, instead of dropping the offsets.
- Rust shaders with generic functions now translate: each call uses an instance of the function for its type and constant arguments, named explicitly (`total::<3>(x)`) or taken from the values. Before, the type parameters were lost and every target refused the shader.
- Rust constants, statics and functions whose names CrossGL reserves (`half`, `output`) keep their meaning, and a constant with an attribute is no longer dropped.
- Rust's `kill()` translates to GLSL and HLSL, which refused it before.
- A Rust local that starts as an integer literal, as in `let mut i = 0;`, takes the type of its first typed use, such as `u32` or `u64`, instead of always being signed.
- Unsuffixed Rust integer literals take the 64-bit type of their context, and `i64` and `u64` suffixes are kept. `let mask: u64 = 1 << 40` used to become a 32-bit shift with an undefined result.
- A Rust `match`, `if` or `loop` that is an operand, as in `match k { 0 => 1, _ => 2 } + 3`, keeps the rest of the expression, and a `let` with a `match` as its value is declared with its type.
- Rust output keeps the location of each render target, types integer literals and switch labels by their place, and translates Metal's memory fences and weak compare-exchange, `atomicSub` and the level of detail of array textures. Mojo output compiles for local variables named like its math helpers, `pow` of doubles, 64-bit atomics, vector shifts, bit positions of vectors and nested array constructors.
- Rust input no longer takes exponential time for long expressions in programs that implement operators, and an operator implementation that calls another implementation of the same operator with a matrix column is no longer refused as recursion.
- Rust output takes a built-in input that a compute shader reads by two names, such as a parameter and `gl_SubgroupInvocationID`, once. rust-gpu refused the second entry-point variable.
- Rust output refuses the second source of dual-source blending and a varying placed at a component of a location, which rust-gpu cannot declare. It wrote two variables at one location before.
- Rust helper functions that take a slice, `&[T]` or `&mut [T]`, translate to every target: each buffer or array passed gets its own copy of the function, and `len()` gives the length of the buffer.
- Rust and Mojo output binds a GLSL storage block whose variable name a function uses again. Rust output accepts storage blocks with members before a runtime array, shared arrays used as whole values, and the size of a 1D texture array.
- Rust output keeps the value of an integer that becomes a wider one of the other sign, such as `(int)byte`. rust-gpu extended it by the wrong sign, so a byte of 250 became -6.
- A structure that is zero has zero matrices in Rust output, where the default of a matrix is the identity, and `S()` of a structure with members compiles.
- HLSL and GLSL output writes `device T&` and `threadgroup T&` parameters of Metal helpers in place. They were copied in and out of the helper, so writes of other threads to the same object were lost. Pointers to a member of a buffer's element, to one threadgroup variable and to a uniform structure translate to HLSL, GLSL, SPIR-V, WGSL and Slang too.
- Slang output reads signed specialization constants so that slangc writes valid SPIR-V when a program also uses 8-, 16- or 64-bit integers, and SPIR-V and WGSL output convert a `float` matrix that a function returns to a half matrix.
- `sinf(2 * M_PI * x)` and the other single-precision functions of CUDA and HIP round a `double` argument to `float`, so targets without 64-bit mathematics take it.
- Slang's `ConstantBuffer<float4>` keeps its own binding in SPIR-V output, which put it in a block of loose uniforms at another one, and is a structure in HLSL output, where DXC accepts nothing else. Constant buffers and other resources of a Slang module take the bindings `slangc` gives them.
- An enumeration that names an 8-, 16- or 64-bit type, as in `enum class Kind : unsigned char`, keeps its size in structures and buffers. Most targets gave it 32 bits, which moved the members behind it.
- Slang input reads a structure with several `operator()`, converts `Optional<int>` to `Optional<float>`, and gives a structure the default methods of a generic interface such as `IFoo<int>`.
- Slang input converts an argument of an `out` or `inout` parameter both ways (`uint c; next(c);` with `inout int`), joins the two values of `select(c, 1, 2.5)`, reads `bit_cast` between `double` and 64-bit integers and between `half` and 16-bit ones, and gives a generic structure the methods of an extension only where the extension's constraint holds. An extension of one copy of a generic structure (`extension Box<int>`) belongs to that copy only, `static_assert` in a generic function is checked per copy, and `uint8_t4` and `vector<int16_t, 2>` get their CrossGL names.
- Slang input reads `Append`, `Consume`, `IncrementCounter` and `DecrementCounter`. Metal output used to copy the calls, and GLSL and WGSL output refused them.
- Slang's `defer` statements also run at `break` and `continue`, and after a returned value is computed.
- Methods of an `export`ed Slang structure are no longer dropped, and `sizeof` no longer counts properties.
- Slang output takes Metal's `half4 texel = texture.read(position)` of a `texture2d<half>`, and `half4`, `int4` and `uint4` for the first colour attachment, instead of refusing them.
- A Slang generic function called with arguments of different types for one type parameter, such as `pick(1, 2.5)`, computes in the type the arguments join to, as slangc does, instead of the first argument's type.
- Slang input reads types that belong to a structure: `This`, `typealias` members, `T.Element` of an interface's `associatedtype`, and structures and enumerations declared in a structure. `a.toInt()` and the other conversion methods of numbers are read as well. Each was refused.
- Slang structures with default member values, constructors, properties, subscripts, operators, static members and generic parameters are read, as are extensions, interface methods with a body, `Optional`, `Tuple`, `Array` and `Atomic<T>`. Default values and constructors were dropped, so `S(9, 1)` listed the members instead, properties became members without a value, and `Atomic<T>.add` was written as a plain addition. The names Slang gives sized types, such as `uint32_t2`, are read too, and `[Flags]` enumerations count in powers of two.
- Slang functions that only its own library has are read and written: `GetClusterID`, `GetLssPositionsAndRadii`, `GetSpherePositionAndRadius`, `HitTriangleVertexPosition`, `IsLssHit`, `IsSphereHit`, `RayCurrentTime`, `ReportHitOptix`, `TraceMotionRay`, `debugBreak` and `f32tof16_`. An element of `ObjectToWorld3x4()` read in Slang was the transposed one. HLSL functions that Slang does not declare are renamed or refused.
- `T value = {};` with a number type for `T` is zero, HLSL output writes `select` for `condition ? a : b` on vectors, WGSL output accepts `1.0 / 0.0` and constant shifts by 32 or more, and GLSL output computes the remainder of `double` values in `double`. Slang's `abort`, `__requirePrelude` and `TensorView` and matrices of a single row are refused where a target has no form of them.
- Slang output: `matrix * f(v)` is a `mul()` whatever built-in `f` is, an image whose size a write-only shader asks for keeps its reading access, render targets may have fewer components than four, `gl_ViewIndex` and `gl_NumWorkGroups` of mesh and task stages are read, and `switch` takes a value from a constant buffer.
- Slang output: std140 push constants whose offsets agree with std430, task stages without a payload, per-vertex fragment inputs, the corners of a hit triangle, and the arithmetic on ballots are written instead of refused.
- Slang output: an array of textures no longer collides with later bindings, a point size among the inputs of a fragment stage and an unread primitive id of a patch-constant function are left out, as slangc refuses both.
- HLSL, Slang and Metal output: `SetMeshOutputsEXT` that only the first invocation calls is called by every one.
- Slang output: members of a constant buffer that name their byte offsets keep them through `packoffset`, a constant of a function may label a `case`, and a constant buffer array sized by a specialization constant is refused, since slangc drops the buffer's binding.
- HLSL input: `[[vk::offset(N)]]` of a `cbuffer` member places the member. It was ignored.
- Slang input keeps `static` variables of a function from call to call, evaluates `(void)f();` and `c ? f() : g();`, takes the arm of `__target_switch` that names the target, reads `[shader("compute") numthreads(4, 1, 1)]` without its comma and `[[push_constant]]` without `vk::`, and multiplies matrices as GLSL does in a module that imports `glsl`. Each was dropped or read differently without a message.
- Slang sources with textures of integers are read as such; `Texture2D<uint>` became a texture of floats. A read of `Texture2D<float2>` returns two components, `texture[location]` is a texel fetch, `Load` takes any location vector, and typed `Buffer` and `RWBuffer` are texel buffers. Level clamps and `out uint status` operands are read. The size of an integer texture translates to Slang.
- Slang's typed byte-address accesses are read: `Load<T>` and `Store` of vectors, matrices, structures, arrays and 64-bit integers move the bytes Slang's layout gives them. Labeled `break`, functions held in variables, `is` tests on known types and buffers of matrices are read too, and integer literals keep their 64-bit suffix.
- Slang output wrote the generic form of a structure template beside its concrete ones, with type parameters that nothing declares, which slangc rejects.
- A `bool` in a SPIR-V buffer or uniform block is true for any nonzero word. Comparisons and conversions used the word itself, so two flags the host set to 1 and 2 were different and `int(flag)` was 2.
- One-word loads and stores of byte-address buffers in SPIR-V output divide the byte address by four. They used it as a word index.
- SPIR-V output of byte-address buffer accesses counts bytes. `buffer.Load(12)` read word 12 instead of word 3, and stores went to the wrong place in the same way.
- SPIR-V output takes a `static const int` as a `switch` label.
- SPIR-V output accepts any constant integer expression as a texel offset, such as `textureOffset(line, u, -1)` on a 1D texture or `STEP + 1` with a constant `STEP`. It used to refuse them as non-constant offsets (#4434).
- SPIR-V output gives an empty structure one unused member. Mesa's drivers fail on a structure without members.
- In SPIR-V output with several entry points, a resource parameter that shares its name with a module variable hides it only in its own entry point. The entry points after it wrote to the first one's buffer. Two Metal kernels whose pointers move between buffers of the same names read their own buffers.
- SPIR-V input attachments of integers are read as `isubpassInput` and `usubpassInput` instead of `subpassInput`.
- SPIR-V input no longer confuses a local variable or parameter with the uniform block member or module variable of the same name. `float metallic; metallic = material.metallic;` was read as `metallic = metallic` in every target, which used an uninitialized value.
- Values of SPIR-V modules that came out wrong: a value with the name of a local variable, an atomic minimum or maximum that compares as the other signedness than its memory, a shift of a 64-bit constant, and a pointer parameter that a function writes only through a second call.
- `-8 >> count` with an unsigned count keeps its sign in SPIR-V output.
- 64-bit constants of SPIR-V modules outside the range of `int64` or at its lower end, and the whole result of `ModfStruct`, `FrexpStruct`, `OpIAddCarry`, `OpUMulExtended` and sparse image reads stored or passed on as one value.
- SPIR-V output decorates `gl_RayTmaxEXT` in intersection shaders, and the subgroup built-ins in every ray tracing stage but any-hit, as `Volatile`. Vulkan requires it, and `spirv-val` refused the modules without it.
- SPIR-V input reads mesh stages as DXC and slangc write them, one array for each built-in, and every stage of a module without debug names.
- SPIR-V input reads null and undefined constants, values changed in place by `OpCompositeInsert`, arrays of storage blocks reached through two access chains, blocks with 8- and 16-bit members, float atomics, ray query triangle positions and empty structures.
- An instruction that the SPIR-V reader does not know is refused. One with a result was left out, so the output used an undeclared name.
- Shader debug information in SPIR-V input is left out instead of kept as calls.
- SPIR-V input reads a branch from a switch out of the loop around it.
- Infinite and NaN constants of a SPIR-V module keep their values. They became finite numbers too large for their type.
- OpenCL C output writes `INFINITY`, `NAN` and the other constants of CrossGL's float limits, which it refused.
- An atomic operation or a call in a SPIR-V module stays when only a value that nobody reads uses its result. It was dropped.
- SPIR-V output accepts a point size in a structure that a vertex and a fragment stage share when another structure, such as the uniforms, has a member of the same name.
- SPIR-V geometry and tessellation shaders that DXC or slangc compiled now translate: positions and clip distances of the input vertices that a module declares as separate arrays become `gl_in` and `gl_out`.
- GLSL output declares `gl_ClipDistance` and `gl_CullDistance` with their size where a stage uses the whole array.
- An element of a vector or array that a SPIR-V module just put together is read as that element, so depth comparisons from glslang translate to Slang.
- GLSL ES output of a program with interface blocks between its stages names `#version 320 es`, which has them. Arrays of blocks, and structures with arrays, pass between GLSL ES and WebGL stages member by member, and HLSL output gives a block without locations a semantic.
- GLSL's `out float gl_ClipDistance[2];` and `gl_PerVertex` blocks with distances or a point size keep the built-in. Every target but GLSL wrote an ordinary value, so nothing was clipped.
- SPIR-V and GLSL output carry clip and cull distances through tessellation and geometry stages, and the layer and viewport of a tessellation evaluation stage. HLSL hull inputs whose semantic has no number link by name in GLSL.
- HLSL and Slang output translate the clip and cull distances and the layer of GLSL tessellation and geometry stages, which they refused, and HLSL output the point size.
- SPIR-V output keeps the position of a redeclared `gl_PerVertex` block as the built-in; it went to an ordinary location.
- A `static_assert` in a function body may name integer `const` locals declared before it.
- WGSL and Slang output leave out the static members of structures. They were written as fields, which moved the other members in a buffer.
- A local variable that one `case` declares and a later one uses, `switch` on `bool` and enumerations of `bool` translate to every target. GLSL and WGSL output number the labels of a `switch` on a 64-bit integer.
- A variable declared under one `case` of a Metal, HLSL, GLSL, CUDA, HIP or OpenCL C switch stays in scope under the labels that follow. A later case used to read or write an outer variable of the same name, such as an input buffer, or a name nothing declares.
- Find the template arguments of a Metal function whose parameter has a default like `Tag<N> tag = {}`, or whose operand names its type through an alias of the function, from the arguments of a call.
- HLSL and Slang output now translates GLSL tessellation shaders whose functions use the stage's inputs and outputs, such as `gl_TessCoord`, `gl_in` or `gl_TessLevelOuter`, and ones whose parameters or locals share a name with an output. Both were refused.
- A scalar texel offset in HLSL (`t.SampleLevel(s, uv, 0.0, 0)`) becomes a vector, and an offset on `Texture2DMS.Load` moves the position that is read. Both were refused by most targets.
- WGSL and Slang output converts texture sizes, level counts and integer texels used beside a `float`, and WGSL keeps the coordinates of a fetch whole numbers.
- CUDA, HIP and OpenCL C input: a variable named `blockIdx`, `threadIdx`, `blockDim`, `gridDim` or `warpSize` is no longer read as CUDA's built-in. CUDA and HIP output renames such variables, so that they do not hide the built-ins.
- Row-major matrices in an array of GLSL uniform blocks are no longer read transposed in GLSL and SPIR-V output, nor in HLSL output when another structure has a member of the same name. GLSL output also writes the explicit member offsets of such an array, which it refused.
- CUDA, HIP and OpenCL C brace lists that name the member of a union or the elements they initialize, `{.f = x}`, now translate, and constant tables of unions keep the bytes of the named member. OpenCL C unions share their storage in every target, as those of CUDA and HIP do, and kernel buffers of all three can hold them.
- Structures of CUDA and HIP constants and buffers whose pointers a kernel does not read translate to targets without a pointer type for them: the member keeps its 8 bytes.
- Arithmetic on 8- and 16-bit unsigned integers is computed in int, as C, MSL, CUDA and OpenCL C define it. For a uchar t of 3, t - 5 was 4294967294 in HLSL, Metal and WGSL output and 254 in OpenCL C.
- An unsized texture array with a Vulkan binding below that of other textures no longer overlaps them in Slang and HLSL output: Slang output leaves its register to slangc, and HLSL output gives it a register space of its own.
- CUDA, HIP, OpenCL C, Rust and Mojo output converts between integer and float vectors where HLSL, Slang and GLSL do so implicitly: in initializers, assignments, returns, arguments, operators and built-in calls. A scalar spreads into a vector the same way. Before, the output did not compile, and `i *= 0.5` on an integer computed `i * 0` in Mojo, Slang, SPIR-V and WGSL. From Slang, which converts the `0.5` to 0 itself, every target now does the same.
- `WaveRotate` of a value written with `as_type<T>(x)` was refused because its type was unknown.
- A kernel that requires a subgroup size (`[WaveSize(32)]`) checks it at the start in WGSL, Metal, HIP, OpenCL C, Rust and Mojo output, which cannot state it. The requirement was dropped. `WaveGetLaneCount()` in OpenCL C output gives the width of the subgroups also in a smaller last subgroup.
- HLSL and Slang vertex shaders that read `SV_VertexID`, such as fullscreen triangles, now translate to WebGL. WebGL 2 draws take no base vertex, so the output reads `gl_VertexID`.
- WGSL output reads array textures through a fixed sampler; the layer of the texel fetch was refused.
- WGSL output increments an atomic element whose index has a conversion, `bins[(uint)x & 3]++`, and loops over the elements of a constant array.
- WGSL's `atomicSub` is translated to every target, and `atomicCompareExchangeWeak` on a member of a storage buffer's structure to GLSL and HLSL.
- WGSL output translates HLSL's byte-address, append, consume and counter buffers, HLSL atomics that return the old value through any `out` argument, projective texture lookups, and Metal and Rust samplers that only compare depths. GLSL's `atomic_uint` counters become buffers in every target that lacks them. Helper functions that read a GLSL stage input or write a stage output are valid in WGSL, helpers that write one are valid in Rust, and helpers can read `gl_VertexIndex` and `gl_InstanceIndex` in WGSL, HLSL and Rust.
- Refuse texture lookups in WGSL output whose offset is not a constant, which WGSL compilers reject.
- WGSL output converts the result of `determinant` where it is stored in an integer.
- WGSL output of `dot4add_i8packed` and `dot4add_u8packed` with `int` operands was invalid.
- WGSL output converts the operands and the result of `dot4add_i8packed` and `dot4add_u8packed` where the shader mixes signed and unsigned numbers, which WGSL refuses to do implicitly.
- WGSL output declares a `writeonly` buffer block `var<storage, read_write>`, and every texture sample that a compute stage reaches, `textureOffset` included, names level 0.
- WGSL output: a texture sampled under a condition turns the derivative analysis off instead of giving a module that Tint refuses.
- WGSL output: an unsigned value compared with the size of a texture, a comparison among the arguments of a vector constructor, a subpass input beside a position input, and a task stage without a payload give valid modules.
- WGSL output: storage buffers that no stage writes are read-only where a vertex stage exists, and a vertex stage without a position is refused.
- WGSL output: an early return in front of a loop with barriers is lowered when the loop steps by a constant or a specialization constant.
- Metal samples of layered textures translate to WGSL when the layer is an expression.
- WGSL output computes the subgroup operations WGSL has no built-in function for instead of refusing them: the min, max and bitwise scans, clustered reductions, partitioned reductions and scans, rotations, ballot arithmetic, `WaveMatch`, `WaveActiveAllEqual`, the quad votes and the lane masks such as `gl_SubgroupLtMask`. `GetGroupWaveIndex()` and `GetGroupWaveCount()` (Shader Model 6.10) translate to every target. A vertex or fragment shader with stage-level inputs whose helper function reads a built-in input such as `gl_FragCoord` translates to WGSL, Metal, HLSL and Slang.
- WGSL output drops a point size of `1.0`, the size WebGPU draws, instead of refusing the vertex shader.
- A threadgroup array that is passed whole to a function, while a pointer into it moves, reaches the function as the array. Its first element was passed, which does not compile.
- GLSL's `packUint2x32`, `packInt2x32`, `doubleBitsToInt64`, `int64BitsToDouble` and their counterparts translate to HLSL, Slang and SPIR-V. They were written by their GLSL names.
- CUDA, HIP and OpenCL C input and CUDA, HIP, Slang and Rust output keep the 64 bits of an integer literal: `1ull << n` was computed in 32 bits, which gave a wrong value for `n` above 31.
- OpenCL C, Rust and Mojo output of `workgroupAdd` and the other workgroup collectives now declares the workgroup memory they use, and Mojo output accepts workgroup variables of programs whose compute entry is a function outside every stage. A structured buffer that is a parameter of such an entry translates to OpenCL C.
- CUDA, HIP and OpenCL C kernels that change an argument passed by value, such as `while (--n > 0)`, change a copy of it. Metal and HLSL output wrote to constant memory before, and the SPIR-V, WGSL, Slang and OpenCL C targets refused the kernel or did not compile.
- Write a structure set to zero as a value, `(S)0` in HLSL and `S()` or `{}` in Metal, in every target. GLSL and Rust output did not compile, HLSL output refused structures with arrays, and SPIR-V and Mojo output refused or misread them. An empty list passed as a Metal argument now holds the members' default values.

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

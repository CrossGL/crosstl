# Changelog

Notable changes to CrossTL for people who install and use it, newest first. Internal refactors, test and CI changes are left out; the commit history has them. Entries for newer changes wait in `changelog.d/` until the next release is prepared.

## [Unreleased]

---

## [3.9.1] - 2026-12-22

### Added

- GLSL, SPIR-V and HLSL output compute `sin`, `cos` and `tan` of `double` operands, including CUDA's and HIP's `sin`, `cos` and `sincos`, with CrossGL helpers in binary64 arithmetic over the whole domain: fdlibm's kernels with its Payne-Hanek reduction, within one ulp on every sampled operand, including the binary64 operand closest to a multiple of pi/2. Before, the translation was refused, since those targets declare the functions for 32-bit floats only.
- GLSL, SPIR-V and HLSL output compute `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` and `round` of `double` operands with CrossGL helpers in binary64 arithmetic, as CUDA, HIP and OpenCL C programs call them. Before, the translation was refused, since those targets declare the functions for 32-bit floats only.
- CUDA and HIP input accept `cooperative_groups::thread_block` and `thread_block_tile<N>` parameters of device functions, by value or by reference: the imported function leaves them out, each call leaves out its argument, and the callee reads the block or tile from the invocation built-ins. A tile cut from the block or from such a tile also answers `meta_group_rank()` and `meta_group_size()`. Any other group parameter, an argument that names no group, and the meta-group queries of a tile parameter, whose parent the callee cannot see, are refused with a diagnostic.
- CUDA and HIP output store to storage images whose bound view decides the texel format (HLSL `RWTexture2D<unorm float4>`, CrossGL `@texel(unorm, vec4)`): CUDA through PTX `sust.p` formatted stores, HIP through the image descriptor's format, which also gives HIP formatted loads. CUDA loads of such images, and CUDA layered and cube images, are refused with a diagnostic.
- HLSL output writes GLSL- and SPIR-V-form tessellation stages as hull and domain shaders. The control stage's per-vertex arrays (`gl_in`, `gl_out` and user `in`/`out` arrays) become `InputPatch`/`OutputPatch` structs, its body runs once per output control point, and a generated patch-constant function writes `SV_TessFactor`, `SV_InsideTessFactor` and the `patch out` values. The evaluation stage reads `SV_DomainLocation` and the patch. Domain, partitioning, winding and point mode come from the layout, the entry attributes or the program's other stage. The patch-constant function replays the invocations, so a control stage that reads another invocation's outputs, reads a per-patch value after a barrier, or writes memory or atomics outside the stage's interface is refused instead of being run more than once. An evaluation stage compiled without its control stage is refused when it reads `gl_PatchVerticesIn`, reads no control point, or indexes one with a non-constant index, because the domain shader must repeat the hull's patch size.
- Metal output writes CrossGL's `atomicCompSwap` on a `float`, which HLSL's `InterlockedCompareExchangeFloatBitwise` and `InterlockedCompareStoreFloatBitwise` import to, for device, group-shared and buffer-block destinations. The helper exchanges the destination's word through `atomic_uint` and compares `as_type<uint>` of the operands, so the comparison is of bits as in shader model 6.6: `-0.0` does not match a stored `0.0`, and a NaN matches its own bits. Metal output used to refuse a `float` destination.
- Metal output writes HLSL-form tessellation control (hull) stages, from HLSL, Slang or CrossGL, as Metal compute kernels. The kernel keeps the hull's name and runs one thread per patch: it reads the input control points from a buffer, calls the control-point function for every output control point and writes the results to the buffer the post-tessellation vertex function reads as its control points, then calls the patch-constant function and writes its `SV_TessFactor` and `SV_InsideTessFactor` members as `MTLTriangleTessellationFactorsHalf` or `MTLQuadTessellationFactorsHalf` records and its other members to a per-patch buffer. Partitioning, winding and `maxtessfactor` are Metal pipeline state; isoline domains and point or line output topologies are refused, and GLSL-form tessellation control stages stay refused.
- Metal input lowers MetalPerformancePrimitives `matmul2d` operations on cooperative tensors with 16 or 32 element sizes, so kernels that use them translate to every output language. Operations or layouts it cannot prove are refused with `MetalMatmul2dError`. DirectX and OpenGL software subgroups now answer lane-index queries in any function (#4400).
- Mojo input imports GPU kernels whose buffers are ``UnsafePointer`` parameters, as the ``def`` functions ``DeviceContext.enqueue_function`` launches with ``global_idx``: each pointer becomes a storage buffer of a CrossGL compute entry, read-only for an immutable origin, and the workgroup size is the host's. Mojo output refuses a type argument that names no CrossGL type instead of failing with a ``TypeError``.
- OpenCL C input imports the integer functions ``mul_hi``, ``mad_hi``, ``abs_diff``, ``add_sat``, ``sub_sat`` and ``mad_sat``, the ``native_``, ``half_`` and ``fast_`` math functions, ``as_<type>`` reinterpretations, the scalar relational functions, ``bitselect``, the ``cl_khr_extended_bit_ops`` bitfield functions, the ``cl_khr_subgroup*`` functions, the ``work_group_`` reductions, scans, votes and broadcast (with the ``cl_khr_work_group_uniform_arithmetic`` operators) and the ``atom_`` atomics of the OpenCL C 1.0 extensions as the CrossGL built-ins that compute the same values.
- CrossTL writes OpenCL C 3.0 (``backend="opencl"``, ``.cl`` output files): a CrossGL compute stage becomes a ``__kernel`` whose buffers are ``__global`` pointer arguments, whose uniforms are arguments passed by value or ``__constant`` pointers and whose ``shared`` arrays are ``__local`` variables, with ``reqd_work_group_size`` from the stage's ``local_size`` and the ``cl_khr_subgroup*`` functions for CrossGL's sub-group operations. Graphics stages, textures, matrices, entries that take parameters, as kernels imported from Metal, HLSL and WGSL do, and the buffer layouts OpenCL C pads differently from std430 are refused with a typed diagnostic.
- OpenCL C input translates helper functions that take ``__global``, ``__local`` or private pointer parameters through the pointer lowering CUDA sources use: a helper's buffer pointer becomes an offset into the buffer the kernel passes, a ``__local`` pointer addresses the kernel's workgroup array and a private pointer becomes an ``inout`` value. Aliasing and other pointer uses that lowering cannot prove stay refused with a typed diagnostic. The importer no longer writes a CrossGL prototype for a function the program defines.
- CrossGL `sinpi`, `cospi`, `fdim`, `nextafter`, `ilogb` and `copysign` translate to every target but OpenCL C, and to Slang except for `sinpi` and `cospi`. GLSL, HLSL, SPIR-V, WGSL, Rust and Mojo output (and Slang output for `ilogb`) call CrossGL helpers built from bit operations and correctly rounded binary32 arithmetic (`sinpi`/`cospi` within 1 ulp over every binary32 operand); CUDA and HIP output compute vector `fdim`, `nextafter`, `ilogb` and `copysign` per component; Metal output gives the zeros of `sinpi` and `cospi` their C sign.
- `translate-project` translates Metal kernels that read `[[threads_per_threadgroup]]` with no configured or source workgroup size. The kernel reads the size the host dispatches with: HLSL reads the `CROSSGL_WORKGROUP_SIZE_{X,Y,Z}` macros, GLSL reads `local_size_*_id` specialization constants or the same macros, and SPIR-V declares three specialization constants. Several such kernels can share one HLSL file or SPIR-V module, and an OpenGL split-entry artifact that no `entry_workgroup_size_rules` pattern names keeps the host-chosen size.
- Rust input declares the resource parameters of rust-gpu entry points as CrossGL stage declarations: ``#[spirv(workgroup)]`` memory as ``shared`` arrays, images, samplers and storage images (with their format) at their descriptor set and binding, ``uniform`` and ``push_constant`` values as uniforms, and ``spec_constant`` parameters as ``constant_id`` program constants. Image reads narrow CrossGL's four-component texel to the width rust-gpu's ``Image!`` type returns (one component for ``r32f``, two for ``rg32f``, the ``components`` argument otherwise), and image writes widen theirs. The ``*_memory_barrier_with_group_sync`` functions import as their fence and execution-barrier statements. Passing workgroup memory to a helper function is refused, because CrossGL copies an ``inout`` argument. Rust output writes the sub-group built-in inputs, execution-only workgroup barriers and stage-scope specialization constants, and gives an array of textures a single binding.
- Rust input imports glam's matrix and vector API: `MatN::from_cols`, `from_matN`, `from_cols_array`, `from_diagonal`, the `x_axis`..`w_axis` columns, `col`/`row`, `mul_vecN`/`mul_matN`/`add_matN`/`sub_matN`, `mul_scalar`/`div_scalar`, `mul_transpose_vecN`, `transpose`/`determinant`/`inverse`, `transform_point3`/`transform_vector3` and their 2-D forms, `cmpeq`..`cmpge`, `BVecN::all`/`any`/`test`/`bitmask`, the `as_*` conversions and the `wrapping_*` integer operators, plus num_traits' float constants, `log(base)`, `copysign`, `is_sign_negative`/`is_sign_positive` and the inverse hyperbolic functions. Operands that a lowering repeats must be free of side effects, else the import is refused.
- Rust output binds a std430 GLSL buffer block of one runtime-sized array, `buffer B { float data[]; } b;`, as a rust-gpu storage slice (`&mut [f32]`, or `&[f32]` when it is `readonly`), so `b.data[i]` and `b.data.length()` translate instead of being refused. std140 blocks and blocks of any other shape stay typed refusals.
- Rust output: byte-address buffers are rust-gpu `&[u32]` word slices (`GetDimensions` reads four times the slice length), `int64_t` and `uint64_t` are `i64` and `u64`, a GLSL array constructor `T[N](...)` is a Rust array, `printf` is `spirv_std::debug_printf!` with each value checked against its conversion, and a negative literal cast to an unsigned type is typed first (`(-3i32) as u32`).
- Rust output writes CrossGL geometry stages as rust-gpu `#[spirv(geometry(...))]` entry points instead of refusing them. The stage layouts become the execution modes (`input_lines`, `output_triangle_strip`, `output_vertices = N`, `invocations = K`), each module-scope per-vertex input array is an entry parameter taken by value and each output a `&mut` reference the stage and its helpers write through, with the same locations as the other targets; the geometry built-ins (`gl_InvocationID`, `gl_PrimitiveIDIn`, `gl_Position`, `gl_PointSize`, `gl_Layer`, `gl_ViewportIndex`, `gl_PrimitiveID`) bind their rust-gpu built-ins. `EmitVertex`, `EndPrimitive`, `EmitStreamVertex(k)` and `EndStreamPrimitive(k)` call `spirv_std::arch`. HLSL's stream-object form, inputs that are not one value per input vertex, `noperspective`/`centroid`/`sample` values, outputs in streams other than 0 and non-constant stream numbers are refused by name; the no-op stream placeholder types the generator used to write are gone.
- Rust output writes ray generation, closest-hit, any-hit, miss, intersection and callable stages as rust-gpu entry points: the payload, hit attributes and callable data are entry parameters in their SPIR-V storage classes, a local handed to ``TraceRay``, ``CallShader`` or ``ReportHit`` becomes the stage's ``ray_payload``, ``callable_data`` or ``hit_attribute`` variable, the GL_EXT_ray_tracing built-ins and the DXR ray state intrinsics of the same value are built-in parameters, and ``TraceRay``, ``CallShader``, ``ReportHit``, ``IgnoreHit`` and ``AcceptHitAndEndSearch`` call spirv-std, and a ``shaderRecordEXT`` block is a ``#[spirv(shader_record_buffer)]`` entry parameter.
- Rust output writes tessellation control and evaluation stages as rust-gpu entry points: per-vertex inputs are ``[T; 32]`` parameters, a control stage's per-vertex outputs a ``&mut [T; N]`` it writes at its invocation's element, the tessellation built-ins are built-in parameters, the domain, spacing, vertex order and point mode are the stage's execution modes, and a control stage's ``barrier()`` is the ``OpControlBarrier`` glslang writes. HLSL hull and domain stages are first rewritten into that form. ``patch in`` and ``patch out`` values, which rust-gpu cannot decorate, are refused.
- Slang input imports the core module's `bit_cast<T>`, `reinterpret<T>` and `floatCast<T>` between 32-bit scalars or vectors as CrossGL bit casts (`floatBitsToInt`, `uintBitsToFloat`, ...) or conversions, and drops calls of the empty `unused` and `unmodified` marker functions. Casts of 16- or 64-bit values, structures or operands of unknown type, and marker calls whose argument has an effect, are refused.
- SPIR-V output selects one entry point: `crosstl.translate(path, "vulkan", entry_point="name")` and a project's `entry_points` selection write a module that holds only the named stage or kernel, its helpers and its own resources, instead of reporting `project.translate.entry-point-target-unsupported`. An entry the program does not declare is refused with the available names.
- SPIR-V and Slang output now lower a CrossGL `atomicThreadFence`, which the Metal importer writes for `atomic_thread_fence` and around each sequentially consistent atomic. SPIR-V writes one `OpMemoryBarrier` whose semantics and scope follow the fence's order, memory flags and scope; Slang writes the narrowest of `DeviceMemoryBarrier`, `GroupMemoryBarrier` and `AllMemoryBarrier` that covers the fence. A relaxed fence writes nothing. SPIR-V output used to refuse every fence, so Metal kernels with atomics did not translate to SPIR-V.

### Improved

- The CUDA and HIP importers tokenize about nine times faster: at each position their lexers try only the token patterns that can begin with the character there, in table order, as the HLSL, Metal and GLSL lexers already do, instead of every pattern in the table. The token stream is unchanged. Importing a large kernel file such as candle's `binary.cu` takes about half as long.
- The README and the package's Documentation link on PyPI point to the documentation sources in this repository and to the language pages that CI writes from each coverage run. docs.crossgl.net still serves a copy of the translator pages from May 2026 (#5292).
- The shared CrossGL passes walk the syntax tree about a tenth faster: each node's child fields come from a plan cached per node layout instead of a scan of every attribute on each visit, and the stage-builtin, fixed-sampler and HLSL ray-interface walks are iterative rather than one generator frame per tree level. The rule-carrying passes over a large flash-attention kernel take 11.5 % less CPU, and their output is unchanged.
- GLSL output types each node of an expression once while the expression is generated, instead of once for every operator and call above it. A sum of 120 terms now translates in 0.6 s instead of 4.9 s, a Horner polynomial of degree 32 in 0.34 s instead of 1.54 s, and `max()` nested 11 deep, which grew exponentially with depth, in 0.17 s instead of 8.1 s. The generated GLSL is unchanged.
- GLSL output declares the lowest `#version` that expresses the program, from GLSL 3.30 core up, instead of starting every program without a `#version` of its own at 4.50. A source's own `#version` is still kept (#5004).
- HLSL output's software subgroups accept strided loops that start from a uniform value plus the subgroup index and whose bounds read program constants, as in MLX's `sdpa_vector` kernels, which used to be refused (#5172).
- Resource-array index analysis no longer walks an index expression again for each operator and branch it contains. When an expression reads no vector with component alternatives, its operands and selection branches are not searched again, and the search itself keeps its work on a stack instead of recursing. A resource index or initializer nested `n` deep now costs `O(n)` rather than `O(n**2)`, and deep expressions no longer reach Python's recursion limit; output is unchanged.

### Fixed

- `b.length()` and `b.GetDimensions(count, stride)` on a structured buffer that OpenGL, SPIR-V or HLSL output stores as 32-bit words now report elements and the declared stride, like `buffer_dimensions`. Before, they counted words (three per HLSL `float3`) and reported a 4-byte stride (#3808).
- OpenCL C, CUDA and HIP input import a compound literal such as `(struct Pair){3.0f, 2}` as the value C gives it, `Pair(3.0f, 2)`, following C11 6.7.9: designators, brace elision, overriding initializers, and zero for every member the list leaves out, so `(struct Pair){4.0f}` is `Pair(4.0f, 0)` and `(struct Outer){.p.b = 4}` is `Outer(Pair(0.0f, 4), 0.0f)`. The importers used to wrap the list in a constructor call, `Pair({3.0f, 2})`, which Metal, nvcc and hipcc reject and GLSL and SPIR-V output refused. An array member is written as a brace list and an array literal as `i32[3](4, 5, 6)`. A list that cannot be placed exactly is refused: more values than members, a designator that names no member, a value whose type the importer cannot tell where brace elision would need it, a union, a record with a constructor or base classes, and in CUDA and HIP an omitted member that has a default member initializer. An OpenCL C vector takes one value per component, as clang requires, while a CUDA or HIP vector, which is a structure, zero-fills a short list (#3570).
- The CUDA importer makes a kernel's `const T*` parameter a read-only storage buffer, as the HIP importer already did, so Metal writes `const device T*`, HLSL a `StructuredBuffer` and GLSL a `readonly` block. The HIP importer no longer makes a `T* const` parameter read-only: only the pointer is const there, and the kernel may write through it.
- Translating one CUDA, HIP or OpenCL C kernel of a file with `entry_point` no longer refuses it because of another kernel of the same file. The undeclared-type, -identifier and -function checks skipped only the functions the selected kernel does not reach; they now also skip the program's other entries and the buffers and scalar-parameter blocks hoisted out of those entries' parameters, which the DirectX, Metal, OpenGL and SPIR-V generators do not write either. A file whose fp8 kernels use a type CrossGL does not define therefore translates its `float` kernels one at a time, while the fp8 kernels and the whole file are still refused.
- CUDA and HIP input read a source as the compiler's device pass reads it. The CUDA importer defines `__CUDACC__`, `__NVCC__`, `__CUDA_ARCH__` (800), the `__CUDACC_VER_*__` macros and `CUDART_VERSION` with the values NVCC 13.0 gives them for `-arch=sm_80`, and the HIP importer defines `__HIPCC__`, `__HIP__` and `__HIP_DEVICE_COMPILE__`; a caller's `defines` override them. `#ifdef __CUDA_ARCH__` now selects the device code, and `#if __CUDA_ARCH__ >= 530` keeps the half kernels it used to drop. Both importers also leave out the inline, `static`, `constexpr` and template functions of a program with kernels that no kernel, kept function or declaration names, which C++ never emits, so a header helper over a type or construct no target has no longer makes every target refuse the program.
- CUDA and HIP input import the `cuda_fp16.h`/`cuda_bf16.h` (and `hip_fp16.h`/`hip_bf16.h`) arithmetic, comparison and math intrinsics on `__half`, `half2`, `__nv_bfloat16` and `__nv_bfloat162` (`__hadd`, `__hmul_rn`, `__hfma`, `__hmax_nan`, `__hlt`, `__hequ`, `__hisinf`, `hsqrt`, `h2exp` ...) as the CrossGL operators and built-ins that compute the same value, where they were kept as calls no other target declares; the `_rn` forms are never contracted into a multiply-add. CUDA and HIP output compute `f16` scalar math functions in `float` and narrow the result, where `sqrtf` of a `__half` mixed with `__half` arithmetic was an ambiguous operator for nvcc and hipcc, and write `fma` on `f16` as `__hfma`.
- CUDA and HIP output computes `length`, `normalize`, `distance` and `dot` on a native `half2` (`f16vec2`, `vec2<f16>`) in `float` through generated helpers that read the lanes with `__low2float` and `__high2float`. CrossTL used to refuse these calls as undeclared functions (#3127).
- CUDA and HIP output now converts integer scalar and vector operands of `length()`, `distance()`, and `normalize()` to `float` and uses the standard math or vector helper lowering. Previously, both backends copied those calls as bare identifiers into the generated code, where CUDA and HIP compilers rejected them (#3194).
- CUDA and HIP output lower GLSL `subgroupBarrier`/`subgroupExecutionBarrier` and Metal `simdgroup_barrier` to a warp barrier (`__syncwarp(__activemask())` in CUDA, a wavefront barrier between fences in HIP) and the `subgroupMemoryBarrier*` family to `__threadfence_block()`, where they were refused (#3086). A generic function called with an explicit leading type argument (`bump(vec2, w, w)`) keeps its name, and CUDA and HIP output pass only the value arguments (#3549). CUDA input pads `dim3(...)` to three components as HIP input does (`dim3(width, 4)` is `vec3<u32>(width, 4, 1)`), both read a program-scope `const dim3 BLOCK(N, N);` as a constant instead of a function prototype (#3560), and import `const`/`constexpr` arrays with a braced constant initializer as CrossGL constants, sizing `T a[] = {...}` from its initializer (#3561).
- CUDA and HIP output now translate Metal kernels that use sequentially consistent atomics, `atomic_thread_fence`, `atomic_compare_exchange_weak_explicit`, 64-bit `atomic_max` and `atomic_min`, `max3` and `min3`. A fence becomes `__threadfence_block()`, `__threadfence()` or `__threadfence_system()` for its thread scope (a relaxed fence orders nothing), a weak compare-exchange calls a helper that runs `atomicCAS` and writes the observed value back to `expected`, and `atomicMin`, `atomicMax`, `atomicAnd`, `atomicOr`, `atomicXor`, `atomicExchange` and `atomicCompSwap` on 64-bit integers use the `long long` and `unsigned long long` overloads both languages declare, with an `int64_t` or `uint64_t` target cast to them, since those are `long` and `unsigned long` on 64-bit Linux. Each of these calls was written as it stands or refused.
- CUDA and HIP input name the members of the program's own namespaces unqualified: `cfg::scale(x)`, `cfg::bias[i]`, `cfg::inner::KM`, `::cfg::Params`, a reference relative to an enclosing namespace (`inner::KM` inside `cfg`) and one through a namespace alias (`namespace ci = cfg::inner;`) import as the program-scope declaration they name, where they used to keep a qualifier that no target declares (#3559). A qualifier of a namespace the program does not declare, such as `std::` or `cooperative_groups::`, is unchanged. Two namespaces, or a namespace and the global namespace, that declare the same name are refused with a `namespace-member-collision` diagnostic instead of declaring it twice.
- CUDA and HIP output refuse a call that passes an `out` or `inout` argument of another type, such as a `float` variable passed to `out int`, with a typed error that names the argument. Both emitters declare such a parameter as a C++ reference, which binds only an object of its own type, so the call did not compile.
- Fixed CUDA and HIP storage-image store codegen so scalar type casts (such as `u32(...)`) and CrossGL vector expressions preserve their real component width instead of falling back to 4-component helpers like `cgl_r32ui_element(uint4)`.
- CUDA and HIP output now translate a signed `++` or `--` used as a value (`a[k++]`, `while (k++ < n)`, `f(x--)`) from GLSL, HLSL, SPIR-V and Slang sources, whose signed arithmetic wraps, through the wrapping step helpers Metal, DirectX, Slang and SPIR-V already use. CUDA and HIP write the helper's `inout` parameter as a C++ reference (`int& x0`), which updates the argument itself; the increment was refused because these generators were thought to pass `inout` parameters by value.
- CUDA and HIP input import each texture fetch with the element type it returns: `tex1Dfetch<float>` and `tex2D<int>` give a scalar, an integer fetch reads an `isampler*` or `usampler*`, and a texture reference takes the element and read mode of its declaration. `tex1Dfetch` reads a texel buffer (`samplerBuffer`), as linear memory is, instead of a 1D texture at mip level 0, so Metal, HLSL, GLSL and SPIR-V output declare `texture_buffer`, `Buffer` and `samplerBuffer`. A texture object passed to a helper takes the type of the helper's fetch.
- CUDA and HIP input import a cooperative-groups `thread_block`'s `group_index()` as the workgroup ID (`blockIdx`) and its legacy `group_dim()` as the workgroup size (`blockDim`, as `dim_threads()`), where they were refused as having no CrossGL form.
- CUDA output passes a `uint64_t` atomic target as `unsigned long long*`, the only 64-bit form CUDA declares its atomics for. It used to keep the `uint64_t` spelling, which matches no overload on 64-bit Linux (#5220).
- The CrossGL parser now reads expressions nested up to 256 levels deep and refuses deeper ones with a syntax error. Before, about 55 nested parentheses exhausted the Python stack, so a CUDA or HIP kernel with a 120-term sum, which their importers parenthesize term by term, failed with a `RecursionError` on every target. Binary operators are parsed by precedence climbing, which takes half the Python frames per level, and OpenGL and HLSL output no longer walk the whole program for reference aliases when no function can receive two aliased references.
- A translation that selects one CUDA, HIP or OpenCL C kernel (`entry_point=`) no longer refuses undeclared host-side names such as `getLastCudaError` or `rand` in functions the kernel never reaches: the undeclared-name checks now count function-form kernels (`@compute fn`) as stage entries, as the OpenGL generator already did when it dropped those functions. Whole-program translations still refuse such names.
- HLSL, Metal, Slang and WGSL output pass the stage built-ins a helper reads (`gl_LocalInvocationID`, `gl_FrontFacing`, `gl_VertexID` and the rest) to the helpers of a function-form entry (`@compute fn`), as they already did inside a stage block. The CUDA, HIP, OpenCL C and Mojo imports write their kernels that way, so a `__device__` helper that reads `threadIdx` no longer keeps the bare name, which DXC and the Metal compiler reject as undeclared.
- GLSL ES output writes an integer literal used as a float in the float type, as in `x + 1.0`. It used to write `x + 1`, which glslang rejected because GLSL ES converts nothing implicitly (#5058).
- GLSL output now writes each scalar of an array constructor as the element type's constructor, e.g. `mat2[2](mat2(1.0), mat2(2.0))` instead of `mat2[2](1.0, 2.0)`. It used to copy the scalar through, where glslang rejected the constructor with "not enough data provided for construction" (#3636).
- GLSL output passes one buffer of a structured-buffer array, such as `bufs[1]`, to a helper that takes a `StructuredBuffer`: the helper is copied to read `bufs[1].data` directly, the form a single buffer already gets. Before, the helper declared an unsized array parameter (`uint localCounts[]`), which glslang rejects with "array size required". A buffer selected by a run-time index is refused with a typed diagnostic, because the copy can name the buffer only for a constant index.
- GLSL, GLSL ES and WebGL output refuse a storage buffer whose element type holds a texture, sampler, image or atomic counter, such as a Metal argument buffer of textures, with a typed diagnostic instead of writing a block that glslang rejects: GLSL interface blocks cannot hold opaque types.
- GLSL output declares a stage entry parameter that the host binds as a block, a `uniform T p @binding(n)` structure (the Rust importer's `#[spirv(uniform)] p: &T`) and a `T p @push_constant` structure, as a uniform block with an instance name instead of leaving every read of `p.x` undeclared; refuses a `@constant_id(n)` entry parameter, which carries no default value for a GLSL specialization constant, instead of dropping it; and converts a `uint` level of `textureSize` to the `int` GLSL declares.
- GLSL output keeps the separate textures and sampler that a stage entry point takes as parameters, as Metal and rust-gpu kernels declare them, for a Vulkan compilation: they are declared as `texture2D` and `sampler` under `#ifdef VULKAN` and paired where they are sampled, as module-scope resources already were. Before, both compilations read combined `sampler2D` uniforms, so a Vulkan compilation lost the source's `OpTypeSampler`.
- GLSL ES output declares a storage image that is only read `readonly` and one that is only written `writeonly`, which GLSL ES 3.10 requires of every format but `r32f`, `r32i` and `r32ui`, so glslang accepts those shaders. An image of another format that is both read and written, or passed to a function, is refused with a typed error (#5223).
- GLSL ES and WebGL output write the 32-bit floating remainder of Metal's `fmod`, CUDA's and HIP's `fmodf` and OpenCL C's `fmod`, whose helper needs only `floatBitsToUint` and `uintBitsToFloat`, instead of refusing it; the 64-bit remainder stays desktop GLSL 4.00. GLSL ES output drops the `gl_PerVertex` redeclaration a SPIR-V module imports when the program names only `gl_Position` and `gl_PointSize`, whose implicit declarations it then uses (an `invariant` member becomes `invariant gl_Position;`), so SPIR-V vertex, geometry and tessellation shaders that never touch `gl_ClipDistance` or `gl_CullDistance` translate to GLSL ES instead of being refused for those unused members. Metal's 32-bit `fabs`, `fmin`, `fmax` and `select`, which need only `abs`, `isnan` and the conditional operator, are written for GLSL ES 3.00, WebGL 2 and desktop GLSL 3.30 instead of being refused below desktop GLSL 4.00; their 64-bit forms still need GLSL 4.00.
- GLSL ES output (`gles`) follows more of the ESSL rules desktop GLSL does not have: it converts the subgroup lane operands, buffer lengths and bit counts that meet a `uint`, renames a program name that hides a built-in function, enables GL_NV_shader_noperspective_interpolation for `noperspective`, rounds `half` values from GLSL ES 3.10, declares no `double` subgroup helpers, and refuses the stages, image types and built-ins GLSL ES lacks (#5054, #5164).
- GLSL ES output that carries an artifact contract record, such as the `crosstl-fixed-samplers` record of an OpenCL `sampler_t` or Metal `constexpr sampler`, keeps `#version NNN es` on the first line and writes the records after it. GLSL ES admits nothing before `#version`, so glslang rejected those shaders. Desktop GLSL, HLSL and Metal output keep their records on the first line.
- GLSL output writes a stencil reference that a CrossGL fragment shader assigns by name (`gl_FragStencilRefEXT` or `gl_FragStencilRefARB`) as `gl_FragStencilRefARB` and requires `GL_ARB_shader_stencil_export`, instead of emitting the CrossGL name with no extension. GLSL ES and WebGL output refuse the stencil reference, whether named or declared through a member's semantic, because no OpenGL ES or WebGL 2 extension exports one; WebGL used to emit it under the desktop-only extension.
- The GLSL importer now reads GLSL's two-argument `atan(y, x)` as CrossGL's `atan(y, x)`, as the SPIR-V importer does. It wrote `atan2(y, x)`, the spelling Metal's `atan2` imports to, so HLSL output reproduced Metal's `atan2` with a polynomial helper instead of calling HLSL's `atan2`, and GLSL output wrapped the source's `atan` in a bit-test helper.
- GLSL input writes `interpolateAtCentroid`, `interpolateAtSample` and `interpolateAtOffset` under their CrossGL names instead of `interpolate_at_*`, so GLSL fragment shaders that use them translate to SPIR-V and HLSL; and a `std140` storage block whose only member is a runtime array of scalars, two-component vectors or other elements whose std140 stride is rounded up to 16 bytes keeps its block form, instead of importing as a structured buffer that every target read with std430 offsets. GLSL and GLSL ES output refuse a uniform block whose structure holds a texture, sampler, image or other opaque member (GLSL 4.60 section 4.3.9), as Metal's `constant Slot& slot` with a texture member imports, with `project.translate.opengl-lowering-unsupported` instead of writing a block that glslang rejects.
- GLSL ES and WebGL 2 input reads GL_OVR_multiview's `gl_ViewID_OVR` as CrossGL's view index (`uint(gl_ViewIndex)`), so HLSL, Slang, Metal and SPIR-V output read `SV_ViewID`, `[[amplification_id]]` or the `ViewIndex` built-in instead of an undeclared `gl_ViewID_OVR`. GLSL and WebGL output write a vertex stage's view count `layout(num_views = N) in;` under GL_OVR_multiview2 instead of dropping it, and a vertex stage that states its view count now reads the view index instead of being refused; a view count other than one positive integer constant is refused.
- GLSL and GLSL ES output convert a `uint` fragment input structure member that reads `gl_Layer`, `gl_ViewportIndex`, `gl_ShadingRateEXT` or `gl_FragFullyCoveredNV`, as HLSL's `SV_RenderTargetArrayIndex`, `SV_ViewportArrayIndex`, `SV_ShadingRate` and `SV_InnerCoverage` import, to `uint`, as an entry parameter already did; `input.layer & 1u` was written as `gl_Layer & 1u`, which GLSL ES rejects. GLSL ES output refuses `gl_FragFullyCoveredNV`, which only desktop GLSL declares, instead of writing a program glslang rejects.
- GLSL and GLSL ES output translate a texture operation whose resource operand is marked `nonuniformEXT`, as a SPIR-V `NonUniform` sampler load imports (`textureLod(nonuniformEXT(tex[nonuniformEXT(k)]), ...)`), instead of refusing it: GL_EXT_nonuniform_qualifier accepts the marker on any expression, and the operand names the resource it marks.
- GLSL output converts the results of HLSL's 8-bit packing intrinsics (`unpack_u8u32`, `unpack_s8s32`, `pack_*_u8`/`pack_*_s8` and `dot4add_*8packed`) when the receiving variable has the other signedness, as in `int4 v = unpack_u8u32(p);`, instead of writing an implicit `uvec4` to `ivec4` assignment that glslang rejects; and writes CrossGL `infinity()` as `uintBitsToFloat(0x7f800000u)` instead of an undeclared call.
- GLSL output keeps a program-scope function's call to a built-in such as `subgroupBarrier()` when one stage declares a helper of that name, and no longer copies the function into that stage. It used to rename the call to the stage's helper, which no stage declares at program scope, and define the function twice in the stage (#5046).
- OpenGL software subgroups (`software_subgroup_width`) resolve a `subgroup`-prefixed name through the program's declarations before refusing it as a raw hardware subgroup built-in, so a parameter, local, global or function that the source declares under such a name, such as a Metal `uint subgroup [[simdgroup_index_in_threadgroup]]` parameter, translates instead of failing with `opengl-software-subgroup-invalid` (#2014). Undeclared names and the `gl_Subgroup*` values stay refused.
- GLSL and GLSL ES output read a fragment input struct member declared `uint` for `gl_SampleMaskIn`, `gl_SampleID` or `gl_PrimitiveID` converted with `uint(...)`, matching the existing entry-parameter alias. Without the conversion an expression such as `input.mask & 1u` became `gl_SampleMaskIn[0] & 1u`, which glslang rejects because GLSL has no `int & uint` operation (#5055).
- GLSL output declares a shader-scope `let` written without a type with its initializer's type, as `uniform vec3 v = vec3(1.0, 2.0, 3.0);`, and refuses one whose initializer has no type it can infer. Before, every such declaration was a `float`, so a vector value was refused as a vector-to-scalar conversion and an initializer that names no declared value was written out unchanged.
- GLSL and WGSL output lower the HLSL `unpack_s8s16` and `unpack_u8u16` intrinsics instead of refusing them: GLSL splits the packed bytes into `ivec4`/`uvec4` lanes with the same bit operations as `unpack_s8s32`/`unpack_u8u32` (GLSL holds `int16_t4`/`uint16_t4` in those lanes, and a widened byte already fits a 16-bit lane), and WGSL writes `unpack4xI8`/`unpack4xU8`. The HLSL implicit conversion to a variable of the other signedness is made explicit, as for the 32-bit unpacks.
- GLSL output lowers a pointer view of a shared array that changes the element width, such as ``reinterpret_cast<threadgroup float*>(tile)`` over a ``threadgroup half`` array, to one ``shared uint`` array of 32-bit words, with 16- and 8-bit elements packed as lanes and read or written through bit extraction and insertion. A view that keeps the 32-bit width but changes the type is still refused with a typed diagnostic (#4823).
- GLSL output declares an unqualified module-scope variable that the program writes (a WGSL `var<private>`) as a private global instead of a `uniform`, which GLSL cannot store to; redeclares `gl_ClipDistance` and `gl_CullDistance` with their size when a stage structure names the whole distance array, so the array can be assigned and read whole; and writes the `nointerpolation` and `linear_*` interpolation spellings (Slang entry parameters) as `flat`, `centroid`, `sample` and `noperspective` instead of dropping them; and writes `asdouble` of two `uint` vectors as a `dvecN` of per-component `packDouble2x32` calls instead of one conversion glslang refuses.
- CUDA and HIP output compute `%` and `mod` on `half` scalars and native `half2` vectors on the values converted to `float`, as for `float`, instead of writing `%` or `fmodf`, which do not compile on halves (#3119).
- HLSL output converts a `T[N]` call result assigned to an array variable (`float a[3]; a = spread(x);`) to the array through a typedef flat cast. The emitter holds such results as a vector or a `CrossGLFixedArray` struct, and assigned them unchanged, which DXC rejects; SPIR-V imports declare every local this way.
- HLSL output lowers `atomicThreadFence` on device, texture, threadgroup and object-data memory, at thread, SIMD-group, threadgroup or device scope and any memory order, to `DeviceMemoryBarrier`, `GroupMemoryBarrier` or `AllMemoryBarrier`, the HLSL fence that covers the memory it names. Only the threadgroup acquire-release fence was lowered, so every sequentially consistent Metal atomic (`atomic_fetch_add`, `atomic_exchange`, `atomic_compare_exchange_weak`, ...), which the Metal importer brackets with device-scope fences, was refused. System scope stays refused: HLSL has no fence toward the host.
- HLSL output passes an element of a GLSL buffer block (an indexed element, a member, a vector component or a matrix column) to an `out` or `inout` parameter by copying it into a local, calling, and storing the local back through the block's byte-address layout. HLSL cannot bind a `RWByteAddressBuffer` load to a reference parameter, so the call was written with a load as its argument and DXC rejected it. This applies to call statements and to `x = f(...)` and `T x = f(...)`; a call inside a larger expression, an argument with side effects and a read-only block stay refused with a typed diagnostic.
- HLSL output compares two pointers into the same buffer with the same element view by their offsets. It used to write `p != q` with neither name declared in HLSL. A pointer used as a truth value, compared with null, with an integer or with a pointer into another buffer is refused with a `DirectXLoweringRefused` diagnostic that names the comparison.
- HLSL output reads a fragment shader's `gl_SamplePosition` as `GetRenderTargetSamplePosition(SV_SampleIndex) + 0.5`, in the entry point and in the helpers it calls, reusing an input that already carries `SV_SampleIndex`. Any other CrossGL `gl_` built-in the generator has no value for, such as `gl_SMIDNV`, `gl_DeviceIndex` or the AMD barycentrics, is now refused instead of being written under its GLSL name, an undeclared HLSL identifier.
- HLSL compute helpers now receive the workgroup size from the entry point that calls them. This works for fixed sizes and for sizes the host defines when compiling the shader (#5257).
- HLSL output gives a domain entry's `float4` result the `SV_Position` semantic, as a vertex entry's already has: a Metal post-tessellation `vertex float4` function and a CrossGL tessellation evaluation entry return the clip-space position. Members of hull and domain interface structures that carry only `@location(N)` take `TEXCOORD<N>`, as vertex outputs and pixel inputs do, so hull and domain signatures link by location. Before, DXC rejected the domain entry because an output had no semantic.
- HLSL output writes through a dynamic matrix column (`m[k].y = v`, `m[k].x += v`, `m[k].y++`, an `out` or `inout` argument `m[k]` or `m[k].y`, the result argument of `modf` or `frexp`) into the matrix itself. It used to write them through `transpose(m)[k]`, which DXC accepts but applies to a temporary, so the write was lost. A dynamic column write whose value is used is refused.
- HLSL output of a GLSL or SPIR-V geometry shader that reads no per-vertex input declares an empty input vertex structure. It used to get an `int _crossgl_empty;` padding member without a semantic, which DXC rejects in an entry signature ("Semantic must be defined for all parameters"), so `EmitVertex` and `EndPrimitive` probes did not compile.
- HLSL output of a CUDA, HIP or OpenCL file with several kernels keeps each kernel's parameters apart. With `entry_point=` it now drops the other kernels' hoisted buffers and constant-buffer members before pruning, and the whole file renames a later kernel's parameter that collides with an earlier one's to `<kernel>_<name>`, so two kernels taking `int width` or a buffer named `part` no longer write one HLSL name twice, which DXC rejects.
- HLSL output types each node of an operator expression once while it generates the expression. Generating `c32 + z * (c31 + z * (... c0))` typed the whole tree again at every level, so the time grew with the square of the depth: a Horner polynomial of depth 32 now takes 0.2 s instead of 1.1 s, and a CUDA sum of 250 terms 0.6 s instead of 15 s. The generated HLSL is unchanged.
- HLSL output writes a GLSL or SPIR-V fragment interlock critical section as rasterizer-ordered views: every buffer block or image the section reaches becomes a `RasterizerOrderedByteAddressBuffer` or `RasterizerOrderedTexture*`, and `beginInvocationInterlockARB()`/`endInvocationInterlockARB()` are dropped; before, the calls were refused. `interpolateAtSample`, `interpolateAtCentroid` and `interpolateAtOffset` become `EvaluateAttributeAtSample`, `EvaluateAttributeCentroid` and `EvaluateAttributeSnapped`, whose `float2` offset is now converted to the 4-bit sixteenths of a pixel HLSL takes instead of being truncated to `int2`. An `int` `gl_Layer` or `gl_ViewportIndex` fragment input is read through a `uint` parameter, as DXIL requires.
- HLSL input keeps a pixel shader entry whose name does not start with `ps`. The importer marked such an entry, for example `float4 frag(float4 c : COLOR0) : SV_Target`, as a plain function, so CrossGL synthesized an empty entry and the translated shader wrote nothing (GLSL `void main() {}`). Every function the importer writes into a stage block now carries `@ stage_entry`.
- HLSL output now drops the leading type arguments of a generic call such as `bump(vec2, w, w)`, which names the generic's type parameter with its first argument, and calls the specialization with the value arguments only: `bump_vec2(w, w)`. It used to pass `vec2` as a value argument, which DXC rejects as an undeclared identifier (#3549).
- HLSL output indexes a helper's storage or workgroup pointer parameter with its element offset when the pointer is the destination of an atomic operation (`c[uint(c_offset)]`). Bare pointer atomic destinations from CUDA, HIP and OpenCL C used to print the buffer handle itself (`InterlockedAdd(c, v)`) or fail lowering, which DXC rejected (#5303).
- HLSL output writes `buffer_load` and `buffer_store` on a helper's `device T*` parameter as reads and writes through the pointer's buffer and element offset (`data[off + i]`, `data[off + i] = v`). The store used to come out as `data.Store(i, v)`, which DXC rejects on typed and structured buffers, so Metal matrix-buffer and row-major buffer kernels did not compile as HLSL.
- HLSL output numbers the implicit `t`, `u` and `b` registers of buffers, textures, images and constant buffers in one sequence, in declaration order, as SPIR-V, Vulkan GLSL and Metal number their bindings. Counting each class from 0 put `readonly buffer fin; buffer outp;` at `t0` and `u0`, which DXC's SPIR-V back end binds both at binding 0. An implicit register now takes a slot that is free in all three classes, also of the registers the source gives explicitly. Samplers keep their own `s` sequence.
- HLSL output reads a pixel shader's coverage input declared the GLSL or SPIR-V way, `int`, `int[1]` or `uint[1]` (as the SPIR-V importer writes `gl_SampleMaskIn`), through a `uint` `SV_Coverage` parameter and a local of the declared type. Before, a SPIR-V fragment shader that read `gl_SampleMaskIn` was refused, because the input reached the generator named by the output built-in `gl_SampleMask`.
- Slang output refuses a push-constant block whose member offsets overlap with a typed error, as the DirectX, SPIR-V and GLSL backends already do, instead of writing `[[vk::offset]]` values that slangc compiles to SPIR-V that spirv-val rejects.
- HLSL output gives an unbounded resource array without a binding (`Texture2D layers[]`) a register space of its own, above every space the program names, when a resource of its register class follows it. An unbounded array holds every register of its class from its first one up, so DXC refused the resource numbered after it ("resource scale at register 1 overlaps with resource layers at register 0, space 0"). An unbounded array that nothing of its class follows keeps its register.
- HLSL output reduces a signed or 16-bit integer `subgroupAnd`, `subgroupOr` or `subgroupXor` (`simd_and`, `OpGroupNonUniformBitwise*`) through the `uint` or `uint64_t` overload of `WaveActiveBit*`, the only ones DXC declares, instead of writing a call DXC rejects. A vector `subgroupAllEqual` (`OpGroupNonUniformAllEqual`) in a `bool` context, including an `if` condition and an `&&` or `||` operand, becomes `all(WaveActiveAllEqual(...))`, which compares the whole value as GLSL and SPIR-V do; it used to be refused.
- Metal output reads `gl_SamplePosition` as `get_sample_position` of the sample index and `gl_NumSamples` as `get_num_samples()` in fragment functions, and gives the aliases `gl_IsFrontFace`, `gl_BaseVertexARB`, `gl_BaseInstanceARB` and `gl_DrawIDARB` their canonical built-ins. These names, and built-ins MSL has no equivalent for (`gl_SMIDNV` and the other NV SM values, `gl_DeviceIndex`, `gl_FullyCoveredEXT`, `gl_FragInvocationCountEXT`, the AMD barycentrics, the NV viewport masks, `gl_PrimitiveShadingRateEXT`, a fragment function's `gl_ClipDistance`, `gl_CullDistance` or quad-group index, and `gl_NumSamples` outside fragment functions), were written verbatim as undeclared identifiers; the latter are now refused with `BuiltinValueUnsupportedError`.
- Metal input materializes a function template for each deduced call when its body reads a static member of a dependent type (`decltype(tag)::bias`, `T::bias`) or when a parameter is a struct template instance over its own parameters (`thread Tile<T, 2>&`). The importer used to refuse the first form with `Cannot materialize Metal static constant T::bias` and the second with `cannot infer concrete template arguments`, on every target.
- Metal output scoped to one CUDA or OpenCL C kernel (`entry_point=` or `translate_entries`) keeps only that kernel's parameters. It used to keep another kernel's `<kernel>_Args` block when the two shared a value parameter name, and another kernel's buffer of the same name, and then refused the overlapping `[[buffer(n)]]` or the differing declaration.
- Metal output passes the threadgroup size and the SIMD-group values to the compute helpers that read them. A helper's `gl_WorkGroupSize` (also a CUDA `blockDim` or cooperative-group `block.size()`) was written verbatim, an undeclared identifier, and a helper's `gl_SubgroupSize`, `gl_SubgroupInvocationID`, `gl_SubgroupID` or `gl_NumSubgroups` was refused. The kernel now takes `[[threads_per_threadgroup]]`, `[[threads_per_simdgroup]]`, `[[thread_index_in_simdgroup]]`, `[[simdgroup_index_in_threadgroup]]` or `[[simdgroups_per_threadgroup]]` and passes it on, as it already did for `gl_WorkGroupID` and `gl_LocalInvocationIndex`.
- Metal output compiles a hull stage whose control-point record has an array member with a location or a vertex semantic, such as `[[vk::location(6)]] float pnPatch[10] : TEXCOORD6`. The kernel's record kept `[[attribute(6)]]` after the array's extent, which Metal rejects (an attribute there appertains to the type, and `[[attribute(n)]]` takes no array); a structure that no entry reads as `[[stage_in]]` now keeps such an array without it.
- Metal input imports the member functions of an MSL `array<T, N>`: `size()` and `max_size()` become the extent, `empty()` a constant, and `front()` and `back()` the first and last element, where the importer copied each call verbatim and DXC, glslang and spirv-val rejected the result; `data()` is refused. A file that declares a struct method no longer refuses member calls on `array`, `mesh`, `patch_control_point` and `sparse_color` receivers, or on a `using` or `typedef` alias of them.
- Metal input: `dfdx` and `dfdy` import as `dFdx` and `dFdy`, `rint` (also in the `fast` and `precise` namespaces) as `roundEven`, `max3`, `min3`, `fmax3` and `fmin3` as two nested `max` or `min` calls, `median3` and `fmedian3` as a call of a helper that evaluates each argument once, `simd_is_first` as `WaveIsFirstLane`, `simd_shuffle_rotate_down` and `simd_shuffle_rotate_up` as `WaveRotate`, and `simd_is_helper_thread` and `quad_is_helper_thread` as `gl_HelperInvocation` in a fragment function and `false` elsewhere. They kept their Metal names before, which GLSL, HLSL, SPIR-V and Slang output refused.
- Metal input: `sincos(x, cosval)`, including `fast::sincos` and `precise::sincos`, now imports as a CrossGL helper that stores the cosine and returns the sine, called where the source called `sincos` and evaluating `x` once. The two-operand call used to be copied into CrossGL unchanged, so HLSL and Slang output carried a call DXC and slangc reject, and GLSL, SPIR-V, WGSL and CUDA output refused the kernel. `double` operands are refused with `project.translate.metal-sincos-unsupported`.
- Metal output gives a matrix `select` its matrix type, so a matrix select nested in another becomes nested conditional expressions and `q *= select(n, m, c)` becomes `q = q * (c ? m : n)`. Both kept forms the Metal compiler rejects (#5288).
- Metal input marks an index into an array of textures or samplers with `NonUniformResourceIndex` unless the index is a literal or a `constant` value, because MSL lets the index differ between threads while CrossGL, HLSL and GLSL assume an unmarked one is uniform. GLSL output now keeps `nonuniformEXT`, SPIR-V the `ShaderNonUniform` capability and `NonUniform` decorations, and HLSL `NonUniformResourceIndex` for such reads. CUDA, HIP and Mojo output, which index arrays of texture objects directly, drop the qualifier instead of refusing it.
- Metal input no longer declares a partial struct specialization such as MLX's `Limits<complex_t<T>>` in the imported CrossGL. It was written as a generic struct with a mangled name whose dependent initializer called the undeclared `complex_t_u3cT_u3e`, so SPIR-V output refused every MLX kernel that includes `utils.h` and calls `max`. Each use is still materialized from the specialization as a concrete struct.
- Metal output declares a CrossGL `readonly buffer T* name` as a `const device T*` argument, in the entry and in the helpers it is passed to, so the Metal library reflects it as read-only like the HLSL, GLSL and WGSL read-only inputs, and a store or atomic through it is refused with a typed diagnostic.
- Metal input marks the `float4` result of a vertex function, post-tessellation vertex functions included, as the vertex position (MSL 5.2.3.3). SPIR-V output now writes it to the `Position` built-in instead of an output at location 0, and an HLSL domain shader translated from a Metal patch function returns `SV_Position`.
- Mojo input imports ``stack_allocation[N, T, address_space=AddressSpace.SHARED]()`` as a CrossGL workgroup array, ``Array[T, N]`` and ``InlineArray[T, N]`` as CrossGL arrays and ``value.copy()`` as the value. In a pointer kernel it refuses, by name, a method of a local value, a parameterized call and any other ``stack_allocation`` instead of writing Mojo text into CrossGL. Mojo output writes a workgroup array declared in a compute entry's body as a shared ``stack_allocation`` (it was a thread-local ``StaticTuple``), passes a module-scope value only to functions that read it where no parameter or local of that name is in scope, and refuses a member access that could be a structure field or a swizzle of a value of unknown type.
- Mojo input marks a stage entry that is not named `main` (`fn fragment_main`, `@fragment fn shade`) with `@ stage_entry`, so CrossGL takes that function as the stage entry instead of looking for a `main`.
- CUDA and HIP output lowers `half2 % half` and `mod(half2, half)` through component-wise float remainder helpers instead of emitting `(v % s)` or `fmodf(v, s)`, which nvcc and hipcc reject (#5193).
- OpenCL C input imports a program-scope `global` variable as a CrossGL `device` variable instead of refusing it, so CUDA and HIP output declare it `__device__`. The other targets refuse it with the typed device-variable diagnostic (#4563).
- Rust output gives resources without an explicit binding the lowest free slots, as the GLSL, HLSL and Metal outputs do. A constant block bound at ``@binding(3)`` no longer moves a kernel's storage buffers to bindings 4 and 5.
- Rust output of a generic function that declares an uninitialised local array of its type parameter bounds the parameter by `Default` as well as `Copy`, since the array is filled with `Default::default()`, and so does a generic function that passes its own type parameter to one (#5192).
- Rust output renames a CrossGL name spelled `_`, such as the SPIR-V importer's name for an anonymous block instance, to `__`, since Rust reads `_` as the wildcard pattern and rejects it in an expression.
- Slang output types each operand of a binary or unary expression once. A left-deep chain such as `a[0] + a[1] + ...` used to take time exponential in its length (an 18-term CUDA sum took 19 seconds and a 120-term one did not finish); typing is now quadratic, and an 18-term sum translates in a fraction of a second.
- Slang input now gives a typed storage texture declared without a format the format slangc 2026.20 infers from its element type (`RWTexture2D<uint>` is `r32ui`, `RWTexture2D<unorm float4>` is `rgba8`), imports a separate `Texture*` as a CrossGL texture instead of a combined sampler, and imports `sinpi`, `cospi` and `tanpi` as `sin`, `cos` and `tan` of `pi * x`. Slang output writes CrossGL texel buffers (`samplerBuffer` `texelFetch`, `imageBuffer` `imageLoad`/`imageStore`) as `Buffer<T>` and `RWBuffer<T>`.
- Slang output writes a product with a matrix `select(...)` operand, such as `select(n, m, c) * v`, as `mul(...)`. It used to write `*`, which slangc rejects for a matrix and a vector and reads as a per-component product for two matrices (#5191).
- Slang input reads `IsHelperLane()` as `gl_HelperInvocation`, as the HLSL importer does. SPIR-V input no longer wraps a texture selected with a non-uniform index in a second `nonuniformEXT(...)` when glslang or DXC decorates the loaded image `NonUniform` too, so SPIR-V to HLSL and Slang translate it. Slang output writes a component of a sample, such as `textureLod(...)[0]`, assigned to a `float`.
- Slang vertex and fragment entry points with non-`main` names now retain explicit `@stage_entry` annotations when translated through CrossGL (#4523).
- Slang output: fix the faults that the translation matrix found in HLSL, Metal, GLSL and CUDA sources translated to Slang. Switch cases that declare the same local name keep their own scopes; MSL's two-operand `sincos`, empty initializers (`float4 v = {};`), `packDouble2x32`/`unpackDouble2x32`, entry-parameter interpolation modifiers, `gl_BaryCoordEXT`, `gl_BaryCoordNoPerspEXT` and `gl_ShadingRateEXT` now compile with slangc; a GLSL buffer element passed to an `inout` or `out` parameter is copied in and out; `IncrementCounter`/`DecrementCounter` use an explicit counter buffer; compute-stage implicit-LOD samples read the base level; inferred declarations are `var` and C's `char`/`short` are Slang's 8- and 16-bit integers. Slang output now refuses, instead of writing, a built-in type of another language (`cudaTextureObject_t`), binary64 math that slangc writes as 32-bit GLSL.std.450 instructions, and a resource member of an element of an array or buffer of structures.
- Slang input that defines its own `select` imports each call to the built-in `select(cond, t, f)` in CrossGL's order, `select(f, t, cond)`, and renames the source's function, for example to `select_1`. These calls used to be copied unchanged, so they reached every target with the condition first. A call whose argument types do not show which `select` it calls raises `SlangSelectOverloadError` (#4587).
- Slang output writes a matrix times a vector `select(...)`, such as `m * select(a, b, c)`, as `mul(...)`. It used to write `*`, which slangc rejects for a matrix and a vector (#5287).
- Slang and WGSL output now drop the leading type arguments of a generic call such as `bump(vec2, w, w)` and call the specialization with the value arguments only. Slang used to pass the type as a value, `bump_vec2(vec2, w, w)`, and WGSL refused the call because it read `vec2` as an argument of unknown type (#3549).
- The SPIR-V importer now reads GLSL.std.450 `Atan2` as CrossGL's two-argument `atan(y, x)`. It wrote `atan2(y, x)`, the spelling Metal's `atan2` imports to, so HLSL output reproduced Metal's `atan2` with a polynomial helper instead of calling HLSL's `atan2`, and spirv->hlsl results differed from the source's `Atan2` in the last bits.
- Vulkan SPIR-V output expands scalar elements of matrix array constructors into diagonal matrices, including in shader-scope constants. Short constructors fill omitted elements with zero matrices (#3675).
- SPIR-V output writes a CUDA or OpenCL C file with several kernels as one module with an entry point per kernel. Every kernel binds its own parameters from binding 0, which was refused as "Duplicate SPIR-V resource binding"; resources of different kernels may now share a descriptor slot, identical parameters of several kernels are one variable, a parameter another kernel declares differently gets its own, and each kernel reads its own `<kernel>_Args` members. CUDA helper functions that take pointers (`__device__ float get(const float* a, int i)`) are bound to the buffer, offset or `__shared__` array they receive instead of being refused as "Unknown type ptr<f32>".
- SPIR-V input now refuses a scalar, vector or matrix type declaration whose literal operands are missing, extra or out of range (for example `OpTypeInt 321`, `OpTypeInt 32 2`, `OpTypeFloat 7` or `OpTypeVector %float 5`) with `project.translate.spirv-invalid-module`, as `spirv-as` and `spirv-val` do. Before, an `OpTypeInt` without its signedness operand crashed the importer with an `AttributeError`, and an unsupported width imported as `int` or `float`. Found by the nightly importer crash fuzzer.
- SPIR-V, WGSL and Slang output now lower a union's `ushort2` 16-bit lane view (`union { uint2 val; ushort2 halves[2]; }`) to the lanes of its storage words, reading each `u16vec2` as one word and writing one lane or a whole vector into it, with no `Int16` capability. Signed 16-bit lane views and `u16vec4` views stay refused, and other generators keep refusing 16-bit lane views as before.
- Every output except CrossGL now refuses, with `member-placement-unsupported`, a storage buffer whose element struct, or buffer-block struct, carries `@offset` or `@align` placements that move a member from where the buffer's layout puts it, such as HLSL `[[vk::offset(16)]]` in a `StructuredBuffer` element or GLSL `layout(offset = 16)` in a buffer block. Previously, every generator declared the struct without the placement and read the member from other bytes (#5253). Placements that agree with the buffer's layout are still accepted.
- CrossGL function bodies may name only the `gl_` identifiers GLSL or CrossGL defines: a built-in value, a GLSL built-in constant or uniform, `gl_in`/`gl_out`, or a constant or array of a GLSL extension the importers read. Any other `gl_` name (`gl_CurrentRayTimeNV`) is refused as undeclared instead of being copied into HLSL, MSL, Slang and GLSL output, and a fragment body that names `gl_Position` or `gl_PointSize`, which GLSL declares in no fragment shader, is refused. The aliases `gl_IsFrontFace`, `gl_BaseVertexARB`, `gl_BaseInstanceARB` and `gl_DrawIDARB` now take their canonical names (`gl_FrontFacing`, `gl_BaseVertex`, `gl_BaseInstance`, `gl_DrawID`) in attributes and where a body reads them, so every target reads the built-in instead of writing the alias verbatim; GLSL output before version 4.60 still spells the draw parameters with the `ARB` suffix and requires `GL_ARB_shader_draw_parameters`.
- SPIR-V, WGSL and Slang output write the `vec4` result of a vertex entry (and, in SPIR-V and Slang, of a tessellation-evaluation or domain entry) that has no semantic as the position, as GLSL, HLSL and Metal output do. A Metal vertex function's `float4` result is its position, so Metal vertex and post-tessellation vertex shaders translated to SPIR-V stored it to a user output at location 0, WGSL wrote `-> vec4<f32>` without the `@builtin(position)` that naga requires, and Slang wrote no `SV_Position` for a domain shader.
- WGSL output now writes a dereference of a storage buffer, `*buf` or `*(buf + i)`, as the element access `buf[0]` or `buf[i]`, and refuses a dereference of a buffer that has no element-access form. Previously, it copied the `*` into the shader, which naga rejects because a WGSL storage array is not a pointer (#4751).
- The WGSL output refuses a shader that reads `gl_HelperInvocation` with a diagnostic naming the built-in, since WGSL has no helper-invocation value. Before, the name was written unchanged and WGSL validation rejected the module.
- WGSL input writes `countLeadingZeros` and `countTrailingZeros` with CrossGL's bit scans `findMSB` and `findLSB`, as the Metal importer writes MSL's `clz` and `ctz`, so GLSL, HLSL, CUDA, HIP and Slang output translate them. They used to be imported as Metal's `clz` and `ctz`, which those generators refuse.
- WGSL output types the operands of a long arithmetic chain such as `a + b + c + ...` once per operand. Mixing integer and float operands used to type every operand twice per level, which made the time exponential in the chain's length (a minute for 16 terms).
- WGSL and Slang output declare a compute entry's bound `var<uniform>` parameter, the form the HIP importer gives each scalar kernel argument, as a module uniform at its group and binding. WGSL kept it as an entry argument without a binding, which naga rejects, and Slang made it an entry-point uniform away from the binding the host sets. Storage parameters without an `@binding` now take the next free bindings instead of being refused as a collision.
- WGSL output writes valid WGSL for constructs that HLSL, Metal, GLSL, CUDA and SPIR-V sources translated straight to WGSL got wrong: bit casts of vectors named `float3`, implicit conversions between vectors of different element types (`uint2 r = countbits(i)`, `int2 r = sign(f)`) and between `bool` and numbers, `Texture1D.SampleGrad` (as `textureSampleLevel` at the gradients' level), NaN and infinity bit constants (made at run time, since a const-expression NaN is a WGSL error), `T a[N] = {}`, Metal entry textures and samplers (now module bindings), Metal vertex entries returning a bare `float4` (the position), Metal `atomic_compare_exchange_weak_explicit`, and GLSL reads of `gl_FrontFacing`, `gl_SampleID`, `gl_PrimitiveID`, `gl_VertexID` and `gl_InstanceID`.
- WGSL output now writes a CrossGL `var<uniform>` with an initializer, such as the one CUDA's `__constant__ float KC = 4.0f;` imports to, as a module-scope `const` with that value. It used to write a bare `var<uniform> KC: f32;`, so the kernel read the host's buffer instead of 4.0 (#3558). A GLSL-style uniform default, which WGSL cannot declare, is refused instead of losing the value, and every target except CUDA and HIP refuses an initialized module-scope `var<storage>` variable, whose initializer the buffer forms used to drop.
- WGSL output passes a workgroup variable that atomic built-ins also update to `workgroupUniformLoad` as `&counter`, the pointer to its `atomic<T>` declaration. It used to write `workgroupUniformLoad(&atomicLoad(&counter))`, which naga rejects because a function result is not a reference.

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

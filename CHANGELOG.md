# Changelog

Notable changes to CrossTL for people who install and use it, newest first. Internal refactors, test and CI changes are left out; the commit history has them. Entries for newer changes wait in `changelog.d/` until the next release is prepared.

## [Unreleased]

---

## [4.0.0] - 2027-01-01

Happy New Year, everyone! Thank you for sharing shaders, reporting bugs and contributing fixes throughout 2026.

CrossTL 4.0.0 lets you translate one kernel from a larger source file, check CrossGL against a target before generating code, and run double-precision calculations on targets without a native `double`. If you bind resources from host code, regenerate your binding tables and check the strides below before upgrading.

The [full 4.0.0 notes](https://github.com/CrossGL/crosstl/blob/fc6ebcecbde25e6a23290b3542731ae9a9dd024f/CHANGELOG.md#400---2027-01-01) cover 1,217 changes.

### Breaking Changes

- Metal stage inputs match outputs by name or `[[user(KEY)]]`. Give both sides the same key if you used different names and relied on field order.
- HLSL register spaces map to separate ranges in Metal. Use the generated Vulkan bindings when Metal stages reuse one slot for incompatible resources, since the bindings can now differ.
- Metal arrays of `float3` advance 16 bytes per element and arrays of `packed_float3` advance 12. Remove any extra padding you added for packed data.
- HLSL `ConstantBuffer<T>` keeps the source offsets even when the target needs a wrapper around the block.
- CUDA and HIP projects targeting Metal, DirectX, WGSL, OpenGL or Vulkan expose bindings and defaults for `__constant__` scalars with 32-bit literal initializers. A host can override a value for one dispatch, even when a single-file translation would inline it.
- Metal, HLSL, Slang, CUDA, HIP and OpenCL C now report a missing quoted header with its file and line. Supply the header or add its directory to `include_paths`.
- CrossGL reports mismatched matrix dimensions, unused constructor arguments and calls with the wrong number of arguments.
- If a CUDA kernel uses warp-level matrix instructions, choose an explicit block size that fills complete 32-thread warps or leave the launch size to the host.
- Converting a whole buffer address to an integer now fails on targets that cannot represent it. Alignment checks such as `(size_t)p & 15` still work.

### Added

- Use `crosstl.translate(path, backend="vulkan", entry_point="scale")` to select one CUDA, HIP or OpenCL C kernel. A different kernel in the file can use features the target lacks.
- `crosstl.check(source, backend="opencl")` recognizes OpenCL C built-ins such as `get_fence` while checking CrossGL text. Omitting the keyword keeps the usual CrossGL checks.
- Metal, WGSL and OpenGL ES output can store a `double` in two words and use integer arithmetic while preserving the eight bytes the host wrote. Software arithmetic is slower than `float`, and double atomics still need another target.
- Use `hlsl-vulkan` with DXC’s `-spirv` for point sprites, combined image samplers and Vulkan buffer device addresses. For Direct3D 12 draws with nonzero vertex or instance bases, `directx-12-draw-bases` uses Shader Model 6.8.
- WGSL output represents texel buffers as storage buffers, with explicit `r32f` and `rg32f` elements occupying 4 and 8 bytes. An ordinary unformatted HLSL `Buffer<float>` uses 16 bytes per element, while an atomic `RWBuffer<uint>` uses 4.
- Dense GLSL `GL_ARM_tensors` reads, writes and size queries use one buffer per tensor. Place the dimensions before the data or set `source_options={"tensor_buffers": False}` to require the opaque resource.

### Improved

- Large Metal files spend less time resolving type aliases and instantiating templates. When generating GLSL for a file with many kernels, each entry includes only the structures it uses.
- CUDA and HIP projects can choose gradual underflow or flush-to-zero for single-precision multiplication with `binary32_multiplication_profile`. Native multiplication remains the default.

### Fixed

- The 815 fixes in the full notes include Slang matrix products in WGSL and the length of HLSL input patches in Rust. In WebGL 2, conditionals that return structures now evaluate only the selected branch.
- SPIR-V keeps the declared element types in structures with nested arrays and preserves specialization constants that set stage input and output lengths. Ray-tracing shaders can pass an acceleration structure through helpers without declaring its type twice.
- User functions named like Metal ray-tracing null checks now run normally. A call to `is_null_acceleration_structure` could previously return false without evaluating its arguments.

### Known limitations

- Naga 30.0.1 can emit SPIR-V with invalid layout decorations for WGSL workgroup arrays and structures. If you compile WGSL to SPIR-V with Naga, validate that intermediate module before passing it to Vulkan.
- Slang 2026.20 can emit invalid SPIR-V for a write such as `items[i].flags.yx = value` when `flags` is a Boolean vector in a structured buffer. Evaluate the index and value once and write the two components separately.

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

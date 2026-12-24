# Changelog

Notable changes to CrossTL for people who install and use it, newest first. Internal refactors, test and CI changes are left out; the commit history has them. Entries for newer changes wait in `changelog.d/` until the next release is prepared.

## [Unreleased]

---

## [3.9.2] - 2026-12-24

### Added

- GLSL input supports the bit casts and packing functions of 16- and 64-bit values, such as `packInt2x32`, `doubleBitsToInt64`, `float16BitsToInt16`, `pack32` and `unpack16`, for every target that has the types. CUDA, OpenCL and Rust casts between doubles and 64-bit integers now translate to GLSL, HLSL, SPIR-V and Slang too.
- GLSL, SPIR-V, WGSL and Slang output translates local arrays of pointers into one buffer, such as `device const float* rows[8]`, when the pointers have another element type than the buffer. The array holds the offsets of the pointers.
- A built-in function that a target language lacks is defined in the output instead of refused, mostly in CUDA, HIP, OpenCL C, Rust and Mojo: bit fields, extended arithmetic, the `pack` and `unpack` functions, `smoothstep`, `degrees`, `frexp`, `modf`, `ldexp`, `sincos`, `outerProduct`, the vector relations and others. Parameters and helper variables named like a resource no longer refuse a program in Rust and OpenCL C output.
- CrossGL reads `^^` between booleans, `_` between the digits of a number (`1_000_000`), the `h` and `lf` suffixes of half and double literals, and the match patterns `1 | 2` and `-1`.
- Metal's and OpenCL C's fixed-width integer functions translate to every target that accepts the kernel (OpenCL C output still refuses Metal ones): `addsat`, `subsat`, `madsat`, `mulhi`, `madhi`, `absdiff`, `hadd`, `rhadd`, `rotate`, `mul24` and `mad24` of 8- to 64-bit scalars and vectors, and OpenCL C's `add_sat`, `sub_sat`, `mad_sat`, `mul_hi`, `mad_hi` and `abs_diff`. Only Metal output had them.
- Atomic functions on the `float` elements of a GLSL storage block (GL_EXT_shader_atomic_float) translate to GLSL and HLSL, and GLSL output also has the atomic minimum and maximum of floats. They were refused.
- GLSL input supports `demote`, `terminateInvocation` and `helperInvocationEXT()`, for every target.
- GLSL output lowers HLSL Shader Model 6.9's `dx::MaybeReorderThread(hint, bits)` in ray generation shaders to `reorderThreadEXT(hint, bits)` with `#extension GL_EXT_shader_invocation_reorder : require`, which glslang compiles to `OpReorderThreadWithHintEXT`, and the GLSL importer reads `reorderThreadEXT` as that CrossGL call, so GLSL ray generation shaders that reorder translate to HLSL (#3097). The hit-object overloads, and a reorder in any other stage, stay refused.
- GLSL output with `software_subgroup_width` now accepts loops and helpers that leave on a subgroup reduction every invocation agrees on, such as MLX's tile schedule. It used to refuse them as divergent control flow, although the DirectX output already accepted them.
- GLSL output reads the booleans of a Metal constant buffer from their bytes, where it refused the buffer. A struct such as `struct Params { bool forward; int size; };` keeps the layout the host writes for Metal.
- GLSL output accepts functions that sample a texture parameter through several samplers, or a module texture through a sampler parameter that callers bind to different samplers: the function takes one combined sampler per pair. A sampler selected at run time now also works through a function's sampler parameter and for an element of a texture array.
- GLSL output translates pointers to another element type into buffers of 8-, 16- and 64-bit elements, vectors and structures, such as `(device float*)(bytes + offset)` over `device char* bytes`. It declares such a buffer as `uint` words, with the bytes where the source has them.
- HLSL output declares the `threadgroup` pointer arguments of a Metal kernel as `groupshared` arrays, sized by a `static const int <kernel>_<argument>_bytes` that the host can replace.
- HLSL and Slang structured buffers whose elements hold a `float` matrix beside a `float3`, or a `float3x3` itself, are translated to GLSL, SPIR-V, WGSL, CUDA, HIP, Mojo and Rust with the bytes that HLSL reads and writes. They were refused.
- HLSL output reads `bool` vectors, arrays and members of Metal constant buffers from their one-byte positions. Such buffers were refused.
- HLSL's `lit`, `dot2add`, `msad4` and `D3DCOLORtoUBYTE4` translate to every target. The packed byte functions of shader model 6.6 (`pack_u8`, `unpack_s8s32`, `dot4add_u8packed` and the others), `f16tof32` and `f32tof16` now also translate to SPIR-V, CUDA, HIP, OpenCL C, Rust and Mojo, and `asdouble` to SPIR-V and Rust.
- GLSL's `pervertexEXT` fragment inputs, and SPIR-V's `PerVertexKHR` ones, translate to HLSL, as `nointerpolation` inputs read with `GetAttributeAtVertex`. They were refused. A call of `GetAttributeAtVertex` with a variable index, which DXC rejects, selects among the three vertices.
- A workgroup dimension that a specialization constant sets, GLSL's `local_size_x_id` or a named WGSL `@workgroup_size` argument, translates to HLSL, which refused it. `numthreads`, array sizes and `gl_WorkGroupSize` name one `static const` with the constant's default, so a host that compiles a variant changes them together. HLSL constants may also be computed from `gl_WorkGroupSize`.
- HLSL 2021 templates that CrossGL generics cannot express are instantiated by the HLSL importer: alias templates, `vector<T, N>` and `matrix<T, R, C>` sizes, static members and methods of struct templates, partial specializations, bases, member types (also in structures that are not templates), member function templates and specializations of a declared template.
- SPIR-V, WGSL and Slang output declare the `threadgroup` pointer arguments of a Metal kernel, `threadgroup float* scratch [[threadgroup(0)]]`, as workgroup memory. A specialization constant `<kernel>_<argument>_bytes` sizes it, 16,384 bytes shared by the kernel's arguments by default. Slang output also accepts 8- and 16-bit compute inputs, and WGSL output sizes a `groupshared` array by a specialization constant.
- HIP and OpenCL import errors now report `file:line:column` with the source line and a caret under the offending token, and `crosstl translate` accepts `--diagnostics-format json` for a machine-readable diagnostic with line, column and message fields.
- HLSL, GLSL and SPIR-V output follow a Metal pointer to one local structure or member, such as `thread Item* p = &items[i]`, also into helper functions. They refused it.
- WGSL output accepts `match` and enumerations whose variants carry data, which it refused. An enumeration such as `enum Shape { Circle(float), Empty }` becomes a structure of the variant's number and its data, also inside a generic structure such as `Result<T, E>`, and a `match` becomes `if` and `else`. SPIR-V and Slang output take the same path: they accept CrossGL's built-in `Option<T>` in a `match` and `Result::Ok(x)` in a generic function, and compare with a variant (`s == Shape::Empty`), which was invalid code. `T::zero()`, `T::one()`, `a.add(b)` and `a.mul(b)` on a type parameter are written as operators. `examples/advanced/GenericPatternMatching.cgl` translates to all three.
- Metal argument buffers translate when their resources are in nested structures, when a shader copies an element, binds a reference to it or passes it to a function, and when they hold arrays of buffer pointers. Structures behind a pointer in an argument buffer are read at their Metal offsets.
- Metal files that call a function another file defines translate to Metal with its declaration; other targets refuse the call with a typed diagnostic.
- Metal tile functions that read and write an imageblock, fragment functions with `[[imageblock_data]]` inputs and outputs, pixel data types such as `rgba8unorm<half4>` on structure members and `[[raster_order_group(n)]]` on colour inputs translate to CrossGL and back to Metal. Other targets refuse them with a typed diagnostic.
- The Metal reader translates `intersector`, `intersection_query`, `intersection_params` and `ray` to inline ray queries, and knows the instance descriptors of acceleration structures.
- Metal output writes inline ray queries (`RayQuery`, `rayQueryEXT`) as `intersection_query`, with their ray flags, candidate and committed hits and transforms.
- Metal output accepts an array of samplers or buffers without a length (`SamplerState s[]`, `StructuredBuffer<T> b[]`, `buffer Block { ... } b[]`) that a shader indexes with an unbounded value. The array becomes an argument buffer, as texture arrays already do.
- Metal unions translate to HLSL and GLSL inside device and constant buffers, with the bytes that Metal gives them and the members beside them. A member can be a `typedef`, a structure with vectors, packed vectors or arrays, or a named member of an unnamed structure type, and a union can be two bytes long, such as `union { half f; ushort u; }`. These were refused, or in HLSL and GLSL placed the members after a union at other offsets than Metal. A buffer that holds a union beside `half` or 16-bit members is refused in HLSL when its elements would lie at other offsets, as one without a union is.
- Mojo output binds buffers whose elements Mojo would lay out differently, instead of refusing them: HLSL `StructuredBuffer<float3>` and `{ float a; float3 b; }`, std430 `{ vec3 a; float b; }` and Metal `packed_float3` buffers. The kernel receives their 32-bit words and reads and writes each value at the offsets the source declares.
- Mojo kernels now import the functions of `std.bit`, `std.math`, `std.atomic` and MAX's `warp` and `sync` modules, the methods of `SIMD` values (`cast`, `lt`, `reduce_and`, `select` and others), `warp.WARP_SIZE`, generic helpers and helpers that take an `UnsafePointer`. Calls without a CrossGL form, such as `block.sum` or `gamma`, are refused with the reason.
- `narrow_buffer_layout="source"` (`--narrow-buffer-layout source`, or a project's `target_options`) makes OpenGL output read and write 8- and 16-bit storage-buffer values at the source program's byte offsets. The default still gives each one 32 bits.
- Native compute runs of Direct3D, OpenGL, Vulkan and WebGPU artifacts have a deadline of 120 seconds for each operation, set with `--native-runtime-timeout` or `timeout_seconds`. A blocked or crashed driver now fails its fixture with a report instead of stopping the caller; `IsolatedComputeRuntime` gives a driver of your own the same protection.
- Runtime packages now describe storage buffers whose records contain other records, or fixed-size arrays of them, for Metal, DirectX and OpenGL: `pack_storage_records` packs them from nested mappings, and dispatch checks payloads against the complete layout.
- OpenCL C output writes vectors of booleans as integer vectors, so `lessThan`, `any`, `all`, `not`, `isnan` of a vector and `mix` with a boolean selector translate, and calls OpenCL C's own `exp10`, `log10`, `cbrt`, `erf`, `tgamma`, `fmin`, `hypot`, `remainder` and other math functions.
- OpenCL C output takes the built-in inputs of compute entries, so HLSL, Slang and WGSL kernels translate to it, and writes the workgroup size of `numthreads` and `workgroup_size` entries as `reqd_work_group_size`. Rust kernels whose entry takes buffers are still refused.
- OpenCL C input imports `popcount`, `clz`, `ctz`, `hadd`, `rhadd` and `rotate` on every integer type, `mul24`, `mad24`, `maxmag`, `minmag`, `pown`, `rootn`, `logb` and `nan` as CrossGL helpers that compute the OpenCL C values with portable built-ins. The `convert_long` and `convert_ulong` conversions with `_sat` or a rounding mode, and the `_rtn`, `_rtp` and `_rtz` conversions to `float`, `double` and `half`, import the same way.
- OpenCL C input imports `vloadn`, `vstoren`, `vload_half`, `vstore_half` and their `vloada_`, `vstorea_` and rounding-mode forms for one to four components as accesses to the elements they name. A load or store through a pointer cast to another element type, or with side effects in its offset, is refused with `opencl-vector-memory-unsupported`.
- SPIR-V, WGSL and Slang output accept a local array of pointers, `device const float* rows[8]`, whose elements point into one buffer or variable. It becomes an array of indices. They refused it, or read the wrong element. In WGSL and Slang output, read an element through `*(rows[i] + j)` or a pointer variable: `rows[i][j]` in one expression does not compile there yet.
- Slang and SPIR-V output accept compute shaders with HLSL's `[WaveSize(...)]`. Slang output keeps the attribute for one size. For a range, and in SPIR-V, the shader returns at once when it runs with another wave size (#3154).
- Rust output takes HLSL and Metal buffers whose layout rust-gpu or Vulkan does not reproduce, such as `StructuredBuffer<float3>`, `{ float3 a; float4 b; }` and `packed_float3` members that cross a 16-byte boundary. They become slices of 32-bit words that the shader reads and writes at the declared offsets. Before, such programs were refused.
- Rust output binds the textures, images and samplers that CUDA, HIP and Metal kernels take as parameters, storage images without a format, as HLSL, Slang, Metal and OpenCL C declare them, and every resource of a Metal vertex or fragment function. It refused them.
- Rust output translates files with several kernels whose parameters use the same names or slots. It refused CUDA, HIP and OpenCL files, and gave a Metal kernel another kernel's slot when a buffer of the same name had another index.
- A CUDA or HIP kernel whose value parameter has the name of another kernel's is no longer refused in Slang and WGSL output.
- Rust input reads glam's quaternions and about 340 more of its vector, matrix and quaternion functions, such as `slerp`, `from_euler`, `from_scale_rotation_translation`, `rotate_towards` and `clamp_length`. They become CrossGL functions with glam 0.34's own operations. `signum` of a float is now 1.0 or -1.0 at zero, as in Rust, where the import gave 0.0.
- Rust output reads the GLSL shader clocks (`clockARB`, `clock2x32ARB`, `clockRealtimeEXT`, `clockRealtime2x32EXT`) with spirv-std's `read_clock_khr` and `read_clock_uvec2_khr`, and declares `gl_SampleMaskIn`, `gl_SampleMask` and `SV_Coverage` as `#[spirv(sample_mask)]` entry parameters of type `[u32; N]`, instead of refusing them.
- Rust output writes `workgroupExecutionBarrier`, `subgroupExecutionBarrier` and `memoryBarrierImage` as spirv-std `control_barrier` and `memory_barrier` calls, and an atomic whose operand reads the buffer it updates, `atomicAdd(data[0], data[1])`, binds the operand before borrowing the location, so rustc no longer rejects it (E0503).
- Rust output takes compute kernels whose host chooses the workgroup size, such as CUDA, HIP, Metal, Mojo and OpenCL C kernels. Such an entry is a macro that the host sizes with `crossgl_workgroup_size!`, and every compute, mesh and task entry can read `gl_WorkGroupSize`.
- Rust input writes the functions of rust-gpu's `spirv_std::arch` as CrossGL built-ins: subgroup reductions, scans, clusters, ballots, shuffles and broadcasts, atomics, `memory_barrier` and `control_barrier`, shader clocks, geometry streams, ray tracing and mesh calls, and `vector_extract_dynamic` (#5418, #5441). An atomic that orders other memory accesses, and a barrier no single CrossGL barrier expresses, are refused with the reason instead of being weakened.
- Rust output passes the plain values of a CUDA, HIP, OpenCL or CrossGL kernel in one uniform block, as the HLSL, Metal, SPIR-V, Slang and WGSL outputs do, and lays out constant blocks whose members have the types `f32`, `i32`, `u32` and `f64`. It refused both.
- Rust output reads structures with padding, `bool` members, arrays and matrices from constant blocks at their std140, std430 or HLSL offsets, and reads whole arrays of up to 64 elements. It refused them.
- Rust output keeps `precise` arithmetic of `float` and `double` scalars and vectors. Each operation is written as a SPIR-V instruction with the `NoContraction` decoration through rust-gpu's inline assembly. It used to refuse every `precise` function, and still refuses those with matrix, `half` or `%` arithmetic.
- Rust output computes `exp`, `log`, `pow`, `sin`, `cos`, `tan`, `round` and the inverse and hyperbolic functions of `double` values with the binary64 helpers.
- Rust output writes `packDouble2x32` and `unpackDouble2x32`, without 64-bit integers.
- Rust output writes vertex and fragment entry points that have several `out` parameters, such as two colors, or a color and `gl_FragDepth`, and `out` built-ins such as `gl_ClipDistance`. Rust input reads `instance_index` as `gl_InstanceIndex`, which counts from the base instance, an input `sample_mask` as `gl_SampleMaskIn`, and the `depth_greater`, `depth_less`, `depth_unchanged` and `stencil_ref_replacing_ext` modes.
- Slang output computes `exp`, `log`, `pow`, `sin`, `cos`, `tan` and the inverse and hyperbolic functions of `double` values, as GLSL, SPIR-V and HLSL output do, with the binary64 helpers. It refused them, because slangc has no 64-bit form of them.
- Slang output writes tessellation stages from GLSL and SPIR-V as hull and domain shaders with a patch-constant function, as HLSL output does. They were refused for their unsized per-vertex arrays and `gl_TessLevelOuter`.
- SPIR-V and Slang output write `dx::MaybeReorderThread(hint, bits)` as `OpReorderThreadWithHintEXT` and `ReorderThread`, and Slang input reads `ReorderThread` (#3097).
- SPIR-V output now sizes arrays and module-scope constants by a specialized `gl_WorkGroupSize` (`layout(local_size_x_id = 3)`): a component becomes an `OpSpecConstantOp CompositeExtract` of the `WorkgroupSize` composite, arithmetic on it becomes further `OpSpecConstantOp` instructions, and an array sized by such a value is an `OpTypeArray` with that length, as glslang writes it. It used to refuse both the array extent and the constant. MSL and HLSL keep refusing, since their array bounds must be compile-time constants (#4238).
- Metal's `simdgroup_matrix` types and functions translate to every target but OpenCL C, whose output still refuses Metal kernels. Targets without such a type get loops over the elements, shared between the lanes of the subgroup. `simdgroup_multiply` and `simdgroup_multiply_accumulate` accept factors and results of different element types.
- The Metal source option `binary32_trigonometric_accuracy_profile = "portable"` computes `sin`, `cos` and `sincos`, in the default and `fast` namespaces, with the portable implementation `metal::precise` already uses. Direct3D's own functions can be off by 0.0008, which is too much for the twiddle factors of an FFT. The importer also infers the result of a built-in function whose argument has a type named by `decltype` in a template.
- A texture or image array without a length (`Texture2D t[]`, `uniform sampler2D t[]`) that a shader indexes with an unbounded value now translates to GLSL. The array takes every texture unit the stage has left in OpenGL and stays unsized in Vulkan. In a program with ray queries or ray tracing, buffer arrays stay unsized too.
- The Vulkan conformance runner binds sampled and storage images, samplers, combined image samplers, uniform and storage texel buffers, sized and runtime descriptor arrays and descriptors in any set, so SPIR-V probes that read textures now execute on lavapipe instead of being left without a verdict. A SPIR-V workgroup size given by a `WorkgroupSize` specialization constant or `LocalSizeId` is read at its default. GLSL probes that use Vulkan-only GLSL (textures and samplers declared apart, unsized opaque arrays, `local_size_x_id`) are passed to the OpenGL driver, which rejects them, and then run as SPIR-V on Vulkan.
- WebGL output accepts the bit, packing and exponent functions that GLSL ES 3.00 lacks, such as `bitCount`, `findMSB`, `bitfieldExtract`, `packUnorm4x8`, `umulExtended`, `frexp` and `ldexp`, which it refused. Each becomes a helper function that gives the same result.
- WebGL output accepts `half`, `min16float` and `float16_t` values, which it refused. GLSL ES 3.00 has no `findMSB`, so the helper that rounds to 16 bits finds the leading bit itself.
- WGSL compute artifacts run on a WebGPU device in runtime test manifests, with `WebGPURuntimeParityAdapter` and `WebGPUComputeRuntime`. They use the optional `wgpu` package: `pip install "crosstl[webgpu-runtime]"`.
- WGSL output divides a matrix by a matrix, and takes operands with side effects, such as function calls, and integer scalars in matrix arithmetic, `matrixCompMult` and `outerProduct`. Each operand is evaluated once.
- WGSL input keeps the `@align` and `@size` of structure members in every target, and a uniform buffer whose WGSL layout is not std140, such as one with a `mat2x2<f32>`, is read at the right offsets.
- Import WGSL results from `frexp`, `modf`, and `atomicCompareExchangeWeak`, including direct member access and locally bound results (#5324).
- WGSL input reads modules with several entry points of one stage. A workgroup size named by an override keeps the override's default (the size had been 1 unless the pipeline set it), and one override may size several dimensions. WGSL output reads a built-in by the name of the entry parameter that already carries it.
- WGSL input accepts functions that take a pointer to storage or workgroup memory, including atomics and runtime-sized arrays. Each call works on the memory itself, where a copy was passed before. `quantizeToF16` reaches every target.
- WGSL input reads storage buffers that hold a structure, a sized array, a scalar, a vector or an atomic. Only runtime-sized arrays were accepted, so a buffer such as `struct Particles { particles: array<Particle> }` was refused.
- HLSL and SPIR-V output now lower `atomicMax` and `atomicMin` on a `uint64_t` storage buffer, which both generators used to refuse. HLSL writes `InterlockedMax` and `InterlockedMin` on the `RWStructuredBuffer<uint64_t>` element (shader model 6.6), with the original value in the out argument, and the byte-address form for a GLSL buffer block member. SPIR-V writes `OpAtomicUMax` and `OpAtomicUMin` on the 64-bit integer and declares the `Int64Atomics` capability. GLSL and Metal already lowered the same calls; the other 64-bit atomic operations and signed 64-bit targets stay refused on these two targets (#3030).
- Elements of buffers that are stored as 32-bit words, such as `particles[i].velocity` of an HLSL structured buffer in GLSL, SPIR-V, WGSL, CUDA, HIP, Mojo or Rust output, can be passed to `out` and `inout` parameters. They were refused. WGSL output accepts `modf` and `frexp` of a value from a bit cast.

### Improved

- GLSL ES and WebGL output declares one-dimensional textures and images as two-dimensional ones of height one, which the host binds, and reads their only row. It refused them, since neither language has one-dimensional types.
- GLSL output supports `isfinite` of 64-bit floats, and array sizes that multiply or add a named constant and an unsigned literal, such as `N * 2u`.
- HLSL output keeps typed structured buffers for Metal and std430 elements that HLSL would lay out differently, such as `struct { float a; float3 b; }` or a buffer of `float3`. The element type declares the padding, where it used to be `uint` words with a bit cast per access. Elements with `half`, 16-bit and 64-bit members, `row_major` matrices and unions translate now; they were refused.
- Compound assignments to `half` members of structured buffers translate in HLSL output when the index is a conversion, such as `items[uint(i)].x *= 2.0h`.
- The host interface of a project package describes such elements, and other HLSL structured-buffer elements with vectors, matrices, nested structures, doubles or 16-bit members, with the offset of every member.
- Arrays of `StructuredBuffer<vec3>` and similar CrossGL buffers have the std430 stride in HLSL output, like single buffers.
- `crosstl.translate` writes 64-bit subscripts and pointer offsets in OpenGL output instead of refusing the program when it cannot prove their range; `index_ranges="proved"` refuses them as before. Projects still ask for a proof or an assertion unless `target_options` sets `index_ranges = "assumed"`.
- GLSL, HLSL and Metal output write Slang pointers into buffers, workgroup memory and local variables as indices, also when a helper function takes them. GLSL refused them, and all three refused the helper functions.

### Fixed

- `n * 2654435761` with a `uint n` wraps at 32 bits when it comes from HLSL or Mojo, as it does there. It was computed with 64 bits, which gave another result, and WGSL output refused it from Mojo.
- Loops over the elements of an array (`for e in a`, Metal's `for (float e : a)`) now work in SPIR-V, WGSL, Slang, CUDA, HIP, OpenCL C, Rust and Mojo output, which compared a counter with the array or refused the loop. WGSL and OpenCL C output also accepts `for i in n` and `for i in a..b`.
- Metal's `atomic_load_explicit` and `atomic_store_explicit` translate to Slang, CUDA and HIP, which refused them. An atomic load from a read-only buffer, `const device atomic_int*`, is a plain read in GLSL, HLSL, Slang and WGSL output. Slang output also takes the signed value of an atomic on unsigned memory.
- The CUDA, HIP, OpenCL C and Metal importers name the element an atomic changes when the source passes a pointer (`atomicAdd(hist + bin, 1)`, `atomic_inc(counter)`), and Metal atomics on a structure in a buffer change the buffer and not a copy of the structure.
- WGSL, Mojo, Rust and SPIR-V output writes the conversions between `bool` and numbers that HLSL, Slang, Metal, CUDA, HIP and OpenCL leave implicit, such as `if (flags & 4)`, `count + (x > 1)` and `bool set = flags & 4`. HLSL output no longer reduces the sum of two `bool` values to 0 or 1, and GLSL and Slang output convert a `bool` array index to `int`.
- An initializer list may leave out its inner braces, as in `P p = {1.0, 2.0, 3.0}` for `struct P { float a; float2 b; }`. HLSL, GLSL and WGSL output refused such a list, and SPIR-V output gave `b` the value `(2.0, 2.0)`. Rust and Mojo output write structure lists as constructor calls, so they compile. In Metal, CUDA and HIP sources a list with fewer values than the type has members sets the others to zero in every output, `float3{x}` included.
- GLSL, HLSL, Rust, Slang, SPIR-V and WGSL output write C's pointer notation on buffers and arrays (`*(out + i)`, `params->count`, `(data + n)[i]`) as indexing. SPIR-V refused it, and the other outputs did not compile.
- Rust and Mojo output bind every std430 storage block of a GLSL or SPIR-V source whose members are all sized, or that is one runtime array, as a buffer of its elements. Before, Rust refused most of them, and Mojo wrote them as local variables of the kernel, so nothing the shader stored reached the buffer (#5422, #5423). Mojo output also refuses a std140 block and a std430 buffer whose members Mojo would place at other bytes, such as `{ vec3 a; float b; }`.
- CUDA, HIP and OpenCL C functions that write an array parameter (`float v[3]`, `float v[]`, `float m[2][3]`) now write the caller's array. The parameter was imported by value, so every target lost the writes, and `float v[]` gave GLSL output that does not compile.
- CUDA, HIP and OpenCL C output write an unsuffixed floating literal as a `double` constant where a `double` is required, instead of as the nearest `float`: `double d = 0.1;` no longer becomes `0.1f`.
- Rust and Mojo output accept the comma operator in statements: `a = 1, b = 2;`, `x = (i++, i * 2);`, `int x = (i++, i * 2);` and `return (i++, i * 2);` are written as separate statements instead of being refused.
- The result of a depth comparison is repeated where a vector is expected, as in `shadowMap.SampleCmp(s, uv, depth).xxx` or `return shadow.sample_compare(s, uv, ref);` from a `float4` function. Metal, WGSL, GLSL, GLSL ES and Rust output wrote a scalar there, which their compilers reject. SPIR-V output accepts a scalar stored in several components, `colour.xyz = 1.0`.
- `++` and `--` of a matrix, a matrix column, a float vector or a swizzle now translate to HLSL, SPIR-V, Slang and WGSL that the target's compiler accepts. A WGSL vertex shader can write one column or element of a matrix output (`frame[0] = tangent;`), and HLSL that writes part of a matrix column (`m[3].xyz = p;`) also compiles to SPIR-V with DXC.
- `x *= 1.5f` and `x /= u` on an `int` compute in the common type of both operands in SPIR-V, WGSL, Slang, Rust and Mojo output, as in Metal, HLSL, CUDA, HIP and OpenCL C. The right operand was converted to `int` first, so -7 stayed -7 instead of becoming -10. Values written to 8-bit integers in buffers, arrays and vector components wrap in HLSL, SPIR-V and WGSL output.
- Compute entries may group their built-in inputs in a structure (HLSL and Slang `CSMain(CSInput input)`, WGSL `main(input: ComputeInput)`) or declare them with a signed or shorter type for every target. GLSL, Metal, CUDA, HIP and Mojo output read an undeclared or unset `input`; the other targets refused such an entry.
- An array size may use a function's own constants (`const int K = N * 2 + 1; float a[K];`, `let k = 3; float b[k * 2];`) on every target, and an integer constant initialized with `min`, `max`, `clamp` or `abs` can size an array in Slang, CUDA, HIP, Rust and Mojo output. SPIR-V output accepts a size written as an expression of constants, and Mojo output a constant array sized by a constant.
- WGSL and Slang output read a constant block at the offsets of the layout it declares. The float after a `float3` in a Metal `constant` struct sits at byte 16, but both targets read byte 12, and Slang ignored `scalar` and `std430` layouts too. Slang now accepts every HLSL-packed `cbuffer`, WGSL accepts `ConstantBuffer<T>`, and two kernels may give different constant structs the same parameter name.
- CrossGL reads a braced constructor of one value, `S{x}` and `Box<int>{3}`. `S{x, y}` gives the members their values in order when `x` or `y` names no member of `S`, where it used to be refused as an unknown field.
- CUDA and HIP output place the members of a storage buffer marked `@buffer_layout(metal)` or `@buffer_layout(hlsl_structured)` at the offsets of that layout. A Metal `{ float3 a; float b; }` or an HLSL `{ float3 a; float4 b; }` buffer was declared unchanged and read at other bytes than the host wrote; it is now read and written as 32-bit words. A misplaced element the words cannot carry is refused.
- CUDA and HIP output computes `sign` of a `half` and `abs` and `sign` of an `f16vec3` or `f16vec4` in `float` and narrows the result with `__float2half`. CrossTL used to call `abs` on each `__half` component and compare it with a literal, which nvcc rejects as ambiguous.
- CUDA and HIP output computes `abs`, `sign`, `fract`, `min`, `max`, `clamp`, `step`, `atan(y, x)`, `smoothstep` and `mix` with a scalar weight on a native `half2` (`f16vec2`, `vec2<f16>`) lane by lane in `float`, through generated helpers that read the lanes with `__low2float` and `__high2float`, and writes `fma` of three `half2` values as `__hfma2`. CrossTL used to pass the whole vector to the `float` functions, which nvcc rejects, and to compare it in one `?:`, which HIP evaluates as a single `bool` for both lanes (#5297).
- CUDA and HIP output now defines `determinant`, `outerProduct` and `matrixCompMult`, and the matrix operators with a scalar (`m + 1.0`, `1.0 / m`), the componentwise `m / n`, and `==` and `!=`. These were called or used without a definition, so the output did not compile. A program now carries only the matrix types and functions that it uses, instead of about 3,500 lines of helpers.
- CUDA and HIP output evaluate the argument of a scalar `sign()` once. A call or an increment inside it, as in `sign(next(x))` or `sign(i++)`, used to run twice when the value was not positive.
- CUDA output writes `~` on integer vectors and `-` on unsigned vectors as componentwise helpers; CUDA's vector types have neither operator, so the output did not compile.
- CUDA and HIP kernels that keep their warp shuffles and votes in device functions (a `warp_reduce_sum`, a block-wide softmax or layer norm) now translate to Metal, HLSL, GLSL, SPIR-V and Slang: each call a compute entry makes to such a function is expanded into the entry before the warp emulation runs, with by-value parameters copied, generic parameters bound from the call's type arguments or its arguments, and `inout`/`out` arguments copied back. A warp intrinsic in a function no translated entry calls is still refused, and so are the forms the expansion cannot express (an early return, recursion, a call in a conditionally evaluated operand, a pointer argument that is not a plain name). A translation that selects one kernel ignores the helpers only the file's other kernels call.
- An empty brace list for a CrossGL enumeration whose variants carry data, `Shape s = {};`, is refused on every target. Most targets took the first variant, and HLSL and Rust output did not compile (#3819).
- Slang and WGSL output read depth textures with `texelFetch`. Slang refused it, and WGSL used the single value as a vector. Slang output also declares functions that return nested arrays, and counts the levels of a texture that is bound apart from its sampler.
- WGSL output samples, fetches and gathers depth textures without a comparison, and Slang output accepts one that is used both with and without a comparison sampler.
- WGSL output declares a storage image that the shader never uses with `write` access. It had none, which WGSL rejects.
- Slang output writes `modf` and `frexp` whose second result has another type than Slang's own.
- Metal arguments such as `device uint& count` and `const device float3& origin` bind element 0 of a buffer on every target. HLSL, GLSL and Slang output refused several of them, and references to structures kept the target's layout instead of Metal's.
- SPIR-V and Slang output take clip and cull distances as entry point parameters, also as vectors and as several semantic indices. SPIR-V refused them, and Slang wrote vectors that slangc rejects, in structures too.
- An `inout` parameter with `SV_Coverage` becomes the sample mask input and output in SPIR-V and Slang output.
- `crosstl.translate(path, target, entry_point="name")` and project entry points now work for WGSL, Slang, CUDA, HIP, OpenCL C, Rust and Mojo, and SPIR-V output leaves out the functions the entry does not run, as the other targets do. A function that only a global variable's initial value calls is kept (#1781).
- Metal input: large kernel libraries translate faster, with the same output. Passes that walked the whole source, or typed every variable of it, once per template, struct or call now look up only what they need. MLX's `binary.metal` and `scan.metal`, which ran past the corpus time limit, now translate.
- A gather with four offsets reads the same texels after a translation between HLSL or Slang and the other languages: GLSL reads the first texel of the footprint at each offset, HLSL and Slang a different one at each. WGSL output writes these gathers, which it refused, and every target writes the comparing ones of shadow textures.
- WGSL and SPIR-V output substitute the type argument in `vecN<T>` members of generic structures, and Slang output declares a generic enum instance that only a specialized function returns.
- GLSL ES output accepts images whose source leaves the format to the bound view, such as HLSL and Slang `RWTexture2D<float4>` and Metal textures: they take the 32-bit format of their texel type, as in WGSL output. They were refused. A format GLSL ES lacks, such as `rg32f`, gets a typed refusal instead of a declaration that does not compile.
- A module-scope variable whose initial value calls a function (`static float g = init(1);`) now compiles in HLSL, GLSL, WGSL and SPIR-V output, which wrote the call before the function or refused it. Each entry point sets such variables first; WGSL and SPIR-V output does the same for an initial value that reads another variable.
- GLSL output accepts functions that take a buffer block: each block they are called with gets a copy that names it. The output declared a parameter of the block, which GLSL compilers reject.
- GLSL output declares a uniform vector, matrix, scalar or array that has a binding, such as WGSL's `@group(1) @binding(3) var<uniform> tint: vec4f`, as a uniform block with that binding, which it lost before.
- GLSL input keeps buffer references (`GL_EXT_buffer_reference`) as references: GLSL output declares them for Vulkan again, and every other target refuses them. They were read as structures, so the output read the bytes of the block where the application stores its address.
- GLSL ES output accepts images of any format that a shader both reads and writes: such an image is declared `writeonly` and `readonly` on the same image unit. It also leaves out function copies with image parameters, which GLSL ES compilers reject.
- WebGL and GLSL ES output accept a shader that declares textures, images or storage buffers the target lacks and does not use them, as shader files that share one resource list do. They are left out of the output.
- GLSL output converts the integer operand of `fmin(1, x)` and `fmax(0, x)` to floating point instead of refusing the call.
- GLSL output rounds half matrices (`half2x2`, `min16float3x3`) and the half results of `dot`, `length`, `distance`, `mix`, `normalize`, `reflect` and `determinant` to 16-bit values, as it does for half vectors and operators. They kept 32-bit precision.
- A parameter or local of a GLSL function named after a stage input, a vertex output or a member of an unnamed buffer block keeps its own value. The translation read the input, output or buffer instead, without an error.
- GLSL sources that rely on implicit conversions in built-in calls, such as `sqrt(n)`, `pow(2, x)` and `max(n, 0.5)` with an `int` n, and on `int(gl_GlobalInvocationID)` translate to SPIR-V, Rust, CUDA, HIP, Mojo and OpenCL C.
- GLSL and GLSL ES output declare a uniform block for a structure or fixed-size array that a CUDA, HIP or Mojo kernel takes by value. The body read an undeclared name.
- A vertex output parameter with `gl_Layer` or `gl_ViewportIndex`, as in `out int slice @gl_Layer`, now gives GLSL that compiles. The output declared `flat out int gl_Layer;`, which GLSL does not allow. A vertex output parameter with a built-in that GLSL lacks, such as `gl_PrimitiveShadingRateEXT`, is now refused, as a structure member already was. It became an ordinary output.
- GLSL output of a Metal kernel that sizes a threadgroup array by its SIMD-groups, such as `threadgroup float partial[32]` indexed by `simdgroup_index_in_threadgroup`, now requires 32-lane subgroups instead of writing out of bounds on devices with another width.
- GLSL output declares the members of a structure that a vertex or fragment entry point writes through an `out` parameter as outputs, where it declared them as inputs. An output structure that the entry point passes to a function, copies, or fills from a function's result is now kept as a variable and copied to the outputs, where the shader named an undeclared variable or was refused.
- GLSL output accepts `gl_in[i].gl_Position` and the elements of built-in arrays such as `gl_TessLevelOuter` as arguments of an overloaded function, which it refused because it did not know their types. A redeclared `gl_PerVertex` block keeps its `gl_in` or `gl_out` name, which was renamed and made the shader invalid.
- GLSL output computes a module variable that starts from a constant buffer member, a constructor or a function call at the start of the entry point. It was refused, or its declaration named a block that was not declared yet. WGSL output does the same for constant buffer members.
- GLSL output takes sample mask parameters through `gl_SampleMaskIn[0]` and `gl_SampleMask[0]`. An HLSL `out` or `inout uint : SV_Coverage` was written to the whole array, which does not compile, and rust-gpu's `[u32; 1]` masks were refused. A return value that changes an `inout` mask is now evaluated before the mask is written, in SPIR-V and Slang output too.
- GLSL and GLSL ES output accept a compare-and-exchange on a workgroup variable that is not an array element, such as Metal `threadgroup atomic_int cell` or WGSL `var<workgroup> cell: atomic<i32>`, on a structure member and on a `threadgroup` reference, and the assignment of a whole workgroup array, which refused small WGSL workgroup arrays.
- GLSL output converts an unsigned literal stored in an `int`, as in `int k[2] = {1, 2u};`. It wrote the literal unchanged, which GLSL rejects.
- Slang output writes half-precision matrices and `outerProduct`, `matrixCompMult`, `inverse` and scaled identities of them, and SPIR-V, WGSL and GLSL output round `outerProduct` and `matrixCompMult` of half operands.
- SPIR-V and WGSL output write `unpackHalf2x16(packHalf2x16(v))`, which is also what WGSL's `quantizeToF16` becomes on input, as one conversion (`OpQuantizeToF16`, `quantizeToF16`). Mesa's drivers removed the pair of calls, and with it the rounding.
- GLSL output accepts a compound assignment to a `half` or other narrow element whose index is read from a buffer, such as `out[start[i]] += x`, which it refused.
- SPIR-V and WGSL output translates half-precision arithmetic on values read through a pointer, such as `block->scale / 16.h` and `half4x4(*matrix)`, which was refused as an operand of unknown type (#5489). WGSL output puts parentheses around a dereferenced pointer before an index or a member.
- HIP input imports the fast single-precision intrinsics `__sinf`, `__cosf`, `__tanf`, `__logf`, `__log2f`, `__powf`, `__exp10f`, `__fsqrt_rn` and `__frsqrt_rn` as the CrossGL functions CUDA input writes for them. HIP input kept them as calls, which Metal, HLSL, Slang and WGSL output wrote unchanged and OpenGL output refused (#5372).
- HLSL input fills every element of an array or struct from a scalar cast to it, such as `(float[3])x` or `(S)x`, and converts a vector or array element by element. Every target gave the scalar to the first element and zero to the others.
- HLSL methods called through a `typedef` or `using` name of their structure, or on the result of another method of a buffer element, are translated.
- HLSL output passes one element of a buffer array, such as `helper(rws[1])`, as that buffer. It passed the whole array with the index as an element offset, which DXC rejected.
- HLSL output writes `++` and `--` of a GLSL buffer block element, such as `counter++` or `values[i]--`, as a load, an addition and a `Store`. It used to increment the `Load` call, which DXC rejected ("expression is not assignable"). An increment whose value is used, or whose operand has a side effect, is refused.
- HLSL output keeps overloads apart that take buffers of `bfloat16_t`, `float16` and `uint16_t`, which it stores as the same type. It refused them.
- HLSL input: the offset of `EvaluateAttributeSnapped` counts sixteenths of a pixel in every target, a `tbuffer` with a register translates to GLSL, and `WaveMultiPrefixCountBits` translates to SPIR-V. HLSL output accepts wave votes used as numbers and scalar wave results stored in vectors.
- HLSL compute, mesh and amplification shaders now read the right threads in their quad operations and derivatives: the thread group size picks 2x2 or linear quads, as in Shader Model 6.6, and the translation declares them. GLSL output accepts derivatives in a compute stage that declares its quads, and constant `[numthreads]` expressions are written as numbers.
- HLSL output accepts a tessellation control stage that writes its point through a copy of `gl_InvocationID`, such as `uint id = uint(gl_InvocationID)`.
- HLSL output accepts resources that share a register when no entry point uses both, such as the constant buffers at index 0 of two Metal kernels, or of a vertex and a pixel shader. It refused them as conflicting bindings. Each entry point copies only the block it reads. Ray tracing entry points compile as one library, so their registers must still differ.
- Vector constructors in HLSL output count the components of an input read with `EvaluateAttributeAtSample` and the related functions.
- A `groupshared` array declared in a function whose size is a specialization constant names the constant in HLSL output instead of its default, so a variant that changes the constant changes the array.
- HLSL output now fills half-precision matrices by column, as it does `float` ones. `half2x2(a, b)` in a Metal source gave the transposed matrix, `half3x3(s)` set every element to `s` instead of the diagonal, and arithmetic on an element of such a matrix was refused.
- HLSL output of a Metal loop whose counter has the name of a pointer parameter, such as `for (short k = 0; k < 4; ++k)` beside `device float* k`, steps the counter. It moved the pointer instead, so the loop never ended.
- HLSL input: `using namespace` works inside a function, matrices with one row or one column keep their two subscripts, and an `out` or `inout` argument of another type than the parameter is converted in both directions.
- HLSL output keeps the element order of `int2x2`, `uint3x2` and `bool2x2` constructors, which it transposed. HLSL input converts an integer matrix that is stored in a `float2x2`, and reads comparisons in a boolean matrix initializer.
- HLSL input: arguments that HLSL converts implicitly in an intrinsic call, as in `lerp(1, x, 0.25)` or `dot(v, 1)`, are converted in the output. `asfloat(asint(x))` no longer loses its conversion, `sign(x) / 2` stays an integer division, `firstbithigh` and `countbits` keep their unsigned result, and `(float)v` takes the first component. `select` takes a scalar value beside a vector condition, and `and` and `or` have a boolean result type. A sum of `log10`, `ldexp`, `fmod`, `step`, `smoothstep`, `distance` or `f16tof32` and an unsigned integer is no longer cut to an integer in HLSL output.
- An HLSL structure's method that assigns a vector to an element of an array member keeps every component, instead of only the first one.
- HLSL output gives an operation on a floating and an integer operand a floating type whatever way the source spells the type. `x / 4 + u` with a CUDA `float x` and `unsigned int u` passed the whole sum to the unsigned-to-float helper, which truncated it.
- HLSL compute and work-graph node output preserves source-owned locals, parameters, loop bindings and globals that share a compute built-in name such as `threads_per_grid`, including nested declarations that shadow an outer built-in read. It used to rewrite them to the synthesized built-in expression and emit an unnecessary `CrossGLDispatchInfo` buffer (#2019).
- HLSL input reads `(a) + b`, `(a) - b`, `(v[1]) + (v[0])` and `(a)++` as the operations they are when `a` is a variable. It took them for a cast of `+b` to a type `a`.
- A uniform with a binding, such as WGSL's `@group(1) @binding(3) var<uniform> params: Params;`, becomes a constant buffer with that register in HLSL output, laid out by std140. It was a plain global, which lost the register and packed the structure by HLSL's rules.
- A module variable that a function writes is `static` in HLSL output. DXC rejected the write to it as a constant.
- HLSL input: `::name` reaches the file-scope declaration when a local variable, a parameter or a structure member has the same name. An enumerator that is computed from others gets its value, and so does an array size computed from constants. Integer constants divide towards zero.
- `atomicCompareExchangeWeak`, which Metal's `atomic_compare_exchange_weak_explicit` and WGSL's `atomicCompareExchangeWeak` become, translates to HLSL for group-shared scalars and members of group-shared structures. It was refused for anything but an element of an array or a buffer.
- HLSL and Slang output now store the row-major matrix members of an imported SPIR-V storage block transposed, so `m[0][1]` of a `RowMajor` `mat2` lands at byte 8 (row 1, column 0) as the block's `MatrixStride` says. The pass that transposes row-major buffer members ran before the SPIR-V importer's `RWStructuredBuffer<Block>` declarations became buffer blocks, so it skipped them and wrote every such matrix column by column.
- HLSL input: a derived struct keeps the fields and member functions of its base, which were dropped. Overloaded member functions run the overload that the call selects, `static const` members and member operators such as `operator*` translate, and a derived value converts to its base struct.
- HLSL input: the size of an array parameter that a function template binds (`T total(T a[N])`) is written out and can be deduced from the argument. Default arguments of function templates and of functions in namespaces translate.
- HLSL output refuses a `float`, `bool` or vector value in the 64-bit atomics of a byte-address buffer, such as `InterlockedAdd64`, a wrong argument count and a read-only buffer, as it does for the 32-bit ones. DXC converts such a value without a warning.
- Metal function constants reach CUDA and HIP output as `__constant__` variables and Mojo output as kernel arguments, and the constants computed from one, also in Rust output, are computed where they are read. Program-scope `constant` values of Metal are Mojo constants instead of being refused.
- A `let` or `auto` local takes the type of its scalar or vector initializer before the translation passes run. WGSL and Metal output no longer drop `all` and `any` of a test on such a vector, WGSL and OpenGL accept `let d = a < b` on vectors, and SPIR-V output accepts a value read from a structured buffer that way as a matrix divisor. The result types of `reflect`, `refract`, `faceforward`, `cross`, `determinant`, the derivatives, GLSL's vector comparisons and the packing functions are known too, so WGSL accepts `let r = reflect(-l, n)`.
- Slang output infers 64-bit types: `let a = uint64_t(1) << 40u;` was written as `uint a`, which lost the value.
- SPIR-V output accepts buffers of vectors with 8- or 16-bit elements, such as OpenCL C's `global uchar4*`.
- SPIR-V, Rust, Mojo and WGSL output computes `dot` of integer vectors as the sum of the integer products. SPIR-V and Rust refused it, Mojo called a `Float32` function, and WGSL computed it in `f32`, which rounds results above 2^24.
- CUDA, HIP, Metal, OpenCL C, Slang, Rust, Mojo and HLSL programs may declare a type under any CrossGL keyword their own compiler accepts as a name, such as `struct hull` or `struct sampler2D`. Most of the 200 or so keywords made the import fail; the type is now renamed (`hull_`).
- A generic CrossGL call whose first arguments name its type arguments, `sel(Foo, f)`, calls the overload that takes the other arguments, as `sel<Foo>(f)` does. With several overloads the type reached every target as a value (#3549, #4430).
- Array sizes that name 8- and 16-bit constants, such as Metal's `constexpr short N = W / 2; float a[N];`, are evaluated for every target.
- A local reference such as Metal's `thread float& r = values[i];` or CUDA's and HIP's `float& r = data[i];` names the object it is bound to in the output of every target. SPIR-V, WGSL, HLSL, GLSL, Slang, CUDA and HIP output copied the object or declared a constant reference, so writes through it were lost. A reference that names no single object is refused.
- A `match` can stand anywhere in an expression on every target. HLSL, GLSL, Metal and SPIR-V output refused `s = 1.0 + (match k { ... })`, and CUDA and HIP output wrote `None` for it. A `break` in an arm now leaves the loop around the match, not the generated `switch`, and OpenCL C output accepts `match` and enumerations whose variants carry data.
- HLSL and Slang statements that write part of a matrix row (`world[3].xyz = p`) or several matrix elements (`m._m00_m11 = v`) are translated instead of refused. A write to a matrix row stores only the components of that row, so invocations that write other rows of the same matrix in a buffer or in groupshared memory no longer overwrite each other.
- An integer scalar combined with a matrix, as in `m * 2` or `m += i`, is converted to `float` in GLSL ES, WebGL, WGSL and Rust output, which wrote it unconverted.
- A matrix ``select`` whose value argument is a call to a user function with no side effects now lowers to a conditional on Metal, WGSL, Slang and GLSL instead of refusing; only a value argument that can write or discard still refuses. A matrix constructor in a value argument lowers on Metal too (#4525).
- Slang, WGSL and Rust output translate functions that take pointers to buffers, workgroup memory, local arrays or parts of them, including pointer arithmetic and local pointer variables. A pointer that can point into more than one memory object is still refused.
- Metal argument buffers translate to GLSL, HLSL, SPIR-V and the other targets that cannot keep a resource in a buffer. Each texture or sampler member of an argument-buffer struct becomes its own declaration (an unsized array, indexed through `NonUniformResourceIndex`, for an array of argument buffers), each buffer pointer member its own structured buffer, and the data members stay in the buffer. Writes of resource members, nested structs of resources, arrays of pointers and whole-value uses are refused with a typed `argument-buffer-unsupported` diagnostic. Metal, CUDA, HIP and Mojo output are unchanged.
- Metal input: C-style declarations translate: a typedef that declares several names (`typedef struct { ... } Ray, *RayPtr;`), the tag of a typedef structure or enumeration used as a type, a second name of an enumeration, and a name for an array type (`typedef float Weights[4];`), whose extents were dropped; a pointer to such a name is refused. `if` and `switch` headers may declare a variable or start with an init-statement (`if (int q = f(); q > 1)`).
- Calls of Metal function templates now find the type of every ordinary argument: members and elements (`p->count`, `lights[i].color.x`), operators, casts, library calls such as `max(a, b)`, and names declared by a `for`, by `int a = 3;` or later in `uint a, b;`. Programs with such calls used to be refused, and `f(static_cast<int>(i) * x)` called the `int` version of `f`.
- Metal input resolves the colour index of a framebuffer fetch input from an enumerator whose value names another enumerator, such as `Albedo = First`.
- A write to one component of a vector in device or threadgroup memory from Metal, such as `p[i / 4][i % 4] = x`, writes only that component in the output of every target. The whole vector was read and written back, so threads that write other components of it at the same time lost their values. Such programs also translate to WGSL, Slang, CUDA, HIP and Rust now.
- Metal kernels with templates translate to HLSL and GLSL when a short-named constant of the file sizes a threadgroup array.
- Metal import keeps MSL's member offsets for a `constant` struct reference wherever another target's constant-buffer rules would move a member, such as a `float` after a `float3`. HLSL, GLSL and SPIR-V output of `translate` used to read those members at other bytes than the host wrote. If you repacked such a struct for the translated shader, bind the Metal struct unchanged again. `translate-project` keeps the target's own layout, which its runtime manifest reports to the host (#5447).
- Metal source translated through `translate` or `translate_artifacts` now receives the `cooperative_tensor_layout` source option. The option was dropped on the way into the Metal preprocessor, so a kernel that indexes cooperative tensors by a fixed lane layout refused with the layout diagnostic even when the caller had named the layout it assumes.
- Metal files can instantiate any number of kernels with `template [[host_name("name")]]`. More than 512 used to be refused. `max_template_specializations` now limits only the helper templates that the kernels reach, and its default grows with the number of kernels (#5493).
- In Metal input, a function template given as a template argument may leave out arguments that the expected function type determines, also where the function that takes it is overloaded. llama.cpp's `mul_mv.metal` was refused for this.
- Fixed wrong results from Metal input: a call of a function template in a namespace now runs the explicit specialization for its arguments (`template <> float2 conj(float2 a)`) instead of the general version. Specializations also find their primary template when it is overloaded, when their template arguments are omitted, and when only their result types differ.
- Metal import types more constrained-call arguments that are calls themselves: a constrained call nested in another one's argument, such as `max` in `min(4.0f, max(0.0f, x[i]))`, is bound before the enclosing call. A call to a Metal library function the source does not declare, such as `fabs(x)` or `popcount(u)`, has the type of its arguments when they all have one type.
- Metal import infers the argument types of more template calls: a field read through a concrete struct-template receiver (`constant Params<uint>& p; p.size`) takes the field type with the template argument substituted, and a parameter deduced as both `uint` and `uint32_t` is one binding. Integer literals take their C++ type from their suffix and value (`1L` is `long`, `0x80000000` is `uint`), and a C-style scalar cast such as `(int)n` has the cast type.
- Metal input: the template shapes of large sorting and matrix kernel libraries translate. An `enable_if` condition that compares integer arguments is decided; a member type of an explicit specialization, an alias named in explicit template arguments and a conversion through a local alias resolve; the later names of a declaration and a local variable that hides an earlier function's buffer have their own type; a nested struct may depend on its class template's parameters; a template-id that writes out its default argument names the same struct as the short one; an unused helper with a dependent member call no longer refuses a program that has an entry point; and `template[[host_name("...")]]` without a space keeps its kernel name. Metal output spells `true` and `false` in array extents in lower case.
- Four gaps in translating Metal kernels are closed: template helpers declared after the member function that calls them are kept with the structures they call, a constructor's unqualified static constants are typed, HLSL output resolves a typedef element type in a pointer reinterpretation, and OpenGL output ignores calls in a loop it has proven never to run when it checks that storage is only read. Host reflection keeps the device layout of `volatile` and `coherent` Metal buffers.
- Metal input: a call of a constrained template beside an ordinary function that takes the exact argument types selects the ordinary function instead of being refused; a function object that only a late-instantiated template calls is lowered instead of printed as `{}(x)` or refused; an unused template's unselected `if constexpr` and a `static_assert` that depends on a template parameter through a member constant no longer refuse the program; and `f<uint>()` calls the explicit specialization `f<uint32_t>`, whichever spelling comes first, in CrossGL text too.
- The Metal reader applies the default initializers of structure members wherever a structure is constructed.
- Metal output writes `bitCount` and `bitfieldReverse` of a 16-bit value the shared passes have no type for, such as a `ushort` buffer element, as `popcount` and `reverse_bits` instead of refusing the call.
- Metal input accepts packed vectors as direct arguments of library functions such as `length`, `dot` and `normalize`.
- The Metal reader applies structure packing and the `simd::` type names in units that declare templates.
- Metal output keeps a pointer cast to a structure, a union or a matrix, as in `(device const Block*)(bytes + offset)`, when it can compute the structure's layout. It used to refuse the program (#5474). A `uchar`, `char`, `ushort` or `short` array or scalar whose address a cast or a pointer uses keeps that type. Metal output declared it as `uint` or `int`, so reads through the pointer gave wrong values.
- Metal input: programs that use a `rasterization_rate_map_decoder` or an indirect `render_command` beside templates translate to Metal, `primitive_type::triangle` and its siblings keep their names, and atomic operations through `device atomic_uint* const` are no longer refused as writes to a read-only buffer. Methods with a `simd::float3` or `vector_float3` parameter are found by overload resolution, and `MTLIndirectCommandBufferExecutionRange` is declared.
- Metal programs that name a type like a template parameter, such as `typedef struct {...} Ray;`, `typedef uint UINT;` or `enum Dir`, translate when the file also has a function template. They used to be refused with "missing Ray".
- Metal input lowers struct method and functor calls on buffer elements, pointer elements, call results and functor members, which were left as method calls in the output, and reads a member that a method also assigns on another object.
- Metal input: `__attribute__((packed))` and `#pragma pack` were dropped, so buffers of such structures were read at the wrong offsets. Their vectors now become packed vectors, and a packed layout CrossGL cannot declare is refused. Attributes that only guide the compiler, such as `__attribute__((always_inline))` and `[[nodiscard]]`, no longer stop a translation.
- Metal function templates that share a name are told apart by the address space and `const` of their pointers, by exact parameter types, and by the type of a function given as a template argument, as in `run<add>(...)`. Calls that more than one overload could deduce used to be refused.
- Metal input: a vector built from one texture's size queries, such as `float2(volume.get_width(), volume.get_height())`, keeps its element type and its number of components. It became the whole signed size, so a 3D or array texture gave a vector that was too long and a division by the size used integers.
- `static_assert(sizeof(Block) == N)` in Metal sources is now checked for structures that only a `typedef` names and for structures and unions with unnamed members. It used to stop translation as an assertion that could not be evaluated.
- Fixed wrong results from Metal input: a function of the source named like a Metal library function, such as `max(bool, bool)`, no longer takes over calls that the library function matches better.
- Metal output: a module-scope variable without a qualifier that a function writes (a WGSL `var<private>`, a plain GLSL global) becomes a local of each entry point, passed by reference to the functions that reach it, instead of being refused; and a program-scope threadgroup variable that no function names is left out instead of refusing the program.
- Mojo output renames variables and buffers named `out`, `read`, `deinit` or `del`, which Mojo does not accept as argument names, and passes a renamed buffer to a helper function by its new name. A GLSL block `buffer Out { ... }` without an instance name becomes a kernel argument `out`, so its kernel did not compile.
- Mojo output converts other vectors to `u8vec2`, `u8vec3` and `u8vec4`, which it refused.
- Mojo output converts the two values of `c ? a : b` to their common type, so `c ? x : 0` with a `float` `x` compiles. It was written as `x if c else Int32(0)`, which Mojo rejects.
- Mojo output computes `inverse` of a matrix; it returned its argument unchanged. `determinant`, `outerProduct`, `matrixCompMult`, products, sums and transposes of non-square matrices, products of a vector and a matrix, matrix operations with a scalar, matrix comparisons and constructors from a smaller matrix now work too.
- Mojo output accepts Metal kernels whose buffers hold `float3` elements or structures with them, which Metal and Mojo lay out alike, instead of refusing their layout.
- Mojo output ends the `switch` at a `break` nested in an `if` or a `{ }` block of a case. It used to write a plain Mojo `break`, which left the loop around the switch, or did not compile when there was none (#5500).
- Mojo output runs a `switch` by C rules: case labels in a row share the body after them, and a case without `break` runs on into the next one. It used to give each label its own branch, so `case 0: case 1:` ran nothing for 0 and fall-through was lost (#5362).
- Mojo output refuses a CrossGL built-in that no `max.gpu` value computes, such as `gl_VertexIndex` or `gl_WarpIDNV`, instead of writing its name as an undeclared Mojo value. `gl_SMIDNV` is written as `sm_id()`.
- Mojo output declares a helper parameter `var` when the helper passes it, or a component of it, to an `inout` or `out` parameter, or assigns it in a `switch` or a nested expression. Such helpers did not compile, because a Mojo argument is read-only by default.
- A fragment position declared with two or three components (`float2 p : SV_Position`) is delivered with four and shortened at the start of the entry point. HLSL and GLSL output did not compile, and other targets refused the program.
- HLSL and Slang vertex and fragment shaders whose input or output structure contains another structure (`struct VsOut { Attr a; float4 pos : SV_Position; }`) now translate to every graphics target; the semantics of the inner structure were not found. GLSL shaders with a named interface block now give valid WGSL, which cannot hold a structure at one location.
- A store through a swizzle of a swizzle, `v.zyx.xy = value`, or through an element of one, `v.zyx[i] = value`, reaches the vector on every target. CUDA, HIP, Rust and Mojo output stored into a temporary vector and lost the value, WGSL output was invalid, and SPIR-V output refused it.
- GLSL output of a texture array read through one sampler at a `nonuniformEXT` or `NonUniformResourceIndex` index no longer names an undeclared sampler, and GLSL input accepts `nonuniformEXT(sampler2D(t[i], s))`.
- The by-value arguments of an OpenCL C kernel are read at the offsets OpenCL C gives them. An argument after a `float3` or a structure, and the members of a structure with a `float3`, were read at std140 offsets in GLSL, HLSL, WGSL and SPIR-V output.
- OpenCL C kernel buffers whose element holds a `float3` before another member keep the offsets the host uses in GLSL, SPIR-V, WGSL and Slang output, where they were read at other offsets. The `packed`, `aligned` and `#pragma pack` attributes of a struct and its members are honoured, an element no CrossGL buffer layout describes is refused, and `sizeof` counts a three-component vector as four components.
- OpenCL C kernels keep their argument list in CUDA, HIP and Mojo output, where buffers and values became module-scope resources that those kernels cannot read. Helper pointers into `__local` memory, the address of a variable in Mojo, and CUDA and HIP atomics on `volatile` buffers compile as well.
- OpenCL input now recognizes `__constant` or `constant` written after the element type (such as `float __constant table[4]`) as the declaration's address-space qualifier instead of part of the type, importing program-scope tables as uniform bindings (#3730).
- OpenCL C comparisons, logical operators and relational functions on vectors are now -1 in each true lane instead of 1, and `select`, `?:`, `any` and `all` test the top bit of each lane, as OpenCL C defines. `as_<type>` takes any typed expression.
- The OpenGL runtime no longer reports `glSpecializeShaderARB` as unavailable on the first run of a process with PyOpenGL 4.0.0, which finds no extension until the version has been read.
- The OpenGL runtime now resolves `glSpecializeShaderARB` from the platform when PyOpenGL reports it missing for a context that advertises `GL_ARB_gl_spirv`. A false first extension lookup in PyOpenGL stayed cached for that context and made specialization fail on Mesa even though the driver provided the entry point (#5492).
- `INT_MAX`, `UINT_MAX`, `UCHAR_MAX` and the other integer limits of C and Metal translate to every target, which refused them. WGSL and Slang output write `INFINITY`, `NAN`, `FLT_MAX` and `M_PI_F` as their values; they copied the names, which their compilers do not know. Slang output accepts a structure member named like a type parameter.
- SPIR-V output orders a rasterizer-ordered fragment entry parameter (MSL's `[[raster_order_group(N)]]`) with SPV_EXT_fragment_shader_interlock, as it already did a rasterizer-ordered global; before, the entry parameter was declared as a plain storage buffer or image and its accesses ran unordered. WGSL output refuses a rasterizer-ordered resource with a diagnostic naming it, since WGSL has no rasterizer-ordered views or fragment shader interlock; before, the ordering was silently dropped.
- SPIR-V output accepts a function that takes a ray query, which it refused, and uses the caller's query in it. Slang output passes ray queries `inout` and accepts GLSL's `rayQueryEXT`, and HLSL and Slang name the transform reads `CommittedObjectToWorld3x4`. SPIR-V and OpenGL output read `CommittedWorldToObject4x3()` as the transpose, OpenGL output no longer writes `inout rayQueryEXT`, and SPIR-V and Slang read the corners of the hit triangle.
- SPIR-V, WGSL and Slang output reads and writes a pointer cast to another element type, such as `(device ushort*)words` or `(device half4x4*)(bytes + offset)`, at the bytes it reaches in the source language, through helpers, locals and pointer arithmetic. SPIR-V output read such a view in a helper as the buffer's own elements without an error, and WGSL and Slang refused it. An entry point may also move its own buffer parameters (`src += offset;`), read `*(buffer + n)` without a pointer variable, and name another variable like a pointer (#4429).
- A local variable or parameter may have the name of a global texture, sampler, image or buffer. GLSL and Metal output refused such a program, and SPIR-V and Slang output read the wrong one after the block that hid it.
- WGSL, CUDA, HIP and Mojo output reads the matrices of a structure that a GLSL block declares `row_major` by rows. The order was dropped, so each such matrix was read and written transposed. CUDA, HIP and Mojo output also reads a `row_major` matrix member of a constant block by rows.
- WGSL and SPIR-V output accept a module variable that starts from another variable or from a call, as in `float scale = base * 3.0;`. Each entry point that uses the variable assigns it first. Both targets wrote the expression at module scope, where neither allows it.
- Rust output checks a storage buffer marked `@buffer_layout(metal)` or `@buffer_layout(hlsl_structured)` against that layout instead of std430. A Metal `{ float3 a; float b; }` or an HLSL `{ float3 a; float4 b; }` buffer is now refused instead of read at other bytes than the host wrote, and an HLSL `{ float a; float3 b; }` buffer, which rust-gpu places as HLSL does, is bound instead of refused.
- Rust output writes every condition of an `if`/`else if` chain. The third `if` of a chain lost its first line, so the generated code did not compile.
- Rust output is formatted with rustfmt when it is installed, and is otherwise left as generated. It was given to clang-format, which has no Rust mode and broke a long `#[spirv(...)]` attribute with a backslash, so the shader did not compile.
- Rust output writes a module-scope variable that no function writes, such as HLSL's `static const float W[4]` or Metal's `constant float3x3 M`, as a `const`. rust-gpu refuses the `static` it wrote before ("globals are not supported yet"). An initializer that Rust cannot evaluate at compile time becomes a function, and a `static const int` can size an array.
- A Rust local declared without a type, as `let c = match k { .. }` or `let c;` with a later assignment, is declared in CrossGL with the type of its value; it was written as an undeclared name. The value of a block reads the locals of the block when they hide others, and `while` and `if` conditions that run statements are written as statements instead of a lambda.
- Rust output compiles sums, differences and quotients of a matrix and a scalar, quotients of two matrices, and `++` and `--` of float vectors and matrices, and it translates `matrixCompMult` (HLSL's `*` of two matrices) instead of refusing it. `floatBitsToUint` and `floatBitsToInt` of a literal compile, too.
- Rust and Mojo output now treat CrossGL's leading type arguments of a generic call, as in `bump(vec2, w, w)` for `void bump<T>(inout T value, T step)`, as the call's type arguments. Rust writes them as a turbofish (`bump::<Vec2>(&mut w, w)`) and Mojo calls the specialization, instead of passing the type name as a value argument.
- Rust and Mojo output now write a CrossGL `@union_layout` structure with one `CrossGLUnionStorage` word that its members reinterpret, as SPIR-V, WGSL and Slang output do, so writing one member and reading another returns the stored bits. They used to refuse every such structure; a member view the storage words cannot express is still refused with a typed diagnostic (#4774).
- Rust output keeps the type of a shifted value: `int >> uint` was computed on `u32`, so a negative value was filled with zeros, and the result did not compile where an `i32` was needed. `clamp` of integer scalars is written too; it was refused.
- Rust input gives the parameters of vertex and fragment entries the locations rust-gpu gives them and imports every `&mut` one as an output. Outputs with a location, `frag_depth` and vertex outputs became inputs, two colour outputs shared one attachment, and HLSL output wrote inputs without a semantic.
- Rust output keeps the padding after a 3-vector in a storage buffer when it stores the vector, as the other languages do. It wrote zero there.
- Rust output treats CrossGL's `float3`-style vector names, which SPIR-V input uses, as `vec3`. It refused stage built-ins declared as `float4 gl_Position` and storage buffers of `float3`.
- Vulkan `textureBuffer`, `itextureBuffer` and `utextureBuffer`, which SPIR-V input also produces, now translate to Slang, HLSL, Metal and OpenGL as the `samplerBuffer` types do. They were refused.
- WGSL and Slang output of a file with several kernels gives each kernel its own buffers, textures and values. Kernels of a CUDA, HIP or OpenCL C file that number their parameters alike, or name different parameters alike, were refused, and in WGSL output a Metal kernel that binds `a` and `o` the other way round than the kernel before it used the wrong buffer.
- A specialization constant declared inside a stage (`@constant_id(3) const int N = 4;`) keeps its declaration in HLSL and GLSL output and its id on the other targets. In WGSL, Rust and Mojo output, two stages that declare different constants of one name each read their own; the second stage read the first one's value.
- GLSL and Metal output for one structure that is both a vertex shader's input and a fragment shader's input now declares the fragment input. GLSL left it out, and Metal gave it the vertex attribute's index.
- Slang output keeps a pointer local or helper pointer parameter that only points into one storage buffer as an `int` element offset, and indexes the buffer where it is dereferenced: `float* p = &data[i]; *p = v;` becomes `int p = int(i); data[uint(p)] = v;`, and pointer arithmetic, `p[k]`, `p->member`, `++`, `+=`, comparisons and differences of such pointers follow. Before, Slang output refused every such pointer ("points into thread memory"), also for imported Slang (#3078).
- Slang output places the members of a storage buffer marked `@buffer_layout(metal)` at the offsets of that layout. A Metal `{ float3 a; float b; }` buffer was declared unchanged and read at other bytes than the host wrote; it is now read and written as 32-bit words. A misplaced element the words cannot carry is refused.
- Slang output keeps the binding numbers of a Metal entry point's resources. slangc numbers entry-point parameters in declaration order, so a kernel that listed `device float* out [[buffer(1)]]` first read its output buffer as its input. These resources are now declared at module scope with their numbers.
- Slang output specializes a generic function called with an element of a storage buffer, as in `twice(o[i])`. The call used to be refused, or to name a specialization the output never declared (#5398).
- Slang output makes initialized and written globals `static`, gives a bound structure uniform its own `ConstantBuffer` with the declared set and binding, spells the constructor of an array of arrays with the inner size first, and accepts scalar system values of either signedness.
- Slang output reads `gl_WorkGroupSize` in a helper function as `uint3(WorkgroupSize())`, as it does in a compute entry point, instead of refusing the shader.
- `inverse` of a matrix computes the inverse in Slang output. The generated function started from a matrix of ones instead of the identity matrix, because `float3x3(1.0)` sets every element in Slang, so every result was wrong.
- Slang output declares an HLSL structured buffer whose elements std430 would place differently, such as `RWStructuredBuffer<float3>`, with `ScalarDataLayout`, so slangc keeps the HLSL offsets in SPIR-V and GLSL too. Slang input reads the layout argument of a structured buffer.
- Slang output writes a GLSL fragment interlock critical section (`beginInvocationInterlockARB()` to `endInvocationInterlockARB()`) as `RasterizerOrdered*` views of the resources the section reaches, where it used to refuse both calls. SPIR-V output writes GLSL's `gl_FragStencilRefARB` as the `FragStencilRefEXT` built-in instead of refusing it as undeclared. Metal and Slang output refuse interlock calls in a compute stage, which Metal output used to drop.
- Slang input reads `(S[2])0`, the zero-filled array of a structure `S`, which it refused as a syntax error.
- Slang output of a compute shader writes ``QuadAll`` and ``QuadAny`` from the ballot of the quad's lanes, because the quad vote makes slangc declare quad derivatives, which Vulkan drivers may refuse outside fragment shaders. A Metal or WGSL kernel's subgroup index and subgroup count parameters translate, and the subgroup built-ins of a SPIR-V compute shader are no longer declared a second time as a uniform. A comparison, a condition or an arithmetic operand of a wave result keeps the type of the wave operation: ``bool many = WaveActiveSum(x) > 3.0`` compared ``bool(sum)``, and ``f = WaveActiveSum(k) / 2u`` divided floats.
- Slang output writes a vertex input bound to `SV_Position` as the `Position` vertex attribute, for structure members and entry point parameters. It used to refuse the parameter and keep `SV_Position` on the member, which slangc rejects on a vertex input. An `inout` position parameter and a structure shared with an output are refused (#3082).
- SPIR-V output calls the right one of several functions whose parameters are arrays of different sizes or element types. It called the last one before, or refused the call when the parameter was `out`.
- SPIR-V output takes `length()` of one buffer of an array of buffers, and folds module-scope conversions to `bfloat16`.
- SPIR-V input refuses an `OpTypeFloat` with a floating-point encoding operand (`BFloat16KHR`, `Float8E4M3EXT`, `Float8E5M2EXT`) with `spirv-float-encoding-unsupported`. It used to read the width alone, so a bfloat16 type imported as `half` and its values changed meaning.
- SPIR-V output lowers `min`, `max`, `clamp`, `abs` and `sign` of 64-bit integer scalars and vectors, such as Metal's `min(1L, long(x))`, to GLSL.std.450 `SMin`, `UMax`, `SClamp`, `SAbs` and `SSign` on the 64-bit type. Before, the translation was refused with "min requires compatible scalar or vector numeric operands".
- SPIR-V output reads an array member of a structure that comes from a storage buffer, such as `items[1].counts[1]`, at the array's own element type. Unsigned elements gave a module that the validator rejects, and vector and structure elements refused the shader.
- SPIR-V output writes the `@offset(N)` of a storage-buffer member, such as GLSL's `layout(offset = 16) float b;` in a `buffer` block, where it used to refuse the block. SPIR-V input keeps those offsets instead of moving the member to its std430 place on every output, and refuses a storage block whose `ArrayStride`, `MatrixStride` or nested `Offset` decorations are not std430, such as a `layout(std140)` buffer, with `spirv-block-layout-unsupported`.
- SPIR-V output binds a kernel parameter `array<S>` of a structure type as one storage buffer. It was declared as an unsized array of buffers, so HIP kernels with a pointer to a structure read and wrote the wrong memory.
- SPIR-V output lowers a helper's pointer parameter to `inout` when a call passes the address of a whole function-local scalar, as HLSL already does: the argument is copied into the parameter's own `Function` variable and copied back when the call returns, so a dereference or subscript of the parameter in the callee body reads and writes that variable. Before, translating Metal's `tsum(&mean, ...)`, or OpenCL C and CUDA helpers such as `minmax(x, y, &lo, &hi)`, was refused with `requires a storage buffer argument` (#2283). A helper passing its pointer parameter on to another helper chains the copy-in/copy-out through its own variable, and passing the same variable to two pointer parameters of one call is refused instead of silently discarding one write, as HLSL and GLSL output already refuse it.
- SPIR-V output keeps a by-value parameter that the function writes in one variable from the start of the function. A loop that counted its parameter down never ended, because its condition kept reading the original argument, and a write inside one branch was lost after the branch (#2282).
- In WGSL and SPIR-V output, a stage variable or constant whose initializer reads another variable, a built-in input or a function's result is now set at the start of the entry point, instead of being written as a module-scope initializer that Naga and `spirv-val` reject.
- HLSL, Slang and Metal output now write valid declarations for storage buffers whose element type is an array (including OpenCL `float8` and `float16` buffers): HLSL and Slang wrap the element array in a helper struct and index its `.v` member, while Metal spells the buffer pointee as `array<T, N>`. Before, the array suffix ended up inside the resource type or before the pointer, which DXC, slangc and the Metal compiler rejected (#5307).
- A value stored in a four-component image is converted and repeated, as in `image[p] = 1` or `image[p] = id.xyzx`. GLSL, HLSL, Metal and Rust output refused these stores.
- Bit-fields of HLSL and Slang structures (`uint low : 5;`) keep their widths instead of losing them without a message: CrossGL reads and writes them, and every target packs them into the words DXC and slangc use, so a write is cut to its bits and a structured buffer element keeps its size (#5467). Layouts that compilers disagree on, and uses such as the value of `p.low++`, are refused with `project.translate.bit-field-unsupported`.
- Metal helper functions that take a pointer to a structure (`void move(device P* p)`), and functions that only return a pointer (`device P* at(device P* p, uint i)`), now translate to HLSL, GLSL, SPIR-V, WGSL, Slang and CUDA where the structure's buffer is laid out differently there. They were refused.
- GLSL, SPIR-V and WGSL output converts a value stored in a member of another type of an HLSL structured buffer, such as `p[i].f = n` with a `float` member and an `int` value. It stored the bits of the integer.
- WGSL, CUDA, HIP, Mojo and OpenCL C output return the final expression of a function body, which they dropped.
- HLSL texture calls accept integers for the level, bias, comparison reference, gradients and coordinate, and a scalar for a vector, as in `t.SampleLevel(s, uv, 0)` and `d.SampleCmp(c, uv, 1)`. Every other target now gets the conversion to `float`: GLSL ES, WGSL, Rust and SPIR-V output was invalid, and most targets refused the comparison and gradient forms.
- Threadgroup variables of Metal kernels stay shared by the threadgroup in CUDA, HIP and Rust output, which declared a private copy for every thread, and Mojo output accepts single shared values. A `threadgroup T&` argument becomes such a variable on every target without threadgroup arguments.
- HLSL and Slang input now resolves a typedef or typealias used as the element type of `vector<T, N>` or `matrix<T, R, C>`, so `vector<real, 2>` with `typedef float real;` is imported as `vec2` instead of `vec4` (HLSL) or left unresolved (Slang). A template type whose element cannot be resolved is refused with a diagnostic instead of being widened to four components (#3817).
- `let scale = 2.0;` and `var count = 3;` outside a function now have the type of their initializer on every target, instead of being left out of HLSL and GLSL output and refused for SPIR-V. A `let` with a constant value is a constant, so it can size an array, and `var scale;` is refused with a message that says what to write.
- CrossGL casts and generic calls may name a type alias as a vector's element type, `(vec2<real>)x` and `pick<vec2<real>>(x)`, or as a type argument, `pick<real>(x)`. They used to be refused, or written with the alias's name on targets that do not declare it. `vec2<f16>` and other sized element types work there too, and `vec3<int>(x)` no longer reaches CUDA, HIP and Slang output as written (#3815, #3816).
- CrossGL refuses a vector whose element type is no scalar, such as `vec2<vec2<float>>` or `vec2<S>` for a structure `S`, and one whose constructor names an undeclared element type, `vec2<foo>(x)`. Both used to give output that the target's compiler rejects, or a `float` vector in SPIR-V output (#3749, #3750).
- `condition ? a : b` on a vector condition, as in HLSL `n > 0 ? 1 : 0`, translates to OpenGL, OpenGL ES, WebGL and Mojo, which refused it. Scalar and integer values of such a selection or of `select` are repeated and converted, so WGSL, SPIR-V, CUDA and HIP output no longer selects between values of different types. Metal output writes it as `select`, since Apple's compiler rejects `?:` on a vector condition with number values.
- A constant table that a pointer of another element type reads, such as `(constant uchar*)grid` with `constant ulong grid[256]`, translates to GLSL and keeps its values in Slang, SPIR-V and WGSL output. GLSL output refused it. The others declare the table as words, but its values were written unchanged, so elements that are not 4 bytes wide read wrong bytes.
- The Vulkan compute runtime asks for the version its loader supports, up to 1.3, instead of always 1.0, and refuses a SPIR-V module that the device can't accept at that version.
- Slang modules that declare a `cbuffer` after or between other resources keep the Vulkan bindings slangc gives them in SPIR-V, WGSL, Rust and Slang output. CrossTL used to number the constant buffers first, so a host's descriptors reached the wrong resources (#5434, #5435, #5472). HLSL's `[[vk::binding(n, set)]]` now also sets the binding in WGSL, Rust and Slang output, next to a different `register`. An omitted `set` is 0, as in DXC, also where the `register` names another space.
- WebGL output reads an element of a texture array chosen at run time in any expression, such as `colour += textures[k].Sample(s, uv)` in a loop, through a function that tests the index; it was refused outside a declaration, an assignment or a return. The `switch` of the other places labels its cases with the type of the index, and a named constant index needs neither.
- WGSL output now writes an array brace list with its declared type when a value has another type (`float a[2] = {k, 1.0}`), when the list is shorter than a size such as `COUNT - 1`, and when it nests lists (`float a[2][1] = {{x}, {2.0}}`). It used to write `array(k, 1.0)`, which naga rejected.
- WGSL output stores the `bool` values of storage buffers, and of Metal's `constant bool&` arguments, as `uint`, because WGSL cannot share a `bool` with the host. It wrote `array<bool>`, which is an error.
- WGSL output converts a comparison that is stored in a numeric variable or buffer: `counts[i] = i != 3;`.
- WGSL output converts `l & 3` of a `uint` where an `int` is needed.
- WGSL output passes elements of an entry point's buffer parameters to `inout` and `out` parameters, and separate members or elements of one variable to several of them, instead of refusing the call.
- WGSL output writes a helper that takes a `buffer T*` parameter once for each module-scope buffer its calls pass, and the copy names that buffer directly. It used to pass a `ptr<storage, array<T>, read_write>` parameter, which core WGSL does not allow and naga rejected; a buffer argument that is not a whole module-scope buffer is now refused (#5252).
- WGSL output refuses a built-in value in a stage where WGSL does not have it, and names the parameter or member.
- WGSL output no longer declares an extra `<texture>_sampler` for a separate texture, or for a texture that is only sampled with an explicit sampler. The bindings after it move down to fill the gap (#5449).
- WGSL output refuses `texelFetch` and `texelFetchOffset` on cube and cube array textures with a diagnostic that names the texture. It used to write a `textureLoad` call that WGSL does not define (#3551).
- WGSL output reads and writes storage buffers marked `@buffer_layout(metal)` or `@buffer_layout(hlsl_structured)` at the marked offsets and stride, as 32-bit words, or refuses them with `project.translate.structured-layout-unsupported`. It used to declare the element struct unchanged, so a Metal `{ float3 a; float b; }` or an HLSL `{ float a; float3 b; }` buffer read other bytes than the host wrote.
- WGSL output gives a struct that is empty, or holds only textures and samplers, a placeholder `unused: u32` member. WGSL rejects a struct without members.
- WGSL helper functions can call ``WaveGetLaneIndex()``, ``WaveGetLaneCount()``, ``WaveIsFirstLane()`` and ``QuadReadLaneAt`` with a computed lane, which were refused outside the entry point. A CUDA or HIP helper that reads ``blockDim`` no longer leaves the entry point with a parameter that has no built-in, which WebGPU rejects.
- WGSL output passes `gl_SubgroupSize`, `gl_SubgroupInvocationID`, `gl_SubgroupID`, `gl_NumSubgroups` and `gl_WorkGroupSize` to a compute helper that reads them, as parameters of the entry point that calls it. It used to refuse the shader ("pass builtin values through entry-point parameters instead").
- WGSL output of array and constant initializers: elements and shader-scope constants are converted to the declared type, short lists are filled with zeros for nested arrays and sizes named by a constant, a `half` vector takes a brace list, a constant local can size an array, and a negative constant expression converts to `uint`. Slang output also lets a constant local size an array. An integer bias of `textureOffset` and level of `textureLod` are converted. Reading an element of a split stage array evaluates its index once, and a `for` update may assign a split stage matrix.
- WGSL output converts an integer coordinate of a filtered texture lookup, such as HLSL `tex.Sample(samp, int2(1, 2))` or CrossGL `textureLod(tex, ivec2(1, 2), 0.0)`, to `f32`. It used to pass the coordinate on unchanged, which WGSL compilers reject. The layer of an array texture is taken from the converted coordinate (#3552).
- WGSL output lowers `ldexp` whose exponent is a float, as HLSL's is, to `x * exp2(e)`, and converts an unsigned exponent or a scalar one next to a vector to WGSL's `i32` shape. It used to copy the call, which WGSL compilers reject (#5619).
- WGSL output now converts the initializer of a shader-scope constant or private variable to the declared type: `const uint B = A;` with an `int` constant `A` becomes `const B: u32 = u32(A);`. It used to write `= A`, which naga rejected.
- WGSL output writes conditionals that choose a structure, array or matrix, or whose branch has a side effect, anywhere in an expression, and side effects in the right operand of `&&` and `||`.
- WGSL output accepts a one-scalar matrix constructor such as `mat2(f(x))` whose argument calls a function, has a side effect or is a `bool`, and evaluates it once. It was refused.
- WGSL output now converts the result of a shift (`<<`, `>>`) when it is stored in a float scalar or vector, as it already did for `&`, `|` and `^`. It used to leave the integer shift unconverted, which naga rejects (#3720).
- WGSL input keeps its wrapping signed `i32` addition, subtraction, multiplication and negation in CUDA, HIP, Metal, DirectX, Slang, Mojo and SPIR-V output, as GLSL, HLSL and SPIR-V input already did. The rule table had no WGSL source entry, so `x + 1 > x` was written as plain signed arithmetic, whose overflow those targets leave undefined, and nvcc 13.0 folded it to `true`.
- WGSL and Slang output refuse a `gl_` built-in they have no value for, such as `gl_BaseVertex`, `gl_DrawID` or `gl_PointCoord` in WGSL and `gl_SamplePosition` or the NVIDIA SM built-ins in both, instead of writing its name as an undeclared identifier. Slang output reads `gl_IncomingRayFlagsEXT` and the object and world matrices of ray tracing stages through `RayFlags()`, `ObjectToWorld3x4()` and its variants.
- WGSL output gives a storage image without a format, such as an HLSL typed UAV, a Slang `RWTexture2D<T>` or a Metal texture, the 32-bit texel format of its texel type, as slangc does (`RWTexture2D<float4>` is `rgba32float`), where it used to refuse the image. It also reads `@format(X)`, writes every CrossGL image format, and converts scalar stores and narrower loads to and from WGSL's four-component texels. `@texel(unorm, T)` and `@texel(snorm, T)` images are still refused, because the bound view sets their channel width.
- WGSL output reads the whole right side of a compound assignment to several components, such as `v.zx *= v.xz`, before it writes the first one, and finds an assigned object such as `data[next()]` once. It used to read components it had already written. It also accepts `v.xy *= m` with a matrix, and assignments to several components in a `for` header (#5468).
- WGSL output replicates a scalar that is compared with a vector: `v > 1` on a `uint2` becomes `v > vec2<u32>(1)`. It was written as `v > 1`, which WGSL rejects.
- SPIR-V and HLSL output accepts `long` and `ulong` members, their vectors and arrays in uniform blocks that keep another language's layout, such as a Metal `constant` struct. These translations were refused before (#5483).
- A write through a function that returns a reference (`device float& at(device float* p, uint i)`, `at(p, 2) = 1.0`) now writes the element. HLSL, GLSL, WGSL and Metal output assigned the call's result, which no compiler accepts; a call that cannot be replaced is refused with `project.translate.written-call`.
- WGSL output declares a storage buffer that the source only reads through a `readonly` buffer pointer as `var<storage, read>` (#5710).
- Rust output writes an empty brace initializer of a structure, `S s = {};`, as `Default::default()` (#5446).
- Rust input reads the atomics, barriers and clocks of `spirv_std::arch` that take const generic arguments; the CrossGL it wrote for them did not parse (#5453).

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

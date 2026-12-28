# Changelog

Notable changes to CrossTL for people who install and use it, newest first. Internal refactors, test and CI changes are left out; the commit history has them. Entries for newer changes wait in `changelog.d/` until the next release is prepared.

## [Unreleased]

---

## [3.11.0] - 2026-12-28

### Breaking Changes

- `__constant__` memory of CUDA and HIP kernels that the host fills is read at the offsets of the C declaration. HLSL, GLSL, SPIR-V, Slang, Metal, OpenCL C and Rust output spaced the elements of an array of `float` 16 bytes apart, so a host that wrote them that way has to write them next to each other now.

### Added

- CUDA's and HIP's atomic additions to doubles translate to HLSL, Slang and Rust, which exchange the 64-bit integers that hold the same bytes. Atomic subtractions from floats and doubles translate to every target that adds them.
- Metal's `matrix<bfloat, C, R>` is written as an array of `bfloat16` columns in every target but Metal, which refused it or named a type they do not have.
- Slang output keeps bfloat16 vectors, matrices and structure members in buffers, with the source's 16-bit layout. It refused them.
- Pointers into a buffer of an array, such as `args.params[t] + offset` in PyTorch's Metal optimizer kernels, translate to HLSL, GLSL, Slang and SPIR-V, also where a function takes such a pointer and where the array's index is only known at run time.
- Pointers to a component of a vector (`const float* p = &v.y`) are written in OpenCL C and Mojo output.
- Slang's cooperative vectors (`CoopVec<T, N>`, `coopVecMatMul`, `coopVecMatMulAdd`, their packed forms and the training functions) are translated to every target that has byte address buffers, as loops with the rounding, saturation and atomic additions of `VK_NV_cooperative_vector`. They were refused.
- Cooperative vectors are also read from GLSL (`GL_NV_cooperative_vector`) and SPIR-V (`SPV_NV_cooperative_vector`).
- Check CrossGL source text with `crosstl.check(source)` without generating a shader. Checking and translation share diagnostics for undeclared names and incompatible vector widths in assignments, initializers, returns and arguments.
- CUDA's warp shuffles, votes and reductions translate when the host chooses the block size, after an early return of some threads, and to Rust, OpenCL C and Mojo as well. They also move bfloat16 values, and `__match_any_sync` compares floats.
- CUDA and HIP loops over a brace list, `for (float x : {a, b})`, translate, also over pointers.
- CUDA compute shaders now read `gl_SMIDNV` from the streaming multiprocessor register. A shader can also name it through an `@gl_SMIDNV` input without adding a kernel argument.
- CUDA and HIP templates may choose their code with `<type_traits>`: `std::enable_if`, `std::is_same`, `std::is_integral`, `std::conditional` and similar traits are evaluated for each instance, in signatures and in `if constexpr`.
- `erf`, `erfc`, `log10`, `cbrt`, `hypot` and `logb` of `double` operands, as in CUDA kernels, are translated to HLSL, GLSL, SPIR-V, Slang and Rust.
- The C functions `copysign`, `nextafter`, `ilogb`, `sinpi` and `cospi` of `double` operands and CUDA's `normcdf` are translated to HLSL, GLSL, SPIR-V, Slang, OpenCL C and Mojo.
- HLSL, GLSL and SPIR-V output converts a `double` to `half` and `bfloat16` with one rounding, as in candle's convolutions. It was refused.
- GLSL ES output writes 64-bit integers as pairs of 32-bit words, as WebGL and WGSL output do. It refused every program that had one. Buffers and constant blocks keep the layout the host writes, and a program may enable the desktop extensions for these types.
- GLSL ES 3.20 output writes and reads `gl_ViewportIndex` through `GL_OES_viewport_array`. The refusal of `SV_VertexID` in GLSL ES names the source option that avoids it.
- HIP input reads the relaxed `__hip_atomic_*` functions, and refuses the ones with a stronger memory order or for the whole system.
- Hit objects of shader execution reordering (`dx::HitObject` in HLSL Shader Model 6.9) translate to SPIR-V (`SPV_EXT_shader_invocation_reorder`), GLSL (`GL_EXT_shader_invocation_reorder`) and Slang. They are read from Slang's `HitObject`, from SPIR-V in the EXT and NV forms, and from GLSL with the names of `GL_NV_shader_invocation_reorder` too.
- HLSL sources can select `binary32_multiplication_profile` to flush subnormal operands and tiny products to signed zero or preserve gradual underflow. The default keeps native multiplication.
- Mesh shaders that set their output counts on several paths and task shaders that launch mesh groups on several paths, from the first invocation alone or not at all, now translate to HLSL and Slang. Task shaders may read `gl_NumWorkGroups` in HLSL and WGSL.
- Reads of the hit triangle's vertex positions, in hit shaders and ray queries, now translate to HLSL's Shader Model 6.10 functions.
- Structures that carry pointers from the host (`struct View { const float* src; int n; }` as a CUDA or HIP kernel argument, or a `__constant__` one) translate to the graphics targets and OpenCL C: each pointer becomes a buffer bound after the others, and the structure keeps the places of the pointers.
- GLSL output takes an array of buffers without a length, such as Metal's `constant Table* tables` with a pointer in each `Table`. An OpenGL host defines the length with the macro `CROSSGL_BUFFERS_<name>`. This was refused.
- HLSL's long vectors (Shader Model 6.9), GLSL's (`GL_EXT_long_vector`) and SPIR-V's (`SPV_EXT_long_vector`) are translated to the other targets as arrays, with their operators, comparisons, functions, and loads and stores in byte address buffers.
- CUDA and HIP input takes member templates with any number of arguments, such as `view.at(i, j, k)`, and writes through a returned reference whose element the function computes in several statements.
- Metal: `reinterpret_cast<constant array<T, 3>&>(strides)` of a longer array, as an argument of a helper, translates. The helper is written once more for the longer array.
- The source option `linked_sources` names the other files of a Metal library. HLSL, GLSL, SPIR-V and the other targets that need complete programs then get the definitions of the functions that a file only declares.
- Metal's `is_null_texture` translates to GLSL, SPIR-V, WGSL and Slang: the host answers with a boolean constant such as `scatter_prev_is_null` (Apple's volumetric lighting).
- Metal's `is_null_texture` translates to HLSL as a check for a size of 0, which Direct3D returns for a register with nothing bound to it.
- Metal shaders that use a rasterization rate map only behind a function constant, as Apple's modern rendering sample does, translate to HLSL and GLSL without that path. Compiling the output with the constant on is an error.
- Mojo kernels now accept HLSL structured buffer counters and append operations. Bind one writable UInt32 counter pointer per counted buffer and pass the append capacity in elements. Full buffers discard the write and still increment the counter.
- Mojo kernels can round-trip named NVIDIA barriers and asynchronous bulk-copy commit and wait groups through CrossGL. The Mojo target keeps each barrier's participant count and id and each wait's pending group count and read mode.
- Mojo input reads tensors whose element type an `alias` names, and Mojo output gives untyped constants in `min` and `max` the type of the other operand.
- Mojo functions with compile-time values (`scale[4](x)`, `softened[eps: Float32 = 0.25]`, `twice[square](x)`) translate, written once for each set of values, and `Scalar[dtype]` reads an alias of a `DType`.
- Mojo structures with compile-time parameters (`struct Grid[width: Int]`) and kernels launched with values (`enqueue_function[scan[True, 2]]`) are read, as are `a[i, j]` and `a[i, j] = v` of structures that define `__getitem__` and `__setitem__`.
- Mojo input and output translate `std.math.scalb` on `Float32` scalars and vectors. CrossGL keeps the native call in Mojo output and preserves fractional exponents, signed zeros and gradual underflow on other targets (#2320, #2321).
- Mojo kernels can now import `max.gpu.sm_id()` as the NVIDIA `gl_SMIDNV` built-in, including calls through an import alias.
- The Mojo importer reads `v.shuffle[3, 2, 1, 0]()` as the CrossGL swizzle `v.wzyx`. A shuffle of two vectors, a lane outside the vector and more than four lanes are refused by name.
- CUDA's `atomicAdd` on `__half` and `__nv_bfloat16` translates to every target, through an exchange of the 32-bit word around the element where the target adds no 16-bit floats. CUDA and HIP output also add doubles atomically. Refused, or HLSL that did not compile, before.
- Kernels that ask whether a buffer is null, as candle's `info == nullptr` and `inp ? inp[i] : out[i]`, translate to HLSL, GLSL, SPIR-V, WGSL, Slang and Rust. The host answers with a boolean constant named after the kernel and the buffer, `fill_info_is_null`.
- OpenCL C output supports bit reversal, insertion and signed or unsigned extraction at all four integer widths, using native extended bit operations where available and inline unsigned arithmetic elsewhere.
- OpenCL C output now uses four-byte integer dot products, including mixed signedness, packed words and saturating accumulators. It emits an inline arithmetic fallback for devices without the corresponding feature.
- OpenCL C output now supports numeric `upsample`, `shuffle`, `shuffle2` and `vec_step` calls, including masks whose length differs from the source vector and three-lane storage padding.
- OpenCL output now preserves device queues, event lifetimes, ND-range construction and child-kernel queries through CrossGL. Inline child kernels can contain function calls and writes to array elements. Other block forms produce a diagnostic.
- OpenCL C translations preserve image channel order and data type queries, using the image supplied by the host on each launch.
- OpenCL C now supports uniform image arguments, mip-level and sample counts, and indexed texel fetches from multisampled 2D textures and texture arrays.
- OpenCL C output uses native fixed-width integer operations for saturation and high products, and for rotations and rounded sums of Metal's scalars.
- OpenCL C output now preserves explicit native, reduced-accuracy and fast math operations, integer powers and roots, magnitude comparisons, NaN payloads, four-lane cross products and secondary math results.
- OpenCL C translations keep pipe access qualifiers, packet types and work-group or sub-group reservations through CrossGL. OpenCL output checks packet pointers and reservation arguments before generating code.
- OpenCL C output supports literal debug prints, including vector formats, and preserves the integer status of native printf across a CrossGL round trip.
- OpenCL C output preserves device variables in program-scope global storage across launches on devices with program-scope global variable support.
- OpenCL C output supports floating-point comparisons, signed integer reductions and bitwise or component-wise selection with typed masks.
- OpenCL C output now preserves directed rounding to floating-point values and saturating or rounded conversions to signed and unsigned 64-bit integers.
- OpenCL C output now reads all five subgroup comparison masks as four unsigned lanes and emits subgroup barriers for local, global and image memory.
- OpenCL C output now preserves vector loads and stores on scalar memory, including binary16 conversion modes and the padded stride of aligned three-lane vectors.
- OpenCL C output writes atomic operations on 64-bit integers with `cl_khr_int64_base_atomics` and `cl_khr_int64_extended_atomics`.
- Large multi-entry GLSL translations can use separate processes for code generation. Pass `max_workers` to `translate_entries` or `translate_artifacts` to opt in. The default remains one worker.
- CUDA kernels that ask for the alignment of a pointer through a helper with a `const void *` parameter, as candle's `is_aligned_16`, translate to HLSL, GLSL, SPIR-V, WGSL and Slang.
- Rust `const fn` calls in `const` and `static` items and in array lengths are evaluated during translation, including functions that fill lookup tables. Such programs were refused by most targets.
- Rust output takes derivatives in functions that only fragment stages call, and Rust input knows the result types of `ddx`, `ddy` and `fwidth` from `spirv_std::arch`.
- The named image types of `spirv_std`, such as `Image2d`, `StorageImage2d` and `Cubemap`, are read.
- Rust input reads about 60 more methods of integers, such as `rotate_left`, `leading_zeros`, `saturating_add`, `pow` and `isqrt`, for every width from `i8` to `u64`.
- Rust iterators with closures become loops: `map`, `filter`, `filter_map` and `take_while` before `sum`, `product`, `fold`, `count`, `min`, `max`, `reduce`, `any`, `all`, `find`, `position` and `for_each`, over arrays, slices and ranges. `array.map`, `array::from_fn`, `contains` on ranges and arrays, and slices such as `v[1..3].iter()` work too.
- Rust closures that a shader keeps in a local variable and calls are written out at their calls, so every target takes them. They may change captured variables, call each other and return early.
- Rust's checked reads `get`, `get_mut`, `first`, `last` and `is_empty` of slices and arrays translate, also in `if let` and `while let`.
- Rust structures with constant and type parameters, such as `Grid<const W: usize, T>`, are read: each use with its own arguments becomes a structure of its own. `Index` and `IndexMut` implementations read and write the place they return, and iterators accept `flatten` over arrays of arrays.
- Rust input reads structure updates, `Ray { t_max: t, ..ray }`, `..Default::default()` and `..Ray::new(origin)` included. No target took them before.
- Rust types get the methods and constants that only the trait defines, and method calls on the result of another call resolve.
- CrossGL programs may name atomic types for shared memory, as in `groupshared atomic_uint bins[16];`, `RWStructuredBuffer<atomic_int>` and structure members, for every target. Most targets refused them before. Slang output also accepts atomic functions on members of `groupshared` structures.
- Slang now round-trips abort messages and their operands through CrossGL. DirectX reports unsupported message calls, and the coverage runner validates shader aborts without submitting them to Vulkan.
- Slang output now writes `makeTuple`, `concat` and `getStringHash` calls and converts the member types of explicit tuple declarations and constructors.
- Slang output can link a CrossGL trait to a concrete dynamic payload with scalar, read-only methods. Supply `-conformance Payload:Interface=0` to slangc with the shader's type names.
- Slang geometry shaders can now emit up to four point streams through the HLSL target. Multi-stream entries declare `[require(hlsl)]` because Slang’s SPIR-V emitter only supports one stream.
- Slang output translates CrossGL calls to Slang's `InterlockedAddF16Emulated`, `InterlockedAddF16x2`, `coopVec*` cooperative-vector functions, `nonuniform`, `usesNativeSpirvDescriptorHandle`, and `getDescriptorFrom*` / `defaultGetDescriptorFromHandle` descriptor-handle helpers, and Slang input preserves typed `DescriptorHandle<T>` operands on `defaultGetDescriptorFromHandle` and `getDescriptorFromDynamicResourceHeap` calls (#5433).
- DirectX output packs Slang `ReportHitOptix` arguments into DXR hit attributes, including an empty tuple or up to eight signed or unsigned 32-bit integers. It preserves the boolean result at the original call site and diagnoses unsafe packing.
- Slang supports the eight OptiX multilevel traversal queries, preserving 64-bit handles and matrix indexing. Set `CROSSTL_COVERAGE_OPTIX_INCLUDE` to the OptiX SDK include directory to check both translation directions with slangc and nvcc.
- Slang output reads `gl_SamplePosition`, `gl_FragSizeEXT`, `gl_FragInvocationCountEXT`, `gl_DeviceIndex`, `gl_FullyCoveredEXT` and the built-ins of `GL_NV_shader_sm_builtins` and `GL_AMD_shader_explicit_vertex_parameter` through inline SPIR-V. It refused them.
- Slang input now joins two tuples with `concat`, keeping every member in order and evaluating each argument once.
- SPIR-V input preserves NVIDIA streaming multiprocessor and warp IDs and counts in compute and graphics shaders, including modules without debug names.
- CUDA and HIP input reads template template parameters (`template <typename T, template <typename> class Op>`) and `std::numeric_limits` in static members of class templates.
- CUDA, HIP and OpenCL C sources may declare variables together with their structure (`__constant__ struct { int n; } P;`), take the type of an expression with `typeof`, and use GNU statement expressions such as `({ int a = x; a > 3 ? a : 3; })` as values. `using dim = struct { int rows; };`, `auto p = reinterpret_cast<uint*>(q);` and the Rust constructor `Self(1)` are read too.
- WebGL and GLSL ES output gives an array of uniform blocks without a size the length its indices prove, or else what is left of the 12 uniform blocks that every implementation has for each stage. The host binds a buffer to each element.
- CUDA and HIP output has the subgroup operations of GLSL, Metal and OpenCL C that it refused before: inclusive scans and scans with `min`, `max` and bitwise operators, clustered and partitioned operations, ballot arithmetic, lane masks, relative shuffles, and operations on `bool`, vectors and 16-bit values.
- WebGL output writes arrays of arrays of textures, and textures and samplers that are both chosen at run time, as arrays of one dimension: `maps[i][j]` of `maps[2][3]` is element `i * 3 + j` of `maps[6]`.
- WGSL output evaluates `precise` float and half arithmetic as written, so that `precise::log`, `precise::pow` and `precise::exp` have the same bits as in SPIR-V.
- WGSL, GLSL ES and WebGL output translate Metal's `as_type` between a 64-bit integer and its two 32-bit words, which they refused.
- OpenCL C input reads a component of an 8 or 16-component vector by its index (`v[i]`), and `vload8` and the like through `restrict` pointers.

### Improved

- Syntax tree walks spend less time collecting direct children while preserving traversal order and alias handling.
- Translation of multi-entry kernels now follows barrier calls in one scan per function, reuses module names within each pointer lowering attempt, and parses each generated memory helper once.
- Programs with many compute kernels now spend less time checking workgroup barriers outside conditional branches and in helpers with no eligible parameters.
- Reuse child lists during barrier uniformity analysis and restore nested branches before rewriting them, avoiding a second copy of each branch.
- Analyze selected shader entries together when checking undeclared names, keeping every function and argument used by any requested artifact.
- Limit local type inference for integer bit operations to functions that can call them, while still translating global and stage initializers.
- Speed up buffer-array translation by indexing helper signatures once per pass and reserving names only when copying a helper.
- Translating kernels that compare buffers now scans the program for specialization IDs once across all entries, preserving the IDs and their allocation order.
- CUDA and HIP imports reuse the template parameter matcher within each specialization and skip collecting names across a shader when no switch declaration can reach another case.
- CUDA warp lowering skips repeated loop-exit and lane participation checks when a kernel has no relevant jumps or combining operations.
- Defer rewriting specialized pointer helpers while compute kernels still need to move their viewed buffers to module scope.
- CrossGL semantic passes spend less time finding replaceable expressions in syntax trees with many identifiers and literals.
- GLSL ES clip distance, cull distance and viewport index probes can use the OpenGL ES driver's compiler when glslang lacks the required extension. The report keeps the glslang diagnostic and identifies the driver that compiled and linked both shaders.
- Skip generic specialization lookup for GLSL types without arguments and reuse parsed type arguments.
- Generate GLSL for multi-entry kernels that cast untyped buffers to records without first trying an incompatible layout. Reuse immutable numeric type information and avoid rescanning unchanged helper bodies.
- Selecting a GLSL entry now copies only the module declarations that entry keeps, avoiding repeated copies of every other kernel's argument table.
- GLSL skips modular arithmetic checks when a stored expression has no provable mathematical range.
- HLSL: a helper that takes a threadgroup array is written once for each array, not once for each buffer passed beside it, also where a named constant gives the size of the array.
- Translating a file with many kernels now skips checks for shared buffer bindings between unrelated kernels. Metal and SPIR-V output search only the helpers a kernel can call when its buffers need distinct names.
- CUDA programs with many helper functions translate faster to targets that keep threads in step at barriers.
- Translation spends less time visiting identifiers and literals in large kernels by skipping work for fields that cannot contain expressions.
- The HLSL generator reuses read-only program and function walks while analyzing resources. Shared subtrees no longer multiply the memory used to retain these walks in HLSL and GLSL.
- Rust's `match` and `if let` become plain `if`/`else` chains instead of tests of a flag, and an output that a path never assigns has a value in Rust and Mojo output.
- The Metal importer skips module-wide struct lookups for types without qualified alias templates and method bodies without alias declarations.
- Resolve only the Metal names whose bindings change as template materialization moves through a source file.
- Metal preprocessing avoids looking up struct receiver types for ordinary operands and declarations in large kernels.
- Reduce peak memory and time spent masking comments and literals in large Metal sources while preserving every line and offset.
- Metal sources in which many calls instantiate constrained templates translate faster: PyTorch's `Sort.metal` in 395 s instead of 690 s.
- Metal partial-specialization constraints now share the scanned struct definitions for each source text, avoiding a full copy for each candidate.
- Metal input: `translate` with `entry_point` instantiates only the kernel template that entry names. One kernel of MLX's `gemv.metal`, which has 256, takes about 8 seconds.
- The Metal importer resolves ordinary integer arithmetic directly after operator selection, avoiding repeated pointer, vector and matrix queries in index expressions.
- Metal files with hundreds of kernels translate to GLSL faster: each kernel's output copies only the helpers it uses.
- Speed up Metal template argument deduction by skipping member-type searches in plain parameters and scanning each qualified name once.
- Metal programs with many kernels translate faster: searches for the names a program declares no longer try every name at every position of the source.
- The Metal importer indexes materialized struct names once per template scan, reducing repeated work for kernels with many uses of the same specializations.
- Metal fragment tile threadgroup diagnostics now name a buffer based porting path.
- Mojo memory barriers retain their shared 64-bit word, arrival token, wait operands and CTA selection. The coverage probes now allocate an entire barrier word.
- The narrow integer check skips missing type declarations when scanning large shaders.
- Keep OpenCL C asynchronous work-group copies and their completion events on native round trips. Portable targets continue to use cooperative loops with a barrier.
- Skip unrelated texture and ray checks in numeric shaders and reuse the visible function overloads when checking which inputs a multi-entry module writes.
- Reduce temporary allocations when inferring pointer address spaces in large shader functions.
- Skip private pointer rewrites and backup copies in functions that cast only module buffers.
- Projects: a function constant without a configured value no longer stops translation to HLSL, WGSL, Slang, CUDA, HIP, OpenCL, Rust and Mojo. It stays a constant that the host sets, as in the output of a single file, and Direct3D dispatches take its value.
- OpenGL: `index_ranges = "assumed"` also trusts accesses to workgroup memory whose range is not known, as MLX's matrix-vector product has them.
- Translating a project is faster: the targets of a Metal kernel share its instantiated templates, and a source file is read once for its constants and its translation. Selecting a kernel that is not a template leaves the instantiations of the other kernels in its file alone.
- Shadowed resources, local variables and pointer parameters now reserve both declarations and reads in one traversal before choosing fresh names.
- CUDA and HIP reuse a single index of function calls and resource assignments when deciding which textures and buffers need extra size parameters. Queries passed through several helpers no longer require repeated walks of their bodies.
- Reduce the cost of walking shader expressions by checking common child aliases directly and snapshotting fields in one operation.
- The translator skips redundant scans for sampler use in compute kernels that bind no textures.
- Classify scope boundaries once per node type across shader passes while reading each declaration and expression in order.
- Reduce repeated traversal of large shader programs during pointer checks, buffer row wrapping, storage lowering and barrier analysis.
- Skip pointer array store and copy analysis when a kernel and its helpers declare no arrays of pointers.
- SPIR-V coverage runs `FrexpStruct` and `ModfStruct` with both results in the output buffer and checks that the generated module calls the corresponding struct instruction.
- Reduce memory use when checking large shaders by retaining child lists only for passes that share them.
- Translation skips two full-program scans for CUDA warp helpers when the source contains no warp intrinsics.
- Follow warp and mesh helper calls directly when deciding what to inline and which functions must remain available to other entry points.
- CUDA warp helper validation checks whether early returns can be lowered without first cloning the helper bodies.
- Expanding repeated CUDA warp helpers now allocates local names in linear time and avoids collecting names when checking the final barriers.
- CUDA warp uniformity analysis now collects possible writes once per entry point and reuses their paths during convergence checks.
- WGSL uses private storage for small, fixed workgroup arrays when a single compute invocation owns every access. Shared, atomic and address-sensitive operations retain workgroup storage.
- WGSL output uses a shared scalar for a one-element workgroup array accessed only at index zero. This preserves workgroup sharing and atomic operations while avoiding invalid Vulkan array decorations in Naga output.

### Fixed

- A buffer or texture that shares its name with a parameter of a function CrossTL adds, such as a buffer `b` in a program with 64-bit integers, no longer makes GLSL and WebGL output refuse the program.
- Helpers receiving several byte views into one local array now share the caller's packed storage and keep each pointer's byte offset, so writes through one view are visible through the others.
- CUDA, HIP and OpenCL C structures with `alignas`, `__align__` or `aligned` keep their size and offsets in kernel buffers on every target: the gaps that the alignment leaves are declared as members. HIP and OpenCL C programs with such structures were refused.
- A Metal function whose parameter is written as an array takes the address of an element, a longer array or a pointer, as in PyTorch's scatter and gather kernels. OpenCL C output still refuses it for `constant` memory. Rust output reads array sizes given by a named constant.
- A pointer to arrays (`const float (*rows)[4]`) can be a member of a CUDA or HIP structure. A member that points to a function is refused; the HIP reader left it out before, which moved the members behind it.
- OpenGL project output accepts an asserted index range up to 2^32 - 1 for a buffer that is read through a pointer to its start, like for the buffer itself.
- WGSL output reads an atomic with `atomicLoad` in the named members of a structure, HIP output accepts a kernel with a name such as `step`, and OpenCL C output compares a pointer with an array and passes read-only buffers to functions that follow the indices in them.
- Atomic operations whose result an index, a function argument or a loop uses, such as `list[atomicAdd(count, 1)] = item`, now translate to HLSL and Slang. Slang output no longer runs an atomic operation in a branch of `?:` or behind `&&` and `||` that is not taken.
- A Metal barrier in a branch that only some threads take, as in MLX's and candle's matrix-vector kernels, is reached by the whole workgroup in every other target. WGSL compilers refused it, and the other languages leave it undefined.
- `bfloat16` members of constant buffers and by-value kernel arguments are read from the bytes the host writes in SPIR-V and WGSL output, and translate to Metal.
- Lists of `bfloat16` values keep their values in HLSL output, which rounded each element to an integer. Constant arrays of `half` and `bfloat16` translate to GLSL, and a call finds the overload for `bfloat16_t` when its argument's type is spelled `bfloat`.
- `x < 0 ? 0 : x` of a Metal `bfloat` is translated to the targets without the type.
- Rust and Mojo sources now compare after `&`, `^` and `|`, as both languages define. `flags & 1 != 0` was read with C's precedence, as `flags & (1 != 0)`, and gave wrong results. Mojo's `not` now binds looser than a comparison, and `a == b == c` is read as a chain.
- The length of a buffer is an integer in CUDA and HIP output, also inside `min` and `clamp`, and Rust loops such as `for x in values.iter().take(n)` reach Metal, CUDA, HIP and OpenCL C.
- Buffers of CUDA, HIP, OpenCL C and Mojo kernels may be named like a word of CrossGL, such as `box`, `mesh` or `fn`, like a type of WGSL, such as `f32`, or like a function that another kernel calls.
- Kernels that use one argument name for different types, bfloat16 kernel arguments in Metal, CUDA functions called with a computed template argument, brace lists of structures with 64-bit members in WGSL, double arguments of functions such as `fmin` and `hypot`, variables called `loop`, and OpenCL C structures that hold a union translate now.
- Metal: a local reference to `results[i].thread_elements()`, a list that initializes an array of `simdgroup_matrix`, in a function or a class, and a program-scope `constant` integer as a template argument are read, as candle's kernels use them.
- Slang output accepts Metal helper functions whose parameters carry `[[simdgroup_index_in_threadgroup]]`.
- Metal: a static member initialized with a number in braces, and a function object called in an argument of another function object's call, are read. WGSL and Slang output choose between overloads for a `half` or `bfloat`, a structure and an integer as Metal does.
- Slang output shuffles 8-, 16- and 64-bit values between the lanes of a subgroup.
- WGSL output has the whole workgroup wait at a subgroup barrier that only some subgroups reach, and leaves out one that orders no memory.
- Metal: a structure with a reference to a `constant` or `device` argument is built from the argument's address, in every target that writes such members as pointers. They refused the program.
- WGSL and OpenCL C output write `return f();` in a function without a result as the call and a `return`.
- WGSL output calls overloads that return different types, one of them a 64-bit integer. It refused the program.
- Slang output reads a scalar constant buffer in `n < c ? n : c` as the number it holds, where slangc took the result for a vector.
- `on ? vector : 0.0f` repeats the number in every lane, which WGSL, GLSL and SPIR-V output did not write.
- CUDA and HIP programs that select a component of a vector with `(&v.x)[i]` translate to the targets without the address of a component.
- A `__constant__` variable and the plain arguments of a kernel without buffers no longer get the same binding in Metal and SPIR-V output.
- Constant tables can be passed to functions by value in CUDA, HIP and OpenCL C output, which refused them or did not compile.
- A Metal kernel reads the elements of `constant array<Light, 4>& lights`, and in HLSL output of `constant Light (&lights)[4]`, at the bytes the host wrote when `Light` has a `float3`. The members after the `float3` came from other bytes.
- Slang output of CrossGL keeps a pointer that is declared directly in a constant block, so the members after it stay in place. The pointer was left out and slangc rejected the shader.
- Program constants of structures with array members are written as initializers in HLSL and OpenCL C, also when the source names the members, and tuples in Rust's associated constants take their declared types.
- Integer constants that wrap, such as `3u - 100u` or a hash of known values, compile in Rust and WGSL output.
- Variables, functions and members named like a C++ keyword, such as `new` or `template`, are renamed in CUDA and HIP output.
- The shared binary32 `cbrt` helper preserves tiny inputs and corrections on devices that flush subnormal arithmetic to zero.
- CUDA and HIP imports can now copy four bytes from a fixed unsigned byte array into an unsigned 32-bit word with `memcpy`, including fields that start between word boundaries.
- CUDA and HIP templates specialized for an enumerator, such as `apply<Op::Add>`, are found by calls inside other templates.
- CUDA and HIP `atan2f` now preserves signed-zero quadrants, infinities and tiny angles on GLSL and SPIR-V. The shared binary32 approximation also improves DirectX accuracy near the former range-reduction boundary.
- CUDA and HIP input reads the module's variable where a function body declares it again with `extern __constant__`, `extern __device__` or `extern __managed__`. The declaration used to import as a second variable, so Metal output read an uninitialized local array. One that names no variable of the program is refused (#3658).
- CUDA and HIP output now use the destination type of a direct CrossGL `imageLoad` assignment to size reads, writes and byte offsets on an unformatted surface. CUDA also keeps a helper parameter’s texel format local to that function (#3920).
- CUDA output of `v * fmaxf(a, b)` with a program's own `float3` operators compiles; the call's type was unknown for about twenty library functions.
- CUDA to SPIR-V translation now follows fixed shared arrays returned through pointer output arguments of simple device helpers. Repeated calls keep the same workgroup storage.
- `std::min`, `std::abs`, `std::log2` and the other `std::` and `cuda::std::` functions of CUDA and HIP device code are translated like the functions without a namespace, and an unnamed function object can be called: `Plus<float>()(a, b)`.
- CUDA input now reads surfaces into typed pointers and uses the destination element size to convert byte offsets to texel coordinates.
- CUDA coverage now checks both warp-size probes against CUDA’s 32-thread warp on Vulkan devices with different subgroup sizes.
- DirectX software subgroup errors now identify the collective in the rejected statement through resolved helper calls and omit the operation when several sites are possible.
- `double third = 1.0 / 3.0;` in a CUDA, HIP, OpenCL, HLSL, Rust or Mojo program keeps all digits of a `double`. Every target computed the quotient in `float`. Slang output writes `double` constants with the suffix `lf`, without which slangc rounded them to `float`.
- HLSL output computes `floor`, `sqrt`, `length`, `isinf` and about 20 more functions of `double` operands in `double`. DXC converted the operands to `float` with a warning at most, or refused `dot`. SPIR-V output accepts eight of these functions that it refused.
- Enumerations as kernel arguments and in constant blocks translate to SPIR-V, WGSL, Slang and Rust. A file with a one-byte enumeration keeps all of its kernels, where all but the last one were lost.
- Enumerations in structures of constant blocks are written as integers, so the block has a layout in OpenCL C and every other target.
- A variable or argument named like a function that is called beside it, as `float max` beside `metal::max(max, 1.0f)`, gets another name in every target; GLSL output did so before. Compilers read the call as one of the variable.
- GLSL ES output of a desktop GLSL program with its own `#version` line starts from the lowest GLSL ES version and rises to the one it needs, so `float16_t` arithmetic is rounded there as in other inputs instead of being refused, and arrays of uniform blocks keep the `binding` of the source.
- GLSL output adds to a `double` atomically, and takes minima, maxima and exchanges of it, by comparing and exchanging its 64-bit word (`GL_NV_shader_atomic_int64`). It wrote `atomicAdd` on the double before, which no GLSL compiler accepts.
- GLSL output of several kernels of one file no longer declares, or refuses for its binding, a buffer of one kernel in the shader of another.
- GLSL ES and WebGL output compare with a texel offset in a shadow texture array through `textureGradOffset`, since they have no `textureOffset` for it.
- OpenGL output of a Metal fragment function that reads a colour attachment and has a constant sampler keeps `#version` as its first directive.
- GLSL output keeps runtime-sized texture arrays from Metal argument buffers and other sources when compiled for Vulkan. An array length inferred from a nonuniform index now applies only to OpenGL (#5941).
- `fmin` and `fmax` of a `float` and a `double` are computed as `double` in GLSL output, as in C++, instead of being refused.
- GLSL ES output of a conditional between two 8- or 16-bit integers of one type now compiles: `c ? uchar(a) : uchar(b)` was written as an `int` where a `uint` was needed.
- GLSL output knows the types of barycentric coordinates and of other extension variables, so `vec4(2 * gl_BaryCoordEXT.xy, 0, 1)` keeps both components. Enumerators and the elements of array constructors are converted to the type they are used as, which GLSL ES requires.
- GLSL output leaves out Metal argument buffer structures with pointer members that nothing uses, which no GLSL compiler accepts, and refuses a program that still uses one.
- GLSL kernels that widen a host-selected workgroup size to 64 bits, including CUDA reductions that advance a wide index by the block width, now validate on OpenGL and Vulkan 1.1.
- GLSL and GLSL ES now use `gl_InvocationID` for per-vertex tessellation control output writes through an unchanged integer copy, including Rust's unsigned invocation ID.
- GLSL: a program whose unsized array of buffers has no known length is refused for that reason, no longer for a pointer in another function.
- GLSL vertex shaders that write `gl_Layer`, `gl_ViewportIndex` or `gl_PrimitiveShadingRateEXT` translate to HLSL, Slang and Metal (Metal has no shading rate for a primitive). They were refused.
- Kernels that point into shared arrays of `half` numbers, such as MLX's quantized matrix products of float16, are translated to HLSL and GLSL again when the program names the type through an alias.
- A `float` in a brace list for a `half` is rounded to a half: SPIR-V and WGSL output kept its value in structures, and GLSL output in arrays.
- A helper function that is written once per buffer it reads keeps its parameters apart in each copy. With another kernel's buffer of the same name as a parameter, HLSL, Slang, SPIR-V and GLSL output read that buffer in every copy but the first, or was refused.
- Kernels of one file may take different buffers of one name and read them through shared functions in Metal and SPIR-V output.
- A CUDA or HIP kernel argument may have the name of a `__constant__` variable. HLSL and Metal output refused such a program, and GLSL output did not compile.
- A HIP kernel buffer parameter declared `float* __restrict__` keeps its no-alias promise in Metal output as `device float* __restrict`; the array storage parameter declaration dropped it, so only CUDA kernels carried it across.
- HLSL: threadgroup arrays of bytes take 16 bits per element, not 32, in kernels that would exceed the 32 KiB of groupshared memory that Direct3D allows (PyTorch's radix sort).
- HLSL output keeps C's results for operations on integers whose result becomes a float, for choices between operands of different types, and for `bool` operands compared or added as numbers.
- Preserve HLSL literal conversions in min, max, clamp and lerp with native 16-bit operands. Plain literals adopt the narrow type and explicitly wider operands retain their precision.
- HLSL fragment shaders now export one-word Rust sample masks through `SV_Coverage`, including early returns and helpers that update the mask.
- HLSL fragment shaders retain signed arithmetic on stencil output parameters and convert the final result to the unsigned `SV_StencilRef` required by DXIL.
- Keep sampled and writable texel buffers declared inside a shader stage in HLSL output. Their binding, element type and buffer-specific load and store operations survive translation.
- DirectX output indexes structured buffer elements so DXC can compile reads used directly in negations, switches and atomic operations to SPIR-V. A CrossGL `buffer_load` with an extra operand now reports the invalid argument count instead of silently discarding it.
- HLSL: a kernel's `constant uint4& sizes` no longer counts as a use of another kernel's buffer `sizes`, which was reported as conflicting registers (PyTorch's comparisons).
- WGSL and WebGL output reads a 64-bit integer that follows an odd number of 32-bit values in an HLSL constant buffer, or in a structure that one holds, from its own bytes. It was read 4 bytes too early.
- The memory behind the pointers of a CUDA or HIP kernel argument structure keeps the source's element layout, and the structure itself keeps its C offset among the arguments.
- The shared binary32 `hypot` helper keeps subnormal operands and results on devices that flush tiny arithmetic to zero.
- `pow` with an integer beside a float translates from CrossGL and Mojo to SPIR-V and Rust, and Rust output gives enumeration locals a first value.
- Isolated runtime failures keep their original reason and stack when worker cleanup also fails. Windows now stops and reaps the worker if the process tree utility times out.
- `crosstl shader.metal --backend metal` without `--output` stops with an error instead of replacing the input file with the translation. The same goes for every other language whose output extension is the input's.
- A structure named like a vector or matrix, such as `Vec3`, no longer becomes the target's own vector in WGSL, where its buffers had the wrong layout, or clashes with glam's in Rust.
- Kernels of one file that give one name to buffers of different types may pass them to a helper that reads them through a pointer, in HLSL and SPIR-V output, as the CUDA kernels of candle do. SPIR-V output also takes arguments of one name of which one is 8 or 16 bits wide. Both were refused.
- `inverse` in HLSL and Metal output returned the identity for a matrix with a determinant below 1e-8, as an object scaled to a thousandth has. It inverts every matrix now, with fewer operations for `mat4`, and HLSL output inverts matrices of `double` too.
- `simdgroup_load(m, &at(p, row, column), stride)`, with a function that returns a reference into a buffer, translates outside Metal, as in PyTorch's Cholesky factorization. It was refused.
- CUDA and HIP output knows the types of members read through a buffer, `rules->align * offset`, and calls the vector function for them.
- Metal argument buffers now use fresh structure names when a resource, function or helper parameter would hide the generated type.
- Metal kernels now accept 1D and 1D-array texture samples whose explicit level is a single-use float local initialized to zero, including Rust image samples with a named level operand.
- Metal output keeps the signed result and vector width of `findMSB` and `findLSB` in larger expressions. This fixes nested scans and WGSL `countLeadingZeros` on integer vectors.
- Metal evaluates side effects in the index of a GLSL buffer load once, even when loading a vector, matrix or structure takes several scalar reads.
- Metal evaluates a GLSL buffer subscript once when a write touches several components or updates one in place. It diagnoses assignments used as values when the store needs several statements.
- An address computed from an array of bytes with several summands, as `block->bits + 2 * column + row`, stays an address in Metal output; it was converted to `int` first, so three of llama.cpp's Metal files were refused.
- Metal helpers that take a buffer as `void*` and read or write another type at a byte offset (`*(device T*)((device char*)p + offset)`), as PyTorch's strided kernels do, translate to every target, also for `bfloat` values.
- A `bfloat` vector behind a cast pointer, read one lane at a time, translates to HLSL.
- Metal explicitly converts the real component when constructing a complex value from an integer, avoiding a narrowing error in aggregate initialization.
- Metal output now binds fixed and runtime arrays of GLSL uniform blocks and HLSL constant buffers through an argument buffer. Each descriptor points to its own read-only block with the source layout (#5881).
- Metal: a member such as `static constexpr constant T init = zero<T>(0)` of a structure template may call a template with `enable_if_t` constraints.
- Metal: `typename Op::pair_t` of a structure template's instance chooses the overload that takes a pair.
- Metal: a helper that calls templates with constraints is no longer written twice.
- Metal input that tests the type of an argument with an undeclared parameter, `Block<Pair<T>, N> b;`, is refused at once. The translation did not end.
- Metal fragment shaders export the first and only sample-mask word and signed stencil references as unsigned values while preserving the original parameter types for local calculations.
- Metal functions passed as template arguments, as in PyTorch's `index_reduce` kernels, no longer leave the program when only their name is used, a function pointer parameter may be called `Op`, and HLSL output accepts kernels whose buffers share a name but not a type.
- Function templates that a member of a template structure passes by name (`At<T>::bin(o, at, v, largest<T>)`) are instantiated.
- Metal files in which several hundred kernels call the same helpers with their own buffers, as PyTorch's scatter kernels do, translate to the targets that write pointers as indices.
- `atomic<ulong>` operations on a buffer of `long` values translate to HLSL, GLSL and SPIR-V: the buffer takes the type of the atomics when nothing else reads it.
- An array sized by the second constant of a declaration (`constexpr int LDA = BK + 8, LDB = BN + 8;`) is no longer taken for one of an unknown template parameter.
- Metal output deduces float when a generic helper receives the result of a floating-point math builtin such as `exp` on a bfloat scalar. This preserves the intermediate precision and avoids calling a bfloat specialization with a float argument.
- Metal input: `[[buffer(n)]]` on a parameter of an ordinary function, which Metal ignores, no longer turns the parameter into a buffer of its own. MLX's matrix-vector kernels, which pass moved pointers to such functions, now translate to GLSL, and such functions no longer stop WGSL output.
- Metal output now binds texture and sampler arrays that exceed the direct binding limits through an argument buffer. Each combined sampler keeps its own texture and sampler state, including in the 225-element Vulkan Samples shader (#5937).
- Metal: a call such as `min(i, 7u)` calls the standard library where the program declares a `min` of its own only in a namespace that the kernel does not use. CrossTL took that namesake, which refused the program or changed its result.
- Metal: a call of a library function such as `simd_shuffle_and_fill_up(x, 0.0f, 1)` is no longer refused where the program has an overload of that name for its own structures.
- Metal: `exp10`, `powr`, `acospi`, `asinpi`, `atanpi`, `atan2pi`, `tanpi` and about twenty other library functions have a type inside other calls, so `rint(exp10(digits) * x)` translates.
- A constant of the calling Metal function works as a template argument in front of deduced ones (`const int n = 3; scaled<n>(x)`), and `const` integers count as constants like `constexpr` ones.
- Metal's `for (T *p = a, *q = b; ...)` and `for (int i = 0, seen[2] = {3, 4}; ...)` declare each variable with its own type; before, all but the first lost their `*` or extents. HLSL and GLSL output also compare the pointer of a loop with its end. `sizeof(float[3])`, `alignof(T[N])` and `auto& e = m.thread_elements()` are read from Metal.
- Metal names for SIMD-group matrix types that a trait structure picks, and extents that are named constants, are read. With the fixes below PyTorch's `GroupedMM.metal`, `ScaledMM.metal` and `Quantized.metal` and llama.cpp's `mul_mv_mma.metal` translate to Metal.
- Local names for Metal's `bfloat` and 64-bit integer vectors, as `using V = bfloat4;`, are read.
- A sum of an integer and a pointer to a Metal structure with a conversion operator is an address; the operator was applied to the pointer.
- A Metal pointer cast keeps the address space of a pointer that a function returns.
- A static assertion can call a `constexpr` function with named constants of the calling function.
- Overloads of a template function that an argument contradicts, such as one that takes a vector where the call passes a number, are no longer chosen. PyTorch's `pos_from_thread_index` and MLX's `elem_to_loc` called one that Apple's compiler rejects.
- Metal input: members of a structure template that no `[[kernel, max_total_threads_per_threadgroup(n)]]` function uses are left out, as for `kernel`. MLX's convolution and matrix product kernels kept calls of functions that do not exist.
- Metal input: `Int<0>{}` added to a number is written as `0`. MLX's attention kernels got an initializer list there.
- Metal input: a combined comparison of values of a template type, `all((at >= 0) & (at < size))`, stays a vector. It was computed on numbers, which fails for vectors.
- Metal output: a call through a `visible_function_table` is refused. It was written as an aggregate of its arguments.
- `erf(x * M_SQRT1_2_F)` on `half` and `bfloat` computes in `float`, the type of the constant.
- GLSL output: `all`, `any` and `not` of comparisons that `&`, `|` or `^` combines take a boolean vector, not an integer one.
- Slang, SPIR-V and WGSL output: a `constant` reference to an enumeration no longer stops the translation with an internal error.
- Metal output: a template function that takes a value from a buffer (`T x` called with a `constant int&` or with `*p`) is written with a plain value parameter. It got `constant int x`, which Apple's compiler rejects, or a pointer.
- Metal output: members of an imageblock structure whose attachments an enumeration numbers keep `[[color(n)]]`. They got `[[attribute(n)]]`.
- Metal output: a program with a string literal writes pointers to characters in constant memory as `constant const char*`, the only kind that a literal converts to. PyTorch's `report_error` had no matching function.
- Metal output now passes textures, samplers and buffers through overloaded helpers even when only one overload uses them.
- Metal code that checks the alignment of a pointer (`(reinterpret_cast<ulong>(p) | reinterpret_cast<ulong>(q)) & 15`) translates to HLSL, GLSL, SPIR-V, Slang and WGSL: the last bits of the address are those of the byte offset into the buffer. Any other use of an address is refused; HLSL, GLSL and Slang output wrote a conversion that did not compile.
- HLSL output declares a buffer whose element is larger than Direct3D's 2048 bytes as `uint` words, with every member at the byte the source gives it. DXC rejected the structured buffer it wrote before.
- HLSL output passes an array of a constant structure to a helper that takes it by reference (`const constant array<uint, 2>&`).
- In Metal input, a function object may have parameters without a name (`uint /*index*/`), and `::metal::precise::sqrt` is never taken for a template of the program with that name.
- WGSL output writes `return f();` in a function without a value as a call and a `return`.
- `wanted ? pointer : nullptr` over memory of a constant structure, which PyTorch's pooling kernels pass to a helper, translates to targets without pointers when nothing compares the pointer with null.
- A Metal helper can set the pointers of its caller, or of its caller's structure, through a reference also in programs with several kernels and outside HLSL's own form for structures of pointers. PyTorch's `GroupedMM.metal` translates to HLSL.
- `device const float* thread& p`, the spelling Metal requires for a reference to a pointer, is read. It was refused as a parameter with two address spaces.
- `{}` for a pointer or a pointer member of a structure is a null pointer.
- A Metal helper that a structure of static functions calls only once a template names it, as `Pad::source(x)` in `near<Pad, T>` does, becomes a concrete function, so more of PyTorch's grid sampler reaches HLSL, GLSL and SPIR-V.
- A call of a Metal template whose arguments call other templates, `mix(at<Pad>(x), at<Pad>(y), t)`, finds its types.
- A function that only an explicit specialization calls stays in the program.
- A comment with the name of a library function, such as `floor(x/y), this`, no longer hides that function.
- A list in braces, as in `within({x, y}, size)`, takes the type that a later argument gives the Metal template.
- A Metal helper template no longer takes the `T` of its caller when its arguments have another type: `T(half_of(n, 2))` of an `int n` divided as `float` in HLSL, GLSL, SPIR-V and Slang, which gave wrong values.
- An integer constant takes the type of the other arguments of a Metal template: `ceil_div(rows, WIDTH)` of a `uint`.
- Types that a structure names by a condition or by another structure's alias, as PyTorch's reductions have for their accumulators, become concrete, also where a template's constraint compares enumerators or uses `>` in parentheses.
- An array extent such as `uint(1024) / 32` has a value.
- A Metal `device` reference to a structure that holds another structure twice (`Camera main; Camera shadows[3];`) is a buffer again. HLSL, GLSL, SPIR-V and WGSL output took it for a shader input.
- Metal: a function that returns a pointer parameter keeps the offset its caller passed. `same(values + 3)[1]` read `values[1]` in HLSL output and was refused in GLSL, SPIR-V and WGSL output.
- Metal: functions that return a pointer into constant memory (`constant float* row(...)`) are read at file scope, and Metal output no longer returns them as pointers into device memory.
- A threadgroup array whose size is a conversion, `threadgroup float shared[uint(1024) / LANES]`, can become a global where a program also reads its buffers as other types, so PyTorch's reductions reach HLSL and GLSL.
- A Metal structure that is specialized for both `char` and `int8_t` keeps the two apart, as C++ does.
- A member type of a specialized Metal structure can be `metal::vec<float, 2>`, not only `float2`.
- Metal kernels that include a shared header translate when an unused function of the header calls a template that no kernel uses, when a template of the header has the name of a library function it calls, when template arguments are deduced from both `long` and `int64_t`, and when an instantiation is named from the global scope (`::lib::kernel<float>`).
- HLSL output accepts a compound assignment to a `bfloat` element whose index is read from a buffer.
- Metal templates take an enumerator with a short name (`Init<Mode::MAX, T>`), and a call with one argument chooses `f(T)` over `f(T, Args...)`, on every target.
- Metal: `using Key = typename radix_bits<T>::type;` in a kernel template chooses the right `enable_if_t` helper in `last<Key>(…)`, also where `radix_bits` has specializations (PyTorch's sort).
- Metal static member lookups now select the same explicit struct specialization for equivalent integer spellings such as `int` and `int32_t`. This fixes invalid initializers in MLX slice updates.
- Metal's `array<device T*, N>` can be a local variable or a parameter: it could not be read before. As a buffer argument of a kernel, which Metal rejects, it gets an error that says so.
- Metal output of a function that changes its by-value copy of an array of pointers no longer changes the caller's array.
- Metal now resolves aliases of concrete structures when constructing a value, including Rust literals that name fields in a different order.
- Metal: `matrix<float, 3, 2>` is read as `float3x2`, also at the parameters of a function template. SPIR-V and GLSL output refused it.
- Metal: a call of a static member function is matched to its overloads through type aliases of other structures (`typedef typename Frag::frag_type frag_type;`), and `Tile<T>::Frag_t::add(a, b)` finds the function of the structure that the alias names. MLX's `fp_quantized.metal` is translated now.
- Metal: a template that CrossGL cannot carry no longer refuses a program that only calls another overload with a different number of arguments.
- Metal kernels and helpers now use one pointer type when a template names a scalar through both a typedef and its underlying type. This fixes MLX scatter updates for half and bfloat16.
- Character literals such as `'a'` and `'\n'` are written as their numbers. HLSL, GLSL and Metal output wrote them as strings, and SPIR-V output failed.
- Metal helpers that take a text (`constant char*`), such as PyTorch's error reports, translate to HLSL, GLSL, SPIR-V, Slang and WGSL.
- Metal kernels now keep a numeric threadgroup limit when a constexpr helper computes it from template arguments and global constants.
- Metal: a local of a structure type no longer gets the type of a member of another structure. It happened in some runs and not in others, for example in the constructors of MLX's `complex_t<half>`.
- Metal: a tuple in a function with pointers to arrays never gets the rewritten form of another one.
- A Metal buffer argument with `[[function_constant(flag)]]` and no `[[buffer(n)]]` takes the next free index, like an argument without attributes. WGSL and GLSL output named a value that nothing declared.
- `device const bfloat&` arguments are read from their buffer in WGSL, Slang and SPIR-V. WGSL and SPIR-V output declared them as stage inputs that a compute shader cannot have.
- A pointer passed to a `void*` parameter converts to it, as in C, where the program also casts that memory to other types. GLSL, HLSL, SPIR-V, WGSL and Slang refused such calls.
- Metal vertex entry points now return Rust clip distance arrays with the attribute on the array member and a copy of every element on every exit.
- WGSL and Rust output convert operands that they left mixed: the result of a texture lookup or `reverseBits` beside an integer, a literal that a 16-bit type does not hold, and enumerators as the labels of an integer `switch`. A CUDA texture no longer takes the binding of a `__constant__` variable.
- Mojo output retains AMD wait counters and scheduling groups on native round trips. A default wait no longer introduces an NVIDIA-only memory fence.
- Mojo input finds kernels that `enqueue_function[kernel, kernel]`, `enqueue_function_checked` and `compile_function` name.
- Mojo atomics whose old values are never read are written without memory barriers, which WGSL refuses in branches and loops that depend on the thread.
- Mojo output refuses `discard` instead of printing an undeclared name.
- Mojo `divmod` projections on `Float32` scalars and vectors now respect the rounded quotient and residual, including signed zeros and zero divisors (#2320, #2321).
- Mojo output compiles enumeration values that `?:` chooses between.
- Mojo output accepts several kernels whose buffers have the same binding when one of them reads a buffer as another type.
- Mojo output compares a literal on the left with a variable, as in `3 < n`, by giving the literal its type.
- Mojo output compiles comparisons whose left side is a literal, such as `0 == x`, and divides two integer literals as integers. OpenCL C output accepts truth values in shifts and sums, and passes read-only buffers to functions that call others with values.
- Mojo input knows the constants `pi`, `tau`, `e` and `log2e` of `std.math`.
- Mojo input now imports a `mut` parameter as `inout`. The convention was dropped, so `def bump(mut a: Float32)` became a function whose changes the caller never saw.
- Mojo input reads `UnsafePointer[Float32, mut=True]` as a buffer that the kernel writes.
- `Float32.MAX_FINITE`, `Int32.MIN` and the other limits of Mojo's number types get their values; most targets were given the Mojo name before.
- Mojo output returns the `out` parameters of vertex and fragment stages in a structure.
- Mojo kernel arguments now keep a scalar immediately after a three-lane SIMD field when translated to HLSL and SPIR-V.
- Mojo imports now preserve the element type of relaxed atomic loads and fetches assigned to unannotated locals, allowing their results to reach GLSL, GLSL ES, HLSL and Metal (#5406, #5407, #5408, #5409).
- Mojo output compiles `step` of a vector and a constant, and `refract` of two-component vectors.
- Mojo `warp.match_all` with an explicit `UInt32` mask now compares the low ballot words on wider waves while evaluating its key once (#2320, #2321).
- CUDA lambdas named like a member of a structure, kernel arguments of a type that a `typedef` names in HLSL, Rust output of templates that mix their type with numbers, and an enumerator called `None` in WGSL translate now. WGSL output refused some programs that write an image and call a function with a computed argument.
- Double-precision `nextafter` steps by one representable value in HLSL, GLSL, SPIR-V and Slang even when the device treats subnormals as zero in comparisons.
- A function that asks whether a buffer it was given is null gets the answer from the kernel, which reads it from the constant the host sets. Such a function took every buffer for a bound one, or was refused.
- CUDA and HIP templates with number parameters, `template <int BINS>`, are written once for each value, so the parameter keeps its type. Rust and Mojo output did not compile.
- OpenCL C output reads each `bool` in constant memory from one byte, as in `__constant__ bool on` or a structure behind a Metal `constant` reference, because the hosts of CUDA, HIP and Metal store it that way. For CUDA and HIP it read 32 bits before.
- OpenCL C round trips now keep sequential consistency for the default atomic operations. They also preserve atomic initialization, flag types and the expected value written back by a failed compare and exchange.
- OpenCL C output now uses relaxed device-scope operations for 32-bit integers in global buffers, preserving atomicity across workgroups. These operations require device-scope atomics on OpenCL C 3.0 devices.
- Constants of an enumeration in OpenCL C's compound literals and in `select` are read as integers, and OpenCL C output copies an array into a structure's member element by element, as C requires.
- OpenCL C round trips preserve the host's dimensions, offsets and work-item queries, including device-width IDs above 32 bits. CrossGL can now call all eleven work-item functions on OpenCL C output.
- OpenCL C output now preserves device-scoped buffer fences and synchronizes reads of storage images after Rust and CrossGL workgroup barriers. These operations require device-scope atomics on OpenCL C 3.0. A standalone device fence that must order read-write images now gives a diagnostic.
- OpenCL C output declares samplers that a function fixes, `const sampler_t s = CLK_...;`. They were refused before.
- Keep OpenCL C native, half and fast math calls when translating back to OpenCL C, and preserve the separate rounding choices of `mad` and `fma`.
- OpenCL C work-item fences retain the original named flags, memory order and scope when translated directly or through CrossGL.
- OpenCL C output computes `long` with `uint` or `uchar` operands in 64 bits. The signed operand was narrowed before.
- OpenCL C round trips preserve prefetch hints, query the device's actual fence flags and retain conversions on derived pointers to global, local and private memory.
- OpenCL C's `as_uint` and other overloaded functions accept the result of an image read or an atomic function, as in `as_uint(read_imagef(image, p).x)`.
- OpenCL C output reads a texture through the sampler that the program passes beside it.
- OpenCL C round trips preserve explicit `size_t` casts at the device's address width, including the length calculation in the OpenCL SDK reduction kernel.
- Use the number of work-items in the required one-item group when checking OpenCL C subgroup-size translations on Vulkan. This corrects comparisons against the device’s nominal subgroup width.
- OpenCL C output no longer defines empty non-void functions for unused helper prototypes. Calls to unresolved helpers still report a diagnostic.
- OpenCL C input reads `vload4(i, (__global uint*)p)` and `vstore4` through a pointer to another type, and knows the type of `as_uint(x) & 0x7fffffff` and of calls such as `fmax(x, 1.0f)` inside `as_float`. SPIR-V output passes `tile + i` of workgroup structures to helpers.
- Fragment shaders with rasterizer-ordered resources that return early translate to GLSL and SPIR-V: the critical section is opened and closed around a call of the shader's body.
- The coverage matrix now records which probes ran and why others could not run. Totals follow the probes retained when the language rows change.
- CUDA, HIP and OpenCL C output reads parameter structures such as `params->grid` where the target lays them out differently, and a local that has the name of such a buffer no longer stops the translation.
- Metal and SPIR-V output of a Rust module accept a uniform buffer of the graphics pipeline and a storage buffer of a compute shader with the same binding, since no pipeline takes both.
- A Metal structure may hold an array of pointers into buffers, as the loaders of MLX's 3D convolution do, in HLSL, GLSL, SPIR-V, WGSL, Slang and Rust output. A function may move those pointers and copy the array. They were refused.
- SPIR-V output reads the right elements through a buffer pointer that a loop moves; it read the first one every time. HLSL and GLSL output write `*p++ = value` and `*p += value`, and HLSL output steps pointers into local arrays and subtracts pointers.
- A pointer variable or an array of pointers that points into three or more buffers reads each of them. HLSL, GLSL and SPIR-V output read the second buffer in place of the later ones.
- SPIR-V output accepts a pointer variable that is given another buffer.
- GLSL and SPIR-V keep the intermediate rounding steps in the portable `sinpi` and `cospi` polynomials, restoring one-ulp accuracy for scalar and vector calls on Mesa.
- About 20 more of PyTorch's Metal kernel files translate to valid WGSL and 14 more to valid Slang.
- `constant array<T, N>&` and `constant T (&)[N]` arguments of Metal kernels are read with the stride of the host's data in OpenGL, SPIR-V, WGSL and Slang; elements other than the first had wrong values.
- Slang output keeps the parentheses of `a + (b + c)` and `a * (b * c)`: floating-point results depend on the order.
- Slang output keeps `precise` arithmetic exact when its result passes through a bit cast.
- Metal member functions may name a parameter or a local variable `self`; it was mistaken for the object.
- An `operator[]` of a Metal structure is written once when member functions are lowered in several rounds.
- The value of `++` and `--` on 64-bit integers, and `bool` members of unions, are right in WGSL and other targets without these types in memory.
- Metal pointers into constant blocks, `&array[0]` passed to an array parameter, and constant pointers passed to parameters such as `constant long strides[3]` translate to targets without pointers.
- MLX's `arange`, `arg_reduce`, `binary_two`, `copy` and FFT kernels translate to valid WGSL and Slang: comparisons and compound assignments of `bool` values, complex numbers that a template converts to a number, functions overloaded for `long` and `ulong`, and Clang's `__builtin_ctz`, `__builtin_clz` and `__builtin_popcount`.
- WGSL output reads a shared value behind a barrier with `workgroupUniformLoad`, so that it may decide a later loop or branch with a barrier. An early return before barriers in a loop whose count is a function constant is allowed as well.
- A structure template that no code uses no longer stops a translation with "type is not declared".
- Rust and Mojo output now store a buffer of structures such as `struct { float3 a; float b; uchar c; }` from CUDA, HIP, Metal and HLSL as 32-bit words when the target cannot reproduce the structure's layout and it holds 8-, 16- or 64-bit values. Such programs were refused.
- GLSL and SPIR-V output now keep the result of HLSL and Slang `ReportHit` calls in scope for later uses and allow the call in assignments. Conditional and compound expressions that could copy the wrong attributes now produce a diagnostic.
- Aliases of texture, image and sampler types are resolved for Metal, HLSL and GLSL output, which printed the undeclared alias.
- Run runtime-array length comparisons with both storage buffers live. Each shader now stores the input buffer's length in the output, so a discarded input can no longer prevent a device comparison.
- Rust input and output now preserve acceleration structures constructed from a `u64` device address or a pair of `u32` words, including handles passed to inline ray queries. Local handles remain valid when a block or branch assigns them after declaration or a nested declaration hides them.
- Rust coverage now checks both device-address constructors in a ray query and records a compile-only result because the probe addresses are synthetic.
- Preserve the element count and byte stride of structured buffers in Rust output. HLSL float3 elements keep their packed 12-byte stride, while default Slang float3 buffers keep the 16-byte std430 stride.
- Rust ray shaders can use a runtime index with `CallShader` and pass their incoming payload as callable data. Preserve changes made by the callable shader when it returns.
- Rust input preserves the level-of-detail bias of depth comparisons, including projective samples. HLSL emits SampleCmpBias and WGSL reports that it cannot carry the bias.
- Rust input translates `spirv_std::debug_printf!` and `spirv_std::debug_printfln!` into CrossGL `printf` calls with their format strings and argument expressions.
- Rust output preserves the level-of-detail bias of depth comparisons, including projective coordinates and 1D-array textures.
- The last arm of a Rust `match` that gives a value is written as `default`, so functions return on every path in Slang, Rust and Mojo output.
- Rust input keeps cube roots finite across the binary32 range, including the largest finite values and subnormals. `exp_m1` also preserves negative zero, and `ln_1p` retains tiny inputs that would lose precision when halved.
- Rust output now supports `demote_to_helper_invocation()` in fragment shaders, keeping the invocation active as a helper for subsequent derivatives. Explicit `discard` still terminates the invocation.
- Rust output infers local types from each generic call’s arguments, including Mojo SIMD results and structures containing generic values.
- Rust geometry shaders keep their storage buffers and descriptor bindings alongside the primitive layouts when translated through CrossGL.
- Rust input now lowers glam matrix `try_inverse` and preserves the success flag independently of the returned matrix. It also matches `inverse_or_zero` for overflowing determinants and non-finite inverses.
- Rust input keeps a saved glam `col_mut` reference attached to its original matrix column even when the index changes. Reassigning a mutable reference now reports an unsupported operation.
- Rust input now preserves glam identity defaults for matrices and quaternions, including fields and arrays in derived defaults. Explicit zero matrices and ordinary vector defaults remain zero.
- Rust input now preserves glam vector, quaternion and matrix writes to mutable storage slices and fixed-size arrays. It evaluates the source once and leaves trailing elements unchanged.
- In Rust sources, `let (a, b) = …` that hides variables its own value reads, and a `let` in an inner block that hides an already hidden variable, no longer read the new variable too early or declare a name twice.
- A Rust pattern that hides the value it takes apart, `if let Some(x) = x` or `match v { v if v < 0.5 => … }`, read the new, empty variable in C-like targets.
- Rust input keeps the type of a local that hides another (`let l = l / d;`), reads buffers that hold one number or vector, pushes vectors and arrays in a block.
- Rust output uses 32-bit float levels and gradients when sampling a 1D texture array. This fixes a rust-gpu validation error for literal levels such as zero. Texel fetches keep their integer levels.
- Rust input keeps a sampled `Image!` separate from its `Sampler`. Two images that use the same sampler now keep all three bindings when their GLSL output is compiled for Vulkan (#5939).
- Preserve non-uniform texture and sampler selection when importing rust-gpu shaders with descriptor indexing capabilities. Exercise both translation directions with a native probe that selects a texture from each invocation's input.
- Rust input reads `use core::f32::consts;`, alone and in a group, so `consts::PI` is its value. A `const` or `static` in a function hides an imported constant with its name in its whole block, also above its declaration, and is written at the start of the block; the imported value was written before. Two blocks can each have a constant with the same name, also as an array length, and a block whose value is such a constant has its type; the output did not compile before, or read the wrong constant. `i32::MIN` is an `int` in every target, where GLSL output wrote a 64-bit literal that needs `GL_ARB_gpu_shader_int64`.
- Import typed rust-gpu inline SPIR-V buffer fetches and explicit-LOD texture samples with named inputs and one result store. Other instruction sequences still produce an inline assembly diagnostic.
- Rust input reads the items of `mod name { … }` with their paths, imports and re-used names. They were left out without a message.
- Rust input now translates `Float::integer_decode` for `f32` and `f64`, preserving the significand, exponent and sign in tuple patterns and field accesses.
- A Rust local that starts as `None` takes its type from what it is assigned later, and `n.min(16)` with an unsigned `n` translates to Rust.
- Keep the promoted precision of Rust built-ins such as lerp and max when half and wider values are mixed. Convert half values to integers through exact f32 widening so rust-gpu can compile scalar and vector casts.
- Literals such as `3u8` keep their type in Rust input, and 64-bit locals of Rust shaders translate to WGSL.
- Keep non-uniform selection of sampled textures in Rust output, including Metal argument buffers and HLSL descriptor arrays. Only shaders using the marked indices request non-uniform sampling capabilities.
- Rust traits implemented for numbers and vectors, `u32::from(flag)` and `value.into()` with a written type are translated.
- Translate Slang `ReportHitOptix` to Rust intersection shaders, returning the acceptance result and preserving up to eight signed or unsigned 32-bit hit attributes in order. Empty reports need no dummy hit attribute.
- A Rust file whose compute and graphics entry points use the same binding numbers translates to WGSL and Rust, and `Self::helper()` in a trait implementation finds the functions of the type.
- Translate candidate and committed object-to-world and world-to-object matrices to Rust, preserving HLSL row orientation, products and dynamic column indexing.
- Rust's `[x; N]` with a named or computed length sets every element. Only the first one was written before, and a length that is not known is now refused.
- Rust intersection shaders now report HLSL triangle hit attributes through the same two-component barycentric value used by hit shaders.
- Preserve constant texel offsets when translating texture samples to Rust, including biased samples, explicit levels and gradients on 1D, 2D and 3D textures and their supported array forms.
- Rust input now preserves per-component saturation in glam integer vector addition, subtraction and multiplication, including signed and unsigned overflow.
- A uniform that the vertex and fragment stages of a program share no longer stops Rust output, and `SampledImage<Image2d>` is read as a combined sampler.
- Rust output for Slang functions constrained by `IArithmetic` uses `Copy` and the Rust operator traits required by the function body. A user-defined `IArithmetic` trait retains its name and methods.
- The rust-gpu coverage compiler now enables the SPIR-V capability required to query sample counts on multisampled storage images.
- Rust output reads a constant block from words when a vector in it crosses a multiple of 16 bytes, which spirv-val refused.
- Rust shaders can append to and consume from HLSL structured buffers and use `IncrementCounter` and `DecrementCounter`. Bind each counter as its own writable `uint` storage buffer at the generated binding.
- Rust output uses a constant zero coordinate for Vulkan input attachments, so subpass reads validate even without optimization. Rust input recognizes the corresponding typed inline image read.
- Decorate tessellation level inputs and outputs with Patch in rust-gpu shaders so Vulkan accepts the interface, and preserve the levels when importing the generated Rust.
- Rust input knows the type of a sampled or read texel, so `image.sample(…).truncate()` translates, and `Self::Variant` names the enumeration's own variant.
- Translate HLSL and Slang typed storage texel buffers to Rust even when the source format is unspecified. Preserve the buffer length and both the width and layer count of 1D storage texture arrays in size queries.
- Rust input now translates `Vec4::from(v.to_array())` and `Vec4::from_array(m.to_cols_array_2d()[0])`, and the same for the other glam vectors and for `from_slice`. The importer used to refuse an array taken from a vector, and one taken from a matrix column unless `from` read it.
- Broadcast scalar assignments to vector members in Rust output. A scalar written to a ray origin or direction is converted to the component type and evaluated once.
- Rust output selects the components of a `Vec4` by a mask, as `select(a, b, a < b)` of OpenCL C does.
- Rust output shifts a vector by a literal of the type of its lanes. rust-gpu built an invalid module from `UVec4 >> 1i32`.
- HLSL output declares a constant block or push constants that several stages share once. DXC reported ambiguous member names.
- Integer arguments of single-precision functions of CUDA and HIP, such as `hypotf(i, 2)` and `powf(i, 2)`, become `float`. Most targets refused them or did not compile.
- CUDA and HIP output of `fminf(x, 1)` stays a `float` function, and calls such as `erff(x * M_SQRT1_2)` inside a structure's functions are computed in `float`.
- The sized names of 32- and 64-bit types, such as `float32_t`, `i32vec2` and `f64vec3`, translate to every target that has the type, and WGSL output reads buffers of `float16_t`. Most targets refused them.
- Slang output adds an 8- or 16-bit integer and a `float` read from the words of a buffer as `float`. `(*(short*)p + *(float*)(p + 4)) + 1` lost the fraction.
- GLSL `fwidthFine` and `fwidthCoarse` now keep their derivative modes in Slang output, including the compute workgroup size checks.
- Slang input preserves the typed payload and interface methods of a dynamic object with a single known implementation at type ID zero. Unknown linker IDs and mismatched layouts now produce a diagnostic.
- Slang keeps fragment outputs as output parameters when the shader returns early, preserving writes on every exit path.
- Slang output keeps coherent and volatile access on numbered entry buffers declared at module scope, including Metal kernel parameters.
- Slang input now folds each generic specialization's conditional branches independently, preventing unreachable static assertions from failing translation.
- Slang input now preserves signed and unsigned integer `InterlockedCompareStoreFloatBitwise` calls as atomic compare-exchanges on buffers, shared variables and storage textures.
- Fragment shaders imported from Slang now read `SV_PointCoord` as point coordinates in GLSL, GLSL ES, WebGL, SPIR-V, Rust and Metal output.
- Slang output now maps one-word Rust sample-mask arrays to scalar SV_Coverage inputs and outputs and writes the mask on early returns.
- Slang reads a single signed or unsigned SPIR-V fragment sample-mask word through `SV_Coverage`, keeping the declared array type for helpers.
- SPIR-V: a Metal buffer whose contents are an array, such as `constant array<float4, 3>&`, takes one buffer index. Two in neighbouring buffers were refused.
- SPIR-V imports keep array lengths linked to specialization constants and expressions, including in modules without debug names.
- SPIR-V output now evaluates side effects in extra arguments to inlined storage-buffer helpers in call order, instead of rejecting the call (#1562).
- Vulkan coverage runs now use each native SPIR-V module's declared version independently of its translation and validate modern Slang workgroup-size specializations with Vulkan 1.3.
- Shaders that read `gl_DeviceIndex` and come from SPIR-V are refused by WGSL, Metal, CUDA and HIP output, which have no such value, and Slang output reads it. These targets declared a variable that nothing writes, so the shader read zero.
- SPIR-V output keeps user variables and structures whose names resemble the results of `frexp`, `modf` or `textureResidency`. Assigning their second results no longer needs a temporary store and reload.
- Several CUDA or HIP kernels that keep pointers in structures translate to one SPIR-V module, instead of being refused for sharing a binding.
- SPIR-V output copied a by-value parameter to a variable inside the branch or loop that first needed its address, so the other branch read undefined values. The copy now stands at the start of the function.
- Ray payloads that share a debug name in a SPIR-V module, as slangc writes one for every trace, no longer become one variable.
- A Slang shader's `RaytracingAccelerationStructure` translates to GLSL.
- SPIR-V output now evaluates a returned void call once and emits `OpReturn` without using the call's void result as a value.
- SPIR-V output now loads a Rust fragment shader's unsigned sample mask through the declared signed input type and preserves the bits of each word.
- The SPIR-V reader reports incomplete assembly instructions with their opcode, line number and operand count. Missing operands could previously trigger internal errors while reading names, entry points, variables and function bodies.
- SPIR-V compute entries with different workgroup sizes now pass their own size to shared helpers that read `gl_WorkGroupSize`, including through nested calls.
- HLSL output no longer refuses a template that calls overloads for `unsigned` and `unsigned char` in a program whose functions take pointers, as candle's `relu_fwd` does.
- Generic functions compute `half` values with the rounding of 16 bits in SPIR-V and WGSL output, and call the 64-bit functions of `double` values in HLSL, GLSL, SPIR-V and Slang output. In CUDA and HIP input, a function that is not generic is preferred to a template when its parameters fit exactly, and overloads for integers of 8 and 16 bits are told apart in SPIR-V, WGSL and HLSL output, also in templates.
- A literal converted to `double`, as in `(double)0.1`, keeps its digits in Slang, CUDA, HIP and OpenCL output.
- Metal, DirectX, Slang, WGSL, and Mojo output now refuse calls to undeclared __-prefixed functions instead of emitting undefined references, while still allowing declared __-prefixed functions and known built-ins.
- `v.b.x ^= 1` and `v.b.x++` on a `uchar4` member of a union translate to HLSL, GLSL, Slang, Rust and Mojo, which refused them.
- Copying a CUDA or HIP host structure no longer creates a buffer for an unread pointer. Its bytes and the binding positions of following pointers are preserved.
- An OpenCL C file with a pixel-coordinate sampler translates also when a kernel, or the whole file, does not read through it.
- HLSL and Slang output unrolls a loop that a Metal or CUDA program marks only while its copies stay small. Since 3.10.0 it unrolled all of them, which made MLX's matrix kernels larger in DXIL and slower to compile.
- GLSL and GLSL ES output now accept an implicit texture sample whose texture array index differs between invocations in vertex, geometry, tessellation, compute and ray tracing shaders. It was refused there because its gradients exist in fragment shaders only.
- CUDA and HIP output writes bit operations between whole vectors, such as `(a ^ (a << 2)) & b`, as functions, since those languages have no such operators for their vector types.
- CUDA and HIP input reads comparisons of vector members, such as `(q).w < (q).z ? a : b > (c)`, as comparisons.
- CUDA output multiplies a vector by a scalar that the kernel takes by reference, `v * scale` with `constant float& scale` in Metal, with a function, since CUDA's vector types have no operators.
- Pointer lowering now keeps byte offsets when a typed pointer initializes or updates a local `void*`, including CUDA kernels that first offset a pointer and then read or write a different element type.
- Buffers declared `volatile` that only atomic functions use translate from OpenCL C, CUDA and HIP to every target, and OpenCL C output keeps `volatile` where a kernel waits for a value.
- CUDA warp shuffles, votes and reductions in a branch that only some threads take, as `if (threadIdx.x < 32)`, or in a device function that returns early translate to every target; the other threads wait and do not count. Refused before.
- Device functions with CUDA warp functions may take any pointer, as in `sum(values + n)`, and loops around a warp function may run as often as a function of constants says. Refused before.
- Warp votes and reductions no longer count threads that returned earlier.
- WGSL output no longer reserves a binding for a constant table that it writes as a `const`, so the table does not clash with a buffer of the same number.
- WGSL output preserves `@invariant` on vertex position output parameters when moving them into a return structure.
- WGSL output gives a buffer with atomic updates a copy of its structure, so a read-only buffer, a local or a parameter can have the same structure. Such programs, like a GPU hash table and its list of new entries, were refused.
- `mix` and `smoothstep` of plain numbers have a type in WGSL output. naga refused them.
- The WGSL importer now reports the source line for malformed resource attributes, address spaces and texture argument lists. Incomplete texture calls could previously raise an internal indexing error.
- WGSL output reads a literal `gl_WorkGroupSize` index directly from its dimension. This keeps the pipeline override live and avoids a Naga failure when compiling specialized SPIR-V workgroup sizes.
- WGSL accepts several Metal kernels in a file whose threadgroup arguments have the same name, where one reads its memory through a pointer of another type.
- WGSL and WebGL output writes operations on a 64-bit integer read straight from the structure that a function returns, as in `s.Load<Item>(16).key >> 32`, on its two words. WebGL output does so for one whose type a `typedef` names. The high word was lost, or the output did not compile.
- WGSL output, and GLSL ES output with it, takes a `switch` label past the range of an `int`, such as 4294967295 for a `uint` selector. WebGL output takes a `switch` on a 64-bit integer.
- Parallel project translation on Windows can now build its artifact matrix while another worker replaces an output. A transient NTFS deletion path no longer interrupts the worker.
- A local variable with the name of another kernel's workgroup memory is no longer taken for it in DirectX and Rust output, and Rust output accepts pushed structures with arrays of scalars.
- Rust and OpenCL C output now pass shared variables to `workgroupUniformLoad` helpers by reference, so every invocation reads the same value between the two workgroup barriers.
- A function that takes a read-only buffer can be called with a writable one in HLSL and Slang output. It gets a copy for writable buffers: the compilers have no conversion between the two.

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

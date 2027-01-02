# ADR 0003: Measure backend coverage in CI and retire the hand-maintained support matrix

- Status: accepted
- Date: 2026-10-19
- Scope: `support/`, the support and CI bookkeeping scripts in `tools/`, their tests and workflows, the new
  `tools/coverage/` package, the README coverage figure and the issues that track backend gaps

## Context

The support matrix is maintained by hand. `support/features.json` (2.4 MB) and `support/backends.json` list what
each backend is said to support, and `tools/support_matrix.py` regenerates `support/generated/support-matrix.json`
and `docs/source/support-matrix.rst` from them. A contributor who adds a feature has to edit the catalog and rerun
the generator, and CI fails until they do. Nothing in that loop runs the backend's own validator, so a row can say
"supported" for output that `glslang`, DXC or `spirv-val` would reject.

Around the matrix sits about 600 KB of bookkeeping: `tools/ci_coverage.py` (145 KB), `tools/sync_support_issues.py`
(127 KB), `tools/support_ci_summary.py` (124 KB), `tools/support_signals.py` (78 KB), `tools/support_matrix.py`
(61 KB) and `tools/sync_pr_issue_links.py` (59 KB), with roughly 690 KB of tests. `support-issue-sync.yml` ran
hourly and opened 39 `[Support Signals]` and `[Support Matrix]` issues that nobody works from. The matrix does not
say how far each backend is from complete, which is the question users and contributors ask.

## Decision

### 1. A backend is a language and a direction

Output is CrossGL to the target through `crosstl.translate(..., backend=...)`. Input is native source to CrossGL
through the source importers. The first languages are GLSL, HLSL, Metal, SPIR-V and WGSL; CUDA, HIP, Slang, Rust,
Mojo and OpenCL C follow. A direction without probes is reported as "not measured".

### 2. Feature lists come from pinned upstream sources

| Language | Source, pinned by commit and SHA-256 in `tools/coverage/upstream.py` |
|---|---|
| SPIR-V | KhronosGroup/SPIRV-Headers: `extinst.glsl.std.450.grammar.json`, and the instructions of `spirv.core.grammar.json` that a GLSL built-in function compiles to, including the non-uniform instructions that the GLSL subgroup extensions below map their functions to |
| HLSL | microsoft/DirectXShaderCompiler: `utils/hct/gen_intrin_main.txt` |
| GLSL | KhronosGroup/GLSL: `chapters/builtinfunctions.adoc` of the GLSL 4.60 specification, and the subgroup functions of `GL_KHR_shader_subgroup`, `GL_KHR_shader_subgroup_rotate`, `GL_EXT_shader_quad_control` and `GL_NV_shader_subgroup_partitioned` (`extensions/`), the extensions whose functions compile to SPIR-V's non-uniform instructions |
| WGSL | google/dawn: Tint's `src/tint/lang/wgsl/wgsl.def` |
| Metal | The standard-library headers of Apple's Metal toolchain, read once by a script in the repository into `metal.txt`, which records the toolchain and language version |
| CUDA | llvm/llvm-project: clang's `__clang_cuda_math.h`, `__clang_cuda_device_functions.h` and `__clang_cuda_intrinsics.h`, the last read as a compile for the architecture nvcc validates the probes for |
| HIP | llvm/llvm-project: clang's `__clang_hip_math.h`; ROCm/clr: `amd_hip_atomic.h`, `amd_device_functions.h` and `amd_warp_functions.h`, at the versions of the hipcc that validates the probes |
| Slang | shader-slang/slang: the core module sources `hlsl.meta.slang` and `core.meta.slang` of the slangc release that validates the probes; the global functions of their public sections |
| Mojo | modular/modular: the `std.math` and `std.bit` modules of the Mojo release that validates the probes, limited to the functions their `__init__.mojo` files export, and, at the same tag, the warp functions of MAX's `max.gpu.primitives.warp` and the synchronization functions `max.gpu.sync` exports |
| OpenCL C | llvm/llvm-project: clang's `opencl-c.h`, plus the `as_type` operators and `printf` of `opencl-c-base.h`, the pipe, device-side enqueue and address-space built-ins of `Builtins.def` and the `vec_step` operator of `TokenKinds.def`, at the release of the clang that validates the probes; vendor extensions are left out |
| Rust | Rust-GPU/rust-gpu: the `spirv_std::arch` modules, the `spirv_std::float` packing functions and the `Image` (with each image operand of its `ImageWithMethods` forms), `SampledImage`, `ByteAddressableBuffer`, `RuntimeArray`, `RayQuery` and `AccelerationStructure` methods and the `debug_printf` macros of the release that validates the probes; the `num_traits::Float` trait and the methods of glam's vectors, matrices and quaternions, each method name once per family, at the versions its lock file resolves |

Apple publishes the Metal specification only as a PDF, so Metal is the one list kept in the repository; it changes
only when the script is rerun for a newer toolchain. Language-level categories are added on top of built-ins: types,
control flow, operators, resources, compute (shared memory, barriers, atomics, subgroups) and stages. CI fetches the
sources at their pinned commits, checks their digests and caches them. No feature list is written by hand.

### 3. Each feature is checked by the target's reference validator

For every feature the engine generates a minimal probe, in CrossGL for output and in the source language for input.
The SPIR-V input probe is the module glslang compiles from GLSL. Where GLSL cannot express a construct,
DXC compiles the HLSL probe or slangc compiles its Slang equivalent.
It translates the probe and validates the result with `glslangValidator` (GLSL), DXC (HLSL), `spirv-val`
(SPIR-V), naga or Tint (WGSL), `xcrun metal` on a macOS runner (Metal), nvcc (CUDA), hipcc (HIP), slangc
compiling to SPIR-V, or to HLSL that DXC checks for a function SPIR-V lacks or slangc cannot write as valid SPIR-V,
or to CUDA that nvcc checks for a function SPIR-V and HLSL lack (Slang), the Mojo compiler with MAX's GPU package (Mojo),
rustc with the rust-gpu backend (Rust) or clang for its SPIR target (OpenCL C); none of them needs a GPU to compile.
Input probes are validated by emitting the imported CrossGL back to the source language. Clang 18 checks OpenCL C 3.0 for SPIR
on both the native round trip and the separate CrossGL output probes. Older reports checked OpenCL C input by
translating to HLSL. The OpenCL C to HLSL cell now measures that translation separately with DXC.

The Mojo coverage job also runs selected host tests with the pinned compiler. For boolean
vectors it appends one CPU caller to a complete translated module and checks its results
against the expected truth tables. This covers the generated signatures, scalar broadcasts
and reductions over the logical lanes of padded vectors. These CPU checks give no GPU
execution credit. Run them with `CROSSTL_COVERAGE_MOJO=/path/to/mojo python -m tools.coverage.mojo_native`.

The SPIR-V to Metal cell builds the GLSL inputs locally. When DXC or slangc is absent on macOS,
it can reuse the original assembly from a supported Linux compute input. For scheduled and manual
matrix runs, Linux checks these few inputs before measuring its full row. The Metal worker can
retrieve them independently of when the coverage branch is updated. It retries once after a minute
if Linux starts later. Only a complete set from the same run, attempt and checkout can be used.
If neither download provides a verified set, the published inputs must pass the same source,
recipe and module checks. Neither transfer supplies a verdict. The published input row
keeps at most 16 modules of up to 16 KiB each. A digest binds each module to the current probe source,
entry point, compiler version and lowering recipe. The recipe includes the compiler installers,
lowering and validation code, and the workflow settings for both hosts. After resolving YAML aliases,
the fingerprint excludes independent compute, Rust and Direct3D jobs and the test names in two
standalone Linux readback checks. Changes to flags, commands and environments still invalidate the
input. Older records and checkouts without PyYAML require an exact workflow match.
The worker checks the compute entry point and runs
`spirv-as` and `spirv-val` again. Missing or mismatched inputs stay untested. The worker translates the
module afresh and checks the result with `xcrun metal`. This cell measures compilation only.
Slang's eight OptiX traversal queries need the SDK headers in addition to slangc and nvcc. The Linux
coverage job checks both translation directions with the [pinned OptiX 9.1.0 headers](https://github.com/NVIDIA/optix-dev/tree/f1f6dd803f3159992d248178f6e09421c6eb8b6d)
in the runner's temporary directory. To check them locally with a licensed copy of the SDK,
set `CROSSTL_COVERAGE_OPTIX_INCLUDE` to the SDK's `include` directory containing `optix.h` and `optix_device.h`.
For example, with the [OptiX 9.1.0 headers](https://github.com/NVIDIA/optix-dev/tree/v9.1.0/include) installed
under `/opt/optix`, run

```sh
CROSSTL_COVERAGE_OPTIX_INCLUDE=/opt/optix/include python -m tools.coverage run \
    --backend slang --feature GetTraversableChild --output traversal.json
```

The checker compiles closest-hit shaders to CUDA and inspects the PTX for the query and its result stores.
This measures compilation only. Running a ray tracing pipeline would also require a device, a scene and
valid traversable handles. Without the SDK headers both directions stay untested.

CUDA and Slang reports identify nvcc by its release and build. An unreadable release prevents the
checker from reusing a cached compiler verdict. When the Slang worker checks an OptiX probe, the
report also records the SHA-256 digest of the SDK headers used for that check.

The scalar comparison probes encode four predicates as separate bits of a small integer.
Use a reachable threshold of 0.5 for the strict comparison on half-integers. For unsigned
comparisons, replace a repeated input with one that becomes exactly 2³¹ after subtraction
and conversion. Both changes preserve the original result of every invocation. On the
conformance runtimes, verify the native masks and untouched padding against the host
before comparing the translated words exactly. A target probe standing in for another
language still verifies only the target's behavior.

The direct OpenCL C and GLSL ES hosts also check every native comparison word against
the predicted mask. A bad reference blocks the comparison and identifies the first
differing word. WebGL 2 and mixed OpenCL C to GLSL ES comparisons use an ordered ramp.
The unsigned boundary sample replaces a different negative value with the same mask,
keeping the WebGL uniform array's other elements and all expected pixels unchanged.

For unsigned division, the compute hosts replace one repeated sample k with k − 256.
The unsigned dividend increases by 0xffffff00, a multiple of both 3 and 5. XORing
the quotient with 0x55555510 removes its known 0x55555500 offset and sets bit 4
to distinguish the high input from the original. Every quotient bit and a
one-unit remainder error stay visible through the float32 result. The host
independently computes the small quotient and remainder, adding 16 only for a
negative signed input. A raster row without a repeated sample keeps its original
inputs.

For unsigned shifts, the compute hosts replace repeated operands with values
that exercise bits 29 and 30 separately and together. Those bits shift out
to the left and change the low bits of the right shift. A fourth operand
makes the combined answer reach 2²⁴. Every result remains exact in binary32.
The host computes both contributions with division and modular arithmetic
before accepting a native reference. The WebGL ramp has no duplicates and
keeps all sixteen original values.

The integer-to-float probe adds two terms. For an input k from 0 through 15,
they are half the signed value of k − 8 and the unsigned value of k.
On compute hosts two repeated inputs become −512 and −2³⁰ so that the
unsigned conversion sees bit 31. For those inputs the shader omits the
subtraction, keeping both conversions and their sum exact in binary32.
The host checks each word against 1.5k + 2³² for negative inputs and
1.5k − 4 for the original ramp.

The signed-to-unsigned probe subtracts 8 before converting to unsigned,
then casts that value back to signed. On compute hosts the 64 lanes include
all inputs from 0 through 15 and the first operands outside each end of the
signed 8-, 16- and 24-bit ranges. Only duplicate inputs change. The host
expects the original input plus the high nibble of the unsigned value.
Both terms and their sum are exact in binary32. The 16 distinct WebGL
inputs stay unchanged.

Chained assignment keeps the original weighted sum. Its high bit now
requires both integer destinations to agree and both vector destinations
to contain the expected two components. Equal but incorrect vectors fail
this check. For input s, the scalar terms contribute 2s, 2s + 1, 4s + 2
and s + 1 with weights 1, 32, 1024 and 65536. Including the 2²¹ check,
the host independently expects 69698s + 2164768, exact in binary32 for
all sixteen inputs.

Integer literal limits retain the four shifted fields and the signed cast
of 0xfffffff0. The shifts alone lose low bits. Comparing the four original
integers with values built from smaller parts adds 2²² on any mismatch.
The host expects 131072s − 1972097, exact for every input from 0 to 15.

Unsigned vector arithmetic retains the high byte of the second component
of the quotient and remainder sum. A mismatch in any bit of the wrapped
product plus two or that component adds 2²². Their expected values are
4294967295 and 613566756. The host independently checks the original sum.

The Boolean vector conversion probe includes ordinary negative values
and the minimum signed integer. Converting either to a Boolean must
produce true. These replace duplicate compute inputs and preserve
every original mask. The host checks both input vectors and the
conversion of true and false back to numbers.

The HLSL, Slang, WGSL and Rust matrix-product probes check all four
entries of the intermediate matrix. A wrong matrix can still act
correctly on the single vector (1, f). Both that product and the
row-vector times matrix probe check the two final components before
accepting the original sum x + 2y. The row-vector probe excludes
Rust because glam multiplies by a column vector. All terms are
exact for inputs 0 through 15. A failed check writes 2048, outside
the range of valid sums. The host checks the native sum independently.

The same four languages retain the original six-term sum for compound
matrix assignment. They check every entry after multiplication, scaling
and subtraction, plus both components of the final row-vector product.
This catches a mistake even if the next operation cancels it. The host
expects 10,704,071 + 131,074f for integer inputs f from 0 through 15.
All intermediate values and sums are exact in binary32. A failed check
writes 16,777,216, well above the largest valid sum of 12,670,181.
The existing comparison tolerance remains unchanged.

For matrix negation the same four languages retain the weighted sum of
five entries. Independent scalar checks read all eight entries of both
negated matrices, including three entries absent from the sum. An error
writes 4,194,304. The host expects −196,609f − 37,648 for integer inputs
f from 0 through 15. The sum is exact in binary32 throughout this range.

For the array of three vectors, the same four languages retain the
weighted sum and check all six components after the indexed write.
The sum omits the middle x value and only reads the outer y values
when selected. The check derives the slot by integer division and
checks both untouched and updated entries. A mismatch writes
16,777,216. The lavapipe host independently reconstructs the original
sum with binary32 rounding at each addition. WARP retains its original
comparison against the live native result.

The same four languages check the two floating negations, two integer
negations and two complements against the scalar inputs after the unary
operator sum. A failed identity writes 16,777,216. Lavapipe combines the
constant second components before subtracting the integer terms. The host
checks that binary32 result independently. WARP keeps its original
native comparison. Both devices still compare the translated sum with the
live native output.

The HLSL, Slang, Rust and WGSL vector-scalar arithmetic probes check
all ten components after the original weighted sum. Opposing integer
errors can cancel and rounding can hide a change to one floating-point
component. The host preserves binary32 addition order while evaluating
the integer contribution separately. A component mismatch writes
16,777,216, above every sum for the bounded inputs.

The vector-scalar product multiplies (f, 1) on the right by 4, then
on the left by 0.5. A component swap in either product can leave the
original sum unchanged. HLSL, Slang, Rust and WGSL keep the sum and
check both products against scalar additions and constants. The host
expects 2f + 2 in [−6, 10] and a failed component check writes 32.

The HLSL, Slang, Rust and WGSL matrix-resize probes keep the
weighted sum and check all 35 components of the four results. The sum
misses 22 components and can hide a small change to the input. A
mismatch writes 262144, far outside the valid range of 139946–139954.
The host independently checks the native sum. Strict DXIL adds the
terms in order. Lavapipe adds the combined constant to the input.
The translation keeps its original comparison on each device.

The vector conditional in HLSL, Slang, Rust and WGSL still writes
16 times the first component plus the second. A changed low bit can
round away in this sum, and changes to both components can cancel.
The probe checks each selected component against the corresponding
input and writes 128 on a mismatch. The bounded input keeps valid
sums between −63 and 65. The host derives the sum independently from
the float input and integer condition.

HLSL, Slang, Rust and WGSL swizzles keep their original sum of 4.
Three more 64-word regions retain the input through the reverse and
two-component swizzles and check the remaining component order.
They hold the input, twice the input and its negative. An incorrect
permutation writes 256 in the final region. The host checks these
words independently before comparing the translation. Target-language
references for a source with one output region keep that single region.

Vector truncation checks all nine components before writing the original
weighted result. The three-component prefix previously contributed only
its final component. A mismatch in any prefix writes 4194304, above all
valid sums. The host computes the expected sum from both input buffers.

The numeric vector conversion probe stores its original weighted sum.
The sum sees only the high nibble of the second unsigned component.
A change to either converted unsigned word or either shift instead
produces 8388608, outside the range of all valid sums. The host checks
the native sum independently, including truncation toward zero.

Floating vector comparisons keep the original four mask bits, including
the reduction of both equality components. The first component compares
a finite value with itself. A false result adds 16 so that a false
second component cannot hide it. The host checks all six expected masks
independently before judging the translation.

Boolean vector logic checks that equality and inequality disagree for
both components. Otherwise a false first component of equality can
hide the second in all(), and a true second component of inequality
can hide the first in any(). Both checks leave the original mask
unchanged on correct outputs. The reference identifies both the float
and integer inputs, including changes which produce the same mask.

Integer vector comparisons now include 3 and 5, the ties for inequality
and strict greater-than. Only repeated input values are replaced. Four
extra bits check the second components of greater-or-equal, greater-than,
less-or-equal and inequality. All four must be false, preserving every
original result while revealing errors hidden by a reduction.

The vector shift sum omits the low 29 bits of one right shift and
the high 24 bits of one left shift. The probe checks the full words
against 2²⁹ and 8(s + 64). It also checks the second components of both
signed vectors to detect compensating errors. A mismatch writes 2²⁴.
The host computes the original sum using multiplication and division.

The bitwise vector sum omits bits 8 to 11 of the final unsigned component
and allows the two components of either signed vector to cancel each
other. Checking the three second components preserves the sum on success
and writes 2²⁴ on a mismatch, above every correct result. The host derives
the original sum independently for all sixteen input values.

The rectangular matrix products are (s + 6, 9, 12) and (s + 5, 17).
The second component of the first product used to be ignored. Checking
it against 9 adds 2¹⁹ only when it differs, preserving the weighted sum of
257s + 398790 on all sixteen inputs.

The array copy records its first element before overwriting it. The other
three elements must still equal the input plus their index after the write.
A copy error adds 256, outside the original range of 12 to 177. The host
expects 11 times the input plus 12, including the unchanged source element.

Constructing a matrix from the columns (s, 1) and (2, 3) still yields
120 + s on the sixteen inputs. Checking the last element against 3 before
adding an error of 256 detects even a one-bit change in the stored value.

When indexing a matrix, check the selected column before combining its
components. For even s it must be (s, 1) and for odd s it must be (2, 3).
Increasing the first component by one and decreasing the second by two
would otherwise preserve the sum. A mismatch writes 256. The host expects
210.5 + s for even inputs and 213.5 for odd inputs.

For the array of two symmetric matrices, double one matrix and write the
opposite diagonal element. The original sum reads six elements. The remaining
two must be 2 and 5 on even inputs or 1 and 10 on odd inputs. A mismatch
writes 2²², above the maximum correct result of 4018735.

In the vector compound assignment, the subtraction after doubling cancels
the first addition. The probe checks all four sums immediately and adds 2¹⁹
on a mismatch. The original result remains 204872 + s/2 for every input.

The diagonal matrix sum checks both rows of the result. The first row must
contain s + 2 and zero. A mismatch adds 2²¹, above every correct result
of 69633s + 131072. The original weighted terms still check both rows of
the first matrix and the second row of the sum.

The matrix-vector product keeps the second component, 1 + 3f. Its native
check allows exactly the contracted or separately rounded result at each
input. The first component must equal 3f because multiplying f by one or
two is exact on these inputs. An error writes 32, outside the interval
from −11 to 13 of every valid second component. The comparison between the
two programs retains its existing tolerance.

The dynamic vector index probe writes one component and checks that
the other three kept their initial values. If any changed, the shader
writes 1024 instead of its original weighted sum in [−389, 481]. The
native check calculates that sum from the inputs. It checks the
contracted and separate multiply-add results and the sum when the
first component is added to the rounded product before the neighbor.
Inputs that yield three different results in a lane are unmeasured.
The comparison between the two programs retains its original rules.

The nested array probe overwrites the last element of one of two rows.
It keeps the weighted sum of the same three elements and checks the other
three after the write. A changed element yields 1024, outside the valid
range of −377 to 543. The host calculates the native sum independently,
allowing either fused or separate multiply-add rounding in each lane.
If another evaluation order could produce a third result, the host leaves
the input unmeasured. A failed native check withholds the comparison.

Unsigned wraparound reads the full sum, product and difference through four
exact 24-bit integers. The first component preserves the old answer on all
sixteen inputs. The remaining components expose the low 24 bits of each of
the product and difference, and the remaining high bits. The compute rows
use four disjoint blocks of 64 words. WebGL returns one RGBA32F pixel per
input. The host computes each result modulo 2³² before checking every word.

Unsigned negation keeps the original summary, including the equality of
the first negation and the complement plus one. The summary misses the
middle 24 bits of the second negation and matching errors in the equality
operands. Three more words expose the low 24 bits of each negation and both
upper bytes. The host checks the full results of −k and 4 − k modulo 2³²
in four compute blocks or four WebGL channels, using the original inputs.

Unsigned float conversion keeps its original summary of the high bits,
fractional truncation and the comparison against 2³¹. The first conversion
uses multiples of 2²⁸ and the unsigned addition wraps at 2³². Two more
words check that every bit omitted from the two integers is zero. A fourth
word checks the entire conversion back to binary32. All sixteen values
are exactly representable. The host checks the same four results in
compute buffers and WebGL pixels.

The bitwise logic probe also returns four values. The first is the original
sum of the OR and the complement. That sum alone hides changes to the upper
bits and one bit of the AND. The three remaining values expose the AND,
XOR and OR independently. The host derives all four from the input digits.
Compute hosts use repeated lanes for signed values near ±2²³, keeping all
previous distinct inputs and exact results. WebGL retains its sixteen pixels.

On lavapipe, the signed integer vector probes for bit counts, searches and reversal in GLSL, HLSL,
Slang, WGSL and GLSL ES pairs include every single-bit word, zero, negative values and mixed patterns.
Native GLSL and GLSL ES rows use the same inputs on their respective OpenGL and OpenGL ES contexts
on llvmpipe. The host checks the result of each lane, including the
signed high-bit search and the distinct zero cases for a trailing-zero count and a bit position.
Only a verified native result can establish a translation mismatch.

GLSL and GLSL ES `intBitsToFloat` and `uintBitsToFloat` and Slang's integer `asfloat`
overload carry finite binary32 words. The inputs vary the sign, exponent and fraction one bit
at a time. The host checks the original words exactly, even if a translation introduces
approximate arithmetic. Slang's scalar `bit_cast<int>` probe uses the full signed integer range.

For bit-field extraction and insertion, GLSL, GLSL ES and SPIR-V use a constant zero offset.
Slang and WGSL vary the offset and width, including fields that end at the sign bit. No field
extends past the word. The host verifies zero and full-width fields, sign extension for signed
extraction, zero extension for unsigned SPIR-V extraction and the bits outside an inserted field.

Extended multiplication, addition with carry and subtraction with borrow write two three-lane
vectors per invocation. GLSL, GLSL ES and SPIR-V write the low words first, followed by the
high product words, carries or borrows. The host computes each pair independently, including
negative signed products and both overflowing and non-overflowing unsigned inputs. The baseline
uses the same two stores so their index calculations do not change the operation's semantic ID.

The scalar HLSL and Slang interlocked exchanges with an out argument keep their original
atomic destination. Each invocation writes the returned word into a separate slot. Complementing
integer results and negating the finite float makes this store distinguishable from untouched
memory. The host checks both successful and unsuccessful comparisons, every prior value and
the remaining padding against the initial buffer. These launches do not test contention.

On lavapipe, HLSL `GetDimensions` keeps the 28-byte receiver and repeats
the same compiled shaders with a 52-byte receiver. Byte-address buffers
report the byte size. Structured buffers report 7 and 13 elements, each
with a four-byte stride. This includes the structured-buffer methods
translated into WGSL. The host checks both uploads, the output guard
and the native words before comparing the translated results. A direct
row and a pair share a native mismatch only when the original source,
compiled module, uploaded buffers, expected words and failure agree.

On lavapipe, direct HLSL `ByteAddressBuffer` and `RWByteAddressBuffer` loads
keep the read at byte 4 and repeat the same shader at byte 24 with different
buffer contents. These aligned offsets differ in both their low and high address
bits. Both buffers have room for even a four-word read using the byte address
as a word index. The host verifies the shader module, both inputs, the device
and every native result word for each dispatch. Both launches contribute to
one comparison. WARP keeps its original single dispatch.

The HLSL `Buffer.Load` and `RWBuffer.Load` rows on lavapipe retain their original
index array and run the same shader modules again with a permutation of all 64 texels.
The same check applies to both methods targeting Rust and to `RWBuffer.Load` targeting
desktop GLSL and GLSL ES. The host requires the expected float4 texel view, signed
index array and result layout. It checks the original shader against all four uploaded
components and every untouched word before comparing the translation bit for bit.
Both dispatches belong to the same comparison and must complete on the same device.
A native mismatch identifies the shader, lowered module, indices, texels and expected
words. The tracker can then distinguish a shared HLSL failure from an independent
failure under a different buffer layout.

The HLSL to WGSL `Buffer.Load` pair compares two views of the same 64 RGBA32F texels
on lavapipe. DXC binds a uniform texel buffer for `t4`. WGSL uses a read-only storage
array of four-component vectors at binding 4. Both shaders read the same permutation of
signed indices and write all 256 component words. The host checks the native result
against the original texels before comparing the WGSL words bit for bit. An unverified
layout or an incomplete readback leaves the pair unmeasured.

For 64-bit and floating-point atomics on HLSL's `RWByteAddressBuffer`, the Windows WARP
worker reads the receiver as well as the ordinary result. A method without a return
value writes a constant zero to the result buffer. Each of two
invocations gets a disjoint aligned byte offset. The host checks both 32-bit words
of 64-bit updates, including a carry and signed comparisons. Conditional stores must
distinguish a high-word difference or opposite signs of zero. A failed native check or
incomplete readback supplies no reference for the translation.

The scalar WGSL, GLSL and GLSL ES atomics that return a word start with a distinct value
in each destination. A second range receives the complement of the original word. The
host checks each update, each returned word and the remaining padding independently.
The WGSL load must leave the destination unchanged. GLSL compare-and-swap sees both a
matching and a mismatching comparison. The baseline includes the second store so the
probe's identity still describes the operation under test. The direct ES host permits
the second store only at the fixed per-invocation offset. It can observe a dropped
store without dispatching a translation with an unknown or overlapping address.

The ten SPIR-V core atomic probes preserve the return value in both the module that
glslang emits and the CrossGL source. The matching host check respects the signed
and unsigned minimum and maximum instructions. The additional store uses a slot
that only its invocation writes.

The eleven Rust integer atomics with an operand also retain the original word.
The host checks unsigned subtraction modulo 2³². It expects the desired value before
the comparator for `atomic_compare_exchange`, matching the rust-gpu call order.
It seeds both matching and mismatching comparisons. These checks use one
destination per invocation and do not test contention or memory ordering.

HLSL and Slang `sincos` store both sine lanes and both cosine lanes in a four-component output.
The native check uses double-precision host values at the same binary32 inputs and the existing
matrix tolerance for approximate functions. The shader comparison retains its original precision.

The three-lane `frexp` and `modf` probes for GLSL, GLSL ES, WGSL and the SPIR-V pointer forms
store the fraction and the exponent or whole part independently. The host checks both against
the same finite binary32 inputs and checks every padding word in the two output vectors.
The WGSL and SPIR-V probes keep their native result forms and operation identities.

For HLSL and Slang the two-lane decomposition probes pack both vectors in one four-lane
store. DXC can clear the signs of the `frexp` mantissas in DXIL. Only this native check
allows a consistently nonnegative mantissa vector in place of the signed one. Both
exponent lanes remain exact and the Vulkan reference always keeps the input signs.

Where Core's conformance harness has a runtime for the language, a supported compute probe whose native probe and
translation declare the same input buffers in the same order also runs, with the inputs at slots 0 to n-1 and the output
at slot n: `tools/coverage/execution.py` gives the native probe and CrossTL's translation the same inputs through the
harness's `run_suite`, and a translation that binds other resources or writes other results is `wrong`. SPIR-V names are
debug information that a producer may drop, so a SPIR-V probe's inputs are its storage buffers in binding order, known
by the scalar type of each runtime array. For HLSL, Slang, WGSL and Rust the harness normally
compiles both probes to SPIR-V with the language's reference compiler (DXC, slangc,
naga or rust-gpu) and runs both on lavapipe. On a backend row, a probe keeps its validation result if the
compiler cannot lower it, if its SPIR-V declares a 16-bit float without a checked reference, or if
rust-gpu omits the probe's unused input. The matrix can independently verify that last case as described below.

Slang's `unpackHalf2x16ToHalf` takes two binary16 values already encoded in one unsigned word. On lavapipe
the native module must use `UnpackHalf2x16` and write two float32 lanes per invocation. Feed distinct signed
zeros and finite normal values into both positions. Check all 128 widened words, including the sign of zero,
and every unused word against the host before comparing the translation bit for bit. Normalized integer
unpacks still need a separate rounding check and remain outside this comparison.

The HLSL half square, half2 reinterpretations and `dot2add` require a 16-bit float type in
the native Vulkan module. If both modules widen to float32, matching outputs cannot verify
the binary16 operation. Only the native reference needs that representation.

HLSL's `asfloat16`, `asint16` and `asuint16` probes truncate their two inputs to a 2⁻⁸ grid before
converting them to binary16. Every point in their input range is exactly representable. Check the
native SPIR-V for the two-lane conversion and, for integer results, the bitcast and signed or unsigned
extension. Verify every returned word and all untouched padding on the host before comparing either
a row or a translation pair bit for bit. Slang's `asfloat16` reads unrounded inputs and stays outside
this check.

For HLSL's `dot2add`, DXC on Vulkan multiplies two pairs of gridded values in binary16. It widens
the products before adding them and then adds an unrounded binary32 accumulator. Require that
operation sequence in the native SPIR-V and verify all 64 results and the untouched words against
the host calculation. DirectX keeps its native operation and runtime checks.

For Slang's own rows on lavapipe, `dot2add` reads the original inputs. Slang emits a binary16
`OpDot` before the binary32 add. The host rounds both products and their sum to binary16
before adding the binary32 accumulator. Slang's `copysign_half` combines two
binary16 vectors and widens the result. Exercise both signs of zero as magnitudes and sign
sources. For either operation, require the two half vectors and the expected result type
in native SPIR-V, then verify all returned words and untouched padding before comparing
the translation bit for bit. These rules do not apply to cross-language comparisons.

On lavapipe, the HLSL and Slang `f16tof32` and `f32tof16` probes check each component of a two-word
conversion. Unpacking exercises nonzero upper bits that the shader must ignore. Packing includes the
limits of normal binary16 values, ties and the nearest float on each side. Check both signs of zero,
all 128 active words and the untouched padding against an independent host conversion before judging
the translation. DXC uses two pack or unpack operations. Slang converts through an unsigned 16-bit
vector bitcast. Slang's `f32tof16_` returns a half value directly and stays outside this check.

lavapipe can drop a float-to-half conversion immediately widened back to float. The scalar `half` probe
instead multiplies two half operands. For this probe on lavapipe, require a native SPIR-V binary16 multiply
and compare its readback against the host's binary16 conversion and product before checking the translation.
Both comparisons include every inactive word. HLSL and Slang native probes truncate to a 2⁻⁸ grid first.
Where one stands in for another language or checks CrossGL's Slang output, feed both shaders values on
that grid so they square the same numbers. An incorrect reference leaves the translation unmeasured.

On Vulkan lavapipe, run the GLSL and GLSL ES `roundEven`, HLSL and WGSL `round`, Slang `rint`
and SPIR-V `RoundEven` probes twice. Keep the original inputs. Reuse the same modules with
positive and negative halfway values, their binary32 neighbors and both signs of zero.
Each vector component sees ties on either side of an even integer. The host checks every
native word in the second dispatch, including padding. A module without `SignedZeroInfNanPreserve`
can return either sign of zero. Retain the raw words for the existing exact row comparisons.
Both dispatches must complete to credit the single route. Leave GLSL `round` and other
operations with different or unspecified tie rules on their original inputs.

On Vulkan lavapipe, the floating-point classification probes from GLSL, HLSL, Slang and SPIR-V
exercise both signs of zero, the smallest and largest normal numbers, infinity and quiet NaN.
OpenGL llvmpipe checks the native GLSL rows with the same inputs. Each invocation writes all components
of its boolean vector. The X component keeps its original output slot. Each additional component occupies
its own block of 64 words. The host checks these masks against the binary32 input bits before
crediting the translation. A bad reference leaves the result unmeasured and directs the probe report
to the first mismatched lane and component.

The GLSL, GLSL ES and Rust comparisons of two float triples use the same three output blocks. Each
component sees the two signs of zero, equal nonzero values and adjacent binary32 values.
After the first nine values, the input stays random. The host checks each comparison so it
can detect a strict comparison replaced by an inclusive one even when both shaders agree.

For GLSL ES the direct device check and the Vulkan pair checks share these inputs and
expected masks, including `isinf` and `isnan`. A linked program that fails the native
mask check retains its link result and earns no runtime comparison.

On lavapipe the Rust scalar and Vec3 probes use the same classification boundaries. The Rust normal
and subnormal checks also use both ends of the subnormal range. Vec3, Quat and Mat4 reductions
read overlapping windows of 3, 4 or 16 floats starting at the invocation index. Isolated NaNs
and infinities exercise every component of those windows. The expected result of `is_nan`
requires at least one NaN, while `is_finite` requires every component to be finite.

GLSL and GLSL ES storage fences leave the same zero in the output even when the call is missing.
For the six direct memory-control functions, inspect glslang's intermediate tree under the same
GL profile before accepting that result. Require the original operation in the native entry and
at least its memory classes and scope before the translated store. For example, the full
memory fence covers atomic counters too. A missing native operation or an unrecognized tree
leaves the check unmeasured. This compile check confers no additional device coverage.

For these six direct GLSL ES functions, llvmpipe must also run the original one-invocation
program and its translation, then a separate two-invocation exchange and its translation.
Each lane publishes through shared memory, a coherent buffer, a coherent unsigned image
or an atomic counter. The memory fence must precede an unconditional workgroup barrier.
The host checks both operations in glslang's full tree before dispatching a known schedule.
It checks the zero stores, exchanged words, image or counter contents, input buffers and
unused words. The input round trip currently widens `memoryBarrierAtomicCounter()` to
`memoryBarrier()`. The direct output must retain the original counter fence.
The exchange tests the resulting behavior in one workgroup. It cannot establish
ordering between workgroups or prove that removing the fence alone would change a value.

The WGSL `workgroupBarrier`, HLSL and Slang `GroupMemoryBarrierWithGroupSync` and SPIR-V
`OpControlBarrier` probes each run one workgroup of 64 invocations on lavapipe.
SPIR-V uses the assembly glslang produces for GLSL's `barrier()` probe. Keeping the
opcode with weaker memory semantics or using a memory fence alone cannot prove the
exchange. Invocation 32 publishes a tagged input word in workgroup memory and every
invocation combines it with its own word. WGSL `storageBarrier` and HLSL and Slang
`DeviceMemoryBarrierWithGroupSync` publish through output word 64.
The host also checks this word, and the checker
verifies that both pointers refer to it and that the barrier orders storage buffer memory.
Slang and rust-gpu can put separate device fences on both sides of a workgroup
rendezvous. The checker requires matching fences for that form.
In HLSL and Slang, `AllMemoryBarrierWithGroupSync` publishes two distinct words in one invocation,
one in workgroup memory and one in the output buffer. Each lane returns both in
separate halves of its result. The checker verifies that both writes precede the
wait and both reads follow it. A workgroup barrier between storage fences also
satisfies this check. None of these exchanges tests image ordering.

The HLSL Shader Model 6.8 [`Barrier` memory-type overload](https://microsoft.github.io/DirectX-Specs/d3d/WorkGraphs.html#barrier)
uses the same two-word exchange. `Barrier(3u, 3u)` orders UAV and groupshared
memory with group visibility and synchronizes the group. The input round trip
can use the stronger `AllMemoryBarrierWithGroupSync()`. Direct output keeps
the flag pair. The DXIL check requires both flags on the native call.
This measures one workgroup and says nothing about device-wide visibility,
resource-specific barriers or node records.

The original one-lane `Barrier(1u, 1u)` requests synchronization without group
memory visibility. It cannot safely publish another lane's value. A separate
regression checks signed DXIL for that shader and both translations. DXC's
Vulkan lowering uses invocation memory scope with acquire-release ordering,
which fails validation (VUID-StandaloneSpirv-None-04641). That case earns no
Vulkan execution credit.

The host checks each native result and all unused output words. The SPIR-V check follows the writer
to the shared read so barriers added for initialization cannot stand in for the one under test.
The direct desktop GLSL `barrier()` rows check the same published word on OpenGL llvmpipe.
The host checks the shader text handed to the driver for a single publisher and an unconditional
workgroup barrier before the read. A Vulkan replay checks the compiled SPIR-V instead.
An incorrect native word leaves the comparison unmeasured even if both shaders agree.
A translation missing the rendezvous is withheld. Only a verified native readback on the
same device can establish that failure, which earns no execution credit.
For the direct GLSL ES `barrier()` rows, llvmpipe runs this exchange twice with different inputs.
Both programs must link in the same ES context. The host requires a single in-bounds publisher
and an unconditional barrier before any shared read. It checks every word, the input and the
output guard. A missing barrier on the translated read is reported only after both native
checks pass. The unsafe program is withheld and earns no execution credit. Unrecognized layouts
keep only their link result.
Direct HLSL checks on WARP inspect DXC's listing of each signed DXIL module before dispatch.
Both storage views must be four-byte UAVs at the expected bindings. The writer must
rejoin all lanes before they read its words, with group synchronization and the
memory ordering required by the exchange. WARP and Vulkan retain separate evidence.
If the translation omits the required synchronization, the checker withholds dispatch to avoid a race.
A verified native exchange can establish the defect, but the pair earns no execution count.
An unrecognized memory layout or control flow leaves the comparison unmeasured.

Direct HLSL and Slang probes of `GroupMemoryBarrier`, `DeviceMemoryBarrier` and
`AllMemoryBarrier` run one invocation per workgroup. Each invocation writes zero
to its own output word. That value alone cannot reveal a missing fence.
Before dispatch the checker follows the entry to the store in the SPIR-V sent
to lavapipe or the signed HLSL DXIL sent to WARP. The native operation must
order the requested memory. The translation may provide stronger ordering
or use separate fences for shared and device memory. A missing or weaker
translated fence is reported only after the native marker, input and guards
pass. The withheld translation earns no execution count. An unverified
reference leaves the comparison unmeasured. These checks establish instruction
ordering and the marker values without relying on a race between invocations.

When a feature runs on several devices and at least one comparison fails,
`runtime_verdicts` records the diagnostic or explicit success for each measured
device. One feature still contributes one verdict to the score. An independent
failure on a second device gets its own issue. A timeout after a successful
native run and an invalid reference use their existing checks. Only a
comparison on the affected device can resolve its mismatch. Older reports
with a single diagnostic do not establish success on another device.

When a verified native exchange exposes an unsafe translation, `withheld`
identifies the device that stopped before the second dispatch. The report
keeps that diagnostic alongside results from other devices. Only completed
comparisons appear in `runtime` and the execution totals. Neither a withheld
shader nor a compiler-only pass can close a device mismatch.

naga 30 does not recognize the built-in `subgroupElect`. Tint checks that native WGSL probe as written. The
translation must pass both naga and Tint. For seven compute probes with workgroup arrays, naga validates both
WGSL programs but emits SPIR-V with an invalid `ArrayStride` decoration (`VUID-StandaloneSpirv-None-10684`).
These probes retain both WGSL checks.

With `--execute` and the default runtime selection, Dawn runs the native and translated WGSL for these probes
on one Vulkan adapter. It checks the elected lanes and the untouched inactive lanes for `subgroupElect`. The
workgroup probes each run 64 one-invocation workgroups, with identical input words in both runs. The comparison
checks every output word and a guard after the last one. A missing adapter leaves the probe compile-only.

Direct WGSL rows for `textureSample`, `textureSampleBias` and `textureSampleCompare` first validate
the original buffer programs. Their fixed coordinates have zero derivatives and every fragment
writes the same slot, so a companion draws varying coordinates into a separate pixel per fragment.
The input companion round-trips WGSL through CrossGL. The output companion starts from an independent
CrossGL combined sampler. Both keep the original compiler checks, matrix cells and IR results.
`--keep` writes each companion beside the original files with a `draw-` prefix.

Dawn draws a 4 by 4 viewport twice on one Vulkan adapter. A 16 by 16 RGBA16F texture with five
distinct mip levels selects level two, or levels one and three with opposite biases.
The second upload changes every sign. Depth comparisons include equal, higher and lower stored depths.
Before judging the translation the host verifies all 288 reference words, including the clear border
of each RGBA32F image. An unavailable device or invalid reference leaves execution unmeasured.

For WGSL output, the native reference stores the texture dimensions, layers, levels and sample counts as
signed integers to match CrossGL. For a 2D array, it combines the width and height at level zero with
`textureNumLayers` and compares all three components of the generated `textureSize` result. The input row
and translation matrix keep the original unsigned WGSL queries.

For six shared-array constructs, CUDA, HIP, Metal, Mojo and OpenCL C translations to WGSL use the target's
WGSL probe as their reference. Both WGSL programs run on Dawn. This checks the translated output against
the construct's reference and says nothing about execution on the source device. These probes have one
scalar input and one output per invocation. When the source leaves workgroup dimensions to the host, the
host sets each generated size override to one, as it does for naga. Shader-defined values remain intact.
This comparison excludes specialization constants and subgroup-size probes.

For WGSL sources translated into GLSL, GLSL ES, HLSL, Rust, Slang or SPIR-V, Vulkan checks both SPIR-V modules first.
When the native module gets the workgroup `ArrayStride` validation error above, Dawn can supply the reference
from the original WGSL for those seven constructs. The translation still goes through the Vulkan harness.
Both receive matching buffers. The check covers every output word, including the untouched tail, and reports
the naga diagnostic alongside the result. A missing or incomplete reference leaves the comparison unmeasured.

When naga reports that `subgroupElect` is undefined, Dawn runs the original WGSL election and Vulkan runs
the translation. A separate calibration shader records the subgroup width and lane index for every invocation
on both devices. Compare only if both layouts have the same contiguous lanes, the guards are intact and
the reference elects exactly one active lane per subgroup. Check the original, unmodified shaders' output
words including inactive lanes and the trailing guard. A different width or assignment leaves the pair unmeasured.

For `specialization-array-size` from GLSL, GLSL ES, Slang and SPIR-V, the same naga rejection can affect the translated
WGSL. The reference must execute on Vulkan with the original input and intact guards. Dawn then runs the WGSL
unchanged with its default array length in 64 one-invocation workgroups. The result covers every output word
and guard. Its runtime is `vulkan-lavapipe-to-webgpu-vulkan` on lavapipe. The original Vulkan validation failure
stays in `unrun` and a comparison on Dawn cannot clear that failure.

For Rust's `workgroup_memory_barrier_with_group_sync` translated to WGSL, use one workgroup of 64 invocations
on both devices. The Rust shader tags each word with the writer's lane. Require the Vulkan reference to read
the exact unsigned word from the lane half a workgroup away before comparing the WGSL output and guards.

A mixed comparison records both devices as one runtime, for example `webgpu-vulkan-to-vulkan-lavapipe`.
Replay it with that runtime name or `--runtimes webgpu-vulkan,vulkan-lavapipe`. Selecting only
`--runtimes vulkan-lavapipe` preserves the SPIR-V path and its validation diagnostics.

The scheduled and manual Rust matrix runs use the Linux job's pinned Dawn package to read WGSL
references. After saving the measurements, the Rust job verifies that a barrier probe agrees on
both devices and that replacing addition with subtraction in the Rust shader changes the output.

The HLSL and Slang `HitKind()` rows and their two translation pairs retain their storage
probes. In a second closest-hit shader the three normal components and the unsigned
query result return through the ray payload. Pack the seven procedural kind bits into
the low bits of `0x3f800000` before reinterpreting the word as a float. This preserves
every bit without a subnormal value or integer-to-float rounding. Check that the
validated SPIR-V reads `HitKindKHR` and writes the packed value into the payload.

The intersection shader reports kind 29 on one launch and 98 on the other. These
are seven-bit complements, so each bit is set once and clear once.
Each launch also sends a masked ray that must miss. Compare both replies, the hit and
miss records and every guard word against the host prediction. The ordinary custom
attribute check continues to report kind 29 on both launches.

For HLSL and Slang `RayFlags()`, use the same packing and require a read of
`IncomingRayFlagsKHR`. One caller sets opaque and back-face culling (`0x11`).
The other sets termination on the first hit and front-face culling (`0x24`).
Triangle culling leaves the procedural box visible. The intersection shader
reports kind 29 on both launches and records the incoming flags independently.
Compare its record and the closest-hit payload with the caller's expected mask.

For HLSL and Slang `InstanceID()`, `InstanceIndex()`, `GeometryIndex()` and
`PrimitiveIndex()`, require a read of `InstanceCustomIndexKHR`, `InstanceId`,
`RayGeometryIndexKHR` and `PrimitiveId`, respectively. Only one box lies on
the ray. Place the earlier instances and primitives off the ray and give each
geometry its own record for the same hit group. Two scenes select
`(37, 1, 3, 5)` and `(82, 2, 4, 6)` in query order. The custom ID is application
data, independent of the instance position. Require all four values in the
intersection record and the selected value in the packed payload. Keep the
ordinary single-box scene for all other queries.

For GLSL, HLSL, Rust, Slang and SPIR-V any-hit and closest-hit stages, trace both
faces of a single non-opaque triangle with vertices `(0, 0, 1)`, `(1, 0, 1)`
and `(0, 1, 1)`. The hit attribute must contain exactly two 32-bit floats,
either as a vector or as the only field of a struct. The incoming payload
still requires one four-component float vector in a struct. Use a separate
Vulkan 1.2 profile for each Rust triangle stage. Validate the compiler output
with `spirv-val` and submit that exact binary with the Vulkan memory model
enabled. The procedural closest-hit profile expects different attributes.
Rays parallel to the z axis hit at barycentric coordinates `(1/8, 3/8)` and
`(5/8, 1/16)`. The selected shader returns those coordinates in its original
payload. The other hit stage records the two coordinates, hit kind, incoming
minimum and hit distance independently. It has no access to the payload.
Check the selected hit, a masked miss and all guard words on both launches.

For HLSL and Slang `DispatchRaysIndex()` and `DispatchRaysDimensions()`, launch
grids of `(7, 9, 11)` and `(12, 10, 8)`. Trace a hit from `(2, 5, 1)` and
`(6, 3, 4)` respectively, and a masked miss from `(1, 0, 0)` in both grids.
The other invocations return without touching either buffer. The twelve hit
coordinates and dimensions are distinct. Put the bits of each unsigned lane
in the low bits of a normal float. Check all three lanes against the host prediction and compare
the launch records for the hit and miss independently.

The same closest-hit payload checks `RayTMin()` and `RayTCurrent()` for HLSL and
Slang. Each caller starts the ray before the box, which spans 0.5 to 1.5. The
first starts at 0.375 and reports a hit at 0.625. The second starts at 0.125
and reports a hit at 1.375. Both callers set the far bound to 8. This makes the
two minima, the two accepted distances and the initial far bound distinct.

The intersection shader records the incoming minimum and the distance it reports.
Check these records independently of the closest-hit result. Require the
payload to carry a float32 read of `RayTminKHR` for the minimum or `RayTmaxKHR`
for the accepted hit. In a closest-hit shader this upper bound is the accepted
distance. The masked miss and all the buffer guards still apply.

Two oblique rays check `WorldRayOrigin()`, `WorldRayDirection()`,
`ObjectRayOrigin()` and `ObjectRayDirection()` in HLSL and Slang.
The world origins and directions have twelve distinct components. Neither
direction has unit length, so normalizing it would change the reply. Each
ray passes through the box at the reported parameter `t = 1`.

The world-space probes keep the identity instance. The object-space probes
reflect the instance through the center of the box. This preserves the box
bounds while mapping the origin to `(-x, -y, 2 - z)` and the direction to
`(-x, -y, -z)`. Every component changes. Only the origin receives the translation.

Require the validated SPIR-V to carry all three lanes of the matching
ray built-in into the payload. The closest-hit shader returns this vector
and the first hit attribute. The intersection shader records the vector
independently. Check both against the host prediction on each launch, so an
identity instance cannot pass the object-space check even if both shaders agree.

The Vulkan `discard` probe checks the 4×4 RGBA32F image and the D32 depth attachment.
Fragments in the left half must leave both clears intact. The right half must store
the expected color and the raster depth of 0.375. Writing the background color
instead of discarding a fragment changes depth even when every color word matches.

The two-stream geometry probe runs in GLSL and SPIR-V. Only stream zero reaches the
framebuffer. A second Vulkan draw captures both streams in disjoint ranges, each with four
expected positions and four untouched guards. The copy adds only transform feedback
declarations to the validated shader. Both original images and both captures must agree
with a verified native reference. Point feedback cannot reveal an omitted primitive boundary
or an exchange of whole streams in time, so the checked modules must also write, emit and
end stream zero before doing the same on stream one. DXC can lower the two streams to
ordinary point emissions on Vulkan. HLSL and Slang keep their compiler results alone.

The GLSL and SPIR-V input and output checks for `EmitVertex`,
`EndPrimitive` and their explicit stream variants retain the original
compiler checks and GLSL links. The original probes have no position to
draw. A second program follows the same translation path and emits two
points or two disjoint lines in each quadrant of a 4×4 image. A pixel
comparison checks depth and coverage, including the untouched pixels.
Vulkan transform feedback checks the clip positions before projection and
the unused tail of the buffer. Both modules must write a fresh position
before each vertex and place a single cut between line segments. Explicit
stream operations require stream zero and device support for geometry
streams. A missing capture or a native mismatch leaves the row unmeasured.

Each geometry strip uses two source pairs. The original vertices are homogeneous multiples
of one point and must leave the clear frame unchanged. Translate a second program with
distinct corners through the same path. Supply one input point in each quadrant of a
4 × 4 viewport, require a fresh position per emitted vertex and verify the output mode
and maximum vertex count. The second readback checks coverage, depth, winding, reciprocal
W and untouched pixels. The original vertices can have different scales but still
project to the same point. In a third draw, a copy of the validated binary adds only
transform feedback declarations to record every original clip position in order.
Both sides must pass all three checks, including the untouched tail of the capture
buffer. Without Vulkan transform feedback the result stays unmeasured. The extra
draws do not add features or increase the denominator.

The HLSL and Slang `clip(float2)` rows and their two translation pairs keep their
storage-buffer compiler probes. Drawing those would give every fragment the same inputs
and output slot. Instead, draw the same overload with the interpolated coordinates of
a 4 × 4 image shifted by (0.375, 0.625). Either negative component must discard the
fragment. Zero survives. Check all 64 color words and 16 depth words against the host
before comparing the translation. The six surviving pixels write their coordinates
and the raster depth. Returning the clear color at a discarded pixel would still write
depth and fail this check.

The direct Slang `IsHelperLane()` rows keep their storage probes and draw an
explicit function call on the same two strips as the helper-invocation graphics
probe. Each strip covers three pixels. A visible invocation selects −1 and a
helper selects 2. At each midpoint the absolute derivative across the strip
must be 3 and the derivative along it must be 0. Separate color channels check
the two axes. All invocations evaluate both derivatives before weighting the
endpoints by zero. Only the two midpoints have covered neighbors on both sides
along the strip. Both modules must retain the Boolean query and the two
unconditional derivative instructions. The HLSL function probe runs in compute,
so neither it nor the translation pairs use this fragment draw.

Derivative rows and pairs keep their ordinary compiler and IR probes. Uniform input would give
zero gradients and drawing them would race on a single output buffer element. The Vulkan check
uses a separate fragment shader for the same overload. Four adjacent 2×2 quads have different
horizontal and vertical slopes. Every pixel writes the derivative and its own position marker to
an RGBA32F attachment. Matching slopes alone cannot distinguish fine and coarse derivatives, so
both SPIR-V modules must also contain the requested derivative instruction. Rust uses the same
Vulkan fragment profile on both sides and enables only `DerivativeControl` for fine and coarse
variants. For a matrix pair, translate the varying shader directly from the source language into
the target. Check the target spelling and compiler profile but keep the source overload's width
for both pixel comparisons. A language without that derivative mode supplies no reference.

The direct Rust `Image::sample` and `SampledImage::sample` probes run the original
storage-buffer program and its translation on lavapipe. Both pass the ordinary Rust checks
before a second build for Vulkan 1.1. Inspect the exact SPIR-V bindings, buffer accesses
and implicit-LOD sample before drawing. A one-pixel scissor on a 4 by 4 attachment gives
the fixed output slot one writer. The original coordinates select level zero. A separately
translated companion adds one base texel in X and subtracts one in Y at the covered pixel.
Its two-texel change per pixel selects level one. Check two coordinates and repeat the
second with different texture data. Each draw must return the expected RGBA32F texel,
preserve the input and both guards, and leave the other 15 pixels clear. An incomplete
comparison or a failed native reference leaves the row without execution credit.

The Rust `Image::sample_bias` and `Image::sample_with(bias)` probes retain their original
method calls. The submitted sample must consume `fin[2]` as its SPIR-V `Bias` operand.
Both varying gradients preserve the same covered coordinate. At one texel per pixel,
changing only the bias from zero to one must select level one. At two texels per pixel,
changing only the bias from zero to minus one must select level zero. Check both directions
at each coordinate and texture upload, in addition to the original uniform-coordinate draw.

The two Rust projected texture probes keep `sample_with_project_coordinate` and
`sample_with_project_coordinate_with` on the native side. Check for exactly one
`OpImageSampleProjImplicitLod` using the divisor from `fin[2]` and, for the biased
form, `Bias` from `fin[3]`. Hold the numerator fixed while changing the divisor from
one to two. Divide before applying repeat addressing. In the varying companion the same
change halves the gradient from two texels per pixel to one. Check the corresponding
mip transition, then use opposite biases at the two divisors to reverse it.

The Rust shadow probes run `sample_depth_reference` and `sample_depth_reference_with`
with a separate D32_SFLOAT image and comparison sampler. Require one
`OpImageSampleDrefImplicitLod` using the reference from `fin[2]` and the optional bias
from `fin[3]`. Vulkan compares the reference to the nearest texel using less than or
equal. Draw with the reference equal to that depth and with the adjacent binary32
values on either side. Repeat a wrapped coordinate with two sets of depth data. Hold
all references fixed across the varying bias trials. Only the first scalar in the
output buffer may change.

For projected shadow comparisons the original buffer packs x, y, the depth reference
and the divisor in that order. A fifth word holds the bias when present. Check a single
`OpImageSampleProjDrefImplicitLod` whose coordinate ends with `fin[3]`, whose reference
is `fin[2]` and whose optional bias is `fin[4]`. Apply [Vulkan projection](https://docs.vulkan.org/spec/latest/chapters/textures.html#textures-projection)
to both coordinates and the reference. At the same input position the selected
depths are 14/64 and 7/64 for divisors one and two. The reference 14/64 must pass
at both, and the next binary32 value must fail. Repeat with a varying to test mip
selection after projection and bias.

For Rust `Image::query_lod`, require a single `OpImageQueryLod`, both original
coordinate axes and ordered stores of its two result components. An axis swap can
leave both values unchanged on a square image. With a two-level view, slopes of
0.5, 1, 2 and 4 texels per pixel must return the [selected level and raw LOD](https://docs.vulkan.org/spec/latest/chapters/textures.html#textures-lod-query)
pairs (0, −1), (0, 0), (1, 1) and (1, 2). For uniform coordinates the device may
limit the raw LOD. Obtain that finite lower bound from an independent GLSL query on
the same device. Require all three uniform draws to agree below −1 and check every
varying pair, storage guard and color before using the reference. A missing or
inconsistent reference leaves the Rust rows unmeasured.

GLSL, Slang and SPIR-V interpolation probes also draw a varying companion. Read all four
samples separately. Check two explicit sample indices or two signed offsets per fragment,
including the conversion from Slang's sixteenths of a pixel. Reject dynamic or out-of-range
positions before dispatch. For centroid calls only one sample is covered on each edge.
An alternative legal centroid leaves the comparison unmeasured. The pinned DXC Vulkan
profile passes a temporary where an interpolation instruction requires an input variable,
so HLSL retains its compiler checks without this draw.

The invariant-position probes for GLSL, WGSL, Rust and SPIR-V use the Vulkan vertex
reader. Multiplying all four components by a common factor can leave every projected
pixel unchanged. A geometry stage therefore reads the four positions before division
by W. Both modules must match all sixteen clip coordinates and leave the guard pixels
untouched. The worker disassembles the validated binaries and requires `Invariant`
on the written `BuiltIn Position` output or the corresponding member of the output
block. A matching image alone cannot establish the qualifier. Naga preserves the
source coordinate space during this capture.

The two WGSL fragment sample-mask probes retain their WGSL compiler checks. Naga 30 emits a
scalar SPIR-V `SampleMask` where Vulkan requires an array (`VUID-SampleMask-SampleMask-04359`).
For these draws the harness runs naga's HLSL writer and passes its output unchanged to DXC
for Vulkan. It checks the original input location in naga's HLSL semantic before DXC numbers
the single varying at zero, validates the one-word array in the final SPIR-V and compares all
four samples independently. Both compilers appear in the run metadata. Missing compiler or
device support leaves the draw unmeasured.

The Linux job runs fifteen WebGL 2 graphics probes on headless Chromium's SwiftShader renderer.
The browser compiles the native and translated stages unchanged, each with the same companion
stage. Five vertex probes capture positions and point size by transform feedback across three
vertices and two instances. For invariant position, `spirv-dis` reads the exact compiled
vertex module reported by ANGLE through `WEBGL_debug_shaders`. Both modules must
mark the same live position member with `Invariant` and `BuiltIn Position`. An
unavailable module leaves the comparison unmeasured. Ten fragment probes use a four-by-four floating-point framebuffer.
They check pixel centers, discard, both face orientations, flat interpolation, point coordinates,
both color attachments and exact depth equality. For discard the left half must
preserve two distinct background colors while the right half must write identical
pixels on both draws. The centroid check resolves a triangle
edge with only one of four samples covered. A multiview draw checks each layer's
view ID by reattaching its texture layer to a normal framebuffer. Unsupported
attachments leave those probes unmeasured. The host verifies the native values before
judging the translation. These checks are separate from linking individual shaders on Mesa.
The fifty operator probes also expose their local scalar through a fragment output. Each
input pair gets a separate pixel. The browser checks loose uniform arrays or the equivalent
std140 block, including member offsets and array strides. The host compares all sixteen pixels
against independent arithmetic. Control-flow probes also expose changed arguments and
loop counters where available. The short-circuit test seeds the output so the two paths
without a write are observable. The early-return probe projects the local store
before each exit. The fifty-five type probes check indexing, conversions and aggregate values.
Additional color channels expose both sides of a copy and vector or matrix lanes
that the scalar result alone cannot distinguish. Fifty function probes also
run on sixteen small, exactly representable input sets. The host checks every
output lane, both matrix columns and the three integer parts written back by `modf`.
For bitcasts the worker uses unsigned views of float storage to preserve signed zero
and pass nonfinite inputs without serializing them as JSON numbers. It transports
all 96 bits of a three-word integer result in four exact 24-bit color channels.
For another 21 floating-point functions, the browser runs finite, exactly representable
arguments selected within each function's domain. The host checks each nonzero native
result against double-precision arithmetic. The relative error limit is 2⁻¹² for
`acos`, `sin`, `cos` and `tan` and 2⁻¹⁹ for the others. The fourth channel stays
exact. A translation must reproduce every component of that verified draw exactly.
Three derivative probes use both fragment coordinates to vary each argument
along a plane. The host checks the two signed slopes and the sum of their
absolute values independently for every lane.
Twenty-six uniform-block probes check each active field's type, offset, array and
matrix strides and matrix orientation before drawing. The browser binds the parameter
block separately from round-trip input arrays. For three translations that store
packed registers it verifies the register array and the exact byte extent before
uploading the same bytes as for the native shader. Fifteen texture functions and seven
resource probes sample known RGBA32F texels. The browser checks each sampler's
type, array length and texture unit. Distinct patterns expose changes to the
selected mip, layer, cube face or channel. Offset probes use a nonzero, in-bounds
constant for both observable shaders.
For structure selection the CrossGL input to the output row keeps both ternary
expressions. Its WebGL reference selects the same whole structures with branches.
The host checks the selected fields, the updated copy and the unchanged original.
For the direct input row, WebGL 2 disallows a structure as the result of a
conditional expression. Each arm assigns the whole structure and yields a
scalar member. Both conditions, the copy and its writeback remain observable.
The pair matrix and IR comparisons keep the original probe shapes.
Templates without an observable output receive no execution credit.

For WebGL 2 operators, types, control flow, uniform blocks and exact function
overloads translated to desktop GLSL or GLSL ES,
the Linux job also compares independently validated fragment colors. The original
source and translation keep their compiler checks. The extra draw may add only
a color projection and the short-circuit sentinel. For vector comparisons,
casting Boolean lanes directly to floats avoids adding a conditional helper.
Matrix columns, both outputs of `modf` and packed words have separate witnesses.
Raw word transfers preserve signed zeros and carry nonfinite inputs to
classification functions. The pair needs matching signatures.

For high-precision math, draw the same projected WebGL source in Chromium
and on the target's Mesa context before relying on its result. Each original
must meet the existing host arithmetic bounds. The two native draws must
also agree within those bounds in both directions, with an exact fourth
channel. A missing original or a difference outside the bounds leaves the
device comparison unmeasured. The translation must match the original on
its target context exactly. Both programs keep their actual input layouts,
a loose float array on WebGL and a reflected uniform block on the translated
program. The report records the browser, both drivers and how many native
components differed.

For example, the unchanged `asin` and two-argument `atan` draws pass
the direct WebGL check in Chromium on SwiftShader. With llvmpipe on Mesa
25.0.7 and 26.1.6, the same source on desktop GL and OpenGL ES exceeds
the relative limit of 2⁻¹⁹. At the first failing `asin` sample the host
expects about −1.215375 and GL returns about −1.215765. This leaves the
pair unmeasured even if the translation produces the same pixels as the
GL original. The tracker includes a separate WebGL input command so
the browser result can be checked independently of the GL driver.

For `dFdx`, `dFdy` and `fwidth`, the first draw retains the uniform argument.
A second draw varies just that argument with both fragment coordinates.
The host checks zero in each original lane and the exact nonzero slopes or
sums of absolute slopes in the second draw. Both carry the original input's
first component in alpha so the uniform remains observable even if a compiler
folds its derivative to zero. A pass requires both comparisons.

Chromium uploads loose uniform arrays. The target runs in an isolated llvmpipe
context with its own std140 block. The host verifies array types, offsets, strides,
block size, binding and output location, then checks all 64 components against
the native readback and independent host arithmetic. The target's surrounding
pixels must remain clear. Missing readbacks leave the comparison unmeasured.

The fragment stage and the probes for fragment coordinates, face orientation,
flat and centroid interpolation, point coordinates, depth, multiple render targets,
view indices and discard already write colors. Both APIs execute the original programs
without projections. The 4×4 viewport starts at the lower left, with two
extra rows and columns of guard pixels in the translated framebuffer.
Both face orientations, the last vertex's flat value and the two backgrounds
in the discarded half must match the host and the browser. If a translated program
fails to link, the host first checks the companion vertex shader against a
known fragment with the expected input before reporting a target rejection.
For multiple targets, compare both attachments independently. For point
coordinates use a single four-pixel point and check the upper-left origin.
For fragment depth, require the active depth output and run four depth-equality
draws. Each draw must leave exactly one column colored. Check guard pixels on
every attachment and pass.

In the reverse direction, llvmpipe executes the GLSL ES 3.20 source and
SwiftShader executes its unmodified WebGL 2 translation. The vertex helpers
supply the same UV coordinates at location zero on ES and through
`cgl_location_0` on WebGL. Compare the fragment stage, fragment coordinates,
face orientation, flat interpolation, point coordinates, depth, multiple
render targets and discard against the same independent pixel expectations.
An incorrect native image leaves the translation unmeasured. Replay this
direction with `--runtimes opengles-llvmpipe-to-webgl2-swiftshader`.

For the fragment stage and multiple render targets from GLSL, HLSL, Slang
and WGSL into WebGL 2, compile the unchanged source to SPIR-V and check
its interface on lavapipe. The browser links the unmodified translation to
a vertex shader supplying the same location-zero UVs. Read every RGBA32F
word from each 4×4 attachment, including signed zero. Both APIs must match
the independently calculated colors. A missing readback or a mismatch on
the original leaves the comparison unmeasured. A wrong WebGL result after
a verified original is a matrix failure. Replay this direction with
`--runtimes vulkan-lavapipe-to-webgl2-swiftshader`.

For discard, face orientation, flat interpolation and fragment coordinates
on this route, also draw the translated fragment with Vulkan's four
triangles. Rotate the vertices within each triangle so both APIs use the
same flat input. Use a clip depth of −0.25 in WebGL to match Vulkan's
0.375 window depth. Compare all 64 color words for this draw and keep
the independent browser controls, including both clear colors and winding
orders. The original discard shader must also preserve the depth clear
on the left half of the Vulkan image.

For the seven GLSL ES fragment function overloads, both original programs
write a constant color. Compile and run both untouched shaders. Require
the original colors and a separately translated pair that replaces only
that final assignment with the local function result. Check the declarations,
argument indices, sampler and call in both versions. The two derivatives
and `fwidth` also need the varying plane above. The two offset lookups need
both `(0, 0)` and `(1, -1)`. Check all 64 components on every draw against
the host calculation. An unused sampler can disappear on the constant
draw only. All draws must retain the expected block. Texture result
draws must also use the active sampler at unit eight. Each function earns at most one paired execution.

For the reverse centroid and view-index checks, require a separate control
draw on each driver. Verify the location-zero centroid input on ES and the
active `cgl_location_0` input on WebGL. Check the browser's four-sample
buffer for centroid interpolation and the two layers starting at index zero
for multiview. Mesa uses layers 1 and 2 with guard layers on either side.
An inconclusive control leaves the pair unmeasured.

The same direction checks the vertex stage, vertex and instance indices,
point size and invariant position. Both drivers must bind a four-component
position at location zero and capture the expected transform feedback for
three vertices in each of two instances, including the untouched tail.
For invariant position, also verify the assignment to the high-precision
position member in glslang's ES 3.20 tree and the corresponding decoration
on the output member in ANGLE's compiled module. An unverifiable assignment
or module leaves the comparison unmeasured. A missing decoration on an
identified output is a translation failure.

For centroid interpolation, both APIs resolve a four-sample floating-point image.
Only the sample at (3/8, 1/8) is covered on each of the four diagonal edge
pixels. Check Mesa's sample positions and draw a control to establish this
coverage before comparing the 64 components. Also require glslang's trees
for the original and translated fragments to retain the centroid qualifier on
the active UV input. An unverified declaration or an inconclusive control leaves
the comparison unmeasured, even if both images happen to agree.

For view indices, Chromium and Mesa each draw both views in a single call.
Mesa must expose `GL_OVR_multiview2` and at least two views. The host verifies
that logical views 0 and 1 map to layers 1 and 2, then checks a control draw
before running the Mesa fragment. Compare all 128 components from
each program against the expected UV coordinates, view index and alpha.
Layers 0 and 3 and every guard pixel must remain untouched. A missing
extension or inconclusive control leaves the pair unmeasured.

For vertex, vertex-index, instance-index, point-size and invariant-position pairs, both APIs
capture the original programs' interleaved transform feedback. The GL target
must accept the vec4 position at location zero and expose the expected position
and optional point-size fields. Compare all three vertices of both instances
and the untouched tail against the corresponding WebGL records and independent
host arithmetic. Equal values alone do not prove invariance. For invariant-position
pairs the ANGLE module must mark the live position member as invariant. Check the
assignment to `gl_Position` in glslang's vertex tree for the exact translated source
submitted to Mesa, using its GLSL 3.30 core or GLSL ES 3.00 profile. A missing
qualifier on that assignment is a translation failure. An unavailable compiler
tree or an unverified browser reference leaves the pair unmeasured.

Both APIs check the complete layout of the optional `Params` block before
assigning it binding 1. On Mesa, `Uniforms` keeps binding 0. The target
includes std140 tail padding beyond the last reflected field. All other
bytes match the source upload, even when the row-major matrix array
uses four `uvec4` registers in the translation. Both hosts check the final
contents of `Params` after drawing.

Sampler comparisons use independently uploaded RGBA32F mip levels and
layers. The GL program must expose the expected loose sampler type, name,
extent and initial unit assignments before the host binds each to a distinct
texture unit. Each device checks sixteen coordinates against the same
independent host calculations. Offset functions require two draws per
device. The first preserves the original `(0, 0)` argument. The second uses
`(1, -1)` at the same in-bounds coordinates. A pair earns a single passing
measurement only when both comparisons succeed. The extra shader sources
exist during execution and stay out of the stored report.

Replay with `--runtimes webgl2-swiftshader-to-opengl-llvmpipe` for desktop
GL or `--runtimes webgl2-swiftshader-to-opengles-llvmpipe` for ES.

For a local replay, install the locked Node packages with
`npm ci --prefix tools/coverage/webgpu --ignore-scripts` and set `CROSSTL_COVERAGE_PLAYWRIGHT`
to the absolute path of `tools/coverage/webgpu/node_modules/playwright-core`.
Use the system Google Chrome or Chromium, or install the pinned headless shell with
`node "$CROSSTL_COVERAGE_PLAYWRIGHT/cli.js" install --only-shell chromium`.
Select `--execute --runtimes webgl2-swiftshader`. Measured features retain the browser version,
WebGL version and renderer in their details.

llvmpipe's OpenGL lacks extensions such as the explicit arithmetic types, so when it rejects a
native GLSL probe, or a 4.60 translation it can only compile as 4.50, both run again as the SPIR-V glslang writes for
them on lavapipe. CI executes the Metal rows on the macOS job, the GLSL, SPIR-V, HLSL, Slang and WGSL rows on Mesa's
llvmpipe and lavapipe in the Linux job, and the Rust rows on lavapipe in the Rust job. The chart and `COVERAGE.md`
give each row the number of probes that ran, or mark it compile-only when the harness has no runtime for its language
(CUDA, HIP and Mojo), so that its score rests on the reference tool alone. `tools/coverage/linking.py` also
compiles and links the native probe and the translation of each supported GLSL graphics probe in an OpenGL 4.5 core
context, and of each GLSL ES and WebGL 2 probe in an OpenGL ES 3.2 context, on llvmpipe, one stage at a time as a
separable program; a translation the driver rejects or cannot link, where the native probe links, is wrong, and the
row gives the number linked.

For GLSL ES, the Linux job also dispatches eligible compute shaders in the same OpenGL ES
3.2 context. The input row compares the native probe with its round trip through CrossGL. The output row
compares the native probe with the GLSL ES generated from the corresponding CrossGL probe. Each shader
gets fresh input buffers and a guarded output buffer. Both dispatches must produce comparable evidence
before the row gets execution credit. A missing context or invalid reference cannot establish a wrong
translation. A native vector or matrix must write every component, excluding std430 padding.
Uniform probes bind one std140 block at binding 3. The host checks the reflected block size and
binding and requires the native results to vary across different inputs to the block. Boolean probes
exercise both values for each lane. For the eight unsigned atomic memory functions, each invocation
owns one output word. The host checks every native update against a 32-bit calculation, including
wraparound and both outcomes of compare-and-swap. These probes measure final values only and make
no claim about contention, ordering or the previous value returned by an operation.

Four signed atomic constructs each use a shared cell with a single invocation per workgroup.
The host verifies the expression that combines the previous and final values, including both
outcomes of compare-and-swap. The three atomic counter probes dispatch just one invocation in
total per initial value. The worker reflects the active counter binding and size, then checks
both the returned word and the final counter against a host calculation, including wraparound
at zero and the maximum unsigned word. These probes do not measure synchronization.
For translations between GLSL and GLSL ES, each side runs on its own API in a separate
worker. Both must pass the same counter and guard checks. Only a valid reference can
establish a translation error. The detail records both contexts and any desktop replay
at a lower shader version. Original compiler validation still uses the published sources.

For `memoryBarrierAtomicCounter` between desktop GLSL and GLSL ES, each API checks both
the original zero stores and a separate two-invocation exchange in one workgroup.
The native shader uses the counter fence. The translated shader widens it to
`memoryBarrier`. Both invocations increment one counter, then synchronize and read
the total. The host verifies both returned words, the final counter and all guards
at three starting values, including unsigned wraparound. It inspects the glslang
trees before dispatch, since a correct sum alone cannot establish ordering.
A confirmed missing fence or workgroup barrier in the translated exchange
is reported only after a verified native run. It earns no execution credit.
An incomplete schedule or a native mismatch leaves the comparison unmeasured.

Pairs for `texture`, `textureOffset`, `textureProj` and `textureProjOffset` keep the original
buffer-based fragment programs. One triangle over a single-sample, one-pixel viewport gives
the output slot one writer. The worker checks the stored sample, the colour attachment,
guards and the unchanged input buffer. A separate translation of a four-pixel-wide UV gradient
checks mip selection, projected coordinates and signed offsets. Both programs must run on each
API before the pair can pass. Each feature still counts once.

The direct desktop GLSL rows use both checks as well. The native fragment and its
round trip through CrossGL sample from texture unit eight. An independently written
CrossGL probe assigns its first sampler to OpenGL unit zero. The worker verifies
the linked sampler on each program and checks two texture uploads. A matching
link alone cannot give execution credit. Select the desktop draw with
`--runtimes opengl-llvmpipe`. The driver replays GLSL 4.60 as 4.50 after glslang
validates the original programs.

The eight unsigned image atomic functions also return the previous texel value. Each invocation
owns one distinct interior texel in a fresh R32UI image. The host verifies the linked image unit,
the uploaded data, every returned word and all image contents after the dispatch. A write to a
different texel is observable even if the value returned by the operation is correct.

For the five 2D storage resource probes the destination is always texel zero, so the worker
dispatches exactly one invocation. It checks the unsigned, normalized or floating-point result
in the declared format, every untouched texel and the output buffer. The two-image case must
read the first image, preserve it in full and update only the second image.

The 2D sampler probes use a 32 by 16 floating-point texture with a distinct pattern at every mip
level. The native and round-trip programs must retain their explicit units. The standalone CrossGL
probe allocates its first OpenGL texture at unit zero. The worker checks the linked sampler type,
unit and array size, then compares the two programs using the same data. Queries must report the
expected mip dimensions. For sampling, each component must track a known change to the texels
between launches, with independent changes to the two textures of an array. Fetch coordinates
and mip indices stay in bounds and projective coordinates have a nonzero divisor.

For 3D textures, layered 2D textures, cube maps, cube arrays and texel buffers, the host
computes the expected nearest texel for each invocation. The cube probes exercise three faces
without a tie for the major axis. Texel buffer coordinates cover all eight elements. Both the
sampler and image paths query the active driver for each linked unit, including array elements.

These checks exclude other loose uniforms, textures, shared memory and counters. Graphics and
WebGL probes retain their link verdicts.
Select this runtime directly with `--execute --runtimes opengles-llvmpipe`.

The native OpenCL and GLSL ES checks for `short-circuit-logic` repeat six input pairs. They cover
zero divisors and both ways to enter the second branch. Lanes 3 and 4 of every group retain their
initial output words. A native probe that deviates from this pattern cannot serve as a reference.
Once the reference matches, a missing or extra write in the translation counts as a wrong result.

The ES worker draws selected fragment stages before compute dispatches. It renders a 4 by 4
viewport inside a 6 by 6 RGBA32F framebuffer with both triangle windings. A host calculation
checks every component, including discarded pixels, the border, fragment coordinates, flat
interpolation and both attachments of the multiple-output probe. The native shader must agree
with this calculation before the translated shader can earn a readback.

A second triangle preceded by an offscreen primitive checks a nonzero primitive ID. Two point
sizes check the point-coordinate origin, each footprint and the untouched pixels around it.
For fragment depth, the worker primes each column of a DEPTH_COMPONENT32F attachment with its
expected value. Both windings must pass the equality test and fail the inequality test while
depth writes are disabled. This verifies the depth result without relying on the colour alone.

For direct ES derivatives, three smooth input planes have distinct, nonzero slopes along each
axis. Per-pixel outputs expose every signed derivative or absolute width and an independent
varying in alpha. Pair and IR checks keep the original buffer-based probes.

Direct ES fragment samples use a 16 by 16 RGBA32F texture with five distinct mip levels.
A four-pixel span selects level two, or level one after projection by two. Signed offsets
wrap across opposite edges. The worker checks the linked sampler type and unit and every
channel of each output pixel. The second draw changes the texels on all levels. Pair and
IR checks retain their storage buffers.

The vertex checks use transform feedback before clipping. Three positions across two instances
expose both indices, all four position components, point size and signed clip or cull distances.
Four guard words catch extra writes. Each extension still requires its independent driver
validation. Position values alone cannot verify an invariant declaration.

For invariant position across ES and Vulkan, both stages receive the same four
vertices. Transform feedback on ES and the geometry reader on Vulkan capture all
sixteen clip coordinates and check the guards. Verify the qualifier on the actual
position output in the ES compiler tree and the Vulkan module. A bad native
reference, an unreadable tree or a module rejected before a draw receives no
execution credit.

Geometry stages receive two primitives with distinct positions, including adjacency vertices
where required. The worker checks the linked input and output topology, maximum vertices and
invocation count before drawing. It compares every emitted position in order and the four
untouched guard words with an independent host calculation. This also checks both invocations
and all vertices of each line or triangle strip.

For mixed OpenGL ES and Vulkan geometry pairs, both devices receive the same four
primitives. With two invocations per point, the ES transform feedback buffer holds
eight clip positions in order followed by four guards. Vulkan observes the ordered
contributions of both overlapping points using a floating-point blend. The native
program must match the expected values for its own API before a mismatch in the
translation can be counted.

The line and triangle strip probes initially emit scaled versions of one clip
position. ES reads each endpoint and four guard words. Vulkan checks that all
pixels remain clear and uses a separately validated transform feedback copy
to read each clip position and all remaining buffer slots. An independently
translated companion moves the endpoints
apart. ES reads the resulting positions and Vulkan checks the line length or
triangle winding, depth, reciprocal W and untouched pixels in four quadrants.
Each original must agree with the expectations of its own API before a
translation can earn a measurement. A missing companion or unsupported
Vulkan transform feedback leaves the pair unmeasured.

Tessellation evaluation uses a companion control stage with one writer per patch constant.
An independent draw measures the tessellator's input coordinates and primitive order. The
worker checks linked modes, the mesh, winding and guard words before using these coordinates.
Power-of-two inputs let the host calculate each expected position exactly, including the
driver's quantized centre of the fractional-even mesh. Both programs must produce the expected
bytes in order. A missing or invalid coordinate draw leaves the row unmeasured.

The two outputs must match bit for bit, so a probe must compute a result that the compiler's permitted rewrites
cannot change. A product that feeds a sum should scale by a power of two, which is exact, so contracting it into a
fused multiply-add gives the same value. Constants should sum exactly before an input joins the sum, because Mesa
reassociates additions that the SPIR-V does not mark `NoContraction`.
The remainder is the one exception. CrossGL's `fmod` is the exact remainder of C and MSL, while the Vulkan precision
table gives SPIR-V's `OpFRem` the error inherited from `x - y * trunc(x / y)`, which lavapipe computes. So where the
native probe of an `fmod` runs as SPIR-V that uses `OpFRem`, a translated word also matches when it is the exact
remainder of the probe's arguments.

If glslang specifically rejects `GL_EXT_clip_cull_distance` or
`GL_OES_viewport_array` as unsupported, the ES clip-distance, cull-distance and viewport-index probes
can instead use an ES driver advertising that exact extension. Both original and translated shaders must
compile and link in the same ES 3.2 context without source changes. Each feature records the driver's name
and version alongside the glslang diagnostic. In the translation matrix, the driver checks the target's
own ES probe alongside the shader translated from the recorded source language. Without such a driver
these probes stay untested.

`vulkan-lavapipe-to-opencl-pocl` compares scalar operators, control flow and
types in desktop GLSL 4.60, HLSL, Slang, WGSL, Rust and SPIR-V with their generated
OpenCL C kernels. glslang, DXC, slangc, naga and rust-gpu each receive the original compute shader
with its declared workgroup size and storage bindings intact. The Vulkan
conformance worker validates and dispatches each SPIR-V module on lavapipe in
the environment selected for that module. For HLSL, Slang, WGSL and Rust
the OpenCL buffer arguments must retain their source names, positional order
and scalar types. Rust inputs must be immutable storage slices translated to
pointers to constant elements. Only the output slice is mutable. The scheduled
matrix uses the installed rust-gpu compiler and its normal compute profile.
For SPIR-V inputs, the original GLSL establishes that each invocation owns its
storage addresses. The host validates and runs the exact module handed to
the importer. The set-zero bindings determine the inputs and output, while
the module’s storage variable declarations determine the order of kernel
arguments. For example, a shader that declares binding 1 before binding 0
can have the output as its first OpenCL argument. Neither value comparisons
nor readback guards depend on guessing the order from the generated writes.
An absent compiler or an unverified layout leaves the pair unmeasured.
All storage accesses must belong to the current invocation. The unsigned
wraparound probe stores four exact words per lane at offsets 0, 64, 128 and
192 on its 64-lane grid. Both the Vulkan and desktop GLSL routes verify all
256 words before checking the output guard. The host checks every result word against an
independent calculation before dispatching the translation on PoCL with
the same inputs. Both devices must preserve the inputs and trailing guards.
A missing reference or a disagreement with the independent calculation
leaves the pair unmeasured. Signed zero and intentionally unwritten lanes
remain observable. This profile provides Vulkan evidence for desktop GLSL.

Explicit replay with `--runtimes opengl-llvmpipe-to-opencl-pocl` runs these
same original shaders on desktop OpenGL instead. The live llvmpipe context
must expose OpenGL 4.6 and GLSL 4.60 without version overrides. A lower
version leaves this profile idle. Each profile uses its own reference
readbacks and the same independent word and guard checks. The default
remains Vulkan and a failed comparison never retries on the other device.

`opencl-pocl-to-opengles-llvmpipe` compares eligible OpenCL C to GLSL ES compute translations.
The original kernel runs on PoCL with fresh buffers. The host checks its 64 results against
independent definitions of the operators, control flow and types, including lanes left unwritten.
Scalar function readbacks also check the individual bits of `as_type` transfers, including NaN
payloads, ties and sign bits for rounding, both outcomes of `step`, and scalar `distance`
on exact binary fractions. Adjacent inputs are accepted only in read-only initializers.
The OpenCL C `fma` probe reads three adjacent values. The host forms the exact
sum in integer units of 2⁻²⁶ and rounds it once to binary32. Two opposite-sign
cancellations distinguish a fused operation from a separately rounded product
and sum. A split result on ES counts as a device disagreement even if the
ES implementation allows it. This requirement comes from the OpenCL source.
For signed atomic AND, OR, XOR and exchange, each invocation updates its own preloaded slot
and records the previous word 64 slots later. The host verifies both ranges independently.
The two legacy spellings and the explicitly relaxed C11 calls test values without contention.
These launches do not test synchronization between invocations.
For probes with helper functions, types or constants before the kernel, the complete original
program must match the source template. Both compilers receive the whole program. Each
OpenCL program-scope constant reserves its original binding before the ES storage buffers,
even when ES emits an ordinary constant. The host computes the first buffer slot from
the original OpenCL declarations and checks every ES binding, name and element type.
Only then does llvmpipe link and run the unmodified ES translation with the same inputs in a
separate ES context. The input buffers and eight trailing guard words must remain intact.
Every output bit counts, including the sign of zero. A result can therefore disagree with the
original kernel even when the ES language permits the observed behavior. An unsupported layout,
an absent driver or a failed reference check earns no execution. This comparison uses neither
a target-language substitute for the original kernel nor the Vulkan execution cache.

In the reverse direction, `opengles-llvmpipe-to-opencl-pocl` starts with the complete ES
compute probe for an operator, control-flow construct or type. The buffer names and types
in that source determine the OpenCL argument order. Before launching the translation, the
host verifies the native 64 words on llvmpipe against the same independent definitions.
A native discrepancy, including loss of a zero sign, leaves the comparison unmeasured
with a reference diagnostic. PoCL runs only kernels with the expected argument types,
one work-item per work-group and per-invocation buffer indexing. Each readback checks
both the input buffers and the trailing guards. Either mixed runtime selects only its
own direction. Selecting both devices allows both directions.

The reverse vector checks retain the ES overload, including when the matrix selects
a scalar OpenCL operation with the same semantic key. Both std430 and OpenCL arrays
give each three-component vector a four-word stride. The checks compare all 192
defined components, skip only the fourth padding word of each element and verify
the eight guard words after the array. Bit transfers retain NaN payloads and signs.
Rounding probes include exact ties, and `step` includes equal operands. The scalar
`distance` result uses three-component differences with exactly representable lengths.

The two `cross` probes use different operand widths. Each moves a window over
integer eighths chosen for exact products, differences and 64 distinct results.
The ES source has two `vec3` operands and three defined output words per lane.
OpenCL C reads two `float4` values, ignores both fourth inputs and writes positive
zero in the fourth component. That direction checks all 256 defined words.

The scalar and vector `sqrt` probes start with exact binary roots and square
them to build finite inputs, retaining each sign of zero. The reciprocal-root
probes use only positive powers of four with exactly representable answers.
Both directions require every result bit and span inputs from 2⁻¹²⁶ to 2¹²⁶
without relying on subnormal support or a particular rounding tolerance.

For the unsigned ES atomic AND, OR, XOR and exchange probes, each invocation has a
distinct preloaded word. The second 64-word region records the complement of the
returned word. Both regions must match the independent host values. Before a launch
PoCL must confirm that the size and alignment of `atomic_uint` match those of `uint`.
These disjoint accesses measure values and do not establish ordering between lanes.

The shared signed atomic compute probes have exactly one invocation per group.
The source and translation each initialize a local integer from the same input.
Every output must preserve the value returned by each operation and the final
cell encoded in that invocation's float. Signed inputs exercise both sides of
the min/max limits and both outcomes of compare-exchange. The host checks
all inputs and eight trailing guards. These checks do not measure contention
or ordering between invocations.

The direct ES and OpenCL C workgroup index comparisons require two launches in each
direction. The original single-invocation group stays intact. A second native
program changes only the group size and the address calculation before translation.
Eight groups of four by two invocations cover 32 columns and two rows. The independent
reference distinguishes local X from the linear index on row two and the group
index from global X in every group. It checks the X dimensions of group size and
group count as well. Each direct or helper probe needs both readbacks, all 64
input and output words and eight untouched guards. Failed native checks and
missing companions leave the existing cell unmeasured.

The OpenCL C and ES compute-stage pair copies 64 distinct words, including
both signs of zero. The helper pairs read the global invocation ID, pass a
buffer through nested calls or update an element twice. A separate host
calculation checks every lane before comparing the unmodified translation.
The target template bounds the accesses and never supplies a result. A
translated OpenCL helper that accepts a generic pointer to a global element
requires the device's optional generic address space support. Without it
the pair receives no execution credit.

The paired shared-memory probes also retain their original single-invocation
program. A second translation runs 32 groups of two invocations. Each lane writes
one private part of a shared tile, synchronizes, and reads its peer's element.
In a loop, another barrier protects the next write. The host checks the access
schedule before dispatch and independently computes the expected result for
every invocation on each launch. Both launches need a valid native readback,
unchanged inputs and intact output guards. They contribute one result per pair.
These cases establish the observed exchange on the selected devices. They
do not measure visibility across workgroups.

The sampled-image pairs run the original programs on PoCL and OpenGL ES.
Each device gets two independent RGBA32F uploads. For 2D, array and 3D
textures, 64 coordinates exercise every column, both sides of the normalized
range and nearest sampling with repeat and clamp to edge. For a buffer texture
the probes mask signed indices into all eight texels. The host checks every
returned word for both uploads, input buffers and trailing guards. Reflected
ES sampler units must match the language-specific binding. Separate
texture and sampler declarations that require Vulkan remain outside this path.

The OpenCL C and ES storage-image pairs write a fixed address. The runner
dispatches exactly one work item per program to avoid competing writes.
It checks the scalar result and the full image on each device, including
neighboring texels, array layers, depth slices and raw normalized bytes.
The read-write probe starts with a distinct value at each pixel. Unsupported
3D writes, read-write access or unknown coordinates receive no execution
credit. These measurements do not establish synchronization across invocations.

The OpenCL C and ES storage-buffer pairs use the same 64 input records in
both programs. A separate host calculation checks the native result before
comparison. Both layouts must agree on every field, including the four vector
lanes and the integer after a three-element array. These scalar and four-component vector records
have no padding. The host checks every word, all input buffers and eight trailing
guards. Signed arithmetic stays in range and unsigned arithmetic wraps before
the logical shift. Unknown strides, indices or element types stay unmeasured.

For records containing a three-component vector followed by a scalar, the
source language determines both buffers. OpenCL float3 occupies sixteen
bytes and the scalar starts at byte sixteen. The comparison reads words
0, 1, 2 and 4 of each eight-word record after checking the entire allocation
and its trailing guards. Unnamed OpenCL padding has no defined value. The ES
std430 probe packs the scalar at byte twelve in a four-word record. A second
ES probe names the padding fields explicitly. Its eight-word records must
preserve every named field, including the initial values of unwritten ones.
Unverified strides, offsets outside a record and mismatched helpers prevent
dispatch.

The direct ES and OpenCL C uniform pairs exercise four uploads per program.
Each launch uses 64 input lanes, fresh buffers and eight trailing guard words.
The OpenCL kernel receives the last argument by value. ES receives the same
logical data in a std140 block, with the binding determined by the source
contract. An ES source specifies slot 3. An OpenCL source places the block
after its storage arguments. The host checks the linked ES block's binding
and size and verifies the OpenCL declaration before passing argument bytes.
A scalar needs four OpenCL bytes and a sixteen-byte block. For a float3
followed by a scalar, the scalar starts at byte sixteen in the OpenCL source
and byte twelve in the ES source. The independent host calculation checks all
four outputs word for word before the translation can receive a result.
Each pair counts once.

The OpenCL C rows run compute probes with known storage layouts on a PoCL CPU device with PyOpenCL. Each pair uses the
same device and input words. Each launch gets fresh buffers. Most use 64 work-groups of one work-item. The host
accepts a known layout with up to three global input buffers and one output buffer, indexed by the global
invocation ID. For signed integer atomic probes, the output is preloaded and each work-item updates
its own slot. Legacy signed updates and C11 signed fetches, exchanges and loads store the
returned word in a separate slot. The host checks it against the original preload, independently
of the operation's final value. Loads must leave the entire first range unchanged. A C11 probe
uses the same ordering for the second store as the original operation.
Loads, increments and decrements need no additional input buffer. The host verifies the device's
atomic word size and alignment and checks native results against signed integer arithmetic before
comparing the translation. These checks cover the resulting values. Contention and memory ordering
require separate tests. The legacy signed compare-and-swap probes cover matching and nonmatching
operands. Their generated helper uses a strong device-scope comparison with a private expected
word. The host checks the helper and its single call before running the entire translated source.
Weak exchanges, loads without a visible result and operations on flags remain
compile-only. The host checks all output words, eight guard words and every input word after the launch.
Integer results must match bit for bit, including words that look like floating-point NaNs.
A failed native launch or an incomplete reference leaves the probe unmeasured at runtime. After a successful
reference, a rejected translation, a changed input or guard, or different results count as wrong. The
translation matrix uses the separate comparisons described above.

The direct OpenCL C rows use the same 64 signed inputs and independent
calculations as the three ES helper pairs above. Both directions retain the
native kernel Clang checked. The host verifies the buffer accesses before
launch, including the explicit global pointer to the current work-item's
output element. Each native float result must match the expected bits before
PoCL runs the translation. A missing second update changes every output.

OpenCL C probes query the local X coordinate, local linear index,
group X coordinate, number of X groups or local width both directly and
through a helper. The direct queries keep the original input buffer,
including the tail beyond the 64 active words. One invocation per
group can hide a swap between two of these queries. Each direct row keeps
the original pair and also translates a 32 by 2 grid of 4 by 2 workgroups
in the same direction. The second row of the grid distinguishes local X
from the linear index. Both layouts need complete references and matching
translations. They contribute one device comparison per feature.

Six OpenCL C shared-memory profiles in both directions keep their original
one-lane computation. In a second dispatch, each of two work-items writes
its own element, waits at a local barrier and reads its peer's value. The
loop adds a second barrier before reusing the tile. Both native grids must
match independent host calculations. The original and the companion
translation then run unchanged with fresh inputs and guards. A missing
barrier or an unrecognized access schedule leaves the comparison unmeasured.

Direct OpenCL C storage checks compare every word of each record against
the native kernel after checking the native result against the host. Read-only
scalars, four-lane vectors, paired scalars, copies, nested records and arrays
inside records have no unspecified padding. A shifted store fits in the trailing
guard and fails the comparison. Layouts with three-lane vector padding stay
outside this check.

Seven direct OpenCL C image queries take one read-only image after the output
buffer. The host checks the dimensions and channel format of two distinct images
before dispatch. The 1D array has an explicit layer count. No query reads a
texel. Each native launch must return the requested width, height, depth,
layer count, channel order, channel data type or both components of the 2D
dimensions for all 64 work-items. The direct array query stores both words of
the layer count in a `uint2`. Compare the translation on both images,
counting each row once. Mip levels and multisample counts stay outside this
profile.

The direct `read_imagef`, `read_imagei`, `read_imageui` and corresponding
`write_image*` probes compare two 15×14 images with different data and
coordinates. Each launch gets a fresh image whose dimensions, format and
contents the host verifies before dispatch. Pixel coordinates for reads
exercise nearest sampling and clamp-to-edge. Each of the 64 writes owns a
distinct pixel. The host reads the entire image after each launch, including
untouched pixels, alongside the original output buffer and its guards. A
write probe can still return zero when the translated store is missing.

OpenCL C leaves the channel count to the host. Use RGBA for the unqualified
native programs. For output, keep the CrossGL storage layout in the execution
cache key and bind the declared single-channel or four-channel view. The
four-channel integer test is a separate control. It contributes no additional
coverage. Half-precision image overloads stay outside this profile.

The OpenCL C rows store the low and high words of each scalar `long` or `ulong`
conversion from `float` in a `uint2`. The host computes both words from the same
binary32 inputs. Inputs include halfway cases and values beyond 32 bits. Only
saturating conversions receive out-of-range values, infinities and NaN. For
`upsample(int, uint)`, the low word must match the unsigned argument and the
high word must retain every bit of the signed argument. A failed native check
leaves the runtime comparison unmeasured.

The scalar OpenCL C calls to `fract`, `frexp`, `lgamma_r`, `modf`, `remquo` and `sincos` store both the return value
and the value written through the private pointer in a `float2`. The host checks both lanes against
the same binary32 inputs. These include both signs of the quotient and of the gamma function.
Only the native sine, cosine and log gamma checks use an absolute tolerance. The comparison
between kernels remains bitwise for these finite outputs. Exact checks include the sign of zero.
Four generated helpers use a private scalar out argument. The host checks its declaration, writes
and call site before launching the original source. More complex helpers, including the
`sincos` round trip, leave the probe compile-only.

The OpenCL work-item query probes use a one-dimensional grid with zero offsets and one work-item per
group. The host checks linear IDs and the default values of queries for the inactive dimension.
Workgroup votes, broadcasts, reductions and scans run all 64 lanes together. The host checks native
results against the whole group or each prefix, including the exclusive scan's initial value. Small
integer-valued floats keep all intermediate sums exact. A nonzero vote is true. An unwritten output
still fails the check. A changed group size or an unfamiliar local-memory layout stays compile-only.

The six subgroup queries, broadcast and two shuffle probes require a verified subgroup of 64
consecutive lanes. A separate dispatch checks lane IDs and the shape of the subgroup. The host
also queries the width and count of both compiled kernels. Missing extensions, an unfamiliar
lane layout or a different subgroup shape leave the check unmeasured. Non-uniform subgroup
arithmetic and votes require additional extensions and stay compile-only on this host.

The scalar OpenCL C `round` and `rint` probes run twice on PoCL. The first dispatch
retains the original inputs. The second exercises signed zero, positive and negative
ties and adjacent binary32 values. The host checks both native readbacks before
running the translation. Exact words distinguish ties away from zero for `round`
from ties to an even integer for `rint` and preserve the sign of zero. Both
dispatches count as one feature on the same device.

The scalar OpenCL C `logb`, `minmag` and `maxmag` probes also run twice. Alongside
the usual positive inputs, PoCL receives both signs of zero and infinity, subnormal
values, neighboring exponents and ties between opposite signs. The host derives
exponents and selects by magnitude independently. Both native readbacks must match
every expected bit before the translated kernel runs with the same two uploads.
The round trip executes the complete generated helper, including its tie breaker.

The OpenCL C probes for `convert_float(int)` and its four rounding modes include both signed limits
and positive and negative halfway values at every spacing above the exact integer range of binary32.
The host uses integer arithmetic to choose the representable neighbor, including ties to even, and
checks the native word before comparing the translation. The device runs the full round trip,
including its scalar rounding helper.

For scalar float conversions to signed and unsigned 8-, 16- and 32-bit integers, the host also checks
the native result independently. It exercises both odd and even halfway values and stays in range
for unsaturated conversions. Saturating conversions also see the destination limits, values outside
those limits, infinities and NaN. The host recognizes a single pure scalar conversion helper before
the generated kernel and compiles the complete translation. A native disagreement leaves the result
unmeasured and goes to the OpenCL probe report. A disagreement with a verified reference goes to
the corresponding input or output bug report.

The signed scalar integer probes also use negative arguments, the limits of a 32-bit word,
overflowing saturating operations and products with nonzero high words. The host calculates
the result with unbounded integers before comparing the final 32 bits. For `mul24` and `mad24`,
both factors are signed 24-bit values and the product and sum fit in a signed word. The host
checks the six scalar helpers emitted for bit counts, rotation and halving addition before
launching those round trips. The 64-bit result of `upsample` does not fit this check.

The OpenCL C vector probes check each output lane against independently computed words. The
`vloadn` and `vstoren` rows exercise four floats at each of four bounded offsets in a private
array. The `shuffle` and `shuffle2` rows check both selectors, including masks with high bits set.
Small integer-valued operands keep all three components of `cross` exact and its fourth lane must
be zero. The vector memory checks exclude the half-precision overloads.

The direct OpenCL C rows use full-width buffers for seven binary64 bit casts and the
five `convert_double` spellings. On a little-endian 64-bit PoCL device with `cl_khr_fp64`,
the host checks both words of each native result before comparing the translation.
The bit casts preserve the original bits, including the sign of zero. Widening a finite
binary32 value is exact in every rounding mode, so these checks cannot distinguish
equivalent rounding suffixes. The pair and IR probes keep their original layouts.

The eight packed byte dot products use adjacent 32-bit words. The host unpacks each byte
with the signedness of its operand and applies saturation after adding the accumulator.
Signed accumulators have their own buffer. Unsigned ones use the next packed word.
The device compiles the complete helper, including the output probe's conditional vector
fallback. A device that cannot compile the native packed operation supplies no readback.

The scalar relational probes cover equal arguments, signed zeros, both infinities and
unordered comparisons with a quiet NaN. The host checks both outcomes for each predicate.
Scalar `all` and `any` read the sign bit of an integer, while `select` uses any nonzero selector.
The two selection probes compare exact words using finite operands.

For the scalar 32-bit `as_float`, `as_int` and `as_uint` casts, the original word is the
expected result. The host verifies both signed zeros, the smallest and largest normal
magnitudes and neighboring values around one before comparing the translation.
For `as_char` and `as_uchar`, every individual bit and its complement appear in the
input bytes. The host checks the full output word after sign or zero extension.

To measure both directions with the pinned packages below, run
`CROSSTL_COVERAGE_CLANG=clang-18 python -m tools.coverage run --backend opencl --execute --runtimes opencl-pocl --strict --output opencl.json`.

A separate OpenCL C device test checks one-dimensional dispatch, global invocation IDs and two typed global buffers.
With PyOpenCL and a device that supports kernel compilation (such as PoCL), run
`CROSSTL_COVERAGE_CLANG=clang-18 python -m pytest tests/coverage/test_opencl_readback.py`. It checks the entry point
and required work-group size, then compares two work-groups' output and both untouched guard words to a NumPy
reference. The Linux Coverage job requires this check on PoCL. It also translates every native OpenCL C probe
to HLSL for DXC, including operations without a partner in the HLSL output row. These compatibility tests do
not contribute to the language scores or matrix. To reproduce them on Linux x86-64 after measuring the OpenCL C
rows, install `pyopencl==2026.1.5` and `pocl-binary-distribution==7.2` alongside pytest and NumPy, put DXC on
`PATH`, then run

```sh
CROSSTL_COVERAGE_CLANG=clang-18 CROSSTL_COVERAGE_CHECK_OPENCL=1 python -m pytest -qs \
    tests/coverage/test_opencl_readback.py tests/coverage/test_opencl_hlsl.py tests/coverage/test_opencl_image_probes.py
```

The OpenCL C image checks bind RGBA32F, RGBA8 and R32UI views on PoCL. The first two use identical
kernel text. The host chooses the format, so the importer receives `storage_image_formats` for the
normalized and single-channel probes. The native kernel, its round trip and the CrossGL output each
write one texel. The tests compare the full image, the input buffer and the guarded output buffer.

The matrix still runs the target language's own probe beside the translation. In the normalized image
probe CUDA and HIP quantize the input before storing a raw `uchar4`. Their translations write RGBA8UI
and the reference writes RGBA8. Each must store the same four bytes and preserve the other texels.
A conflicting explicit pixel format counts as wrong only after a successful reference readback.
A different binding number or an inferred format for an untyped SPIR-V image cannot prove that error.

The scheduled and manual Linux resource checks also run the original OpenCL C sampler probes on PoCL.
They compare the exact pixels with GLSL, HLSL, Rust, Slang, SPIR-V and WGSL output on lavapipe. The WGSL
shader reads a 1D array as a single row of a 2D array. PoCL needs image support for read-only RGBA float
textures, including arrays. The tests verify both array layers are available, change the sampler from repeat
to clamp, and check that the input and output guard are intact. They run after the coverage upload and
leave matrix scores and stand-in comparisons unchanged. With the Linux Coverage job's compilers and
devices installed, run

```sh
CROSSTL_CONFORMANCE_MESA=host CROSSTL_CONFORMANCE_NATIVE=1 python -m tools.pytest_required -q -rs \
    tests/conformance/test_opencl_sampling.py
```

Every coverage probe has a shader entry point. The input row checks that the CrossGL import contains code before
translating it back. The input, output and matrix probes also check the translated source after the compiler accepts
it. A library can compile without a kernel in CUDA, HIP or OpenCL C, without `main` in GLSL and GLSL ES, or without
a top-level function in Mojo. The requested stage must also survive in WGSL and in the explicit entry points
of Rust, Slang and SPIR-V modules. Losing the probe's entry point counts as a wrong result.

For CUDA, HIP, OpenCL C, GLSL, GLSL ES and Mojo, the checker also catches an empty compute entry when the
original probe writes an output. For Mojo this check applies only to a single undecorated function
containing just `pass` or a bare `return`. For CUDA, HIP and Mojo, the checker also catches a single
entry that keeps the expected scalar inputs but reduces the probe to local initializers. Helper definitions,
renamed buffers and unfamiliar pointer accesses leave this check inconclusive.
The OpenCL C rows compare known scalar buffer layouts before dispatch.
A missing output argument, an unused read-only output or a direct vector store at the scalar index
counts as a wrong result even if Clang accepts the kernel. These source checks give no execution credit.
Different launch shapes and unrecognised storage layouts alone do not establish a failure.

Each probe ends in one outcome: `supported` (translates, validates and, when executed, matches), `refused` (CrossTL
raises a typed diagnostic), `wrong` (invalid or divergent output, or output with a comment saying CrossTL wrote a
placeholder) or `untested` (no validator available). The score
for a backend and direction is `supported / (supported + refused + wrong)`; `untested` is reported separately.

A compiler timeout leaves the verdict unknown. A probe whose native reference timed out remains
`untested`. A translation whose validation timed out stays in the `wrong` count so a slow compiler
cannot raise the score. Both carry `validation_timeout` with the validator identity. The tracker
groups these checks with the affected validator and keeps previous shader findings open until
fresh evidence arrives. Only a successful check with the same validator clears the timeout.

`python -m tools.coverage run [--backend B] [--direction input|output]` runs the probes locally and writes
`coverage.json`. A language whose reference tool is missing comes out untested; `python -m tools.coverage tools`
shows which tools a local run will find.

For a Vulkan matrix comparison the reference and translated shader must both produce SPIR-V.
If the reference compiles and the translation fails this step, the feature's `unrun` entry
identifies the target compiler and quotes up to six lines of the diagnostic. It identifies a
target-language reference when one stands in for the source. These probes keep their original
validation verdict and receive no execution credit.

Slang 2026.20 fails to emit SPIR-V for the native `dst(float4, float4)` compute probe
with E29000. The Slang rows retain this direct check. For translations to GLSL, GLSL ES,
HLSL and Rust on lavapipe, the matrix sends the original Slang source through its HLSL
target. DXC must validate that HLSL and lower it to SPIR-V using Direct3D buffer layout.
The report names this path in `reference_compiler` and records both compiler versions.
The translation still uses its own compiler. Before comparing it bit for bit, the host
checks the native result `(1, a.y * b.y, a.z, b.w)` in all 64 invocations and every
untouched output word. A failed reference leaves the comparison unmeasured.

GLSL ES compute pairs run on Vulkan alongside GLSL, HLSL, Rust, Slang, SPIR-V and WGSL.
glslang reads the original ES version and precision declarations when lowering either end.
The runtime records the Vulkan device that performed the comparison. An ES probe never
stands in for another source. The GLSL ES rows use the ES context for ordinary shaders.
For the Vulkan constant probes, the host checks both compiled layouts for the
push constants at offsets 0 and 4, the block at offsets 16 and 20, or the uniform in descriptor
set 1 at binding 3. It dispatches with two different constant uploads, checks each native
result against 64 exact binary32 values, and compares both readbacks. These results carry
the Vulkan runtime and provide no evidence of an ES link or dispatch.

The Vulkan `shared-sampler` probe binds two separate sampled images and one sampler. It uses
two distinct sets of texels because the default images alone give equal sums when swapped.
The host checks every nearest sample against the texture data and verifies the descriptor
set, binding and format of each resource before dispatch.

The fixed-workgroup specialization probes run with the module default and again with a
typed override for ID 0 at Vulkan pipeline creation. The host checks the scalar type and
width, the shared array length when present, and 64 exact values in each readback. A
default-only execution cannot establish that the translation preserved specialization.

The workgroup-size probe checks a three-component unsigned `WorkgroupSize` with only X
controlled by ID 0. Its module default launches 64 groups of one invocation. The override
launches 16 groups of four, so both dispatches cover exactly 64 lanes. Unrecognized group
layouts are rejected before creating either pipeline.

Use `--execute --runtimes vulkan-lavapipe` to replay a Vulkan comparison on Linux. For a mixed
WGSL comparison, use the recorded runtime name as described above.

For CUDA, HIP and OpenCL kernels the importers reserve bindings for program-scope constants
before the kernel's storage parameters. The matrix derives this offset from the original
probe declarations. It binds the translated shader at those slots and the target-language
reference at its own slots. The host checks both interfaces and compares the same input
bytes. An unexpected slot still prevents the comparison. Running the target pair provides
no evidence of native execution on the source platform.

The `imageStore` and `textureStore` function probes on desktop OpenGL and Vulkan write
zero to their output buffers. Four invocations write distinct RGBA32F colors to the
pixels (1, 2), (2, 3), (3, 0) and (0, 1) in a 4 by 4 image. The host checks all four
colors, the twelve untouched pixels and the four output words. A failed native check
leaves the comparison unmeasured. The direct OpenGL ES host uses its own two image sizes.

The HLSL `cross` probe writes a `float3` every twelve bytes. The Slang translation requests
`ScalarDataLayout`. On lavapipe, the harness carries that request into SPIR-V validation only
after checking both compiled modules. They must bind a float input and a packed `float3` output
at slots 0 and 1 of set zero, each starting at offset zero. The shader loads and stores remain
unchanged and both programs must compute the same output.

Some generated compute probes declare a float input at binding 0 solely for the host.
Rust can omit that unused declaration. A matrix comparison can still run if the original
probe has no input reads and the other module's SPIR-V uses the descriptor only in its
declaration and metadata. Binding 0 must be vacant in the Rust module. Both outputs must
remain at binding 1. The host supplies the same guarded buffers without changing either shader.
Slang probes that need only those two buffers pin the slots explicitly when the input
is unread. The check recognizes Slang's nonsemantic debug record for a global variable.
An actual buffer access still prevents omission.

Slang's `loadAligned<4>` and `storeAligned<4>` probes dispatch one invocation on lavapipe.
The host supplies the device address of a separate guarded allocation through uniform
binding 0. It verifies that the shader accesses a single signed 32-bit word through that
entry, directly or by casting its unsigned 64-bit value. The ordinary input and result
use bindings 1 and 2. The native result, pointed-to word and guards must match the host
expectations before comparison. A store also writes zero to the result buffer, so comparing
that buffer alone would miss an incorrect store. Other pointer layouts remain unmeasured.

Slang's `defaultGetDescriptorFromHandle`, `getDescriptorFromDynamicResourceHeap`,
`getDescriptorFromExplicitHeapIndex` and `nonuniform` rows select one of two
read-only storage buffers from descriptor set 1. The host verifies the original
and translated SPIR-V bindings, element types, strides and bounds before dispatch.
It switches the uniform handle or reverses the alternating indices on a second
launch. Both native launches must return all 64 expected binary32 words and
preserve the inputs and guards. A missing launch or unavailable descriptor
indexing leaves the comparison unmeasured. Each row still counts once.

Rust probes of glam's square matrices store every result column in a separate vector.
For instance, the first three columns of `Mat4::from_translation` are constant and
only the fourth observes the input. Each invocation gets a disjoint range of up to
16 words. A `Mat3` column preserves the padding word in its own slot. For double
matrices each column uses the same float-buffer conversion as the first.
The four `Mat4` constructors that require a unit axis or quaternion read
overlapping inputs. The host cycles component magnitudes and preserves the
seeded signs so that every lane receives a normalized vector.

For the fourteen `Mat4` methods that only select, rearrange or change the signs
of words, the Vulkan host also constructs each result directly from the input
buffer. It checks the native output bit for bit before judging the translation.
This includes the fourth column of `from_translation` even when both shaders
agree. Slice constructors use the start of the buffer for every invocation.
Other constructors and methods use each invocation's own starting offset.

The Rust `RuntimeArray::index` and `RuntimeArray::index_mut` probes load a word through
a permuted index. Rust casts an unsigned 32-bit input word to `usize`, while CrossGL reads
the same word as `uint`. Before dispatch the host checks both SPIR-V modules for unsigned
32-bit arrays at offset zero with a four-byte stride. The indices and results use bindings
0 and 1. The array is at binding 8 in Rust input and its round trip, or 2 in CrossGL-generated
Rust output. Neither method should modify the array. The host checks all eight native words
against the expected permutation before comparing the translation.

The HLSL `unsized-array-of-textures` probe uses a
[fixed Direct3D descriptor range for an unbounded declaration](https://learn.microsoft.com/en-us/windows/win32/direct3d12/resource-binding-in-hlsl).
WARP binds two consecutive textures only after the signed DXIL shows that
the sample index comes from input word zero and is masked to one bit. Two
dispatches select the two views independently. The host checks every native
red channel at the wrapped point coordinates before comparing the translation.
Other unbounded accesses require their own bounds check.

The HLSL `Append` and `IncrementCounter` probes dispatch one invocation to fix the queue
index. Their ordinary output at u1 alone cannot expose a lost append. The Vulkan run
also checks the queue at u8 and its counter at binding 2 for DXC, Rust, WGSL and direct
SPIR-V, or 9 for GLSL, GLSL ES and Slang. Rust's `IncrementCounter` only binds the result and
counter. Check the complete native queue before comparing those two buffers. All runs
start from the same nonzero counter. The native result must match the expected bytes
before the matrix compares the translation.

The Direct3D input and output rows check `Append`, `Consume`, `IncrementCounter` and
`DecrementCounter` with the same one-invocation fixture. Direct3D attaches the counter
allocation to the queue's UAV at u8 (u2 for a generated output). The worker reads back
the result, all three queue elements, the count and its guard. An incorrect native
index, lost store or damaged guard prevents a comparison. The ordinary multi-threaded
harness still rejects counter operations whose returned indices depend on thread order.

The two HLSL push-constant probes also check the Direct3D fallback on WARP. DXC
ignores the Vulkan attributes in the original HLSL when it generates DXIL. The
single constant buffer must reflect at b0, with scale and bias at bytes 0 and 4.
The generated fallback binds b2 and keeps the requested offsets, either 0 and 4
or 16 and 20. The host places the same two pairs of coefficients in each
shader's prescribed locations, with different values in the other locations.
Both native runs must agree with the expected words for all 64 lanes before the
translated results are compared. Vulkan checks its own push constants separately.

On WARP, the read-only HLSL `Texture2DMS` and `Texture2DMSArray` queries use a
7 by 3 texture with four samples and, for arrays, two layers. The distinct
dimensions make a swapped output observable. The host checks all 64 results
against that shape or the standard four-sample positions at the uploaded
indices. Both signed DXIL modules must query the expected view.

The two read-only `Load` probes use a separate 4 by 4 RGBA16F image with four
samples and either one or four layers. A buffer copy cannot initialize a
multisampled texture. The worker draws a triangle covering each slice, using
`SV_SampleIndex` to write a distinct color to each sample. Its four channels
encode x, y, layer and sample in disjoint ranges of small exact integers.
Only these requests use a Direct3D graphics queue. The worker transitions
the image from render target to compute shader input before the dispatch.

Each lane takes three or four consecutive indices from a cyclic sequence.
The 64 lanes cover every x, y and sample combination on the plain texture.
On the array they visit every texel and every combination of y, layer and
sample. The host checks the signed DXIL for a single in-bounds load and
requires all 256 native output words and the remaining padding to match the
drawn values and initial padding before comparing the translation.

The same three read operations on `RWTexture2DMS` and `RWTexture2DMSArray`
use an unordered access view at u8 in the original program. CrossGL emits a
read-only view at t2 when the program never writes the image. Check both
views in the signed DXIL and reject any texture store. Only the original
UAV requires Shader Model 6.7. Both views receive the same dimensions,
sample pattern and, for `Load`, rendered colors.

The worker checks the actual device for
[writable multisample support](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_7_Advanced_Texture_Ops.html)
through `OPTIONS14.WriteableMSAATexturesSupported` before creating the UAV.
It also checks the shader model, four-sample format and typed UAV access.
If the device lacks a required capability, the row stays unmeasured even
when the read-only translation executes. Driver rejections and dispatch
errors keep their own diagnostics. These comparisons do not cover stores.

### 4. The CrossGL IR is measured as its own row

CrossGL has no compatibility guarantee: its goal is to express everything any backend can, so that every backend can
reach 100 %. The "CrossGL IR" row measures that goal. Its universe is the union of every backend's features,
normalized to semantic features: a feature's id is the set of SPIR-V instructions its native probe lowers to when the
reference compiler builds it (DXC `-spirv`, glslang, naga, slangc, rust-gpu), minus a baseline probe that reads the
same arguments without the call. rust-gpu removes unused values, so a Rust baseline branches on each boolean argument
to keep the comparison that makes it. When a glam probe stores its matrix result column by column, the baseline
addresses the same output slots. This subtracts the stores' index arithmetic and bounds checks while retaining
operations in later columns and checks performed by the method itself.

Equivalent operations such as HLSL `mad`, GLSL `fma` and SPIR-V `Fma` count once. Metal, CUDA, HIP and
Mojo have no SPIR-V compiler here, and glam writes its vector methods in plain Rust arithmetic, so those features take
the id of the GLSL function CrossGL spells the same way. CrossGL spells Metal's SIMD-group and quad-group functions as
Metal does, so each of those takes the id of the GLSL function that SPIRV-Cross writes it for: Metal `simd_sum` and
GLSL `subgroupAdd` count once. A function that still has no id takes the id of the other
functions CrossGL spells the same way when they share one: CUDA `cospi` and Slang `cospi` count once. Functions that
have no id at all count once per CrossGL spelling, because their CrossGL probes call the same CrossGL function: CUDA and
HIP `__clz` are the one feature `crossgl/__clz`. A feature SPIR-V cannot express is listed by hand in
`tools/coverage/semantic.py` only when it is known to equal another; otherwise it stays a semantic feature of its own.

A semantic feature is expressible when a CrossGL probe for it parses, type-checks and translates correctly to at least
one backend that has it. Before translation, `crosstl.check` checks the probe with that backend's declarations.
The SPIR-V route checks both the probe and its baseline with Vulkan's declarations.
A feature is also expressible when CrossTL translates the CrossGL probe of a member whose own
generator fails to SPIR-V that spirv-val accepts, that keeps the member's anchors, and whose call lowers to the
member's semantic id, computed against the translation of a CrossGL baseline probe as for native probes. A bug in one
generator, such as Rust output's missing `#![no_std]`, then stays a gap of that backend's row instead of also counting
as an IR gap. The route compares instructions, not results, so it applies only to features with an id, and a
translation that computes the operation with other instructions does not count. CrossGL probes come from a small
template layer, `tools/coverage/crossgl/`, and the
spelling tables in `tools/coverage/spellings.py` and `tools/coverage/rust_spellings.py`, which Core updates in the same pull request as any IR change; no
CrossGL probe text is pinned. The row's gaps go to one tracking issue labelled `backend:crossgl` and `area:frontend`,
which Core owns.

### 5. Generated data stays out of `main`

A `coverage` workflow runs on every push to `main` and nightly. It publishes `coverage.json`, `coverage.svg`,
`COVERAGE.md`, a bounded `history.csv` and `trend.svg`, a chart of each row's score over the runs in that history, to
an orphan `coverage` branch as a single replaced commit. No published file may exceed 1 MB, so `coverage.json` keeps
each row's score and counts, and the row's features go to `features/<language>-<direction>.json`; the publish step
fails rather than write a larger file. `history.csv` keeps the newest 400 runs that fit in that limit, so more rows
shorten the history instead of stopping publication. Only that job has `contents: write`. The README embeds
`coverage.svg` from the `coverage` branch and `COVERAGE.md` embeds the trend. Both charts are plain SVG written by
small scripts with no plotting dependency. Contributors never run a regeneration step.

### 6. Issues are reconciled from `coverage.json`

`tools/coverage/issues.py` keeps one tracking issue per backend and direction, titled for example "HLSL output
coverage: 87 % (23 gaps)", with a checklist of gaps grouped by category. It edits the issue in place, closes it at
100 % and reopens it on regression. The reconciler groups `wrong` probes by cause and files at most ten new bug
issues per run. A driver link or execution failure needs a verdict from the same driver or runtime on the same
feature and direction before the reconciler can retire the bug. If only part of a group runs, its issue keeps the
unmeasured features alongside any newly confirmed failures. A run that measured a commit without the fix that
closed an issue does not reopen it. A run on a commit that contains the fix does.
The tracking issues for translation pairs between CUDA, GLSL, HLSL and Metal keep the affected features and
devices with the checklist. A partial run can add new failures and clear checks it measured. Compiler acceptance
alone cannot clear a previous runtime mismatch, and unrelated untested features do not block a confirmed fix.
Every managed issue carries `<!-- crosstl-coverage key=... -->`, and the
reconciler never touches an issue without that marker. Pull requests run it with `--dry-run`; `main` and the nightly
run apply it. Issues are closed, never deleted.

## What is removed and what depends on it

| Item | Depends on it today | Plan |
|---|---|---|
| `support-issue-sync.yml` | none; opened the 39 bot issues | Disabled on 2026-10-19; deleted with its tools. Bot issues closed with a pointer here |
| `support-matrix.yml` (`Support Matrix result`, a required check) | merge-queue ruleset | Replaced by the coverage workflow's result check in the same change that updates the ruleset |
| `pr-issue-links.yml`, `tools/sync_pr_issue_links.py` | `tests/test_pr_issue_links.py` | Removed; GitHub's closing keywords cover the need |
| `tools/support_matrix.py`, `support_signals.py`, `support_ci_summary.py`, `sync_support_issues.py` | their own tests, `.pre-commit-config.yaml` hooks, `docs/source/support-matrix.rst` | Removed with their tests and hooks; the docs page is replaced by `COVERAGE.md` |
| `tools/ci_coverage.py` | `tests/test_ci_workflows.py`; 47 MLX test files use its workflow-text helpers (`workflow_step_section`, `workflow_job_step_section`, `workflow_step_after`, `workflow_event_path_filters`, `workflow_job_text` and four more) | The helpers, about 120 lines, move to a small module; MLX imports change mechanically. The rest is removed |
| `tests/test_ci_workflows.py` (170 KB) | MLX `test_ci.py` imports `RUNNER_OSES`, `_load_ci_coverage_module`, `_matrix_values`, `_workflow_event_paths`, `_workflow_job_section`, `_workflow_texts` | Cut to guards for pinned actions, one result job per gating workflow, `merge_group` triggers, timeouts and permissions; the shared helpers stay importable |
| `.github/ci-coverage-migrations.json` | `support-issue-sync.yml`, `tests/test_ci_workflows.py`, `.github/TESTING.md` | Removed |
| `support/backends.json` | `tests/test_backend/test_package_contracts.py`, `tests/test_translator/test_project_translation.py` (Core) | Core is asked to read the backend list from `crosstl.translator.source_registry` and the codegen registry instead |
| `support/features.json` | `tests/test_translator/test_project_translation.py` (Core), MLX `test_ci.py` path list | Removed after Core and MLX drop the references |
| `support/external-corpus.json` | project pipeline tests (Core) and `docs/source/project-porting.rst` | Moved next to the project tests it configures, with Core's agreement |
| `support/demo-ci-metadata.json`, `tools/demo_ci_metadata.py` | `demo.yml`, `tests/test_demo_open_source_porting.py` | Removed; `demo.yml` names the three tests it selected |
| `support/generated/` | used as a scratch directory for JUnit XML by the test workflows and `demo-project-testing.yml` (MLX) | Scratch output moves to an ignored directory; the three committed JSON files are deleted |
| `further-work-backlog.json` | nothing | Deleted |
| `deploy.sh` | nothing; `release.yml` builds and publishes | Deleted; `.github/RELEASING.md` keeps the commands |
| `setup.cfg` | holds the pytest configuration and a flake8 section | pytest configuration moves to `pyproject.toml`; the file is deleted |

`tools/pytest_failure_summary.py` stays: the test workflows use it to write step summaries. Its references to the
removed tools go. The root `conftest.py` stays: it provides toolchain discovery shared by `tests/` and
`demos/integrations/`.

## Order of work

1. Build the coverage engine for GLSL, HLSL, SPIR-V and WGSL output and GLSL, HLSL and Metal input, then Metal
   output on a macOS job.
2. Publish to the `coverage` branch and embed the chart in the README.
3. Reconcile tracking and bug issues; delete the old issue automation.
4. Delete `support/` and the old tools, slim the guard tests and swap `Support Matrix result` for the coverage
   result check in the ruleset.

## Consequences

Coverage numbers become claims a reader can check: each one names the validator, the upstream commit and the probe.
Early scores will be lower than the matrix implies, because the matrix counted features as supported without
validating them. Probes cover one feature at a time, so they do not replace Core's conformance and differential
tests; they show breadth, and those tests show depth. The coverage job needs the reference validators installed on
its runners, which adds a few minutes to the push-to-`main` pipeline but nothing to pull requests beyond a dry run.

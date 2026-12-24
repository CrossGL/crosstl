HLSL and SPIR-V output now lower `atomicMax` and `atomicMin` on a `uint64_t`
storage buffer, which both generators used to refuse. HLSL writes
`InterlockedMax` and `InterlockedMin` on the `RWStructuredBuffer<uint64_t>`
element (shader model 6.6), with the original value in the out argument, and
the byte-address form for a GLSL buffer block member. SPIR-V writes
`OpAtomicUMax` and `OpAtomicUMin` on the 64-bit integer and declares the
`Int64Atomics` capability. GLSL and Metal already lowered the same calls; the
other 64-bit atomic operations and signed 64-bit targets stay refused on these
two targets (#3030).

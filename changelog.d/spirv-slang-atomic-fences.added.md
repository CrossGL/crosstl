SPIR-V and Slang output now lower a CrossGL `atomicThreadFence`, which the
Metal importer writes for `atomic_thread_fence` and around each sequentially
consistent atomic. SPIR-V writes one `OpMemoryBarrier` whose semantics and scope
follow the fence's order, memory flags and scope; Slang writes the narrowest of
`DeviceMemoryBarrier`, `GroupMemoryBarrier` and `AllMemoryBarrier` that covers
the fence. A relaxed fence writes nothing. SPIR-V output used to refuse every
fence, so Metal kernels with atomics did not translate to SPIR-V.

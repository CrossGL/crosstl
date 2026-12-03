HLSL output lowers `atomicThreadFence` on device, texture, threadgroup and object-data memory, at thread, SIMD-group,
threadgroup or device scope and any memory order, to `DeviceMemoryBarrier`, `GroupMemoryBarrier` or
`AllMemoryBarrier`, the HLSL fence that covers the memory it names. Only the threadgroup acquire-release fence was
lowered, so every sequentially consistent Metal atomic (`atomic_fetch_add`, `atomic_exchange`,
`atomic_compare_exchange_weak`, ...), which the Metal importer brackets with device-scope fences, was refused. System
scope stays refused: HLSL has no fence toward the host.

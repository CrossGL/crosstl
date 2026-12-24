- `atomicCompareExchangeWeak`, which Metal's `atomic_compare_exchange_weak_explicit` and WGSL's
  `atomicCompareExchangeWeak` become, translates to HLSL for group-shared scalars and members of group-shared
  structures. It was refused for anything but an element of an array or a buffer.

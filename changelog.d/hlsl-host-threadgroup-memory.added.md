HLSL output declares the `threadgroup` pointer arguments of a Metal kernel as `groupshared` arrays, sized by a `static
const int <kernel>_<argument>_bytes` that the host can replace.

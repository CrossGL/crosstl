Metal pointers that start as `nullptr`, or that a condition picks from two, now translate to HLSL and SPIR-V. HLSL output wrote them as C pointers, which DXC rejects, and SPIR-V refused them.

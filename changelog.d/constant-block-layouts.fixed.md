WGSL and Slang output read a constant block at the offsets of the layout it
declares. The float after a `float3` in a Metal `constant` struct sits at byte
16, but both targets read byte 12, and Slang ignored `scalar` and `std430`
layouts too. Slang now accepts every HLSL-packed `cbuffer`, WGSL accepts
`ConstantBuffer<T>`, and two kernels may give different constant structs the
same parameter name.

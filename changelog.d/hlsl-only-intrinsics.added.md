HLSL's `lit`, `dot2add`, `msad4` and `D3DCOLORtoUBYTE4` translate to every target. The packed byte functions of
shader model 6.6 (`pack_u8`, `unpack_s8s32`, `dot4add_u8packed` and the others), `f16tof32` and `f32tof16` now also
translate to SPIR-V, CUDA, HIP, OpenCL C, Rust and Mojo, and `asdouble` to SPIR-V and Rust.
